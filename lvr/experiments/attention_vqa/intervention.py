"""Intervene after RoPE/cache update, at the eager attention interface."""

import torch
from torch.nn import functional as F


def eager_with_intervention(original, module, query, key, value, attention_mask,
                            scaling, config, context, dropout=0.0, on_applied=None, tl_weights=None, **kwargs):
    layer = module.layer_idx
    selected = config.target_layers is None or layer in config.target_layers
    targets, gamma, masking = (), 0.0, False
    if selected and context.phase == "latent":
        targets, gamma, masking = context.visual_positions, config.gamma_lv, config.mask_lv
    elif selected and context.phase == "text":
        targets, gamma, masking = context.previous_latent_positions, config.gamma_tl, config.mask_tl
    heads = tuple(range(query.shape[1])) if config.target_heads is None else config.target_heads
    # Preserve the exact upstream computation for baseline and unaffected calls.
    if config.is_noop or not targets or not heads or not (gamma or masking):
        return original(module, query, key, value, attention_mask,
                        scaling=scaling, dropout=dropout, **kwargs)
    if context.phase == "text" and config.tl_weighting != "uniform" and tl_weights is None and not masking:
        raise ValueError("Adaptive TL requires registry weights")
    if module.training or dropout:
        raise ValueError("Attention interventions are inference-only")
    if query.shape[0] != 1 or query.shape[2] != 1:
        raise ValueError("Intervention requires batch-1, single-query decoding")
    if any(i >= key.shape[-2] for i in targets):
        raise ValueError("Target outside append-only KV cache")

    # Same GQA expansion and operation order as Transformers 4.54.0 eager.
    from transformers.models.qwen2_5_vl.modeling_qwen2_5_vl import repeat_kv
    key_states = repeat_kv(key, module.num_key_value_groups)
    value_states = repeat_kv(value, module.num_key_value_groups)
    scores = torch.matmul(query, key_states.transpose(2, 3)) * scaling
    allowed = torch.ones_like(scores, dtype=torch.bool)
    if attention_mask is not None:
        mask = attention_mask[:, :, :, :key_states.shape[-2]]
        if not mask.is_floating_point():
            raise ValueError("Expected HF additive causal/padding mask")
        scores = scores + mask
        allowed = allowed & torch.isfinite(mask) & (mask != torch.finfo(mask.dtype).min)
    # The original HF mask remains authoritative; never revive masked keys.
    selected_entries = torch.zeros_like(scores, dtype=torch.bool)
    for head in heads:
        selected_entries[:, head, :, list(targets)] = True
    eligible = selected_entries & allowed
    if masking:
        allowed = allowed & ~selected_entries
    else:
        bias = torch.full_like(scores, gamma)
        if context.phase == "text" and tl_weights is not None:
            if len(tl_weights) != len(targets):
                raise ValueError("TL weight/key alignment mismatch")
            bias[..., list(targets)] = torch.tensor(tl_weights, device=scores.device, dtype=scores.dtype) * gamma
        scores = scores + (selected_entries & allowed).to(scores.dtype) * bias
        eligible = eligible & (bias != 0)
    if not allowed.any(dim=-1).all():
        raise ValueError("Intervention would mask every valid key in a query/head")
    scores = scores.masked_fill(~allowed, float("-inf"))
    weights = F.softmax(scores, dim=-1, dtype=torch.float32).to(query.dtype)
    output = torch.matmul(weights, value_states).transpose(1, 2).contiguous()
    if on_applied is not None and eligible.any():
        on_applied("LV" if context.phase == "latent" else "TL",
                   int(eligible.any(dim=-1).sum().item()), int(eligible.sum().item()))
    return output, weights
