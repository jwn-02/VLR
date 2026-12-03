"""Opt-in FP32 decoder attention arithmetic, without changing weights or KV dtype."""
import torch

from .intervention import eager_with_intervention


class AttentionNumericalError(FloatingPointError):
    def __init__(self, stage, tensor, module, context):
        bad = ~torch.isfinite(tensor)
        # B/head summaries only: avoid copying full activations or KV cache.
        super().__init__(f'Non-finite {stage}: step={context.step}, phase={context.phase}, '
                         f'query={context.query_positions}, layer={module.layer_idx}; '
                         'FP32 attention cannot repair non-finite upstream inputs')
        self.diagnostic = {
            'error': 'nonfinite_attention_computation', 'stage': stage,
            'step': context.step, 'phase': context.phase,
            'query_positions': list(context.query_positions), 'layer': module.layer_idx,
            'dtype': str(tensor.dtype), 'shape': list(tensor.shape),
            'nonfinite_count': int(bad.sum().item()),
        }


def require_finite(tensor, stage, module, context):
    if not torch.isfinite(tensor).all():
        raise AttentionNumericalError(stage, tensor, module, context)


def eager_fp32_with_intervention(original, module, query, key, value, attention_mask,
                                 scaling, config, context, **kwargs):
    """Includes prefill and all heads/layers, even with zero intervention bias.

    Q/K have already received RoPE and K/V already include the cache. Upcasting
    creates temporary tensors only; the existing cache and projection dtype stay
    unchanged. Weights remain FP32 for analysis, output returns to query dtype.
    """
    for name, tensor in (('query_after_rope', query), ('key_after_cache', key),
                         ('value_after_cache', value)):
        require_finite(tensor, name, module, context)
    mask = attention_mask
    if mask is not None:
        if not mask.is_floating_point():
            raise ValueError('Expected additive causal/padding mask')
        if torch.isnan(mask).any() or torch.isposinf(mask).any():
            raise AttentionNumericalError('attention_mask', mask, module, context)
        # Preserve hard masking after dtype promotion, including FP16 min sentinel.
        mask = mask.float().masked_fill(mask == torch.finfo(mask.dtype).min, -torch.inf)
    with torch.autocast(device_type=query.device.type, enabled=False):
        output, weights = eager_with_intervention(
            original, module, query.float(), key.float(), value.float(), mask,
            scaling, config, context, **kwargs)
    require_finite(weights, 'attention_weights_fp32', module, context)
    require_finite(output, 'attention_output_fp32', module, context)
    output = output.to(query.dtype)
    require_finite(output, 'attention_output_cast', module, context)
    return output, weights
