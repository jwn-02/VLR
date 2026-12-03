"""Scoped instrumentation; the repository's generation methods are unchanged."""

from dataclasses import asdict
from functools import wraps
import inspect
import threading
from types import MethodType

import torch
import transformers
from transformers.cache_utils import DynamicCache
from transformers.models.qwen2_5_vl import modeling_qwen2_5_vl as hf

from .collector import AttentionCollector
from .config import InterventionConfig
from .intervention import eager_with_intervention
from .numerics import eager_fp32_with_intervention, AttentionNumericalError
from .positions import PositionTracker
from .path_weights import LVMassRegistry


_SESSION_LOCK = threading.Lock()


class AttentionSession:
    """One generation per session, eval mode, batch 1, eager, DynamicCache.

    The temporary eager dispatcher only handles this model's decoder modules.
    Vision and unrelated model calls go directly to the saved HF function.
    This is a single-threaded research context: concurrent/nested sessions are
    rejected. The global dispatcher and instance forward are restored on exit.
    """

    def __init__(self, model, prompt_ids, *, attention_mask=None,
                 config=None, collector=None, seed=0):
        if transformers.__version__ != "4.54.0":
            raise RuntimeError("AttentionSession requires transformers==4.54.0")
        self.model = model
        self.config = config or InterventionConfig()
        self.collector = collector if collector is not None else AttentionCollector()
        self.tracker = PositionTracker(prompt_ids, model.config.image_token_id, attention_mask)
        self.lv_registry = LVMassRegistry(seed)
        self.collector.lv_masses = self.lv_registry.masses
        self.context = None
        self.failed = False
        self.used = False
        self.intervention_counts = {
            path: {"query_positions": set(), "layer_calls": 0,
                   "head_query_pairs": 0, "key_edges": 0} for path in ("LV", "TL")
        }

    def count_intervention(self, path, head_queries, key_edges):
        counts = self.intervention_counts[path]
        counts["query_positions"].update(self.context.query_positions)
        counts["layer_calls"] += 1
        counts["head_query_pairs"] += head_queries
        counts["key_edges"] += key_edges

    def intervention_summary(self):
        return {path: {**values, "query_positions": sorted(values["query_positions"]),
                       "queries": len(values["query_positions"])}
                for path, values in self.intervention_counts.items()}

    def __enter__(self):
        if self.used:
            raise RuntimeError("Create a new AttentionSession for each generation")
        decoder = self.model.model.language_model
        if self.model.training or any(m.training for m in decoder.modules()):
            raise ValueError("Call model.eval() before instrumentation")
        if decoder.config._attn_implementation != "eager":
            raise ValueError("Decoder must use attn_implementation='eager'")
        if self.model.config.output_attentions or decoder.config.output_attentions:
            raise ValueError("Disable output_attentions; slices are collected independently")
        if getattr(decoder.config, "use_sliding_window", False):
            raise ValueError("Only full append-only attention is supported initially")
        self.modules = {id(layer.self_attn): i for i, layer in enumerate(decoder.layers)}
        for i, layer in enumerate(decoder.layers):
            if not isinstance(layer.self_attn, hf.Qwen2_5_VLAttention) or layer.self_attn.layer_idx != i:
                raise ValueError("Unexpected decoder attention structure")
        self.config.validate_dimensions(len(self.modules), decoder.config.num_attention_heads)
        from src.train.monkey_patch_forward_lvr import (
            qwen2_5_mixed_modality_forward_lvr_inference,
            qwen2_5_mixed_modality_forward_lvr_with_head_inference,
        )
        inference_forward = (qwen2_5_mixed_modality_forward_lvr_with_head_inference
                             if self.model.config.lvr_head
                             else qwen2_5_mixed_modality_forward_lvr_inference)
        signature = inspect.signature(inference_forward)
        if not _SESSION_LOCK.acquire(blocking=False):
            raise RuntimeError("Concurrent/nested AttentionSessions are unsupported")
        self.used = True
        self.original_eager = hf.eager_attention_forward
        self.had_instance_forward = "forward" in self.model.__dict__
        self.original_instance_forward = self.model.__dict__.get("forward")

        @wraps(inference_forward)
        def forward(model, *args, **kwargs):
            if self.failed:
                raise RuntimeError("Session failed; discard its KV cache and start a new session")
            bound = signature.bind_partial(model, *args, **kwargs).arguments
            if bound.get("output_attentions", False):
                raise ValueError("Use the collector instead of output_attentions=True")
            if bound.get("use_cache", decoder.config.use_cache) is not True:
                raise ValueError("use_cache=True is required")
            cache = bound.get("past_key_values")
            if cache is not None and type(cache) is not DynamicCache:
                raise ValueError("Only DynamicCache is supported")
            if cache is not None and cache.get_seq_length() != self.tracker.next_position:
                raise ValueError("KV cache and position tracker disagree")
            if bound.get("inputs_embeds") is not None or bound.get("lvr_tokens") is not None:
                raise ValueError("Use processor input_ids; training inputs are unsupported")
            self.context = self.tracker.begin(
                bound.get("input_ids"), bound.get("cache_position"),
                bound.get("lvr_mode_switch"), bound.get("last_position_hidden_state"))
            self.tl_weights = self.lv_registry.weights(
                self.context.previous_latent_positions, self.context.query_positions[0],
                self.config.tl_weighting) if self.context.phase == "text" else None
            self.collector.begin(self.context)
            if self.tl_weights is not None:
                self.collector.pending["tl_key_bias"] = {
                    p: self.config.gamma_tl * w for p, w in zip(
                        self.context.previous_latent_positions, self.tl_weights)}
                self.collector.pending["tl_masked"] = self.config.mask_tl
                self.collector.pending["tl_bias_scope"] = "selected layers/heads; valid keys only; masking overrides bias"
            try:
                output = inference_forward(model, *args, **kwargs)
                self.collector.pending["intervention"] = asdict(self.config)
                record = self.collector.finish(range(len(self.modules)))
                if self.context.phase == "latent":
                    self.lv_registry.commit(self.context.query_positions[0], record["step_mass"]["LV"])
                self.tracker.commit(self.context)
                return output
            except BaseException:
                self.failed = True
                self.collector.abort()
                raise
            finally:
                self.context = None

        def eager(module, query, key, value, attention_mask, scaling, dropout=0.0, **kwargs):
            if id(module) not in self.modules or self.context is None:
                return self.original_eager(module, query, key, value, attention_mask,
                                           scaling=scaling, dropout=dropout, **kwargs)
            compute = (eager_fp32_with_intervention if self.config.attention_compute_dtype == "fp32"
                       else eager_with_intervention)
            try:
                output, weights = compute(
                    self.original_eager, module, query, key, value, attention_mask,
                    scaling, self.config, self.context, dropout=dropout,
                    on_applied=self.count_intervention, tl_weights=self.tl_weights, **kwargs)
            except AttentionNumericalError as exc:
                reporter = getattr(self.collector.sink, "numerical_error", None)
                if reporter is not None:
                    reporter(exc.diagnostic)
                raise
            self.collector.capture(self.modules[id(module)], weights, self.context)
            if self.context.phase == "text":
                layer = self.modules[id(module)]
                selected = self.config.target_layers is None or layer in self.config.target_layers
                heads = list(range(query.shape[1])) if self.config.target_heads is None else list(self.config.target_heads)
                details = self.collector.pending["layers"][layer]["TL"]
                details["bias_heads"] = heads if selected else []
                details["applied_key_bias"] = [
                    (None if self.config.mask_tl else self.config.gamma_tl * w)
                    if selected and heads else 0.0 for w in self.tl_weights]
                details["masked_keys"] = bool(selected and heads and self.config.mask_tl)
            return output, weights

        self.grad_context = torch.inference_mode()
        try:
            self.grad_context.__enter__()
            self.model.forward = MethodType(forward, self.model)
            hf.eager_attention_forward = eager
        except BaseException:
            self.__exit__(None, None, None)
            raise
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        try:
            hf.eager_attention_forward = self.original_eager
            if self.had_instance_forward:
                self.model.forward = self.original_instance_forward
            else:
                del self.model.forward
            self.collector.abort()
        finally:
            self.context = None
            self.grad_context.__exit__(exc_type, exc_value, traceback)
            _SESSION_LOCK.release()
        return False
