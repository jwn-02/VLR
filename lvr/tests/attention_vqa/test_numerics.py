"""CPU reproduction of FP16 QK overflow, without models/checkpoints from the hub."""
import json
from unittest.mock import Mock
from types import SimpleNamespace

import pytest
import torch
from transformers.models.qwen2_5_vl import modeling_qwen2_5_vl as hf

from experiments.attention_vqa import AttentionSession, AttentionCollector, InterventionConfig
from experiments.attention_vqa.numerics import eager_fp32_with_intervention, AttentionNumericalError
from experiments.attention_vqa.intervention import eager_with_intervention
from experiments.attention_vqa.positions import StepContext
from experiments.attention_vqa.results import ResultSink
from test_attention import context, tensors
from test_runtime import tiny_model, inputs, generate


def module():
    return SimpleNamespace(num_key_value_groups=2, layer_idx=0, training=False)


def test_fp16_qk_overflow_fixed_without_changing_inputs():
    q = torch.full((1, 4, 1, 8), 300., dtype=torch.float16)
    k = torch.full((1, 2, 4, 8), 300., dtype=torch.float16)
    v = torch.arange(64, dtype=torch.float16).reshape(1, 2, 4, 8)
    originals = [t.clone() for t in (q, k, v)]
    _, bad = hf.eager_attention_forward(module(), q, k, v, None, scaling=8**-.5)
    assert not torch.isfinite(bad).all()  # Reproduces the numeric failure on CPU.
    output, weights = eager_fp32_with_intervention(hf.eager_attention_forward, module(),
        q, k, v, None, 8**-.5, InterventionConfig(attention_compute_dtype='fp32'), context())
    reference, ref_weights = hf.eager_attention_forward(module(), q.float(), k.float(), v.float(), None, scaling=8**-.5)
    assert output.dtype == torch.float16 and weights.dtype == torch.float32
    torch.testing.assert_close(output, reference.half())
    torch.testing.assert_close(weights, ref_weights)
    for old, current in zip(originals, (q, k, v)):
        assert torch.equal(old, current)


@pytest.mark.parametrize('gamma,masking', [(0., False), (1., False), (-1., False), (0., True)])
def test_stable_tl_bias_gqa_masks_and_head_selection(gamma, masking):
    q, k, v = tensors(torch.float16)
    config = InterventionConfig(gamma_tl=gamma, mask_tl=masking, target_heads=(1,),
                               attention_compute_dtype='fp32')
    ctx = context('text', previous=(0, 2))
    mask = torch.tensor([[[[0., 0., 0., -65504.]]]], dtype=torch.float16)
    actual = eager_fp32_with_intervention(hf.eager_attention_forward, module(), q, k, v, mask,
                                          8**-.5, config, ctx, tl_weights=[.5, 1.5])
    ref_mask = torch.tensor([[[[0., 0., 0., -torch.inf]]]])
    reference = eager_with_intervention(hf.eager_attention_forward, module(), q.float(), k.float(), v.float(),
                                        ref_mask, 8**-.5, config, ctx, tl_weights=[.5, 1.5])
    torch.testing.assert_close(actual[0], reference[0].half())
    torch.testing.assert_close(actual[1], reference[1])
    assert torch.equal(actual[1][..., 3], torch.zeros_like(actual[1][..., 3]))


def test_prefill_causal_mask_and_no_intervention():
    q = torch.full((1, 4, 3, 8), 300., dtype=torch.float16)
    k = torch.full((1, 2, 3, 8), 300., dtype=torch.float16)
    v = torch.ones_like(k)
    mask = torch.zeros(1, 1, 3, 3, dtype=torch.float16).masked_fill(
        torch.triu(torch.ones(3, 3, dtype=torch.bool), diagonal=1), -65504.)
    ctx = StepContext(0, 'prefill', (0, 1, 2), (1, 2, 3), 'token_embedding', (1,), (), None)
    applied = Mock()
    output, weights = eager_fp32_with_intervention(hf.eager_attention_forward, module(), q, k, v, mask,
        8**-.5, InterventionConfig(gamma_lv=1, gamma_tl=1, attention_compute_dtype='fp32'), ctx, on_applied=applied)
    assert torch.isfinite(output).all()
    assert weights[0, 0, 0].tolist() == [1., 0., 0.]
    applied.assert_not_called()


@pytest.mark.parametrize('index,stage', [(0, 'query_after_rope'), (1, 'key_after_cache'), (2, 'value_after_cache')])
def test_invalid_upstream_is_not_silently_repaired(index, stage):
    values = list(tensors(torch.float16))
    values[index].flatten()[0] = torch.nan
    with pytest.raises(AttentionNumericalError) as error:
        eager_fp32_with_intervention(hf.eager_attention_forward, module(), *values, None, 8**-.5,
                                     InterventionConfig(attention_compute_dtype='fp32'), context())
    assert error.value.diagnostic['stage'] == stage


def test_stable_session_generation_and_prefill_error_restores_patch(tmp_path):
    model, data = tiny_model(), inputs()
    saved = hf.eager_attention_forward
    with AttentionSession(model, data['input_ids'], config=InterventionConfig(attention_compute_dtype='fp32')) as session:
        result = generate(model, data)
    assert session.tracker.latents == [9, 10, 14, 15]
    assert hf.eager_attention_forward is saved
    assert result.sequences.shape[1] > data['input_ids'].shape[1]
    with torch.no_grad():
        model.model.language_model.layers[0].self_attn.q_proj.weight.fill_(torch.nan)
    model.model.rope_deltas = None
    collector = AttentionCollector(sink=ResultSink(tmp_path), save_raw=False)
    with pytest.raises(AttentionNumericalError):
        with AttentionSession(model, data['input_ids'], collector=collector,
                              config=InterventionConfig(attention_compute_dtype='fp32')):
            generate(model, data)
    assert hf.eager_attention_forward is saved and 'forward' not in model.__dict__
    diagnostic = json.loads((tmp_path / 'numerical_error.json').read_text())
    assert diagnostic['phase'] == 'prefill' and diagnostic['stage'] == 'query_after_rope'
