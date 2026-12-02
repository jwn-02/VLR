import json
from types import SimpleNamespace

import pytest
import torch
from transformers import LogitsProcessorList
from transformers.models.qwen2_5_vl.modeling_qwen2_5_vl import eager_attention_forward

from experiments.attention_vqa import AttentionSession, AttentionCollector, InterventionConfig
from experiments.attention_vqa.path_weights import LVMassRegistry
from experiments.attention_vqa.intervention import eager_with_intervention
from test_attention import context, tensors
from test_runtime import tiny_model, inputs, generate, ForceTokens
from test_runner import args_for, loaded_model
from experiments.attention_vqa.run import run_experiments


@pytest.mark.parametrize('mode,expected', [
    ('uniform', [1, 1]), ('lv_weighted', [.2, .6]),
    ('lv_weighted_normalized', [.5, 1.5])])
def test_registry_modes(mode, expected):
    r = LVMassRegistry()
    r.commit(9, .2)
    r.commit(14, .6)
    assert r.weights((9, 14), 15, mode) == pytest.approx(expected)
    with pytest.raises(ValueError):
        r.weights((9, 14), 14, mode)
    with pytest.raises(ValueError):
        r.weights((10,), 15, mode)
    with pytest.raises(ValueError):
        r.commit(9, .3)


@pytest.mark.parametrize('mode', ['lv_weighted', 'lv_weighted_normalized', 'random_weighted'])
def test_zero_mass(mode):
    r = LVMassRegistry()
    r.commit(2, 0)
    assert r.weights((2,), 3, mode) == [0]
    assert r.weights((), 3, mode) == []


def test_random_reproducible_normalized_and_stable():
    a, b = LVMassRegistry(42), LVMassRegistry(42)
    for r in (a, b):
        for i in range(6):
            r.commit(i, i / 10)
    expected = a.weights(tuple(range(6)), 6, 'lv_weighted_normalized')
    actual = a.weights(tuple(range(6)), 6, 'random_weighted')
    assert actual == b.weights(tuple(range(6)), 7, 'random_weighted')
    assert sorted(actual) == sorted(expected) and actual != expected
    assert sum(actual) / len(actual) == pytest.approx(1)


def test_bias_is_per_key_and_uniform_unchanged():
    q, k, v = tensors()
    module = SimpleNamespace(num_key_value_groups=2, layer_idx=0, training=False)
    ctx = context('text', previous=(0, 2))
    config = InterventionConfig(gamma_tl=2)
    def call(weights):
        return eager_with_intervention(eager_attention_forward, module, q, k, v,
                                       None, 8**-.5, config, ctx, tl_weights=weights)
    original = call(None)
    uniform = call([1, 1])
    assert torch.equal(original[0], uniform[0])
    _, baseline = eager_attention_forward(module, q, k, v, None, scaling=8**-.5)
    _, actual = call([.5, 1.5])
    expected = baseline * torch.tensor([1., 0., 3., 0.]).exp()
    expected /= expected.sum(-1, keepdim=True)
    torch.testing.assert_close(actual, expected)


@pytest.mark.parametrize('raw', [False, True])
def test_session_registry_multiple_segments_and_proxy(raw):
    model, data = tiny_model(), inputs()
    collector = AttentionCollector(save_raw=raw)
    with AttentionSession(model, data['input_ids'], collector=collector,
                          config=InterventionConfig(gamma_lv=1, gamma_tl=1,
                              tl_weighting='lv_weighted_normalized')) as session:
        generate(model, data)
    registry = session.lv_registry.masses
    assert list(registry) == [9, 10, 14, 15]
    for record in collector.records:
        if record['phase'] == 'latent':
            assert registry[record['query_positions'][0]] == record['step_mass']['LV']
        if record['phase'] == 'text':
            positions = record['previous_latent_positions']
            assert all(p < record['query_positions'][0] for p in positions)
            if positions:
                assert sum(record['tl_key_bias'].values()) / len(positions) == pytest.approx(1)
            for layer in record['layers'].values():
                tl = layer['TL']
                assert tl['path_score'] == pytest.approx(sum(
                    w * registry[p] for w, p in zip(tl['per_key_mean_attention'], positions)))
                assert ('weights' in tl) == raw


def test_runner_path_presets_serialization_and_isolation(tmp_path):
    args = args_for(tmp_path, ['--presets', 'tl_boost', 'path_tl_boost',
                              'path_dual_boost', 'random_path_tl_boost', 'random_path_dual_boost'])
    results = run_experiments(loaded_model(), inputs(), args,
                             logits_processor=LogitsProcessorList([ForceTokens()]))
    for result in results:
        assert len(result['latent_lv_mass']) == 4
        assert result['attention_statistics']['PathScore']['mean_mass'] > 0
        assert result['raw_attention_artifacts'] == []
        json.dumps(result, allow_nan=False)
    assert results[0]['latent_lv_mass'][9] == results[1]['latent_lv_mass'][9]
    assert results[2]['latent_lv_mass'][9] > results[1]['latent_lv_mass'][9]


def test_zero_effective_bias_not_counted_and_selection_preserved():
    from unittest.mock import Mock
    q, k, v = tensors()
    module = SimpleNamespace(num_key_value_groups=2, layer_idx=0, training=False)
    ctx = context('text', previous=(0, 2))
    count = Mock()
    config = InterventionConfig(gamma_tl=1, tl_weighting='lv_weighted', target_heads=(1,))
    def call(weights):
        return eager_with_intervention(eager_attention_forward, module, q, k, v,
            None, 8**-.5, config, ctx, tl_weights=weights, on_applied=count)
    _, baseline = eager_attention_forward(module, q, k, v, None, scaling=8**-.5)
    _, zero = call([0, 0])
    torch.testing.assert_close(zero, baseline)
    count.assert_not_called()
    _, weighted = call([.2, .8])
    torch.testing.assert_close(weighted[:, [0, 2, 3]], baseline[:, [0, 2, 3]])
    count.assert_called_once_with('TL', 1, 2)
    with pytest.raises(ValueError, match='requires registry'):
        call(None)
