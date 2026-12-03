from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
from transformers.models.qwen2_5_vl.modeling_qwen2_5_vl import eager_attention_forward

from experiments.attention_vqa import AttentionCollector, DirectorySink, InterventionConfig
from experiments.attention_vqa.intervention import eager_with_intervention
from experiments.attention_vqa.positions import PositionTracker, StepContext


def context(phase="latent", previous=(2,), visual=(0, 1)):
    return StepContext(2, phase, (3,), (99,),
                       "hidden_state_feedback" if phase == "latent" else "token_embedding",
                       visual, previous, 0 if phase == "latent" else None)


def tensors(dtype=torch.float32):
    generator = torch.Generator().manual_seed(7)
    return (torch.randn(1, 4, 1, 8, generator=generator).to(dtype),
            torch.randn(1, 2, 4, 8, generator=generator).to(dtype),
            torch.randn(1, 2, 4, 8, generator=generator).to(dtype))


def call(config, ctx=None, mask=None, original=eager_attention_forward, layer=0, dtype=torch.float32):
    module = SimpleNamespace(num_key_value_groups=2, layer_idx=layer, training=False)
    q, k, v = tensors(dtype)
    return eager_with_intervention(original, module, q, k, v, mask, 8**-0.5,
                                    config, ctx or context())


def test_position_tracking_multiple_segments_and_start_token():
    tracker = PositionTracker(torch.tensor([[4, 8, 8, 9]]), image_token_id=8)
    prefill = tracker.begin(torch.tensor([[4, 8, 8, 9]]), torch.arange(4))
    assert prefill.phase == "prefill" and prefill.visual_positions == (1, 2)
    tracker.commit(prefill)
    # start token is processed normally; only the following input is feedback.
    for position, token, mode, expected in [(4, 10, False, "text"),
                                           (5, 77, True, "latent"),
                                           (6, 78, True, "latent"),
                                           (7, 79, False, "text"),
                                           (8, 10, False, "text"),
                                           (9, 80, True, "latent")]:
        ctx = tracker.begin(torch.tensor([[token]]), torch.tensor([position]),
                            torch.tensor([mode]), torch.zeros(1, 16))
        assert ctx.phase == expected
        assert ctx.input_token_ids == (token,)
        assert position not in ctx.previous_latent_positions
        if mode:
            assert ctx.input_kind == "hidden_state_feedback"
        tracker.commit(ctx)
    assert tracker.latents == [5, 6, 9]
    assert tracker.segment == 1
    assert ctx.previous_latent_positions == (5, 6)


def test_tracking_padding_and_invalid_cache():
    tracker = PositionTracker(torch.tensor([[8, 8, 4]]), 8, torch.tensor([[0, 1, 1]]))
    assert tracker.visual == (1,)
    with pytest.raises(ValueError, match="contiguous"):
        tracker.begin(torch.tensor([[4]]), torch.tensor([3]))
    with pytest.raises(ValueError, match="feedback"):
        tracker.begin(torch.tensor([[8, 8, 4]]), torch.arange(3), torch.tensor([True]))


@pytest.mark.parametrize("phase,keys", [
    ("latent", {"LV": (0, 1), "LL_previous": (2,), "LL_self": (3,)}),
    ("text", {"TL": (2,), "TV": (0, 1)}),
])
def test_extraction_and_mass(phase, keys):
    ctx = context(phase)
    weights = torch.tensor([[[[.1, .2, .3, .4]], [[.4, .3, .2, .1]]]])
    collector = AttentionCollector()
    collector.begin(ctx)
    collector.capture(0, weights, ctx)
    collector.capture(1, weights.flip(-1), ctx)
    collector.finish([0, 1])
    record = collector.records[0]
    for name, indices in keys.items():
        data = record["layers"][0][name]
        expected = weights[0, :, :, list(indices)]
        assert torch.equal(data["weights"], expected)
        assert torch.equal(data["mass"], expected.sum(-1))
        assert data["weights"].device.type == "cpu"
        assert not data["weights"].requires_grad
        assert data["layer_mass"] == pytest.approx(expected.sum(-1).mean().item())
        expected_step = sum(layer[name]["layer_mass"] for layer in record["layers"].values()) / 2
        assert record["step_mass"][name] == pytest.approx(expected_step)
    # CPU slices own their storage, not a view into the full attention tensor.
    snapshot = record["layers"][0][next(iter(keys))]["weights"].clone()
    weights.zero_()
    assert torch.equal(record["layers"][0][next(iter(keys))]["weights"], snapshot)


def test_empty_targets_and_disk_sink(tmp_path):
    collector = AttentionCollector(DirectorySink(tmp_path))
    ctx = context("text", previous=())
    collector.begin(ctx)
    collector.capture(0, torch.ones(1, 2, 1, 4) / 4, ctx)
    collector.finish([0])
    assert collector.records == []
    record = torch.load(tmp_path / "step_000002.pt", weights_only=True)
    assert record["layers"][0]["TL"]["weights"].shape == (2, 1, 0)
    assert record["step_mass"]["TL"] == 0
    with pytest.raises(FileExistsError):
        DirectorySink(tmp_path)(record)


@pytest.mark.parametrize("phase,gamma_name,positions", [
    ("latent", "gamma_lv", [0, 1]), ("text", "gamma_tl", [2])])
@pytest.mark.parametrize("gamma", [-3.0, 3.0])
def test_bias_mass_monotonicity(phase, gamma_name, positions, gamma):
    baseline = call(InterventionConfig(), context(phase))[1]
    changed = call(InterventionConfig(**{gamma_name: gamma}), context(phase))[1]
    before, after = baseline[..., positions].sum(-1), changed[..., positions].sum(-1)
    assert torch.all(after > before) if gamma > 0 else torch.all(after < before)
    torch.testing.assert_close(changed.sum(-1), torch.ones_like(changed.sum(-1)))


@pytest.mark.parametrize("phase,option,indices", [
    ("latent", "mask_lv", [0, 1]), ("text", "mask_tl", [2])])
def test_masking(phase, option, indices):
    weights = call(InterventionConfig(**{option: True}), context(phase))[1]
    assert torch.count_nonzero(weights[..., indices]) == 0
    assert torch.isfinite(weights).all()
    torch.testing.assert_close(weights.sum(-1), torch.ones_like(weights.sum(-1)))


@pytest.mark.parametrize("blocked", [float("-inf"), torch.finfo(torch.float32).min])
def test_original_causal_and_padding_mask_preserved(blocked):
    mask = torch.tensor([[[[0., blocked, 0., blocked]]]])
    result = call(InterventionConfig(gamma_lv=100.), mask=mask)[1]
    assert torch.count_nonzero(result[..., [1, 3]]) == 0
    assert torch.isfinite(result).all()


def test_all_keys_masked_fails():
    with pytest.raises(ValueError, match="every valid key"):
        call(InterventionConfig(mask_lv=True), context(visual=(0, 1, 2, 3)))


def test_layer_and_query_head_selection():
    base = call(InterventionConfig())[1]
    config = InterventionConfig(gamma_lv=2., target_layers=(1,), target_heads=(1, 3))
    assert torch.equal(call(config, layer=0)[1], base)
    changed = call(config, layer=1)[1]
    assert torch.equal(changed[:, [0, 2]], base[:, [0, 2]])
    assert not torch.equal(changed[:, [1, 3]], base[:, [1, 3]])


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_zero_bias_calls_original_exactly(dtype):
    original = Mock(wraps=eager_attention_forward)
    actual = call(InterventionConfig(), original=original, dtype=dtype)
    assert original.call_count == 1
    q, k, v = tensors(dtype)
    expected = eager_attention_forward(SimpleNamespace(num_key_value_groups=2, training=False), q, k, v, None, 8**-.5)
    for x, y in zip(actual, expected):
        assert torch.equal(x, y)


@pytest.mark.parametrize("ctx", [context("prefill"), context("text", previous=())])
def test_prefill_and_text_before_latents_are_untouched(ctx):
    original = Mock(wraps=eager_attention_forward)
    call(InterventionConfig(gamma_lv=5., gamma_tl=5., mask_lv=True, mask_tl=True), ctx, original=original)
    assert original.call_count == 1


def test_invalid_selections():
    with pytest.raises(ValueError):
        InterventionConfig(gamma_lv=float("inf"))
    with pytest.raises(ValueError):
        InterventionConfig(target_heads=(-1,))
    with pytest.raises(ValueError):
        InterventionConfig(target_heads=(4,)).validate_dimensions(2, 4)


@pytest.mark.parametrize('bad', [float('nan'), float('inf'), -float('inf')])
@pytest.mark.parametrize('raw', [False, True])
def test_nonfinite_attention_has_location_and_diagnostic(tmp_path, bad, raw):
    import json
    from experiments.attention_vqa.results import ResultSink
    collector = AttentionCollector(sink=ResultSink(tmp_path), save_raw=raw)
    ctx = context()
    collector.begin(ctx)
    weights = torch.full((1, 4, 1, 4), .25)
    weights[0, 2, 0, 0] = bad
    with pytest.raises(FloatingPointError, match='layer=0, path=LV'):
        collector.capture(0, weights, ctx)
    diagnostic = json.loads((tmp_path / 'numerical_error.json').read_text())
    assert diagnostic['nonfinite_head_query_indices'] == [[2, 0]]
    assert diagnostic['query_positions'] == [3]
    assert diagnostic['phase'] == 'latent'
    assert not (tmp_path / 'attention_statistics.jsonl').exists()
