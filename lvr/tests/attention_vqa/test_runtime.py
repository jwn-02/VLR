from types import MethodType

import pytest
import torch
from transformers import Qwen2_5_VLConfig, LogitsProcessor, LogitsProcessorList
from transformers.models.qwen2_5_vl import modeling_qwen2_5_vl as hf

from experiments.attention_vqa import AttentionSession, AttentionCollector, InterventionConfig
from src.model.qwen_lvr_model import QwenWithLVR
from src.train.monkey_patch_forward_lvr import (
    qwen2_5_mixed_modality_forward_lvr_inference,
    qwen2_5_mixed_modality_forward_lvr_with_head_inference,
)


def tiny_model(head=False):
    torch.manual_seed(42)
    config = Qwen2_5_VLConfig(
        text_config={"vocab_size": 32, "hidden_size": 32, "intermediate_size": 48,
                     "num_hidden_layers": 2, "num_attention_heads": 4,
                     "num_key_value_heads": 2, "max_position_embeddings": 128,
                     "rope_scaling": {"rope_type": "default", "mrope_section": [1, 1, 2]},
                     "pad_token_id": 0, "bos_token_id": 1, "eos_token_id": 31},
        vision_config={"depth": 1, "hidden_size": 16, "intermediate_size": 32,
                       "num_heads": 2, "out_hidden_size": 32, "patch_size": 14,
                       "temporal_patch_size": 2, "spatial_merge_size": 2,
                       "fullatt_block_indexes": [0]},
        image_token_id=6, video_token_id=8, vision_start_token_id=5,
        vision_end_token_id=7, lvr_head=head, lvr_head_type="simple",
        latent_end_token=False, loss_lvr_fct="mse", lvr_start_id=10,
        lvr_end_id=13, lvr_id=14,
    )
    # Existing LVR heads read legacy top-level text fields. Real legacy LVR
    # checkpoint configs carry these; preserve them in this synthetic config.
    config.hidden_size = config.text_config.hidden_size
    config.intermediate_size = config.text_config.intermediate_size
    config.hidden_act = config.text_config.hidden_act
    config._attn_implementation = "eager"
    model = QwenWithLVR(config).eval()
    model.generation_config.pad_token_id = 0
    model.generation_config.eos_token_id = 31
    return model


def inputs():
    # A synthetic image: 4x4 patches -> 2x2 merged visual positions.
    return {"input_ids": torch.tensor([[2, 5, 6, 6, 6, 6, 7, 3]]),
            "attention_mask": torch.ones(1, 8, dtype=torch.long),
            "pixel_values": torch.randn(16, 3 * 2 * 14 * 14),
            "image_grid_thw": torch.tensor([[1, 4, 4]])}


class ForceTokens(LogitsProcessor):
    def __call__(self, input_ids, scores):
        tokens = [10, 11, 11, 11, 12, 10, 11, 11, 11, 12]
        result = torch.full_like(scores, -torch.inf)
        result[:, tokens[input_ids.shape[1] - 8]] = 0
        return result


def generate(model, data, **kwargs):
    return model.generate(**data, decoding_strategy="steps", lvr_steps=[2],
                          max_new_tokens=10, do_sample=False, use_cache=True,
                          return_dict_in_generate=True, output_logits=True,
                          logits_processor=LogitsProcessorList([ForceTokens()]), **kwargs)


@pytest.mark.parametrize("head", [False, True])
def test_existing_generation_loop_zero_bias_and_extraction(head):
    model, data = tiny_model(head), inputs()
    fn = (qwen2_5_mixed_modality_forward_lvr_with_head_inference if head
          else qwen2_5_mixed_modality_forward_lvr_inference)
    # Baseline uses the existing inference function, without instrumentation.
    model.forward = MethodType(fn, model)
    saved_forward = model.forward
    saved_eager = hf.eager_attention_forward
    with torch.inference_mode():
        baseline = generate(model, data, output_attentions=True)
    with AttentionSession(model, data["input_ids"]) as session:
        actual = generate(model, data)
    assert model.forward is saved_forward
    assert hf.eager_attention_forward is saved_eager
    assert torch.equal(actual.sequences, baseline.sequences)
    for a, b in zip(actual.logits, baseline.logits):
        assert torch.equal(a, b)
    assert actual.attentions is None
    for layer in range(2):
        for a, b in zip(actual.past_key_values[layer], baseline.past_key_values[layer]):
            assert torch.equal(a, b)
    assert session.tracker.latents == [9, 10, 14, 15]
    records = session.collector.records
    assert [r["phase"] for r in records] == [
        "prefill", "text", "latent", "latent", "text", "text", "text", "latent", "latent", "text"]
    assert records[1]["input_token_ids"] == (10,)
    assert records[1]["input_kind"] == "token_embedding"
    assert records[2]["input_token_ids"] == (11,)
    assert records[2]["input_kind"] == "hidden_state_feedback"
    assert records[7]["latent_segment"] == 1
    assert records[0]["layers"] == {}
    for record in records[1:]:
        for layer, paths in record["layers"].items():
            original = baseline.attentions[record["step"]][layer][0]
            for values in paths.values():
                assert torch.equal(values["weights"], original[..., list(values["key_positions"])])


def test_real_decoder_intervention_and_vision_exclusion(monkeypatch):
    model, data = tiny_model(), inputs()
    original = hf.eager_attention_forward
    vision_weights = []

    def spy(module, *args, **kwargs):
        result = original(module, *args, **kwargs)
        if isinstance(module, hf.Qwen2_5_VLVisionAttention):
            vision_weights.append(result[1].detach().clone())
        return result

    monkeypatch.setattr(hf, "eager_attention_forward", spy)
    with AttentionSession(model, data["input_ids"]) as baseline:
        generate(model, data)
    baseline_vision = list(vision_weights)
    vision_weights.clear()
    with AttentionSession(model, data["input_ids"], config=InterventionConfig(mask_lv=True, mask_tl=True)) as masked:
        generate(model, data)
    assert baseline_vision and len(vision_weights) == len(baseline_vision)
    assert all(torch.equal(a, b) for a, b in zip(vision_weights, baseline_vision))
    for record in masked.collector.records[1:]:
        path = "LV" if record["phase"] == "latent" else "TL"
        for layer in record["layers"].values():
            assert torch.count_nonzero(layer[path]["weights"]) == 0
    assert baseline.collector.records[2]["step_mass"]["LV"] > 0
    assert baseline.collector.records[4]["step_mass"]["TL"] > 0


def test_exception_restores_patch_and_discards_pending(monkeypatch):
    model, data = tiny_model(), inputs()
    eager, forward = hf.eager_attention_forward, model.forward.__func__
    collector = AttentionCollector()

    def fail(*args):
        raise RuntimeError("deliberate capture failure")

    monkeypatch.setattr(collector, "capture", fail)
    with pytest.raises(RuntimeError, match="deliberate"):
        with AttentionSession(model, data["input_ids"], collector=collector):
            generate(model, data)
    assert hf.eager_attention_forward is eager
    assert "forward" not in model.__dict__
    assert model.forward.__func__ is forward
    assert collector.pending is None and collector.records == []
    # Lock is released; a new session can run successfully.
    with AttentionSession(model, data["input_ids"]):
        generate(model, data)


def test_body_exception_and_nested_context_restore():
    model, data = tiny_model(), inputs()
    eager = hf.eager_attention_forward
    with pytest.raises(RuntimeError, match="body failure"):
        with AttentionSession(model, data["input_ids"]):
            with pytest.raises(RuntimeError, match="nested"):
                with AttentionSession(model, data["input_ids"]):
                    pass
            raise RuntimeError("body failure")
    assert hf.eager_attention_forward is eager


def test_output_attention_accumulation_rejected():
    model, data = tiny_model(), inputs()
    with AttentionSession(model, data["input_ids"]):
        with pytest.raises(ValueError, match="collector"):
            generate(model, data, output_attentions=True)
