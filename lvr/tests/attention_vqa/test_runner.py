import json
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
from transformers import LogitsProcessor, LogitsProcessorList

from experiments.attention_vqa import AttentionCollector
from experiments.attention_vqa import model_loader
from experiments.attention_vqa.model_loader import LoadedModel, validate_config
from experiments.attention_vqa.positions import StepContext
from experiments.attention_vqa.results import decode_result
from experiments.attention_vqa.run import (parse_args, experiment_configs, run_experiments,
                                           gpu_start, gpu_finish, prepare_inputs, main)
from test_runtime import tiny_model, inputs, ForceTokens


class FakeProcessor:
    tokenizer = SimpleNamespace(convert_tokens_to_ids=lambda token: {"<|lvr_start|>": 10, "<|lvr_end|>": 13}[token])

    def batch_decode(self, sequences, skip_special_tokens=False, **kwargs):
        labels = {10: "<|lvr_start|>", 11: "hidden", 12: "<answer>yes</answer>", 31: "<eos>"}
        return [" ".join(labels.get(int(x), str(int(x))) for x in seq
                         if not (skip_special_tokens and int(x) in (10, 31))) for seq in sequences]


def args_for(tmp_path, extra=()):
    return parse_args(["--image", "synthetic.png", "--question", "What is shown?",
                       "--output_dir", str(tmp_path / "output"), "--device", "cpu", "--dtype", "fp32",
                       "--lvr_steps", "2", "--max_new_tokens", "10", *extra])


def loaded_model():
    return LoadedModel(tiny_model(), FakeProcessor(), torch.device("cpu"),
                       {"source": "random-config-test", "dependencies": model_loader.dependency_versions()})


def test_cli_and_presets(tmp_path):
    args = args_for(tmp_path, ["--gamma_lv", "-2", "--mask_tl", "--target_layers", "0,1",
                              "--target_heads", "none", "--save_raw_attention"])
    name, config = experiment_configs(args)[0]
    assert name == "custom" and config.gamma_lv == -2 and config.mask_tl
    assert config.target_layers == (0, 1) and config.target_heads == ()
    assert args.save_raw_attention
    args = args_for(tmp_path, ["--presets", "baseline", "lv_boost", "tl_boost", "dual_boost"])
    assert [(c.gamma_lv, c.gamma_tl) for _, c in experiment_configs(args)] == [(0, 0), (1, 0), (0, 1), (1, 1)]


@pytest.mark.parametrize("extra", [["--gamma_lv", "nan"], ["--lvr_steps", "-1"],
    ["--target_heads", "1,1"], ["--max_new_tokens", "0"], ["--seed", "-1"],
    ["--presets", "baseline", "--gamma_tl", "1"], ["--presets", "baseline", "baseline"]])
def test_cli_rejects_invalid(tmp_path, extra):
    with pytest.raises(SystemExit):
        args_for(tmp_path, extra)


def test_config_aliases_preserve_architecture():
    config = tiny_model().config
    del config.hidden_size
    aliases = validate_config(config)
    assert aliases == ["hidden_size"] and config.hidden_size == config.text_config.hidden_size
    config.hidden_size += 1
    with pytest.raises(ValueError, match="Conflicting"):
        validate_config(config)


@pytest.mark.parametrize("field,value", [("lvr_head", None), ("latent_end_token", None),
                                         ("loss_lvr_fct", "unknown"), ("lvr_start_id", 999)])
def test_invalid_model_config(field, value):
    config = tiny_model().config
    setattr(config, field, value)
    with pytest.raises(ValueError):
        validate_config(config)


@pytest.mark.parametrize("local", [False, True])
def test_mock_loader_revision_and_no_head_mutation(monkeypatch, tmp_path, local):
    model = tiny_model(head=True)
    config = model.config
    config._commit_hash = "abcdef123456"
    if local:
        (tmp_path / "config.json").write_text(config.to_json_string())
    source = str(tmp_path) if local else "vincentleebang/LVR-7B"
    auto_config = Mock(return_value=config)
    auto_processor = Mock(return_value=FakeProcessor())
    weights = Mock(return_value=(model, {"missing_keys": [], "unexpected_keys": []}))
    monkeypatch.setattr(model_loader.AutoConfig, "from_pretrained", auto_config)
    monkeypatch.setattr(model_loader.AutoProcessor, "from_pretrained", auto_processor)
    monkeypatch.setattr(type(model), "from_pretrained", weights)
    loaded = model_loader.load_model(source, dtype="fp32", device="cpu", revision="main", local_files_only=True)
    assert loaded.model is model and loaded.model.config.lvr_head is True
    assert weights.call_count == 1
    kw = weights.call_args.kwargs
    assert kw["attn_implementation"] == "eager" and kw["torch_dtype"] == torch.float32
    assert kw["device_map"] == {"": "cpu"} and kw["local_files_only"]
    assert loaded.metadata["resolved_revision"] == "abcdef123456"
    if local:
        assert "local_config_sha256" in loaded.metadata and "revision" not in kw
    else:
        assert kw["revision"] == "abcdef123456"
        assert auto_processor.call_args.kwargs["revision"] == "abcdef123456"


def test_mock_loader_rejects_missing_weights(monkeypatch):
    model = tiny_model()
    monkeypatch.setattr(model_loader.AutoConfig, "from_pretrained", Mock(return_value=model.config))
    monkeypatch.setattr(type(model), "from_pretrained", Mock(return_value=(model, {"missing_keys": ["lvr_head.weight"]})))
    with pytest.raises(ValueError, match="exactly"):
        model_loader.load_model("test/model", device="cpu", dtype="fp32")


def test_cpu_quantization_rejected_before_loading(monkeypatch):
    config = Mock(side_effect=AssertionError("must not access checkpoint"))
    monkeypatch.setattr(model_loader.AutoConfig, "from_pretrained", config)
    with pytest.raises(ValueError, match="CUDA"):
        model_loader.load_model("test/model", device="cpu", quantization="4bit")
    config.assert_not_called()


@pytest.mark.parametrize("dtype,expected", [("bf16", torch.bfloat16), ("fp16", torch.float16), ("fp32", torch.float32)])
def test_4bit_loader_options_without_gpu_execution(monkeypatch, dtype, expected):
    from contextlib import nullcontext
    model = tiny_model()
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 1)
    monkeypatch.setattr(torch.cuda, "device", lambda target: nullcontext())
    monkeypatch.setattr(torch.cuda, "is_bf16_supported", lambda: True)
    monkeypatch.setattr(model_loader.AutoConfig, "from_pretrained", Mock(return_value=model.config))
    monkeypatch.setattr(model_loader.AutoProcessor, "from_pretrained", Mock(return_value=FakeProcessor()))
    quant = Mock(return_value="mock quantization config")
    monkeypatch.setattr(model_loader, "BitsAndBytesConfig", quant)
    weights = Mock(return_value=(model, {}))
    monkeypatch.setattr(type(model), "from_pretrained", weights)
    result = model_loader.load_model("test/model", device="cuda:0", dtype=dtype, quantization="4bit")
    quant.assert_called_once_with(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                                  bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=expected)
    assert weights.call_args.kwargs["quantization_config"] == "mock quantization config"
    assert weights.call_args.kwargs["device_map"] == {"": "cuda:0"}
    assert result.metadata["dtype"] == dtype and result.metadata["quantization"] == "4bit"


def test_runner_failure_restores_rope_and_session(tmp_path):
    loaded = loaded_model()
    class Fail(LogitsProcessor):
        def __call__(self, input_ids, scores):
            raise RuntimeError("generation failed")
    with pytest.raises(RuntimeError, match="generation failed"):
        run_experiments(loaded, inputs(), args_for(tmp_path), logits_processor=LogitsProcessorList([Fail()]))
    assert loaded.model.model.rope_deltas is None
    assert "forward" not in loaded.model.__dict__


def test_first_answer_predicted_by_latent_before_tl_intervention(tmp_path):
    class EarlyAnswer(LogitsProcessor):
        def __call__(self, input_ids, scores):
            tokens = [10, 11, 11, 12, 12, 12, 12, 12, 12, 12]
            output = torch.full_like(scores, -torch.inf)
            output[:, tokens[input_ids.shape[1] - 8]] = 0
            return output
    args = args_for(tmp_path, ["--presets", "tl_boost"])
    result = run_experiments(loaded_model(), inputs(), args,
                            logits_processor=LogitsProcessorList([EarlyAnswer()]))[0]
    timing = result["answer_timing"]
    assert timing["first_answer_generated_index"] == 3
    assert timing["predicting_query_position"] == 10
    assert timing["predicting_query_is_latent"]
    assert not timing["tl_applied_before_or_on_first_answer_query"]
    assert result["intervention_counts"]["TL"]["queries"] > 0


def test_decode_alignment_not_prediction_step():
    # Prompt length 2. Position 3 is a feedback INPUT; remove generated index 1,
    # not index 2 (the token predicted by that forward).
    result = decode_result(FakeProcessor(), torch.tensor([[1, 2, 10, 11, 12, 31]]), 2, [3])
    assert result["generated_token_ids"] == [10, 11, 12, 31]
    assert result["visible_token_ids"] == [10, 12, 31]
    assert "hidden" not in result["decoded_text_without_latent_ids"]
    assert result["predicted_answer"] == "yes" and result["answer_parse_method"] == "answer_tag"
    assert result["latent_token_count"] == 1 and result["text_token_count"] == 3


@pytest.mark.parametrize("raw", [False, True])
def test_presets_independent_and_serializable(tmp_path, raw):
    loaded = loaded_model()
    args = args_for(tmp_path, ["--presets", "baseline", "lv_boost", "tl_boost", "dual_boost"] +
                    (["--save_raw_attention"] if raw else []))
    data = inputs()
    results = run_experiments(loaded, data, args, prompt="synthetic template",
                              logits_processor=LogitsProcessorList([ForceTokens()]))
    assert loaded.model.model.rope_deltas is None
    assert "forward" not in loaded.model.__dict__
    for result in results:
        assert result["latent_positions"] == [9, 10, 14, 15]
        assert result["latent_generated_indices"] == [1, 2, 6, 7]
        assert result["latent_token_count"] == 4 and result["text_token_count"] == 6
        assert result["forward_counts"] == {"prefill": 1, "latent": 4, "text": 5}
        assert result["gpu_memory"]["peak_allocated_bytes"] is None
        assert result["inference_seconds"] > 0
        assert bool(result["raw_attention_artifacts"]) == raw
        path = tmp_path / "output" / result["experiment"]
        assert json.loads((path / "result.json").read_text())["latent_positions"] == [9, 10, 14, 15]
        records = [json.loads(line) for line in (path / "attention_statistics.jsonl").read_text().splitlines()]
        assert len(records) == 10 and records[0]["step"] == 0 and records[0]["phase"] == "prefill"
        if raw:
            artifact = torch.load(path / result["raw_attention_artifacts"][2], weights_only=True)
            assert "weights" in artifact["layers"][0]["LV"]
        counts = result["intervention_counts"]
        assert counts["LV"]["queries"] == (4 if result["experiment"] in ("lv_boost", "dual_boost") else 0)
        assert counts["TL"]["queries"] == (4 if result["experiment"] in ("tl_boost", "dual_boost") else 0)
        assert result["attention_statistics"]["LL"]["mean_mass"] == pytest.approx(
            result["attention_statistics"]["LL_previous"]["mean_mass"] + result["attention_statistics"]["LL_self"]["mean_mass"])
    # Running baseline again AFTER interventions must match the first baseline.
    args.output_dir = str(tmp_path / "repeat")
    args.presets = ["baseline"]
    again = run_experiments(loaded, data, args, logits_processor=LogitsProcessorList([ForceTokens()]))[0]
    assert again["attention_statistics"] == results[0]["attention_statistics"]
    assert again["generated_token_ids"] == results[0]["generated_token_ids"]
    with pytest.raises(FileExistsError):
        run_experiments(loaded, data, args)


class NoLatent(LogitsProcessor):
    def __call__(self, input_ids, scores):
        result = torch.full_like(scores, -torch.inf)
        result[:, 12] = 0
        return result


def test_no_latent_status_and_statistics(tmp_path):
    args = args_for(tmp_path, ["--presets", "dual_boost"])
    with pytest.warns(UserWarning) as emitted:
        result = run_experiments(loaded_model(), inputs(), args,
                                 logits_processor=LogitsProcessorList([NoLatent()]))[0]
    assert any("no_latent_mode" in str(w.message) for w in emitted)
    assert not result["entered_latent_mode"] and result["latent_token_count"] == 0
    assert result["attention_statistics"]["LV"]["mean_mass"] is None
    assert result["status"]["target_query_counts"] == {"LV": 0, "TL": 0}
    assert result["intervention_counts"]["TL"]["queries"] == 0


def test_cpu_gpu_metrics_do_not_call_cuda(monkeypatch):
    fail = Mock(side_effect=AssertionError("CPU run accessed CUDA metrics"))
    monkeypatch.setattr(torch.cuda, "synchronize", fail)
    monkeypatch.setattr(torch.cuda, "reset_peak_memory_stats", fail)
    assert gpu_start(torch.device("cpu")) is None
    assert gpu_finish(torch.device("cpu"), None)["available"] is False
    fail.assert_not_called()


def test_mass_only_collector_omits_raw_weights():
    context = StepContext(1, "text", (3,), (12,), "token_embedding", (0, 1), (), None)
    collector = AttentionCollector(save_raw=False)
    collector.begin(context)
    collector.capture(0, torch.ones(1, 2, 1, 4) / 4, context)
    collector.finish([0])
    data = collector.records[0]["layers"][0]["TV"]
    assert "weights" not in data and torch.equal(data["mass"], torch.tensor([[.5], [.5]]))


def test_prepare_inputs_preserves_official_call_pattern(monkeypatch, tmp_path):
    import sys
    path = tmp_path / "image.png"
    path.write_bytes(b"synthetic placeholder; vision helper is mocked")
    vision = Mock(return_value=(["image"], None))
    monkeypatch.setitem(sys.modules, "qwen_vl_utils", SimpleNamespace(process_vision_info=vision))
    batch = Mock()
    batch.to.return_value = {"input_ids": torch.tensor([[1, 2]])}
    processor = Mock(return_value=batch)
    processor.apply_chat_template.return_value = "official template"
    data, prompt = prepare_inputs(processor, path, "question", torch.device("cpu"))
    assert prompt == "official template"
    processor.apply_chat_template.assert_called_once_with(
        [{"role": "user", "content": [{"type": "image", "image": str(path)},
                                       {"type": "text", "text": "question"}]}],
        tokenize=False, add_generation_prompt=True)
    processor.assert_called_once_with(text=[prompt], images=["image"], videos=None, padding=True, return_tensors="pt")


def test_main_loads_model_only_once(monkeypatch, tmp_path):
    from experiments.attention_vqa import run
    image = tmp_path / "image.png"
    image.touch()
    loader = Mock(return_value=loaded_model())
    monkeypatch.setattr(run, "load_model", loader)
    monkeypatch.setattr(run, "prepare_inputs", Mock(return_value=(inputs(), "prompt")))
    execute = Mock(return_value=[])
    monkeypatch.setattr(run, "run_experiments", execute)
    main(["--image", str(image), "--question", "test", "--output_dir", str(tmp_path / "runs"),
          "--presets", "baseline", "lv_boost", "tl_boost", "dual_boost"])
    loader.assert_called_once()
    assert execute.call_args.args[2].presets == ["baseline", "lv_boost", "tl_boost", "dual_boost"]


def test_runner_explicit_greedy_overrides_checkpoint_sampling(tmp_path, monkeypatch):
    loaded = loaded_model()
    loaded.model.generation_config.do_sample = True
    original = loaded.model.generate
    observed = []
    def generate_spy(*args, **kwargs):
        assert kwargs['do_sample'] is False
        assert kwargs['use_model_defaults'] is False
        prepared, _ = loaded.model._prepare_generation_config(
            kwargs['generation_config'], use_model_defaults=kwargs['use_model_defaults'],
            do_sample=kwargs['do_sample'])
        observed.append(prepared.do_sample)
        return original(*args, **kwargs)
    monkeypatch.setattr(loaded.model, 'generate', generate_spy)
    run_experiments(loaded, inputs(), args_for(tmp_path),
                    logits_processor=LogitsProcessorList([ForceTokens()]))
    assert observed == [False]
