import csv
from copy import deepcopy
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from experiments.attention_vqa.benchmarks import load_samples, score_sample
from experiments.attention_vqa.benchmarks.mmvp import choice
from experiments.attention_vqa.benchmark_manifest import make_manifest
from experiments.attention_vqa.benchmark_summary import build_summary
from experiments.attention_vqa.evaluate import evaluate, parse_args, read_records
from experiments.attention_vqa.results import write_json
from experiments.attention_vqa.run import experiment_configs


def ocr_fixture(tmp_path):
    rows = [{"id": str(i), "image_path": f"{i}.jpg", "question": f"question {i}",
             "answers": ["Hello", "world"], "dataset_name": "IIIT5K", "type": "Regular Text Recognition"}
            for i in range(4)]
    path = tmp_path / "OCRBench.json"
    path.write_text(json.dumps(rows))
    return path


def mmvp_fixture(tmp_path):
    path = tmp_path / "Questions.csv"
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=["Index", "Question", "Options", "Correct Answer"])
        writer.writeheader()
        for i in (3, 1, 4, 2):  # Pair identity must survive annotation row reordering.
            writer.writerow({"Index": i, "Question": "Where?", "Options": "(a) left\n(b) right",
                             "Correct Answer": "(a)" if i % 2 else "(b)"})
    return path


def cli(tmp_path, benchmark="ocrbench", extra=()):
    annotation = ocr_fixture(tmp_path) if benchmark == "ocrbench" else mmvp_fixture(tmp_path)
    return parse_args(["--benchmark", benchmark, "--annotations", str(annotation),
                       "--image_root", str(tmp_path), "--output_dir", str(tmp_path / "run"),
                       "--device", "cpu", "--dtype", "fp32", *extra])


def mock_result(sample, active=True, correct=True, limited=False, apply_tl=True):
    answer = ("Hello" if correct else "wrong") if sample["benchmark"] == "ocrbench" else (
        sample["answers"][0] if correct else ("b" if sample["answers"][0] == "a" else "a"))
    return {"predicted_answer": answer, "visible_text": answer, "generated_token_ids": [10, 11],
            "entered_latent_mode": active, "latent_token_count": int(active), "text_token_count": 2 - int(active),
            "answer_parse_method": "full_visible_text_fallback", "inference_seconds": 1.,
            "gpu_memory": {"peak_allocated_bytes": None},
            "status": {"length_limited": limited, "target_query_counts": {"LV": int(active), "TL": int(active)}},
            "intervention_counts": {p: {"queries": int(active and apply_tl), "layer_calls": int(active and apply_tl)}
                                    for p in ("LV", "TL")},
            "attention_statistics": {p: {"mean_mass": .2 if active or p == "TV" else None} for p in ("LV", "TL", "TV", "LL")},
            "answer_timing": {"predicting_query_position": 5, "tl_applied_before_or_on_first_answer_query": False},
            "raw_attention_artifacts": [], "attention_statistics_path": "attention_statistics.jsonl"}


def mock_infer(loaded, sample, config, name, directory, args):
    result = mock_result(sample, active=int(sample["sample_id"]) % 2 == 0,
                         correct=name == "baseline", limited=sample["sample_id"] == "0",
                         apply_tl=bool(config.gamma_tl or config.mask_tl))
    path = directory / name
    path.mkdir()
    write_json(path / "result.json", result)
    return result


def loader_mock():
    return Mock(return_value=SimpleNamespace(metadata={"source": "mock", "revision": "fixed"}))


@pytest.mark.parametrize("prediction,expected", [("HELLO!", True), ("a world here", True), ("H", False), ("wrong", False)])
def test_ocr_official_matching(tmp_path, prediction, expected):
    sample = load_samples("ocrbench", ocr_fixture(tmp_path), tmp_path)[0]
    assert score_sample(sample, prediction)["correct"] == expected


def test_ocr_normalization_exact(tmp_path):
    sample = load_samples("ocrbench", ocr_fixture(tmp_path), tmp_path)[0]
    sample["answers"] = ["A\nB"]
    assert score_sample(sample, "a b")["correct"]
    assert not score_sample(sample, "a  b")["correct"]  # no generic whitespace collapse
    sample["dataset_name"] = "HME100k"
    sample["answers"] = ["X + Y"]
    assert score_sample(sample, "Result: X+\nY")["correct"]
    assert not score_sample(sample, "x+y")["correct"]  # math case preserved


def test_mmvp_parser_pairs_and_external_judgments(tmp_path):
    samples = load_samples("mmvp", mmvp_fixture(tmp_path), tmp_path)
    assert [s["sample_id"] for s in samples] == ["1", "2", "3", "4"]
    assert [s["pair_id"] for s in samples] == ["0", "0", "1", "1"]
    assert samples[0]["image"].endswith("1.jpg")
    for answer in ("A", "(a)", "Answer: A", "left"):
        assert score_sample(samples[0], answer)["correct"]
    assert choice("A cat might be on either side") is None
    assert choice("(a) or (b)") is None
    assert score_sample(samples[0], "unstructured free text", "yes")["correct"]
    assert score_sample(samples[0], "unstructured free text")["parsing_failed"]


def test_manifest_reproducible_and_pair_preserving(tmp_path):
    path = mmvp_fixture(tmp_path)
    samples = load_samples("mmvp", path, tmp_path)
    one = make_manifest(samples, "mmvp", path, tmp_path, 7, 2)
    assert one == make_manifest(samples, "mmvp", path, tmp_path, 7, 2)
    assert len({s["pair_id"] for s in one["samples"]}) == 1
    with pytest.raises(ValueError, match="even"):
        make_manifest(samples, "mmvp", path, tmp_path, 7, 3)
    with pytest.raises(ValueError):
        make_manifest(samples, "mmvp", path, tmp_path, 7, 100)


def test_all_presets_and_custom_args(tmp_path):
    args = cli(tmp_path, extra=["--presets", "baseline", "lv_boost", "tl_boost", "dual_boost",
                               "lv_suppression", "tl_suppression", "lv_masking", "tl_masking"])
    configs = dict(experiment_configs(args))
    assert configs["lv_suppression"].gamma_lv == -1
    assert configs["tl_masking"].mask_tl
    args = cli(tmp_path, extra=["--gamma_lv", "2.5", "--gamma_tl", "-0.5", "--target_layers", "0,1"])
    assert experiment_configs(args)[0][1].target_layers == (0, 1)


def test_eval_manifest_reuse_resume_flips_and_artifacts(tmp_path):
    args = cli(tmp_path, extra=["--presets", "baseline", "dual_boost"])
    loader = loader_mock()
    infer = Mock(side_effect=mock_infer)
    summary = evaluate(args, loader=loader, infer=infer)
    loader.assert_called_once()
    assert infer.call_count == 8
    base = summary["experiments"]["baseline"]
    assert base["all_samples"]["benchmark_accuracy"] == 1
    assert base["all_samples"]["latent_activation_rate"] == .5
    assert base["latent_active_samples"]["planned_samples"] == 2
    assert summary["experiments"]["dual_boost"]["baseline_answer_flips"]["correct_to_incorrect"] == 4
    assert (tmp_path / "run/summary.csv").exists()
    assert (tmp_path / "run/summary.json").exists()
    records = {}
    for name in ("baseline", "dual_boost"):
        records[name] = read_records(tmp_path / f"run/{name}/results.jsonl")
        for row in records[name]:
            assert (tmp_path / "run" / row["artifact_dir"] / "result.json").exists()
    assert [(r["sample_id"], r["sample"]["seed"]) for r in records["baseline"]] == [
        (r["sample_id"], r["sample"]["seed"]) for r in records["dual_boost"]]
    assert len(read_records(tmp_path / "run/baseline/length_limited.jsonl")) == 1
    args.resume = True
    never = Mock(side_effect=AssertionError("must not load/infer on completed resume"))
    again = evaluate(args, loader=never, infer=never)
    assert again == summary
    never.assert_not_called()
    args.seed += 1
    with pytest.raises(ValueError, match="mismatch"):
        evaluate(args, loader=never, infer=never)


def test_failure_record_and_retry_new_attempt(tmp_path):
    args = cli(tmp_path)
    def fail_one(loaded, sample, config, name, directory, settings):
        if sample["sample_id"] == "1":
            raise RuntimeError("mock OOM")
        return mock_infer(loaded, sample, config, name, directory, settings)
    partial = evaluate(args, loader=loader_mock(), infer=fail_one)
    metrics = partial["experiments"]["baseline"]["all_samples"]
    assert metrics["failed_samples"] == 1 and metrics["benchmark_accuracy"] is None
    assert metrics["accuracy_all_planned"] == .75
    args.resume = True
    skipped = Mock(side_effect=AssertionError("failed sample must require explicit retry"))
    evaluate(args, loader=skipped, infer=skipped)
    args.retry_failed = True
    infer = Mock(side_effect=mock_infer)
    recovered = evaluate(args, loader=loader_mock(), infer=infer)
    assert infer.call_count == 1
    assert recovered["experiments"]["baseline"]["all_samples"]["benchmark_accuracy"] == 1
    records = read_records(tmp_path / "run/baseline/results.jsonl")
    retry = [r for r in records if r["sample_id"] == "1"]
    assert [r["status"] for r in retry] == ["failed", "success"]
    assert retry[-1]["attempt"] == 2


def test_interrupt_recovers_result_before_journal_append(tmp_path):
    args = cli(tmp_path)
    def interrupt(*items):
        mock_infer(*items)
        raise KeyboardInterrupt()
    with pytest.raises(KeyboardInterrupt):
        evaluate(args, loader=loader_mock(), infer=interrupt)
    args.resume = True
    infer = Mock(side_effect=mock_infer)
    result = evaluate(args, loader=loader_mock(), infer=infer)
    assert infer.call_count == 3  # first complete result is recovered from disk
    assert result["experiments"]["baseline"]["all_samples"]["completed_samples"] == 4


def test_truncated_jsonl_repaired_only_at_tail(tmp_path):
    path = tmp_path / "records.jsonl"
    path.write_bytes(b'{"a": 1}\n{"broken":')
    with pytest.warns(UserWarning):
        assert read_records(path, repair=True) == [{"a": 1}]
    assert path.read_bytes() == b'{"a": 1}\n'
    path.write_bytes(b'broken\n{"a":1}\n')
    with pytest.raises(ValueError, match="Corrupt"):
        read_records(path, repair=True)


def test_official_pair_and_external_regrade(tmp_path):
    args = cli(tmp_path, "mmvp")
    def infer(loaded, sample, config, name, directory, settings):
        result = mock_result(sample, correct=sample["sample_id"] != "2")
        (directory / name).mkdir()
        write_json(directory / name / "result.json", result)
        return result
    summary = evaluate(args, loader=loader_mock(), infer=infer)
    stats = summary["experiments"]["baseline"]["all_samples"]
    assert stats["accuracy_all_planned"] == .75
    assert stats["mmvp_pairs"]["accuracy_all_planned"] == .5
    assert stats["benchmark_accuracy"] == .5
    judgments = tmp_path / "grades.jsonl"
    judgments.write_text("\n".join(json.dumps({"experiment": "baseline", "sample_id": str(i), "grade": "yes"}) for i in range(1, 5)))
    args.summarize_only, args.mmvp_judgments = True, str(judgments)
    never = Mock(side_effect=AssertionError("no model loading during regrade"))
    regraded = evaluate(args, loader=never)
    assert regraded["experiments"]["baseline"]["all_samples"]["benchmark_accuracy"] == 1
    assert regraded["experiments"]["baseline"]["scorers"] == ["mmvp_external_judgment"]
    assert (tmp_path / "run/baseline/scored_results.jsonl").exists()


def test_four_flip_outcomes_and_parsing_failure(tmp_path):
    args = cli(tmp_path, extra=["--presets", "baseline", "lv_boost"])
    def infer(loaded, sample, config, name, directory, settings):
        index = int(sample["sample_id"])
        correct = index in ((0, 1) if name == "baseline" else (0, 2))
        result = mock_result(sample, active=False, correct=correct)
        if index == 3:
            result["visible_text"] = ""
        return result
    result = evaluate(args, loader=loader_mock(), infer=infer)
    stats = result["experiments"]["lv_boost"]
    assert all(stats["baseline_answer_flips"][key] == 1 for key in
               ("correct_to_correct", "correct_to_incorrect", "incorrect_to_correct", "incorrect_to_incorrect"))
    assert stats["all_samples"]["answer_parsing_failure_rate"] == .25
    assert stats["all_samples"]["planned_samples"] == 4
    assert stats["latent_active_samples"]["planned_samples"] == 0


@pytest.mark.parametrize("preset", ["tl_boost", "path_tl_boost", "random_path_dual_boost"])
def test_benchmark_runner_real_attention_session(tmp_path, monkeypatch, preset):
    from transformers import LogitsProcessorList
    from test_runner import loaded_model
    from test_runtime import inputs, ForceTokens
    from experiments.attention_vqa import evaluate as module
    from experiments.attention_vqa.run import run_experiments
    args = cli(tmp_path, extra=["--presets", "baseline", preset, "--num_samples", "1",
                                "--lvr_steps", "2", "--max_new_tokens", "10"])
    loaded = loaded_model()
    monkeypatch.setattr(module, "prepare_inputs", lambda *a: (inputs(), "synthetic"))
    monkeypatch.setattr(module, "run_experiments", lambda *a, **kw: run_experiments(
        *a, **kw, logits_processor=LogitsProcessorList([ForceTokens()])))
    loader = Mock(return_value=loaded)
    summary = evaluate(args, loader=loader)
    loader.assert_called_once()
    assert summary["experiments"][preset]["all_samples"]["intervention_coverage"]["TL"]["applied_queries"] == 4
    assert "forward" not in loaded.model.__dict__


def test_malformed_official_annotations_rejected(tmp_path):
    path = ocr_fixture(tmp_path)
    path.write_text('[{"question":"incomplete"}]')
    with pytest.raises(ValueError, match="missing"):
        load_samples("ocrbench", path, tmp_path)
    path = mmvp_fixture(tmp_path)
    with path.open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows([row for row in rows if row["Index"] != "1"])
    with pytest.raises(ValueError, match="Incomplete"):
        load_samples("mmvp", path, tmp_path)


@pytest.mark.parametrize('ids', [[0, 0, 1, 1], [None, None, 'ocrbench-row-000000', 'x']])
def test_ocrbench_duplicate_source_ids_preserved(tmp_path, ids):
    path = ocr_fixture(tmp_path)
    rows = json.loads(path.read_text())
    for row, source_id in zip(rows, ids):
        row['id'] = source_id
    path.write_text(json.dumps(rows))
    samples = load_samples('ocrbench', path, tmp_path)
    assert len(samples) == len(rows)
    assert [s['sample_id'] for s in samples] == [f'ocrbench-row-{i:06d}' for i in range(len(rows))]
    assert [s['source_id'] for s in samples] == ids
    assert [s['source_row_index'] for s in samples] == list(range(len(rows)))
    assert samples == load_samples('ocrbench', path, tmp_path)
