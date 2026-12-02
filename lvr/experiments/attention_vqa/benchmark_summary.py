"""Explicit denominators: all planned samples, completed, and latent-active."""
import csv
import json
import os
from pathlib import Path


def mean(values):
    values = [v for v in values if v is not None]
    return sum(values) / len(values) if values else None


def metrics(samples, records):
    completed = [records[s["sample_id"]] for s in samples
                 if records.get(s["sample_id"], {}).get("status") == "success"]
    n = len(samples)
    correct = sum(r["score"]["correct"] for r in completed)
    output = {"planned_samples": n, "completed_samples": len(completed),
              "failed_samples": sum(records.get(s["sample_id"], {}).get("status") == "failed" for s in samples),
              "pending_samples": sum(records.get(s["sample_id"], {}).get("status") not in ("success", "failed") for s in samples),
              "correct": correct, "accuracy_all_planned": correct / n if n else None,
              "accuracy_completed": correct / len(completed) if completed else None,
              "latent_activation_rate": mean([r["inference"]["entered_latent_mode"] for r in completed]),
              "latent_activation_rate_denominator": len(completed),
              "mean_latent_token_count": mean([r["inference"]["latent_token_count"] for r in completed]),
              "mean_text_token_count": mean([r["inference"]["text_token_count"] for r in completed]),
              "answer_parsing_failure_rate": mean([r["score"]["parsing_failed"] for r in completed]),
              "answer_tag_fallback_rate": mean([r["inference"].get("answer_parse_method") != "answer_tag" for r in completed]),
              "length_limited_samples": sum(r["inference"]["status"].get("length_limited", False) for r in completed),
              "mean_inference_seconds": mean([r["inference"]["inference_seconds"] for r in completed]),
              "total_successful_inference_seconds": sum(r["inference"]["inference_seconds"] for r in completed),
              "mean_peak_gpu_memory_bytes": mean([r["inference"]["gpu_memory"]["peak_allocated_bytes"] for r in completed])}
    peaks = [r["inference"]["gpu_memory"]["peak_allocated_bytes"] for r in completed
             if r["inference"]["gpu_memory"]["peak_allocated_bytes"] is not None]
    output["max_peak_gpu_memory_bytes"] = max(peaks) if peaks else None
    output["attention_mass"] = {path: {
        "mean_over_available_samples": mean([r["inference"]["attention_statistics"][path]["mean_mass"] for r in completed]),
        "samples_with_mass": sum(r["inference"]["attention_statistics"][path]["mean_mass"] is not None for r in completed)}
        for path in ("LV", "TL", "TV", "LL")}
    output["mean_path_score"] = mean([r["inference"]["attention_statistics"].get("PathScore", {}).get("mean_mass") for r in completed])
    output["intervention_coverage"] = {}
    for path in ("LV", "TL"):
        applied = [r["inference"]["intervention_counts"][path]["queries"] for r in completed]
        available = [r["inference"]["status"]["target_query_counts"][path] for r in completed]
        output["intervention_coverage"][path] = {
            "sample_rate": mean([x > 0 for x in applied]),
            "available_query_rate": sum(applied) / sum(available) if sum(available) else None,
            "applied_queries": sum(applied), "available_queries": sum(available),
            "layer_calls": sum(r["inference"]["intervention_counts"][path]["layer_calls"] for r in completed)}
    timing = [r["inference"].get("answer_timing", {}) for r in completed]
    known = [t for t in timing if t.get("predicting_query_position") is not None]
    output["first_answer_timing"] = {
        "known_samples": len(known), "unknown_samples": len(completed) - len(known),
        "samples_without_tl_before_or_on_first_answer": sum(not t["tl_applied_before_or_on_first_answer_query"] for t in known)}
    pairs = {}
    for sample in samples:
        if sample["pair_id"] is not None:
            pairs.setdefault(sample["pair_id"], []).append(sample["sample_id"])
    if pairs:
        done_pairs = [ids for ids in pairs.values() if len(ids) == 2 and
                      all(records.get(i, {}).get("status") == "success" for i in ids)]
        pair_correct = sum(all(records[i]["score"]["correct"] for i in ids) for ids in done_pairs)
        output["mmvp_pairs"] = {"planned_pairs": len(pairs), "completed_pairs": len(done_pairs),
                                "correct_pairs": pair_correct,
                                "accuracy_all_planned": pair_correct / len(pairs),
                                "accuracy_completed": pair_correct / len(done_pairs) if done_pairs else None}
    output["evaluation_complete"] = len(completed) == n and n > 0
    output["benchmark_accuracy"] = ((output["mmvp_pairs"]["accuracy_all_planned"] if pairs
                                     else output["accuracy_all_planned"])
                                    if output["evaluation_complete"] else None)
    output["score_count"] = correct
    return output


def flips(samples, baseline, records):
    counts = {"correct_to_correct": 0, "correct_to_incorrect": 0,
              "incorrect_to_correct": 0, "incorrect_to_incorrect": 0}
    for sample in samples:
        left, right = baseline.get(sample["sample_id"], {}), records.get(sample["sample_id"], {})
        if left.get("status") == right.get("status") == "success":
            key = ("correct" if left["score"]["correct"] else "incorrect") + "_to_" + (
                "correct" if right["score"]["correct"] else "incorrect")
            counts[key] += 1
    counts["matched_completed_samples"] = sum(counts.values())
    counts["excluded_incomplete_samples"] = len(samples) - counts["matched_completed_samples"]
    return counts


def build_summary(manifest, states):
    samples = manifest["samples"]
    output = {"manifest_id": manifest["manifest_id"], "benchmark": manifest["benchmark"], "experiments": {}}
    for experiment, records in states.items():
        active = [s for s in samples if records.get(s["sample_id"], {}).get("status") == "success"
                  and records[s["sample_id"]]["inference"]["entered_latent_mode"]]
        groups = {}
        for sample in samples:
            groups.setdefault(sample["category"], []).append(sample)
        result = {"all_samples": metrics(samples, records),
                  "latent_active_samples": metrics(active, records),
                  "categories": {key: metrics(values, records) for key, values in groups.items()},
                  "scorers": sorted({r["score"]["scorer"] for r in records.values() if r.get("status") == "success"})}
        # Active subset can contain only one member; conditional pair metric must
        # include pairs with BOTH members active, never count half pairs as wrong.
        if manifest["benchmark"] == "mmvp":
            pairs = {}
            for sample in active:
                pairs.setdefault(sample["pair_id"], []).append(sample)
            complete_active = [s for pair in pairs.values() if len(pair) == 2 for s in pair]
            result["latent_active_samples"].pop("mmvp_pairs", None)
            result["latent_active_samples"]["benchmark_accuracy"] = None
            result["both_pair_members_latent_active"] = metrics(complete_active, records)
        if "baseline" in states:
            result["baseline_answer_flips"] = flips(samples, states["baseline"], records)
        output["experiments"][experiment] = result
    return output


def atomic_json(path, value):
    path = Path(path)
    temp = path.with_suffix(path.suffix + ".tmp")
    with temp.open("w", encoding="utf-8") as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.flush()
        os.fsync(stream.fileno())
    temp.replace(path)


def save_summary(directory, summary):
    directory = Path(directory)
    atomic_json(directory / "summary.json", summary)
    def flatten(value, prefix=""):
        output = {}
        for key, item in value.items():
            name = f"{prefix}.{key}" if prefix else key
            if isinstance(item, dict):
                output.update(flatten(item, name))
            else:
                output[name] = json.dumps(item) if isinstance(item, list) else item
        return output
    rows = [{"experiment": name, **flatten(result)} for name, result in summary["experiments"].items()]
    columns = sorted({key for row in rows for key in row})
    temp = directory / "summary.csv.tmp"
    with temp.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)
    temp.replace(directory / "summary.csv")
