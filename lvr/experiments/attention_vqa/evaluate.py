"""Local benchmark evaluation with append-only results and resumable attempts."""
import argparse
from copy import deepcopy
from dataclasses import asdict
import json
import os
from pathlib import Path
from types import SimpleNamespace
import warnings

from .benchmarks import load_samples, score_sample
from .benchmark_manifest import make_manifest, fingerprint
from .benchmark_summary import atomic_json, build_summary, save_summary
from .config import InterventionConfig
from .model_loader import load_model
from .run import PRESETS, experiment_configs, indices, prepare_inputs, run_experiments


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--benchmark", required=True, choices=("ocrbench", "mmvp"))
    p.add_argument("--annotations", required=True)
    p.add_argument("--image_root", required=True)
    p.add_argument("--output_dir", required=True)
    p.add_argument("--num_samples", type=int)
    p.add_argument("--manifest", help="Prepared manifest to validate and reuse")
    p.add_argument("--sampling", choices=("random", "stratified"), default="random")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--model", default="vincentleebang/LVR-7B")
    p.add_argument("--revision")
    p.add_argument("--local_files_only", action="store_true")
    p.add_argument("--dtype", choices=("bf16", "fp16", "fp32"), default="bf16")
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--attention_compute_dtype", choices=("native", "fp32"), default="native")
    p.add_argument("--quantization", choices=("none", "4bit"), default="none")
    p.add_argument("--lvr_steps", type=int, default=8)
    p.add_argument("--max_new_tokens", type=int, default=512)
    p.add_argument("--tl_weighting", choices=("uniform", "lv_weighted", "lv_weighted_normalized", "random_weighted"), default="uniform")
    p.add_argument("--presets", nargs="+", choices=tuple(PRESETS))
    p.add_argument("--gamma_lv", type=float)
    p.add_argument("--gamma_tl", type=float)
    p.add_argument("--mask_lv", action="store_true")
    p.add_argument("--mask_tl", action="store_true")
    p.add_argument("--target_layers", type=indices)
    p.add_argument("--target_heads", type=indices)
    p.add_argument("--save_raw_attention", action="store_true")
    p.add_argument("--resume", action="store_true")
    p.add_argument("--retry_failed", action="store_true")
    p.add_argument("--summarize_only", action="store_true")
    p.add_argument("--mmvp_judgments", help="Local JSONL: experiment, sample_id, grade (yes/no); no API calls")
    args = p.parse_args(argv)
    if not 0 <= args.seed < 2**32 or args.lvr_steps < 0 or args.max_new_tokens <= 0:
        p.error("Invalid seed, lvr_steps or max_new_tokens")
    if args.presets and args.tl_weighting != "uniform":
        p.error("Preset weighting is fixed; omit --presets for custom weighting")
    if args.presets and (args.gamma_lv is not None or args.gamma_tl is not None or args.mask_lv or args.mask_tl):
        p.error("Use presets OR custom gamma/mask settings")
    if args.presets and len(set(args.presets)) != len(args.presets):
        p.error("Duplicate presets")
    if args.retry_failed and not args.resume:
        p.error("--retry_failed requires --resume")
    if args.mmvp_judgments and (args.benchmark != "mmvp" or not args.summarize_only):
        p.error("External judgments require --benchmark mmvp --summarize_only")
    try:
        experiment_configs(args)
    except ValueError as exc:
        p.error(str(exc))
    return args


def append_record(path, record):
    with Path(path).open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(record, ensure_ascii=False, allow_nan=False) + "\n")
        stream.flush()
        os.fsync(stream.fileno())


def read_records(path, repair=False):
    path = Path(path)
    if not path.exists():
        return []
    data = path.read_bytes()
    records, offset = [], 0
    lines = data.splitlines(keepends=True)
    for index, line in enumerate(lines):
        try:
            record = json.loads(line)
        except (json.JSONDecodeError, UnicodeDecodeError):
            if index != len(lines) - 1 or not repair:
                raise ValueError(f"Corrupt JSONL: {path}, line {index+1}")
            warnings.warn(f"Truncating interrupted final JSONL write: {path}")
            with path.open("r+b") as stream:
                stream.truncate(offset)
            break
        records.append(record)
        offset += len(line)
    if repair and records and path.read_bytes() and not path.read_bytes().endswith(b"\n"):
        with path.open("ab") as stream:
            stream.write(b"\n")
    return records


def inference_one(loaded, sample, config, experiment, directory, args):
    inputs, prompt = prepare_inputs(loaded.processor, sample["image"], sample["question"], loaded.device)
    single = SimpleNamespace(**vars(args))
    single.image, single.question, single.seed = sample["image"], sample["question"], sample["seed"]
    single.output_dir = str(directory)
    return run_experiments(loaded, inputs, single, prompt=prompt, configs=[(experiment, config)])[0]


def success_record(sample, experiment, result, artifact_dir, attempt, manifest_id):
    prediction = result["visible_text"] if sample["benchmark"] == "ocrbench" else result["predicted_answer"]
    return {"manifest_id": manifest_id, "sample_id": sample["sample_id"], "experiment": experiment,
            "status": "success", "attempt": attempt, "sample": sample, "inference": result,
            "artifact_dir": artifact_dir, "score": score_sample(sample, prediction)}


def evaluate(args, *, loader=load_model, infer=inference_one):
    root = Path(args.output_dir).expanduser().resolve()
    samples = load_samples(args.benchmark, args.annotations, args.image_root)
    candidate = make_manifest(samples, args.benchmark, args.annotations, args.image_root, args.seed, args.num_samples, getattr(args, "sampling", "random"))
    if getattr(args, "manifest", None):
        prepared = json.loads(Path(args.manifest).read_text())
        if prepared != candidate:
            raise ValueError("Prepared manifest mismatch: use identical dataset paths, seed, sampling and count")
        candidate = prepared
    configs = experiment_configs(args)
    contract = {key: getattr(args, key) for key in ("model", "revision", "dtype", "quantization", "device",
                "lvr_steps", "max_new_tokens", "save_raw_attention")}
    contract.update(manifest_id=candidate["manifest_id"],
                    interventions={name: asdict(config) for name, config in configs},
                    protocol_version=1, decoding_strategy="steps", do_sample=False)
    root.mkdir(parents=True, exist_ok=True)
    # flock is released by the OS on hard interruption; no stale lock deletion needed.
    import fcntl
    with (root / ".evaluation.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise RuntimeError("Another evaluator is writing this output directory")
        manifest_file = root / "manifest.json"
        if manifest_file.exists():
            if not (args.resume or args.summarize_only):
                raise FileExistsError("Output exists; use --resume or a new output_dir")
            manifest = json.loads(manifest_file.read_text())
            if manifest != candidate or json.loads((root / "run_config.json").read_text()) != json.loads(json.dumps(contract)):
                raise ValueError("Resume manifest/config mismatch; use identical data and settings or a new output_dir")
        else:
            if args.summarize_only:
                raise ValueError("No manifest to summarize")
            atomic_json(root / "run_config.json", contract)
            atomic_json(manifest_file, candidate)
            manifest = candidate
        states = {}
        for name, _ in configs:
            directory = root / name
            directory.mkdir(exist_ok=True)
            history = read_records(directory / "results.jsonl", repair=True)
            if any(r["manifest_id"] != manifest["manifest_id"] for r in history):
                raise ValueError("Results contain a different manifest")
            states[name] = {r["sample_id"]: r for r in history}
        loaded = None
        try:
            if not args.summarize_only:
                for sample in manifest["samples"]:
                    for experiment, config in configs:
                        directory = root / experiment
                        state = states[experiment].get(sample["sample_id"])
                        if state and (state["status"] == "success" or not args.retry_failed):
                            continue
                        sample_dir = directory / "samples" / fingerprint(sample["sample_id"])[:20]
                        attempts = sorted(sample_dir.glob("attempt_*"))
                        # Recover a fully written result whose journal append was interrupted.
                        recovered = None
                        for previous in reversed(attempts):
                            completed = previous / experiment / "result.json"
                            if completed.exists():
                                try:
                                    recovered = (previous, json.loads(completed.read_text()))
                                    break
                                except json.JSONDecodeError:
                                    pass  # interrupted result write: leave it untouched, use new attempt
                        if recovered:
                            attempt_dir, result = recovered
                            record = success_record(sample, experiment, result,
                                str((attempt_dir / experiment).relative_to(root)), int(attempt_dir.name.split("_")[-1]), manifest["manifest_id"])
                        else:
                            if loaded is None:
                                loaded = loader(args.model, dtype=args.dtype, quantization=args.quantization,
                                                device=args.device, revision=args.revision, local_files_only=args.local_files_only)
                                identity = root / "model_identity.json"
                                if identity.exists() and json.loads(identity.read_text()) != json.loads(json.dumps(loaded.metadata)):
                                    raise ValueError("Loaded model revision/config/dependencies changed since previous execution")
                                if not identity.exists():
                                    atomic_json(identity, loaded.metadata)
                            attempt = max([int(p.name.split("_")[-1]) for p in attempts], default=0) + 1
                            attempt_dir = sample_dir / f"attempt_{attempt:06d}"
                            attempt_dir.mkdir(parents=True)
                            try:
                                result = infer(loaded, sample, config, experiment, attempt_dir, args)
                                record = success_record(sample, experiment, result,
                                    str((attempt_dir / experiment).relative_to(root)), attempt, manifest["manifest_id"])
                            except Exception as exc:
                                record = {"manifest_id": manifest["manifest_id"], "sample_id": sample["sample_id"],
                                          "experiment": experiment, "sample": sample, "attempt": attempt,
                                          "status": "failed", "error_type": type(exc).__name__, "error": str(exc),
                                          "artifact_dir": str(attempt_dir.relative_to(root))}
                        append_record(directory / "results.jsonl", record)
                        states[experiment][sample["sample_id"]] = record
                        if record["status"] == "failed":
                            append_record(directory / "failed.jsonl", record)
                        elif record["inference"]["status"].get("length_limited"):
                            append_record(directory / "length_limited.jsonl", record)
        finally:
            # Even Ctrl-C leaves a usable partial summary; the last in-flight
            # sample remains pending and is retried in a fresh attempt directory.
            save_summary(root, build_summary(manifest, states))
        judgments = None
        if args.mmvp_judgments:
            judgments = {}
            for row in read_records(args.mmvp_judgments):
                key = (row["experiment"], str(row["sample_id"]))
                if key in judgments or row["grade"] not in ("yes", "no"):
                    raise ValueError("Duplicate/invalid external MMVP judgment")
                judgments[key] = row["grade"]
            for name, records in states.items():
                for sid, record in records.items():
                    if record["status"] == "success":
                        if (name, sid) not in judgments:
                            raise ValueError(f"Missing external MMVP judgment for {name}/{sid}")
                        record["score"] = score_sample(record["sample"], record["inference"]["predicted_answer"], judgments[name, sid])
                # Explicit regraded snapshot; never overwrite inference/history.
                temp = root / name / "scored_results.jsonl.tmp"
                with temp.open("w", encoding="utf-8") as stream:
                    for sample in manifest["samples"]:
                        if sample["sample_id"] in records:
                            stream.write(json.dumps(records[sample["sample_id"]], ensure_ascii=False) + "\n")
                temp.replace(root / name / "scored_results.jsonl")
        summary = build_summary(manifest, states)
        summary["external_judgments"] = str(Path(args.mmvp_judgments).resolve()) if judgments is not None else None
        if judgments is not None:
            import hashlib
            summary["external_judgments_sha256"] = hashlib.sha256(Path(args.mmvp_judgments).read_bytes()).hexdigest()
        if args.benchmark == "mmvp":
            for name, records in states.items():
                # Preserve original numeric pair order for the upstream grader,
                # even when the manifest was randomly sampled/reordered.
                temp = root / name / "mmvp_grader_input.jsonl.tmp"
                with temp.open("w", encoding="utf-8") as stream:
                    for sample in sorted(manifest["samples"], key=lambda s: int(s["sample_id"])):
                        record = records.get(sample["sample_id"], {})
                        index = int(sample["sample_id"])
                        partner = str(index + 1 if index % 2 else index - 1)
                        if record.get("status") != "success" or records.get(partner, {}).get("status") != "success":
                            continue
                        stream.write(json.dumps({"question_id": int(sample["sample_id"]),
                            "sample_id": sample["sample_id"], "experiment": name,
                            "pair_id": sample["pair_id"], "prompt": sample["question"],
                            "answer": f"({sample['answers'][0]})",
                            "response": record["inference"]["visible_text"]}, ensure_ascii=False) + "\n")
                temp.replace(root / name / "mmvp_grader_input.jsonl")
        save_summary(root, summary)
        return summary


def main(argv=None):
    args = parse_args(argv)
    summary = evaluate(args)
    print(json.dumps({name: values["all_samples"] for name, values in summary["experiments"].items()}, indent=2))


if __name__ == "__main__":
    main()
