"""Immutable, pair-preserving sample selection reused by all conditions."""
import hashlib
import json
from pathlib import Path
import random


def fingerprint(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def make_manifest(samples, benchmark, annotations, image_root, seed, num_samples=None, sampling="random"):
    if sampling not in ("random", "stratified") or (benchmark == "mmvp" and sampling != "random"):
        raise ValueError("Stratified sampling is supported only for OCRBench")
    if num_samples is not None and (num_samples <= 0 or num_samples > len(samples)):
        raise ValueError("num_samples must be positive and no larger than the local dataset")
    if benchmark == "mmvp":
        if num_samples is not None and num_samples % 2:
            raise ValueError("MMVP num_samples must be even to preserve complete pairs")
        groups = {}
        for sample in samples:
            groups.setdefault(sample["pair_id"], []).append(sample)
        if any(len(pair) != 2 for pair in groups.values()):
            raise ValueError("MMVP requires complete pairs")
        units = list(groups.values())
    else:
        units = [[s] for s in samples]
    random.Random(seed).shuffle(units)
    selected = [sample for unit in units for sample in unit][:num_samples]
    if sampling == "stratified":
        groups = {}
        for sample in samples:
            groups.setdefault(sample["category"], []).append(sample)
        count = len(samples) if num_samples is None else num_samples
        # Proportional largest-remainder allocation, deterministic category ties.
        quotas = {key: count * len(group) // len(samples) for key, group in groups.items()}
        order = sorted(groups, key=lambda key: (-(count * len(groups[key]) % len(samples)), key))
        for key in order[:count - sum(quotas.values())]:
            quotas[key] += 1
        rng = random.Random(seed)
        selected = []
        for key in sorted(groups):
            group = sorted(groups[key], key=lambda s: s["sample_id"])
            rng.shuffle(group)
            selected.extend(group[:quotas[key]])
        rng.shuffle(selected)
    selected = [{**s, "seed": int(fingerprint([seed, s["sample_id"]])[:8], 16)} for s in selected]
    manifest = {"schema_version": 1, "benchmark": benchmark, "seed": seed,
                "requested_num_samples": num_samples,
                "annotations": str(Path(annotations).resolve()),
                "annotations_sha256": hashlib.sha256(Path(annotations).read_bytes()).hexdigest(),
                "image_root": str(Path(image_root).resolve()), "samples": selected}
    if sampling != "random":
        manifest["sampling"] = sampling
    manifest["manifest_id"] = fingerprint(manifest)
    return manifest
