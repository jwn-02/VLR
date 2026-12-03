"""Single-image inference. Only main() loads a checkpoint or accesses images."""

import argparse
from copy import deepcopy
from pathlib import Path
import time
import warnings

import torch
from transformers import set_seed
from transformers.cache_utils import DynamicCache

from .collector import AttentionCollector
from .config import InterventionConfig
from .model_loader import load_model
from .results import ResultSink, decode_result, write_json
from .runtime import AttentionSession

PRESETS = {"baseline": (0., 0.), "lv_boost": (1., 0.),
           "tl_boost": (0., 1.), "dual_boost": (1., 1.),
           "lv_suppression": (-1., 0.), "tl_suppression": (0., -1.),
           "lv_masking": (0., 0.), "tl_masking": (0., 0.),
           "path_tl_boost": (0., 1.), "path_dual_boost": (1., 1.),
           "random_path_tl_boost": (0., 1.), "random_path_dual_boost": (1., 1.)}


def indices(value):
    if value.lower() == "all":
        return None
    if value.lower() == "none":
        return ()
    try:
        result = tuple(int(item) for item in value.split(","))
        if min(result) < 0 or len(set(result)) != len(result):
            raise ValueError
        return result
    except ValueError:
        raise argparse.ArgumentTypeError("Use all, none, or comma-separated unique nonnegative indices")


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="vincentleebang/LVR-7B")
    parser.add_argument("--image", required=True)
    parser.add_argument("--question", required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--lvr_steps", "--lvr-steps", type=int, default=8)
    parser.add_argument("--max_new_tokens", "--max-new-tokens", type=int, default=512)
    parser.add_argument("--dtype", choices=("bf16", "fp16", "fp32"), default="bf16")
    parser.add_argument("--attention_compute_dtype", choices=("native", "fp32"), default="native")
    parser.add_argument("--quantization", choices=("none", "4bit"), default="none")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--revision")
    parser.add_argument("--local_files_only", "--local-files-only", action="store_true")
    parser.add_argument("--gamma_lv", "--gamma-lv", type=float)
    parser.add_argument("--gamma_tl", "--gamma-tl", type=float)
    parser.add_argument("--mask_lv", "--mask-lv", action="store_true")
    parser.add_argument("--mask_tl", "--mask-tl", action="store_true")
    parser.add_argument("--target_layers", "--target-layers", type=indices)
    parser.add_argument("--target_heads", "--target-heads", type=indices)
    parser.add_argument("--output_dir", "--output-dir", required=True)
    parser.add_argument("--save_raw_attention", "--save-raw-attention", action="store_true")
    parser.add_argument("--tl_weighting", choices=("uniform", "lv_weighted", "lv_weighted_normalized", "random_weighted"), default="uniform")
    parser.add_argument("--presets", nargs="+", choices=tuple(PRESETS))
    args = parser.parse_args(argv)
    if not 0 <= args.seed < 2**32 or args.lvr_steps < 0 or args.max_new_tokens <= 0:
        parser.error("seed must be uint32, lvr_steps >= 0 and max_new_tokens > 0")
    if not args.question.strip():
        parser.error("question must not be empty")
    if args.presets and args.tl_weighting != "uniform":
        parser.error("Preset weighting is fixed; omit --presets for custom weighting")
    if args.presets and (args.gamma_lv is not None or args.gamma_tl is not None or args.mask_lv or args.mask_tl):
        parser.error("Preset gamma/mask values are fixed; omit --presets for custom interventions")
    if args.presets and len(set(args.presets)) != len(args.presets):
        parser.error("Duplicate presets would overwrite results")
    try:
        experiment_configs(args)
    except ValueError as exc:
        parser.error(str(exc))
    return args


def experiment_configs(args):
    selected = dict(target_layers=args.target_layers, target_heads=args.target_heads,
                    attention_compute_dtype=getattr(args, "attention_compute_dtype", "native"))
    if args.presets:
        return [(name, InterventionConfig(gamma_lv=PRESETS[name][0], gamma_tl=PRESETS[name][1],
                                         tl_weighting=("random_weighted" if name.startswith("random_path") else "lv_weighted_normalized" if name.startswith("path_") else "uniform"),
                                         mask_lv=name == "lv_masking", mask_tl=name == "tl_masking", **selected))
                for name in args.presets]
    config = InterventionConfig(gamma_lv=args.gamma_lv or 0., gamma_tl=args.gamma_tl or 0.,
                                mask_lv=args.mask_lv, mask_tl=args.mask_tl, tl_weighting=getattr(args, "tl_weighting", "uniform"), **selected)
    return [("baseline" if config.is_noop else "custom", config)]


def prepare_inputs(processor, image, question, device):
    path = Path(image).expanduser().resolve()
    if not path.is_file():
        raise ValueError(f"Image does not exist: {path}")
    from qwen_vl_utils import process_vision_info
    messages = [{"role": "user", "content": [
        {"type": "image", "image": str(path)}, {"type": "text", "text": question}]}]
    prompt = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    images, videos = process_vision_info(messages)
    inputs = processor(text=[prompt], images=images, videos=videos, padding=True, return_tensors="pt")
    return inputs.to(device), prompt


def gpu_start(device):
    if device.type != "cuda":
        return None
    torch.cuda.synchronize(device)
    torch.cuda.reset_peak_memory_stats(device)
    return torch.cuda.memory_allocated(device)


def gpu_finish(device, initial):
    if device.type != "cuda":
        return {"available": False, "initial_allocated_bytes": None,
                "peak_allocated_bytes": None, "peak_reserved_bytes": None}
    torch.cuda.synchronize(device)
    return {"available": True, "initial_allocated_bytes": initial,
            "peak_allocated_bytes": torch.cuda.max_memory_allocated(device),
            "peak_reserved_bytes": torch.cuda.max_memory_reserved(device)}


def run_experiments(loaded, inputs, args, *, prompt=None, logits_processor=None, configs=None):
    """Load once externally; each preset gets fresh cache/session/input tensors.

    logits_processor is a test injection point, not exposed by the CLI.
    """
    from dataclasses import asdict
    root = Path(args.output_dir).expanduser().resolve()
    configs = experiment_configs(args) if configs is None else configs
    for name, config in configs:
        config.validate_dimensions(len(loaded.model.model.language_model.layers),
                                   loaded.model.model.language_model.config.num_attention_heads)
        if (root / name).exists():
            raise FileExistsError(f"Experiment output already exists: {root / name}")
    results = []
    for name, config in configs:
        directory = root / name
        directory.mkdir(parents=True, exist_ok=False)
        sink = ResultSink(directory, args.save_raw_attention)
        collector = AttentionCollector(sink=sink, save_raw=args.save_raw_attention)
        set_seed(args.seed)
        model = loaded.model
        model.model.rope_deltas = None
        current_inputs = {key: value.clone() if torch.is_tensor(value) else deepcopy(value)
                          for key, value in inputs.items()}
        generation = deepcopy(model.generation_config)
        generation.update(max_new_tokens=args.max_new_tokens, do_sample=False, use_cache=True,
                          num_beams=1, num_return_sequences=1, output_attentions=False,
                          output_hidden_states=False, output_logits=False, output_scores=False,
                          return_dict_in_generate=False, cache_implementation=None,
                          prefill_chunk_size=None, disable_compile=True)
        cache = DynamicCache()
        initial_memory = gpu_start(loaded.device)
        start = time.perf_counter()
        try:
            with AttentionSession(model, current_inputs["input_ids"],
                                  attention_mask=current_inputs.get("attention_mask"),
                                  config=config, collector=collector, seed=args.seed) as session:
                sequences = model.generate(**current_inputs, generation_config=generation,
                    use_model_defaults=False, do_sample=False,
                    decoding_strategy="steps", lvr_steps=[args.lvr_steps], past_key_values=cache,
                    logits_processor=deepcopy(logits_processor))
        finally:
            model.model.rope_deltas = None
        memory = gpu_finish(loaded.device, initial_memory)
        elapsed = time.perf_counter() - start
        decoded = decode_result(loaded.processor, sequences, inputs["input_ids"].shape[1], session.tracker.latents)
        eos = generation.eos_token_id
        eos = [] if eos is None else ([eos] if isinstance(eos, int) else eos)
        ended_eos = bool(decoded["generated_token_ids"] and decoded["generated_token_ids"][-1] in eos)
        length_limited = len(decoded["generated_token_ids"]) >= args.max_new_tokens and not ended_eos
        answer_timing = answer_query_timing(loaded.processor, decoded, inputs["input_ids"].shape[1], session)
        counts = session.intervention_summary()
        messages = []
        if not decoded["entered_latent_mode"]:
            messages.append("no_latent_mode: no actual hidden-state feedback was observed")
        for path in ("LV", "TL"):
            if not sink.target_queries[path]:
                messages.append(f"no_{path.lower()}_target_query: no query with target keys was observed")
            active = (config.gamma_lv or config.mask_lv) if path == "LV" else (config.gamma_tl or config.mask_tl)
            if active and not counts[path]["queries"]:
                messages.append(f"{path.lower()}_intervention_not_applied: no eligible selected query/head/key")
        if len(decoded["generated_token_ids"]) > args.max_new_tokens:
            messages.append("generation_budget_exceeded: original LVR loop finishes active latent quota before stopping")
        result = {"schema_version": 1, "experiment": name, "question": args.question,
                  "image": str(Path(args.image).expanduser().resolve()), "prompt": prompt,
                  "prompt_token_ids": inputs["input_ids"][0].detach().cpu().tolist(), **decoded,
                  "answer_timing": answer_timing,
                  "status": {"completed": True, "length_limited": length_limited,
                             "termination_reason": "eos" if ended_eos else "length_limit" if length_limited else "other",
                             "entered_latent_mode": decoded["entered_latent_mode"],
                             "target_query_counts": sink.target_queries, "warnings": messages},
                  "attention_statistics": sink.summary(), "forward_counts": sink.forward_counts,
                  "attention_statistics_path": "attention_statistics.jsonl",
                  "latent_lv_mass": session.lv_registry.masses,
                  "raw_attention_artifacts": sink.raw_paths, "intervention_counts": counts,
                  "inference_seconds": elapsed, "gpu_memory": memory,
                  "model": loaded.metadata, "experiment_configuration": {
                      "seed": args.seed, "lvr_steps": args.lvr_steps, "max_new_tokens": args.max_new_tokens,
                      "decoding_strategy": "steps", "do_sample": False, "save_raw_attention": args.save_raw_attention,
                      "intervention": asdict(config), "generation_config": generation.to_dict()}}
        write_json(directory / "result.json", result)
        for message in messages:
            warnings.warn(f"{name}: {message}", stacklevel=2)
        results.append(result)
        del cache, sequences, current_inputs, collector, session
        model.model.rope_deltas = None
    return results


def answer_query_timing(processor, decoded, prompt_length, session):
    """Conservative tagged-answer boundary; query q predicts output at q+1."""
    import re
    ids = decoded["generated_token_ids"]
    latents = set(decoded["latent_generated_indices"])
    visible, first_index = [], None
    # With no complete answer tag the semantic boundary is unknown, not guessed.
    if decoded["answer_parse_method"] == "answer_tag":
        for i, token in enumerate(ids):
            if i in latents:
                continue
            visible.append(token)
            prefix = processor.batch_decode([visible], skip_special_tokens=True,
                                            clean_up_tokenization_spaces=False)[0]
            if re.search(r"<answer>\s*[^\s<]", prefix, re.I):
                first_index = i
                break
    query = prompt_length + first_index - 1 if first_index is not None else None
    applied = session.intervention_summary()["TL"]["query_positions"]
    return {"method": "first_nonwhitespace_after_answer_tag" if query is not None else "unknown",
            "first_answer_generated_index": first_index, "predicting_query_position": query,
            "predicting_query_is_latent": query in session.tracker.latents if query is not None else None,
            "tl_applied_before_or_on_first_answer_query": any(p <= query for p in applied) if query is not None else None,
            "tl_applied_on_first_answer_query": query in applied if query is not None else None}


def main(argv=None):
    args = parse_args(argv)
    if not Path(args.image).expanduser().is_file():
        raise ValueError(f"Image does not exist: {args.image}")
    for name, _ in experiment_configs(args):
        if (Path(args.output_dir).expanduser() / name).exists():
            raise FileExistsError(f"Output already exists for {name}")
    set_seed(args.seed)
    loaded = load_model(args.model, dtype=args.dtype, quantization=args.quantization,
                        device=args.device, revision=args.revision, local_files_only=args.local_files_only)
    inputs, prompt = prepare_inputs(loaded.processor, args.image, args.question, loaded.device)
    results = run_experiments(loaded, inputs, args, prompt=prompt)
    for result in results:
        print(f"{result['experiment']}: {result['predicted_answer']}")
    print(f"Results: {Path(args.output_dir).expanduser().resolve()}")


if __name__ == "__main__":
    main()
