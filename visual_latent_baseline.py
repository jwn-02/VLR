"""Zero-training OCRBench pilot: direct answer vs raw COCONUT-style feedback.
Target: transformers==4.57.3, Qwen3-VL-2B-Instruct, single CUDA GPU.
No latent training, attention extraction, reward, or RL.
References: github.com/facebookresearch/coconut; official OCRBench example.py.
"""
import argparse
import json
import random
from collections import Counter
from pathlib import Path

import torch
from datasets import load_dataset
from transformers import AutoProcessor, Qwen3VLForConditionalGeneration

MODEL = "Qwen/Qwen3-VL-2B-Instruct"


def ocr_correct(pred, row):
    """OCRBench v1 substring rule; preserve case for handwritten math."""
    answers = row["answer"]
    if isinstance(answers, str):
        answers = [answers]

    def clean(s):
        s = str(s).strip().replace("\n", " ")
        return s.replace(" ", "") if row["dataset"] == "HME100k" else s.lower()

    pred = clean(pred)
    return int(any(clean(a) and clean(a) in pred for a in answers))


class Evaluator:
    def __init__(self, args):
        self.device = "cuda:0"
        self.processor = AutoProcessor.from_pretrained(
            MODEL, max_pixels=args.max_pixels
        )
        dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        self.model = Qwen3VLForConditionalGeneration.from_pretrained(
            MODEL, torch_dtype=dtype, device_map={"": 0},
            attn_implementation="sdpa",
        ).eval()
        self.model.requires_grad_(False)
        eos = self.model.generation_config.eos_token_id
        self.eos = set(eos if isinstance(eos, list) else [eos])
        self.answer_tokens = args.answer_tokens

    def prepare(self, row):
        messages = [{"role": "user", "content": [
            {"type": "image", "image": row["image"].convert("RGB")},
            {"type": "text", "text": row["question"].strip() +
             "\nAnswer briefly and directly."},
        ]}]
        inputs = self.processor.apply_chat_template(
            messages, tokenize=True, add_generation_prompt=True,
            return_dict=True, return_tensors="pt",
        )
        return {k: v.to(self.device) for k, v in inputs.items()
                if k in ("input_ids", "attention_mask", "pixel_values", "image_grid_thw")}

    @torch.inference_mode()
    def predict(self, inputs, n_latents):
        # 1. Prefill: image features + question -> last hidden state and KV cache.
        # Use full multimodal backbone so DeepStack and M-RoPE are applied.
        out = self.model.model(**inputs, use_cache=True)
        h = out.last_hidden_state[:, -1:, :]  # [1, 1, hidden_size]
        cache = out.past_key_values
        mask = inputs.get("attention_mask", torch.ones_like(inputs["input_ids"]))

        def step(**kwargs):
            nonlocal h, cache, mask
            # One new position, preserving original multimodal KV cache.
            pos = torch.tensor([cache.get_seq_length()], device=self.device)
            mask = torch.cat([mask, mask.new_ones((1, 1))], dim=1)
            out = self.model.model(
                **kwargs, past_key_values=cache, attention_mask=mask,
                cache_position=pos, use_cache=True,
            )
            h, cache = out.last_hidden_state[:, -1:, :], out.past_key_values

        # 2. Continuous reasoning (skipped for direct answer).
        # No LM head, token sampling, or embedding lookup in this loop.
        for _ in range(n_latents):
            step(inputs_embeds=h)

        # 3. Greedy textual answer generation, identical for both conditions.
        ids = []
        for i in range(self.answer_tokens):
            token = self.model.lm_head(h).argmax(dim=-1)  # [1, 1]
            tid = token.item()
            if tid in self.eos:
                break
            ids.append(tid)
            if i + 1 < self.answer_tokens:
                step(input_ids=token)
        return self.processor.tokenizer.decode(ids, skip_special_tokens=True).strip()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=["both", "direct", "latent"], default="both")
    parser.add_argument("--latents", type=int, default=4)
    parser.add_argument("--limit", type=int, default=20)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-pixels", type=int, default=512 * 32 * 32)
    parser.add_argument("--answer-tokens", type=int, default=64)
    parser.add_argument("--output", default="ocr_baseline.jsonl")
    args = parser.parse_args()
    if min(args.latents, args.limit, args.max_pixels, args.answer_tokens) < 1:
        parser.error("all count/size arguments must be positive")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU required")

    ds = load_dataset("echo840/OCRBench", split="test")
    indices = random.Random(args.seed).sample(range(len(ds)), min(args.limit, len(ds)))
    modes = ["direct", "latent"] if args.mode == "both" else [args.mode]
    evaluator = Evaluator(args)
    counts = Counter()
    paired = Counter()
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8") as f:
        for i, idx in enumerate(indices, 1):
            row = ds[idx]
            inputs = evaluator.prepare(row)
            result = {"index": idx, "question": row["question"], "gt": row["answer"],
                      "category": row["question_type"], "dataset": row["dataset"],
                      "latent_steps": args.latents,
                      "image_tokens": int((inputs["input_ids"] == evaluator.model.config.image_token_id).sum().item())}
            for mode in modes:
                pred = evaluator.predict(inputs, 0 if mode == "direct" else args.latents)
                score = ocr_correct(pred, row)
                result[mode] = {"prediction": pred, "correct": score}
                counts[mode] += score
            if args.mode == "both":
                paired[(result["direct"]["correct"], result["latent"]["correct"])] += 1
            f.write(json.dumps(result, ensure_ascii=False) + "\n")
            f.flush()
            print(f"[{i}/{len(indices)}] " + " | ".join(
                f"{m}: {counts[m]}/{i} ({100*counts[m]/i:.1f}%)" for m in modes), flush=True)
    for m in modes:
        print(f"{m}: {counts[m]}/{len(indices)} = {100*counts[m]/len(indices):.2f}%")
    if args.mode == "both":
        print(f"Latent - Direct: {100*(counts['latent']-counts['direct'])/len(indices):+.2f} pp")
        for key, label in [((1,1), "Both correct"), ((1,0), "Direct only"),
                           ((0,1), "Latent only"), ((0,0), "Both wrong")]:
            print(f"{label}: {paired[key]}")
    print(f"Saved: {output}")


if __name__ == "__main__":
    main()
