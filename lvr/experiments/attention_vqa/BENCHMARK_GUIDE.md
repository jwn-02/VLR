# OCRBench / MMVP evaluation (Phase 5)

Use the environment from [GPU_GUIDE.md](GPU_GUIDE.md). No additional dataset
library is required. All annotations and images must already be local. This
module never downloads a dataset; model loading follows the Phase 4 loader.
No real model/dataset or GPU inference was used during development.

## Official sources and protocol boundaries

Sources inspected on 2026-12-02:

- [OCRBench v1 example/evaluator](https://github.com/Yuliang-Liu/MultimodalOCR/blob/main/OCRBench/example.py).
  Original JSON fields: `image_path`, `question`, `answers` (string or list),
  `dataset_name`, `type`. Regular datasets lowercase, strip ends, and replace
  newlines with spaces, then test whether ANY reference is a substring of the
  response. HME100k preserves case and removes literal spaces after newline
  replacement. No single-character truncation, punctuation stripping, generic
  whitespace collapsing, or edit-distance metric is added. This is OCRBench v1,
  not OCRBench v2 or a Hugging Face parquet reformat. Full visible response
  (excluding actual latent input IDs) is scored, matching the original response
  matching approach. On the full 1000-item set, `score_count` is the usual score
  out of 1000; on a subset it is a raw correct count, never extrapolated to 1000.
- [MMVP official model evaluator](https://github.com/tsb0601/MMVP/blob/main/scripts/evaluate_mllm.py)
  and [grader](https://github.com/tsb0601/MMVP/blob/main/scripts/gpt_grader.py).
  The original MLLM benchmark uses `Questions.csv` (`Question`, `Options`,
  `Correct Answer`, optionally `Index`) and images `1.jpg`, `2.jpg`, etc. Each
  adjacent original pair (1,2), (3,4), ... earns credit only if BOTH answers are
  correct. This is not MMVP-VLM. An Index column is honored independent of CSV
  row order; without it, row ordinal is the original index. Missing pairs and
  duplicate IDs are rejected. Prompt text is `Question + " " + Options`.

**MMVP has no official deterministic free-form string scorer.** The upstream
project uses manual checking or GPT-4 grading. This implementation reproduces
the official pair-AND aggregation, with an explicitly labeled `mmvp_local_choice`
offline scorer by default: unambiguous A/B, `(a)/(b)`, explicit short answer forms,
or exact option text. Ambiguous prose is marked parsing-failed and incorrect;
the first character of a sentence is never treated as its answer. The Phase 4
last complete `<answer>` extraction is used when available. These local grades
are NOT claimed to be equivalent to official GPT/manual semantic judgments.
External yes/no judgments can replace them without rerunning inference (below).

## Run on the GPU server

Activate the Phase 4 environment, then run from the repository root:

```bash
bash scripts/attention_vqa/evaluate_benchmark.sh \
  --benchmark ocrbench \
  --annotations /data/OCRBench/OCRBench.json \
  --image_root /data/OCRBench/OCRBench_Images \
  --model /data/checkpoints/LVR-7B --local_files_only \
  --dtype bf16 --device cuda:0 --seed 42 \
  --num_samples 20 --lvr_steps 4 --max_new_tokens 128 \
  --presets baseline lv_boost tl_boost dual_boost \
            lv_suppression tl_suppression lv_masking tl_masking \
  --output_dir outputs/attention_vqa/ocrbench_pilot
```

MMVP (quote the image root if it contains the official folder's space):

```bash
bash scripts/attention_vqa/evaluate_benchmark.sh \
  --benchmark mmvp --annotations /data/MMVP/Questions.csv \
  --image_root '/data/MMVP/MMVP Images' \
  --model /data/checkpoints/LVR-7B --local_files_only \
  --dtype bf16 --seed 42 --num_samples 20 \
  --lvr_steps 4 --max_new_tokens 128 \
  --presets baseline lv_boost tl_boost dual_boost \
  --output_dir outputs/attention_vqa/mmvp_pilot
```

Omit `--num_samples` for the complete local dataset. MMVP sample counts must be
even: random selection operates on whole pairs. All conditions reuse one immutable
`manifest.json` containing IDs, prompts, references, pair IDs, paths, sample seeds,
annotation SHA256 and selection seed. A deterministic per-sample seed is derived
from the global seed and ID. Raw attention is **off by default**; enable with
`--save_raw_attention`. All per-layer/head mass statistics are retained regardless.

The eight presets use gamma pairs `(0,0)`, `(1,0)`, `(0,1)`, `(1,1)`, `(-1,0)`,
`(0,-1)`, plus LV/TL hard masks. `--target_layers 0,1 --target_heads 0,2` applies
to preset selection. For custom strengths, omit `--presets` and use e.g.
`--gamma_lv 2 --gamma_tl -0.5`; it writes a `custom` condition. Preset strengths
cannot be silently overridden. The model loads once; samples and conditions run
sequentially. Each call reuses the Phase 4 inference runner and creates a fresh
cache/session/tracker. No training/evaluation files in `src/` are changed.

## Resume and failures

Repeat the **same command/settings** with `--resume`. Completed samples are
skipped, unfinished samples are run, and failures remain recorded. Add
`--retry_failed` to rerun failures. Retries get a new attempt directory; existing
attention artifacts are not overwritten. Changing annotations, selection, model
settings, presets, or intervention settings requires a new output directory.
Loaded model revision/config/dependency metadata must also match the original run.
Local image contents are not hashed; keep the image directory immutable during
the experiment. The annotation hash does detect annotation changes.

Each completed or failed sample is appended and fsynced immediately. If the
process died after `result.json` was written but before the JSONL append, resume
recovers that result. A partial final JSONL write can be truncated; corruption in
the middle is an error. Partial attempts are retained. A Linux `flock` prevents
two writers and is released automatically when the process exits. Ctrl-C writes
a partial summary; after an uncatchable kill, rerun with `--resume` or
`--summarize_only` to rebuild it. A completely finished resume does not load a model.

## Outputs

```text
output_dir/
  manifest.json
  run_config.json
  model_identity.json
  summary.json
  summary.csv
  baseline/
    results.jsonl                  # append-only attempt results, including failures
    failed.jsonl                   # failure history (not latest-state counts)
    length_limited.jsonl           # budget-limited success history
    mmvp_grader_input.jsonl        # MMVP only: successful COMPLETE pairs, numeric order
    scored_results.jsonl           # only when external judgments are applied
    samples/<id-hash>/attempt_000001/baseline/
      result.json
      attention_statistics.jsonl
      attention/step_*.pt          # optional
  ... other conditions ...
```

`results.jsonl` can contain multiple attempts for an ID; the latest record is
used for summary. `artifact_dir` is relative to the evaluation root. Paths inside
the nested Phase 4 inference result are relative to `artifact_dir`. Failures and
length-limited generations are never silently dropped. Length-limited outputs
are still scored; the separate log identifies them for sensitivity analysis.

`summary.csv` contains one row per condition, with flattened fields matching the
JSON. Summary semantics:

- `all_samples` includes EVERY manifest sample; nonlatent successes remain in
  accuracy and flips. `accuracy_all_planned` treats failures/pending cases as zero
  credit, so it is a conservative partial-run value. `accuracy_completed` is
  reported separately with counts. `benchmark_accuracy` is null until every
  planned sample completes; then it is OCRBench item accuracy or MMVP pair accuracy.
- MMVP also reports individual accuracy and completed/planned pair denominators.
  Pair success always requires two successful, correct members; order after
  shuffling or resume is irrelevant.
- `latent_active_samples` is a separate conditional item analysis. MMVP pair
  analysis conditioned on Latent activation requires BOTH pair members active
  and is reported in `both_pair_members_latent_active`. Half-active pairs are not
  silently turned into incorrect conditional pairs.
- Activation rate, token-count means, parsing-failure rate, time and memory are
  computed over completed samples, with denominators/counts. Failed executions
  have unknown activation/attention, not fabricated zero tensors.
- LV/TL coverage reports applied-sample rate and applied-query/available-query
  ratio, plus actual query and layer-call counts. Baseline application counts
  are zero even when paths exist. `None` query coverage means no available query.
- LV/TL/TV/LL masses are sample means over samples where that path is observed,
  with `samples_with_mass`. They do not renormalize target keys. Undefined LV on
  nonlatent samples is not misreported as measured zero. All original step/layer/
  head statistics remain available for alternate aggregation.
- Answer parsing failure means empty OCR response or ambiguous/unrecognized MMVP
  choice. Missing `<answer>` tags alone are a separate `answer_tag_fallback_rate`;
  a valid bare choice is not automatically a parse failure.
- `baseline_answer_flips` contains the four correctness transitions, using only
  IDs successfully completed in BOTH conditions. Incomplete exclusions are counted.
- GPU peaks and timing keep Phase 4 definitions (resident model included, collection
  and artifact IO timed, CPU memory metrics null). Failure/retry time is not included
  in successful inference totals.

### First answer versus TL timing

Each inference result retains actual TL query positions and application counts.
For tagged answers, `answer_timing` finds the first visible token contributing
nonwhitespace after `<answer>`. A generated position `p` is predicted by query
`p-1`: that query can still be latent. The result records whether TL had applied
before/on that query and whether the predicting query was latent. Later TL
applications must not be interpreted as having influenced that first answer token.
With no identifiable answer tag, the semantic boundary is recorded as unknown,
not guessed. The summary counts known/unknown timing and known answers preceding TL.

## External MMVP judgments without inference

`mmvp_grader_input.jsonl` uses the upstream `prompt`, `answer`, `response` fields,
and includes IDs. Only complete successful pairs are exported in original index
order so the upstream sequential pair aggregation cannot cross unrelated pairs.
The upstream grader prints only aggregate accuracy; to import its judgments,
record each per-item yes/no result, or prepare equivalent manual judgments:

```json
{"experiment":"baseline","sample_id":"1","grade":"yes"}
{"experiment":"baseline","sample_id":"2","grade":"no"}
```

Repeat the original evaluation command with
`--summarize_only --mmvp_judgments /data/grades.jsonl`. Every completed sample in
every selected condition must have a judgment (including any unpaired success
not included in the upstream export). No model or API is called. The summary and
`scored_results.jsonl` use external grades; original inference/attempt logs stay
intact. The judgment file path and SHA256 are recorded. A later summary without
that argument intentionally returns to local grades. Local choice scores and
external semantic grades have different scorer labels and should not be compared
as if their grading protocols were identical.

## Tests and remaining server checks

```bash
bash scripts/attention_vqa/test_cpu.sh /tmp/lvr-attention-py311/bin/python
```

Tests cover official-format mock parsing, OCR normalization, pair-aware manifests,
choice/manual grades, all presets, resume, retries, interrupted journal recovery,
all four flips, nonlatent samples, summaries, and real tiny-model AttentionSession
integration including first-answer-before-TL timing. No benchmark assets are used.
On the server, first run a tiny local subset, inspect actual annotation/image
paths, prompt/token alignment, checkpoint compatibility, Latent entry, intervention
coverage, stopping status, and memory; then resume that run before scaling up.
Validate semantic MMVP grading separately. Benchmark accuracy of LVR-7B, actual
dataset image preprocessing, GPU numerical behavior, and 4-bit remain unverified.

See [Phase 5.5: LV-weighted TL intervention](PATH_INTERVENTION.md) for adaptive
weighting, random permutation controls, presets, and Path Score output.

GPU dataset preparation, stratified manifests, and T4 smoke/100-sample pilot commands:
[Server preparation guide](SERVER_PREPARATION.md).
