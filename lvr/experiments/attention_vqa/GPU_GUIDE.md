# Minimum inference runner: GPU server guide

This guide is for commands to execute **on the GPU server**. Development tests
use offline CPU random models; LVR-7B and GPU/4-bit inference have not been run.
For OCRBench/MMVP evaluation, resume/retry, and experiment comparison, see the
[benchmark guide](BENCHMARK_GUIDE.md). LV/TL interventions select the actual query
phase, key positions, layers, and heads. LV-weighted TL bias and its Path Score proxy are documented in the
[Phase 5.5 guide](PATH_INTERVENTION.md). Random latent ablation is not implemented.

## 1. Isolated Python 3.11 environment

From the repository root:

```bash
bash scripts/attention_vqa/setup_gpu.sh
source .venv-lvr-gpu/bin/activate
python -m pip check
bash scripts/attention_vqa/test_cpu.sh "$VIRTUAL_ENV/bin/python"
```

The setup script refuses to change an existing environment and downloads only
dependencies. It installs torch 2.6.0 / torchvision 0.21.0 from the CUDA 12.4
wheel index by default. If the server requires a different supported CUDA wheel,
set `LVR_TORCH_INDEX_URL` before invoking it. Check the driver/wheel compatibility
using the [PyTorch 2.6.0 installation matrix](https://pytorch.org/get-started/previous-versions/).
Do not install the repository's full training requirements into this environment.
FlashAttention and vLLM are not required or used.

The GPU dependency file pins Transformers 4.54.0, Accelerate 1.6.0, and
[qwen-vl-utils 0.0.11](https://pypi.org/project/qwen-vl-utils/0.0.11/).
The prompt path follows the repository evaluation: one user message containing
image then question, `apply_chat_template(tokenize=False, add_generation_prompt=True)`,
`process_vision_info`, then the processor with `padding=True`. No extra system
prompt, forced latent-start token, or answer instruction is inserted.

## 2. Checkpoint loading or explicit download

The runner accepts `--model vincentleebang/LVR-7B` directly. This permits Hub
downloads when the command runs. Use `--revision COMMIT_SHA` for reproducibility;
if a branch is supplied, the loader resolves its config commit and uses that
commit for weights and processor. `trust_remote_code=False` uses the local
`QwenWithLVR` and the Transformers built-in Qwen2.5-VL classes.

Alternatively, download once to a **new** local directory:

```bash
bash scripts/attention_vqa/download_checkpoint.sh \
  vincentleebang/LVR-7B /data/checkpoints/LVR-7B main
```

This command downloads checkpoint assets; it must not be run on the constrained
development PC. It writes `lvr_source.json` with the resolved commit. For local
loading, use `--model /data/checkpoints/LVR-7B --local_files_only`. Arbitrary local
directories may have no known Hub revision; results record null rather than
inventing one, plus the config SHA256 and weight-file sizes/mtimes. The optional
download provenance is recorded separately and is not a hash of current weights.

The loader requires explicit `lvr_head` and `latent_end_token` booleans and a
supported head type when enabled. It validates LVR token IDs, text dimensions,
loss type used by the existing forward, processor boundary token IDs, and eager
attention. Missing legacy dimension aliases are copied from `text_config` only
when consistent. Missing/unexpected/mismatched checkpoint weights cause failure;
the loader does not silently initialize a different head or resize embeddings.

## 3. Single-sample inference

Start with a small image and a short quota/completion budget:

```bash
CUDA_VISIBLE_DEVICES=0 python -m experiments.attention_vqa.run \
  --model /data/checkpoints/LVR-7B --local_files_only \
  --image /data/images/example.jpg \
  --question 'What is written on the sign?' \
  --device cuda:0 --dtype bf16 --quantization none \
  --seed 42 --lvr_steps 4 --max_new_tokens 64 \
  --gamma_lv 0 --gamma_tl 0 \
  --output_dir outputs/attention_vqa/single \
  --save_raw_attention
```

`--dtype` accepts `bf16`, `fp16`, or `fp32`. BF16 GPU support is checked before
loading. `--device` selects one CUDA device (or CPU for small tests); automatic
offloading/multi-GPU placement is not enabled. The image must be a local file.
CPU 7B execution is not a development test and can require substantial RAM.

Custom intervention example:

```bash
python -m experiments.attention_vqa.run \
  --model /data/checkpoints/LVR-7B --local_files_only \
  --image /data/images/example.jpg --question 'What is written on the sign?' \
  --gamma_lv 1 --gamma_tl -1 --target_layers 0,1 --target_heads 0,2 \
  --seed 42 --lvr_steps 4 --max_new_tokens 64 \
  --output_dir outputs/attention_vqa/custom
```

Selections are zero-based QUERY head/layer indices: `all` (default), `none`, or
comma-separated indices. `--mask_lv` and `--mask_tl` enable hard masking. Omit
`--save_raw_attention` for mass-only collection: no raw slices are transferred
to CPU or written, while per-layer/head masses remain in the statistics JSONL.
Underscore and hyphen spellings are accepted for the multiword CLI arguments.

## 4. Compare four presets with one model load

```bash
CUDA_VISIBLE_DEVICES=0 bash scripts/attention_vqa/compare_presets.sh \
  --model /data/checkpoints/LVR-7B --local_files_only \
  --image /data/images/example.jpg --question 'What is written on the sign?' \
  --dtype bf16 --seed 42 --lvr_steps 4 --max_new_tokens 64 \
  --output_dir outputs/attention_vqa/comparison --save_raw_attention
```

Equivalently, pass `--presets baseline lv_boost tl_boost dual_boost` to the CLI.
Gamma pairs are `(0,0)`, `(1,0)`, `(0,1)`, `(1,1)`. Explicit presets cannot be
combined with custom gamma/mask arguments. Layer/head selection still applies.
The model and processor load once, inputs are prepared once, and presets run
sequentially with the same seed and greedy decoding (`do_sample=False`).

Every preset creates new input tensor copies, `DynamicCache`, collector,
`AttentionSession`, and `PositionTracker`; the model's RoPE deltas are reset.
Generation configuration is copied and compilation, full attention/hidden-state
outputs, beams, and chunked prefill are disabled. Existing result directories
are rejected, so reruns require a new `output_dir`.

## 5. Optional 4-bit

```bash
python -m pip install -r experiments/attention_vqa/requirements-4bit.txt
python -m experiments.attention_vqa.run \
  --model /data/checkpoints/LVR-7B --local_files_only \
  --image /data/images/example.jpg --question 'What is written on the sign?' \
  --dtype bf16 --quantization 4bit --device cuda:0 \
  --lvr_steps 4 --max_new_tokens 64 \
  --output_dir outputs/attention_vqa/quantized
```

This configures bitsandbytes NF4, double quantization, and the selected compute
dtype from original checkpoint weights. Already pre-quantized checkpoint configs
are rejected. It requires CUDA. Validate non-quantized inference first. Weight
quantization does not remove eager attention's prefill memory cost, and exact
output agreement with BF16/FP32 is not expected. Actual 4-bit execution remains
unverified in development.

## 6. Results and definitions

```text
output_dir/
  baseline/
    result.json
    attention_statistics.jsonl
    attention/step_000000.pt ...  # only with --save_raw_attention
  lv_boost/ ...
  tl_boost/ ...
  dual_boost/ ...
```

All artifact paths in a result are relative to that experiment's directory.
Read a result using `python -m json.tool PATH/result.json`. Load raw tensors with
`torch.load(PATH, map_location="cpu", weights_only=True)`.

`result.json` includes the question, rendered prompt/prompt IDs, generated IDs,
unfiltered decoded text, decoded text after excluding actual latent INPUT
positions, special-token-cleaned visible text, predicted answer and parse method,
counts, path statistics, artifact paths, intervention counts, timing, memory,
dependency versions, model/config provenance and experiment settings.

- `latent_generated_indices = latent_cache_positions - prompt_length`. The ID
  removed is the bookkeeping ID at the latent INPUT position, not the token
  predicted by that forward. The final generated token may not have its own
  forward, and remains visible unless recorded as an actual latent input.
- `text_token_count` is generated count minus actual latent count. It **includes**
  visible structural/start/end/EOS tokens; it is not a natural-language word count.
- `predicted_answer` is the last complete `<answer>...</answer>` span in visible
  text; otherwise it is the full visible text with an explicit fallback status.
  No benchmark-specific answer normalization or correctness scoring is performed.
- Statistics retain LV/TL/TV/LL_previous/LL_self and derived `LL = previous+self`.
  Each JSONL step includes all layer/head masses. Summaries average over query
  steps for each layer, then over layers. Empty targets have zero mass; a separate
  target-present mean avoids confusing empty sets with actual low attention.
- `intervention_counts[path].queries` counts distinct cache queries on which
  at least one selected head/key was eligible; `layer_calls`, `head_query_pairs`,
  and `key_edges` give finer counts. Baseline always has zero applied counts.
  `target_query_counts` describes path availability independently of gamma.
- Missing Latent/TL/LV queries and active interventions applied zero times produce
  both Python warnings and structured result status. Lack of Latent entry is
  preserved, rather than forcing a start token and changing the baseline prompt.
- `inference_seconds` includes generation, slice collection and synchronous disk
  writes, excluding model loading, preprocessing, decoding and result JSON writing.
  CUDA is synchronized before/after. GPU peaks include resident model/input
  allocations. Reserved memory reflects the allocator cache, which can carry
  over between presets even though model KV caches do not. CPU GPU-metrics are
  null with `available=false`, not misleading zero-byte measurements.
- The original LVR loop can finish an active latent quota beyond the nominal
  generation budget. An exceeded budget is recorded as a warning; the runner
  does not rewrite the original stopping/mode-switching behavior.

## First GPU run checks

1. Check exact dependency versions, CUDA availability/BF16 support and checkpoint
   loading diagnostics. Confirm head settings and tokenizer IDs match the source.
2. Run baseline with a small input; inspect prompt/visual positions, finite masses,
   latent entry status and any stopping-budget warning. No latent entry is a real
   outcome, not proof that instrumentation failed.
3. Repeat baseline at identical settings; compare generated IDs and raw attention
   slices. Then compare the zero-bias session against the uninstrumented existing
   inference forward on that same checkpoint/device (CPU tests cover tiny models).
4. Run the four presets. Verify actual LV/TL application counts and query phases,
   especially when a sample enters Latent mode but generates no later text query.
5. Inspect peak allocated memory and artifact sizes before longer images/outputs.
   Validate 4-bit separately after the full-precision path works.

The CPU suite validates synthetic models and mock loader arguments; it does not
establish real LVR-7B checkpoint compatibility, real-image processor execution,
GPU numerical equivalence, CUDA memory behavior, or bitsandbytes kernel support.

GPU dataset preparation, stratified manifests, and T4 smoke/100-sample pilot commands:
[Server preparation guide](SERVER_PREPARATION.md).

### Non-finite attention diagnostics

`Out of range float values are not JSON compliant` in attention statistics means
NaN/Inf reached the recorded statistics, not a checkpoint download failure.
The collector now stops at the first observed non-finite path mass and writes
`numerical_error.json` beside the sample result with query position, phase,
layer, head indices and attention dtype. This locates the observation, not
necessarily the operation that originally introduced the non-finite value.
Do not replace invalid attention with zero or enable JSON `allow_nan` to continue
an experiment. FP16/4-bit numerical behavior needs a real-device diagnosis.
The runner passes `use_model_defaults=False, do_sample=False` explicitly to
prevent checkpoint sampling defaults overriding the greedy evaluation contract.

### T4 FP16 eager-attention overflow mitigation

For FP16/4-bit smoke or benchmark inference, add:

```bash
--dtype fp16 --quantization 4bit --attention_compute_dtype fp32
```

This opt-in setting promotes decoder Q/K/V **temporarily**, after RoPE/cache update,
for eager QK, softmax and attention/value multiplication. Output is cast back to
hidden-state dtype; weights, projections and stored KV cache retain their original
precision. All decoder layers/heads, including prefill and zero-bias baseline, use
the same arithmetic. Vision encoder attention is unchanged. Path slices/statistics
use FP32 weights in this mode. Hard causal/padding masks remain masked after casting.
No sharpening, clamping or replacement of NaN values is performed.

The plain CLI default `native` preserves the previous upstream zero-bias path.
The Colab Configuration and T4 launcher default to `fp32` attention arithmetic.
This is a numerical policy change: compare all conditions using the SAME setting;
do not mix native and FP32 results or resume an older native run as FP32. The
intervention configuration records the policy and resume rejects mismatches.
The notebook includes the policy in result-directory identity.

Q/K/V finiteness is checked even during prefill. Invalid inputs are reported as
`query_after_rope`, `key_after_cache`, or `value_after_cache` in `numerical_error.json`;
FP32 attention cannot repair already-invalid projection/RoPE/cache values. Finite
inputs that fail later report `attention_weights_fp32`, `attention_output_fp32`, or
`attention_output_cast`. These checks synchronize the GPU and FP32 temporary
attention increases memory/time; T4 memory fit and full LVR-7B behavior remain
unverified locally. CPU tests reproduce finite-FP16-input QK overflow and confirm
that the FP32 path avoids it, preserving masks, GQA and intervention semantics.

After pushing the changes, use a new notebook `EXPERIMENT_TAG` to select the new
commit, rerun the clone cell, and ensure `ATTENTION_COMPUTE_DTYPE = "fp32"` is set
in Configuration and passed by the Smoke cell. Updating only the repository does
not update code cells in an already-open Colab notebook. Retain existing model/data.
