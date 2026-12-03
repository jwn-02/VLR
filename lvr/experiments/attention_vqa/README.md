# LVR attention experiments and benchmark evaluation (Phases 2–5)

Independent instrumentation for the **existing `QwenWithLVR.generate()` loop**.
The single-sample CLI supports explicit HF/local checkpoint loading and images.
OCRBench/MMVP evaluation is described in [Benchmark guide](BENCHMARK_GUIDE.md).
Training, random latent ablation, path metrics, and visualization are not implemented.
See [GPU server guide](GPU_GUIDE.md) for setup,
checkpoint loading, preset comparison, artifact semantics, and first-run checks.

## Supported contract

- Python 3.11, PyTorch 2.6.0, Transformers **exactly 4.54.0**.
- `model.eval()`, batch size 1, decoder `attn_implementation="eager"`.
- `decoding_strategy="steps"`, `lvr_steps=[N]`, `use_cache=True`.
- One complete prefill, followed by single-query, append-only `DynamicCache`.
- One generation per session; create a fresh collector/output directory per sample.
- Set `output_attentions=False`: the session collects slices itself and rejects
  full generation-attention accumulation. Leave `output_hidden_states=False` and
  `output_logits=False` for memory-efficient real inference.
- No beams, compilation, chunked prefill, static/sliding caches, concurrent
  sessions, training inputs, or external `inputs_embeds` in this initial version.
- `latent` and token-terminated decoding are not validated in this phase.

The session temporarily binds the repository's existing head/no-head **inference
forward** to this model instance. It never calls the repository's global forward
replacement function. It temporarily dispatches HF eager attention by decoder
module identity, so the vision encoder and unrelated models use the original
function. Both bindings are restored when the context exits, including exceptions.
Use this single-threaded context for the entire generation, not individual steps.
An exception after a forward begins invalidates that session/cache; discard both.

Existing LVR forward behavior is preserved, including the dummy vision pass in
the head-enabled text path. Existing LVR heads read legacy top-level config fields
(`hidden_size`, `intermediate_size`, `hidden_act`). The loader checks these against
`config.text_config`, mirrors missing aliases without changing dimensions, and
rejects conflicts. It never invents head/latent-end switches or changes weights.

## Usage with an already loaded model and processor inputs

```python
from experiments.attention_vqa import (
    AttentionSession, AttentionCollector, DirectorySink, InterventionConfig,
)

# model: QwenWithLVR, loaded with attn_implementation="eager", already on device.
# inputs: processor output, already on the correct device.
model.eval()
collector = AttentionCollector(sink=DirectorySink("outputs/sample_001/attention"))
config = InterventionConfig(
    gamma_lv=1.0,
    gamma_tl=-1.0,
    target_layers=None,       # None: all layers; (): none; indices are zero-based
    target_heads=None,        # QUERY heads (after GQA expansion), not KV heads
    mask_lv=False,
    mask_tl=False,
)
with AttentionSession(
    model, inputs.input_ids, attention_mask=inputs.attention_mask,
    config=config, collector=collector,
) as session:
    generated = model.generate(
        **inputs, decoding_strategy="steps", lvr_steps=[8],
        max_new_tokens=128, do_sample=False, use_cache=True,
        num_beams=1, num_return_sequences=1,
        output_attentions=False, output_hidden_states=False, output_logits=False,
    )
latent_positions = session.tracker.latents
```

The context runs under `torch.inference_mode()`. No full GPU attention tensor is
retained by the collector. Eager attention still materializes each layer's full
attention transiently, including quadratic prefill attention; this implementation
does not remove that inherent eager-backend memory cost.

Without a sink, `collector.records` stores CPU records for small analyses/tests.
With `DirectorySink`, records are written once per successful forward and are not
retained in that list. Existing artifact names are never overwritten.

## Position and phase semantics

- `prefill`: the complete processor prompt; attention matrices are not stored.
- `latent`: `lvr_mode_switch[0]` is true **and** an actual feedback hidden state
  is supplied to the existing embedding replacement. The query's absolute
  `cache_position` becomes a latent position only after successful completion.
- `text`: every other cached decoding query, including answer generation.
  TL intervention applies whenever any previous latent exists.
- `<|lvr_start|>` processed as a normal embedding is not latent. Bookkeeping
  generated IDs processed with hidden-state replacement are latent regardless of
  their spelling. Multiple latent segments share the complete previous-latent set.
- Visual positions come from the processor prompt's `image_token_id`, excluding
  padding if the prompt attention mask is supplied. Vision boundary tokens are
  not visual positions. The existing forward verifies image-feature/token counts.

`input_token_ids` records the **bookkeeping IDs at the input query**, not the next
token predicted by that query. `input_kind` distinguishes `token_embedding`,
`hidden_state_feedback`, and `multimodal_prefill`. `query_positions` are cache
indices, not multidimensional RoPE coordinates. The last query of a forward
predicts the next generated ID; a future runner will save that output sequence
separately. In particular, a latent query may predict a subsequently visible text
token without itself becoming a text query.

## Artifact schema

Load a record with `torch.load(path, map_location="cpu", weights_only=True)`.

Each `step_XXXXXX.pt` contains:

- `step`, `phase`, `input_kind`, `input_token_ids`, `query_positions`.
- `visual_positions`, `previous_latent_positions`, `latent_segment` (zero-based).
- `intervention`: all six settings, with zero-based selections.
- `layers[layer_id][path]`: `key_positions`, `target_count`, `weights`, `mass`,
  `layer_mass`.
- `step_mass[path]`: mean of the per-layer masses.

Paths are `LV`, `LL_previous`, `LL_self` on latent queries and `TL`, `TV` on text
queries. `LL_previous` excludes the current latent query; `LL_self` contains only
that query's key. These two disjoint slices together represent LL. Every decoder
layer and every query head is collected, even if interventions select only a
subset. Prefill records contain metadata and empty `layers`/`step_mass`.

`weights` has shape `[Hq, 1, target_count]`, preserves the model attention dtype,
and owns CPU storage. `mass` has shape `[Hq, 1]` and sums target weights in FP32.
`layer_mass` averages heads; `step_mass` averages layers. Target subsets are never
renormalized. Empty target sets have width zero, mass zero, and `target_count=0`;
exclude them when computing averages conditional on a path being available.

## Exact intervention location

```text
QwenWithLVR.generate() -> existing _lvr_deocding_by_steps()
  -> instance inference forward -> model.language_model.layers[i].self_attn
  -> Q/K/V projection -> multimodal RoPE -> KV cache update
  -> scoped eager dispatcher -> repeat_kv (GQA)
  -> QK^T * scaling + original additive causal/padding mask
  -> selected LV/TL bias or hard mask
  -> FP32 softmax -> cast to query dtype -> attention @ V
  -> CPU slice collector -> original attention output projection
```

Positive gamma boosts and negative gamma suppresses relative attention within
the valid key set. Hard masks assign `-inf` and yield zero target weight. The
original causal/padding exclusions remain excluded; masking every valid key in a
query/head raises an error. No prefill or vision intervention is performed.
Zero gamma with both masks disabled calls the saved original eager function
directly. Unselected layers/heads are not intervention targets. All comparisons
must use the same eager backend and precision; this does not promise equality
with FlashAttention, SDPA, or a different precision.

## CPU tests, without model or dataset downloads

From the repository root, create an isolated environment (the existing project
environment is not changed):

```bash
python3.11 -m venv /tmp/lvr-attention-py311
/tmp/lvr-attention-py311/bin/python -m pip install --upgrade pip
/tmp/lvr-attention-py311/bin/python -m pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cpu
/tmp/lvr-attention-py311/bin/python -m pip install -r experiments/attention_vqa/requirements-cpu.txt
bash scripts/attention_vqa/test_cpu.sh /tmp/lvr-attention-py311/bin/python
```

Only dependency packages are downloaded by the installation commands. Tests set
HF offline mode and hide CUDA. They instantiate tiny random models locally with
synthetic image patches and explicit token IDs; no processor/checkpoint assets
are fetched. The integration tests exercise the unchanged generation loop with
two scripted latent segments, both with and without the LVR head, and compare
zero-bias logits, KV cache tensors, and every extracted slice against baseline.
Mock tests cover bias direction, hard masks, causal/padding masks, query-head
selection, mass calculation, CPU storage, and FP32/BF16 zero-bias equivalence.

## Remaining validation

Actual LVR-7B checkpoint loading, processor-produced real images, GPU BF16,
4-bit quantization, device-map sharding, and long-sequence memory use remain
server validation tasks. CPU BF16 mock equivalence is not GPU validation.

The implemented `python -m experiments.attention_vqa.run` accepts local paths or
HF model IDs. Use `--local_files_only` to forbid Hub downloads. Checkpoint access
only occurs when the CLI/loader is explicitly called; imports and tests do not
download assets. Add real checkpoint zero-bias comparison before benchmarks.

See [Phase 5.5: LV-weighted TL intervention](PATH_INTERVENTION.md) for adaptive
weighting, random permutation controls, presets, and Path Score output.

GPU dataset preparation, stratified manifests, and T4 smoke/100-sample pilot commands:
[Server preparation guide](SERVER_PREPARATION.md).

Colab T4: [Notebook](../../notebooks/colab_attention_vqa.ipynb) clones this repository and invokes the existing CLIs. Configure the repository URL and Drive paths before running.
