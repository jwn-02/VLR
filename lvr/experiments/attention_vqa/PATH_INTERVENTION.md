# Phase 5.5: LV-weighted TL intervention

Uses the existing loader, generation loop, decoder eager hook and benchmark
runner. No model architecture or training changes. All examples are for a
configured GPU server with locally available images/annotations.

Each successfully completed latent forward stores the post-intervention LV mass,
averaged over **all decoder layers and query heads**, under its actual cache
position. A start-token embedding is not a latent. Subsequent text queries can
only use completed previous latent positions, including earlier latent segments.
The registry is independent of raw attention storage and resets per generation.

`--tl_weighting` (custom configurations only):

| Mode | Weight for previous latent key k |
| --- | --- |
| `uniform` (default) | 1; existing TL behavior |
| `lv_weighted` | LV mass[k] |
| `lv_weighted_normalized` | LV mass[k] / mean of available LV masses |
| `random_weighted` | permutation of the normalized weights |

Bias is `gamma_tl * weight[k]`, after the existing attention mask and before
softmax, only in selected decoder layers/heads. Negative gamma suppresses;
`mask_tl` overrides additive bias with hard masking. Unselected heads/layers are
unchanged. If every available LV mass is zero, normalized/random weights are all
zero (no invented visual evidence); otherwise their mean is 1. Empty key sets do
nothing. Zero effective bias is not counted as an applied intervention.

Random controls use a private seeded Python RNG, not the generation RNG. A
permutation is keyed by the ordered previous latent position tuple and the sample
seed, stays fixed across text queries with the same latent set, and is regenerated
when that set changes. This preserves the weight multiset and mean. One key or
equal weights cannot produce a different control. Seeds and modes are recorded in
experiment configuration; benchmark sample seeds come from the shared manifest.

New presets have gamma_tl=1:

| Preset | gamma_lv | TL weighting |
| --- | --- | --- |
| `path_tl_boost` | 0 | lv_weighted_normalized |
| `path_dual_boost` | 1 | lv_weighted_normalized |
| `random_path_tl_boost` | 0 | random_weighted |
| `random_path_dual_boost` | 1 | random_weighted |

LV-boost conditions use **their own post-boost LV masses**, not baseline masses.
Compare with `tl_boost` / `dual_boost`. Preset weighting is fixed; use a custom
configuration to set another mode or gamma.

```bash
bash scripts/attention_vqa/evaluate_benchmark.sh \
  --benchmark ocrbench --annotations /data/OCRBench/OCRBench.json \
  --image_root /data/OCRBench --model /models/LVR-7B --local_files_only \
  --output_dir outputs/path-comparison --seed 42 --num_samples 10 \
  --presets baseline tl_boost dual_boost path_tl_boost path_dual_boost \
            random_path_tl_boost random_path_dual_boost

python -m experiments.attention_vqa.run \
  --model /models/LVR-7B --local_files_only \
  --image /data/example.jpg --question 'What is written here?' \
  --gamma_tl 1 --tl_weighting lv_weighted --target_layers 0,1 \
  --output_dir outputs/path-custom
```

Resume with the identical command plus `--resume`; failed samples additionally
require `--retry_failed`. Use a new output directory for runs from older versions
whose intervention config does not contain `tl_weighting`.

## Output and interpretation

- `result.json` / benchmark `results.jsonl` inference: `latent_lv_mass` maps actual
  cache positions to scalar LV mass (JSON object keys become strings).
- `attention_statistics.jsonl`: each text step stores `tl_key_bias` (candidate
  additive bias by latent position), mode/config, and per-layer TL
  `applied_key_bias`, `bias_heads`, `masked_keys`. Empty selected head lists mean
  no application; hard-masked keys have null additive bias and `masked_keys=true`.
  Existing causal/padding masks remain authoritative.
- Each layer's TL record also stores the actual post-intervention
  `per_key_mean_attention`, existing per-head TL `mass`, `path_score_per_head`,
  and head-averaged `path_score`. Raw GPU attention tensors are not retained.
- Path Score per head is `sum_k(TL_attention[k] * original_LV_mass[k])`.
  Random controls still use the **true unpermuted LV masses** in this metric.
  `attention_statistics.PathScore.mean_mass` averages over text queries and layers
  (including zero for queries with no previous latent); benchmark
  `mean_path_score` averages the available per-sample scores. No text query means
  null. Existing full and latent-active subsets remain separate.

Path Score is an attention-based proxy, not an estimate of information transfer
or a causal proof. No reinforcement learning or full A_TL @ A_LV visual-token
matrix is implemented. The scalar mass registry and per-key statistics work with
raw saving disabled (the default).

## Validation

Run `bash scripts/attention_vqa/test_cpu.sh /path/to/python3.11`.
Tests use mock tensors and tiny random-config CPU Qwen models, including multiple
latent segments, post-boost registry values, future-key rejection, normalized
and zero masses, seeded permutations, per-key logits, original uniform behavior,
raw-off Path Score, serialization, presets, and benchmark integration.
Actual LVR-7B, GPU numerical behavior, 4-bit loading and benchmark performance
remain unverified; no checkpoint or dataset is downloaded by these tests.
