# GPU 서버 실험 준비: T4 16GB

Phase 5.5 attention/모델 코드를 변경하지 않는 실행 준비 도구입니다.
여기 적힌 다운로드·GPU 명령은 **서버에서 사용자가 실행할 명령**입니다.
개발 환경에서는 실제 모델/데이터 다운로드, GPU 실행을 수행하지 않았습니다.

## 환경

Repository 루트에서 실행합니다. Python 3.11과 CUDA 드라이버가 필요합니다.

```bash
bash scripts/attention_vqa/setup_gpu.sh
export LVR_PYTHON="$PWD/.venv-lvr-gpu/bin/python"
"$LVR_PYTHON" -m pip install -r experiments/attention_vqa/requirements-4bit.txt
"$LVR_PYTHON" -m pip install -r experiments/attention_vqa/requirements-data.txt
"$LVR_PYTHON" -m pip check
bash scripts/attention_vqa/test_cpu.sh "$LVR_PYTHON"
nvidia-smi
```

T4 프로파일은 `cuda:0`, FP16, NF4 4-bit, batch 1, eager, raw attention 저장
비활성화입니다. 4-bit는 원본 가중치를 로딩하며 양자화하므로 다운로드 용량은
그대로입니다. T4 16GB에서 모든 이미지가 들어간다는 보장은 없습니다.
고해상도 입력의 eager prefill은 OOM이 발생할 수 있습니다. 자동 축소/skip은
하지 않으며 실패는 기록됩니다. 입력을 축소할 경우 원본을 보존하고 별도
데이터/출력 경로로 전 조건에 동일하게 적용하세요.

## 데이터 다운로드 (명시적으로 실행할 때만 네트워크 사용)

```bash
bash scripts/attention_vqa/prepare_dataset.sh download \
  --benchmark ocrbench --destination /data/ocrbench
bash scripts/attention_vqa/prepare_dataset.sh download \
  --benchmark mmvp --destination /data/mmvp
```

- OCRBench **v1**: [공식 README](https://github.com/Yuliang-Liu/MultimodalOCR/blob/main/OCRBench/README.md)의
  JSON 및 OCRBench-only Google Drive 이미지 압축파일을 사용합니다.
  JSON Git commit, Drive file ID와 압축파일 SHA256을 기록합니다.
  Drive quota/접근 제한이 있으면 다운로드가 실패하며 다른 출처로 자동 전환하지 않습니다.
- MMVP **MLLM**: [공식 배포 저장소](https://huggingface.co/datasets/MMVP/MMVP/tree/main)의
  `Questions.csv`, `MMVP Images/`를 다운로드하고 resolved revision을 기록합니다.
  MMVP_VLM은 사용하지 않습니다.
- `--revision COMMIT`으로 annotation/HF snapshot revision을 지정할 수 있습니다.
  OCRBench Drive 이미지에는 Git revision이 적용되지 않으므로 archive hash를 별도로 기록합니다.
- 다운로드 destination은 새 디렉터리여야 합니다. 실패한 부분 파일은 보존합니다.
  다시 받을 때 새 destination을 쓰거나 기존 부분 파일을 확인 후 정리하세요.
- 성공 후 `dataset.json`에 검증된 절대 annotation/image 경로, 개수, 유형,
  출처가 저장됩니다. 이미지 전체를 Pillow로 검증하고 누락/손상은 즉시 실패시킵니다.

이미 보유한 데이터는 다운로드 없이 다음처럼 검사합니다.

```bash
bash scripts/attention_vqa/prepare_dataset.sh validate \
  --benchmark ocrbench --annotations /data/ocrbench/OCRBench.json \
  --image_root /data/ocrbench/extracted/OCRBench_Images
```

위 image_root는 예시입니다. JSON의 `image_path`와 결합해 실제 파일이 존재하는
디렉터리를 지정하세요. MMVP image_root는 `MMVP Images` 디렉터리입니다.
기존 데이터는 다음 형식의 descriptor를 수동 작성할 수 있습니다.

```json
{"benchmark":"mmvp","annotations":"/data/mmvp/Questions.csv","image_root":"/data/mmvp/MMVP Images"}
```

## 독립적인 공통 manifest 준비

```bash
bash scripts/attention_vqa/prepare_dataset.sh manifest \
  --benchmark ocrbench --annotations /data/ocrbench/OCRBench.json \
  --image_root /data/ocrbench/extracted/OCRBench_Images \
  --sampling stratified --num_samples 100 --seed 42 \
  --output /data/manifests/ocrbench-100-seed42.json
```

OCRBench stratified는 공식 `type`을 기준으로 비례 할당합니다. 정수 quota는
largest remainder로 결정하며 동률은 category 이름순입니다. 각 유형 안에서
seed로 추출 후 섞습니다. 아주 작은 subset은 일부 유형의 quota가 0일 수 있습니다.
균등 유형 sampling 또는 전체 benchmark 점수 환산은 하지 않습니다.

MMVP는 `--sampling random --num_samples 100`으로 **50개 완전한 pair**를
뽑습니다. 홀수 문항 수는 거부합니다. 기존 pair-preserving 로직을 유지합니다.

Manifest에는 순서, sample ID, sample별 seed, 질문/정답/이미지 경로,
annotation SHA256 및 manifest ID가 포함됩니다. 실행은 모든 preset에서 동일
manifest를 재사용합니다. 이미지 내용 hash는 포함하지 않으므로 데이터는 변경하지
마세요. 경로가 바뀌면 새 manifest와 출력 디렉터리를 생성하세요.

Evaluator의 `--manifest FILE`은 seed/count/sampling/데이터와 일치하는지 로딩 전에
검증합니다. 기존 자동 manifest 생성 방식도 계속 지원합니다.

## Smoke 및 100-sample pilot

다음 dry run은 전체 경로/이미지를 검증하고 `prepared_manifest.json`과 실행 명령만
준비합니다. 모델 다운로드 및 GPU 실행은 없습니다.

```bash
bash scripts/attention_vqa/smoke_t4.sh \
  --dataset /data/ocrbench/dataset.json --output_dir outputs/ocr-smoke --dry_run
bash scripts/attention_vqa/pilot_t4.sh \
  --dataset /data/mmvp/dataset.json --output_dir outputs/mmvp-pilot --dry_run
```

실제 실행 시 `--dry_run`을 제거합니다. 로컬 checkpoint를 권장하며,
Hugging Face ID도 가능합니다. ID 사용 시 모델이 다운로드될 수 있습니다.

```bash
bash scripts/attention_vqa/smoke_t4.sh \
  --dataset /data/ocrbench/dataset.json --output_dir outputs/ocr-smoke \
  --model /models/LVR-7B --local_files_only

bash scripts/attention_vqa/pilot_t4.sh \
  --dataset /data/ocrbench/dataset.json --output_dir outputs/ocr-pilot \
  --model /models/LVR-7B --local_files_only --seed 42

bash scripts/attention_vqa/pilot_t4.sh \
  --dataset /data/mmvp/dataset.json --output_dir outputs/mmvp-pilot \
  --model /models/LVR-7B --local_files_only --seed 42
```

| 설정 | Smoke | Pilot |
| --- | --- | --- |
| OCRBench 문항 | 10 stratified | 100 stratified |
| MMVP 문항 | 2 (1 pair) | 100 (50 pairs) |
| latent steps | 2 | 8 |
| max_new_tokens | 128 | 512 |
| preset | 기본 12개 전체 | 기본 12개 전체 |

기본 preset: baseline, lv_boost, tl_boost, dual_boost, lv_suppression,
tl_suppression, lv_masking, tl_masking, path_tl_boost, path_dual_boost,
random_path_tl_boost, random_path_dual_boost.
최초 로딩만 확인하려면 `--presets baseline`으로 범위를 줄이고 별도 output을 쓰세요.
모델은 실행당 한 번 로딩하며 preset마다 session/cache/registry는 초기화됩니다.

재개는 동일 명령에 `--resume`; 실패 재시도는 `--resume --retry_failed`입니다.
설정이나 preset 목록을 변경한 실험은 새 output 경로를 사용하세요.

## 결과 확인

- `prepared_manifest.json`: GPU 실행 전에 확정한 공통 subset.
- `manifest.json`, `run_config.json`, `model_identity.json`: 실제 실행과 재개 계약.
- `<preset>/results.jsonl`: sample별 완료/실패 append-only 기록. 최신 시도가 집계됩니다.
- `<preset>/failed.jsonl`, `length_limited.jsonl`: 실패 및 길이 제한 종료 이력.
- `<preset>/samples/.../attempt_.../<preset>/result.json`: 생성 결과, LV registry,
  attention 요약, 개입 count, 시간/메모리, 설정 및 모델 정보.
- 같은 디렉터리의 `attention_statistics.jsonl`: layer/head mass, key별 TL bias,
  실제 TL attention 및 Path Score. raw attention은 기본 저장하지 않습니다.
- `summary.json`, `summary.csv`: 전체/Latent 활성 subset, accuracy/pair accuracy,
  baseline answer flips, coverage, Path Score 등. 실패/미완료 분모를 구분합니다.

Smoke에서 latent 진입, TL coverage, 첫 answer 예측 시점, 길이 제한 및 peak memory를
확인한 뒤 pilot을 실행하세요. 100개 pilot은 사전 실험이며 전체 공식 점수가 아닙니다.
MMVP 로컬 선택지 scorer는 공식 의미 판정과 다릅니다. 외부 yes/no 판정 사용법은
[BENCHMARK_GUIDE.md](BENCHMARK_GUIDE.md)를 참고하세요.

T4 launcher는 decoder eager 연산의 FP16 overflow 완화를 위해
`--attention_compute_dtype fp32`를 기본 사용합니다. 모델 NF4/FP16과 저장된 KV dtype은
유지합니다. 기존 native 결과와 별도 output 디렉터리를 사용하세요. 원래 연산을
재현하려면 `--attention_compute_dtype native`를 지정합니다. 상세 동작과 진단은
[GPU guide](GPU_GUIDE.md#t4-fp16-eager-attention-overflow-mitigation)를 참고하세요.
