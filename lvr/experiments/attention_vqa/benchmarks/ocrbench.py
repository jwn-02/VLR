"""OCRBench v1 original JSON and matching (not OCRBench v2).

Source: Yuliang-Liu/MultimodalOCR, OCRBench/example.py, inspected 2026-12-02.
"""
import json
from pathlib import Path

SOURCE = "https://github.com/Yuliang-Liu/MultimodalOCR/blob/main/OCRBench/example.py"


def load_ocrbench(annotations, image_root):
    rows = json.loads(Path(annotations).read_text(encoding="utf-8"))
    if not isinstance(rows, list) or not rows:
        raise ValueError("OCRBench annotations must be a nonempty JSON list")
    samples = []
    for index, row in enumerate(rows):
        for key in ("image_path", "question", "dataset_name", "type", "answers"):
            if key not in row:
                raise ValueError(f"OCRBench row {index} missing {key}")
        answers = row["answers"] if isinstance(row["answers"], list) else [row["answers"]]
        if not answers or any(not isinstance(a, str) or not a.strip() for a in answers):
            raise ValueError("OCRBench answers must be nonempty strings")
        samples.append({"sample_id": str(row.get("id", f"ocrbench-{index:04d}")),
                        "benchmark": "ocrbench", "question": row["question"],
                        "image": str((Path(image_root) / row["image_path"]).resolve()),
                        "answers": answers, "dataset_name": row["dataset_name"],
                        "category": row["type"], "pair_id": None})
    if len({s["sample_id"] for s in samples}) != len(samples):
        # Source IDs may be local to constituent datasets, not globally unique.
        # Use row identity for the whole annotation in this case so source IDs
        # cannot collide with generated IDs. Keep every question and its source ID.
        for index, (sample, row) in enumerate(zip(samples, rows)):
            sample["source_id"] = row.get("id")
            sample["source_row_index"] = index
            sample["sample_id"] = f"ocrbench-row-{index:06d}"
    return samples


def score_ocrbench(sample, prediction):
    def normalize(text):
        if sample["dataset_name"] == "HME100k":
            return text.strip().replace("\n", " ").replace(" ", "")
        return text.lower().strip().replace("\n", " ")
    correct = any(normalize(answer) in normalize(prediction) for answer in sample["answers"])
    return {"correct": correct, "parsing_failed": not bool(prediction.strip()),
            "parsed_answer": prediction, "scorer": "ocrbench_v1_official_substring", "source": SOURCE}
