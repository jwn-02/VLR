"""MMVP MLLM CSV (not MMVP-VLM); official pair-AND, local choice parser.

Official free-form grading is manual/GPT, not deterministic character matching.
External yes/no grades can replace the explicitly labeled local choice scorer.
"""
import csv
import re
from pathlib import Path

SOURCE = "https://github.com/tsb0601/MMVP/blob/main/scripts/gpt_grader.py"


def choice(text, options=None):
    text = text.strip()
    simple = re.fullmatch(r"\(?([ab])\)?[.!]?", text, re.I)
    if simple:
        return simple.group(1).lower()
    explicit = re.fullmatch(r"(?:the\s+)?(?:answer|option|choice)(?:\s+is|\s*:)\s*\(?([ab])\)?[.!]?", text, re.I)
    if explicit:
        return explicit.group(1).lower()
    if options:
        matches = [key for key, value in options.items() if text.casefold() == value.strip().casefold()]
        if len(matches) == 1:
            return matches[0]
    return None  # Never guess from the first character of arbitrary prose.


def load_mmvp(annotations, image_root):
    with Path(annotations).open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        if not {"Question", "Options", "Correct Answer"} <= set(reader.fieldnames or []):
            raise ValueError("MMVP requires Question, Options, Correct Answer columns")
        rows = list(reader)
    samples = []
    for ordinal, row in enumerate(rows, 1):
        index = int(row.get("Index") or ordinal)
        if index < 1:
            raise ValueError("MMVP Index must be positive")
        answer = choice(row["Correct Answer"])
        options = dict((key.lower(), value.strip()) for key, value in
                       re.findall(r"\(([ab])\)\s*(.*?)(?=\([ab]\)|$)", row["Options"], re.I | re.S))
        if answer is None or set(options) != {"a", "b"}:
            raise ValueError(f"Invalid MMVP answers/options at Index {index}")
        samples.append({"sample_id": str(index), "benchmark": "mmvp",
                        "question": row["Question"] + " " + row["Options"],
                        "image": str((Path(image_root) / f"{index}.jpg").resolve()),
                        "answers": [answer], "options": options, "category": "MMVP",
                        "pair_id": str((index - 1) // 2)})
    ids = [int(s["sample_id"]) for s in samples]
    if not ids or len(set(ids)) != len(ids):
        raise ValueError("Empty or duplicate MMVP indices")
    for index in ids:
        if (index + 1 if index % 2 else index - 1) not in ids:
            raise ValueError(f"Incomplete MMVP pair containing {index}")
    return sorted(samples, key=lambda s: int(s["sample_id"]))


def score_mmvp(sample, prediction, judgment=None):
    parsed = choice(prediction, sample["options"])
    if judgment is not None and judgment not in ("yes", "no"):
        raise ValueError("External MMVP judgment must be yes or no")
    return {"correct": judgment == "yes" if judgment is not None else parsed == sample["answers"][0],
            "parsed_answer": parsed, "parsing_failed": parsed is None,
            "scorer": "mmvp_external_judgment" if judgment is not None else "mmvp_local_choice",
            "source": SOURCE}
