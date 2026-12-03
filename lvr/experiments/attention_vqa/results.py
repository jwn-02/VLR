"""Streaming statistics and explicit generated-token/cache-position alignment."""

import json
import re
from pathlib import Path

from .collector import DirectorySink


def write_json(path, value):
    with Path(path).open("x", encoding="utf-8") as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)


class ResultSink:
    def __init__(self, directory, save_raw=False):
        self.directory = Path(directory)
        self.raw = DirectorySink(self.directory / "attention") if save_raw else None
        self.raw_paths = []
        self.stats = {}
        self.path_scores = []
        self.target_queries = {"LV": 0, "TL": 0}
        self.forward_counts = {"prefill": 0, "latent": 0, "text": 0}

    def numerical_error(self, diagnostic):
        # Persist finite metadata only; never label invalid attention as a result.
        write_json(self.directory / "numerical_error.json", diagnostic)

    def __call__(self, record):
        if self.raw:
            self.raw(record)
            self.raw_paths.append(f"attention/step_{record['step']:06d}.pt")
        self.forward_counts[record["phase"]] += 1
        step = {key: value for key, value in record.items() if key != "layers"}
        step["layers"] = {}
        for layer_id, paths in record["layers"].items():
            serial = {path: {key: value.tolist() if key == "mass" else value
                             for key, value in values.items() if key != "weights"}
                      for path, values in paths.items()}
            if "LL_self" in serial:
                prev, own = paths["LL_previous"], paths["LL_self"]
                serial["LL"] = {"target_count": prev["target_count"] + own["target_count"],
                                "mass": (prev["mass"] + own["mass"]).tolist(),
                                "layer_mass": prev["layer_mass"] + own["layer_mass"]}
            if "TL" in serial and "path_score" in serial["TL"]:
                self.path_scores.append(serial["TL"]["path_score"])
            step["layers"][layer_id] = serial
            for path, values in serial.items():
                stat = self.stats.setdefault(path, {}).setdefault(layer_id,
                    {"sum": 0., "steps": 0, "target_present_sum": 0., "target_present_steps": 0})
                stat["sum"] += values["layer_mass"]
                stat["steps"] += 1
                if values["target_count"]:
                    stat["target_present_sum"] += values["layer_mass"]
                    stat["target_present_steps"] += 1
        first_layer = next(iter(step["layers"].values()), {})
        for path in ("LV", "TL"):
            if path in first_layer and first_layer[path]["target_count"]:
                self.target_queries[path] += 1
        if "LL" in first_layer:
            step["step_mass"]["LL"] = sum(x["LL"]["layer_mass"] for x in step["layers"].values()) / len(step["layers"])
        with (self.directory / "attention_statistics.jsonl").open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(step, ensure_ascii=False, allow_nan=False) + "\n")

    def summary(self):
        output = {}
        for path in ("LV", "TL", "TV", "LL", "LL_previous", "LL_self"):
            layers = {}
            for layer_id, stat in self.stats.get(path, {}).items():
                layers[layer_id] = {"steps": stat["steps"], "mean_mass": stat["sum"] / stat["steps"],
                    "target_present_steps": stat["target_present_steps"],
                    "mean_mass_when_target_present": stat["target_present_sum"] / stat["target_present_steps"]
                    if stat["target_present_steps"] else None}
            output[path] = {"layers": layers,
                            "mean_mass": sum(x["mean_mass"] for x in layers.values()) / len(layers) if layers else None}
        output["PathScore"] = {"mean_mass": sum(self.path_scores) / len(self.path_scores) if self.path_scores else None}
        return output


def decode_result(processor, sequences, prompt_length, latent_positions):
    generated = sequences[0, prompt_length:].detach().cpu().tolist()
    latent_set = set(latent_positions)
    indices = [position - prompt_length for position in latent_positions]
    if any(i < 0 or i >= len(generated) for i in indices):
        raise ValueError("Latent cache position does not align with generated sequence")
    visible = [token for i, token in enumerate(generated) if prompt_length + i not in latent_set]

    def decode(ids, skip=False):
        return processor.batch_decode([ids], skip_special_tokens=skip,
                                      clean_up_tokenization_spaces=False)[0]

    cleaned = decode(visible, True).strip()
    answers = re.findall(r"<answer>\s*(.*?)\s*</answer\s*>", cleaned, flags=re.DOTALL | re.IGNORECASE)
    return {"generated_token_ids": generated, "decoded_text": decode(generated),
            "decoded_text_without_latent_ids": decode(visible),
            "visible_token_ids": visible, "visible_text": cleaned,
            "predicted_answer": answers[-1].strip() if answers else cleaned,
            "answer_parse_method": "answer_tag" if answers else "full_visible_text_fallback",
            "latent_positions": list(latent_positions), "latent_generated_indices": indices,
            "entered_latent_mode": bool(indices), "latent_token_count": len(indices),
            "text_token_count": len(visible)}
