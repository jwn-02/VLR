"""Only selected post-softmax slices leave the accelerator."""

from pathlib import Path
import torch


class DirectorySink:
    """One CPU-only torch artifact per forward; refuses accidental overwrites."""

    def __init__(self, directory):
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=True)

    def __call__(self, record):
        path = self.directory / f"step_{record['step']:06d}.pt"
        with path.open("xb") as stream:
            torch.save(record, stream)


class AttentionCollector:
    """A sink streams records to disk; without one, retains CPU records only.

    weights: [query_heads, 1, target_keys]; mass: [query_heads, 1].
    Empty target sets have mass zero and target_count zero (no renormalization).
    Prefill has metadata only, avoiding quadratic storage.
    """

    def __init__(self, sink=None, save_raw=True):
        self.sink = sink
        self.save_raw = save_raw
        self.records = []
        self.pending = None

    def begin(self, context):
        self.pending = {**context.metadata(), "layers": {}}

    def capture(self, layer, weights, context):
        if context.phase == "prefill":
            return
        if weights.shape[0] != 1 or weights.shape[2] != 1:
            raise ValueError("Expected decoding attention [1, heads, 1, keys]")
        if layer in self.pending["layers"]:
            raise RuntimeError("Decoder layer observed twice in one forward")
        paths = {}
        for path, positions in context.targets().items():
            if any(p < 0 or p >= weights.shape[-1] for p in positions):
                raise ValueError("Target position outside attention key axis")
            indices = torch.tensor(positions, dtype=torch.long, device=weights.device)
            selected = weights[0].index_select(-1, indices).detach()
            sliced = selected.to(device="cpu", copy=True) if self.save_raw else None
            mass = (sliced if self.save_raw else selected).float().sum(dim=-1).cpu()
            if not torch.isfinite(mass).all():
                diagnostic = {
                    "error": "nonfinite_attention_mass", "step": context.step,
                    "phase": context.phase, "query_positions": list(context.query_positions),
                    "layer": layer, "path": path, "key_positions": list(positions),
                    "attention_dtype": str(weights.dtype),
                    "attention_shape": list(weights.shape),
                    "nonfinite_head_query_indices": (~torch.isfinite(mass)).nonzero().tolist(),
                }
                reporter = getattr(self.sink, "numerical_error", None)
                if reporter is not None:
                    reporter(diagnostic)
                raise FloatingPointError(
                    f"Non-finite attention mass: step={context.step}, phase={context.phase}, "
                    f"query={context.query_positions}, layer={layer}, path={path}, "
                    f"head/query={diagnostic['nonfinite_head_query_indices']}; "
                    "do not replace NaN/Inf with zero or enable allow_nan")
            paths[path] = {"key_positions": positions, "target_count": len(positions),
                           "mass": mass,
                           "layer_mass": mass.mean().item()}
            if self.save_raw:
                paths[path]["weights"] = sliced
        if context.phase == "text" and hasattr(self, "lv_masses"):
            positions = context.previous_latent_positions
            lv = torch.tensor([self.lv_masses[p] for p in positions], device=weights.device, dtype=torch.float32)
            tl = weights[0, :, 0, list(positions)].detach().float()
            paths["TL"]["path_score_per_head"] = (tl * lv).sum(-1).cpu().tolist()
            paths["TL"]["path_score"] = (tl * lv).sum(-1).mean().item()
            paths["TL"]["per_key_mean_attention"] = tl.mean(0).cpu().tolist()
        self.pending["layers"][layer] = paths

    def finish(self, expected_layers):
        record = self.pending
        if record["phase"] != "prefill" and set(record["layers"]) != set(expected_layers):
            raise RuntimeError("Not all decoder layers were observed")
        paths = next(iter(record["layers"].values()), {})
        record["step_mass"] = {
            path: sum(layer[path]["layer_mass"] for layer in record["layers"].values())
            / len(record["layers"]) for path in paths
        }
        if self.sink is None:
            self.records.append(record)
        else:
            self.sink(record)
        self.pending = None
        return record

    def abort(self):
        self.pending = None
