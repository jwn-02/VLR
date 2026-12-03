from dataclasses import dataclass
import math


@dataclass(frozen=True)
class InterventionConfig:
    gamma_lv: float = 0.0
    gamma_tl: float = 0.0
    target_layers: tuple[int, ...] | None = None
    target_heads: tuple[int, ...] | None = None
    mask_lv: bool = False
    mask_tl: bool = False
    tl_weighting: str = "uniform"
    attention_compute_dtype: str = "native"

    def __post_init__(self):
        if self.attention_compute_dtype not in ("native", "fp32"):
            raise ValueError("attention_compute_dtype must be native or fp32")
        from .path_weights import MODES
        if self.tl_weighting not in MODES:
            raise ValueError("Unknown TL weighting mode")
        if not all(math.isfinite(x) for x in (self.gamma_lv, self.gamma_tl)):
            raise ValueError("Gamma must be finite; use mask_lv/mask_tl for masking")
        for name in ("target_layers", "target_heads"):
            values = getattr(self, name)
            if values is not None:
                values = tuple(values)
                if any(type(i) is not int or i < 0 for i in values):
                    raise ValueError(f"{name} must contain nonnegative integer indices")
                if len(set(values)) != len(values):
                    raise ValueError(f"Duplicate indices in {name}")
                object.__setattr__(self, name, values)

    def validate_dimensions(self, layers: int, heads: int):
        for name, size in (("target_layers", layers), ("target_heads", heads)):
            indices = getattr(self, name)
            if indices is not None and any(i >= size for i in indices):
                raise ValueError(f"{name} index exceeds model dimension {size}")

    @property
    def is_noop(self):
        return not (self.gamma_lv or self.gamma_tl or self.mask_lv or self.mask_tl)
