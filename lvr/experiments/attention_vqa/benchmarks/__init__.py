from .ocrbench import load_ocrbench, score_ocrbench
from .mmvp import load_mmvp, score_mmvp


def load_samples(benchmark, annotations, image_root):
    return {"ocrbench": load_ocrbench, "mmvp": load_mmvp}[benchmark](annotations, image_root)


def score_sample(sample, prediction, judgment=None):
    return (score_ocrbench(sample, prediction) if sample["benchmark"] == "ocrbench"
            else score_mmvp(sample, prediction, judgment))
