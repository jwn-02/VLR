"""Explicit single-device loading; no model access occurs at import time."""

from dataclasses import dataclass
from hashlib import sha256
from importlib.metadata import version, PackageNotFoundError
from pathlib import Path
import platform
import json

import torch
import transformers
from transformers import AutoConfig, AutoProcessor, BitsAndBytesConfig

DTYPES = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}


def dependency_versions():
    result = {"python": platform.python_version(), "cuda_runtime": torch.version.cuda}
    for name in ("torch", "transformers", "tokenizers", "accelerate", "bitsandbytes",
                 "qwen-vl-utils", "torchvision", "Pillow", "huggingface-hub"):
        try:
            result[name] = version(name)
        except PackageNotFoundError:
            result[name] = None
    return result


def validate_config(config):
    """Validate architecture; mirror existing text dimensions for legacy LVR code.

    Missing architecture switches are errors, never guessed. Aliases only copy
    existing nested dimensions and cannot alter the text or LVR-head dimensions.
    """
    if config.model_type != "qwen2_5_vl":
        raise ValueError("Expected a Qwen2.5-VL LVR checkpoint")
    for name in ("lvr_head", "latent_end_token"):
        if type(getattr(config, name, None)) is not bool:
            raise ValueError(f"Checkpoint must explicitly define boolean {name}")
    if config.lvr_head and getattr(config, "lvr_head_type", None) not in ("simple", "glu"):
        raise ValueError("Unsupported/missing checkpoint lvr_head_type")
    if getattr(config, "loss_lvr_fct", None) not in ("mse", "mae", "cosine"):
        raise ValueError("Checkpoint must define supported loss_lvr_fct for existing forward")
    text = config.text_config
    if getattr(text, "use_sliding_window", False) or "sliding_attention" in text.layer_types:
        raise ValueError("Sliding-window checkpoints are unsupported")
    if text.num_attention_heads % text.num_key_value_heads:
        raise ValueError("Invalid GQA dimensions")
    ids = []
    for name in ("lvr_start_id", "lvr_end_id", "image_token_id"):
        token = getattr(config, name, None)
        if type(token) is not int or not 0 <= token < text.vocab_size:
            raise ValueError(f"Invalid/missing {name}")
        ids.append(token)
    if len(set(ids)) != len(ids):
        raise ValueError("LVR boundary and image token IDs must differ")
    aliases = []
    for name in ("hidden_size", "intermediate_size", "hidden_act"):
        value = getattr(text, name)
        if hasattr(config, name) and getattr(config, name) != value:
            raise ValueError(f"Conflicting top-level/text_config {name}")
        if not hasattr(config, name):
            setattr(config, name, value)
            aliases.append(name)
    return aliases


@dataclass
class LoadedModel:
    model: object
    processor: object
    device: torch.device
    metadata: dict


def load_model(model_name, *, dtype="bf16", quantization="none", device="cuda:0",
               revision=None, local_files_only=False):
    if transformers.__version__ != "4.54.0":
        raise RuntimeError("Requires transformers==4.54.0")
    if dtype not in DTYPES or quantization not in ("none", "4bit"):
        raise ValueError("Invalid dtype or quantization")
    target = torch.device(device)
    if target.type not in ("cpu", "cuda"):
        raise ValueError("Only one CPU or CUDA device is supported")
    if target.type == "cuda":
        if not torch.cuda.is_available():
            raise ValueError("CUDA is unavailable; use --device cpu --dtype fp32 for CPU")
        target = torch.device("cuda", target.index if target.index is not None else 0)
        if target.index >= torch.cuda.device_count():
            raise ValueError("Requested GPU does not exist")
        with torch.cuda.device(target):
            if dtype == "bf16" and not torch.cuda.is_bf16_supported():
                raise ValueError("Requested GPU does not support BF16; select fp16/fp32")
    if quantization == "4bit" and target.type != "cuda":
        raise ValueError("4-bit loading requires a CUDA device")

    source = Path(model_name).expanduser()
    is_local = source.is_dir()
    if (source.is_absolute() or str(model_name).startswith((".", "~"))) and not is_local:
        raise ValueError(f"Local checkpoint directory does not exist: {source}")
    name = str(source.resolve()) if is_local else str(model_name)
    common = {"local_files_only": local_files_only, "trust_remote_code": False}
    if revision is not None and not is_local:
        common["revision"] = revision
    config = AutoConfig.from_pretrained(name, **common)
    if getattr(config, "quantization_config", None):
        raise ValueError("Pre-quantized checkpoints are unsupported; use original weights with --quantization 4bit")
    aliases = validate_config(config)
    resolved = getattr(config, "_commit_hash", None)
    if resolved and not is_local:
        common["revision"] = resolved  # weights and processor use the same resolved revision
    from src.model.qwen_lvr_model import QwenWithLVR
    options = dict(config=config, torch_dtype=DTYPES[dtype], attn_implementation="eager",
                   device_map={"": str(target)}, output_loading_info=True)
    if quantization == "4bit":
        options["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=DTYPES[dtype])
    model, info = QwenWithLVR.from_pretrained(name, **common, **options)
    failures = {key: info.get(key) for key in
                ("missing_keys", "unexpected_keys", "mismatched_keys", "error_msgs") if info.get(key)}
    if failures:
        raise ValueError(f"Checkpoint does not load exactly into QwenWithLVR: {failures}")
    model.eval()
    model.config.output_attentions = False
    model.model.language_model.config.output_attentions = False
    if model.model.language_model.config._attn_implementation != "eager":
        raise RuntimeError("Loader failed to select eager decoder attention")
    processor = AutoProcessor.from_pretrained(name, **common)
    for token, field in (("<|lvr_start|>", "lvr_start_id"), ("<|lvr_end|>", "lvr_end_id")):
        if processor.tokenizer.convert_tokens_to_ids(token) != getattr(config, field):
            raise ValueError(f"Processor/checkpoint token mismatch: {token}")
    metadata = {"source": name, "is_local": is_local, "requested_revision": revision,
                "resolved_revision": resolved, "dtype": dtype, "quantization": quantization,
                "device": str(target), "attention_backend": "eager",
                "lvr_head": config.lvr_head, "lvr_head_type": getattr(config, "lvr_head_type", None),
                "latent_end_token": config.latent_end_token, "config_aliases": aliases,
                "dependencies": dependency_versions(), "config": config.to_dict()}
    if is_local:
        config_file = source / "config.json"
        metadata["local_config_sha256"] = sha256(config_file.read_bytes()).hexdigest()
        metadata["local_weight_files"] = [
            {"name": p.name, "size": p.stat().st_size, "mtime_ns": p.stat().st_mtime_ns}
            for p in sorted(source.iterdir()) if p.suffix in (".safetensors", ".bin")]
        provenance = source / "lvr_source.json"
        if provenance.is_file():
            metadata["download_provenance"] = json.loads(provenance.read_text())
    return LoadedModel(model, processor, target, metadata)
