import hashlib
import json
import os
from pathlib import Path
from typing import Dict, Optional

import torch
from datasets import DatasetDict
from transformers.tokenization_utils_base import PreTrainedTokenizerBase


def generate_cache_key(
    train_file: Path,
    valid_file: Path,
    task_name: str,
    max_length: int,
    stage: str = "stage1",
    tokenizer: Optional[PreTrainedTokenizerBase] = None,
    task_type: Optional[str] = None,
) -> str:
    tokenizer_name = tokenizer.__class__.__name__ if tokenizer is not None else "unknown"
    tokenizer_length = getattr(tokenizer, "model_max_length", "unknown") if tokenizer is not None else "unknown"
    parts = [
        stage,
        task_name,
        str(train_file.resolve()) if Path(train_file).exists() else str(train_file),
        str(valid_file.resolve()) if Path(valid_file).exists() else str(valid_file),
        str(int(os.path.getmtime(train_file))) if Path(train_file).exists() else "0",
        str(int(os.path.getmtime(valid_file))) if Path(valid_file).exists() else "0",
        str(max_length),
        tokenizer_name,
        str(tokenizer_length),
        str(task_type or "unknown"),
    ]
    return hashlib.md5("|".join(parts).encode("utf-8")).hexdigest()[:16]


def load_cached_dataset(
    cache_dir: Path,
    cache_key: str,
    task_name: str,
    max_length: int,
    task_type: str,
    tokenizer: Optional[PreTrainedTokenizerBase] = None,
    train_file: Optional[Path] = None,
    valid_file: Optional[Path] = None,
    cache_enabled: bool = False,
    stage: Optional[str] = None,
) -> Optional[DatasetDict]:
    if not cache_enabled:
        return None
    task_cache_dir = Path(cache_dir) / f"{task_name}_{cache_key}"
    train_path = task_cache_dir / "train"
    valid_path = task_cache_dir / "valid"
    meta_path = task_cache_dir / "cache_meta.json"
    if not (train_path.exists() and valid_path.exists() and meta_path.exists()):
        return None

    try:
        with meta_path.open("r", encoding="utf-8") as f:
            meta = json.load(f)
        if meta.get("task_name") != task_name:
            return None
        if meta.get("max_length") != max_length:
            return None
        if meta.get("task_type") != task_type:
            return None
        if stage is not None and meta.get("stage") != stage:
            return None
        if tokenizer is not None and meta.get("tokenizer_class") != tokenizer.__class__.__name__:
            return None

        from datasets import load_from_disk

        dataset = DatasetDict({
            "train": load_from_disk(str(train_path)),
            "valid": load_from_disk(str(valid_path)),
        })
        return dataset
    except Exception:
        return None


def save_cached_dataset(
    dataset: DatasetDict,
    cache_dir: Path,
    cache_key: str,
    task_name: str,
    max_length: int,
    task_type: str,
    tokenizer: Optional[PreTrainedTokenizerBase] = None,
    train_file: Optional[Path] = None,
    valid_file: Optional[Path] = None,
    train_data_size: Optional[int] = None,
    valid_data_size: Optional[int] = None,
    stage: Optional[str] = None,
) -> None:
    if not isinstance(dataset, DatasetDict) or "train" not in dataset or "valid" not in dataset:
        return
    task_cache_dir = Path(cache_dir) / f"{task_name}_{cache_key}"
    task_cache_dir.mkdir(parents=True, exist_ok=True)
    dataset["train"].save_to_disk(str(task_cache_dir / "train"))
    dataset["valid"].save_to_disk(str(task_cache_dir / "valid"))

    meta = {
        "task_name": task_name,
        "task_type": task_type,
        "max_length": max_length,
        "stage": stage,
        "tokenizer_class": tokenizer.__class__.__name__ if tokenizer is not None else None,
        "train_file": str(train_file) if train_file is not None else None,
        "valid_file": str(valid_file) if valid_file is not None else None,
        "train_data_size": train_data_size,
        "valid_data_size": valid_data_size,
    }
    with (task_cache_dir / "cache_meta.json").open("w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2, ensure_ascii=False)


def load_stage1_model_weights(model_path: str) -> Dict[str, torch.Tensor]:
    safetensors_path = os.path.join(model_path, "model.safetensors")
    pytorch_bin_path = os.path.join(model_path, "pytorch_model.bin")
    if os.path.exists(safetensors_path):
        try:
            import safetensors.torch

            return safetensors.torch.load_file(safetensors_path)
        except ImportError:
            pass
    if os.path.exists(pytorch_bin_path):
        return torch.load(pytorch_bin_path, map_location="cpu")
    raise FileNotFoundError(f"Stage 1 model weights not found in {model_path}")
