"""CRAB training CLI."""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
from pathlib import Path
from typing import Dict, Optional

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import torch

from config.default_params import (
    DEFAULT_BATCH_SIZE,
    DEFAULT_CACHE_PREPROCESSED_DATA,
    DEFAULT_GB_HIGH_QUALITY_RATIO,
    DEFAULT_GB_LOW_QUALITY_RATIO,
    DEFAULT_GB_MAX_CLUSTERS,
    DEFAULT_GB_MULTI_LABEL_VOTE_ENABLE,
    DEFAULT_GB_MULTI_LABEL_VOTE_GAMMA,
    DEFAULT_GB_PURITY,
    DEFAULT_GRADIENT_ACCUMULATION_STEPS,
    DEFAULT_LEARNING_RATE,
    DEFAULT_MAX_LENGTH,
    DEFAULT_NUM_PROC,
    DEFAULT_QUICK_TEST,
    DEFAULT_QUICK_TEST_STAGE1_EPOCHS,
    DEFAULT_QUICK_TEST_STAGE3_EPOCHS,
    DEFAULT_SEED,
    DEFAULT_STAGE1_EPOCHS,
    DEFAULT_STAGE3_EPOCHS,
    DEFAULT_USE_FP16,
    DEFAULT_WARMUP_RATIO,
)
from config.task_specific_params import build_gb_config
from config.training_config import build_preprocess_config, build_training_args
from data.data_loader import load_json
from data.data_utils import TaskInfo, build_tokenizer
from training.trainer import train_crab

logging.basicConfig(level=logging.INFO, format="%(levelname)s - %(message)s")
logger = logging.getLogger(__name__)

LABEL_FIELDS = ("labels", "label", "_id", "classes", "category")


def _label_from_record(record: dict):
    for key in LABEL_FIELDS:
        value = record.get(key)
        if value is not None:
            return value
    return None


def _build_label_dict(num_labels: int, label_file: Optional[Path]) -> Dict[str, int]:
    if label_file and label_file.exists():
        return {str(k): int(v) for k, v in load_json(label_file).items()}
    return {str(i): i for i in range(num_labels)}


def _infer_num_labels(train_file: Path, task_type: str) -> int:
    max_label, max_len = -1, 0
    with train_file.open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            raw = _label_from_record(json.loads(line))
            if raw is None:
                continue
            if task_type == "multilabel":
                if isinstance(raw, list):
                    max_len = max(max_len, len(raw))
                    for value in raw:
                        if isinstance(value, int):
                            max_label = max(max_label, value)
                continue
            if isinstance(raw, int):
                max_label = max(max_label, raw)
            elif isinstance(raw, list) and raw:
                try:
                    max_label = max(max_label, int(raw[0]))
                except (TypeError, ValueError):
                    pass
    if task_type == "multilabel":
        if max_len:
            return max_len
        if max_label >= 0:
            return max_label + 1
    elif max_label >= 0:
        return max_label + 1
    raise ValueError(f"Could not infer num_labels from {train_file}")


def parse_args():
    p = argparse.ArgumentParser(description="CRAB training")
    p.add_argument("--train_file", required=True)
    p.add_argument("--valid_file", required=True)
    p.add_argument("--model_name_or_path", required=True)
    p.add_argument("--output_dir", default=str(ROOT / "output" / "crab"))
    p.add_argument("--task_name", default="task")
    p.add_argument("--task_type", choices=["multilabel", "multiclass"], default="multilabel")
    p.add_argument("--num_labels", type=int, default=None)
    p.add_argument("--label_file", default=None)
    p.add_argument("--max_length", type=int, default=DEFAULT_MAX_LENGTH)
    p.add_argument("--batch_size", type=int, default=DEFAULT_BATCH_SIZE)
    p.add_argument("--gradient_accumulation_steps", type=int, default=DEFAULT_GRADIENT_ACCUMULATION_STEPS)
    p.add_argument("--learning_rate", type=float, default=DEFAULT_LEARNING_RATE)
    p.add_argument("--stage1_epochs", type=float, default=DEFAULT_STAGE1_EPOCHS)
    p.add_argument("--stage3_epochs", type=float, default=DEFAULT_STAGE3_EPOCHS)
    p.add_argument("--warmup_ratio", type=float, default=DEFAULT_WARMUP_RATIO)
    p.add_argument("--seed", type=int, default=DEFAULT_SEED)
    p.add_argument("--num_proc", type=int, default=DEFAULT_NUM_PROC)
    p.add_argument("--gradient_checkpointing", action="store_true")
    p.add_argument("--use_fp16", action="store_true", default=DEFAULT_USE_FP16)
    p.add_argument("--no_fp16", action="store_false", dest="use_fp16")
    p.set_defaults(quick_test=DEFAULT_QUICK_TEST)
    p.add_argument("--quick_test", action="store_true", dest="quick_test")
    p.add_argument("--no_quick_test", action="store_false", dest="quick_test")
    p.add_argument("--gb_purity", type=float, default=DEFAULT_GB_PURITY)
    p.add_argument("--gb_max_clusters", type=int, default=DEFAULT_GB_MAX_CLUSTERS)
    p.add_argument("--high_quality_ratio", type=float, default=DEFAULT_GB_HIGH_QUALITY_RATIO)
    p.add_argument("--low_quality_ratio", type=float, default=DEFAULT_GB_LOW_QUALITY_RATIO)
    p.set_defaults(cache_preprocessed_data=DEFAULT_CACHE_PREPROCESSED_DATA)
    p.add_argument("--cache_preprocessed_data", action="store_true", dest="cache_preprocessed_data")
    p.add_argument("--no_cache_preprocessed_data", action="store_false", dest="cache_preprocessed_data")
    p.add_argument("--preprocessed_data_dir", default=None)
    return p.parse_args()


def main():
    args = parse_args()
    train_file, valid_file = Path(args.train_file), Path(args.valid_file)
    for path in (train_file, valid_file):
        if not path.exists():
            raise FileNotFoundError(path)

    num_labels = args.num_labels or _infer_num_labels(train_file, args.task_type)
    label_dict = _build_label_dict(num_labels, Path(args.label_file) if args.label_file else None)
    task_info = TaskInfo(
        task_name=args.task_name,
        label_dict=label_dict,
        num_labels=num_labels,
        train_file=train_file,
        valid_file=valid_file,
        task_type=args.task_type,
        class_label_dict=label_dict if args.task_type == "multiclass" else None,
    )

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    stage1_epochs, stage3_epochs = args.stage1_epochs, args.stage3_epochs
    if args.quick_test:
        if stage1_epochs == DEFAULT_STAGE1_EPOCHS:
            stage1_epochs = DEFAULT_QUICK_TEST_STAGE1_EPOCHS
        if stage3_epochs == DEFAULT_STAGE3_EPOCHS:
            stage3_epochs = DEFAULT_QUICK_TEST_STAGE3_EPOCHS

    cache_dir = Path(args.preprocessed_data_dir) if args.preprocessed_data_dir else (
        output_dir / "preprocessed_cache" if args.cache_preprocessed_data else None
    )
    if cache_dir:
        cache_dir.mkdir(parents=True, exist_ok=True)

    gb_config = build_gb_config(task_type=args.task_type)
    gb_config.update({
        "max_length": args.max_length,
        "purity_threshold": args.gb_purity,
        "max_clusters": args.gb_max_clusters,
        "high_quality_ratio": args.high_quality_ratio,
        "low_quality_ratio": args.low_quality_ratio,
        "multi_label_vote": {"enable": DEFAULT_GB_MULTI_LABEL_VOTE_ENABLE, "gamma": DEFAULT_GB_MULTI_LABEL_VOTE_GAMMA},
        "seed": args.seed,
    })

    training_args = build_training_args(
        output_dir=str(output_dir),
        task_type=args.task_type,
        stage="stage1",
        per_device_train_batch_size=args.batch_size,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        learning_rate=args.learning_rate,
        warmup_ratio=args.warmup_ratio,
        seed=args.seed,
        fp16=args.use_fp16 and torch.cuda.is_available(),
    )
    training_args["gradient_checkpointing"] = args.gradient_checkpointing

    results = train_crab(
        task_info=task_info,
        tokenizer=build_tokenizer(args.model_name_or_path),
        model_name_or_path=args.model_name_or_path,
        output_dir=str(output_dir),
        training_args=training_args,
        preprocess_config=build_preprocess_config(
            task_type=args.task_type, max_length=args.max_length, num_proc=args.num_proc
        ),
        gb_config=gb_config,
        gradient_checkpointing=args.gradient_checkpointing,
        cache_preprocessed_data=args.cache_preprocessed_data,
        preprocessed_data_dir=cache_dir,
        stage1_epochs=stage1_epochs,
        stage3_epochs=stage3_epochs,
        quick_test=args.quick_test,
        seed=args.seed,
    )
    logger.info("done: %s", results)


if __name__ == "__main__":
    main()
