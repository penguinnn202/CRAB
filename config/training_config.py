from typing import Any, Dict

from config.default_params import (
    DEFAULT_BATCH_SIZE,
    DEFAULT_GRADIENT_ACCUMULATION_STEPS,
    DEFAULT_LEARNING_RATE,
    DEFAULT_MAX_LENGTH,
    DEFAULT_MAX_TRAIN_EPOCHS,
    DEFAULT_NUM_PROC,
    DEFAULT_OPTIMIZER,
    DEFAULT_PER_DEVICE_EVAL_BATCH_SIZE,
    DEFAULT_SEED,
    DEFAULT_STAGE1_EPOCHS,
    DEFAULT_STAGE3_EPOCHS,
    DEFAULT_USE_FP16,
    DEFAULT_WARMUP_RATIO,
)
from config.task_specific_params import get_task_params
from evaluation.metrics import CHECKPOINT_METRIC


def _use_fp16() -> bool:
    if not DEFAULT_USE_FP16:
        return False
    try:
        import torch

        return torch.cuda.is_available()
    except ImportError:
        return False


def finalize_training_args(training_args: Dict[str, Any]) -> Dict[str, Any]:
    args = dict(training_args)
    args.setdefault("eval_strategy", "epoch")
    args.setdefault("save_strategy", "epoch")
    args.setdefault("logging_strategy", "epoch")
    args.setdefault("load_best_model_at_end", True)
    args.setdefault("metric_for_best_model", CHECKPOINT_METRIC)
    args.setdefault("greater_is_better", True)
    args.setdefault("save_total_limit", 1)
    args.setdefault("remove_unused_columns", False)
    args.setdefault("report_to", [])
    if "fp16" not in args:
        args["fp16"] = _use_fp16()
    args.pop("save_steps", None)
    args.pop("gradient_checkpointing", None)
    return args


def build_preprocess_config(task_type: str = "multilabel", **overrides: Any) -> Dict[str, Any]:
    params = get_task_params(task_type)
    config = {
        "max_length": params.get("max_length", DEFAULT_MAX_LENGTH),
        "num_proc": DEFAULT_NUM_PROC,
    }
    config.update(overrides)
    return config


def build_training_args(
    output_dir: str,
    task_type: str = "multilabel",
    stage: str = "stage1",
    **overrides: Any,
) -> Dict[str, Any]:
    params = get_task_params(task_type)
    if stage == "stage3":
        num_train_epochs = params.get("stage3_epochs", DEFAULT_STAGE3_EPOCHS)
    else:
        num_train_epochs = params.get("stage1_epochs", DEFAULT_STAGE1_EPOCHS)

    args: Dict[str, Any] = {
        "output_dir": output_dir,
        "num_train_epochs": num_train_epochs,
        "per_device_train_batch_size": params.get("batch_size", DEFAULT_BATCH_SIZE),
        "per_device_eval_batch_size": DEFAULT_PER_DEVICE_EVAL_BATCH_SIZE,
        "gradient_accumulation_steps": params.get(
            "gradient_accumulation_steps", DEFAULT_GRADIENT_ACCUMULATION_STEPS
        ),
        "learning_rate": params.get("learning_rate", DEFAULT_LEARNING_RATE),
        "warmup_ratio": params.get("warmup_ratio", DEFAULT_WARMUP_RATIO),
        "optim": DEFAULT_OPTIMIZER,
        "eval_strategy": "epoch",
        "save_strategy": "epoch",
        "logging_strategy": "epoch",
        "load_best_model_at_end": True,
        "metric_for_best_model": CHECKPOINT_METRIC,
        "greater_is_better": True,
        "save_total_limit": 1,
        "remove_unused_columns": False,
        "report_to": [],
        "seed": DEFAULT_SEED,
        "fp16": _use_fp16(),
        "dataloader_num_workers": 0,
    }
    args = finalize_training_args(args)
    for key, value in overrides.items():
        if value is not None:
            args[key] = value
    return finalize_training_args(args)
