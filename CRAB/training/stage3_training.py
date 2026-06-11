import os
import pickle
import shutil
from pathlib import Path
from typing import Dict, List, Optional

import torch
from datasets import Dataset, DatasetDict
from transformers import Trainer, TrainingArguments
from transformers.tokenization_utils_base import PreTrainedTokenizerBase

from config.default_params import DEFAULT_MAX_LENGTH, DEFAULT_SEED
from config.reproducibility import set_global_seed
from config.training_config import finalize_training_args
from data.data_cache import load_stage1_model_weights
from data.data_loader import load_data_for_single_task
from data.data_preprocessing import preprocess_function_stage3
from data.data_utils import TaskInfo
from data.sample_types import SAMPLE_TYPE_ROUTINE
from evaluation.metrics import compute_metrics
from model.crab_model import CRABModel
from training.callbacks import SaveConfigCallback


def _load_stage2_dataset(output_dir: str) -> List[Dict]:
    stage2_dir = os.path.join(os.path.dirname(output_dir), "stage2")
    dataset_path = os.path.join(stage2_dir, "denoised_dataset.pkl")
    if not os.path.exists(dataset_path):
        raise FileNotFoundError(f"Stage 2 dataset not found: {dataset_path}")
    with open(dataset_path, "rb") as f:
        payload = pickle.load(f)
    data = payload.get("denoised_data")
    if not data:
        raise ValueError("Stage 2 dataset is empty or missing denoised_data.")
    return data


def _make_collator(task_type: str):
    def collate(features: List[Dict]) -> Dict:
        batch = {
            "input_ids": torch.tensor([item["input_ids"] for item in features], dtype=torch.long),
            "attention_mask": torch.tensor([item["attention_mask"] for item in features], dtype=torch.long),
        }
        if "labels" in features[0]:
            if task_type == "multilabel":
                batch["labels"] = torch.tensor([item["labels"] for item in features], dtype=torch.float)
            else:
                batch["labels"] = torch.tensor([item["labels"] for item in features], dtype=torch.long)

        embeddings = [item.get("denoised_embedding") for item in features]
        has_embeddings = [embedding is not None for embedding in embeddings]
        if any(has_embeddings):
            batch["denoised_embedding"] = embeddings
            batch["has_denoised_embedding"] = has_embeddings
            batch["sample_type"] = [item.get("sample_type", SAMPLE_TYPE_ROUTINE) for item in features]
        return batch

    return collate


def stage3_robust_training(
    task_info: TaskInfo,
    tokenizer: PreTrainedTokenizerBase,
    stage1_model_path: str,
    model_name_or_path: str,
    output_dir: str,
    training_args: Dict,
    preprocess_config: Dict,
    gradient_checkpointing: bool = False,
    cache_preprocessed_data: bool = False,
    preprocessed_data_dir: Optional[Path] = None,
    quick_test: bool = False,
    seed: Optional[int] = None,
) -> str:
    set_global_seed(seed if seed is not None else training_args.get("seed", DEFAULT_SEED))
    train_data = _load_stage2_dataset(output_dir)
    valid_data = load_data_for_single_task(
        task_info.valid_file,
        "valid",
        task_info.task_name,
        task_info.task_type,
        task_info.label_dict,
        task_info.class_label_dict,
    )
    if not train_data:
        raise ValueError("Stage 3 training data is empty.")
    if not valid_data:
        raise ValueError("Stage 3 validation data is empty.")

    if quick_test:
        train_data = train_data[: min(len(train_data), 200)]
        valid_data = valid_data[: min(len(valid_data), 200)]

    max_length = preprocess_config.get("max_length", DEFAULT_MAX_LENGTH)
    dataset = DatasetDict({
        "train": Dataset.from_list(train_data),
        "valid": Dataset.from_list(valid_data),
    })
    tokenized_datasets = DatasetDict({
        "train": dataset["train"].map(
            lambda examples: preprocess_function_stage3(
                examples,
                tokenizer,
                task_info,
                max_length,
                split="train",
            ),
            batched=True,
            batch_size=128,
            desc="Preprocess stage3 train data",
        ),
        "valid": dataset["valid"].map(
            lambda examples: preprocess_function_stage3(
                examples,
                tokenizer,
                task_info,
                max_length,
                split="valid",
            ),
            batched=True,
            batch_size=128,
            desc="Preprocess stage3 validation data",
        ),
    })

    model = CRABModel(
        model_name_or_path=model_name_or_path,
        num_labels=task_info.num_labels,
        task_type=task_info.task_type,
        gradient_checkpointing=gradient_checkpointing,
    )
    stage1_state_dict = load_stage1_model_weights(stage1_model_path)
    model.load_state_dict(stage1_state_dict, strict=False)

    training_args = finalize_training_args(training_args)

    trainer = Trainer(
        model=model,
        args=TrainingArguments(**training_args),
        train_dataset=tokenized_datasets["train"],
        eval_dataset=tokenized_datasets["valid"],
        processing_class=tokenizer,
        data_collator=_make_collator(task_info.task_type),
        compute_metrics=lambda eval_pred: compute_metrics(eval_pred, task_info),
        callbacks=[SaveConfigCallback()],
    )

    trainer.train()
    trainer.evaluate()

    final_model_path = os.path.join(output_dir, "stage3_final_model")
    trainer.save_model(final_model_path)

    stage1_config_path = Path(stage1_model_path) / "config.json"
    final_config_path = Path(final_model_path) / "config.json"
    if stage1_config_path.exists() and not final_config_path.exists():
        shutil.copy2(stage1_config_path, final_config_path)

    return final_model_path
