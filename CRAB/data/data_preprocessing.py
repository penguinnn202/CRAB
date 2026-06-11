from typing import Dict

import numpy as np
import torch
from transformers.tokenization_utils_base import PreTrainedTokenizerBase

from data.data_utils import TaskInfo
from data.sample_types import SAMPLE_TYPE_ROUTINE


def _base_tokenize(tokenizer: PreTrainedTokenizerBase, texts, max_length: int) -> Dict:
    return tokenizer(
        texts,
        truncation=True,
        padding="max_length",
        max_length=max_length,
        return_attention_mask=True,
    )


def _normalize_multilabel(label, num_labels: int):
    if isinstance(label, torch.Tensor):
        values = label.detach().cpu().tolist()
    elif isinstance(label, np.ndarray):
        values = label.tolist()
    elif isinstance(label, list):
        values = label
    else:
        values = [label]
    values = [float(x) for x in values]
    if len(values) < num_labels:
        values.extend([0.0] * (num_labels - len(values)))
    elif len(values) > num_labels:
        values = values[:num_labels]
    return [1.0 if x >= 0.5 else 0.0 for x in values]


def _add_labels(tokenized: Dict, examples: Dict, task_info: TaskInfo) -> None:
    if "labels" not in examples:
        return
    if task_info.task_type == "multilabel":
        tokenized["labels"] = [
            _normalize_multilabel(label, task_info.num_labels)
            for label in examples["labels"]
        ]
    else:
        tokenized["labels"] = examples["labels"]


def preprocess_function_stage1(
    examples: Dict,
    tokenizer: PreTrainedTokenizerBase,
    task_info: TaskInfo,
    max_length: int,
) -> Dict:
    tokenized = _base_tokenize(tokenizer, examples["text"], max_length)
    _add_labels(tokenized, examples, task_info)
    tokenized["idx"] = examples.get("idx", list(range(len(examples["text"]))))
    if "original_labels" in examples:
        if task_info.task_type == "multilabel":
            tokenized["original_labels"] = [
                _normalize_multilabel(label, task_info.num_labels)
                for label in examples["original_labels"]
            ]
        else:
            tokenized["original_labels"] = examples["original_labels"]
    return tokenized


def _normalize_embedding(embedding):
    if embedding is None:
        return None
    if isinstance(embedding, torch.Tensor):
        embedding = embedding.detach().cpu().numpy()
    if isinstance(embedding, np.ndarray):
        if embedding.ndim == 0:
            return None
        embedding = embedding.squeeze().astype(np.float32).tolist()
    elif not isinstance(embedding, list):
        embedding = np.asarray(embedding)
        if embedding.ndim == 0:
            return None
        embedding = embedding.squeeze().astype(np.float32).tolist()
    return [float(x) for x in embedding] if len(embedding) > 0 else None


def preprocess_function_stage3(
    examples: Dict,
    tokenizer: PreTrainedTokenizerBase,
    task_info: TaskInfo,
    max_length: int,
    split: str = "train",
) -> Dict:
    tokenized = _base_tokenize(tokenizer, examples["text"], max_length)
    _add_labels(tokenized, examples, task_info)
    if split == "train":
        embeddings = examples.get("denoised_embedding", [None] * len(examples["text"]))
        tokenized["denoised_embedding"] = [_normalize_embedding(emb) for emb in embeddings]
        tokenized["sample_type"] = examples.get(
            "sample_type", [SAMPLE_TYPE_ROUTINE] * len(examples["text"])
        )
    return tokenized
