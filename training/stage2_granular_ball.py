import copy
import os
import pickle
from typing import Dict, List, Optional, Tuple, Union

import numpy as np
import torch
from transformers.tokenization_utils_base import PreTrainedTokenizerBase

from config.default_params import (
    DEFAULT_BATCH_SIZE,
    DEFAULT_GB_MAX_CLUSTERS,
    DEFAULT_GB_MULTICLASS_VOTING_THRESHOLD_MIN,
    DEFAULT_GB_MULTICLASS_VOTING_THRESHOLD_RATIO,
    DEFAULT_GB_MULTI_LABEL_VOTE_ENABLE,
    DEFAULT_GB_MULTI_LABEL_VOTE_GAMMA,
    DEFAULT_GB_PURITY,
    DEFAULT_GB_SIMILARITY_THRESHOLD,
    DEFAULT_GB_TOP_K_VOTING,
    DEFAULT_GB_TYPING_SIMILARITY_THRESHOLD,
    DEFAULT_GB_VOTING_THRESHOLD,
    DEFAULT_MAX_LENGTH,
    DEFAULT_QUICK_TEST_MAX_EVAL_SAMPLES,
    DEFAULT_SEED,
)
from config.reproducibility import set_global_seed
from data.data_cache import load_stage1_model_weights
from data.data_loader import load_data_for_single_task
from data.sample_types import SAMPLE_TYPE_CONSISTENT, SAMPLE_TYPE_ROUTINE, SAMPLE_TYPE_UNCHANGED
from data.data_utils import TaskInfo
from denoising.denoise_processor import denoise_low_confidence_samples
from evaluation.feature_extractor import extract_features_for_selected_samples
from evaluation.sample_evaluator import evaluate_all_samples_in_stage2, get_optimal_encode_batch_size
from model.crab_model import CRABModel
from model.granular_ball_builder import GranularBallBuilder


def _embedding_to_list(feature) -> List[float]:
    if isinstance(feature, torch.Tensor):
        feature = feature.detach().cpu().numpy()
    if isinstance(feature, np.ndarray):
        feature = feature.squeeze().astype(np.float32).tolist()
    elif not isinstance(feature, list):
        feature = np.asarray(feature).squeeze().astype(np.float32).tolist()
    return [float(x) for x in feature]


def _normalize_label(label, task_info: TaskInfo):
    if task_info.task_type == "multilabel":
        if isinstance(label, np.ndarray):
            label = label.tolist()
        if not isinstance(label, list):
            label = [label]
        label = [int(x) for x in label]
        if len(label) < task_info.num_labels:
            label.extend([0] * (task_info.num_labels - len(label)))
        return label[: task_info.num_labels]
    if isinstance(label, np.ndarray):
        label = int(np.asarray(label).squeeze())
    return int(label)


def _build_processed_dataset(
    full_train_data: List[Dict],
    denoised_samples: Dict,
    unchanged_sample_indices: List[int],
    task_info: TaskInfo,
) -> Tuple[List[Dict], List[List[float]]]:
    unchanged_set = set(unchanged_sample_indices)
    processed_data = []
    processed_embeddings = []

    for idx, original_sample in enumerate(full_train_data):
        sample = copy.deepcopy(original_sample)
        sample["original_labels"] = copy.deepcopy(original_sample.get("labels"))

        if idx in denoised_samples:
            item = denoised_samples[idx]
            if len(item) == 3:
                feature, label, sample_type = item
            else:
                feature, label = item
                sample_type = SAMPLE_TYPE_CONSISTENT
            embedding = _embedding_to_list(feature)
            sample["labels"] = _normalize_label(label, task_info)
            sample["denoised_embedding"] = embedding
            sample["sample_type"] = sample_type
            processed_embeddings.append(embedding)
        elif idx in unchanged_set:
            sample["denoised_embedding"] = None
            sample["sample_type"] = SAMPLE_TYPE_UNCHANGED
        else:
            sample["denoised_embedding"] = None
            sample["sample_type"] = SAMPLE_TYPE_ROUTINE

        processed_data.append(sample)

    return processed_data, processed_embeddings


def stage2_build_granular_balls(
    task_info: TaskInfo,
    tokenizer: PreTrainedTokenizerBase,
    stage1_model_path: str,
    model_name_or_path: str,
    output_dir: str,
    gb_config: Dict,
    train_batch_size: Optional[int] = None,
    quick_test: bool = False,
    seed: Optional[int] = None,
) -> Tuple[np.ndarray, Union[np.ndarray, List]]:
    set_global_seed(seed if seed is not None else gb_config.get("seed", DEFAULT_SEED))
    os.makedirs(output_dir, exist_ok=True)

    model = CRABModel(
        model_name_or_path=model_name_or_path,
        num_labels=task_info.num_labels,
        task_type=task_info.task_type,
    )
    model.load_state_dict(load_stage1_model_weights(stage1_model_path), strict=False)
    model.eval()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)

    train_data = load_data_for_single_task(
        task_info.train_file,
        "train",
        task_info.task_name,
        task_info.task_type,
        task_info.label_dict,
        task_info.class_label_dict,
    )
    if not train_data:
        raise ValueError("Stage 2 training data is empty.")
    if quick_test:
        train_data = train_data[: min(len(train_data), DEFAULT_QUICK_TEST_MAX_EVAL_SAMPLES)]

    max_length = gb_config.get("max_length", DEFAULT_MAX_LENGTH)
    batch_size = get_optimal_encode_batch_size(
        device,
        train_batch_size=train_batch_size,
        default=DEFAULT_BATCH_SIZE,
        use_aggressive=True,
    )

    sample_results, _, _ = evaluate_all_samples_in_stage2(
        model=model,
        train_data=train_data,
        tokenizer=tokenizer,
        task_info=task_info,
        device=device,
        batch_size=batch_size,
        extract_features=False,
        max_length=max_length,
    )
    if len(sample_results) < 2:
        raise ValueError("Stage 2 requires at least two evaluated samples.")
    sample_results.sort(key=lambda item: item.get("avg_confidence", 0.0), reverse=True)

    high_quality_count = max(1, int(len(sample_results) * gb_config.get("high_quality_ratio", 0.3)))
    low_quality_count = max(1, int(len(sample_results) * gb_config.get("low_quality_ratio", 0.2)))
    high_quality_samples = sample_results[:high_quality_count]
    high_index_set = {sample["index"] for sample in high_quality_samples}
    low_quality_samples = [
        sample for sample in reversed(sample_results)
        if sample["index"] not in high_index_set
    ][:low_quality_count]
    if not low_quality_samples:
        raise ValueError("Stage 2 could not form a disjoint low-confidence sample set.")

    high_indices = [sample["index"] for sample in high_quality_samples]
    low_indices = [sample["index"] for sample in low_quality_samples]
    selected_indices = list(dict.fromkeys(high_indices + low_indices))

    selected_features, selected_feature_indices = extract_features_for_selected_samples(
        model=model,
        train_data=train_data,
        tokenizer=tokenizer,
        task_info=task_info,
        device=device,
        selected_indices=selected_indices,
        batch_size=batch_size,
        max_length=max_length,
    )
    feature_by_index = {
        int(idx): feature
        for idx, feature in zip(selected_feature_indices.tolist(), selected_features)
    }

    gb_available_indices = [idx for idx in high_indices if idx in feature_by_index]
    low_available_indices = [idx for idx in low_indices if idx in feature_by_index]
    if not gb_available_indices:
        raise ValueError("Stage 2 could not extract features for high-confidence samples.")
    if not low_available_indices:
        raise ValueError("Stage 2 could not extract features for low-confidence samples.")

    gb_features = np.vstack([feature_by_index[idx] for idx in gb_available_indices])
    gb_labels = np.array([train_data[idx]["labels"] for idx in gb_available_indices])
    gb_indices = np.array(gb_available_indices)

    multi_label_vote = gb_config.get(
        "multi_label_vote",
        {
            "enable": DEFAULT_GB_MULTI_LABEL_VOTE_ENABLE,
            "gamma": DEFAULT_GB_MULTI_LABEL_VOTE_GAMMA,
        },
    )
    builder = GranularBallBuilder(
        purity_threshold=gb_config.get("purity_threshold", DEFAULT_GB_PURITY),
        max_clusters=gb_config.get("max_clusters", DEFAULT_GB_MAX_CLUSTERS),
        enable_multi_label_vote=multi_label_vote.get("enable", DEFAULT_GB_MULTI_LABEL_VOTE_ENABLE),
        multi_label_vote_gamma=multi_label_vote.get("gamma", DEFAULT_GB_MULTI_LABEL_VOTE_GAMMA),
        random_state=gb_config.get("seed", DEFAULT_SEED),
    )
    balls = builder.build_granular_balls(gb_features, gb_labels, sample_indices=gb_indices)
    centers, corrected_labels = builder.get_centers_and_labels(balls)
    if len(centers) == 0:
        raise ValueError("Stage 2 did not construct any granular balls.")

    low_features = np.vstack([feature_by_index[idx] for idx in low_available_indices])
    low_feature_indices = np.array(low_available_indices)
    gb_per_label_ratios = np.array(
        [ball.per_label_ratio if ball.per_label_ratio is not None else [] for ball in balls],
        dtype=object,
    )

    denoise_kwargs = {
        "low_quality_samples": low_quality_samples,
        "gb_centers": centers,
        "gb_labels": corrected_labels,
        "all_features": low_features,
        "all_indices": low_feature_indices,
        "sample_results": sample_results,
        "train_data": train_data,
        "task_info": task_info,
        "gb_per_label_ratios": gb_per_label_ratios,
        "similarity_threshold": gb_config.get("similarity_threshold", DEFAULT_GB_SIMILARITY_THRESHOLD),
        "typing_similarity_threshold": gb_config.get(
            "typing_similarity_threshold", DEFAULT_GB_TYPING_SIMILARITY_THRESHOLD
        ),
        "top_k_voting": gb_config.get("top_k_voting", DEFAULT_GB_TOP_K_VOTING),
        "voting_threshold": gb_config.get("voting_threshold", DEFAULT_GB_VOTING_THRESHOLD),
        "label_correction_margin": gb_config.get("gb_label_correction_margin"),
    }
    if task_info.task_type == "multiclass":
        denoise_kwargs["voting_threshold_ratio"] = gb_config.get(
            "gb_voting_threshold_ratio",
            DEFAULT_GB_MULTICLASS_VOTING_THRESHOLD_RATIO,
        )
        denoise_kwargs["voting_threshold_min"] = gb_config.get(
            "gb_voting_threshold_min",
            DEFAULT_GB_MULTICLASS_VOTING_THRESHOLD_MIN,
        )
    denoised_samples, unchanged_sample_indices, _, _ = denoise_low_confidence_samples(**denoise_kwargs)

    processed_data, processed_embeddings = _build_processed_dataset(
        train_data,
        denoised_samples,
        unchanged_sample_indices,
        task_info,
    )

    with open(os.path.join(output_dir, "granular_balls.pkl"), "wb") as f:
        pickle.dump(
            {
                "balls": balls,
                "centers": centers,
                "corrected_labels": corrected_labels,
            },
            f,
        )

    with open(os.path.join(output_dir, "denoised_dataset.pkl"), "wb") as f:
        pickle.dump(
            {
                "denoised_data": processed_data,
                "denoised_embeddings": processed_embeddings,
            },
            f,
        )

    return centers, corrected_labels
