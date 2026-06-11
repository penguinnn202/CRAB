import copy
import logging
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from data.data_utils import TaskInfo
from data.sample_types import SAMPLE_TYPE_CONSISTENT, SAMPLE_TYPE_NOISE, SAMPLE_TYPE_OVERLAP

logger = logging.getLogger(__name__)


def _normalize_original_labels(original_labels, task_info: TaskInfo) -> np.ndarray:
    if task_info.task_type == "multiclass":
        if isinstance(original_labels, (int, np.integer)):
            onehot = np.zeros(task_info.num_labels, dtype=float)
            label_idx = int(original_labels)
            if 0 <= label_idx < task_info.num_labels:
                onehot[label_idx] = 1.0
            return onehot
        if isinstance(original_labels, (list, np.ndarray)):
            arr = np.array(original_labels, dtype=float)
            if len(arr) == task_info.num_labels and np.sum(arr) == 1:
                return arr
            onehot = np.zeros(task_info.num_labels, dtype=float)
            label_idx = int(arr[0]) if len(arr) > 0 else 0
            if 0 <= label_idx < task_info.num_labels:
                onehot[label_idx] = 1.0
            return onehot
        return np.zeros(task_info.num_labels, dtype=float)
    if isinstance(original_labels, (list, np.ndarray)):
        return np.array(original_labels, dtype=float)
    return np.array([float(original_labels)])


def _pad_vector(vector: np.ndarray, num_labels: int, fill_value: float = 0.0) -> np.ndarray:
    if len(vector) < num_labels:
        return np.pad(vector, (0, num_labels - len(vector)), constant_values=fill_value)
    if len(vector) > num_labels:
        return vector[:num_labels]
    return vector


def _compute_topk_ratio_ball(
    top_k_gb_indices: List[int],
    gb_per_label_ratios: np.ndarray,
    gb_labels,
    num_labels: int,
) -> Optional[np.ndarray]:
    ratio_ball = np.zeros(num_labels, dtype=float)
    valid_gb_count = 0
    for gb_idx in top_k_gb_indices:
        if not 0 <= gb_idx < len(gb_per_label_ratios):
            continue
        gb_ratio = gb_per_label_ratios[gb_idx]
        if gb_ratio is None:
            continue
        if isinstance(gb_ratio, (list, np.ndarray)) and len(gb_ratio) == 0:
            continue
        ratio_arr = np.array(gb_ratio, dtype=float)
        ratio_arr = _pad_vector(ratio_arr, num_labels, fill_value=0.0)
        ratio_ball += ratio_arr
        valid_gb_count += 1
    if valid_gb_count > 0:
        return ratio_ball / valid_gb_count

    if not top_k_gb_indices or not (0 <= top_k_gb_indices[0] < len(gb_labels)):
        return None
    ball_label = gb_labels[top_k_gb_indices[0]]
    if isinstance(ball_label, (list, np.ndarray)):
        ratio_arr = np.array(ball_label, dtype=float)
    else:
        ratio_arr = np.zeros(num_labels, dtype=float)
        label_idx = int(ball_label)
        if 0 <= label_idx < num_labels:
            ratio_arr[label_idx] = 1.0
    return _pad_vector(ratio_arr, num_labels, fill_value=0.0)


def _cosine_similarities(sample_feature: np.ndarray, gb_centers: np.ndarray) -> np.ndarray:
    sample_norm = sample_feature / (np.linalg.norm(sample_feature) + 1e-08)
    centers_norm = gb_centers / (np.linalg.norm(gb_centers, axis=1, keepdims=True) + 1e-08)
    return np.dot(centers_norm, sample_norm)


def denoise_low_confidence_samples(
    low_quality_samples,
    gb_centers,
    gb_labels,
    all_features,
    all_indices,
    sample_results,
    train_data,
    task_info: TaskInfo,
    gb_per_label_ratios: Optional[np.ndarray] = None,
    similarity_threshold: Optional[float] = None,
    typing_similarity_threshold: Optional[float] = None,
    top_k_voting: Optional[int] = None,
    label_correction_margin: Optional[float] = None,
    voting_threshold: Optional[float] = None,
    voting_threshold_ratio: Optional[float] = None,
    voting_threshold_min: Optional[float] = None,
    use_cosine_similarity: bool = True,
) -> Tuple[Dict, List[int], Dict, List[str]]:
    from config.default_params import (
        DEFAULT_GB_MULTICLASS_LABEL_CORRECTION_MARGIN,
        DEFAULT_GB_MULTICLASS_VOTING_THRESHOLD_MIN,
        DEFAULT_GB_MULTICLASS_VOTING_THRESHOLD_RATIO,
        DEFAULT_GB_SIMILARITY_THRESHOLD,
        DEFAULT_GB_TOP_K_VOTING,
        DEFAULT_GB_TYPING_SIMILARITY_THRESHOLD,
        DEFAULT_GB_VOTING_THRESHOLD,
    )

    if top_k_voting is None:
        top_k_voting = DEFAULT_GB_TOP_K_VOTING
    if similarity_threshold is None:
        similarity_threshold = DEFAULT_GB_SIMILARITY_THRESHOLD
    if typing_similarity_threshold is None:
        typing_similarity_threshold = DEFAULT_GB_TYPING_SIMILARITY_THRESHOLD
    if voting_threshold is None:
        voting_threshold = DEFAULT_GB_VOTING_THRESHOLD
    if label_correction_margin is None:
        if task_info.task_type == "multiclass":
            label_correction_margin = DEFAULT_GB_MULTICLASS_LABEL_CORRECTION_MARGIN
        else:
            label_correction_margin = 0.1
    if voting_threshold_ratio is None:
        if task_info.task_type == "multiclass":
            voting_threshold_ratio = DEFAULT_GB_MULTICLASS_VOTING_THRESHOLD_RATIO
        else:
            voting_threshold_ratio = 1.0
    if voting_threshold_min is None:
        if task_info.task_type == "multiclass":
            voting_threshold_min = DEFAULT_GB_MULTICLASS_VOTING_THRESHOLD_MIN
        else:
            voting_threshold_min = voting_threshold

    check_warnings: List[str] = []
    if len(all_indices) != len(all_features):
        raise ValueError(
            f"Index and feature vector count mismatch: {len(all_indices)} vs {len(all_features)}"
        )

    idx_to_feature = {int(idx): all_features[i] for i, idx in enumerate(all_indices)}
    idx_to_prediction_probs = {}
    for sample_result in sample_results:
        idx = sample_result.get("index")
        pred_probs = sample_result.get("prediction_probs")
        if pred_probs is not None and isinstance(pred_probs, (list, np.ndarray)):
            idx_to_prediction_probs[idx] = np.array(pred_probs, dtype=float)

    idx_to_original_label = {}
    for sample in low_quality_samples:
        idx = sample["index"]
        if 0 <= idx < len(train_data):
            original_label = copy.deepcopy(train_data[idx].get("labels"))
            if original_label is not None:
                idx_to_original_label[idx] = original_label

    denoised_samples: Dict[int, Tuple[Any, Any, str]] = {}
    unchanged_sample_indices: List[int] = []
    all_similarities_for_stats: List[float] = []

    for sample in low_quality_samples:
        idx = sample["index"]
        if idx not in idx_to_feature:
            unchanged_sample_indices.append(idx)
            continue

        sample_feature = idx_to_feature[idx]
        if use_cosine_similarity:
            similarities = _cosine_similarities(sample_feature, gb_centers)
        else:
            distances = np.linalg.norm(gb_centers - sample_feature.reshape(1, -1), axis=1)
            similarities = 1.0 - distances / (distances.max() + 1e-08)

        if len(similarities) == 0 or np.any(np.isnan(similarities)) or np.any(np.isinf(similarities)):
            unchanged_sample_indices.append(idx)
            continue

        sorted_indices = np.argsort(similarities)[::-1]
        valid_indices = [
            local_idx
            for local_idx in sorted_indices
            if -1.0 <= similarities[local_idx] <= 1.0 and similarities[local_idx] >= similarity_threshold
        ]
        if not valid_indices:
            unchanged_sample_indices.append(idx)
            continue

        top_k = min(top_k_voting, len(valid_indices))
        top_k_local_indices = valid_indices[:top_k]
        top_k_gb_indices = list(top_k_local_indices)
        max_similarity = float(similarities[top_k_local_indices[0]])
        all_similarities_for_stats.append(max_similarity)

        original_labels = idx_to_original_label.get(idx)
        if original_labels is None and 0 <= idx < len(train_data):
            original_labels = train_data[idx].get("labels")
        if original_labels is None:
            unchanged_sample_indices.append(idx)
            continue

        original_labels_arr = _normalize_original_labels(original_labels, task_info)
        num_labels = task_info.num_labels
        original_labels_arr = _pad_vector(original_labels_arr, num_labels, fill_value=0.0)

        if idx in idx_to_prediction_probs:
            sample_pred_probs = _pad_vector(idx_to_prediction_probs[idx], num_labels, fill_value=0.5)
        else:
            sample_pred_probs = original_labels_arr.copy()

        ratio_ball = _compute_topk_ratio_ball(
            top_k_gb_indices=top_k_gb_indices,
            gb_per_label_ratios=gb_per_label_ratios if gb_per_label_ratios is not None else np.array([]),
            gb_labels=gb_labels,
            num_labels=num_labels,
        )
        if ratio_ball is None:
            unchanged_sample_indices.append(idx)
            continue

        if task_info.task_type == "multiclass":
            max_ratio = float(np.max(ratio_ball))
            max_ratio_idx = int(np.argmax(ratio_ball))
            if max_ratio < voting_threshold:
                ball_labels_all = np.zeros(num_labels, dtype=int)
                ball_labels_all[max_ratio_idx] = 1
            else:
                adaptive_threshold = max(voting_threshold_min, max_ratio * voting_threshold_ratio)
                ball_labels_all = (ratio_ball >= adaptive_threshold).astype(int)
                if np.sum(ball_labels_all) == 0:
                    ball_labels_all = np.zeros(num_labels, dtype=int)
                    ball_labels_all[max_ratio_idx] = 1
                elif np.sum(ball_labels_all) > 1:
                    ball_labels_all = np.zeros(num_labels, dtype=int)
                    ball_labels_all[max_ratio_idx] = 1
        else:
            ball_labels_all = (ratio_ball >= voting_threshold).astype(int)

        final_labels: List[int] = []
        for label_idx in range(num_labels):
            label_ori = int(original_labels_arr[label_idx])
            prob_ori = float(sample_pred_probs[label_idx])
            ratio_ball_pos = float(ratio_ball[label_idx])
            ball_label = int(ball_labels_all[label_idx])
            if label_ori == ball_label:
                final_labels.append(label_ori)
            elif prob_ori < ratio_ball_pos - label_correction_margin:
                final_labels.append(ball_label)
            else:
                final_labels.append(label_ori)

        final_labels_arr = np.array(final_labels, dtype=int)
        original_arr = original_labels_arr.astype(int)

        if not np.array_equal(final_labels_arr, original_arr):
            sample_type = SAMPLE_TYPE_NOISE
        elif max_similarity < typing_similarity_threshold:
            sample_type = SAMPLE_TYPE_OVERLAP
        else:
            sample_type = SAMPLE_TYPE_CONSISTENT

        denoised_feature = gb_centers[top_k_gb_indices[0]]
        if task_info.task_type == "multilabel":
            denoised_label = [int(x) for x in final_labels]
        else:
            one_positions = [i for i, val in enumerate(final_labels) if int(val) == 1]
            if len(one_positions) == 1:
                denoised_label = int(one_positions[0])
            elif len(sample_pred_probs) == len(final_labels):
                denoised_label = int(np.argmax(sample_pred_probs))
            else:
                denoised_label = int(np.argmax(final_labels)) if len(final_labels) > 0 else 0

        denoised_samples[idx] = (denoised_feature, denoised_label, sample_type)

    similarity_stats: Dict[str, Any] = {}
    if all_similarities_for_stats:
        sim_arr = np.array(all_similarities_for_stats)
        similarity_stats = {
            "total_samples": int(len(sim_arr)),
            "avg_similarity": float(np.mean(sim_arr)),
            "min_similarity": float(np.min(sim_arr)),
            "max_similarity": float(np.max(sim_arr)),
            "median_similarity": float(np.median(sim_arr)),
            "similarity_threshold": float(similarity_threshold),
            "typing_similarity_threshold": float(typing_similarity_threshold),
        }

    return denoised_samples, unchanged_sample_indices, similarity_stats, check_warnings
