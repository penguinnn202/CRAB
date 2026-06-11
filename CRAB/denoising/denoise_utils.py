import copy
from typing import Any, Dict, List, Optional
import numpy as np

def extract_positive_label_ids_from_sample(raw_labels: Any, num_labels: int) -> List[int]:
    if raw_labels is None:
        return []
    if isinstance(raw_labels, (list, tuple, np.ndarray)):
        arr = np.array(raw_labels, dtype=object)
        if arr.ndim == 1 and len(arr) == num_labels:
            positive_ids = []
            for idx, val in enumerate(arr.tolist()):
                try:
                    if float(val) > 0 and 0 <= idx < num_labels:
                        positive_ids.append(idx)
                except Exception:
                    continue
            return positive_ids
        flat_values = arr.flatten().tolist()
        positive_ids = []
        for val in flat_values:
            try:
                label_id = int(val)
                if label_id >= 0:
                    positive_ids.append(label_id)
            except Exception:
                continue
        return positive_ids
    try:
        label_id = int(raw_labels)
        return [label_id] if label_id >= 0 else []
    except Exception:
        return []

def get_label_key(label):
    if isinstance(label, (list, np.ndarray)):
        label_arr = np.array(label)
        positive_indices = np.where(label_arr > 0)[0]
        if len(positive_indices) > 0:
            return tuple(sorted((int(x) for x in positive_indices)))
        else:
            return tuple()
    else:
        return int(label)

def get_label_count(label):
    if isinstance(label, (list, np.ndarray)):
        label_arr = np.array(label)
        return int(np.sum(label_arr > 0))
    else:
        return 1

def convert_label_output(label_value):
    if label_value is None:
        return None
    if isinstance(label_value, dict):
        converted = {}
        for key, val in label_value.items():
            if key == 'value':
                converted[key] = convert_label_output(val)
            else:
                converted[key] = val
        return converted
    if isinstance(label_value, np.generic):
        return int(label_value.item())
    if isinstance(label_value, np.ndarray):
        if label_value.ndim == 0:
            return int(label_value.item())
        return [int(x) for x in label_value.flatten().tolist()]
    if isinstance(label_value, (list, tuple)):
        converted = []
        for val in label_value:
            if isinstance(val, (list, tuple, np.ndarray)):
                converted.append(convert_label_output(val))
            else:
                try:
                    converted.append(int(val))
                except Exception:
                    try:
                        converted.append(float(val))
                    except Exception:
                        converted.append(val)
        return converted
    try:
        return int(label_value)
    except Exception:
        return label_value

def extract_corrected_label(batch_labels, index):
    if batch_labels is None:
        return None
    try:
        label_value = batch_labels[index]
        return convert_label_output(label_value)
    except Exception:
        return convert_label_output(batch_labels)

def labels_equal(label_a, label_b):
    return convert_label_output(label_a) == convert_label_output(label_b)

def to_scalar_label_value(value):
    converted = convert_label_output(value)
    if isinstance(converted, (list, tuple)):
        if not converted:
            return None
        return to_scalar_label_value(converted[0])
    try:
        return int(converted)
    except Exception:
        try:
            return int(float(converted))
        except Exception:
            return None

def ensure_multilabel_vector(raw_labels, num_labels: int):
    if raw_labels is None:
        return [0] * num_labels
    if isinstance(raw_labels, np.ndarray):
        labels_list = raw_labels.flatten().tolist()
    elif isinstance(raw_labels, (list, tuple)):
        labels_list = list(raw_labels)
    else:
        labels_list = [raw_labels]
    vector = []
    for idx, val in enumerate(labels_list):
        try:
            vector.append(int(val))
        except Exception:
            try:
                vector.append(int(float(val)))
            except Exception:
                vector.append(0)
        if len(vector) >= num_labels:
            break
    if len(vector) < num_labels:
        vector.extend([0] * (num_labels - len(vector)))
    elif len(vector) > num_labels:
        vector = vector[:num_labels]
    return vector

def merge_multilabel_labels(original_labels, correction_payload, num_labels: int):
    base_vector = ensure_multilabel_vector(copy.deepcopy(original_labels), num_labels)
    if correction_payload is None:
        return base_vector
    correction_payload = convert_label_output(correction_payload)
    if isinstance(correction_payload, dict):
        label_id = correction_payload.get('label_id')
        scalar_value = to_scalar_label_value(correction_payload.get('value'))
        if label_id is None or scalar_value is None:
            return base_vector
        label_id = int(label_id)
        if 0 <= label_id < len(base_vector):
            base_vector[label_id] = 1 if scalar_value > 0 else 0
        return base_vector
    candidate_vector = ensure_multilabel_vector(correction_payload, num_labels)
    if len(candidate_vector) == len(base_vector):
        return candidate_vector
    return base_vector
