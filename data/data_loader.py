import json
from pathlib import Path
from typing import Dict, List, Optional


def load_json(path: Path) -> Dict[str, int]:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def _normalize_multilabel(labels, label_dict: Dict[str, int]) -> Optional[List[int]]:
    vector = [0] * len(label_dict)
    if labels is None:
        return None
    if isinstance(labels, str):
        labels = [labels]
    if not isinstance(labels, list):
        return None
    if len(labels) == len(label_dict) and all(isinstance(label, (int, float, bool)) for label in labels):
        return [1 if float(label) >= 0.5 else 0 for label in labels]
    for label in labels:
        key = str(label)
        if key in label_dict:
            vector[label_dict[key]] = 1
        elif isinstance(label, int) and 0 <= label < len(vector):
            vector[label] = 1
    return vector if any(vector) else None


def _normalize_multiclass(label, label_dict: Dict[str, int]) -> Optional[int]:
    if label is None:
        return None
    if isinstance(label, int) and 0 <= label < len(label_dict):
        return label
    key = str(label)
    return label_dict.get(key)


def load_data_for_single_task(
    file_path: Path,
    dataset_type: str,
    task_name: str,
    task_type: str,
    label_dict: Optional[Dict[str, int]],
    class_label_dict: Optional[Dict[str, int]] = None,
) -> List[Dict]:
    label_map = class_label_dict if class_label_dict is not None else label_dict
    if label_map is None:
        raise ValueError(f"Label dictionary is required for task: {task_name}")

    data: List[Dict] = []
    with Path(file_path).open("r", encoding="utf-8") as f:
        for line_num, line in enumerate(f, 1):
            if not line.strip():
                continue
            record = json.loads(line)
            text = record.get("text") or record.get("content")
            if not text:
                continue

            raw_label = record.get("labels")
            if raw_label is None:
                raw_label = record.get("label")
            if raw_label is None:
                raw_label = record.get("_id")
            if raw_label is None:
                raw_label = record.get(task_name)
            if raw_label is None:
                raw_label = record.get("classes")
            if raw_label is None:
                raw_label = record.get("category")
            if task_type == "multilabel":
                labels = _normalize_multilabel(raw_label, label_map)
            else:
                labels = _normalize_multiclass(raw_label, label_map)
            if labels is None:
                continue

            sample_id = record.get("sample_id") or record.get("id")
            if sample_id is None:
                sample_id = f"{dataset_type}_sample_{line_num}"

            item = {
                "text": text,
                "labels": labels,
                "sample_id": sample_id,
            }
            data.append(item)
    return data
