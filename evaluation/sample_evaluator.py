import logging
import sys
from typing import Dict, List, Optional, Tuple
import numpy as np
import torch
import torch.nn.functional as F
from tqdm import tqdm
from transformers.tokenization_utils_base import PreTrainedTokenizerBase
from data.data_utils import TaskInfo
from evaluation.feature_extractor import extract_encoder_features
logger = logging.getLogger(__name__)


def _compute_batch_confidences(probs: torch.Tensor, batch_labels, task_type: str) -> torch.Tensor:
    if task_type == "multilabel":
        labels_tensor = torch.tensor(batch_labels, dtype=torch.float32, device=probs.device)
        pos_mask = labels_tensor > 0
        pos_counts = pos_mask.sum(dim=-1).clamp(min=1)
        confidences = (probs * pos_mask).sum(dim=-1) / pos_counts
        no_positive = pos_mask.sum(dim=-1) == 0
        if no_positive.any():
            confidences = confidences.clone()
            confidences[no_positive] = probs[no_positive].mean(dim=-1)
        return confidences
    return probs.max(dim=-1).values

def evaluate_all_samples_in_stage2(model: torch.nn.Module, train_data: List[Dict], tokenizer: PreTrainedTokenizerBase, task_info: TaskInfo, device: torch.device, batch_size: int=32, extract_features: bool=False, max_length: int=512) -> Tuple[List[Dict], Optional[np.ndarray], Optional[np.ndarray]]:
    model.eval()
    use_amp = torch.cuda.is_available()
    all_indices = []
    all_confidences = []
    all_losses = []
    all_predicted_labels = []
    all_original_labels = []
    all_prediction_probs = []
    all_features = [] if extract_features else None
    feature_indices = [] if extract_features else None
    with torch.no_grad():
        for i in tqdm(range(0, len(train_data), batch_size), desc="Evaluate samples", unit="batch", file=sys.stdout):
            batch_data = train_data[i:i + batch_size]
            batch_texts = [item['text'] for item in batch_data]
            batch_labels = [item['labels'] for item in batch_data]
            batch_indices = []
            for j, item in enumerate(batch_data):
                if 'idx' in item:
                    batch_indices.append(item['idx'])
                else:
                    batch_indices.append(i + j)
            try:
                encoded = tokenizer(batch_texts, truncation=True, padding='max_length', max_length=max_length, return_tensors='pt', return_attention_mask=True)
                encoded = {k: v.to(device) for k, v in encoded.items()}
                if extract_features:
                    if use_amp:
                        with torch.cuda.amp.autocast():
                            encoded_features = extract_encoder_features(
                                model, encoded["input_ids"], encoded["attention_mask"]
                            )
                            features = encoded_features.cpu().numpy()
                            all_features.append(features)
                            feature_indices.extend(batch_indices)
                            logits = model.classifier(model.dropout(encoded_features))
                    else:
                        encoded_features = extract_encoder_features(
                            model, encoded["input_ids"], encoded["attention_mask"]
                        )
                        features = encoded_features.cpu().numpy()
                        all_features.append(features)
                        feature_indices.extend(batch_indices)
                        logits = model.classifier(model.dropout(encoded_features))
                elif use_amp:
                    with torch.cuda.amp.autocast():
                        outputs = model(**encoded)
                        logits = outputs['logits']
                else:
                    outputs = model(**encoded)
                    logits = outputs['logits']
                if task_info.task_type == 'multilabel':
                    probs = torch.sigmoid(logits)
                    confidences = _compute_batch_confidences(probs, batch_labels, task_info.task_type).cpu().numpy()
                    labels_tensor = torch.tensor(batch_labels, dtype=torch.float32).to(device)
                    loss_fn = torch.nn.BCEWithLogitsLoss(reduction='none')
                    losses = loss_fn(logits, labels_tensor).mean(dim=-1).cpu().numpy()
                    predicted_labels = (probs > 0.5).cpu().numpy().tolist()
                    prediction_probs = probs.cpu().numpy().tolist()
                else:
                    probs = F.softmax(logits, dim=-1)
                    confidences = probs.max(dim=-1).values.cpu().numpy()
                    labels_tensor = torch.tensor(batch_labels, dtype=torch.long).to(device)
                    loss_fn = torch.nn.CrossEntropyLoss(reduction='none')
                    losses = loss_fn(logits, labels_tensor).cpu().numpy()
                    predicted_labels = logits.argmax(dim=-1).cpu().numpy().tolist()
                    prediction_probs = probs.cpu().numpy().tolist()
                all_indices.extend(batch_indices)
                all_confidences.extend(confidences.tolist())
                all_losses.extend(losses.tolist())
                all_predicted_labels.extend(predicted_labels)
                all_original_labels.extend(batch_labels)
                all_prediction_probs.extend(prediction_probs)
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            except RuntimeError as e:
                error_msg = str(e)
                if 'out of memory' in error_msg.lower() or 'cuda' in error_msg.lower():
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()
                    for j, item in enumerate(batch_data):
                        try:
                            actual_idx = item.get('idx', i + j)
                            encoded = tokenizer([item['text']], truncation=True, padding='max_length', max_length=max_length, return_tensors='pt', return_attention_mask=True)
                            encoded = {k: v.to(device) for k, v in encoded.items()}
                            if extract_features:
                                if use_amp:
                                    with torch.cuda.amp.autocast():
                                        encoded_features = extract_encoder_features(
                                            model, encoded["input_ids"], encoded["attention_mask"]
                                        )
                                        feature = encoded_features.cpu().numpy()[0]
                                        all_features.append(feature.reshape(1, -1))
                                        feature_indices.append(actual_idx)
                                        logits = model.classifier(model.dropout(encoded_features))
                                else:
                                    encoded_features = extract_encoder_features(
                                        model, encoded["input_ids"], encoded["attention_mask"]
                                    )
                                    feature = encoded_features.cpu().numpy()[0]
                                    all_features.append(feature.reshape(1, -1))
                                    feature_indices.append(actual_idx)
                                    logits = model.classifier(model.dropout(encoded_features))
                            elif use_amp:
                                with torch.cuda.amp.autocast():
                                    outputs = model(**encoded)
                                    logits = outputs['logits']
                            else:
                                outputs = model(**encoded)
                                logits = outputs['logits']
                            if task_info.task_type == 'multilabel':
                                probs = torch.sigmoid(logits)
                                conf = _compute_batch_confidences(
                                    probs, [item['labels']], task_info.task_type
                                ).cpu().numpy()[0]
                                labels_tensor = torch.tensor([item['labels']], dtype=torch.float32).to(device)
                                loss_fn = torch.nn.BCEWithLogitsLoss(reduction='none')
                                loss = loss_fn(logits, labels_tensor).mean(dim=-1).cpu().numpy()[0]
                                pred_label = (probs > 0.5).cpu().numpy()[0].tolist()
                                pred_probs = probs.cpu().numpy()[0].tolist()
                            else:
                                probs = F.softmax(logits, dim=-1)
                                conf = probs.max(dim=-1).values.cpu().numpy()[0]
                                labels_tensor = torch.tensor([item['labels']], dtype=torch.long).to(device)
                                loss_fn = torch.nn.CrossEntropyLoss(reduction='none')
                                loss = loss_fn(logits, labels_tensor).cpu().numpy()[0]
                                pred_label = logits.argmax(dim=-1).cpu().numpy()[0].item()
                                pred_probs = probs.cpu().numpy()[0].tolist()
                            all_indices.append(actual_idx)
                            all_confidences.append(float(conf))
                            all_losses.append(float(loss))
                            all_predicted_labels.append(pred_label)
                            all_original_labels.append(item['labels'])
                            all_prediction_probs.append(pred_probs)
                            if torch.cuda.is_available():
                                torch.cuda.empty_cache()
                        except RuntimeError:
                            continue
                else:
                    raise e
    sample_results = []
    for idx, conf, loss, pred_label, orig_label, pred_probs in zip(all_indices, all_confidences, all_losses, all_predicted_labels, all_original_labels, all_prediction_probs):
        if task_info.task_type == 'multilabel':
            if isinstance(orig_label, (list, np.ndarray)):
                label_count = int(np.sum(np.array(orig_label) > 0))
            else:
                label_count = 1
        else:
            label_count = 1
        sample_results.append({'index': idx, 'avg_confidence': float(conf), 'avg_loss': float(loss), 'predicted_labels': pred_label, 'original_labels': orig_label, 'label_count': label_count, 'prediction_probs': pred_probs})
    features_array = None
    feature_indices_array = None
    if extract_features and len(all_features) > 0:
        features_array = np.vstack(all_features)
        feature_indices_array = np.array(feature_indices)
        if len(all_indices) != len(feature_indices):
            error_msg = (
                f"Sample count ({len(all_indices):,}) does not match "
                f"feature index count ({len(feature_indices):,})."
            )
            raise ValueError(error_msg)
        all_indices_set = set(all_indices)
        feature_indices_set = set(feature_indices)
        if all_indices_set != feature_indices_set:
            missing_in_features = all_indices_set - feature_indices_set
            missing_in_results = feature_indices_set - all_indices_set
            error_msg = (
                f"Feature indices do not match sample indices. "
                f"Missing in features: {list(missing_in_features)[:10]}, "
                f"missing in results: {list(missing_in_results)[:10]}"
            )
            raise ValueError(error_msg)
        if len(features_array) != len(feature_indices_array):
            error_msg = (
                f"Feature count ({len(features_array):,}) does not match "
                f"feature index count ({len(feature_indices_array):,})."
            )
            raise ValueError(error_msg)
    return (sample_results, features_array, feature_indices_array)

def get_optimal_encode_batch_size(device: torch.device, train_batch_size: Optional[int]=None, default: int=32, use_aggressive: bool=True) -> int:
    if not torch.cuda.is_available() or device.type != 'cuda':
        if train_batch_size is not None:
            return min(train_batch_size, 32)
        return min(default, 32)
    if train_batch_size is not None:
        if use_aggressive:
            encode_batch = train_batch_size * 2
            if train_batch_size >= 128:
                encode_batch = train_batch_size * 2
            elif train_batch_size >= 64:
                encode_batch = train_batch_size * 3
            else:
                encode_batch = train_batch_size * 4
            try:
                gpu_memory_gb = torch.cuda.get_device_properties(0).total_memory / 1024 ** 3
                if gpu_memory_gb >= 40:
                    MAX_ENCODE_BATCH_SIZE = 1024
                elif gpu_memory_gb >= 24:
                    MAX_ENCODE_BATCH_SIZE = 512
                elif gpu_memory_gb >= 16:
                    MAX_ENCODE_BATCH_SIZE = 256
                else:
                    MAX_ENCODE_BATCH_SIZE = 128
            except Exception:
                MAX_ENCODE_BATCH_SIZE = 512
            if encode_batch > MAX_ENCODE_BATCH_SIZE:
                encode_batch = MAX_ENCODE_BATCH_SIZE
            MIN_ENCODE_BATCH_SIZE = 128 if use_aggressive else 64
            if encode_batch < MIN_ENCODE_BATCH_SIZE:
                encode_batch = MIN_ENCODE_BATCH_SIZE
        else:
            encode_batch = max(1, int(train_batch_size * 0.75))
            encode_batch = min(encode_batch, train_batch_size)
        return encode_batch
    try:
        gpu_memory_gb = torch.cuda.get_device_properties(0).total_memory / 1024 ** 3
        if use_aggressive:
            if gpu_memory_gb >= 40:
                batch_size = 256
            elif gpu_memory_gb >= 24:
                batch_size = 128
            elif gpu_memory_gb >= 16:
                batch_size = 96
            elif gpu_memory_gb >= 12:
                batch_size = 64
            else:
                batch_size = 32
            MIN_ENCODE_BATCH_SIZE = 64
            if batch_size < MIN_ENCODE_BATCH_SIZE:
                batch_size = MIN_ENCODE_BATCH_SIZE
            return batch_size
        elif gpu_memory_gb >= 40:
            return 64
        elif gpu_memory_gb >= 24:
            return 32
        elif gpu_memory_gb >= 16:
            return 24
        elif gpu_memory_gb >= 12:
            return 16
        else:
            return 8
    except Exception:
        return default
