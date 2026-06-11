import logging
import sys
from typing import Dict, List, Tuple
import numpy as np
import torch
from tqdm import tqdm
from transformers.tokenization_utils_base import PreTrainedTokenizerBase
from data.data_utils import TaskInfo
logger = logging.getLogger(__name__)


def extract_encoder_features(
    model: torch.nn.Module,
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor,
) -> torch.Tensor:
    if hasattr(model, "_encode"):
        return model._encode(input_ids, attention_mask)
    encoder = getattr(model, "bert", model)
    outputs = encoder(input_ids=input_ids, attention_mask=attention_mask)
    pooled_output = getattr(outputs, "pooler_output", None)
    if pooled_output is not None:
        return pooled_output
    return outputs.last_hidden_state[:, 0]


def extract_features_for_selected_samples(model: torch.nn.Module, train_data: List[Dict], tokenizer: PreTrainedTokenizerBase, task_info: TaskInfo, device: torch.device, selected_indices: List[int], batch_size: int=32, max_length: int=512) -> Tuple[np.ndarray, np.ndarray]:
    if len(selected_indices) == 0:
        return (np.array([]), np.array([]))
    model.eval()
    use_amp = torch.cuda.is_available()
    all_features = []
    all_indices = []
    unique_indices = list(dict.fromkeys(selected_indices))
    sorted_indices = sorted(unique_indices)
    invalid_indices = [idx for idx in sorted_indices if not 0 <= idx < len(train_data)]
    if invalid_indices:
        sorted_indices = [idx for idx in sorted_indices if 0 <= idx < len(train_data)]
    with torch.no_grad():
        for i in tqdm(range(0, len(sorted_indices), batch_size), desc="Extract features", unit="batch", file=sys.stdout):
            batch_indices = sorted_indices[i:i + batch_size]
            batch_data = [train_data[idx] for idx in batch_indices if 0 <= idx < len(train_data)]
            batch_texts = [item['text'] for item in batch_data]
            if len(batch_data) == 0:
                continue
            try:
                encoded = tokenizer(batch_texts, truncation=True, padding='max_length', max_length=max_length, return_tensors='pt', return_attention_mask=True)
                encoded = {k: v.to(device) for k, v in encoded.items()}
                if use_amp:
                    with torch.cuda.amp.autocast():
                        features = extract_encoder_features(
                            model, encoded["input_ids"], encoded["attention_mask"]
                        ).cpu().numpy()
                else:
                    features = extract_encoder_features(
                        model, encoded["input_ids"], encoded["attention_mask"]
                    ).cpu().numpy()
                all_features.append(features)
                valid_indices = [idx for idx in batch_indices if 0 <= idx < len(train_data)]
                all_indices.extend(valid_indices)
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            except RuntimeError as e:
                error_msg = str(e)
                if 'out of memory' in error_msg.lower() or 'cuda' in error_msg.lower():
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()
                    for idx in batch_indices:
                        if not 0 <= idx < len(train_data):
                            continue
                        try:
                            item = train_data[idx]
                            encoded = tokenizer([item['text']], truncation=True, padding='max_length', max_length=max_length, return_tensors='pt', return_attention_mask=True)
                            encoded = {k: v.to(device) for k, v in encoded.items()}
                            if use_amp:
                                with torch.cuda.amp.autocast():
                                    feature = extract_encoder_features(
                                        model, encoded["input_ids"], encoded["attention_mask"]
                                    ).cpu().numpy()[0]
                            else:
                                feature = extract_encoder_features(
                                    model, encoded["input_ids"], encoded["attention_mask"]
                                ).cpu().numpy()[0]
                            all_features.append(feature.reshape(1, -1))
                            all_indices.append(idx)
                            if torch.cuda.is_available():
                                torch.cuda.empty_cache()
                        except RuntimeError:
                            continue
                else:
                    raise e
    if len(all_features) > 0:
        features_array = np.vstack(all_features)
    else:
        features_array = np.array([])
    indices_array = np.array(all_indices)
    return (features_array, indices_array)
