import os
from pathlib import Path
from typing import Dict, List, Optional, Union
import numpy as np
import torch
import torch.nn as nn
from transformers import AutoConfig, AutoModel
from data.sample_types import SAMPLE_TYPE_CONSISTENT, SAMPLE_TYPE_NOISE, SAMPLE_TYPE_OVERLAP
import logging
logger = logging.getLogger(__name__)

class CRABModel(nn.Module):
    def __init__(self, model_name_or_path: str, num_labels: int, task_type: str='multilabel', gradient_checkpointing: bool=False, stage3_fusion_weight: Optional[float]=None):
        super().__init__()
        self.task_type = task_type
        self.model_name_or_path = model_name_or_path
        from config.default_params import DEFAULT_STAGE3_DENOISING_FUSION_WEIGHT, DEFAULT_STAGE3_CONSISTENT_FUSION_WEIGHT, DEFAULT_STAGE3_NOISE_FUSION_WEIGHT, DEFAULT_STAGE3_OVERLAP_FUSION_WEIGHT, DEFAULT_STAGE3_OVERLAP_MIN_UNIQUE_RATIO
        if stage3_fusion_weight is not None:
            self.stage3_fusion_weight = stage3_fusion_weight
        else:
            self.stage3_fusion_weight = DEFAULT_STAGE3_DENOISING_FUSION_WEIGHT
        self.stage3_consistent_fusion_weight = DEFAULT_STAGE3_CONSISTENT_FUSION_WEIGHT
        self.stage3_noise_fusion_weight = DEFAULT_STAGE3_NOISE_FUSION_WEIGHT
        self.stage3_overlap_fusion_weight = DEFAULT_STAGE3_OVERLAP_FUSION_WEIGHT
        self.stage3_overlap_min_unique_ratio = DEFAULT_STAGE3_OVERLAP_MIN_UNIQUE_RATIO
        model_path = Path(model_name_or_path)
        load_kw = {'local_files_only': True} if model_path.is_dir() else {}
        if model_path.exists():
            config_file = model_path / 'config.json'
            if not config_file.exists():
                raise FileNotFoundError(f'Model config not found: {config_file}')
        else:
            logger.warning('Local model path not found, attempting to load from HuggingFace Hub: %s', model_name_or_path)
        self.config = AutoConfig.from_pretrained(model_name_or_path, **load_kw)
        self.config.num_labels = num_labels
        self.gradient_checkpointing = gradient_checkpointing
        self.bert = AutoModel.from_pretrained(model_name_or_path, config=self.config, **load_kw)
        if gradient_checkpointing and hasattr(self.bert, 'gradient_checkpointing_enable'):
            self.bert.gradient_checkpointing_enable()
        self.dropout = nn.Dropout(self.config.hidden_dropout_prob)
        self.classifier = nn.Linear(self.config.hidden_size, num_labels)

    def _encode(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        outputs = self.bert(input_ids=input_ids, attention_mask=attention_mask)
        pooled_output = getattr(outputs, "pooler_output", None)
        if pooled_output is not None:
            return pooled_output
        return outputs.last_hidden_state[:, 0]

    def _soft_fuse(self, encoded_embedding: torch.Tensor, denoised_embedding: Union[torch.Tensor, List], has_denoised_embedding: List[bool], sample_type: Optional[List[str]], denoised_fusion_weight: float) -> torch.Tensor:
        batch_size = encoded_embedding.shape[0]
        denoised_list: List[Optional[torch.Tensor]] = []
        if isinstance(denoised_embedding, list):
            for i, emb in enumerate(denoised_embedding):
                if emb is not None and i < len(has_denoised_embedding) and has_denoised_embedding[i]:
                    if not isinstance(emb, torch.Tensor):
                        emb = torch.tensor(emb, dtype=torch.float32)
                    if emb.dim() == 1:
                        emb = emb.unsqueeze(0)
                    elif emb.dim() > 2:
                        emb = emb.view(1, -1)
                    denoised_list.append(emb)
                else:
                    denoised_list.append(None)
        elif isinstance(denoised_embedding, torch.Tensor):
            if denoised_embedding.dim() == 1 and batch_size == 1:
                denoised_list = [denoised_embedding.unsqueeze(0)]
            elif denoised_embedding.dim() == 2 and denoised_embedding.shape[0] == batch_size:
                denoised_list = [denoised_embedding[i] for i in range(batch_size)]
            else:
                raise ValueError(f'denoised_embedding shape {tuple(denoised_embedding.shape)} is incompatible with batch_size {batch_size}')
        else:
            denoised_list = [None] * batch_size
        if len(denoised_list) != batch_size:
            raise ValueError(f'denoised_list length ({len(denoised_list)}) != batch_size ({batch_size})')
        pooled_output_list = []
        for i in range(batch_size):
            has_center = i < len(denoised_list) and i < len(has_denoised_embedding) and (denoised_list[i] is not None) and has_denoised_embedding[i]
            if not has_center:
                pooled_output_list.append(encoded_embedding[i])
                continue
            mu_j1 = denoised_list[i].to(encoded_embedding.device)
            if mu_j1.shape[0] == 1:
                mu_j1 = mu_j1.squeeze(0)
            if mu_j1.shape[-1] != encoded_embedding.shape[-1]:
                raise ValueError(f'granular-ball center dim ({mu_j1.shape[-1]}) != feature dim ({encoded_embedding.shape[-1]})')
            h_k = encoded_embedding[i]
            current_type = sample_type[i] if sample_type is not None and i < len(sample_type) else None
            if current_type == SAMPLE_TYPE_OVERLAP:
                mu_norm_sq = torch.sum(mu_j1 * mu_j1) + 1e-08
                overlap = torch.sum(h_k * mu_j1) / mu_norm_sq * mu_j1
                unique_part = h_k - overlap
                unique_part_norm = torch.norm(unique_part, p=2)
                hk_norm = torch.norm(h_k, p=2)
                if unique_part_norm < self.stage3_overlap_min_unique_ratio * hk_norm:
                    enhanced_feature = h_k
                else:
                    unique_direction = unique_part / (unique_part_norm + 1e-08)
                    enhanced_feature = h_k + unique_direction * hk_norm
                lam = self.stage3_overlap_fusion_weight
                fused = lam * h_k + (1 - lam) * enhanced_feature
            else:
                if current_type == SAMPLE_TYPE_CONSISTENT:
                    lam = self.stage3_consistent_fusion_weight
                elif current_type == SAMPLE_TYPE_NOISE:
                    lam = self.stage3_noise_fusion_weight
                else:
                    lam = denoised_fusion_weight
                fused = lam * h_k + (1 - lam) * mu_j1
            pooled_output_list.append(fused)
        return torch.stack(pooled_output_list)

    def forward(self, input_ids: Optional[torch.Tensor]=None, attention_mask: Optional[torch.Tensor]=None, labels: Optional[torch.Tensor]=None, denoised_embedding: Optional[Union[torch.Tensor, List]]=None, has_denoised_embedding: Optional[List[bool]]=None, denoised_fusion_weight: Optional[float]=None, sample_type: Optional[List[str]]=None, **kwargs) -> Dict[str, torch.Tensor]:
        if denoised_fusion_weight is None:
            denoised_fusion_weight = self.stage3_fusion_weight
        is_stage3 = False
        if denoised_embedding is not None:
            if isinstance(denoised_embedding, list):
                is_stage3 = any((x is not None for x in denoised_embedding))
            else:
                is_stage3 = True
        if input_ids is None:
            raise ValueError('input_ids must be provided')
        encoded_embedding = self._encode(input_ids, attention_mask)
        if is_stage3 and has_denoised_embedding is not None:
            if len(has_denoised_embedding) != encoded_embedding.shape[0]:
                raise ValueError(f'has_denoised_embedding length ({len(has_denoised_embedding)}) != batch_size ({encoded_embedding.shape[0]})')
            if sample_type is not None and len(sample_type) != encoded_embedding.shape[0]:
                logger.warning('sample_type length (%d) != batch_size (%d); using default fusion weight', len(sample_type), encoded_embedding.shape[0])
                sample_type = None
            pooled_output = self._soft_fuse(encoded_embedding=encoded_embedding, denoised_embedding=denoised_embedding, has_denoised_embedding=has_denoised_embedding, sample_type=sample_type, denoised_fusion_weight=denoised_fusion_weight)
        else:
            pooled_output = encoded_embedding
        pooled_output = self.dropout(pooled_output)
        logits = self.classifier(pooled_output)
        loss: Optional[torch.Tensor] = None
        if labels is not None:
            if self.task_type == 'multilabel':
                loss_fct = nn.BCEWithLogitsLoss()
                loss = loss_fct(logits, labels.float())
            else:
                labels_for_loss = labels
                if labels_for_loss.dim() > 1:
                    labels_for_loss = labels_for_loss.squeeze(-1)
                loss_fct = nn.CrossEntropyLoss(ignore_index=-1)
                loss = loss_fct(logits, labels_for_loss.long())
        return {'loss': loss, 'logits': logits}

    def save_pretrained(self, save_directory: str) -> None:
        os.makedirs(save_directory, exist_ok=True)
        torch.save(self.state_dict(), os.path.join(save_directory, 'pytorch_model.bin'))
        self.config.save_pretrained(save_directory)
