import copy
import json
import logging
import os
import shutil
from pathlib import Path
from typing import Dict, Optional, Tuple
from datasets import Dataset, DatasetDict
from transformers import Trainer, TrainingArguments
from transformers.tokenization_utils_base import PreTrainedTokenizerBase
from config.default_params import DEFAULT_MAX_LENGTH, DEFAULT_SEED
from config.reproducibility import set_global_seed
from data.data_cache import generate_cache_key, load_cached_dataset, save_cached_dataset
from data.data_loader import load_data_for_single_task
from data.data_preprocessing import preprocess_function_stage1
from data.data_utils import TaskInfo
from config.training_config import finalize_training_args
from evaluation.metrics import CHECKPOINT_METRIC, compute_metrics
from model.crab_model import CRABModel
from training.callbacks import SaveConfigCallback
logger = logging.getLogger(__name__)

def stage1_pretrain(task_info: TaskInfo, tokenizer: PreTrainedTokenizerBase, model_name_or_path: str, output_dir: str, training_args: Dict, preprocess_config: Dict, gradient_checkpointing: bool=False, cache_preprocessed_data: bool=False, preprocessed_data_dir: Optional[Path]=None, seed: Optional[int]=None) -> Tuple[str, Dict]:
    set_global_seed(seed if seed is not None else training_args.get("seed", DEFAULT_SEED))
    train_data = load_data_for_single_task(
        task_info.train_file,
        "train",
        task_info.task_name,
        task_info.task_type,
        task_info.label_dict,
        task_info.class_label_dict,
    )
    valid_data = load_data_for_single_task(
        task_info.valid_file,
        "valid",
        task_info.task_name,
        task_info.task_type,
        task_info.label_dict,
        task_info.class_label_dict,
    )
    if not train_data:
        raise ValueError("Stage 1 training data is empty.")
    if not valid_data:
        raise ValueError("Stage 1 validation data is empty.")
    max_length = preprocess_config.get('max_length', DEFAULT_MAX_LENGTH)
    num_proc = max(1, int(preprocess_config.get('num_proc') or (os.cpu_count() or 1)))
    cache_key = None
    tokenized_datasets = None
    cache_loaded = False
    if cache_preprocessed_data and preprocessed_data_dir is not None:
        cache_key = generate_cache_key(train_file=task_info.train_file, valid_file=task_info.valid_file, task_name=task_info.task_name, max_length=max_length, stage='stage1', tokenizer=tokenizer, task_type=task_info.task_type)
        tokenized_datasets = load_cached_dataset(cache_dir=preprocessed_data_dir, cache_key=cache_key, task_name=task_info.task_name, max_length=max_length, task_type=task_info.task_type, tokenizer=tokenizer, train_file=task_info.train_file, valid_file=task_info.valid_file, cache_enabled=True, stage='stage1')
        cache_loaded = tokenized_datasets is not None
    if tokenized_datasets is None:
        train_items = []
        for idx, item in enumerate(train_data):
            item_with_idx = copy.deepcopy(item)
            item_with_idx['idx'] = idx
            train_items.append(item_with_idx)
        valid_items = []
        for idx, item in enumerate(valid_data):
            item_with_idx = copy.deepcopy(item)
            item_with_idx['idx'] = idx
            valid_items.append(item_with_idx)
        dataset = DatasetDict({'train': Dataset.from_list(train_items), 'valid': Dataset.from_list(valid_items)})
        tokenized_datasets = dataset.map(lambda examples: preprocess_function_stage1(examples, tokenizer, task_info, max_length), batched=True, batch_size=128, num_proc=num_proc, desc='Preprocess stage1 data')
    required_columns = ['input_ids', 'attention_mask', 'labels']
    for split in ('train', 'valid'):
        missing = [col for col in required_columns if col not in tokenized_datasets[split].column_names]
        if missing:
            raise ValueError(f"Stage1 dataset split '{split}' is missing columns: {missing}")
    format_columns = required_columns.copy()
    if all(('idx' in tokenized_datasets[split].column_names for split in ('train', 'valid'))):
        format_columns.append('idx')
    if all(('original_labels' in tokenized_datasets[split].column_names for split in ('train', 'valid'))):
        format_columns.append('original_labels')
    tokenized_datasets.set_format(type='torch', columns=format_columns)
    if not cache_loaded and cache_preprocessed_data and (preprocessed_data_dir is not None) and (cache_key is not None):
        save_cached_dataset(dataset=tokenized_datasets, cache_dir=preprocessed_data_dir, cache_key=cache_key, task_name=task_info.task_name, max_length=max_length, task_type=task_info.task_type, tokenizer=tokenizer, train_file=task_info.train_file, valid_file=task_info.valid_file, train_data_size=len(train_data), valid_data_size=len(valid_data), stage='stage1')
    model = CRABModel(model_name_or_path=model_name_or_path, num_labels=task_info.num_labels, task_type=task_info.task_type, gradient_checkpointing=gradient_checkpointing)
    training_args = finalize_training_args(training_args)
    trainer = Trainer(model=model, args=TrainingArguments(**training_args), train_dataset=tokenized_datasets['train'], eval_dataset=tokenized_datasets['valid'], processing_class=tokenizer, compute_metrics=lambda eval_pred: compute_metrics(eval_pred, task_info), callbacks=[SaveConfigCallback()])
    train_result = trainer.train()
    trainer.evaluate()
    stage1_model_path = os.path.join(output_dir, 'stage1_pretrained_model')
    trainer.save_model(stage1_model_path)
    pretrained_config_path = Path(model_name_or_path) / 'config.json'
    stage1_config_path = Path(stage1_model_path) / 'config.json'
    if pretrained_config_path.exists() and (not stage1_config_path.exists()):
        shutil.copy2(pretrained_config_path, stage1_config_path)
    task_metadata = {'task_name': task_info.task_name, 'task_type': task_info.task_type, 'num_labels': task_info.num_labels, 'stage': 'stage1_pretrain', 'train_file': str(task_info.train_file), 'valid_file': str(task_info.valid_file), 'num_train_epochs': training_args.get('num_train_epochs', 1.0)}
    metadata_file = Path(stage1_model_path) / 'task_metadata.json'
    metadata_file.parent.mkdir(parents=True, exist_ok=True)
    with metadata_file.open('w', encoding='utf-8') as f:
        json.dump(task_metadata, f, indent=2, ensure_ascii=False)
    best_log = None
    for log_entry in reversed(getattr(trainer.state, 'log_history', [])):
        eval_key = f"eval_{CHECKPOINT_METRIC}"
        if eval_key in log_entry:
            best_log = log_entry
            break
    return (stage1_model_path, {'train_loss': train_result.training_loss, 'train_samples': len(tokenized_datasets['train']), 'best_eval_metrics': best_log or {}})
