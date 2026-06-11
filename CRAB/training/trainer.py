import os
from pathlib import Path
from typing import Dict, Optional
from transformers.tokenization_utils_base import PreTrainedTokenizerBase
from config.reproducibility import set_global_seed
from config.training_config import build_training_args, finalize_training_args
from data.data_utils import TaskInfo
from training.stage1_training import stage1_pretrain
from training.stage2_granular_ball import stage2_build_granular_balls
from training.stage3_training import stage3_robust_training

def train_crab(task_info: TaskInfo, tokenizer: PreTrainedTokenizerBase, model_name_or_path: str, output_dir: str, training_args: Dict, preprocess_config: Dict, gb_config: Dict, gradient_checkpointing: bool=False, cache_preprocessed_data: bool=False, preprocessed_data_dir: Optional[Path]=None, stage1_epochs: Optional[float]=None, stage3_epochs: Optional[float]=None, quick_test: bool=False, seed: Optional[int]=None) -> Dict[str, str]:
    set_global_seed(seed)
    os.makedirs(output_dir, exist_ok=True)
    stage1_args = training_args.copy()
    stage1_args["output_dir"] = os.path.join(output_dir, "stage1")
    if stage1_epochs is not None:
        stage1_args["num_train_epochs"] = stage1_epochs
    elif "num_train_epochs" not in stage1_args:
        stage1_args["num_train_epochs"] = build_training_args(
            output_dir=stage1_args["output_dir"],
            task_type=task_info.task_type,
            stage="stage1",
        )["num_train_epochs"]
    stage1_args = finalize_training_args(stage1_args)
    stage1_model_path, _ = stage1_pretrain(task_info=task_info, tokenizer=tokenizer, model_name_or_path=model_name_or_path, output_dir=os.path.join(output_dir, 'stage1'), training_args=stage1_args, preprocess_config=preprocess_config, gradient_checkpointing=gradient_checkpointing, cache_preprocessed_data=cache_preprocessed_data, preprocessed_data_dir=preprocessed_data_dir, seed=seed)
    train_batch_size = training_args.get('per_device_train_batch_size')
    stage2_output_dir = os.path.join(output_dir, 'stage2')
    stage2_build_granular_balls(task_info=task_info, tokenizer=tokenizer, stage1_model_path=stage1_model_path, model_name_or_path=model_name_or_path, output_dir=stage2_output_dir, gb_config=gb_config, train_batch_size=train_batch_size, quick_test=quick_test, seed=seed)
    stage3_args = training_args.copy()
    stage3_args["output_dir"] = os.path.join(output_dir, "stage3")
    if stage3_epochs is not None:
        stage3_args["num_train_epochs"] = stage3_epochs
    else:
        stage3_args["num_train_epochs"] = build_training_args(
            output_dir=stage3_args["output_dir"],
            task_type=task_info.task_type,
            stage="stage3",
        )["num_train_epochs"]
    stage3_gradient_checkpointing = bool(stage3_args.get("gradient_checkpointing", gradient_checkpointing))
    stage3_args = finalize_training_args(stage3_args)
    stage3_model_path = stage3_robust_training(task_info=task_info, tokenizer=tokenizer, stage1_model_path=stage1_model_path, model_name_or_path=model_name_or_path, output_dir=os.path.join(output_dir, 'stage3'), training_args=stage3_args, preprocess_config=preprocess_config, gradient_checkpointing=stage3_gradient_checkpointing, cache_preprocessed_data=cache_preprocessed_data, preprocessed_data_dir=preprocessed_data_dir, quick_test=quick_test, seed=seed)
    return {'stage1_model': stage1_model_path, 'stage3_model': stage3_model_path, 'final_model': stage3_model_path, 'gb_centers': os.path.join(stage2_output_dir, 'granular_balls.pkl')}
