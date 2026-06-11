from typing import Any, Dict

from config.default_params import (
    DEFAULT_BATCH_SIZE,
    DEFAULT_GB_MAX_CLUSTERS,
    DEFAULT_GB_MULTICLASS_LABEL_CORRECTION_MARGIN,
    DEFAULT_GB_MULTICLASS_TOP_K_VOTING,
    DEFAULT_GB_MULTICLASS_VOTING_THRESHOLD_MIN,
    DEFAULT_GB_MULTICLASS_VOTING_THRESHOLD_RATIO,
    DEFAULT_GB_PURITY,
    DEFAULT_GB_SIMILARITY_THRESHOLD,
    DEFAULT_GB_TYPING_SIMILARITY_THRESHOLD,
    DEFAULT_GB_VOTING_THRESHOLD,
    DEFAULT_GB_TOP_K_VOTING,
    DEFAULT_GRADIENT_ACCUMULATION_STEPS,
    DEFAULT_LEARNING_RATE,
    DEFAULT_MAX_LENGTH,
    DEFAULT_STAGE1_EPOCHS,
    DEFAULT_STAGE3_CONSISTENT_FUSION_WEIGHT,
    DEFAULT_STAGE3_EPOCHS,
    DEFAULT_STAGE3_NOISE_FUSION_WEIGHT,
    DEFAULT_STAGE3_OVERLAP_FUSION_WEIGHT,
    DEFAULT_STAGE3_OVERLAP_MIN_UNIQUE_RATIO,
    DEFAULT_WARMUP_RATIO,
    get_default_gb_config,
)


def get_default_task_params() -> Dict[str, Any]:
    return {
        "max_length": DEFAULT_MAX_LENGTH,
        "batch_size": DEFAULT_BATCH_SIZE,
        "gradient_accumulation_steps": DEFAULT_GRADIENT_ACCUMULATION_STEPS,
        "learning_rate": DEFAULT_LEARNING_RATE,
        "stage1_epochs": DEFAULT_STAGE1_EPOCHS,
        "stage3_epochs": DEFAULT_STAGE3_EPOCHS,
        "warmup_ratio": DEFAULT_WARMUP_RATIO,
        "gb_purity": DEFAULT_GB_PURITY,
        "gb_max_clusters": DEFAULT_GB_MAX_CLUSTERS,
        "gb_similarity_threshold": DEFAULT_GB_SIMILARITY_THRESHOLD,
        "gb_top_k_voting": DEFAULT_GB_TOP_K_VOTING,
        "stage3_consistent_fusion_weight": DEFAULT_STAGE3_CONSISTENT_FUSION_WEIGHT,
        "stage3_noise_fusion_weight": DEFAULT_STAGE3_NOISE_FUSION_WEIGHT,
        "stage3_overlap_fusion_weight": DEFAULT_STAGE3_OVERLAP_FUSION_WEIGHT,
        "stage3_overlap_min_unique_ratio": DEFAULT_STAGE3_OVERLAP_MIN_UNIQUE_RATIO,
    }


TASK_PARAMS_MULTILABEL = get_default_task_params()

TASK_PARAMS_MULTICLASS = get_default_task_params()
TASK_PARAMS_MULTICLASS.update({
    "gb_top_k_voting": DEFAULT_GB_MULTICLASS_TOP_K_VOTING,
    "gb_label_correction_margin": DEFAULT_GB_MULTICLASS_LABEL_CORRECTION_MARGIN,
    "gb_voting_threshold_ratio": DEFAULT_GB_MULTICLASS_VOTING_THRESHOLD_RATIO,
    "gb_voting_threshold_min": DEFAULT_GB_MULTICLASS_VOTING_THRESHOLD_MIN,
})

TASK_PARAMS_MAP = {
    "multilabel": TASK_PARAMS_MULTILABEL,
    "multiclass": TASK_PARAMS_MULTICLASS,
}


def get_task_params(task_type: str = "multilabel") -> Dict[str, Any]:
    if task_type not in TASK_PARAMS_MAP:
        return get_default_task_params()
    return TASK_PARAMS_MAP[task_type].copy()


def get_task_param(task_type: str, param_name: str, default: Any = None) -> Any:
    return get_task_params(task_type).get(param_name, default)


def build_gb_config(task_type: str = "multilabel") -> Dict[str, Any]:
    params = get_task_params(task_type)
    config = get_default_gb_config()
    config.update(
        {
            "max_length": params.get("max_length", DEFAULT_MAX_LENGTH),
            "purity_threshold": params.get("gb_purity", config["purity_threshold"]),
            "max_clusters": params.get("gb_max_clusters", config["max_clusters"]),
            "similarity_threshold": params.get(
                "gb_similarity_threshold", DEFAULT_GB_SIMILARITY_THRESHOLD
            ),
            "top_k_voting": params.get("gb_top_k_voting", DEFAULT_GB_TOP_K_VOTING),
            "typing_similarity_threshold": params.get(
                "gb_typing_similarity_threshold", DEFAULT_GB_TYPING_SIMILARITY_THRESHOLD
            ),
            "voting_threshold": params.get("gb_voting_threshold", DEFAULT_GB_VOTING_THRESHOLD),
        }
    )
    for key in (
        "gb_label_correction_margin",
        "gb_voting_threshold_ratio",
        "gb_voting_threshold_min",
    ):
        if key in params:
            config[key] = params[key]
    return config


def update_task_param(task_type: str, param_name: str, value: Any) -> None:
    if task_type not in TASK_PARAMS_MAP:
        TASK_PARAMS_MAP[task_type] = get_default_task_params()
    TASK_PARAMS_MAP[task_type][param_name] = value
