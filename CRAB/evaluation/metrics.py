import numpy as np
from sklearn.metrics import f1_score, precision_score, recall_score

EMPTY_CLASS_SCORE = 0.0

METRIC_MACRO_PRECISION = "macro_precision"
METRIC_MACRO_RECALL = "macro_recall"
METRIC_MACRO_F1 = "macro_f1"
CHECKPOINT_METRIC = METRIC_MACRO_F1


def compute_metrics(eval_pred, task_info):
    logits, labels = eval_pred
    logits = np.asarray(logits)
    labels = np.asarray(labels)
    score_kwargs = {
        "average": "macro",
        "zero_division": EMPTY_CLASS_SCORE,
    }

    if task_info.task_type == "multilabel":
        predictions = (1.0 / (1.0 + np.exp(-logits)) > 0.5).astype(int)
    else:
        predictions = np.argmax(logits, axis=-1)
        score_kwargs["labels"] = list(range(task_info.num_labels))

    return {
        METRIC_MACRO_PRECISION: precision_score(labels, predictions, **score_kwargs),
        METRIC_MACRO_RECALL: recall_score(labels, predictions, **score_kwargs),
        METRIC_MACRO_F1: f1_score(labels, predictions, **score_kwargs),
    }
