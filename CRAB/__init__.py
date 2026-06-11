__version__ = "1.0.0"
__all__ = [
    "__version__",
    "CRABModel",
    "GranularBall",
    "GranularBallBuilder",
    "TaskInfo",
    "build_tokenizer",
    "train_crab",
]


def __getattr__(name: str):
    if name == "CRABModel":
        from model.crab_model import CRABModel

        return CRABModel
    if name == "GranularBall":
        from model.granular_ball_builder import GranularBall

        return GranularBall
    if name == "GranularBallBuilder":
        from model.granular_ball_builder import GranularBallBuilder

        return GranularBallBuilder
    if name == "TaskInfo":
        from data.data_utils import TaskInfo

        return TaskInfo
    if name == "build_tokenizer":
        from data.data_utils import build_tokenizer

        return build_tokenizer
    if name == "train_crab":
        from training.trainer import train_crab

        return train_crab
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
