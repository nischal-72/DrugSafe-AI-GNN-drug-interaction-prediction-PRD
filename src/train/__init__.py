"""Training modules and pipelines for DrugSafe AI models (Milestone A3)."""

from src.train.trainer import GNNTrainer, SiameseGNNBaseline, compute_config_hash, get_git_commit

__all__ = [
    "GNNTrainer",
    "SiameseGNNBaseline",
    "compute_config_hash",
    "get_git_commit",
]

