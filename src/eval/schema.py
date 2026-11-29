"""Pydantic schema for experiment run results."""

from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field


class RunResult(BaseModel):
    """Schema for individual model evaluation run results."""

    model: str = Field(..., description="Baseline or model name (e.g. majority, morgan_xgb, deepddi_style)")
    strategy: str = Field(..., description="Split strategy (random, cold_pair_s1, cold_drug_s2, cold_drug_s3)")
    split_seed: int = Field(..., description="Split seed index")
    model_seed: int = Field(..., description="Random seed used for model initialization and training")
    model_seed_index: Optional[int] = Field(default=None, description="Model seed index (0, 1, 2, ...)")
    config: Dict[str, Any] = Field(default_factory=dict, description="Model and run configuration")
    is_tuned: bool = Field(default=False, description="Whether hyperparameters were selected via tuning")
    git_commit: str = Field(..., description="Git commit hash at time of run")
    data_manifest_hash: str = Field(..., description="SHA-256 hash representing dataset/manifest")
    data_manifest_hash_v2: Optional[str] = Field(
        default=None,
        description="Content-level SHA-256 hash over manifest file list and every file's SHA-256",
    )
    n_train: int = Field(..., description="Number of training samples")
    n_val: int = Field(..., description="Number of validation samples")
    n_test: int = Field(..., description="Number of test samples")
    classes_present_train: List[int] = Field(default_factory=list, description="Class indices present in training split")
    classes_present_test: List[int] = Field(default_factory=list, description="Class indices present in test split")
    metrics: Dict[str, Any] = Field(..., description="Summary metrics dictionary")
    per_class_table: List[Dict[str, Any]] = Field(default_factory=list, description="Per-class metric table")
    runtime_seconds: float = Field(..., description="Execution runtime in seconds")
    device: str = Field(default="cpu", description="Compute device (cpu or cuda)")
    library_versions: Dict[str, str] = Field(default_factory=dict, description="Key package versions")
    test_probs_path: Optional[str] = Field(default=None, description="Relative path to test probabilities npz file")
    training_curve: Optional[List[Dict[str, Any]]] = Field(default=None, description="Per-epoch training and validation curves")
    confidence_intervals: Optional[Dict[str, Any]] = Field(default=None, description="Bootstrap confidence intervals")
