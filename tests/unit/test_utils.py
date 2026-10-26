"""Unit tests for utility functions (seed management and config loading)."""

import random
from pathlib import Path

import numpy as np
import pytest
import torch

from src.utils.config import load_config, save_config
from src.utils.seed import set_seed


@pytest.mark.unit
def test_set_seed_reproducibility():
    """Verify that same seed produces identical random values across random, numpy, and torch."""
    set_seed(42)
    py_val1 = random.random()
    np_val1 = np.random.rand(5)
    torch_val1 = torch.rand(5)

    set_seed(42)
    py_val2 = random.random()
    np_val2 = np.random.rand(5)
    torch_val2 = torch.rand(5)

    assert py_val1 == py_val2
    np.testing.assert_array_equal(np_val1, np_val2)
    assert torch.equal(torch_val1, torch_val2)


@pytest.mark.unit
def test_set_seed_diversity():
    """Verify that different seeds produce different random values."""
    set_seed(42)
    py_val1 = random.random()
    np_val1 = np.random.rand(5)
    torch_val1 = torch.rand(5)

    set_seed(999)
    py_val2 = random.random()
    np_val2 = np.random.rand(5)
    torch_val2 = torch.rand(5)

    assert py_val1 != py_val2
    assert not np.array_equal(np_val1, np_val2)
    assert not torch.equal(torch_val1, torch_val2)


@pytest.mark.unit
def test_load_and_save_config(tmp_path: Path):
    """Verify loading and saving YAML configuration files."""
    cfg_file = tmp_path / "test_cfg.yaml"
    data = {"project": "DrugSafe", "batch_size": 32, "metrics": ["auprc", "f1"]}

    save_config(data, cfg_file)
    assert cfg_file.is_file()

    loaded = load_config(cfg_file)
    assert loaded == data


@pytest.mark.unit
def test_load_config_non_existent():
    """Verify that loading a non-existent configuration raises FileNotFoundError."""
    with pytest.raises(FileNotFoundError):
        load_config("non_existent_config_file_xyz.yaml")


@pytest.mark.unit
def test_load_config_empty(tmp_path: Path):
    """Verify that loading an empty YAML returns an empty dictionary."""
    cfg_file = tmp_path / "empty.yaml"
    cfg_file.write_text("", encoding="utf-8")
    assert load_config(cfg_file) == {}


@pytest.mark.unit
def test_load_config_invalid_type(tmp_path: Path):
    """Verify that loading YAML with a non-mapping top-level raises ValueError."""
    cfg_file = tmp_path / "invalid.yaml"
    cfg_file.write_text("- item1\n- item2\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Expected YAML file to contain a mapping"):
        load_config(cfg_file)
