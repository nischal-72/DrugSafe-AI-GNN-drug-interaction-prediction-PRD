"""RecordStore.from_data and predictor selection (offline, tiny files in tmp_path)."""

import inspect
import shutil
from pathlib import Path

import pandas as pd
import pytest

from src.verify.evidence import RecordStore, load_predictor, load_verify_config
from tests.unit.test_predictor import make_checkpoint
from tests.unit.verify_helpers import AP, FL, IB, ROOT, WA


def test_record_store_from_data(tmp_path):
    proc = tmp_path / "processed"
    proc.mkdir()
    pd.DataFrame({"drug1_id": [AP], "drug2_id": [IB], "label": [5], "extra": [0]}).to_parquet(proc / "pairs.parquet")
    pd.DataFrame({"drug1_id": [FL], "drug2_id": [WA], "original_label": [47]}).to_csv(
        proc / "multilabel_pairs.csv", index=False)
    pd.DataFrame({"drugbank_id": [AP, IB], "canonical_name": ["Apixaban", "Ibuprofen"]}).to_parquet(
        proc / "drug_names.parquet")
    s = RecordStore.from_data(tmp_path, ROOT / "configs" / "effect_categories.csv")
    assert s.lookup(AP, IB)[0].text == "Apixaban may increase the anticoagulant activities of Ibuprofen."
    assert [r.label for r in s.lookup(FL, WA)] == [46]  # 1-based multilabel label shifted
    assert s.name(WA) == WA  # unknown name falls back to the id


def test_load_predictor_modes(tmp_path):
    make_checkpoint(tmp_path / "gnn_siamese_eval")
    shutil.copytree(tmp_path / "gnn_siamese_eval", tmp_path / "gnn_siamese_demo")
    cfg = tmp_path / "verify.yaml"
    cfg.write_text("predictor: eval\ntau_high: 0.5\n")
    assert load_verify_config(cfg)["predictor"] == "eval"
    p = load_predictor(config_path=cfg, checkpoint_root=tmp_path)
    assert p.model_name == "gnn_siamese"
    assert load_predictor("demo", checkpoint_root=tmp_path).model_version == p.model_version
    with pytest.raises(ValueError):
        load_predictor("test", checkpoint_root=tmp_path)


def test_missing_checkpoint_says_how_to_train_it(tmp_path):
    """Checkpoints are git-ignored, so a fresh clone must be told what to run, not get a traceback."""
    with pytest.raises(FileNotFoundError, match=r"No eval checkpoint at .*train_final\.py --mode eval"):
        load_predictor("eval", checkpoint_root=tmp_path)


def test_config_and_checkpoint_defaults_are_repo_anchored():
    """Regression: these were relative, so the app and scripts only worked from the repo root."""
    from src.verify.evidence import (
        CATEGORIES_CSV,
        CHECKPOINT_ROOT,
        DATA_DIR,
        DEFAULT_CONFIG,
        IMPLICATIONS_CSV,
    )
    from src.verify.pipeline import load_resources

    for p in (DEFAULT_CONFIG, CATEGORIES_CSV, IMPLICATIONS_CSV, CHECKPOINT_ROOT, DATA_DIR):
        assert p.is_absolute(), p
    for p in (DEFAULT_CONFIG, CATEGORIES_CSV, IMPLICATIONS_CSV):
        assert p.is_file(), p

    defaults = inspect.signature(load_resources).parameters
    assert Path(defaults["data_dir"].default).is_absolute()
    assert Path(defaults["config_path"].default).is_absolute()


def test_repo_config_defaults_to_demo_predictor():
    assert load_verify_config(ROOT / "configs" / "verify.yaml") == {"predictor": "demo", "tau_high": 0.5,
                                                                     "fuzzy_threshold": 88}
