"""RecordStore.from_data and predictor selection (offline, tiny files in tmp_path)."""

import shutil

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


def test_repo_config_defaults_to_demo_predictor():
    assert load_verify_config(ROOT / "configs" / "verify.yaml") == {"predictor": "demo", "tau_high": 0.5,
                                                                     "fuzzy_threshold": 88}
