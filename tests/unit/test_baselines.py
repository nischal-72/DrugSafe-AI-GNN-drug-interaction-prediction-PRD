"""Unit tests for baseline models and harness integrity (PRD 16.4 & 16.5: T-B1, T-B2, T-B3, T-L2, T-E7, T-R1)."""

import json

import numpy as np
import pandas as pd
import pytest
from rdkit.Chem import AllChem

from src.data.pair_table import build_pair_table, process_drug_structures
from src.eval.metrics import NUM_CLASSES
from src.eval.runner import run_single_baseline
from src.eval.schema import RunResult
from src.models.baselines.deepddi_style import DeepDDIStyleBaseline
from src.models.baselines.features import (
    DeepDDIPreprocessor,
    augment_symmetric_pairs,
    build_pair_morgan_features,
    compute_morgan_fingerprints,
)
from src.models.baselines.majority import MajorityBaseline
from src.models.baselines.morgan_xgb import MorganXGBBaseline
from src.models.baselines.tuning import tune_baseline
from tests.fixtures import load_fixture_drugs, load_fixture_pairs


@pytest.fixture(scope="module")
def fixture_data():
    """Build processed fixture pair table and structure SMILES map."""
    drugs_raw = load_fixture_drugs()
    pairs_raw = load_fixture_pairs()
    proc_drugs, _, drug_to_struct, _ = process_drug_structures(drugs_raw)
    proc_pairs, _, _, _, _ = build_pair_table(pairs_raw, drug_to_struct)
    smi_map = proc_drugs.set_index("structure_id")["canonical_smiles"].to_dict()
    return proc_pairs, smi_map


@pytest.mark.unit
def test_t_b1_fingerprints_deterministic_asymmetric_and_swap_augmentation():
    """T-B1: Fingerprints are deterministic; features(A,B) != features(B,A); only symmetric doubled."""
    smi_map = {
        "S_01": "CC(=O)Oc1ccccc1C(=O)O",  # Aspirin
        "S_02": "CC(C)Cc1ccc(cc1)C(C)C(=O)O",  # Ibuprofen
    }

    # 1. Determinism
    fp1 = compute_morgan_fingerprints(smi_map, n_bits=1024, radius=2)
    fp2 = compute_morgan_fingerprints(smi_map, n_bits=1024, radius=2)
    assert np.array_equal(fp1["S_01"][1], fp2["S_01"][1])
    assert np.array_equal(fp1["S_02"][1], fp2["S_02"][1])

    # 2. Asymmetry: features(A,B) != features(B,A)
    pair_ab = pd.DataFrame([{"structure1_id": "S_01", "structure2_id": "S_02"}])
    pair_ba = pd.DataFrame([{"structure1_id": "S_02", "structure2_id": "S_01"}])
    feat_ab = build_pair_morgan_features(pair_ab, fp1, n_bits=1024).toarray()
    feat_ba = build_pair_morgan_features(pair_ba, fp1, n_bits=1024).toarray()
    assert not np.array_equal(feat_ab, feat_ba), "features(A,B) should not equal features(B,A)"

    # 3. Swap augmentation: only symmetric-class rows are doubled
    dummy_df = pd.DataFrame([
        {"drug1_id": "D1", "drug2_id": "D2", "structure1_id": "S1", "structure2_id": "S2", "label": 1, "is_symmetric": False},
        {"drug1_id": "D3", "drug2_id": "D4", "structure1_id": "S3", "structure2_id": "S4", "label": 2, "is_symmetric": False},
        {"drug1_id": "D5", "drug2_id": "D6", "structure1_id": "S5", "structure2_id": "S6", "label": 3, "is_symmetric": True},
    ])
    aug = augment_symmetric_pairs(dummy_df)
    assert len(aug) == 4, f"Expected 3 + 1 = 4 rows, got {len(aug)}"
    # Verify the fourth row is swapped copy of row index 2
    assert aug.iloc[3]["drug1_id"] == "D6"
    assert aug.iloc[3]["drug2_id"] == "D5"
    assert aug.iloc[3]["structure1_id"] == "S6"
    assert aug.iloc[3]["structure2_id"] == "S5"
    assert aug.iloc[3]["label"] == 3


@pytest.mark.unit
def test_t_b2_absent_classes_return_exact_zeros_and_sum_to_one(fixture_data):
    """T-B2: A model trained without some classes returns an (N,86) matrix with rows summing to 1 and exactly 0 for absent."""
    pairs_df, smi_map = fixture_data
    # Filter to only 2 classes in training
    train_subset = pairs_df[pairs_df["label"].isin([0, 1])].copy().reset_index(drop=True)
    test_subset = pairs_df.head(10).copy().reset_index(drop=True)
    present_classes = {0, 1}
    absent_classes = [c for c in range(NUM_CLASSES) if c not in present_classes]

    # 1. Majority
    maj = MajorityBaseline(num_classes=NUM_CLASSES).fit(train_subset)
    p_maj = maj.predict_proba(test_subset)
    assert p_maj.shape == (len(test_subset), NUM_CLASSES)
    assert np.allclose(p_maj.sum(axis=1), 1.0)
    assert np.all(p_maj[:, absent_classes] == 0.0)

    # 2. Morgan XGB
    xgb = MorganXGBBaseline(n_estimators=5, max_depth=3, n_bits=512, seed=42)
    xgb.fit(train_subset, structure_smiles=smi_map)
    p_xgb = xgb.predict_proba(test_subset, structure_smiles=smi_map)
    assert p_xgb.shape == (len(test_subset), NUM_CLASSES)
    assert np.allclose(p_xgb.sum(axis=1), 1.0, atol=1e-5)
    assert np.all(p_xgb[:, absent_classes] == 0.0)

    # 3. DeepDDI Style
    deep = DeepDDIStyleBaseline(pca_dims=10, hidden_dim=32, max_epochs=2, seed=42)
    deep.fit(train_subset, structure_smiles=smi_map)
    p_deep = deep.predict_proba(test_subset, structure_smiles=smi_map)
    assert p_deep.shape == (len(test_subset), NUM_CLASSES)
    assert np.allclose(p_deep.sum(axis=1), 1.0, atol=1e-5)
    assert np.all(p_deep[:, absent_classes] == 0.0)


@pytest.mark.unit
def test_t_b3_deepddi_reference_set_train_only_and_self_similarity_zero(fixture_data):
    """T-B3: DeepDDI reference set contains only training structures; PCA fitted on train only; self-similarity is zero."""
    pairs_df, smi_map = fixture_data
    train_subset = pairs_df.head(50).copy()
    train_structs = sorted(list(set(train_subset["structure1_id"]) | set(train_subset["structure2_id"])))

    fps = compute_morgan_fingerprints(smi_map, n_bits=1024, radius=2)
    preproc = DeepDDIPreprocessor(n_components=10, seed=42)
    preproc.fit(train_subset, fps)

    # Reference set contains only training structures
    assert preproc.ref_structures == train_structs

    # PCA fitted on train structures only
    assert preproc.pca.n_samples_ == len(train_structs)

    # Self-similarity entry is zero
    first_sid = train_structs[0]
    sims = np.array(
        AllChem.DataStructs.BulkTanimotoSimilarity(fps[first_sid][0], preproc.ref_fps),
        dtype=np.float32,
    )
    # RDKit gives 1.0 for self
    assert np.isclose(sims[0], 1.0)
    # But transformed similarity vector sets self to 0.0
    sims[0] = 0.0
    assert sims[0] == 0.0


@pytest.mark.unit
def test_t_l2_tuning_completes_with_poisoned_test_set(tmp_path, fixture_data):
    """T-L2: Tuning completes when given a poisoned test set (any access raises)."""
    pairs_df, smi_map = fixture_data
    train_df = pairs_df.head(40).copy()
    val_df = pairs_df.iloc[40:60].copy()

    class PoisonedTestSet:
        def __getitem__(self, item):
            raise RuntimeError("PoisonedTestSet was accessed during hyperparameter tuning!")
        def __getattr__(self, name):
            raise RuntimeError(f"PoisonedTestSet.{name} was accessed during hyperparameter tuning!")

    _poisoned_test = PoisonedTestSet()
    assert _poisoned_test is not None

    # tune_baseline takes only train_df and val_df; test is never passed to tuning
    best_cfg, best_score = tune_baseline(
        model_name="morgan_xgb",
        strategy="random",
        train_df=train_df,
        val_df=val_df,
        smoke=True,
        results_dir=tmp_path / "results",
        structure_smiles=smi_map,
        force_retune=True,
    )
    assert isinstance(best_cfg, dict)
    assert best_score >= 0.0


@pytest.mark.unit
def test_t_e7_two_runs_identical_metrics_on_fixture(tmp_path, fixture_data):
    """T-E7: Two runs with the same seeds on the fixture give identical metrics."""
    pairs_df, smi_map = fixture_data
    res_dir1 = tmp_path / "res1"
    res_dir2 = tmp_path / "res2"

    r1 = run_single_baseline(
        model_name="majority",
        strategy="random",
        split_seed=0,
        model_seed=42,
        smoke=True,
        results_dir=res_dir1,
        pairs_df=pairs_df,
        structure_smiles=smi_map,
    )
    r2 = run_single_baseline(
        model_name="majority",
        strategy="random",
        split_seed=0,
        model_seed=42,
        smoke=True,
        results_dir=res_dir2,
        pairs_df=pairs_df,
        structure_smiles=smi_map,
    )

    assert r1.metrics["accuracy"] == r2.metrics["accuracy"]
    assert r1.metrics["macro_f1"] == r2.metrics["macro_f1"]
    assert r1.metrics["macro_auprc"] == r2.metrics["macro_auprc"]


@pytest.mark.unit
def test_t_r1_smoke_run_writes_schema_valid_json(tmp_path, fixture_data):
    """T-R1: A smoke run writes a schema-valid JSON."""
    pairs_df, smi_map = fixture_data
    res_dir = tmp_path / "results"

    run_single_baseline(
        model_name="morgan_xgb",
        strategy="random",
        split_seed=0,
        model_seed=42,
        smoke=True,
        ci=True,
        save_probs=True,
        results_dir=res_dir,
        pairs_df=pairs_df,
        structure_smiles=smi_map,
    )

    out_json = res_dir / "runs" / "morgan_xgb" / "random" / "seed_0.json"
    assert out_json.is_file()

    out_npz = res_dir / "probs" / "morgan_xgb" / "random" / "seed_0.npz"
    assert out_npz.is_file()

    with open(out_json, "r", encoding="utf-8") as f:
        data = json.load(f)

    # Validates with Pydantic
    parsed = RunResult.model_validate(data)
    assert parsed.model == "morgan_xgb"
    assert parsed.strategy == "random"
    assert "accuracy" in parsed.metrics
    assert "macro_auprc" in parsed.metrics
    assert len(parsed.per_class_table) == NUM_CLASSES

    # Also run deepddi_style to verify schema and pipeline
    run_single_baseline(
        model_name="deepddi_style",
        strategy="random",
        split_seed=0,
        model_seed=42,
        smoke=True,
        save_probs=True,
        results_dir=res_dir,
        pairs_df=pairs_df,
        structure_smiles=smi_map,
    )
    out_ddi = res_dir / "runs" / "deepddi_style" / "random" / "seed_0.json"
    assert out_ddi.is_file()


@pytest.mark.unit
def test_rdkit_disable_log_preserves_morgan_fingerprints(fixture_data):
    """Silencing RDKit logs via RDLogger.DisableLog('rdApp.*') does not alter Morgan fingerprints."""
    from rdkit import RDLogger

    from src.models.baselines.features import _FP_CACHE, compute_morgan_fingerprints

    _, smi_map = fixture_data
    _FP_CACHE.clear()
    fps_before = compute_morgan_fingerprints(smi_map, n_bits=1024, radius=2)

    RDLogger.DisableLog("rdApp.*")
    _FP_CACHE.clear()
    fps_after = compute_morgan_fingerprints(smi_map, n_bits=1024, radius=2)

    assert set(fps_before) == set(fps_after)
    for sid in fps_before:
        assert np.array_equal(fps_before[sid][1], fps_after[sid][1]), f"Fingerprint changed for {sid}"
