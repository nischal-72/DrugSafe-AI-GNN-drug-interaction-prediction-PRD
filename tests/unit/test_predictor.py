"""A4-lite predictor interface tests (offline: tiny random-init checkpoint in tmp_path)."""

import time
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

from src.data.featurisation import smiles_to_data
from src.interfaces.predictor import (
    GNNPredictor,
    InvalidSmilesError,
    PairPrediction,
    StubPredictor,
    UnknownDrugError,
    fill_template,
)
from src.train.freeze import build_wrapper, load_label_map, predict_logits, save_frozen

FIXTURES = Path(__file__).resolve().parents[1] / "fixtures"
IBUPROFEN = "CC(C)CC1=CC=C(C=C1)C(C)C(O)=O"
APIXABAN = "COC1=CC=C(C=C1)N1N=C(C(N)=O)C2=C1C(=O)N(CC2)C1=CC=C(C=C1)N1CCCCC1=O"
SYMMETRIC = {30, 32, 41, 48, 49, 55, 65}
TRAIN_CLASSES = list(range(80))  # 80..85 absent -> must get probability 0


def _label_map() -> pd.DataFrame:
    return pd.DataFrame({
        "label": range(86),
        "label_id": range(1, 87),
        "is_symmetric": [c in SYMMETRIC for c in range(86)],
        "template_text": [f"#Drug1 changes effect {c} of #Drug2." for c in range(86)],
    })


def make_checkpoint(path: Path, model_name: str = "gnn_siamese", seed: int = 0) -> Path:
    torch.manual_seed(seed)
    wrapper = build_wrapper(model_name, {"hidden_dim": 16, "num_layers": 2, "seed": seed})
    return save_frozen(path, wrapper.model, model_name, wrapper.config, _label_map(),
                       TRAIN_CLASSES, temperature=1.5)


@pytest.fixture(scope="module")
def ckpt(tmp_path_factory) -> Path:
    return make_checkpoint(tmp_path_factory.mktemp("ckpt") / "tiny")


@pytest.fixture(scope="module")
def predictor(ckpt) -> GNNPredictor:
    return GNNPredictor(ckpt, drugs_path=FIXTURES / "drugs.csv")


@pytest.mark.parametrize("model_name", ["gnn_siamese", "gnn_coattn"])
def test_probabilities_sum_to_one_per_order(tmp_path, model_name):
    pred = GNNPredictor(make_checkpoint(tmp_path / model_name, model_name))
    p = pred.proba_both_orders(IBUPROFEN, APIXABAN)
    assert p.shape == (2, 86)
    np.testing.assert_allclose(p.sum(axis=1), 1.0, atol=1e-5)
    assert np.all(p[:, 80:] == 0.0)  # classes absent from training stay at zero
    out = pred.predict_pair(IBUPROFEN, APIXABAN)
    assert out.a_as_drug1 and out.b_as_drug1 and out.model_name == model_name


def test_top_k_sorted_both_orders_and_confidence(predictor):
    out = predictor.predict_pair(IBUPROFEN, APIXABAN, top_k=5)
    assert isinstance(out, PairPrediction)
    for rows in (out.a_as_drug1, out.b_as_drug1):
        assert len(rows) == 5
        probs = [r.probability for r in rows]
        assert probs == sorted(probs, reverse=True)
        assert all("#Drug1" in r.template_text and "#Drug2" in r.template_text for r in rows)
        assert all(r.is_symmetric == (r.label_id in SYMMETRIC) for r in rows)
    assert out.confidence == pytest.approx(max(out.a_as_drug1[0].probability, out.b_as_drug1[0].probability))


def test_swapping_inputs_swaps_orders(predictor):
    ab = predictor.proba_both_orders(IBUPROFEN, APIXABAN)
    ba = predictor.proba_both_orders(APIXABAN, IBUPROFEN)
    np.testing.assert_allclose(ab[0], ba[1], atol=1e-6)
    np.testing.assert_allclose(ab[1], ba[0], atol=1e-6)
    out_ab, out_ba = predictor.predict_pair(IBUPROFEN, APIXABAN), predictor.predict_pair(APIXABAN, IBUPROFEN)
    assert [r.label_id for r in out_ab.a_as_drug1] == [r.label_id for r in out_ba.b_as_drug1]


def test_directional_classes_differ_between_orders(predictor):
    p = predictor.proba_both_orders(IBUPROFEN, APIXABAN)
    directional = [c for c in TRAIN_CLASSES if c not in SYMMETRIC]
    assert not np.allclose(p[0, directional], p[1, directional], atol=1e-6)


def test_temperature_is_applied(predictor):
    p_cal = predictor.proba_both_orders(IBUPROFEN, APIXABAN)
    raw_logits = predictor.logits_both_orders(IBUPROFEN, APIXABAN) * predictor.temperature
    p_raw = torch.softmax(raw_logits.double(), dim=-1).numpy()
    np.testing.assert_array_equal(p_cal.argmax(1), p_raw.argmax(1))
    assert p_cal.max() < p_raw.max()  # T = 1.5 > 1 flattens the distribution


def test_invalid_smiles_raises(predictor):
    with pytest.raises(InvalidSmilesError):
        predictor.predict_pair("not_a_smiles(((", APIXABAN)
    with pytest.raises(InvalidSmilesError):
        predictor.predict_pair(IBUPROFEN, "")


def test_predict_pair_ids(predictor):
    drugs = pd.read_csv(FIXTURES / "drugs.csv")
    a, b = drugs["drug_id"].iloc[5], drugs["drug_id"].iloc[6]
    by_id = predictor.predict_pair_ids(a, b)
    by_smiles = predictor.predict_pair(drugs["smiles"].iloc[5], drugs["smiles"].iloc[6])
    assert by_id == by_smiles
    with pytest.raises(UnknownDrugError):
        predictor.predict_pair_ids("DB99999", b)


def test_reload_identical_outputs_and_stable_version(ckpt, predictor):
    again = GNNPredictor(ckpt)
    np.testing.assert_array_equal(
        predictor.proba_both_orders(IBUPROFEN, APIXABAN), again.proba_both_orders(IBUPROFEN, APIXABAN)
    )
    assert again.model_version == predictor.model_version
    assert len(again.model_version) == 17 and again.model_version != "stub-0"


def test_cpu_latency_under_one_second(predictor):
    predictor.predict_pair(IBUPROFEN, APIXABAN)  # warm-up
    t0 = time.perf_counter()
    for _ in range(5):
        predictor.predict_pair(IBUPROFEN, APIXABAN)
    assert (time.perf_counter() - t0) / 5 < 1.0


def test_stub_is_deterministic():
    s = StubPredictor()
    a, b = s.predict_pair("CCO", "CCN"), StubPredictor().predict_pair("CCO", "CCN")
    assert a == b and a.model_name == "STUB" and a.model_version == "stub-0"
    assert a != s.predict_pair("CCN", "CCO")
    assert [r.probability for r in a.a_as_drug1] == sorted((r.probability for r in a.a_as_drug1), reverse=True)


def test_fill_template():
    assert fill_template("#Drug1 raises #Drug2.", "A", "B") == "A raises B."


def test_predict_logits_matches_predictor(ckpt, predictor):
    store = {"S_a": smiles_to_data(IBUPROFEN), "S_b": smiles_to_data(APIXABAN)}
    df = pd.DataFrame({"structure1_id": ["S_a", "S_b"], "structure2_id": ["S_b", "S_a"], "label": [0, 1]})
    logits = predict_logits(predictor.model, df, store, TRAIN_CLASSES, batch_size=4)
    expected = predictor.logits_both_orders(IBUPROFEN, APIXABAN).numpy() * predictor.temperature
    np.testing.assert_allclose(logits[:, :80], expected[:, :80], rtol=1e-4, atol=1e-4)
    assert np.all(logits[:, 80:] < -1e8)


def test_load_label_map_reindexes(tmp_path):
    lm = _label_map().drop(columns="label")
    lm.to_csv(tmp_path / "lm.csv", index=False)
    out = load_label_map(tmp_path / "lm.csv")
    assert out["label"].tolist() == list(range(86))
