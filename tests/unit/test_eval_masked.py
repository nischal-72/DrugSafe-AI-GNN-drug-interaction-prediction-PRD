"""scripts/eval_masked.py with StubPredictor: claims, hidden records, metrics (offline)."""

import pandas as pd

from scripts.eval_masked import TAUS, build_claims, evaluate
from src.interfaces.predictor import StubPredictor
from src.verify.evidence import GNNEvidenceSource
from tests.unit.verify_helpers import AP, AS, CATEGORIES, FL, IB, NAME_OF, SMILES, WA, store

PAIRS = pd.DataFrame({"drug1_id": [AP, WA, FL], "drug2_id": [IB, AS, WA], "label": [5, 65, 46]})


def test_build_claims_true_and_false_of_the_same_direction_kind():
    claims = build_claims(PAIRS, CATEGORIES, seed=0)
    assert [t for _, t in claims] == [True, False] * 3
    cat = CATEGORIES.set_index("label")
    for (tc, _), (fc, _) in zip(claims[::2], claims[1::2]):
        assert (fc.precipitant_id, fc.victim_id) == (tc.precipitant_id, tc.victim_id)
        assert fc.effect_category != tc.effect_category
        assert cat.at[fc.effect_label_id, "effect_category"] == fc.effect_category
        assert cat.at[fc.effect_label_id, "direction"] == cat.at[tc.effect_label_id, "direction"]
    assert claims[0][0].effect_label_id == 5 and claims[0][0].precipitant_id == AP
    assert build_claims(PAIRS, CATEGORIES, seed=0) == claims  # seeded


def test_evaluate_with_hidden_records_never_supports():
    st = store(exclude=[AP, IB, WA, AS, FL])
    gnn = GNNEvidenceSource(StubPredictor(), SMILES, CATEGORIES, NAME_OF)
    df = evaluate(build_claims(PAIRS, CATEGORIES), st, gnn)
    assert list(df.tau_high) == list(TAUS)
    assert (df.n_supported == 0).all() and (df.n_contradicted == 0).all() and (df.share_unverifiable == 1).all()
    assert (df.recall_true_tagged.diff().dropna() <= 0).all()  # higher tau never tags more
    for r in df.itertuples():
        assert 0 <= r.recall_true_tagged <= 1 and 0 <= r.false_alarm_rate <= 1


def test_evaluate_refuses_visible_records():
    gnn = GNNEvidenceSource(StubPredictor(), SMILES, CATEGORIES, NAME_OF)
    try:
        evaluate(build_claims(PAIRS, CATEGORIES), store(), gnn)
    except AssertionError as e:
        assert "hidden" in str(e)
    else:
        raise AssertionError("visible records must be rejected")
