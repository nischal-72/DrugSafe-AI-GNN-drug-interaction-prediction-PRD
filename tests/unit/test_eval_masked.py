"""scripts/eval_masked.py with StubPredictor: claim kinds, hidden records, metrics (offline)."""

import pandas as pd
import pytest

from scripts.eval_masked import KINDS, TAUS, build_claims, evaluate, to_markdown
from src.interfaces.predictor import StubPredictor
from src.verify.evidence import GNNEvidenceSource
from tests.unit.verify_helpers import AP, AS, CATEGORIES, FL, IB, NAME_OF, SI, SMILES, WA, store

# AP->IB 5 (directional, no opposite); WA->AS 65 (symmetric); FL->WA 46 metabolism_decreased (opposite exists);
# SI->FL 72 serum_concentration_increased, with FL->SI 72 also recorded (reversed claim would be true: skipped)
PAIRS = pd.DataFrame({"drug1_id": [AP, WA, FL, SI], "drug2_id": [IB, AS, WA, FL], "label": [5, 65, 46, 72]})
KNOWN = pd.concat([PAIRS, pd.DataFrame({"drug1_id": [FL], "drug2_id": [SI], "label": [72]})])
CAT = CATEGORIES.set_index("label")


def test_build_claims_kinds():
    claims = build_claims(PAIRS, CATEGORIES, seed=0, known=KNOWN)
    by = {}
    for c, k in claims:
        by.setdefault(k, []).append(c)
    assert {k: len(v) for k, v in by.items()} == {"true": 4, "reversed": 2, "opposite": 2, "random": 4}
    rev = {(c.precipitant_id, c.victim_id, c.effect_label_id) for c in by["reversed"]}
    assert rev == {(IB, AP, 5), (WA, FL, 46)}  # not the symmetric 65, not SI/FL (reverse recorded)
    opp = {(c.precipitant_id, c.victim_id, c.effect_category) for c in by["opposite"]}
    assert opp == {(FL, WA, "metabolism_increased"), (SI, FL, "serum_concentration_decreased")}
    for c in by["opposite"] + by["random"]:
        assert CAT.at[c.effect_label_id, "effect_category"] == c.effect_category
    for t, f in zip(by["true"], by["random"]):
        assert (f.precipitant_id, f.victim_id) == (t.precipitant_id, t.victim_id) and f.effect_category != t.effect_category
        assert CAT.at[f.effect_label_id, "direction"] == CAT.at[t.effect_label_id, "direction"]
    assert build_claims(PAIRS, CATEGORIES, seed=0, known=KNOWN) == claims  # seeded


def test_evaluate_per_kind_with_hidden_records():
    st = store(exclude=[AP, IB, WA, AS, FL, SI])
    gnn = GNNEvidenceSource(StubPredictor(), SMILES, CATEGORIES, NAME_OF)
    df = evaluate(build_claims(PAIRS, CATEGORIES, known=KNOWN), st, gnn)
    assert sorted(set(df.kind)) == sorted(KINDS) and sorted(set(df.tau_high)) == list(TAUS)
    assert (df.n_supported == 0).all() and (df.n_contradicted == 0).all() and (df.share_unverifiable == 1).all()
    assert (df.share_tagged <= df.share_tagged_either_order_old).all()  # claimed order never tags more
    for _, g in df.groupby("kind"):
        assert (g.sort_values("tau_high").share_tagged.diff().dropna() <= 0).all()  # higher tau never tags more
    md = to_markdown(df, {"x": "y"})
    assert "true (n=4)" in md and "reversed (n=2)" in md and "SUPPORTED 0" in md


def test_evaluate_refuses_visible_records():
    gnn = GNNEvidenceSource(StubPredictor(), SMILES, CATEGORIES, NAME_OF)
    with pytest.raises(AssertionError, match="hidden"):
        evaluate(build_claims(PAIRS, CATEGORIES, known=KNOWN), store(), gnn)
