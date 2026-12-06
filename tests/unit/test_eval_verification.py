"""T-B9: scripts/eval_verification.py on a tiny hand-computed file, and the scoring/blind join."""

import math

import pandas as pd
import pytest

from scripts.eval_verification import cohen_kappa, join, score
from scripts.run_queries import BLIND_COLS, rows_for
from src.verify.claims import Claim
from src.verify.pipeline import CheckResult
from src.verify.verdict import VerdictResult

# (verdict, annotator1, annotator2)
ROWS = [
    ("SUPPORTED", "correct", "correct"),
    ("SUPPORTED", "incorrect", "incorrect"),
    ("SUPPORTED", "correct", ""),
    ("CONTRADICTED", "incorrect", "incorrect"),
    ("CONTRADICTED", "correct", "incorrect"),  # disputed: left out of the scores
    ("UNVERIFIABLE", "not_checkable", "not_checkable"),
    ("UNVERIFIABLE", "correct", "correct"),
    ("UNVERIFIABLE", "incorrect", ""),
]


def files():
    scoring = pd.DataFrame([{"query_id": f"q{i // 2}", "claim_id": f"c{i % 2 + 1}", "verdict": v,
                             "annotator1_label": "", "annotator2_label": "", "source_note": ""}
                            for i, (v, _, _) in enumerate(ROWS)])
    scoring = pd.concat([scoring, pd.DataFrame([{"query_id": "q9", "claim_id": "", "verdict": ""}])])  # no claims
    blind = pd.DataFrame([{"query_id": f"q{i // 2}", "claim_id": f"c{i % 2 + 1}", "question": "?", "claim_text": "t",
                           "annotator1_label": a1.upper() if i == 0 else a1, "annotator2_label": a2,
                           "source_note": "", "llm_draft_label": "", "llm_draft_reason": ""}
                          for i, (_, a1, a2) in enumerate(ROWS)])
    return scoring, blind.iloc[::-1]  # order must not matter


def test_t_b9_hand_computed_metrics():
    m = score(join(*files()))
    assert (m["n_claims"], m["n_scored"], m["n_disputed"], m["n_unlabelled"], m["n_double_labelled"]) == (8, 7, 1, 0, 6)
    # gold incorrect: rows 2, 4, 8; only row 2 is SUPPORTED
    assert m["error_exposure"] == pytest.approx(1 / 3)
    assert m["false_support_rate"] == pytest.approx(1 / 3)  # SUPPORTED rows 1, 2, 3
    assert m["coverage_cost"] == pytest.approx(1 / 3)  # gold correct 1, 3, 7; row 7 not SUPPORTED
    assert m["abstention_rate"] == pytest.approx(3 / 7)
    assert (m["precision_SUPPORTED"], m["recall_SUPPORTED"]) == (pytest.approx(2 / 3), pytest.approx(2 / 3))
    assert (m["precision_CONTRADICTED"], m["recall_CONTRADICTED"]) == (pytest.approx(1.0), pytest.approx(1 / 3))
    assert (m["precision_UNVERIFIABLE"], m["recall_UNVERIFIABLE"]) == (pytest.approx(1 / 3), pytest.approx(1.0))
    # a1=[c,i,i,c,n,c], a2=[c,i,i,i,n,c]: po=5/6, pe=13/36 -> kappa=17/23
    assert m["kappa"] == pytest.approx(17 / 23)


def test_kappa_edge_cases():
    assert cohen_kappa(["correct"] * 3, ["correct"] * 3) != cohen_kappa(["correct"] * 3, ["correct"] * 3)  # nan
    assert math.isnan(cohen_kappa([], []))
    assert cohen_kappa(["correct", "incorrect"], ["incorrect", "correct"]) == pytest.approx(-1.0)


def test_join_requires_every_scored_claim_and_valid_labels():
    scoring, blind = files()
    with pytest.raises(AssertionError, match="no row in the blind sheet"):
        join(scoring, blind.iloc[1:])
    bad = blind.copy()
    bad.loc[bad.index[0], "annotator2_label"] = "maybe"
    with pytest.raises(AssertionError, match="unknown labels"):
        join(scoring, bad)


def test_blind_sheet_hides_system_output():
    c = Claim(id="c1", text="Apixaban raises ibuprofen levels", precipitant_id="DB06605", victim_id="DB01050",
              claim_type="effect", effect_category="serum_concentration_increased")
    v = VerdictResult(claim_id="c1", verdict="UNVERIFIABLE", reason_code="no_matching_record", tags=["x"])
    r = CheckResult(status="ok", question="q?", answer="ANSWER TEXT", claims=[c], verdicts=[v], claims_checked=True)
    scoring = pd.DataFrame(rows_for("q001", "brand", r))
    assert scoring.loc[0, "verdict"] == "UNVERIFIABLE" and scoring.loc[0, "raw_answer"] == "ANSWER TEXT"
    blind = scoring.reindex(columns=BLIND_COLS).fillna("")
    assert list(blind.columns) == BLIND_COLS
    assert not {"verdict", "reason_code", "tags", "evidence_text", "raw_answer"} & set(blind.columns)
    assert "ANSWER TEXT" not in blind.to_csv() and "UNVERIFIABLE" not in blind.to_csv()
