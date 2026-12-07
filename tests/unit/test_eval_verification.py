"""T-B9: eval_verification on tiny hand-computed files; blind-sheet join; annotation subset, LLM drafts, review sheet."""

import json
import math

import pandas as pd
import pytest

from scripts.annotate_assist import DRAFT_COLS, assist
from scripts.eval_verification import cohen_kappa, join, score
from scripts.make_annotation_sheet import blind_sheet, has_human_labels, select
from scripts.make_review_sheet import review_sheet
from scripts.run_queries import BLIND_COLS, rows_for
from src.interfaces.llm import StubLLM
from src.verify.claims import Claim
from src.verify.pipeline import CheckResult
from src.verify.verdict import VerdictResult

# (verdict, annotator1 = human, annotator2, llm draft)
ROWS = [
    ("SUPPORTED", "correct", "correct", "correct"),
    ("SUPPORTED", "incorrect", "incorrect", "correct"),
    ("SUPPORTED", "correct", "", "correct"),
    ("CONTRADICTED", "incorrect", "incorrect", "incorrect"),
    ("CONTRADICTED", "correct", "incorrect", "correct"),
    ("UNVERIFIABLE", "not_checkable", "not_checkable", "not_checkable"),
    ("UNVERIFIABLE", "correct", "correct", "correct"),
    ("UNVERIFIABLE", "incorrect", "", "not_checkable"),
]


def files(rows=ROWS, drop_human=()):
    scoring = pd.DataFrame([{"query_id": f"q{i // 2}", "claim_id": f"c{i % 2 + 1}", "verdict": v,
                             "annotator1_label": "", "annotator2_label": "", "source_note": ""}
                            for i, (v, *_) in enumerate(rows)])
    scoring = pd.concat([scoring, pd.DataFrame([{"query_id": "q9", "claim_id": "", "verdict": ""}])])  # no claims
    blind = pd.DataFrame([{"query_id": f"q{i // 2}", "claim_id": f"c{i % 2 + 1}", "question": "?", "claim_text": "t",
                           "annotator1_label": "" if i in drop_human else (a1.upper() if i == 0 else a1),
                           "annotator2_label": a2, "source_note": "", "llm_draft_label": d, "llm_draft_reason": "r"}
                          for i, (_, a1, a2, d) in enumerate(rows)])
    return scoring, blind.iloc[::-1]  # order must not matter


def test_t_b9_hand_computed_metrics_all_reviewed():
    s = score(join(*files()))
    m = s["primary_human_reviewed"]
    assert m["n"] == 8 and s["n_claims"] == 8 and s["n_unlabelled"] == 0
    assert m["error_exposure"] == pytest.approx(1 / 3)  # incorrect rows 2, 4, 8; row 2 SUPPORTED
    assert m["false_support_rate"] == pytest.approx(1 / 3)  # SUPPORTED rows 1, 2, 3
    assert m["coverage_cost"] == pytest.approx(2 / 4)  # correct rows 1, 3, 5, 7; 5 and 7 not SUPPORTED
    assert m["abstention_rate"] == pytest.approx(3 / 8)
    assert (m["precision_SUPPORTED"], m["recall_SUPPORTED"]) == (pytest.approx(2 / 3), pytest.approx(2 / 4))
    assert (m["precision_CONTRADICTED"], m["recall_CONTRADICTED"]) == (pytest.approx(1 / 2), pytest.approx(1 / 3))
    assert (m["precision_UNVERIFIABLE"], m["recall_UNVERIFIABLE"]) == (pytest.approx(1 / 3), pytest.approx(1.0))
    assert s["secondary_drafts_accepted"] == m  # every row reviewed: drafts change nothing
    # a1=[c,i,i,c,n,c], a2=[c,i,i,i,n,c] on rows 1,2,4,5,6,7: po=5/6, pe=13/36 -> 17/23
    assert (s["inter_annotator"]["n"], s["inter_annotator"]["kappa"]) == (6, pytest.approx(17 / 23))
    # drafts vs human: rows 2 and 8 differ -> 6/8
    assert s["pre_annotation_agreement"]["share_equal"] == pytest.approx(6 / 8)


def test_t_b9_primary_reviewed_only_secondary_accepts_drafts():
    s = score(join(*files(drop_human={6, 7})))  # rows 7, 8 have only drafts (correct, not_checkable)
    p, sec, pre = s["primary_human_reviewed"], s["secondary_drafts_accepted"], s["pre_annotation_agreement"]
    assert p["n"] == 6 and sec["n"] == 8
    assert p["error_exposure"] == pytest.approx(1 / 2)  # incorrect rows 2, 4
    assert p["coverage_cost"] == pytest.approx(1 / 3)  # correct rows 1, 3, 5; row 5 not SUPPORTED
    assert sec["error_exposure"] == pytest.approx(1 / 2)  # row 8 draft is not_checkable
    assert sec["coverage_cost"] == pytest.approx(2 / 4)  # row 7 draft correct, UNVERIFIABLE
    # rows 1-6: human [c,i,c,i,c,n], draft [c,c,c,i,c,n]: po=5/6, pe=15/36 -> 5/7
    assert pre["n"] == 6 and pre["share_equal"] == pytest.approx(5 / 6) and pre["kappa"] == pytest.approx(5 / 7)


def test_kappa_edge_cases():
    assert math.isnan(cohen_kappa(["correct"] * 3, ["correct"] * 3))
    assert math.isnan(cohen_kappa([], []))
    assert cohen_kappa(["correct", "incorrect"], ["incorrect", "correct"]) == pytest.approx(-1.0)


def test_join_on_query_and_claim_id():
    scoring, blind = files()
    j = join(scoring, blind)
    assert list(zip(j.query_id, j.claim_id, j.verdict))[:2] == [("q0", "c1", "SUPPORTED"), ("q0", "c2", "SUPPORTED")]
    assert len(join(scoring, blind.iloc[1:])) == 7  # a blind subset (e.g. 60 of 100 queries) joins fine
    orphan = blind.copy()
    orphan.loc[orphan.index[0], "claim_id"] = "c99"
    with pytest.raises(AssertionError, match="scored row"):
        join(scoring, orphan)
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
    blind = blind_sheet(scoring, ["q001"])
    assert list(blind.columns) == BLIND_COLS
    assert "ANSWER TEXT" not in blind.to_csv() and "UNVERIFIABLE" not in blind.to_csv()
    assert blind_sheet(scoring, ["q002"]).empty


def test_annotation_subset_is_stratified_and_keeps_order_pairs():
    types = {"record_directional": 30, "no_record": 15, "brand": 15, "misspelling": 10, "forum": 15,
             "three_drug": 10, "unknown_drug": 5}
    rows, i = [], 0
    for t, n in types.items():
        for k in range(n):
            i += 1
            ids = f"DB{k // 2:05d};DB9{k // 2:04d}" if t == "record_directional" else f"DB1{i:04d};DB2{i:04d}"
            if t == "record_directional" and k % 2:
                ids = ";".join(reversed(ids.split(";")))
            rows.append({"query_id": f"q{i:03d}", "query_type": t, "drug_ids": ids})
    q = pd.DataFrame(rows)
    s = select(q, 60, seed=0)
    assert s.query_type.value_counts().to_dict() == {"record_directional": 18, "no_record": 9, "brand": 9,
                                                     "forum": 9, "misspelling": 6, "three_drug": 6, "unknown_drug": 3}
    rd = s[s.query_type == "record_directional"].drug_ids.map(lambda x: "|".join(sorted(x.split(";"))))
    assert (rd.value_counts() == 2).all()  # both orders of each chosen pair
    assert select(q, 60, seed=0).equals(s)


def test_never_overwrite_human_labels(tmp_path):
    p = tmp_path / "b.csv"
    assert not has_human_labels(p)
    pd.DataFrame({"query_id": ["q1"], "annotator1_label": [""], "annotator2_label": [""]}).to_csv(p, index=False)
    assert not has_human_labels(p)
    pd.DataFrame({"query_id": ["q1"], "annotator1_label": ["correct"], "annotator2_label": [""]}).to_csv(p, index=False)
    assert has_human_labels(p)


def _blind():
    return pd.DataFrame({"query_id": ["q1", "q1", "q2"], "claim_id": ["c1", "c2", "c1"],
                         "question": ["Q1?", "Q1?", "Q2?"], "claim_text": ["A raises B", "No interaction", "Ask"],
                         "annotator1_label": ["correct", "", ""], "annotator2_label": ["", "", ""],
                         "source_note": ["DDInter", "", ""], "llm_draft_label": ["", "", ""],
                         "llm_draft_reason": ["", "", ""]})


def test_annotate_assist_writes_only_draft_columns_from_question_and_claim():
    seen = []

    class Spy(StubLLM):
        def complete(self, system, user, json_schema=None):
            seen.append(user)
            return super().complete(system, user, json_schema)
    llm = Spy({"Question: Q1?\nClaim: A raises B": json.dumps({"label": "correct", "reason": "documented"}),
               "Question: Q1?\nClaim: No interaction": json.dumps({"label": "INCORRECT", "reason": "listed\n x"}),
               "Question: Q2?\nClaim: Ask": "{not json"})
    blind = _blind()
    out = assist(blind, llm)
    assert list(out.llm_draft_label) == ["correct", "incorrect", ""]
    assert list(out.llm_draft_reason)[:2] == ["documented", "listed x"] and "failed" in out.llm_draft_reason[2]
    others = [c for c in blind.columns if c not in DRAFT_COLS]
    assert out[others].equals(blind[others]) and out.annotator1_label[0] == "correct"
    assert all(u.startswith("Question: ") and "verdict" not in u.lower() for u in seen) and len(seen) == 3
    again = assist(out, llm)  # only missing drafts are asked again
    assert len(seen) == 4 and list(again.llm_draft_label)[:2] == ["correct", "incorrect"]


def test_review_sheet_priorities_and_seeded_sample():
    blind = pd.DataFrame({"query_id": [f"q{i}" for i in range(10)], "claim_id": ["c1"] * 10,
                          "question": ["?"] * 10, "claim_text": ["t"] * 10,
                          "llm_draft_label": ["incorrect", "not_checkable", "", "correct", "correct", "correct",
                                              "correct", "correct", "correct", "correct"],
                          "llm_draft_reason": [""] * 10})
    scoring = pd.DataFrame({"query_id": [f"q{i}" for i in range(10)], "claim_id": ["c1"] * 10,
                            "claim_type": ["effect"] * 3 + ["interaction_absent"] + ["effect"] * 6})
    s = review_sheet(blind, scoring, share=0.3, seed=0)
    by = dict(zip(s.query_id, zip(s.priority, s.review_reason)))
    assert by["q0"] == (1, "draft incorrect") and by["q3"] == (2, "no-interaction claim")
    assert by["q1"] == (3, "draft not_checkable") and by["q2"] == (3, "no draft")
    assert sum(p == 4 for p, _ in by.values()) == 2  # 30% of the 6 remaining, rounded
    assert s.review_required.sum() == 6 and list(s.priority) == sorted(s.priority)
    assert review_sheet(blind, scoring, seed=0).equals(s)


# ---- BC-2c: reference labels (auto_label), review sheet with reference, three label sets ----
# reference labels for ROWS 1..8 (pair-level claims only in practice; values chosen by hand)
REF = ["correct", "correct", "", "incorrect", "", "", "", "incorrect"]


def reference_df():
    return pd.DataFrame([{"query_id": f"q{i // 2}", "claim_id": f"c{i % 2 + 1}", "reference_label": r}
                         for i, r in enumerate(REF)])


def test_t_b9_reference_labelled_set_and_agreement_with_human():
    s = score(join(*files(), reference_df()))
    r = s["reference_labelled"]
    # rows 1 (SUP, correct), 2 (SUP, correct), 4 (CON, incorrect), 8 (UNV, incorrect)
    assert r["n"] == 4 and r["abstention_rate"] == pytest.approx(1 / 4)
    assert (r["error_exposure"], r["false_support_rate"], r["coverage_cost"]) == (0.0, 0.0, 0.0)
    assert (r["precision_SUPPORTED"], r["recall_CONTRADICTED"]) == (pytest.approx(1.0), pytest.approx(1 / 2))
    # human on those rows [c,i,i,i] vs reference [c,c,i,i]: 3/4 equal; pe = 1/4*2/4 + 3/4*2/4 = 1/2 -> kappa 1/2
    a = s["reference_vs_human"]
    assert (a["n"], a["share_equal"], a["kappa"]) == (4, pytest.approx(3 / 4), pytest.approx(1 / 2))
    assert s["primary_human_reviewed"] == score(join(*files()))["primary_human_reviewed"]  # unchanged by reference
    assert math.isnan(score(join(*files()))["reference_labelled"]["error_exposure"])  # no reference file: empty set


def test_auto_label_pair_level_rules():
    from scripts.auto_label import reference_labels
    A, B, C, D = "DB1", "DB2", "DB3", "DB4"
    rows = [  # (claim_type, text, precipitant, victim, effect_category, polarity, drug_status)
        ("interaction_present", "A and B interact.", A, B, "", "affirmed", "resolved"),       # DDInter -> correct
        ("interaction_present", "A and C interact.", A, C, "", "affirmed", "resolved"),       # DrugBank only -> none
        ("interaction_present", "A inhibits B's metabolism.", A, B, "", "affirmed", "resolved"),  # mechanism -> none
        ("interaction_absent", "There is no interaction.", C, A, "", "affirmed", "resolved"),  # DrugBank -> incorrect
        ("interaction_absent", "A does not affect B's metabolism.", B, A, "", "affirmed", "resolved"),  # specific
        ("interaction_absent", "There is no major interaction.", B, A, "", "affirmed", "resolved"),  # hedged
        ("interaction_absent", "B and D do not interact.", B, D, "", "affirmed", "resolved"),  # not listed -> none
        ("severity", "The interaction is usually mild.", A, B, "", "affirmed", "resolved"),  # Moderate -> incorrect
        ("severity", "This is a moderate interaction.", B, A, "", "affirmed", "resolved"),   # -> correct
        ("effect", "A raises B levels.", A, B, "serum_concentration_increased", "affirmed", "resolved"),  # none
        ("interaction_present", "A and B interact.", A, "", "", "affirmed", "needs_confirmation"),  # none
        ("interaction_present", "A and B do not interact.", A, B, "", "negated", "resolved"),  # absence -> incorrect
    ]
    scoring = pd.DataFrame([{"query_id": "q1", "claim_id": f"c{i}", "claim_type": t, "claim_text": x,
                             "precipitant_id": p, "victim_id": v, "effect_category": e, "polarity": pol,
                             "drug_status": st} for i, (t, x, p, v, e, pol, st) in enumerate(rows)])
    scoring = pd.concat([scoring, pd.DataFrame([{"query_id": "q2", "claim_id": ""}])])  # no-claim row is skipped
    ref = reference_labels(scoring, {(A, B): "Moderate"}, {(A, C), (A, B)})
    got = list(zip(ref.reference_label, ref.reference_source, ref.reference_caveat))
    assert got == [("correct", "DDInter", ""), ("", "", ""), ("", "", ""), ("incorrect", "DrugBank", ""),
                   ("", "", "specific_absence"), ("", "", "qualified_absence"), ("", "", ""),
                   ("incorrect", "DDInter level Moderate", ""), ("correct", "DDInter level Moderate", ""),
                   ("", "", ""), ("", "", ""), ("incorrect", "DDInter+DrugBank", "")]


def test_review_sheet_with_reference_labels():
    n = 15  # q0 and q6..q14 agree with the reference; q1 disagrees; q2..q5 have no reference
    drafts = ["correct", "correct", "incorrect", "correct", "not_checkable", "correct"] + ["correct"] * 9
    refs = ["correct", "incorrect", "", "", "", ""] + ["correct"] * 9
    blind = pd.DataFrame({"query_id": [f"q{i:02d}" for i in range(n)], "claim_id": ["c1"] * n, "question": ["?"] * n,
                          "claim_text": ["t"] * n, "llm_draft_label": drafts, "llm_draft_reason": [""] * n})
    scoring = pd.DataFrame({"query_id": blind.query_id, "claim_id": ["c1"] * n,
                            "claim_type": ["effect"] * 3 + ["interaction_absent"] + ["effect"] * 11})
    reference = pd.DataFrame({"query_id": blind.query_id, "claim_id": ["c1"] * n, "reference_label": refs,
                              "reference_source": ["DDInter" if r else "" for r in refs]})
    s = review_sheet(blind, scoring, seed=0, reference=reference)
    by = dict(zip(s.query_id, zip(s.priority, s.review_reason)))
    assert by["q01"] == (1, "reference disagrees with draft") and by["q02"] == (1, "draft incorrect")
    assert by["q03"] == (2, "no-interaction claim") and by["q04"] == (3, "draft not_checkable")
    assert by["q05"] == (5, "")  # 30% of 1 no-reference row rounds to 0
    agree = [by[q] for q in ["q00"] + [f"q{i:02d}" for i in range(6, 15)]]
    assert sum(p == 4 for p, _ in agree) == 2  # 20% of 10 reference = draft rows
    assert all(r == "reference agrees with draft (optional)" for p, r in agree if p == 5)
    assert int(s.review_required.sum()) == 6 and s.equals(review_sheet(blind, scoring, seed=0, reference=reference))
