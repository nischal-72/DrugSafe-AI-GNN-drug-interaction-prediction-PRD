"""End-to-end check (PRD 8): question -> drugs -> pairs -> LLM answer -> claims -> verdicts -> summary.

Degrades safely: a name that needs confirmation stops before the LLM; an LLM failure returns the
evidence-only summary; an answer whose claims could not be extracted is returned with
claims_checked=False, never as a checked answer.
"""

from dataclasses import dataclass
from itertools import combinations
from pathlib import Path
from typing import Dict, List, Literal, Optional, Union

import pandas as pd
from pydantic import BaseModel

from src.interfaces.llm import GroqClient, LLMClient, LLMError, load_env
from src.verify.claims import Claim, decompose
from src.verify.evidence import (
    DATA_DIR,
    DEFAULT_CONFIG,
    GNNEvidenceSource,
    RecordStore,
    load_categories,
    load_predictor,
    load_verify_config,
)
from src.verify.normalise import Normaliser
from src.verify.verdict import PairFinding, VerdictResult, pair_finding, summarise, verify_claims

MAX_DRUGS = 5  # 10 pairs

ANSWER_SYSTEM = """You are a medication information assistant. Answer the user's question about taking these
drugs together in 2-4 plain sentences. Say which drug affects which and how, if you know. Do not give
doses. Do not say a combination is safe."""
GROUNDING = """
Reference data for these drugs (DrugBank-derived; use it and do not contradict it):
{lines}"""


@dataclass
class Resources:
    normaliser: Normaliser
    store: RecordStore
    categories: pd.DataFrame
    gnn_source: Optional[GNNEvidenceSource]
    llm: Optional[LLMClient]
    tau_high: float = 0.5


class DrugMention(BaseModel):
    text: str
    status: str
    drug_id: Optional[str] = None
    name: Optional[str] = None
    candidates: List[str] = []  # "Name (DBxxxxx)"
    candidate_ids: List[str] = []
    score: float = 0.0


class CheckResult(BaseModel):
    status: Literal["ok", "needs_confirmation", "error"]
    question: str
    drugs: List[DrugMention] = []
    pairs: List[List[str]] = []
    notes: List[str] = []
    answer: Optional[str] = None
    claims_checked: bool = False  # True only when claims were extracted and every one got a verdict
    error: Optional[str] = None  # llm_unavailable | invalid_llm_output | fewer_than_two_drugs | no_claims
    claims: List[Claim] = []
    verdicts: List[VerdictResult] = []
    findings: List[dict] = []
    summary: str = ""


def load_resources(predictor: str = "demo", data_dir: Union[str, Path] = DATA_DIR,
                   llm: Optional[LLMClient] = None,
                   config_path: Union[str, Path] = DEFAULT_CONFIG) -> Resources:
    """Real data, the chosen checkpoint ('demo' for the app, 'eval' for evaluation) and Groq unless given."""
    cfg = load_verify_config(config_path)
    proc = Path(data_dir) / "processed"
    names = pd.read_parquet(proc / "drug_names.parquet")
    cats = load_categories()
    store = RecordStore.from_data(data_dir)
    smiles = pd.read_parquet(proc / "drugs.parquet", columns=["drug_id", "smiles"])
    gnn = GNNEvidenceSource(load_predictor(predictor), dict(zip(smiles.drug_id, smiles.smiles)), cats,
                            dict(zip(names.drugbank_id, names.canonical_name)))
    if llm is None:
        load_env()
        llm = GroqClient()
    return Resources(Normaliser(names, threshold=cfg.get("fuzzy_threshold", 88)), store, cats, gnn, llm,
                     cfg.get("tau_high", 0.5))


def _grounding(pairs, store: RecordStore) -> str:
    lines = []
    for a, b in pairs:
        fwd, rev = store.records_for_pair(a, b)
        lines += [f"- {r.text}" for r in fwd + rev]
        if not (fwd or rev):
            lines.append(f"- {store.name(a)} and {store.name(b)}: "
                         + ("DrugBank lists an interaction (no detail)." if store.listed(a, b)
                            else "no record in the reference data (this is not proof of safety)."))
    return GROUNDING.format(lines="\n".join(lines))


def check(question: str, ground_answer: bool = False, predictor: str = "demo",
          resources: Optional[Resources] = None, answer_text: Optional[str] = None,
          drug_overrides: Optional[Dict[str, str]] = None) -> CheckResult:
    """ground_answer=True (app default) gives the LLM the record text; False verifies a plain chatbot answer.

    answer_text: verify this (pasted) answer instead of generating one. drug_overrides: mention text ->
    DrugBank id the user confirmed (case-insensitive); the caller checks the ids exist.
    """
    res = resources or load_resources(predictor)
    out = CheckResult(status="ok", question=question)
    overrides = {k.strip().casefold(): v for k, v in (drug_overrides or {}).items()}

    seen = {}
    for m in res.normaliser.find_mentions(question):
        if m.text.strip().casefold() in overrides:  # the user confirmed this mention
            m.drug_id, m.status = overrides[m.text.strip().casefold()], "resolved"
        key = m.drug_id or f"?{m.text.casefold()}"
        if key not in seen:
            seen[key] = DrugMention(text=m.text, status=m.status, drug_id=m.drug_id, score=m.score,
                                    name=res.store.name(m.drug_id) if m.drug_id else None,
                                    candidates=[f"{res.store.name(c)} ({c})" for c in m.candidates],
                                    candidate_ids=list(m.candidates))
    out.drugs = list(seen.values())
    if any(d.status != "resolved" for d in out.drugs):
        out.status = "needs_confirmation"
        out.notes.append("Please confirm the drug names before anything is checked.")
        return out
    ids = [d.drug_id for d in out.drugs]
    if len(ids) > MAX_DRUGS:
        out.notes.append(f"Only the first {MAX_DRUGS} drugs are checked ({len(ids)} found).")
        ids = ids[:MAX_DRUGS]
    if len(ids) < 2:
        out.status, out.error = "error", "fewer_than_two_drugs"
        out.notes.append("Name at least two drugs that are in the reference data.")
        return out
    pairs = list(combinations(ids, 2))
    out.pairs = [list(p) for p in pairs]
    findings: List[PairFinding] = [pair_finding(a, b, res.store, res.gnn_source, res.tau_high) for a, b in pairs]
    out.findings = [f.__dict__ for f in findings]

    system = ANSWER_SYSTEM + (_grounding(pairs, res.store) if ground_answer else "")
    out.answer = answer_text or None  # a pasted answer is shown even if the LLM is down (it stays unverified)
    try:
        if res.llm is None:
            raise LLMError("no LLM configured")
        out.answer = answer_text if answer_text else res.llm.complete(system, question)
    except LLMError:
        out.error = "llm_unavailable"
        out.notes.append("The answer service is unavailable; showing the reference-data check only.")
        out.summary = summarise(findings)
        return out

    cats = list(res.categories["effect_category"].unique())
    dec = decompose(out.answer, res.llm, res.normaliser, cats, res.categories)
    if dec.error or not dec.claims:
        out.error = dec.error or "no_claims"
        out.notes.append("The answer could not be checked claim by claim; treat it as unverified.")
        out.summary = summarise(findings)
        return out
    out.claims = dec.claims
    out.verdicts = verify_claims(dec.claims, res.store, res.gnn_source, res.tau_high)
    out.claims_checked = len(out.verdicts) == len(out.claims)
    out.summary = summarise(findings, out.verdicts)
    return out
