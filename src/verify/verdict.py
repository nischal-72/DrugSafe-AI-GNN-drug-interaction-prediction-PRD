"""Verdict engine (FR-B7, PRD 8.4) and safety summary (FR-B9).

`decide` is a pure function of (claim, record evidence, GNN evidence, tau_high). Verdicts come from
records; the GNN can only add an UNVERIFIABLE tag or a conflict note, never SUPPORTED/CONTRADICTED.
"""

import re
from dataclasses import dataclass
from typing import Dict, Iterable, List, Literal, Optional, Sequence

from pydantic import BaseModel

from src.verify.claims import OUT_OF_SCOPE_TYPES, Claim
from src.verify.evidence import (
    IMPLICATIONS_CSV,
    GNNEvidence,
    GNNEvidenceSource,
    Implication,
    Record,
    RecordStore,
    load_categories,
    load_implications,
)

Verdict = Literal["SUPPORTED", "CONTRADICTED", "UNVERIFIABLE"]
DEFAULT_TAU_HIGH = 0.5  # justified from the eval reliability table, DECISIONS #30


class EvidenceItem(BaseModel):
    source: Literal["record", "listed", "gnn"]
    source_id: str
    text: str
    label: Optional[int] = None
    effect_category: Optional[str] = None
    probability: Optional[float] = None
    order: Optional[Literal["forward", "reverse"]] = None


class VerdictResult(BaseModel):
    claim_id: str
    verdict: Verdict
    reason_code: str
    tags: List[str] = []
    evidence: List[EvidenceItem] = []
    note: str = ""  # shown with the verdict


LISTED_NOTE = "Listed as interacting in DrugBank; no mechanism or direction verified."
# An "interaction_present" claim whose text names an effect or mechanism is really an effect claim.
MECHANISM_CUE = re.compile(
    r"\b(increas|decreas|reduc|rais|lower|enhanc|inhibit|induc|potentiat|metaboli|concentration|levels?\b|"
    r"absorption|clearance|excretion|bleed|prolong|risk of|toxicity|efficacy|effects? of|activit)", re.IGNORECASE)


def _record_items(records: Iterable[Record]) -> List[EvidenceItem]:
    return [EvidenceItem(source="record", source_id=r.source_id, text=r.text, label=r.label,
                         effect_category=r.effect_category) for r in records]


def _gnn_items(gnn: Optional[GNNEvidence], category: Optional[str]) -> List[EvidenceItem]:
    if gnn is None:
        return []
    items = []
    for order, o in (("forward", gnn.forward), ("reverse", gnn.reverse)):
        for lbl, p, text in o.top:
            items.append(EvidenceItem(source="gnn", source_id=f"{gnn.source_id}:{order}", text=text, label=lbl,
                                      probability=p, order=order))
        if category is not None:
            items.append(EvidenceItem(source="gnn", source_id=f"{gnn.source_id}:{order}",
                                      text=f"Model probability of {category} ({order} order)",
                                      effect_category=category, probability=o.category_probs.get(category, 0.0),
                                      order=order))
    return items


def _no_record(claim_id: str, gnn: Optional[GNNEvidence], score_fwd: float, score_rev: float, tau: float,
               category: Optional[str], extra_tags: Sequence[str] = (), either_order: bool = True) -> VerdictResult:
    """PRD rows 3 and 4: no matching record -> always UNVERIFIABLE.

    either_order=False (directional effect claims, DECISIONS #47): only the claimed order can assert; a
    reverse-order hit is reported as `model_reverse_order_only` without `model_predicted_unconfirmed`.
    """
    tags = list(extra_tags)
    asserted = score_fwd >= tau or (either_order and score_rev >= tau)
    if gnn is None:
        reason = "no_evidence"
    elif asserted:
        reason = "no_evidence"
        tags.append("model_predicted_unconfirmed")
        if score_fwd < tau:
            tags.append("model_reverse_order_only")
    else:
        reason = "low_model_confidence"
        if score_rev >= tau:
            tags.append("model_reverse_order_only")
    return VerdictResult(claim_id=claim_id, verdict="UNVERIFIABLE", reason_code=reason, tags=tags,
                         evidence=_gnn_items(gnn, category))


_DEFAULT_IMPLICATIONS: Optional[List[Implication]] = None
_LABEL_PRECISE: Optional[Dict[int, bool]] = None


def _default_implications() -> List[Implication]:
    global _DEFAULT_IMPLICATIONS
    if _DEFAULT_IMPLICATIONS is None:
        _DEFAULT_IMPLICATIONS = load_implications()
    return _DEFAULT_IMPLICATIONS


_LABEL_CATEGORY: Optional[Dict[int, str]] = None
_LABEL_SYMMETRIC: Optional[Dict[int, bool]] = None
_CATEGORY_SYMMETRIC: Optional[Dict[str, bool]] = None  # True only if every label of the category is symmetric


def _load_label_info() -> None:
    global _LABEL_PRECISE, _LABEL_CATEGORY, _LABEL_SYMMETRIC, _CATEGORY_SYMMETRIC
    if _LABEL_PRECISE is None:
        cats = load_categories(IMPLICATIONS_CSV.parent / "effect_categories.csv")
        _LABEL_PRECISE = dict(zip(cats["label"], cats["precise"].astype(bool)))
        _LABEL_CATEGORY = dict(zip(cats["label"], cats["effect_category"]))
        sym = cats["direction"] == "symmetric"
        _LABEL_SYMMETRIC = dict(zip(cats["label"], sym))
        _CATEGORY_SYMMETRIC = sym.groupby(cats["effect_category"]).all().to_dict()


def either_order_applies(category: str, label: Optional[int]) -> bool:
    """Symmetric effects may be asserted from either drug order; directional ones only from the claimed order.

    A named label decides; otherwise the category counts as symmetric only if all its labels are.
    """
    _load_label_info()
    if label is not None and label in _LABEL_SYMMETRIC:
        return bool(_LABEL_SYMMETRIC[label])
    return bool(_CATEGORY_SYMMETRIC.get(category, False))


def _label_precise(label: Optional[int]) -> bool:
    """None (no label named) counts as precise; else the label's `precise` flag from the categories config."""
    if label is None:
        return True
    _load_label_info()
    return _LABEL_PRECISE.get(label, False)


def _listed_item(claim: Claim) -> EvidenceItem:
    a, b = claim.precipitant_name or claim.precipitant_id, claim.victim_name or claim.victim_id
    return EvidenceItem(source="listed", source_id=f"DrugBank-list:{claim.precipitant_id}|{claim.victim_id}",
                        text=f"DrugBank lists an interaction between {a} and {b} (no effect given).")


def decide(claim: Claim, forward: Sequence[Record], reverse: Sequence[Record], gnn: Optional[GNNEvidence],
           tau_high: float = DEFAULT_TAU_HIGH, categories: Optional[Sequence[str]] = None,
           implications: Optional[Sequence[Implication]] = None, listed: bool = False) -> VerdictResult:
    """forward = records with the claim's precipitant as #Drug1; reverse = victim as #Drug1;
    listed = DrugBank's id list names the pair (no effect text).

    A record of one effect never contradicts a claim of another effect; only an absence claim, a reversed
    directional record, or the opposite direction of the same quantity (opposite_category) contradicts.
    """
    cid = claim.id
    implications = _default_implications() if implications is None else implications

    def unverifiable(reason: str, tags: Sequence[str] = (), evidence: Sequence[EvidenceItem] = ()) -> VerdictResult:
        return VerdictResult(claim_id=cid, verdict="UNVERIFIABLE", reason_code=reason, tags=list(tags),
                             evidence=list(evidence))

    if claim.claim_type in OUT_OF_SCOPE_TYPES:
        return unverifiable("out_of_scope")
    if claim.drug_status == "unrecognised":
        return unverifiable("unrecognised_drug")
    if claim.drug_status == "needs_confirmation":  # fuzzy name: never verified without the user's confirmation
        return unverifiable("ambiguous_claim", ["name_needs_confirmation"])
    if claim.drug_status == "ambiguous" or not claim.precipitant_id or not claim.victim_id:
        return unverifiable("ambiguous_claim")

    if claim.claim_type == "interaction_present" and claim.polarity == "affirmed" and MECHANISM_CUE.search(claim.text):
        _load_label_info()
        cat = claim.effect_category or _LABEL_CATEGORY.get(claim.effect_label_id)
        if not cat:  # a mechanism is asserted but we cannot tell which: do not let a bare listing support it
            return unverifiable("ambiguous_claim", ["mechanism_unspecified"])
        r = decide(claim.model_copy(update={"claim_type": "effect", "effect_category": cat}), forward, reverse, gnn,
                   tau_high, categories, implications, listed)
        r.tags.insert(0, "retyped_as_effect")
        return r

    records = [*forward, *reverse]
    gf = gnn.forward.confidence if gnn else 0.0
    gr = gnn.reverse.confidence if gnn else 0.0

    if claim.claim_type == "severity":  # the benchmark records no severity
        return unverifiable("no_evidence", ["severity_not_recorded"], _record_items(records) + _gnn_items(gnn, None))

    absent = (claim.claim_type == "interaction_absent") != (claim.polarity == "negated")
    known = _record_items(records) + ([_listed_item(claim)] if listed else [])
    if claim.claim_type in ("interaction_present", "interaction_absent"):
        if absent:
            if records or listed:
                return VerdictResult(claim_id=cid, verdict="CONTRADICTED", reason_code="record_contradicts",
                                     tags=["interaction_recorded" if records else "interaction_listed"],
                                     evidence=known)
            return _no_record(cid, gnn, gf, gr, tau_high, None, ["absence_not_provable"])
        if records or listed:  # "they interact", no specific effect
            return VerdictResult(claim_id=cid, verdict="SUPPORTED", reason_code="record_confirms",
                                 tags=["listed_unspecified"], evidence=known, note=LISTED_NOTE)
        return _no_record(cid, gnn, gf, gr, tau_high, None)

    # effect claims
    cat = claim.effect_category
    if not cat or (categories is not None and cat not in categories):
        return unverifiable("ambiguous_claim", ["no_effect_category"])
    lbl = claim.effect_label_id
    claim_precise = _label_precise(lbl)

    def fits(r: Record) -> bool:  # an imprecise label on either side needs the same label
        return r.label == lbl or (r.precise and claim_precise)

    same_cat = [r for r in forward if r.effect_category == cat] + \
               [r for r in reverse if r.effect_category == cat and r.symmetric]
    match = [r for r in same_cat if fits(r)]
    reversed_dir = [r for r in reverse if r.effect_category == cat and not r.symmetric and fits(r)]
    implied = []
    if claim_precise:
        for rule in implications:
            if rule.claim_category == cat:
                pool = records if rule.order == "either" else forward
                implied += [r for r in pool if r.effect_category == rule.recorded_category]
    opposite = [r for r in forward if r.opposite_category == cat] if claim_precise else []
    pf = gnn.forward.category_probs.get(cat, 0.0) if gnn else 0.0
    pr = gnn.reverse.category_probs.get(cat, 0.0) if gnn else 0.0
    either = either_order_applies(cat, lbl)

    if claim.polarity == "negated":
        if match or implied:
            return VerdictResult(claim_id=cid, verdict="CONTRADICTED", reason_code="record_contradicts",
                                 tags=["recorded_effect_denied" if match else "implied_effect_denied"],
                                 evidence=_record_items(match or implied))
        if records or listed:  # other effects recorded: says nothing explicit about this one
            return unverifiable("no_evidence", ["negation_not_provable"], known)
        return _no_record(cid, gnn, pf, pr, tau_high, cat, ["negation_not_provable"], either)

    if match:
        return VerdictResult(claim_id=cid, verdict="SUPPORTED", reason_code="record_confirms",
                             evidence=_record_items(match))
    if implied:
        return VerdictResult(claim_id=cid, verdict="SUPPORTED", reason_code="record_confirms",
                             tags=["implied_by_record"], evidence=_record_items(implied))
    if reversed_dir or opposite:
        tags = ["direction_reversed"] if reversed_dir else ["opposite_effect_recorded"]
        if gnn is not None and pf >= tau_high:
            tags.append("conflict_gnn_agrees_with_claim")
        return VerdictResult(claim_id=cid, verdict="CONTRADICTED", reason_code="record_contradicts", tags=tags,
                             evidence=_record_items(reversed_dir or opposite) + _gnn_items(gnn, cat))
    if records or listed:  # a record of another effect (or a bare listing) does not show this effect is false
        tags = ["category_level_only"] if same_cat else (["different_effect_recorded"] if records else [])
        if listed:
            tags.append("listed_in_drugbank_no_detail")
        r = _no_record(cid, gnn, pf, pr, tau_high, cat, tags, either)
        return r.model_copy(update={"reason_code": "no_matching_record", "evidence": known + r.evidence})
    return _no_record(cid, gnn, pf, pr, tau_high, cat, either_order=either)


def verify_claims(claims: Sequence[Claim], store: RecordStore, gnn_source: Optional[GNNEvidenceSource],
                  tau_high: float = DEFAULT_TAU_HIGH) -> List[VerdictResult]:
    """Gather evidence per claim and apply `decide`."""
    cats = list(store.categories["effect_category"].unique())
    out = []
    for c in claims:
        fwd, rev, gnn, listed = [], [], None, False
        if c.precipitant_id and c.victim_id and c.drug_status == "resolved":
            fwd, rev = store.records_for_pair(c.precipitant_id, c.victim_id)
            listed = store.listed(c.precipitant_id, c.victim_id)
            if gnn_source is not None and c.claim_type not in OUT_OF_SCOPE_TYPES:
                gnn = gnn_source.get(c.precipitant_id, c.victim_id)
        out.append(decide(c, fwd, rev, gnn, tau_high, cats, listed=listed))
    return out


# ---- Safety summary (FR-B9): approved templates only ----
CAUTION_RECORD = ("Caution: {a} and {b} have a recorded interaction in the reference data. "
                  "Please consult a pharmacist or doctor before taking them together.")
CAUTION_MODEL = ("Caution: the model predicts a possible interaction between {a} and {b}, which is not "
                 "confirmed in the reference data. Please consult a pharmacist or doctor before taking them together.")
NONE_FOUND = "No interaction found in the available sources; this is not proof of safety."
COUNTS = "Claims checked: {s} supported, {c} contradicted, {u} unverifiable."
APPROVED_TEMPLATES = (CAUTION_RECORD, CAUTION_MODEL, NONE_FOUND, COUNTS)


@dataclass
class PairFinding:
    a_name: str
    b_name: str
    record_found: bool  # a TDC record or a DrugBank id-list entry
    model_predicted: bool  # GNN confidence >= tau_high in either order


def pair_finding(a: str, b: str, store: RecordStore, gnn_source: Optional[GNNEvidenceSource],
                 tau_high: float = DEFAULT_TAU_HIGH) -> PairFinding:
    fwd, rev = store.records_for_pair(a, b)
    gnn = gnn_source.get(a, b) if gnn_source is not None else None
    predicted = gnn is not None and max(gnn.forward.confidence, gnn.reverse.confidence) >= tau_high
    return PairFinding(store.name(a), store.name(b), bool(fwd or rev or store.listed(a, b)), predicted)


def summarise(findings: Sequence[PairFinding], results: Sequence[VerdictResult] = ()) -> str:
    """Never states that a combination is safe."""
    lines = []
    for f in findings:
        if f.record_found:
            lines.append(CAUTION_RECORD.format(a=f.a_name, b=f.b_name))
        elif f.model_predicted:
            lines.append(CAUTION_MODEL.format(a=f.a_name, b=f.b_name))
    if not lines:
        lines.append(NONE_FOUND)
    if results:
        n = {v: sum(r.verdict == v for r in results) for v in ("SUPPORTED", "CONTRADICTED", "UNVERIFIABLE")}
        lines.append(COUNTS.format(s=n["SUPPORTED"], c=n["CONTRADICTED"], u=n["UNVERIFIABLE"]))
    return "\n".join(lines)


def template_pattern(template: str) -> "re.Pattern[str]":
    """Regex that matches exactly the lines a template can produce (for tests and audits)."""
    parts = re.split(r"\{[a-z]+\}", template)
    return re.compile("^" + ".+?".join(re.escape(p) for p in parts) + "$")
