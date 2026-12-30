"""Claim schema and LLM claim decomposer (FR-B3)."""

import json
import re
from typing import Dict, List, Literal, Optional, Sequence

import pandas as pd
from pydantic import BaseModel, ValidationError

from src.interfaces.llm import LLMClient, LLMError, LLMOutputError
from src.verify.normalise import Normaliser

ClaimType = Literal["interaction_present", "interaction_absent", "effect", "severity", "advice", "other"]
Polarity = Literal["affirmed", "negated"]
DrugStatus = Literal["resolved", "needs_confirmation", "ambiguous", "unrecognised"]
OUT_OF_SCOPE_TYPES = ("advice", "other")


class Claim(BaseModel):
    id: str
    text: str
    precipitant_id: Optional[str] = None  # acts: #Drug1
    victim_id: Optional[str] = None  # affected: #Drug2
    precipitant_name: str = ""
    victim_name: str = ""
    drug_status: DrugStatus = "resolved"  # worst resolution status of the two drug names
    claim_type: ClaimType
    effect_category: Optional[str] = None
    effect_label_id: Optional[int] = None  # one of the 86 reindexed labels, when the claim names one
    polarity: Polarity = "affirmed"


class RawClaim(BaseModel):
    """What the LLM must return per claim (names, not ids)."""

    text: str
    precipitant: Optional[str] = None
    victim: Optional[str] = None
    claim_type: ClaimType
    effect_category: Optional[str] = None
    effect_label_id: Optional[int] = None
    polarity: Polarity = "affirmed"


class RawDecomposition(BaseModel):
    claims: List[RawClaim]


class Decomposition(BaseModel):
    claims: List[Claim]
    error: Optional[str] = None  # "invalid_llm_output" | "llm_unavailable" when degraded


SYSTEM_PROMPT = """You split a medication answer into atomic claims about drug pairs. Output JSON only.
Rules:
- One relation per claim. Copy the claim wording from the answer into "text".
- "precipitant" is the drug that acts (causes the change); "victim" is the drug that is affected.
  If the answer does not say which drug acts on which, put them in the order they are mentioned.
- claim_type: interaction_present (the drugs interact, and NO effect or mechanism is named),
  interaction_absent (the drugs do not interact / no interaction), effect (any named effect or
  mechanism, e.g. "inhibits the enzyme that metabolizes X", "raises X levels"), severity (how serious),
  advice (dosing, timing, monitoring, what to do), other (anything else, e.g. lifestyle).
- effect_category: required for effect claims, one of: {categories}; null otherwise.
- polarity: "negated" if the claim denies the relation (e.g. "does not increase"), else "affirmed".
Return {{"claims": [{{"text": ..., "precipitant": ..., "victim": ..., "claim_type": ...,
"effect_category": ..., "effect_label_id": ..., "polarity": ...}}]}}."""

LABELS_PROMPT = """
- effect_label_id: for effect claims, the id of the label below that states the claim's effect
  (#Drug1 = precipitant, #Drug2 = victim; its category must equal effect_category), or null if no
  label states it exactly. Labels (id | category | template):
{labels}"""

# Appended on the second attempt only (see `decompose`): the previous answer could not be parsed.
RETRY_NOTE = """

Your previous answer could not be parsed. Return ONE valid JSON object and nothing else: no prose,
no code fences, no trailing comma. Use only the allowed claim_type and effect_category values."""


def decomposition_schema(categories: Sequence[str], label_ids: Sequence[int] = ()) -> dict:
    claim = {
        "type": "object",
        "required": ["text", "claim_type", "polarity"],
        "properties": {
            "text": {"type": "string"},
            "precipitant": {"type": ["string", "null"]},
            "victim": {"type": ["string", "null"]},
            "claim_type": {"enum": list(ClaimType.__args__)},
            "effect_category": {"enum": [*categories, None]},
            "effect_label_id": {"enum": [*map(int, label_ids), None]},
            "polarity": {"enum": ["affirmed", "negated"]},
        },
    }
    return {"type": "object", "required": ["claims"], "properties": {"claims": {"type": "array", "items": claim}}}


def _parse(content: str, categories: Sequence[str], label_cat: Dict[int, str]) -> RawDecomposition:
    raw = RawDecomposition.model_validate(json.loads(content))
    for c in raw.claims:
        if c.effect_category is not None and c.effect_category not in categories:
            raise ValueError(f"effect_category outside the allowed list: {c.effect_category}")
        if c.effect_label_id is not None and label_cat.get(c.effect_label_id) != c.effect_category:
            c.effect_label_id = None  # unknown id or another category: keep the category-level claim only
    return raw


_RANK = {"resolved": 0, "needs_confirmation": 1, "ambiguous": 2, "unrecognised": 3}


def resolve_name(normaliser: Normaliser, name: str):
    """Exact lookup; for "Brand (generic)" names the LLM writes, the parts must resolve to one drug."""
    m = normaliser.resolve(name)
    if m.status == "resolved" or "(" not in name:
        return m
    parts = [p.strip() for p in re.split(r"[()]", name) if p.strip()]
    hits = [normaliser.resolve(p) for p in parts]
    ids = {h.drug_id for h in hits if h.status == "resolved"}
    if len(ids) == 1 and all(h.status in ("resolved", "unrecognised") for h in hits):
        return next(h for h in hits if h.status == "resolved")
    return m


def decompose(answer: str, llm: LLMClient, normaliser: Normaliser, categories: Sequence[str],
              labels: Optional[pd.DataFrame] = None) -> Decomposition:
    """LLM -> validated claims with resolved drug ids. One retry on invalid output, then degrade.

    `labels` (configs/effect_categories.csv) adds the 86 templates so the LLM can name effect_label_id.
    """
    system = SYSTEM_PROMPT.format(categories=", ".join(categories))
    label_cat: Dict[int, str] = {}
    if labels is not None:
        label_cat = {int(r.label): r.effect_category for r in labels.itertuples()}
        system += LABELS_PROMPT.format(labels="\n".join(
            f"{int(r.label)} | {r.effect_category} | {r.template_text}" for r in labels.itertuples()))
    schema = decomposition_schema(categories, sorted(label_cat))
    raw = None
    for attempt in range(2):
        # The retry appends a corrective note, so it is a genuine second attempt: at temperature 0 the
        # same prompt returns the same answer, and a cached bad answer would otherwise just be replayed.
        prompt = system if attempt == 0 else system + RETRY_NOTE
        try:
            raw = _parse(llm.complete(prompt, answer, json_schema=schema), categories, label_cat)
            break
        except LLMOutputError:  # answered but unusable (not JSON): retry, do not call the service down
            continue
        except LLMError:  # transport or config failure: the service really is unavailable
            return Decomposition(claims=[], error="llm_unavailable")
        except (json.JSONDecodeError, ValidationError, ValueError):
            continue
    if raw is None:
        return Decomposition(claims=[], error="invalid_llm_output")

    claims = []
    for i, rc in enumerate(raw.claims, 1):
        ids, statuses = [], []
        for name in (rc.precipitant, rc.victim):
            if not name:
                ids.append(None)
                statuses.append("ambiguous")
                continue
            m = resolve_name(normaliser, name)
            ids.append(m.drug_id)
            statuses.append(m.status)
        claims.append(Claim(
            id=f"c{i}", text=rc.text, precipitant_id=ids[0], victim_id=ids[1],
            precipitant_name=rc.precipitant or "", victim_name=rc.victim or "",
            drug_status=max(statuses, key=_RANK.get), claim_type=rc.claim_type,
            # kept for interaction_present too: the verdict guard re-types mechanism claims (DECISIONS #41)
            effect_category=rc.effect_category if rc.claim_type in ("effect", "severity", "interaction_present") else None,
            effect_label_id=rc.effect_label_id if rc.claim_type in ("effect", "interaction_present") else None,
            polarity=rc.polarity,
        ))
    return Decomposition(claims=claims)
