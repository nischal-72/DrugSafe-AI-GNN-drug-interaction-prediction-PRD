"""Claim schema and LLM claim decomposer (FR-B3)."""

import json
from typing import List, Literal, Optional, Sequence

from pydantic import BaseModel, ValidationError

from src.interfaces.llm import LLMClient, LLMError
from src.verify.normalise import Normaliser

ClaimType = Literal["interaction_present", "interaction_absent", "effect", "severity", "advice", "other"]
Polarity = Literal["affirmed", "negated"]
DrugStatus = Literal["resolved", "ambiguous", "unrecognised"]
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
    polarity: Polarity = "affirmed"


class RawClaim(BaseModel):
    """What the LLM must return per claim (names, not ids)."""

    text: str
    precipitant: Optional[str] = None
    victim: Optional[str] = None
    claim_type: ClaimType
    effect_category: Optional[str] = None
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
- claim_type: interaction_present (the drugs interact), interaction_absent (the drugs do not
  interact / no interaction), effect (a specific pharmacological effect), severity (how serious),
  advice (dosing, timing, monitoring, what to do), other (anything else, e.g. lifestyle).
- effect_category: required for effect claims, one of: {categories}; null otherwise.
- polarity: "negated" if the claim denies the relation (e.g. "does not increase"), else "affirmed".
Return {{"claims": [{{"text": ..., "precipitant": ..., "victim": ..., "claim_type": ...,
"effect_category": ..., "polarity": ...}}]}}."""


def decomposition_schema(categories: Sequence[str]) -> dict:
    claim = {
        "type": "object",
        "required": ["text", "claim_type", "polarity"],
        "properties": {
            "text": {"type": "string"},
            "precipitant": {"type": ["string", "null"]},
            "victim": {"type": ["string", "null"]},
            "claim_type": {"enum": list(ClaimType.__args__)},
            "effect_category": {"enum": [*categories, None]},
            "polarity": {"enum": ["affirmed", "negated"]},
        },
    }
    return {"type": "object", "required": ["claims"], "properties": {"claims": {"type": "array", "items": claim}}}


def _parse(content: str, categories: Sequence[str]) -> RawDecomposition:
    raw = RawDecomposition.model_validate(json.loads(content))
    for c in raw.claims:
        if c.effect_category is not None and c.effect_category not in categories:
            raise ValueError(f"effect_category outside the allowed list: {c.effect_category}")
    return raw


_RANK = {"resolved": 0, "ambiguous": 1, "unrecognised": 2}


def decompose(answer: str, llm: LLMClient, normaliser: Normaliser, categories: Sequence[str]) -> Decomposition:
    """LLM -> validated claims with resolved drug ids. One retry on invalid output, then degrade."""
    system = SYSTEM_PROMPT.format(categories=", ".join(categories))
    schema = decomposition_schema(categories)
    raw = None
    for _ in range(2):
        try:
            raw = _parse(llm.complete(system, answer, json_schema=schema), categories)
            break
        except LLMError:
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
            m = normaliser.resolve(name)
            ids.append(m.drug_id)
            statuses.append(m.status)
        claims.append(Claim(
            id=f"c{i}", text=rc.text, precipitant_id=ids[0], victim_id=ids[1],
            precipitant_name=rc.precipitant or "", victim_name=rc.victim or "",
            drug_status=max(statuses, key=_RANK.get), claim_type=rc.claim_type,
            effect_category=rc.effect_category if rc.claim_type in ("effect", "severity") else None,
            polarity=rc.polarity,
        ))
    return Decomposition(claims=claims)
