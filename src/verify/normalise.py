"""Drug-mention normalisation (FR-B1): free text / names -> DrugBank ids via exact + fuzzy match."""

import re
from dataclasses import dataclass, field
from typing import Dict, Iterable, List, Literal, Optional, Set

import pandas as pd
from rapidfuzz import fuzz, process

Status = Literal["resolved", "ambiguous", "unrecognised"]

# Digits are already rejected by _ALLOWED (CAS/UNII/ChEMBL ids); these catch letter-only prefixes.
_REGISTRY = re.compile(r"^(UNII|EINECS|CAS|HSDB|BRN|NSC|CHEMBL|SCHEMBL|ZINC)\b|^[A-Z]{14}-[A-Z]{10}-[A-Z]$")  # last: InChIKey
_ALLOWED = re.compile(r"^[A-Za-z][A-Za-z' \-]*[A-Za-z]$")
_SALT = re.compile(
    r"\b(hydrochloride|hcl|sodium|potassium|hydrate|anhydrous|usp|inn|ban|jan|usan|salt)\b",
    re.IGNORECASE,
)
_CHEM_WORD = re.compile(r"(yl|oxy|ate|ide)$", re.IGNORECASE)  # only checked in multi-word names
_STOP = {"and", "with", "the", "can", "take", "for", "are", "not", "may", "drug", "drugs", "tablet",
         "tablets", "mg", "together", "should", "does", "interaction", "interact", "combined"}


def looks_like_drug_name(s: str, max_len: int = 40) -> bool:
    """Keep plain names (letters, spaces, hyphens, apostrophes); drop registry ids and chemistry."""
    s = s.strip()
    if not s or len(s) > max_len or _REGISTRY.search(s) or not _ALLOWED.match(s):
        return False
    words = s.split()
    if len(words) > 3 or _SALT.search(s):
        return False
    return len(words) == 1 or not any(_CHEM_WORD.search(w) for w in words)


def clean_synonyms(raw: Iterable[str], exclude: Iterable[str] = (), max_n: int = 15) -> List[str]:
    """Drug-like synonyms, de-duplicated case-insensitively, original order, at most max_n."""
    seen = {e.casefold() for e in exclude}
    out: List[str] = []
    for s in raw:
        s = s.strip()
        if looks_like_drug_name(s) and s.casefold() not in seen:
            seen.add(s.casefold())
            out.append(s)
            if len(out) == max_n:
                break
    return out


@dataclass
class Mention:
    text: str
    status: Status
    drug_id: Optional[str] = None
    candidates: List[str] = field(default_factory=list)
    score: float = 0.0
    start: int = -1
    end: int = -1


class Normaliser:
    """Maps names (canonical, synonyms, brands) to DrugBank ids.

    A key shared by several drugs, or fuzzy candidates of different drugs within `margin` of the
    best score, gives an ambiguous result with candidates for the user to confirm.
    """

    def __init__(self, names: pd.DataFrame, threshold: float = 88.0, margin: float = 2.0,
                 min_fuzzy_len: int = 5):
        self.threshold, self.margin, self.min_fuzzy_len = threshold, margin, min_fuzzy_len
        self.index: Dict[str, Set[str]] = {}
        self.canonical: Dict[str, str] = {}
        for r in names.itertuples(index=False):
            self.canonical[r.drugbank_id] = r.canonical_name
            for n in [r.canonical_name, *_as_list(r.synonyms), *_as_list(r.brand_names)]:
                if isinstance(n, str) and n.strip():
                    self.index.setdefault(n.strip().casefold(), set()).add(r.drugbank_id)
        self._keys = list(self.index)
        self._max_words = max(len(k.split()) for k in self._keys) if self._keys else 1

    def resolve(self, name: str) -> Mention:
        key = name.strip().casefold()
        if key in self.index:
            ids = sorted(self.index[key])
            if len(ids) == 1:
                return Mention(name, "resolved", ids[0], ids, 100.0)
            return Mention(name, "ambiguous", None, ids, 100.0)
        if len(key) >= self.min_fuzzy_len:
            hits = process.extract(key, self._keys, scorer=fuzz.ratio, limit=10,
                                   score_cutoff=self.threshold)
            if hits:
                best = hits[0][1]
                ids = sorted({d for k, s, _ in hits if s >= best - self.margin for d in self.index[k]})
                if len(ids) == 1:
                    return Mention(name, "resolved", ids[0], ids, float(best))
                return Mention(name, "ambiguous", None, ids, float(best))
        return Mention(name, "unrecognised")

    def find_mentions(self, text: str) -> List[Mention]:
        """Greedy longest-first scan of word n-grams; returns resolved and ambiguous mentions."""
        words = [(m.group(), m.start(), m.end()) for m in re.finditer(r"[A-Za-z][A-Za-z'\-]*", text)]
        out: List[Mention] = []
        i = 0
        while i < len(words):
            found = None
            for n in range(min(self._max_words, len(words) - i), 0, -1):
                span = words[i:i + n]
                phrase = text[span[0][1]:span[-1][2]]
                if n == 1 and (phrase.casefold() in _STOP or len(phrase) < 3):
                    continue
                m = self.resolve(phrase)
                if m.status != "unrecognised":
                    m.start, m.end = span[0][1], span[-1][2]
                    found = (m, n)
                    break
            if found:
                out.append(found[0])
                i += found[1]
            else:
                i += 1
        return out


def _as_list(v) -> list:
    if v is None or (isinstance(v, float) and pd.isna(v)):
        return []
    return list(v)
