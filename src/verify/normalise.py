"""Drug-mention normalisation (FR-B1): free text / names -> DrugBank ids via exact + fuzzy match."""

import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Iterable, List, Literal, Optional, Set, Tuple, Union

import pandas as pd
from rapidfuzz import fuzz, process

Status = Literal["resolved", "needs_confirmation", "ambiguous", "unrecognised"]

# Digits are already rejected by _ALLOWED (CAS/UNII/ChEMBL ids); these catch letter-only prefixes.
_REGISTRY = re.compile(r"^(UNII|EINECS|CAS|HSDB|BRN|NSC|CHEMBL|SCHEMBL|ZINC)\b|^[A-Z]{14}-[A-Z]{10}-[A-Z]$")  # last: InChIKey
_ALLOWED = re.compile(r"^[A-Za-z][A-Za-z' \-]*[A-Za-z]$")
_SALT = re.compile(
    r"\b(hydrochloride|hcl|sodium|potassium|hydrate|anhydrous|usp|inn|ban|jan|usan|salt)\b",
    re.IGNORECASE,
)
_CHEM_WORD = re.compile(r"(yl|oxy|ate|ide)$", re.IGNORECASE)  # only checked in multi-word names
STOPLIST_PATH = Path(__file__).resolve().parents[2] / "configs" / "name_stoplist.txt"
MIN_ALIAS_LEN = 5  # synonyms and brands shorter than this are never matched (DECISIONS #46)


def load_stoplist(path: Union[str, Path] = STOPLIST_PATH) -> Set[str]:
    lines = Path(path).read_text(encoding="utf-8").splitlines()
    return {w.strip().casefold() for w in lines if w.strip() and not w.lstrip().startswith("#")}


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

    Only exact (case-insensitive) names resolve. A key shared by several drugs is `ambiguous`, unless it
    is the canonical name of exactly one of them (then it resolves to that drug). A fuzzy hit is never
    accepted automatically: it is `needs_confirmation` with every candidate within `margin` of the best
    score (look-alike names such as hydroxyzine/hydralazine differ in one or two letters).
    Stoplist words are never names (not indexed, never fuzzy-matched); synonyms and brands need at least
    `min_alias_len` characters. Dropped entries are kept in `removed` as (kind, name, drug id, reason).
    """

    def __init__(self, names: pd.DataFrame, threshold: float = 88.0, margin: float = 2.0,
                 min_fuzzy_len: int = 5, stoplist: Optional[Iterable[str]] = None,
                 min_alias_len: int = MIN_ALIAS_LEN):
        self.threshold, self.margin, self.min_fuzzy_len = threshold, margin, min_fuzzy_len
        self.stop = load_stoplist() if stoplist is None else {w.casefold() for w in stoplist}
        self.index: Dict[str, Set[str]] = {}
        self.canonical_index: Dict[str, Set[str]] = {}
        self.canonical: Dict[str, str] = {}
        self.removed: List[Tuple[str, str, str, str]] = []
        for r in names.itertuples(index=False):
            self.canonical[r.drugbank_id] = r.canonical_name
            entries = [("canonical", r.canonical_name)] + [("synonym", n) for n in _as_list(r.synonyms)] +                       [("brand", n) for n in _as_list(r.brand_names)]
            for kind, n in entries:
                if not isinstance(n, str) or not n.strip():
                    continue
                key = n.strip().casefold()
                if key in self.stop:
                    self.removed.append((kind, n, r.drugbank_id, "stoplist"))
                    continue
                if kind != "canonical" and len(key) < min_alias_len:
                    self.removed.append((kind, n, r.drugbank_id, "short"))
                    continue
                self.index.setdefault(key, set()).add(r.drugbank_id)
                if kind == "canonical":
                    self.canonical_index.setdefault(key, set()).add(r.drugbank_id)
        self._keys = list(self.index)
        self._max_words = max(len(k.split()) for k in self._keys) if self._keys else 1

    def resolve(self, name: str) -> Mention:
        key = name.strip().casefold()
        if key in self.stop:
            return Mention(name, "unrecognised")
        if key in self.index:
            ids = sorted(self.index[key])
            if len(ids) == 1:
                return Mention(name, "resolved", ids[0], ids, 100.0)
            canon = self.canonical_index.get(key, set())
            if len(canon) == 1:  # e.g. diphenhydramine, also a synonym of the salt dimenhydrinate
                return Mention(name, "resolved", next(iter(canon)), ids, 100.0)
            return Mention(name, "ambiguous", None, ids, 100.0)
        if len(key) >= self.min_fuzzy_len:
            hits = process.extract(key, self._keys, scorer=fuzz.ratio, limit=10,
                                   score_cutoff=self.threshold)
            if hits:
                best = hits[0][1]
                ids = sorted({d for k, s, _ in hits if s >= best - self.margin for d in self.index[k]})
                return Mention(name, "needs_confirmation", None, ids, float(best))
        return Mention(name, "unrecognised")

    def find_mentions(self, text: str) -> List[Mention]:
        """Greedy scan of word n-grams; returns every mention that is not unrecognised.

        At each position an exact name (longest first) wins over any fuzzy hit; fuzzy matching only tries
        spans without punctuation inside and without a stopword at either end (e.g. not "bupropion, is").
        """
        words = [(m.group(), m.start(), m.end()) for m in re.finditer(r"[A-Za-z][A-Za-z'\-]*", text)]
        out: List[Mention] = []
        i = 0
        while i < len(words):
            spans = []
            for n in range(min(self._max_words, len(words) - i), 0, -1):
                span = words[i:i + n]
                phrase = text[span[0][1]:span[-1][2]]
                if n == 1 and (phrase.casefold() in self.stop or len(phrase) < 3):
                    continue
                spans.append((n, span, phrase))
            found = None
            for n, span, phrase in spans:  # exact pass
                if phrase.strip().casefold() in self.index:
                    found = (self.resolve(phrase), span, n)
                    break
            if found is None:
                for n, span, phrase in spans:  # fuzzy pass
                    clean = all(text[a[2]:b[1]].isspace() for a, b in zip(span, span[1:]))
                    if n > 1 and (not clean or span[0][0].casefold() in self.stop or
                                  span[-1][0].casefold() in self.stop):
                        continue
                    m = self.resolve(phrase)
                    if m.status != "unrecognised":
                        found = (m, span, n)
                        break
            if found:
                m, span, n = found
                m.start, m.end = span[0][1], span[-1][2]
                out.append(m)
                i += n
            else:
                i += 1
        return out


def _as_list(v) -> list:
    if v is None or (isinstance(v, float) and pd.isna(v)):
        return []
    return list(v)
