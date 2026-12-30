"""Evidence channels for the verdict engine (FR-B4, FR-B5 exact lookup).

Records come from the TDC DrugBank DDI pair table (+ the multilabel table); their text is the label
template filled with canonical names (the Kaggle export has no interaction descriptions, see
DECISIONS #28). GNN evidence comes from a Predictor, always for both orders.
"""

from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple, Union

import pandas as pd

from src.interfaces.predictor import Predictor, fill_template
from src.utils.config import load_config

# Anchored at the repository root, never the working directory: the app and the scripts must load the
# same configs and checkpoints whatever directory they are started from.
ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = ROOT / "configs" / "verify.yaml"
CATEGORIES_CSV = ROOT / "configs" / "effect_categories.csv"
IMPLICATIONS_CSV = ROOT / "configs" / "effect_implications.csv"
CHECKPOINT_ROOT = ROOT / "checkpoints"
DATA_DIR = ROOT / "data"


@dataclass(frozen=True)
class Record:
    precipitant_id: str  # #Drug1 of the stored record
    victim_id: str  # #Drug2 of the stored record
    label: int
    effect_category: str
    symmetric: bool
    text: str
    source_id: str
    opposite_category: Optional[str] = None  # same quantity, other direction (configs/effect_categories.csv)
    precise: bool = True  # false: supports only a claim naming the same label (effect_label_id)


def load_categories(path: Union[str, Path] = CATEGORIES_CSV) -> pd.DataFrame:
    """label, effect_category, direction, opposite_category, precise, template_text (one row per label 0..85)."""
    return pd.read_csv(path).set_index("label", drop=False).sort_index()


@dataclass(frozen=True)
class Implication:
    recorded_category: str
    claim_category: str
    order: str  # "same": record must be precipitant -> victim; "either": any order (pair-level claim)


def load_implications(path: Union[str, Path] = IMPLICATIONS_CSV) -> List[Implication]:
    df = pd.read_csv(path)
    assert set(df["order"]) <= {"same", "either"}, f"bad order in {path}"
    return [Implication(r.recorded_category, r.claim_category, r.order) for r in df.itertuples(index=False)]


class RecordStore:
    """Directed exact lookup of (precipitant, victim); records of `exclude_drugs` are hidden."""

    def __init__(
        self,
        pairs: pd.DataFrame,
        categories: pd.DataFrame,
        names: Dict[str, str],
        multilabel: Optional[pd.DataFrame] = None,
        exclude_drugs: Iterable[str] = (),
        listed: Optional[pd.DataFrame] = None,
    ):
        self.categories, self.names = categories, names
        self.exclude = set(exclude_drugs)
        # DrugBank id-list tier: unordered pairs listed as interacting, no effect text (DECISIONS #35)
        self._listed = set() if listed is None else {frozenset(p) for p in zip(listed["drug_a"], listed["drug_b"])}
        self._index: Dict[Tuple[str, str], List[Tuple[int, str]]] = {}
        for df, tag in ((pairs, "TDC-DDI"), (multilabel, "TDC-multilabel")):
            if df is None or df.empty:
                continue
            for d1, d2, lbl in zip(df["drug1_id"], df["drug2_id"], df["label"]):
                self._index.setdefault((d1, d2), []).append((int(lbl), tag))

    @classmethod
    def from_data(cls, data_dir: Union[str, Path] = DATA_DIR, categories_path: Union[str, Path] = CATEGORIES_CSV,
                  exclude_drugs: Iterable[str] = ()) -> "RecordStore":
        d = Path(data_dir) / "processed"
        pairs = pd.read_parquet(d / "pairs.parquet", columns=["drug1_id", "drug2_id", "label"])
        ml = pd.read_csv(d / "multilabel_pairs.csv")
        ml["label"] = ml["original_label"] - 1  # multilabel table stores 1-based TDC labels
        names = pd.read_parquet(d / "drug_names.parquet", columns=["drugbank_id", "canonical_name"])
        listed = pd.read_parquet(d / "db_listed_pairs.parquet") if (d / "db_listed_pairs.parquet").is_file() else None
        return cls(pairs, load_categories(categories_path), dict(zip(names.drugbank_id, names.canonical_name)),
                   ml, exclude_drugs, listed)

    def name(self, drug_id: str) -> str:
        return self.names.get(drug_id, drug_id)

    def lookup(self, precipitant: str, victim: str) -> List[Record]:
        """Records stored with `precipitant` as #Drug1 and `victim` as #Drug2."""
        if precipitant in self.exclude or victim in self.exclude:
            return []
        out = []
        for lbl, tag in self._index.get((precipitant, victim), []):
            row = self.categories.loc[lbl]
            out.append(Record(
                precipitant, victim, lbl, row.effect_category, row.direction == "symmetric",
                fill_template(row.template_text, self.name(precipitant), self.name(victim)),
                f"{tag}:{precipitant}>{victim}:{lbl}",
                row.opposite_category if isinstance(row.opposite_category, str) else None,
                bool(row.precise) if "precise" in row.index else True,
            ))
        return out

    def listed(self, a: str, b: str) -> bool:
        """DrugBank lists an interaction between a and b (either order); hidden for excluded drugs."""
        return a not in self.exclude and b not in self.exclude and frozenset((a, b)) in self._listed

    def records_for_pair(self, precipitant: str, victim: str) -> Tuple[List[Record], List[Record]]:
        """(forward = precipitant as #Drug1, reverse = victim as #Drug1)."""
        return self.lookup(precipitant, victim), self.lookup(victim, precipitant)


@dataclass
class GNNOrder:
    probs: Dict[int, float]  # label -> calibrated probability (all classes)
    category_probs: Dict[str, float]
    confidence: float  # top probability
    top: List[Tuple[int, float, str]]  # (label, prob, filled template) top 3


@dataclass
class GNNEvidence:
    forward: GNNOrder  # claim precipitant as #Drug1
    reverse: GNNOrder  # claim victim as #Drug1
    model_name: str
    model_version: str
    source_id: str = field(default="")


class GNNEvidenceSource:
    """Turns Predictor output for both orders into per-category probabilities (sum over labels)."""

    def __init__(self, predictor: Predictor, smiles: Dict[str, str], categories: pd.DataFrame,
                 names: Dict[str, str]):
        self.predictor, self.smiles, self.categories, self.names = predictor, smiles, categories, names
        self._cache: Dict[Tuple[str, str], Optional[GNNEvidence]] = {}

    def get(self, precipitant: str, victim: str) -> Optional[GNNEvidence]:
        key = (precipitant, victim)
        if key not in self._cache:
            self._cache[key] = self._compute(precipitant, victim)
        return self._cache[key]

    def _compute(self, p: str, v: str) -> Optional[GNNEvidence]:
        if p not in self.smiles or v not in self.smiles:
            return None
        try:
            pred = self.predictor.predict_pair(self.smiles[p], self.smiles[v], top_k=len(self.categories))
        except ValueError:  # InvalidSmilesError
            return None
        np_, nv = self.names.get(p, p), self.names.get(v, v)
        orders = []
        for rows, d1, d2 in ((pred.a_as_drug1, np_, nv), (pred.b_as_drug1, nv, np_)):
            probs = {r.label_id: r.probability for r in rows}
            cat = {}
            for lbl, pr in probs.items():
                c = self.categories.at[lbl, "effect_category"]
                cat[c] = cat.get(c, 0.0) + pr
            top = [(r.label_id, r.probability, fill_template(self.categories.at[r.label_id, "template_text"], d1, d2))
                   for r in rows[:3]]
            orders.append(GNNOrder(probs, cat, max(probs.values()), top))
        return GNNEvidence(orders[0], orders[1], pred.model_name, pred.model_version,
                           f"GNN:{pred.model_name}:{pred.model_version}:{p}|{v}")


def load_verify_config(path: Union[str, Path] = DEFAULT_CONFIG) -> dict:
    return load_config(path)


def load_predictor(mode: Optional[str] = None, config_path: Union[str, Path] = DEFAULT_CONFIG,
                   checkpoint_root: Union[str, Path] = CHECKPOINT_ROOT) -> Predictor:
    """'demo' for the app, 'eval' for any evaluation (the demo model saw every benchmark pair)."""
    from src.interfaces.predictor import GNNPredictor

    mode = mode or load_verify_config(config_path)["predictor"]
    if mode not in ("demo", "eval"):
        raise ValueError(f"predictor must be 'demo' or 'eval', got {mode!r}")
    ckpt = Path(checkpoint_root) / f"gnn_siamese_{mode}"
    if not (ckpt / "config.json").is_file():
        raise FileNotFoundError(
            f"No {mode} checkpoint at {ckpt}. Checkpoints are git-ignored; train it with "
            f"`python scripts/train_final.py --mode {mode}` (see docs/DECISIONS.md #28 for the "
            f"demo/eval split: the demo model saw every benchmark pair and must never be evaluated)."
        )
    return GNNPredictor(ckpt)
