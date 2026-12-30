"""Frozen inference interface (FR-A12, Milestone A4-lite).

The rest of DrugSafe (Phase B verifier, Phase C app) talks to the GNN only through `Predictor`.
"""

import hashlib
from pathlib import Path
from typing import List, Protocol, Union

import numpy as np
import pandas as pd
import torch
from pydantic import BaseModel
from torch_geometric.data import Batch

from src.data.featurisation import InvalidSmilesError, smiles_to_data
from src.train.freeze import ABSENT_LOGIT, load_frozen

__all__ = [
    "InvalidSmilesError",
    "UnknownDrugError",
    "LabelProb",
    "PairPrediction",
    "Predictor",
    "StubPredictor",
    "GNNPredictor",
    "fill_template",
]


# Repo-anchored, so a predictor built from any working directory finds the drug table.
DRUGS_PARQUET = Path(__file__).resolve().parents[2] / "data" / "processed" / "drugs.parquet"


class UnknownDrugError(KeyError):
    """Raised when a DrugBank id is not in the drug table."""


class LabelProb(BaseModel):
    label_id: int  # reindexed class 0..85
    template_text: str  # still contains #Drug1 / #Drug2
    probability: float  # calibrated
    is_symmetric: bool


class PairPrediction(BaseModel):
    a_as_drug1: List[LabelProb]  # order (Drug1 = a, Drug2 = b)
    b_as_drug1: List[LabelProb]  # order (Drug1 = b, Drug2 = a)
    confidence: float  # top calibrated probability over both orders
    model_name: str
    model_version: str


class Predictor(Protocol):
    def predict_pair(self, smiles_a: str, smiles_b: str, top_k: int = 3) -> PairPrediction: ...


def fill_template(template: str, drug1: str, drug2: str) -> str:
    return template.replace("#Drug1", drug1).replace("#Drug2", drug2)


def _top_k(probs: np.ndarray, label_map: pd.DataFrame, k: int) -> List[LabelProb]:
    order = np.argsort(-probs, kind="stable")[:k]
    return [
        LabelProb(
            label_id=int(c),
            template_text=str(label_map.at[c, "template_text"]),
            probability=float(probs[c]),
            is_symmetric=bool(label_map.at[c, "is_symmetric"]),
        )
        for c in order
    ]


class StubPredictor:
    """Deterministic fake predictor for other modules' tests (no model, no RDKit)."""

    model_name, model_version, num_classes = "STUB", "stub-0", 86

    def _probs(self, d1: str, d2: str) -> np.ndarray:
        seed = int.from_bytes(hashlib.sha256(f"{d1}|{d2}".encode()).digest()[:8], "little")
        p = np.random.default_rng(seed).dirichlet(np.full(self.num_classes, 0.3))
        return p / p.sum()

    def predict_pair(self, smiles_a: str, smiles_b: str, top_k: int = 3) -> PairPrediction:
        def stub(c: int, p: float) -> LabelProb:
            return LabelProb(
                label_id=int(c),
                template_text=f"#Drug1 STUB interaction {c} with #Drug2.",
                probability=float(p),
                is_symmetric=False,
            )

        orders = []
        for d1, d2 in ((smiles_a, smiles_b), (smiles_b, smiles_a)):
            p = self._probs(d1, d2)
            orders.append([stub(c, p[c]) for c in np.argsort(-p, kind="stable")[:top_k]])
        conf = max(orders[0][0].probability, orders[1][0].probability)
        return PairPrediction(
            a_as_drug1=orders[0], b_as_drug1=orders[1], confidence=conf,
            model_name=self.model_name, model_version=self.model_version,
        )


class GNNPredictor:
    """Calibrated predictor loaded from a frozen checkpoint directory (see src/train/freeze.py)."""

    def __init__(
        self,
        checkpoint_dir: Union[str, Path],
        device: str = "cpu",
        drugs_path: Union[str, Path] = DRUGS_PARQUET,
    ):
        ckpt = Path(checkpoint_dir)
        if not (ckpt / "config.json").is_file():
            raise FileNotFoundError(
                f"No frozen checkpoint at {ckpt} (config.json is missing). Checkpoints are "
                "git-ignored; train one with `python scripts/train_final.py --mode demo|eval`."
            )
        self.device = device
        self.model, self.config = load_frozen(ckpt, device)
        self.model_name = self.config["model_name"]
        self.temperature = float(self.config["temperature"])
        self.label_map = pd.read_csv(ckpt / "label_map.csv").set_index("label", drop=False)
        train = set(self.config["train_classes"])
        self.absent = [c for c in range(self.model.num_classes) if c not in train]
        weights_hash = hashlib.sha256((ckpt / "model.pt").read_bytes()).hexdigest()[:8]
        self.model_version = f"{weights_hash}-{self.config['config_hash'][:8]}"
        self.drugs_path = Path(drugs_path)
        self._drug_smiles: dict | None = None

    @torch.no_grad()
    def logits_both_orders(self, smiles_a: str, smiles_b: str) -> torch.Tensor:
        """Temperature-scaled logits (2, C): row 0 = a as Drug1, row 1 = b as Drug1. One forward pass."""
        batch = Batch.from_data_list([smiles_to_data(smiles_a), smiles_to_data(smiles_b)]).to(self.device)
        idx1 = torch.tensor([0, 1], device=self.device)
        idx2 = torch.tensor([1, 0], device=self.device)
        logits = self.model.forward_pairs(batch, idx1, idx2)
        if self.absent:
            logits[:, self.absent] = ABSENT_LOGIT
        return logits / self.temperature

    def proba_both_orders(self, smiles_a: str, smiles_b: str) -> np.ndarray:
        """Calibrated full distribution (2, C) for both orders."""
        return torch.softmax(self.logits_both_orders(smiles_a, smiles_b).double(), dim=-1).cpu().numpy()

    def predict_pair(self, smiles_a: str, smiles_b: str, top_k: int = 3) -> PairPrediction:
        p = self.proba_both_orders(smiles_a, smiles_b)
        return PairPrediction(
            a_as_drug1=_top_k(p[0], self.label_map, top_k),
            b_as_drug1=_top_k(p[1], self.label_map, top_k),
            confidence=float(p.max()),
            model_name=self.model_name,
            model_version=self.model_version,
        )

    def smiles_for_id(self, drug_id: str) -> str:
        if self._drug_smiles is None:
            p = self.drugs_path
            df = pd.read_parquet(p) if p.suffix == ".parquet" else pd.read_csv(p)
            self._drug_smiles = dict(zip(df["drug_id"], df["smiles"]))
        if drug_id not in self._drug_smiles:
            raise UnknownDrugError(f"Unknown DrugBank id: {drug_id!r}")
        return self._drug_smiles[drug_id]

    def predict_pair_ids(self, id_a: str, id_b: str, top_k: int = 3) -> PairPrediction:
        return self.predict_pair(self.smiles_for_id(id_a), self.smiles_for_id(id_b), top_k)

