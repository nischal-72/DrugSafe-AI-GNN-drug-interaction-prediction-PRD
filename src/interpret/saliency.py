"""Gradient x input atom saliency for a frozen pair predictor (FR-A11 second method, A4-lite)."""

import copy
from typing import Optional, Tuple

import numpy as np
import torch
from scipy.stats import spearmanr
from torch_geometric.data import Batch

from src.data.featurisation import smiles_to_data
from src.interfaces.predictor import GNNPredictor
from src.train.freeze import ABSENT_LOGIT


def atom_saliency(
    predictor: GNNPredictor,
    smiles_a: str,
    smiles_b: str,
    a_is_drug1: bool = True,
    target_class: Optional[int] = None,
) -> Tuple[np.ndarray, np.ndarray, int, float]:
    """Per-atom sum(grad * x) of the calibrated probability of `target_class` (default: argmax).

    Returns (saliency_a, saliency_b, class, probability); atom order follows the canonical SMILES
    that `smiles_to_data` stores in `Data.smiles` (use that SMILES when rendering).
    """
    model = predictor.model
    model.eval()
    ga, gb = smiles_to_data(smiles_a), smiles_to_data(smiles_b)
    batch = Batch.from_data_list([ga, gb]).to(predictor.device)
    x = batch.x.clone().requires_grad_(True)
    batch.x = x
    i1, i2 = ([0], [1]) if a_is_drug1 else ([1], [0])
    logits = model.forward_pairs(batch, torch.tensor(i1), torch.tensor(i2))[0]
    if predictor.absent:
        mask = torch.zeros_like(logits, dtype=torch.bool)
        mask[predictor.absent] = True
        logits = logits.masked_fill(mask, ABSENT_LOGIT)
    probs = torch.softmax(logits / predictor.temperature, dim=-1)
    c = int(probs.argmax()) if target_class is None else int(target_class)
    probs[c].backward()
    s = (x.grad * x).sum(dim=-1).detach().cpu().numpy()
    return s[: ga.num_nodes], s[ga.num_nodes :], c, float(probs[c].detach())


def randomized_copy(predictor: GNNPredictor, seed: int = 0) -> GNNPredictor:
    """Copy of the predictor with every layer re-initialised (model-randomisation sanity check)."""
    rnd = copy.deepcopy(predictor)
    torch.manual_seed(seed)
    for m in rnd.model.modules():
        if m is not rnd.model and hasattr(m, "reset_parameters"):
            m.reset_parameters()
    rnd.model.eval()
    return rnd


def saliency_rank_correlation(a: np.ndarray, b: np.ndarray) -> float:
    """Spearman rank correlation of two per-atom saliency vectors."""
    return float(spearmanr(a, b).statistic)
