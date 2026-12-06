"""A4-lite saliency sanity check on the real eval checkpoint (skipped when it is absent)."""

from pathlib import Path

import pandas as pd
import pytest

from src.interfaces.predictor import GNNPredictor
from src.interpret.saliency import atom_saliency, randomized_copy, saliency_rank_correlation

pytestmark = pytest.mark.slow
CKPT = Path("checkpoints/gnn_siamese_eval")
FIXTURES = Path(__file__).resolve().parents[1] / "fixtures"


@pytest.mark.skipif(not (CKPT / "model.pt").is_file(), reason="real eval checkpoint not present")
def test_saliency_changes_under_weight_randomisation():
    smiles = pd.read_csv(FIXTURES / "drugs.csv").set_index("drug_id")["smiles"]
    pair = pd.read_csv(FIXTURES / "pairs.csv").iloc[0]
    a, b = smiles[pair.Drug1_ID], smiles[pair.Drug2_ID]
    pred = GNNPredictor(CKPT)
    sa, sb, c, _ = atom_saliency(pred, a, b)
    rnd = randomized_copy(pred, seed=0)
    ra, rb, _, _ = atom_saliency(rnd, a, b, target_class=c)
    rho = saliency_rank_correlation(list(sa) + list(sb), list(ra) + list(rb))
    print(f"spearman trained vs randomised = {rho:.3f}")
    assert rho < 0.5
