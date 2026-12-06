"""A4-lite saliency and rendering tests (offline, tiny random-init checkpoint)."""

import numpy as np
import pytest
import torch

from src.data.featurisation import smiles_to_data
from src.interfaces.predictor import GNNPredictor
from src.interpret.render import saliency_svg
from src.interpret.saliency import atom_saliency, randomized_copy, saliency_rank_correlation
from tests.unit.test_predictor import APIXABAN, IBUPROFEN, make_checkpoint


@pytest.fixture(scope="module")
def predictor(tmp_path_factory):
    return GNNPredictor(make_checkpoint(tmp_path_factory.mktemp("sal") / "tiny"))


def test_saliency_shapes_and_target(predictor):
    sa, sb, c, p = atom_saliency(predictor, IBUPROFEN, APIXABAN)
    assert len(sa) == smiles_to_data(IBUPROFEN).num_nodes
    assert len(sb) == smiles_to_data(APIXABAN).num_nodes
    assert np.isfinite(sa).all() and np.isfinite(sb).all() and np.abs(sa).sum() > 0
    probs = predictor.proba_both_orders(IBUPROFEN, APIXABAN)[0]
    assert c == int(probs.argmax()) and p == pytest.approx(probs[c], abs=1e-5)
    # Explicit class and the reverse order: drug roles swap, atom arrays keep per-drug lengths.
    sa2, sb2, c2, _ = atom_saliency(predictor, IBUPROFEN, APIXABAN, a_is_drug1=False, target_class=3)
    assert c2 == 3 and len(sa2) == len(sa) and len(sb2) == len(sb)


def test_randomized_copy_changes_weights_not_original(predictor):
    before = [t.clone() for t in predictor.model.state_dict().values()]
    rnd = randomized_copy(predictor, seed=123)
    after = list(predictor.model.state_dict().values())
    assert all(torch.equal(a, b) for a, b in zip(before, after))
    changed = [not torch.equal(a, b) for a, b in zip(after, rnd.model.state_dict().values())
               if a.is_floating_point() and a.numel() > 1]
    assert any(changed)


def test_rank_correlation_bounds():
    a = np.array([0.1, 0.5, 0.2, 0.9])
    assert saliency_rank_correlation(a, a) == pytest.approx(1.0)
    assert saliency_rank_correlation(a, -a) == pytest.approx(-1.0)


def test_render_svg(predictor):
    canon = smiles_to_data(IBUPROFEN).smiles
    sa, _, _, _ = atom_saliency(predictor, IBUPROFEN, APIXABAN)
    svg = saliency_svg(canon, sa)
    assert svg.lstrip().startswith("<?xml") and "</svg>" in svg
    with pytest.raises(ValueError):
        saliency_svg(canon, sa[:-1])
