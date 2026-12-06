"""RDKit SVG heat-maps of per-atom saliency (A4-lite)."""

from typing import Sequence

import numpy as np
from rdkit import Chem
from rdkit.Chem.Draw import rdMolDraw2D


def saliency_svg(canonical_smiles: str, weights: Sequence[float], size: tuple = (400, 320)) -> str:
    """Atom-highlight heat-map: red = raises the class probability, blue = lowers it.

    `weights` must follow the atom order of `canonical_smiles` (Data.smiles). Colour intensity is
    |w| / max|w| within the molecule, so maps are comparable within a drug, not across drugs.
    """
    mol = Chem.MolFromSmiles(canonical_smiles)
    w = np.asarray(weights, dtype=float)
    if mol is None or mol.GetNumAtoms() != len(w):
        raise ValueError("weights do not match the atoms of the canonical SMILES")
    scale = np.abs(w).max() or 1.0
    colors = {}
    for i, v in enumerate(w / scale):
        a = float(abs(v))
        colors[i] = (1.0, 1.0 - a, 1.0 - a) if v >= 0 else (1.0 - a, 1.0 - a, 1.0)
    drawer = rdMolDraw2D.MolDraw2DSVG(*size)
    drawer.drawOptions().addAtomIndices = False
    rdMolDraw2D.PrepareAndDrawMolecule(
        drawer, mol, highlightAtoms=list(colors), highlightAtomColors=colors, highlightBonds=[]
    )
    drawer.FinishDrawing()
    return drawer.GetDrawingText()
