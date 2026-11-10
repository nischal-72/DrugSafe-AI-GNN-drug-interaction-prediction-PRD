"""Molecular featurisation from SMILES to PyTorch Geometric Data objects."""

from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import torch
from rdkit import Chem
from torch_geometric.data import Data


class InvalidSmilesError(ValueError):
    """Raised when a SMILES string cannot be parsed into a valid molecule."""
    pass


# Default feature specifications matching configs/featurisation.yaml
DEFAULT_FEAT_CONFIG: Dict[str, Any] = {
    "node_features": {
        "atomic_num": {
            "categories": [1, 5, 6, 7, 8, 9, 15, 16, 17, 35, 53],
            "allow_other": True,
            "dim": 12,
        },
        "degree": {
            "categories": [0, 1, 2, 3, 4, 5],
            "allow_other": True,
            "dim": 7,
        },
        "formal_charge": {
            "categories": [-2, -1, 0, 1, 2],
            "allow_other": True,
            "dim": 6,
        },
        "hybridization": {
            "categories": ["SP", "SP2", "SP3", "SP3D", "SP3D2"],
            "allow_other": True,
            "dim": 6,
        },
        "is_aromatic": {
            "categories": [False, True],
            "allow_other": False,
            "dim": 2,
        },
        "total_num_hs": {
            "categories": [0, 1, 2, 3, 4],
            "allow_other": True,
            "dim": 6,
        },
        "is_in_ring": {
            "categories": [False, True],
            "allow_other": False,
            "dim": 2,
        },
        "chirality": {
            "categories": ["CHI_UNSPECIFIED", "CHI_TETRAHEDRAL_CW", "CHI_TETRAHEDRAL_CCW"],
            "allow_other": True,
            "dim": 4,
        },
    },
    "edge_features": {
        "bond_type": {
            "categories": ["SINGLE", "DOUBLE", "TRIPLE", "AROMATIC"],
            "allow_other": True,
            "dim": 5,
        },
        "is_conjugated": {
            "categories": [False, True],
            "allow_other": False,
            "dim": 2,
        },
        "is_in_ring": {
            "categories": [False, True],
            "allow_other": False,
            "dim": 2,
        },
        "stereo": {
            "categories": ["STEREONONE", "STEREOANY", "STEREOZ", "STEREOE"],
            "allow_other": False,
            "dim": 4,
        },
    },
    "total_node_dim": 45,
    "total_edge_dim": 13,
}


def one_hot_encode(value: Any, categories: List[Any], allow_other: bool = False) -> List[float]:
    """One-hot encode a value given allowed categories.

    Args:
        value: Input value to encode.
        categories: Ordered list of recognized categories.
        allow_other: If True, appends an additional slot for unrecognized categories.

    Returns:
        List of floats of length len(categories) + (1 if allow_other else 0), summing to 1.0.
    """
    dim = len(categories) + (1 if allow_other else 0)
    encoding = [0.0] * dim

    try:
        idx = categories.index(value)
        encoding[idx] = 1.0
    except ValueError:
        if allow_other:
            encoding[-1] = 1.0
        else:
            raise ValueError(f"Value '{value}' not in allowed categories: {categories}")

    return encoding


def clean_and_canonicalize_smiles(smiles: str) -> Tuple[str, Chem.Mol]:
    """Parse SMILES, strip salts (keep largest fragment), and canonicalize.

    Args:
        smiles: Raw SMILES string.

    Returns:
        Tuple of (canonical_smiles, rdkit_mol).

    Raises:
        InvalidSmilesError: If SMILES cannot be parsed or has 0 heavy atoms.
    """
    if not isinstance(smiles, str) or not smiles.strip():
        raise InvalidSmilesError(f"Invalid SMILES string: '{smiles}'")

    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        raise InvalidSmilesError(f"RDKit failed to parse SMILES: '{smiles}'")

    # Salt stripping: keep largest fragment by heavy atom count
    frags = Chem.GetMolFrags(mol, asMols=True)
    if not frags:
        raise InvalidSmilesError(f"Molecule contains no valid fragments: '{smiles}'")

    largest_mol = max(frags, key=lambda m: m.GetNumHeavyAtoms())
    if largest_mol.GetNumHeavyAtoms() == 0:
        raise InvalidSmilesError(f"Largest fragment has 0 heavy atoms: '{smiles}'")

    # Canonicalize SMILES
    canonical_smiles = Chem.MolToSmiles(largest_mol, canonical=True, isomericSmiles=True)
    canonical_mol = Chem.MolFromSmiles(canonical_smiles)
    if canonical_mol is None:
        raise InvalidSmilesError(f"Failed to re-parse canonical SMILES: '{canonical_smiles}'")

    return canonical_smiles, canonical_mol


def atom_to_feature_blocks(atom: Chem.Atom, config: Dict[str, Any]) -> List[List[float]]:
    """Extract individual one-hot blocks for a single atom.

    Args:
        atom: RDKit Atom.
        config: Node feature configuration dictionary.

    Returns:
        List of one-hot encoded lists, each summing to 1.0.
    """
    blocks = []
    node_cfg = config.get("node_features", config)

    # 1. Atomic number
    cfg = node_cfg["atomic_num"]
    blocks.append(one_hot_encode(atom.GetAtomicNum(), cfg["categories"], cfg["allow_other"]))

    # 2. Degree
    cfg = node_cfg["degree"]
    blocks.append(one_hot_encode(atom.GetDegree(), cfg["categories"], cfg["allow_other"]))

    # 3. Formal charge
    cfg = node_cfg["formal_charge"]
    blocks.append(one_hot_encode(atom.GetFormalCharge(), cfg["categories"], cfg["allow_other"]))

    # 4. Hybridisation
    cfg = node_cfg["hybridization"]
    blocks.append(one_hot_encode(str(atom.GetHybridization()), cfg["categories"], cfg["allow_other"]))

    # 5. Aromaticity
    cfg = node_cfg["is_aromatic"]
    blocks.append(one_hot_encode(atom.GetIsAromatic(), cfg["categories"], cfg["allow_other"]))

    # 6. Hydrogen count
    cfg = node_cfg["total_num_hs"]
    blocks.append(one_hot_encode(atom.GetTotalNumHs(), cfg["categories"], cfg["allow_other"]))

    # 7. Ring membership
    cfg = node_cfg["is_in_ring"]
    blocks.append(one_hot_encode(atom.IsInRing(), cfg["categories"], cfg["allow_other"]))

    # 8. Chirality
    cfg = node_cfg["chirality"]
    blocks.append(one_hot_encode(str(atom.GetChiralTag()), cfg["categories"], cfg["allow_other"]))

    return blocks


def bond_to_feature_blocks(bond: Chem.Bond, config: Dict[str, Any]) -> List[List[float]]:
    """Extract individual one-hot blocks for a single bond.

    Args:
        bond: RDKit Bond.
        config: Edge feature configuration dictionary.

    Returns:
        List of one-hot encoded lists, each summing to 1.0.
    """
    blocks = []
    edge_cfg = config.get("edge_features", config)

    # 1. Bond type
    cfg = edge_cfg["bond_type"]
    blocks.append(one_hot_encode(str(bond.GetBondType()), cfg["categories"], cfg["allow_other"]))

    # 2. Conjugation
    cfg = edge_cfg["is_conjugated"]
    blocks.append(one_hot_encode(bond.GetIsConjugated(), cfg["categories"], cfg["allow_other"]))

    # 3. Ring membership
    cfg = edge_cfg["is_in_ring"]
    blocks.append(one_hot_encode(bond.IsInRing(), cfg["categories"], cfg["allow_other"]))

    # 4. Stereo
    cfg = edge_cfg["stereo"]
    blocks.append(one_hot_encode(str(bond.GetStereo()), cfg["categories"], cfg["allow_other"]))

    return blocks


def smiles_to_data(
    smiles: str,
    config: Optional[Dict[str, Any]] = None,
    canonical_smiles_override: Optional[str] = None,
) -> Data:
    """Convert SMILES to PyTorch Geometric Data object with canonical node/edge order.

    Args:
        smiles: Raw SMILES string.
        config: Featurisation config dictionary. Defaults to DEFAULT_FEAT_CONFIG.
        canonical_smiles_override: Optional precomputed canonical SMILES.

    Returns:
        torch_geometric.data.Data object with x, edge_index, edge_attr, smiles, num_nodes.

    Raises:
        InvalidSmilesError: If SMILES cannot be converted.
    """
    if config is None:
        config = DEFAULT_FEAT_CONFIG

    if canonical_smiles_override is not None:
        canon_smiles = canonical_smiles_override
        mol = Chem.MolFromSmiles(canon_smiles)
        if mol is None:
            raise InvalidSmilesError(f"Failed to parse override SMILES: '{canon_smiles}'")
    else:
        canon_smiles, mol = clean_and_canonicalize_smiles(smiles)

    # Extract node features
    node_features = []
    for atom in mol.GetAtoms():
        blocks = atom_to_feature_blocks(atom, config)
        flat = [val for block in blocks for val in block]
        node_features.append(flat)

    x = torch.tensor(node_features, dtype=torch.float)

    # Extract directed edge indices and features
    edges = []
    for bond in mol.GetBonds():
        u = bond.GetBeginAtomIdx()
        v = bond.GetEndAtomIdx()
        blocks = bond_to_feature_blocks(bond, config)
        flat = [val for block in blocks for val in block]

        # Bidirectional directed edges
        edges.append((u, v, flat))
        edges.append((v, u, flat))

    # Sort directed edges deterministically for canonical isomorphism
    edges.sort(key=lambda item: (item[0], item[1]))

    if edges:
        edge_index = torch.tensor([[e[0] for e in edges], [e[1] for e in edges]], dtype=torch.long)
        edge_attr = torch.tensor([e[2] for e in edges], dtype=torch.float)
    else:
        edge_index = torch.empty((2, 0), dtype=torch.long)
        edge_attr = torch.empty((0, config["total_edge_dim"]), dtype=torch.float)

    data = Data(
        x=x,
        edge_index=edge_index,
        edge_attr=edge_attr,
        smiles=canon_smiles,
        num_nodes=x.size(0),
    )
    return data


def save_graph(data: Data, path: str | Path) -> None:
    """Save PyG Data object to disk."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    torch.save(data, p)


def load_graph(
    path: str | Path,
    expected_node_dim: int = 45,
    expected_edge_dim: int = 13,
) -> Data:
    """Load PyG Data object from disk and validate feature dimensions."""
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"Graph file not found: {p}")
    data = torch.load(p, weights_only=False)
    if data.x is not None and (data.x.ndim != 2 or data.x.shape[1] != expected_node_dim):
        actual = data.x.shape[1] if data.x.ndim == 2 else tuple(data.x.shape)
        raise ValueError(
            f"Graph at {p} has node feature dim {actual}, expected {expected_node_dim}. "
            "Stale cache detected! Re-featurise graphs with configs/featurisation.yaml."
        )
    if data.edge_attr is not None and data.edge_attr.numel() > 0:
        if data.edge_attr.ndim != 2 or data.edge_attr.shape[1] != expected_edge_dim:
            actual = data.edge_attr.shape[1] if data.edge_attr.ndim == 2 else tuple(data.edge_attr.shape)
            raise ValueError(
                f"Graph at {p} has edge feature dim {actual}, expected {expected_edge_dim}. "
                "Stale cache detected! Re-featurise graphs with configs/featurisation.yaml."
            )
    return data
