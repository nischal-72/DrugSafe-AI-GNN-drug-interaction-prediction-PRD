"""Unit tests for molecular featurisation (PRD 16.2: T-D1 .. T-D5)."""

import pandas as pd
import pytest
import torch

from src.data.featurisation import (
    DEFAULT_FEAT_CONFIG,
    InvalidSmilesError,
    atom_to_feature_blocks,
    bond_to_feature_blocks,
    clean_and_canonicalize_smiles,
    smiles_to_data,
)
from src.data.pair_table import process_drug_structures


@pytest.mark.unit
def test_t_d1_node_and_edge_dimensions():
    """T-D1: Ethanol gives 3 nodes, 4 edges; aspirin gives 13 nodes, 26 edges; feature dims match config."""
    ethanol = smiles_to_data("CCO", DEFAULT_FEAT_CONFIG)
    assert ethanol.num_nodes == 3, f"Expected 3 nodes for ethanol, got {ethanol.num_nodes}"
    assert ethanol.edge_index.size(1) == 4, f"Expected 4 directed edges for ethanol, got {ethanol.edge_index.size(1)}"
    assert ethanol.x.size(1) == DEFAULT_FEAT_CONFIG["total_node_dim"], "Node feature dim mismatch"
    assert ethanol.edge_attr.size(1) == DEFAULT_FEAT_CONFIG["total_edge_dim"], "Edge feature dim mismatch"

    aspirin = smiles_to_data("CC(=O)Oc1ccccc1C(=O)O", DEFAULT_FEAT_CONFIG)
    assert aspirin.num_nodes == 13, f"Expected 13 nodes for aspirin, got {aspirin.num_nodes}"
    assert aspirin.edge_index.size(1) == 26, f"Expected 26 directed edges for aspirin, got {aspirin.edge_index.size(1)}"
    assert aspirin.x.size(1) == DEFAULT_FEAT_CONFIG["total_node_dim"]
    assert aspirin.edge_attr.size(1) == DEFAULT_FEAT_CONFIG["total_edge_dim"]


@pytest.mark.unit
def test_t_d2_isomorphism_and_feature_equality():
    """T-D2: CCO and OCC produce graphs that are isomorphic with identical features."""
    g1 = smiles_to_data("CCO", DEFAULT_FEAT_CONFIG)
    g2 = smiles_to_data("OCC", DEFAULT_FEAT_CONFIG)

    assert torch.equal(g1.x, g2.x), "Node features differ between CCO and OCC"
    assert torch.equal(g1.edge_index, g2.edge_index), "Edge indices differ between CCO and OCC"
    assert torch.equal(g1.edge_attr, g2.edge_attr), "Edge features differ between CCO and OCC"


@pytest.mark.unit
def test_t_d3_invalid_smiles_rejection_and_exclusion_report():
    """T-D3: Invalid SMILES rejected with typed error and exclusion report without crashing batch."""
    invalid_smiles_list = ["not_a_smiles", "C1CC", "", "   "]

    for bad in invalid_smiles_list:
        with pytest.raises(InvalidSmilesError):
            smiles_to_data(bad, DEFAULT_FEAT_CONFIG)

    # Batch test via process_drug_structures
    batch_df = pd.DataFrame([
        {"drug_id": "VALID1", "smiles": "CCO"},
        {"drug_id": "INVALID1", "smiles": "not_a_smiles"},
        {"drug_id": "INVALID2", "smiles": "C1CC"},
        {"drug_id": "VALID2", "smiles": "CC(=O)Oc1ccccc1C(=O)O"},
    ])

    processed_drugs, exclusions, drug_to_struct, _ = process_drug_structures(batch_df)

    assert len(processed_drugs) == 2, "Expected 2 valid drugs"
    assert len(exclusions) == 2, "Expected 2 excluded drugs"
    assert set(exclusions["drug_id"]) == {"INVALID1", "INVALID2"}
    assert "VALID1" in drug_to_struct and "VALID2" in drug_to_struct


@pytest.mark.unit
def test_t_d4_salt_stripping():
    """T-D4: Salt stripping: CC(=O)[O-].[Na+] keeps only the 4-heavy-atom acetate fragment."""
    canon_smi, mol = clean_and_canonicalize_smiles("CC(=O)[O-].[Na+]")
    assert mol.GetNumHeavyAtoms() == 4, f"Expected 4 heavy atoms after salt stripping, got {mol.GetNumHeavyAtoms()}"
    assert canon_smi == "CC(=O)[O-]"


@pytest.mark.unit
def test_t_d5_finite_features_and_one_hot_sums():
    """T-D5: All node and edge features are finite; each one-hot block sums to 1."""
    test_molecules = [
        "CCO",
        "CC(=O)Oc1ccccc1C(=O)O",
        "c1ccccc1",
        "CCN(CC)CC",
        "CC(=O)[O-].[Na+]",
    ]

    for smi in test_molecules:
        data = smiles_to_data(smi, DEFAULT_FEAT_CONFIG)

        assert torch.isfinite(data.x).all(), f"Non-finite node features found in {smi}"
        assert torch.isfinite(data.edge_attr).all(), f"Non-finite edge features found in {smi}"

        # Test each individual atom block
        _, mol = clean_and_canonicalize_smiles(smi)
        for atom in mol.GetAtoms():
            blocks = atom_to_feature_blocks(atom, DEFAULT_FEAT_CONFIG)
            for i, b in enumerate(blocks):
                assert abs(sum(b) - 1.0) < 1e-6, f"Atom {atom.GetSymbol()} block {i} sum != 1.0 (got {sum(b)})"

        # Test each individual bond block
        for bond in mol.GetBonds():
            blocks = bond_to_feature_blocks(bond, DEFAULT_FEAT_CONFIG)
            for j, b in enumerate(blocks):
                assert abs(sum(b) - 1.0) < 1e-6, f"Bond block {j} sum != 1.0 (got {sum(b)})"
