"""Unit tests for GNN model architectures and invariants (PRD 16.4: T-M1, T-M2, T-M3, T-M4a, T-M5, T-M9, T-L3)."""

import math
from typing import Dict

import pytest
import torch
import torch.nn as nn
from torch_geometric.data import Batch, Data

from src.data.featurisation import smiles_to_data
from src.models.gnn.dataset import PairBatchCollate
from src.models.gnn.encoder import GINEEncoder
from src.models.gnn.siamese import NUM_CLASSES, SiamesePairGNN


@pytest.fixture(scope="module")
def sample_graphs() -> Dict[str, Data]:
    """Build diverse sample graphs for testing."""
    smiles_dict = {
        "S_aspirin": "CC(=O)Oc1ccccc1C(=O)O",
        "S_ibuprofen": "CC(C)Cc1ccc(cc1)C(C)C(=O)O",
        "S_caffeine": "CN1C=NC2=C1C(=O)N(C(=O)N2C)C",
        "S_paracetamol": "CC(=O)Nc1ccc(O)cc1",
        "S_ethanol": "CCO",
    }
    return {k: smiles_to_data(s) for k, s in smiles_dict.items()}


@pytest.fixture
def default_model() -> SiamesePairGNN:
    """Instantiate a reproducible SiamesePairGNN."""
    torch.manual_seed(42)
    encoder = GINEEncoder(
        node_dim=45,
        edge_dim=13,
        hidden_dim=64,
        num_layers=3,
        dropout=0.1,
        batch_norm=True,
        residual=True,
        readout="mean_max",
    )
    return SiamesePairGNN(
        encoder=encoder,
        fusion_hidden_dim=64,
        fusion_layers=2,
        fusion_dropout=0.1,
        batch_norm=True,
        num_classes=NUM_CLASSES,
    )


@pytest.mark.unit
def test_t_m1_logits_shape(default_model, sample_graphs):
    """T-M1: Logits have shape [B, 86] for B=1 and B=32 with graphs of different sizes."""
    default_model.eval()

    # B = 1
    g1 = sample_graphs["S_aspirin"]
    g2 = sample_graphs["S_ibuprofen"]
    b1 = Batch.from_data_list([g1])
    b2 = Batch.from_data_list([g2])

    with torch.no_grad():
        out_1 = default_model(b1, b2)
    assert out_1.shape == (1, NUM_CLASSES)

    # B = 32 with diverse graph sizes
    keys = list(sample_graphs.keys())
    d1_list = [sample_graphs[keys[i % len(keys)]] for i in range(32)]
    d2_list = [sample_graphs[keys[(i + 1) % len(keys)]] for i in range(32)]

    b32_1 = Batch.from_data_list(d1_list)
    b32_2 = Batch.from_data_list(d2_list)

    with torch.no_grad():
        out_32 = default_model(b32_1, b32_2)
    assert out_32.shape == (32, NUM_CLASSES)


@pytest.mark.unit
def test_t_m2_forward_backward_gradients(default_model, sample_graphs):
    """T-M2: One forward and backward pass gives finite loss; every trainable parameter receives a non-zero gradient."""
    default_model.train()

    # Forward pass on small batch of 4 pairs
    keys = list(sample_graphs.keys())
    d1_list = [sample_graphs[keys[i % len(keys)]] for i in range(4)]
    d2_list = [sample_graphs[keys[(i + 2) % len(keys)]] for i in range(4)]
    b1 = Batch.from_data_list(d1_list)
    b2 = Batch.from_data_list(d2_list)

    targets = torch.tensor([1, 5, 12, 30], dtype=torch.long)
    logits = default_model(b1, b2)

    loss_fn = nn.CrossEntropyLoss()
    loss = loss_fn(logits, targets)

    assert torch.isfinite(loss), "Loss must be finite"

    default_model.zero_grad()
    loss.backward()

    # Verify every trainable parameter receives non-zero gradient
    for name, param in default_model.named_parameters():
        if param.requires_grad:
            assert param.grad is not None, f"Parameter {name} has None gradient"
            assert not torch.isnan(param.grad).any(), f"Parameter {name} has NaN gradient"
            assert (param.grad != 0).any(), f"Parameter {name} has all-zero gradient"


@pytest.mark.unit
def test_t_m3_atom_permutation_invariance(default_model, sample_graphs):
    """T-M3: Permuting the atom order of a graph leaves the pooled embedding unchanged (atol 1e-5)."""
    default_model.eval()
    encoder = default_model.encoder

    graph = sample_graphs["S_aspirin"]
    n_nodes = graph.x.size(0)

    # Create non-trivial node permutation
    perm = torch.tensor([5, 2, 0, 7, 1, 6, 3, 4, 11, 8, 10, 9, 12], dtype=torch.long)
    assert len(perm) == n_nodes

    inv_perm = torch.empty_like(perm)
    inv_perm[perm] = torch.arange(n_nodes)

    x_perm = graph.x[perm]
    edge_index_perm = inv_perm[graph.edge_index]

    with torch.no_grad():
        _, orig_emb, _ = encoder(graph.x, graph.edge_index, graph.edge_attr)
        _, perm_emb, _ = encoder(x_perm, edge_index_perm, graph.edge_attr)

    assert torch.allclose(orig_emb, perm_emb, atol=1e-5), (
        f"Atom permutation changed pooled embedding! Max diff: {(orig_emb - perm_emb).abs().max()}"
    )


@pytest.mark.unit
def test_t_m4a_directional_asymmetry(default_model, sample_graphs):
    """T-M4a: Swapping drug1 and drug2 changes model logits (logits(A,B) != logits(B,A))."""
    default_model.eval()

    g_a = sample_graphs["S_aspirin"]
    g_b = sample_graphs["S_ibuprofen"]

    b_a = Batch.from_data_list([g_a])
    b_b = Batch.from_data_list([g_b])

    with torch.no_grad():
        logits_ab = default_model(b_a, b_b)
        logits_ba = default_model(b_b, b_a)

    assert not torch.allclose(logits_ab, logits_ba, atol=1e-5), (
        "Model is symmetrically invariant on directional pair! Expected order-aware asymmetry."
    )


@pytest.mark.unit
def test_t_m5_eval_mode_batch_independence_and_determinism(default_model, sample_graphs):
    """T-M5: In eval mode, a sample's output is identical alone and inside a batch; two forward passes are identical."""
    default_model.eval()

    g_a = sample_graphs["S_aspirin"]
    g_b = sample_graphs["S_ibuprofen"]
    g_c = sample_graphs["S_caffeine"]
    g_d = sample_graphs["S_paracetamol"]

    # Sample alone
    b_a = Batch.from_data_list([g_a])
    b_b = Batch.from_data_list([g_b])

    with torch.no_grad():
        logits_alone = default_model(b_a, b_b)
        logits_alone_repeat = default_model(b_a, b_b)

    # Identical repeated forward pass
    assert torch.equal(logits_alone, logits_alone_repeat), "Repeated forward pass was not identical!"

    # Inside a batch
    batch_d1 = Batch.from_data_list([g_a, g_c])
    batch_d2 = Batch.from_data_list([g_b, g_d])

    with torch.no_grad():
        logits_batched = default_model(batch_d1, batch_d2)

    assert torch.allclose(logits_alone[0], logits_batched[0], atol=1e-5), (
        f"Sample output differs when evaluated alone vs in a batch! Diff: {(logits_alone[0] - logits_batched[0]).abs().max()}"
    )


@pytest.mark.unit
def test_t_m9_untrained_initial_loss(sample_graphs):
    """T-M9: Initial unweighted loss of an untrained model is within +-25% of ln(86)."""
    torch.manual_seed(123)
    encoder = GINEEncoder(node_dim=45, edge_dim=13, hidden_dim=64, num_layers=3)
    model = SiamesePairGNN(encoder=encoder, num_classes=NUM_CLASSES)
    model.train()

    # Pass 16 random pairs
    keys = list(sample_graphs.keys())
    d1_list = [sample_graphs[keys[i % len(keys)]] for i in range(16)]
    d2_list = [sample_graphs[keys[(i + 1) % len(keys)]] for i in range(16)]
    b1 = Batch.from_data_list(d1_list)
    b2 = Batch.from_data_list(d2_list)

    rng = torch.Generator().manual_seed(999)
    y_random = torch.randint(0, NUM_CLASSES, (16,), generator=rng)

    logits = model(b1, b2)
    loss = nn.CrossEntropyLoss()(logits, y_random).item()

    expected = math.log(NUM_CLASSES)
    rel_error = abs(loss - expected) / expected
    assert rel_error <= 0.25, f"Initial loss {loss:.4f} differs from ln(86)={expected:.4f} by {rel_error:.1%}"


@pytest.mark.unit
def test_t_l3_unique_structure_path_equals_per_pair(default_model, sample_graphs):
    """T-L3: Embeddings gathered through the unique-structure path equal embeddings computed per pair (atol 1e-5) in eval mode."""
    default_model.eval()

    # 4 pairs formed from 3 unique structures
    pair_specs = [
        ("S_aspirin", "S_ibuprofen"),
        ("S_aspirin", "S_caffeine"),
        ("S_ibuprofen", "S_aspirin"),
        ("S_caffeine", "S_ibuprofen"),
    ]

    # 1. Unique structure path via PairBatchCollate
    collate_fn = PairBatchCollate(sample_graphs)
    batch_raw = [(s1, s2, 0, False) for s1, s2 in pair_specs]
    collated = collate_fn(batch_raw)

    with torch.no_grad():
        logits_unique = default_model.forward_pairs(
            collated["unique_batch"],
            collated["idx1"],
            collated["idx2"],
        )

    # 2. Per-pair path
    b1_per_pair = Batch.from_data_list([sample_graphs[s1] for s1, _ in pair_specs])
    b2_per_pair = Batch.from_data_list([sample_graphs[s2] for _, s2 in pair_specs])

    with torch.no_grad():
        logits_per_pair = default_model(b1_per_pair, b2_per_pair)

    assert torch.allclose(logits_unique, logits_per_pair, atol=1e-5), (
        f"Unique-structure path does not match per-pair path! Max diff: {(logits_unique - logits_per_pair).abs().max()}"
    )


@pytest.mark.unit
def test_t_m12_stale_graph_cache_fails_loudly(sample_graphs, tmp_path):
    """T-M12: Graph dimension validation fails loudly on stale caches (e.g. 12-dim edges or mismatched nodes)."""
    from src.data.featurisation import load_graph, save_graph
    from src.models.gnn.dataset import validate_graph_feature_dims

    base_graph = sample_graphs["S_aspirin"].clone()

    # Valid graph passes
    validate_graph_feature_dims(base_graph, "S_aspirin")

    # Stale graph with 12-dim edges (old featurisation schema)
    stale_edge_graph = base_graph.clone()
    stale_edge_graph.edge_attr = torch.randn(stale_edge_graph.num_edges, 12)
    with pytest.raises(ValueError, match="edge feature dim.*expected 13"):
        validate_graph_feature_dims(stale_edge_graph, "stale_drug")

    # Stale graph with wrong node dim
    stale_node_graph = base_graph.clone()
    stale_node_graph.x = torch.randn(stale_node_graph.num_nodes, 40)
    with pytest.raises(ValueError, match="node feature dim.*expected 45"):
        validate_graph_feature_dims(stale_node_graph, "stale_drug")

    # load_graph validation on disk
    bad_file = tmp_path / "bad_graph.pt"
    save_graph(stale_edge_graph, bad_file)
    with pytest.raises(ValueError, match="edge feature dim.*expected 13"):
        load_graph(bad_file)

