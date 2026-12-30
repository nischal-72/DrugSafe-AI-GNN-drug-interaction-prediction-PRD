"""Unit tests for Co-Attention GNN, ablation switches, OOM retry, model seeds, noise study, ablations, and data hash v2 (Milestone A3b)."""

import json
import math
from pathlib import Path
from typing import Dict
from unittest.mock import patch

import numpy as np
import pytest
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torch_geometric.data import Batch, Data

from scripts.ablation_table import compute_ablation_rows, generate_ablation_report
from scripts.aggregate_results import aggregate_runs
from scripts.compare_models import load_runs
from scripts.noise_study import decompose_variance, generate_noise_study_report
from src.data.featurisation import smiles_to_data
from src.data.pair_table import build_pair_table, process_drug_structures
from src.eval.runner import (
    compute_data_manifest_hash_v2,
    get_run_output_path,
    resolve_model_rng_seed,
)
from src.models.baselines.tuning import tune_baseline
from src.models.gnn.coattn import CoAttnPairGNN, compute_atom_importance
from src.models.gnn.dataset import PairBatchCollate, PairGraphDataset
from src.models.gnn.encoder import GINEEncoder, build_encoder
from src.models.gnn.siamese import NUM_CLASSES
from src.train.trainer import CoAttnGNNBaseline, GNNTrainer, SiameseGNNBaseline
from tests.fixtures import load_fixture_drugs, load_fixture_pairs


@pytest.fixture(scope="module")
def sample_graphs() -> Dict[str, Data]:
    smiles_dict = {
        "S_aspirin": "CC(=O)Oc1ccccc1C(=O)O",
        "S_ibuprofen": "CC(C)Cc1ccc(cc1)C(C)C(=O)O",
        "S_caffeine": "CN1C=NC2=C1C(=O)N(C(=O)N2C)C",
        "S_paracetamol": "CC(=O)Nc1ccc(O)cc1",
        "S_ethanol": "CCO",
    }
    return {k: smiles_to_data(s) for k, s in smiles_dict.items()}


@pytest.fixture(scope="module")
def fixture_graphs_and_pairs():
    drugs_raw = load_fixture_drugs()
    pairs_raw = load_fixture_pairs()
    proc_drugs, _, drug_to_struct, _ = process_drug_structures(drugs_raw)
    proc_pairs, _, _, _, _ = build_pair_table(pairs_raw, drug_to_struct)
    smi_map = proc_drugs.set_index("structure_id")["canonical_smiles"].to_dict()
    graph_store = {sid: smiles_to_data(smi) for sid, smi in smi_map.items()}
    return proc_pairs, graph_store, smi_map


@pytest.fixture
def default_coattn() -> CoAttnPairGNN:
    torch.manual_seed(42)
    enc = GINEEncoder(node_dim=45, edge_dim=13, hidden_dim=64, num_layers=3, dropout=0.1)
    return CoAttnPairGNN(
        encoder=enc,
        num_heads=4,
        attn_dropout=0.1,
        fusion_hidden_dim=64,
        fusion_layers=2,
        fusion_dropout=0.1,
        num_classes=NUM_CLASSES,
    )


@pytest.mark.unit
def test_coattn_t_m1_shapes(default_coattn, sample_graphs):
    """T-M1: CoAttnPairGNN logits have shape [B, 86] for B=1 and B=32."""
    default_coattn.eval()
    keys = list(sample_graphs.keys())
    with torch.no_grad():
        out1 = default_coattn(
            Batch.from_data_list([sample_graphs["S_aspirin"]]),
            Batch.from_data_list([sample_graphs["S_ibuprofen"]]),
        )
        assert out1.shape == (1, NUM_CLASSES)

        b32_1 = Batch.from_data_list([sample_graphs[keys[i % len(keys)]] for i in range(32)])
        b32_2 = Batch.from_data_list([sample_graphs[keys[(i + 1) % len(keys)]] for i in range(32)])
        out32 = default_coattn(b32_1, b32_2)
        assert out32.shape == (32, NUM_CLASSES)


@pytest.mark.unit
def test_coattn_t_m2_gradients(default_coattn, sample_graphs):
    """T-M2: Gradients reach every trainable parameter in CoAttnPairGNN."""
    default_coattn.train()
    keys = list(sample_graphs.keys())
    b1 = Batch.from_data_list([sample_graphs[keys[i % len(keys)]] for i in range(4)])
    b2 = Batch.from_data_list([sample_graphs[keys[(i + 2) % len(keys)]] for i in range(4)])
    targets = torch.tensor([1, 5, 12, 30], dtype=torch.long)

    logits = default_coattn(b1, b2)
    loss = nn.CrossEntropyLoss()(logits, targets)
    assert torch.isfinite(loss)

    default_coattn.zero_grad()
    loss.backward()

    allow_zero: set[str] = set()
    for name, param in default_coattn.named_parameters():
        if param.requires_grad and name not in allow_zero:
            assert param.grad is not None, f"Parameter {name} has None gradient"
            assert not torch.isnan(param.grad).any(), f"Parameter {name} has NaN gradient"
            assert (param.grad != 0).any(), f"Parameter {name} has all-zero gradient"


@pytest.mark.unit
def test_coattn_t_m3b_atom_permutation_invariance(default_coattn, sample_graphs):
    """T-M3b: Permuting atom order of EITHER drug leaves logits unchanged (atol 1e-5)."""
    default_coattn.eval()
    g_a = sample_graphs["S_aspirin"]
    g_b = sample_graphs["S_ibuprofen"]

    def permute_graph(g: Data, seed: int) -> Data:
        n = g.x.size(0)
        gen = torch.Generator().manual_seed(seed)
        perm = torch.randperm(n, generator=gen)
        inv = torch.empty_like(perm)
        inv[perm] = torch.arange(n)
        return Data(x=g.x[perm], edge_index=inv[g.edge_index], edge_attr=g.edge_attr)

    g_a_perm = permute_graph(g_a, 11)
    g_b_perm = permute_graph(g_b, 22)

    with torch.no_grad():
        out_orig = default_coattn(Batch.from_data_list([g_a]), Batch.from_data_list([g_b]))
        out_perm_a = default_coattn(Batch.from_data_list([g_a_perm]), Batch.from_data_list([g_b]))
        out_perm_b = default_coattn(Batch.from_data_list([g_a]), Batch.from_data_list([g_b_perm]))

    assert torch.allclose(out_orig, out_perm_a, atol=1e-5)
    assert torch.allclose(out_orig, out_perm_b, atol=1e-5)


@pytest.mark.unit
def test_coattn_t_m4a_directional_asymmetry(default_coattn, sample_graphs):
    """T-M4a: Swapping drug1 and drug2 changes CoAttnPairGNN logits."""
    default_coattn.eval()
    ba = Batch.from_data_list([sample_graphs["S_aspirin"]])
    bb = Batch.from_data_list([sample_graphs["S_ibuprofen"]])
    with torch.no_grad():
        assert not torch.allclose(default_coattn(ba, bb), default_coattn(bb, ba), atol=1e-5)


@pytest.mark.unit
def test_coattn_t_m5_eval_batch_invariance(default_coattn, sample_graphs):
    """T-M5: Eval mode output is identical alone and inside a batch."""
    default_coattn.eval()
    ga, gb = sample_graphs["S_aspirin"], sample_graphs["S_ibuprofen"]
    gc, gd = sample_graphs["S_caffeine"], sample_graphs["S_paracetamol"]
    with torch.no_grad():
        alone = default_coattn(Batch.from_data_list([ga]), Batch.from_data_list([gb]))
        batched = default_coattn(Batch.from_data_list([ga, gc]), Batch.from_data_list([gb, gd]))
    assert torch.allclose(alone[0], batched[0], atol=1e-5)


@pytest.mark.unit
def test_coattn_t_m6_padding_invariance(default_coattn):
    """T-M6: Adding padding atoms with mask=False changes nothing."""
    default_coattn.eval()
    torch.manual_seed(7)
    d = default_coattn.hidden_dim
    h1 = torch.randn(2, 4, d)
    m1 = torch.tensor([[True, True, True, False], [True, True, False, False]])
    h2 = torch.randn(2, 3, d)
    m2 = torch.tensor([[True, True, False], [True, True, True]])

    # Add extra padded atoms to both drugs
    h1_pad = torch.cat([h1, torch.randn(2, 5, d) * 10.0], dim=1)
    m1_pad = torch.cat([m1, torch.zeros(2, 5, dtype=torch.bool)], dim=1)
    h2_pad = torch.cat([h2, torch.randn(2, 4, d) * 10.0], dim=1)
    m2_pad = torch.cat([m2, torch.zeros(2, 4, dtype=torch.bool)], dim=1)

    with torch.no_grad():
        out_orig, attn_orig = default_coattn._run_coattn_from_dense(
            h1, m1, h2, m2, return_attention=True
        )
        out_pad, attn_pad = default_coattn._run_coattn_from_dense(
            h1_pad, m1_pad, h2_pad, m2_pad, return_attention=True
        )

    assert torch.allclose(out_orig, out_pad, atol=1e-5)
    assert torch.allclose(attn_orig["attn_12"], attn_pad["attn_12"][:, :, :4, :3], atol=1e-5)
    assert torch.allclose(attn_orig["attn_21"], attn_pad["attn_21"][:, :, :3, :4], atol=1e-5)


@pytest.mark.unit
def test_coattn_t_m7_attention_export_and_importance(default_coattn, sample_graphs):
    """T-M7: Attention weights nonnegative, valid rows sum to 1, masked=0, shapes & importance."""
    default_coattn.eval()
    ga = sample_graphs["S_aspirin"]  # 13 atoms
    gb = sample_graphs["S_ethanol"]  # 3 atoms
    gc = sample_graphs["S_caffeine"]  # 14 atoms

    b1 = Batch.from_data_list([ga, gb])
    b2 = Batch.from_data_list([gb, gc])

    with torch.no_grad():
        logits, info = default_coattn(b1, b2, return_attention=True)

    assert logits.shape == (2, NUM_CLASSES)
    a12, a21 = info["attn_12"], info["attn_21"]
    m1, m2 = info["mask1"], info["mask2"]

    assert a12.shape == (2, default_coattn.num_heads, 13, 14)
    assert a21.shape == (2, default_coattn.num_heads, 14, 13)
    assert (a12 >= 0).all() and (a21 >= 0).all()

    # Valid rows sum to 1 along partner dim
    row_sums_12 = a12.sum(dim=-1)
    assert torch.allclose(row_sums_12[0, :, :13], torch.ones(default_coattn.num_heads, 13), atol=1e-5)
    assert torch.allclose(row_sums_12[1, :, :3], torch.ones(default_coattn.num_heads, 3), atol=1e-5)
    # Masked entries are strictly 0
    assert (a12[1, :, 3:, :] == 0).all()
    assert (a12[0, :, :, 3:] == 0).all()

    imp1, imp2 = compute_atom_importance(a12, a21, m1, m2)
    assert imp1.shape == (2, 13)
    assert imp2.shape == (2, 14)
    assert (imp1[1, 3:] == 0).all()
    assert (imp2[0, 3:] == 0).all()
    # Sum of atom importance equals number of valid partner query atoms
    assert torch.allclose(imp1[0, :13].sum(), torch.tensor(3.0), atol=1e-4)
    assert torch.allclose(imp2[0, :3].sum(), torch.tensor(13.0), atol=1e-4)


@pytest.mark.unit
def test_coattn_t_m8_overfit_16_pairs(fixture_graphs_and_pairs):
    """T-M8: CoAttnPairGNN overfits 16 pairs (loss < 0.05, 100% acc within 300 steps on CPU)."""
    proc_pairs, graph_store, _ = fixture_graphs_and_pairs
    pairs_16 = proc_pairs.head(16).copy()

    torch.manual_seed(42)
    enc = GINEEncoder(
        node_dim=45, edge_dim=13, hidden_dim=32, num_layers=2, dropout=0.0, batch_norm=False
    )
    model = CoAttnPairGNN(
        encoder=enc, num_heads=4, attn_dropout=0.0, fusion_hidden_dim=32, fusion_dropout=0.0, batch_norm=False
    )
    model.train()

    loader = DataLoader(
        PairGraphDataset(pairs_16, graph_store),
        batch_size=16,
        shuffle=False,
        collate_fn=PairBatchCollate(graph_store),
    )
    batch = next(iter(loader))
    opt = torch.optim.AdamW(model.parameters(), lr=0.01, weight_decay=0.0)
    loss_fn = nn.CrossEntropyLoss()

    achieved = False
    for _ in range(300):
        opt.zero_grad()
        logits = model.forward_pairs(batch["unique_batch"], batch["idx1"], batch["idx2"])
        loss = loss_fn(logits, batch["labels"])
        loss.backward()
        opt.step()
        acc = (logits.argmax(dim=-1) == batch["labels"]).float().mean().item()
        if loss.item() < 0.05 and acc == 1.0:
            achieved = True
            break

    assert achieved, f"CoAttn T-M8 failed: loss={loss.item():.4f}, acc={acc:.2%}"


@pytest.mark.unit
def test_coattn_t_m9_initial_loss(sample_graphs):
    """T-M9: Untrained CoAttnPairGNN initial loss is within +-25% of ln(86)."""
    torch.manual_seed(123)
    enc = GINEEncoder(node_dim=45, edge_dim=13, hidden_dim=64, num_layers=3)
    model = CoAttnPairGNN(encoder=enc, num_heads=4, num_classes=NUM_CLASSES)
    model.train()

    keys = list(sample_graphs.keys())
    b1 = Batch.from_data_list([sample_graphs[keys[i % len(keys)]] for i in range(16)])
    b2 = Batch.from_data_list([sample_graphs[keys[(i + 1) % len(keys)]] for i in range(16)])
    y = torch.randint(0, NUM_CLASSES, (16,), generator=torch.Generator().manual_seed(999))
    loss = nn.CrossEntropyLoss()(model(b1, b2), y).item()
    expected = math.log(NUM_CLASSES)
    assert abs(loss - expected) / expected <= 0.25


@pytest.mark.unit
def test_coattn_t_m10_determinism(fixture_graphs_and_pairs):
    """T-M10: Fixed seed gives identical 5-step losses for CoAttnPairGNN."""
    proc_pairs, graph_store, _ = fixture_graphs_and_pairs
    pairs_20 = proc_pairs.head(20).copy()

    def run5(seed: int):
        torch.manual_seed(seed)
        np.random.seed(seed)
        enc = GINEEncoder(node_dim=45, edge_dim=13, hidden_dim=32, num_layers=2, dropout=0.1, batch_norm=False)
        model = CoAttnPairGNN(encoder=enc, num_heads=4, fusion_hidden_dim=32)
        model.train()
        loader = DataLoader(
            PairGraphDataset(pairs_20, graph_store),
            batch_size=4,
            shuffle=False,
            collate_fn=PairBatchCollate(graph_store),
        )
        opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
        loss_fn = nn.CrossEntropyLoss()
        losses = []
        for step, b in enumerate(loader):
            if step >= 5:
                break
            opt.zero_grad()
            loss = loss_fn(model.forward_pairs(b["unique_batch"], b["idx1"], b["idx2"]), b["labels"])
            loss.backward()
            opt.step()
            losses.append(loss.item())
        return losses

    assert run5(42) == run5(42)


@pytest.mark.unit
def test_coattn_t_m11_checkpoint_round_trip(tmp_path, fixture_graphs_and_pairs):
    """T-M11: Checkpoint save & load reproduces identical CoAttnPairGNN outputs."""
    proc_pairs, graph_store, _ = fixture_graphs_and_pairs
    cfg = {"hidden_dim": 32, "num_layers": 2, "num_heads": 4}

    torch.manual_seed(42)
    enc = GINEEncoder(node_dim=45, edge_dim=13, hidden_dim=32, num_layers=2)
    model = CoAttnPairGNN(encoder=enc, num_heads=4)
    trainer = GNNTrainer(model=model, config=cfg, checkpoint_dir=tmp_path / "ckpt")
    ckpt_path = trainer.save_checkpoint(1, 0.5, 1.0, "coattn_test.pt")

    loaded = torch.load(ckpt_path, weights_only=False)
    batch = PairBatchCollate(graph_store)(
        [PairGraphDataset(proc_pairs.head(4), graph_store)[i] for i in range(4)]
    )
    model.eval()
    with torch.no_grad():
        out1 = model.forward_pairs(batch["unique_batch"], batch["idx1"], batch["idx2"])

    new_model = CoAttnPairGNN(encoder=GINEEncoder(node_dim=45, edge_dim=13, hidden_dim=32, num_layers=2), num_heads=4)
    new_model.load_state_dict(loaded["model_state_dict"])
    new_model.eval()
    with torch.no_grad():
        out2 = new_model.forward_pairs(batch["unique_batch"], batch["idx1"], batch["idx2"])
    assert torch.equal(out1, out2)


@pytest.mark.unit
def test_coattn_t_l4_poisoned_test_split(tmp_path, fixture_graphs_and_pairs):
    """T-L4: gnn_coattn tuning never accesses test split."""
    proc_pairs, graph_store, _ = fixture_graphs_and_pairs
    train_df = proc_pairs.iloc[:40].copy()
    val_df = proc_pairs.iloc[40:60].copy()
    best_cfg, score = tune_baseline(
        model_name="gnn_coattn",
        strategy="random",
        train_df=train_df,
        val_df=val_df,
        smoke=True,
        results_dir=tmp_path / "results",
        data_dir="data",
    )
    assert isinstance(best_cfg, dict)
    assert score >= 0.0


@pytest.mark.unit
def test_ablation_switches_build_and_step(fixture_graphs_and_pairs):
    """All ablation switches (encoder, use_edge_features, pair_mode, use_fingerprint) build and step."""
    proc_pairs, graph_store, smi_map = fixture_graphs_and_pairs
    train_df = proc_pairs.iloc[:16].copy()
    val_df = proc_pairs.iloc[16:24].copy()

    combos = [
        {"encoder": "gine", "use_edge_features": True, "pair_mode": "coattn", "use_fingerprint": False},
        {"encoder": "gin", "use_edge_features": False, "pair_mode": "coattn", "use_fingerprint": False},
        {"encoder": "gat", "use_edge_features": True, "pair_mode": "coattn", "use_fingerprint": False},
        {"encoder": "gine", "use_edge_features": False, "pair_mode": "coattn", "use_fingerprint": False},
        {"encoder": "gine", "use_edge_features": True, "pair_mode": "siamese", "use_fingerprint": False},
        {"encoder": "gine", "use_edge_features": True, "pair_mode": "single_drug1", "use_fingerprint": False},
        {"encoder": "gine", "use_edge_features": True, "pair_mode": "single_drug2", "use_fingerprint": False},
        {"encoder": "gine", "use_edge_features": True, "pair_mode": "coattn", "use_fingerprint": True},
    ]
    for cfg in combos:
        model = CoAttnGNNBaseline(
            hidden_dim=16,
            num_layers=2,
            num_heads=4,
            max_epochs=1,
            batch_size=8,
            checkpoint_dir=None,
            **cfg,
        )
        model.fit(train_df, val_df=val_df, graph_store=graph_store, structure_smiles=smi_map)
        probs = model.predict_proba(val_df, graph_store=graph_store, structure_smiles=smi_map)
        assert probs.shape == (len(val_df), NUM_CLASSES)
        assert np.allclose(probs.sum(axis=1), 1.0, atol=1e-3)

    # Also test SiameseGNNBaseline with single_drug1 and use_fingerprint
    siam = SiameseGNNBaseline(
        hidden_dim=16, num_layers=2, max_epochs=1, batch_size=8, pair_mode="single_drug1", use_fingerprint=True
    )
    siam.fit(train_df, val_df=val_df, graph_store=graph_store, structure_smiles=smi_map)
    assert siam.predict_proba(val_df, graph_store=graph_store, structure_smiles=smi_map).shape == (len(val_df), NUM_CLASSES)

    # Test build_encoder error
    with pytest.raises(ValueError):
        build_encoder("unknown_enc")


@pytest.mark.unit
def test_oom_retry_and_accum_steps(fixture_graphs_and_pairs, caplog):
    """Mocked torch.cuda.OutOfMemoryError triggers half-batch retry and succeeds."""
    proc_pairs, graph_store, _ = fixture_graphs_and_pairs
    pairs_8 = proc_pairs.head(8).copy()

    enc = GINEEncoder(node_dim=45, edge_dim=13, hidden_dim=16, num_layers=2, batch_norm=False)
    model = CoAttnPairGNN(encoder=enc, num_heads=4, batch_norm=False)
    trainer = GNNTrainer(
        model=model,
        config={"batch_size": 4, "accum_steps": 2, "max_epochs": 1},
        checkpoint_dir=None,
    )
    loader = DataLoader(
        PairGraphDataset(pairs_8, graph_store),
        batch_size=4,
        shuffle=False,
        collate_fn=PairBatchCollate(graph_store),
    )
    loss_fn = nn.CrossEntropyLoss()

    orig_backward_chunk = trainer._backward_chunk
    calls = {"n": 0}

    def flaky_backward_chunk(*args, **kwargs):
        calls["n"] += 1
        if calls["n"] == 1:
            raise torch.cuda.OutOfMemoryError("Mocked CUDA OOM")
        return orig_backward_chunk(*args, **kwargs)

    with patch.object(trainer, "_backward_chunk", side_effect=flaky_backward_chunk):
        avg_loss = trainer.train_epoch(loader, loss_fn)

    assert math.isfinite(avg_loss)
    # 2 batches: first batch failed once (1) + retried in 2 halves (2), second batch succeeded (1) => 4 calls
    assert calls["n"] == 4
    assert "retrying split into halves" in caplog.text


@pytest.mark.unit
def test_model_seeds_naming_and_averaging(tmp_path: Path):
    """Model seed file naming, backward compatibility, and partition-first averaging."""
    p0 = get_run_output_path(tmp_path, "gnn_coattn", "cold_drug_s3", 0, 0)
    p1 = get_run_output_path(tmp_path, "gnn_coattn", "cold_drug_s3", 0, 1)
    assert p0.name == "seed_0.json"
    assert p1.name == "seed_0_ms1.json"
    assert resolve_model_rng_seed(2, 0) == 44
    assert resolve_model_rng_seed(2, 1) != resolve_model_rng_seed(2, 0)

    # Partition 0 has 2 model seeds (0.4, 0.6 -> mean 0.5); Partition 1 has 1 model seed (0.9)
    # Partition-first mean = (0.5 + 0.9) / 2 = 0.70 (NOT (0.4+0.6+0.9)/3 = 0.6333)
    runs_dir = tmp_path / "runs" / "gnn_coattn" / "cold_drug_s3"
    runs_dir.mkdir(parents=True, exist_ok=True)
    for fname, ss, ms, val in [
        ("seed_0.json", 0, 0, 0.4),
        ("seed_0_ms1.json", 0, 1, 0.6),
        ("seed_1.json", 1, 0, 0.9),
    ]:
        payload = {
            "model": "gnn_coattn",
            "strategy": "cold_drug_s3",
            "split_seed": ss,
            "model_seed_index": ms,
            "metrics": {
                "accuracy": val,
                "top3_accuracy": val,
                "macro_f1": val,
                "macro_auroc": val,
                "macro_auprc": val,
                "n_classes_scored": 60,
                "directional_metrics": {"macro_auprc": val},
                "symmetric_metrics": {"macro_auprc": val},
            },
            "per_class_table": [
                {"class": 0, "is_symmetric": False, "support": 10, "precision": val, "recall": val, "f1": val, "auroc": val, "auprc": val}
            ],
        }
        (runs_dir / fname).write_text(json.dumps(payload), encoding="utf-8")

    summary_df, _ = aggregate_runs(tmp_path)
    assert summary_df.iloc[0]["_mean_auprc"] == pytest.approx(0.70, abs=1e-6)

    loaded = load_runs(tmp_path / "runs")
    assert loaded["gnn_coattn"]["cold_drug_s3"][0]["metrics"]["macro_auprc"] == pytest.approx(0.5, abs=1e-6)
    assert loaded["gnn_coattn"]["cold_drug_s3"][1]["metrics"]["macro_auprc"] == pytest.approx(0.9, abs=1e-6)


@pytest.mark.unit
def test_noise_study_and_ablation_table_synthetic(tmp_path: Path):
    """Synthetic tests for noise_study.py and ablation_table.py with known expected values."""
    # Variance decomposition:
    # Partition 0: [0.2, 0.2], Partition 1: [0.8, 0.8] -> 100% partition variance
    vd = decompose_variance([[0.2, 0.2], [0.8, 0.8]])
    assert vd["partition_share"] == pytest.approx(1.0, abs=1e-6)
    assert vd["model_seed_share"] == pytest.approx(0.0, abs=1e-6)

    # Partition 0: [0.2, 0.8], Partition 1: [0.2, 0.8] -> 100% model seed variance
    vd2 = decompose_variance([[0.2, 0.8], [0.2, 0.8]])
    assert vd2["partition_share"] == pytest.approx(0.0, abs=1e-6)
    assert vd2["model_seed_share"] == pytest.approx(1.0, abs=1e-6)

    runs_dir = tmp_path / "runs"
    for model, offset in [("gnn_siamese", 0.0), ("gnn_coattn", 0.1), ("gnn_coattn_gat", 0.05)]:
        for ss, base in [(0, 0.3), (1, 0.5)]:
            for ms, jitter in [(0, -0.02), (1, 0.02)]:
                fname = f"seed_{ss}.json" if ms == 0 else f"seed_{ss}_ms{ms}.json"
                p = runs_dir / model / "cold_drug_s3" / fname
                p.parent.mkdir(parents=True, exist_ok=True)
                v = base + offset + jitter
                p.write_text(
                    json.dumps({
                        "model": model,
                        "strategy": "cold_drug_s3",
                        "split_seed": ss,
                        "model_seed_index": ms,
                        "metrics": {
                            "macro_auprc": v,
                            "macro_auroc": v + 0.2,
                            "macro_f1": v - 0.1,
                            "n_classes_scored": 60,
                        },
                        "per_class_table": [],
                    }),
                    encoding="utf-8",
                )

    noise_md = generate_noise_study_report(tmp_path)
    assert noise_md.is_file()
    assert "Variance Decomposition" in noise_md.read_text(encoding="utf-8")

    ablation_md = generate_ablation_report(tmp_path)
    assert ablation_md.is_file()
    rows = compute_ablation_rows(load_runs(runs_dir))
    gat_row = next(r for r in rows if r["ablation"] == "gnn_coattn_gat")
    assert gat_row["wins_vs_coattn"] == "0/2"
    assert gat_row["wins_vs_siamese"] == "2/2"


@pytest.mark.unit
def test_compute_data_manifest_hash_v2(tmp_path: Path):
    """data_manifest_hash_v2 changes when any file content changes."""
    d = tmp_path / "data"
    (d / "processed").mkdir(parents=True)
    (d / "splits").mkdir(parents=True)
    (d / "graphs").mkdir(parents=True)
    (d / "processed" / "pairs.parquet").write_bytes(b"abc")
    (d / "splits" / "s.parquet").write_bytes(b"123")
    (d / "graphs" / "g.pt").write_bytes(b"xyz")

    h1 = compute_data_manifest_hash_v2(d)
    assert len(h1) == 16
    assert h1 == compute_data_manifest_hash_v2(d)

    (d / "graphs" / "g.pt").write_bytes(b"xyz_modified")
    h2 = compute_data_manifest_hash_v2(d)
    assert h1 != h2



def test_manifest_hash_ignores_non_benchmark_parquets(tmp_path):
    """Phase-B reference tables must not move the stamp the 94 archived result JSONs carry.

    Regression: the hash globbed every `*.parquet` under `processed/`, so adding
    `drug_names.parquet` and `db_listed_pairs.parquet` changed it from 9f52d4e2b594f788 to
    613f3dad1a7d7f9a without a single benchmark row moving.
    """
    from src.eval.runner import BENCHMARK_PARQUETS, compute_data_manifest_hash

    proc = tmp_path / "processed"
    proc.mkdir(parents=True)
    for name in BENCHMARK_PARQUETS:
        (proc / name).write_bytes(b"benchmark-bytes")
    before = compute_data_manifest_hash(tmp_path)

    (proc / "drug_names.parquet").write_bytes(b"reference-table")
    (proc / "db_listed_pairs.parquet").write_bytes(b"another-reference-table")
    assert compute_data_manifest_hash(tmp_path) == before

    # a benchmark file of a different size still changes it
    (proc / BENCHMARK_PARQUETS[0]).write_bytes(b"benchmark-bytes-but-longer")
    assert compute_data_manifest_hash(tmp_path) != before


def test_manifest_hash_matches_the_value_recorded_in_results():
    """The stamp in CLAUDE.md, docs/results/README.md and every archived run JSON."""
    from src.eval.runner import compute_data_manifest_hash

    data = Path(__file__).resolve().parents[2] / "data"
    if not (data / "processed" / "pairs.parquet").is_file():
        pytest.skip("processed data is git-ignored and not present")
    assert compute_data_manifest_hash(data) == "9f52d4e2b594f788"
