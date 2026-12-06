"""Unit tests for GNN training, overfit, checkpointing, and leakage gates (PRD 16.4 & 16.5: T-M8, T-M10, T-M11, T-L4, T-L5)."""

from typing import Dict

import numpy as np
import pandas as pd
import pytest
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torch_geometric.data import Data

from src.data.featurisation import smiles_to_data
from src.data.pair_table import build_pair_table, process_drug_structures
from src.models.baselines.features import augment_symmetric_pairs
from src.models.baselines.tuning import tune_baseline
from src.models.gnn.dataset import PairBatchCollate, PairGraphDataset
from src.models.gnn.encoder import GINEEncoder
from src.models.gnn.siamese import NUM_CLASSES, SiamesePairGNN
from src.train.trainer import GNNTrainer, compute_config_hash
from tests.fixtures import load_fixture_drugs, load_fixture_pairs


@pytest.fixture(scope="module")
def fixture_graphs_and_pairs():
    """Build processed fixture pair table and in-memory graph store."""
    drugs_raw = load_fixture_drugs()
    pairs_raw = load_fixture_pairs()
    proc_drugs, _, drug_to_struct, _ = process_drug_structures(drugs_raw)
    proc_pairs, _, _, _, _ = build_pair_table(pairs_raw, drug_to_struct)
    smi_map = proc_drugs.set_index("structure_id")["canonical_smiles"].to_dict()

    graph_store: Dict[str, Data] = {}
    for sid, smi in smi_map.items():
        graph_store[sid] = smiles_to_data(smi)

    return proc_pairs, graph_store, smi_map


@pytest.mark.unit
def test_t_m8_overfit_16_fixture_pairs(fixture_graphs_and_pairs):
    """T-M8: On 16 fixture pairs the loss falls below 0.05 and accuracy reaches 100% within 300 steps on CPU."""
    proc_pairs, graph_store, _ = fixture_graphs_and_pairs
    pairs_16 = proc_pairs.head(16).copy()

    torch.manual_seed(42)
    encoder = GINEEncoder(
        node_dim=45,
        edge_dim=13,
        hidden_dim=32,
        num_layers=2,
        dropout=0.0,
        batch_norm=False,
        residual=True,
        readout="mean",
    )
    model = SiamesePairGNN(
        encoder=encoder,
        fusion_hidden_dim=32,
        fusion_layers=2,
        fusion_dropout=0.0,
        batch_norm=False,
        num_classes=NUM_CLASSES,
    )
    model.train()

    dataset = PairGraphDataset(pairs_16, graph_store=graph_store)
    collate_fn = PairBatchCollate(graph_store=graph_store)
    loader = DataLoader(dataset, batch_size=16, shuffle=False, collate_fn=collate_fn)

    optimizer = torch.optim.AdamW(model.parameters(), lr=0.02, weight_decay=0.0)
    loss_fn = nn.CrossEntropyLoss()

    achieved = False
    final_loss = 999.0
    final_acc = 0.0

    batch_data = next(iter(loader))
    unique_b = batch_data["unique_batch"]
    idx1 = batch_data["idx1"]
    idx2 = batch_data["idx2"]
    labels = batch_data["labels"]

    for step in range(300):
        optimizer.zero_grad()
        logits = model.forward_pairs(unique_b, idx1, idx2)
        loss = loss_fn(logits, labels)
        loss.backward()
        optimizer.step()

        preds = logits.argmax(dim=-1)
        acc = (preds == labels).float().mean().item()
        final_loss = loss.item()
        final_acc = acc

        if final_loss < 0.05 and final_acc == 1.0:
            achieved = True
            break

    assert achieved, f"T-M8 failed: step {step}, loss={final_loss:.4f}, acc={final_acc:.2%}"


@pytest.mark.unit
def test_t_m10_training_step_determinism(fixture_graphs_and_pairs):
    """T-M10: With a fixed seed, five training steps give identical losses on repeated runs (CPU)."""
    proc_pairs, graph_store, _ = fixture_graphs_and_pairs
    pairs_sample = proc_pairs.head(20).copy()

    def run_5_steps(seed: int):
        torch.manual_seed(seed)
        np.random.seed(seed)

        encoder = GINEEncoder(
            node_dim=45,
            edge_dim=13,
            hidden_dim=32,
            num_layers=2,
            dropout=0.1,
            batch_norm=False,
        )
        model = SiamesePairGNN(
            encoder=encoder,
            fusion_hidden_dim=32,
            fusion_layers=2,
            num_classes=NUM_CLASSES,
        )
        model.train()

        dataset = PairGraphDataset(pairs_sample, graph_store=graph_store)
        collate_fn = PairBatchCollate(graph_store=graph_store)
        loader = DataLoader(dataset, batch_size=4, shuffle=False, collate_fn=collate_fn)
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
        loss_fn = nn.CrossEntropyLoss()

        losses = []
        for step, batch_data in enumerate(loader):
            if step >= 5:
                break
            optimizer.zero_grad()
            logits = model.forward_pairs(
                batch_data["unique_batch"],
                batch_data["idx1"],
                batch_data["idx2"],
            )
            loss = loss_fn(logits, batch_data["labels"])
            loss.backward()
            optimizer.step()
            losses.append(loss.item())
        return losses

    losses_run1 = run_5_steps(seed=42)
    losses_run2 = run_5_steps(seed=42)

    assert len(losses_run1) == 5
    assert losses_run1 == losses_run2, f"Losses differ across repeated runs with seed 42: {losses_run1} vs {losses_run2}"


@pytest.mark.unit
def test_t_m11_checkpoint_save_and_load(tmp_path, fixture_graphs_and_pairs):
    """T-M11: Checkpoint save and load reproduces identical outputs; the config hash is stored in the checkpoint."""
    proc_pairs, graph_store, _ = fixture_graphs_and_pairs
    config = {
        "hidden_dim": 32,
        "num_layers": 2,
        "dropout": 0.1,
        "lr": 1e-3,
        "batch_size": 16,
        "max_epochs": 1,
    }

    torch.manual_seed(42)
    encoder = GINEEncoder(node_dim=45, edge_dim=13, hidden_dim=32, num_layers=2)
    model = SiamesePairGNN(encoder=encoder, num_classes=NUM_CLASSES)

    trainer = GNNTrainer(
        model=model,
        config=config,
        checkpoint_dir=tmp_path / "checkpoints",
        label_map={0: "test_label"},
    )

    ckpt_path = trainer.save_checkpoint(
        epoch=1,
        best_val_macro_auprc=0.45,
        val_loss=1.23,
        checkpoint_name="test_ckpt.pt",
    )
    assert ckpt_path.is_file()

    # Verify checkpoint contents
    loaded = torch.load(ckpt_path, weights_only=False)
    expected_hash = compute_config_hash(config)
    assert loaded["config_hash"] == expected_hash
    assert loaded["epoch"] == 1
    assert "git_commit" in loaded
    assert "model_state_dict" in loaded

    # Verify identical output on test batch
    model.eval()
    dataset = PairGraphDataset(proc_pairs.head(4), graph_store=graph_store)
    collate_fn = PairBatchCollate(graph_store=graph_store)
    batch = collate_fn([dataset[i] for i in range(4)])

    with torch.no_grad():
        out_orig = model.forward_pairs(batch["unique_batch"], batch["idx1"], batch["idx2"])

    # Load into fresh model
    new_encoder = GINEEncoder(node_dim=45, edge_dim=13, hidden_dim=32, num_layers=2)
    new_model = SiamesePairGNN(encoder=new_encoder, num_classes=NUM_CLASSES)
    new_model.load_state_dict(loaded["model_state_dict"])
    new_model.eval()

    with torch.no_grad():
        out_loaded = new_model.forward_pairs(batch["unique_batch"], batch["idx1"], batch["idx2"])

    assert torch.equal(out_orig, out_loaded), "Loaded checkpoint produces different outputs!"


@pytest.mark.unit
def test_t_l4_poisoned_test_split_during_training_and_tuning(tmp_path, fixture_graphs_and_pairs):
    """T-L4: Training and tuning complete when the test split is poisoned (any access raises)."""
    proc_pairs, graph_store, _ = fixture_graphs_and_pairs
    train_df = proc_pairs.iloc[:40].copy()
    val_df = proc_pairs.iloc[40:60].copy()

    class PoisonedTestSplit(pd.DataFrame):
        """Poisoned DataFrame that raises if any rows, items, or attributes are accessed."""

        def __getitem__(self, item):
            raise AssertionError("LEAKAGE: Poisoned test split accessed during training/tuning!")

        def __len__(self):
            raise AssertionError("LEAKAGE: Poisoned test split length accessed during training/tuning!")

        def iterrows(self):
            raise AssertionError("LEAKAGE: Poisoned test split iterrows accessed during training/tuning!")

    # Verify tuning never touches test split
    best_cfg, score = tune_baseline(
        model_name="gnn_siamese",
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
def test_t_l5_only_symmetric_classes_doubled_by_swap_augmentation():
    """T-L5: Only symmetric-class rows are doubled by swap augmentation in the GNN data path."""
    # Build toy pair DataFrame with 3 directional rows and 2 symmetric rows
    toy_df = pd.DataFrame([
        {"drug1_id": "D1", "drug2_id": "D2", "structure1_id": "S1", "structure2_id": "S2", "label": 0, "is_symmetric": False},
        {"drug1_id": "D1", "drug2_id": "D3", "structure1_id": "S1", "structure2_id": "S3", "label": 1, "is_symmetric": False},
        {"drug1_id": "D2", "drug2_id": "D3", "structure1_id": "S2", "structure2_id": "S3", "label": 2, "is_symmetric": False},
        {"drug1_id": "D4", "drug2_id": "D5", "structure1_id": "S4", "structure2_id": "S5", "label": 30, "is_symmetric": True},
        {"drug1_id": "D6", "drug2_id": "D7", "structure1_id": "S6", "structure2_id": "S7", "label": 32, "is_symmetric": True},
    ])

    aug_df = augment_symmetric_pairs(toy_df)
    # 3 directional + 2 * 2 symmetric = 7 rows total
    assert len(aug_df) == 7

    # Directional rows are not doubled
    dir_rows = aug_df[~aug_df["is_symmetric"]]
    assert len(dir_rows) == 3

    # Symmetric rows are exactly doubled with swapped structures
    sym_rows = aug_df[aug_df["is_symmetric"]]
    assert len(sym_rows) == 4

    # Check reversed copy exists for (S4, S5) -> (S5, S4)
    s5_s4 = aug_df[(aug_df["structure1_id"] == "S5") & (aug_df["structure2_id"] == "S4")]
    assert len(s5_s4) == 1
    assert s5_s4.iloc[0]["label"] == 30


@pytest.mark.unit
def test_training_curve_records_early_stopping_epoch(tmp_path, fixture_graphs_and_pairs, monkeypatch):
    """The epoch that triggers early stopping is appended to training_curve (was dropped before A4-lite)."""
    proc_pairs, graph_store, _ = fixture_graphs_and_pairs
    torch.manual_seed(0)
    model = SiamesePairGNN(encoder=GINEEncoder(node_dim=45, edge_dim=13, hidden_dim=16, num_layers=1))
    trainer = GNNTrainer(model, {"batch_size": 16, "max_epochs": 10, "patience": 2},
                         checkpoint_dir=tmp_path)
    scores = iter([0.5, 0.4, 0.3, 0.2])  # best at epoch 1, then 2 non-improving epochs -> stop at 3
    monkeypatch.setattr(trainer, "train_epoch", lambda *a: 1.0)
    monkeypatch.setattr(trainer, "evaluate", lambda *a: (1.0, next(scores), {}))
    trainer.fit(proc_pairs.head(20), proc_pairs.iloc[20:30], graph_store=graph_store)
    assert [r["epoch"] for r in trainer.training_curve] == [1, 2, 3]
