"""Siamese pair GNN model with order-aware fusion (Milestone A3a)."""

from typing import Dict, Iterable, List, Optional, Union

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torch_geometric.data import Batch, Data

from src.models.gnn.dataset import PairBatchCollate, PairGraphDataset

NUM_CLASSES = 86


class SiamesePairGNN(nn.Module):
    """Siamese pair model with shared GNN encoder and order-aware fusion MLP."""

    def __init__(
        self,
        encoder: nn.Module,
        fusion_hidden_dim: Optional[int] = None,
        fusion_layers: int = 2,
        fusion_dropout: float = 0.2,
        batch_norm: bool = True,
        num_classes: int = NUM_CLASSES,
        pair_mode: str = "siamese",
        use_fingerprint: bool = False,
        fp_dim: int = 2048,
    ):
        """Initialize SiamesePairGNN.

        Args:
            encoder: Shared graph encoder instance.
            fusion_hidden_dim: Hidden dimension for fusion MLP (defaults to encoder.hidden_dim).
            fusion_layers: Number of linear layers in fusion MLP (default 2).
            fusion_dropout: Dropout probability in fusion MLP (default 0.2).
            batch_norm: Whether to apply batch normalization in fusion MLP (default True).
            num_classes: Number of output interaction classes (default 86).
            pair_mode: Pair fusion mode in {'siamese', 'single_drug1', 'single_drug2'}.
            use_fingerprint: Whether to concatenate Morgan fingerprints [fp1, fp2] into head input.
            fp_dim: Per-drug Morgan fingerprint bit length (default 2048).
        """
        super().__init__()
        assert fusion_layers >= 1, "fusion_layers must be at least 1"
        assert pair_mode in ("siamese", "single_drug1", "single_drug2"), (
            f"Invalid pair_mode '{pair_mode}' for SiamesePairGNN"
        )

        self.encoder = encoder
        self.num_classes = num_classes
        self.fusion_hidden_dim = fusion_hidden_dim or encoder.hidden_dim
        self.fusion_dropout = fusion_dropout
        self.use_batch_norm = batch_norm
        self.pair_mode = pair_mode
        self.use_fingerprint = use_fingerprint
        self.fp_dim = fp_dim

        in_dim = 4 * encoder.out_dim if pair_mode == "siamese" else encoder.out_dim
        if use_fingerprint:
            in_dim += 2 * fp_dim
        hidden_dim = self.fusion_hidden_dim

        mlp_layers: List[nn.Module] = []
        curr_dim = in_dim

        for _ in range(fusion_layers - 1):
            mlp_layers.append(nn.Linear(curr_dim, hidden_dim))
            if batch_norm:
                mlp_layers.append(nn.BatchNorm1d(hidden_dim))
            mlp_layers.append(nn.ReLU())
            if fusion_dropout > 0:
                mlp_layers.append(nn.Dropout(fusion_dropout))
            curr_dim = hidden_dim

        mlp_layers.append(nn.Linear(curr_dim, num_classes))
        self.fusion_mlp = nn.Sequential(*mlp_layers)

    def fuse_embeddings(
        self,
        z1: torch.Tensor,
        z2: torch.Tensor,
        fp1: Optional[torch.Tensor] = None,
        fp2: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Construct pair fusion vector according to pair_mode and optional fingerprints."""
        if self.pair_mode == "siamese":
            fused = torch.cat([z1, z2, z1 - z2, z1 * z2], dim=-1)
        elif self.pair_mode == "single_drug1":
            fused = z1
        elif self.pair_mode == "single_drug2":
            fused = z2
        else:
            raise ValueError(f"Unknown pair_mode: {self.pair_mode}")

        if self.use_fingerprint:
            if fp1 is None or fp2 is None:
                raise ValueError("use_fingerprint=True requires fp1 and fp2 tensors.")
            fused = torch.cat([fused, fp1, fp2], dim=-1)
        return fused

    def forward_pairs(
        self,
        unique_batch: Batch,
        idx1: torch.Tensor,
        idx2: torch.Tensor,
        fp1: Optional[torch.Tensor] = None,
        fp2: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Forward pass using unique-structure batching."""
        _, graph_emb, _ = self.encoder(
            unique_batch.x,
            unique_batch.edge_index,
            unique_batch.edge_attr,
            unique_batch.batch,
        )
        z1 = graph_emb[idx1]
        z2 = graph_emb[idx2]
        fused = self.fuse_embeddings(z1, z2, fp1=fp1, fp2=fp2)
        return self.fusion_mlp(fused)

    def forward(
        self,
        drug1_batch: Optional[Batch] = None,
        drug2_batch: Optional[Batch] = None,
        unique_batch: Optional[Batch] = None,
        idx1: Optional[torch.Tensor] = None,
        idx2: Optional[torch.Tensor] = None,
        fp1: Optional[torch.Tensor] = None,
        fp2: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Unified forward pass."""
        if unique_batch is not None and idx1 is not None and idx2 is not None:
            return self.forward_pairs(unique_batch, idx1, idx2, fp1=fp1, fp2=fp2)

        if drug1_batch is not None and drug2_batch is not None:
            _, z1, _ = self.encoder(
                drug1_batch.x,
                drug1_batch.edge_index,
                drug1_batch.edge_attr,
                drug1_batch.batch,
            )
            _, z2, _ = self.encoder(
                drug2_batch.x,
                drug2_batch.edge_index,
                drug2_batch.edge_attr,
                drug2_batch.batch,
            )
            fused = self.fuse_embeddings(z1, z2, fp1=fp1, fp2=fp2)
            return self.fusion_mlp(fused)

        raise ValueError("Must provide either (drug1_batch, drug2_batch) or (unique_batch, idx1, idx2)")

    @torch.no_grad()
    def predict_proba(
        self,
        pairs_df: pd.DataFrame,
        graph_store: Dict[str, Data],
        batch_size: int = 512,
        device: Union[str, torch.device] = "cpu",
        absent_classes: Optional[Iterable[int]] = None,
        fp_store: Optional[Dict[str, np.ndarray]] = None,
    ) -> np.ndarray:
        """Predict class probability distribution of shape (N, 86) for pairs DataFrame."""
        self.eval()
        n_samples = len(pairs_df)
        if n_samples == 0:
            return np.zeros((0, self.num_classes), dtype=np.float32)

        dataset = PairGraphDataset(pairs_df, graph_store=graph_store)
        collate_fn = PairBatchCollate(graph_store=graph_store, fp_store=fp_store)
        loader = DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=False,
            collate_fn=collate_fn,
        )

        absent_set = set(absent_classes) if absent_classes is not None else set()
        absent_list = sorted(list(absent_set))

        proba_chunks: List[np.ndarray] = []
        for batch_data in loader:
            unique_b = batch_data["unique_batch"].to(device)
            idx1 = batch_data["idx1"].to(device)
            idx2 = batch_data["idx2"].to(device)
            fp1 = batch_data["fp1"].to(device) if "fp1" in batch_data else None
            fp2 = batch_data["fp2"].to(device) if "fp2" in batch_data else None

            logits = self.forward_pairs(unique_b, idx1, idx2, fp1=fp1, fp2=fp2)
            if absent_list:
                logits[:, absent_list] = -1e9

            probs = torch.softmax(logits, dim=-1).cpu().numpy()
            proba_chunks.append(probs)

        proba = np.vstack(proba_chunks)
        if absent_list:
            proba[:, absent_list] = 0.0

        row_sums = proba.sum(axis=1, keepdims=True)
        row_sums[row_sums == 0] = 1.0
        return (proba / row_sums).astype(np.float32)
