"""Co-attention pair GNN model with multi-head cross-attention (Milestone A3b)."""

import math
from typing import Any, Dict, Iterable, List, Optional, Tuple, Union

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torch_geometric.data import Batch, Data
from torch_geometric.utils import to_dense_batch

from src.models.gnn.dataset import PairBatchCollate, PairGraphDataset
from src.models.gnn.siamese import NUM_CLASSES


def _masked_mean_max_pool(h: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Compute masked mean + max pooling over [B, N, D] with boolean mask [B, N]."""
    mask_f = mask.unsqueeze(-1).to(dtype=h.dtype)
    counts = mask_f.sum(dim=1).clamp(min=1.0)
    mean_pool = (h * mask_f).sum(dim=1) / counts

    h_masked = h.masked_fill(~mask.unsqueeze(-1), -1e9)
    max_pool = h_masked.max(dim=1).values
    has_nodes = mask.any(dim=1, keepdim=True)
    max_pool = torch.where(has_nodes, max_pool, torch.zeros_like(max_pool))
    return torch.cat([mean_pool, max_pool], dim=-1)


def compute_atom_importance(
    attn_12: torch.Tensor,
    attn_21: torch.Tensor,
    mask1: torch.Tensor,
    mask2: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Turn cross-attention matrices into per-atom importance scores for A4.

    Averages attention weights across heads and sums over valid partner atoms:
      - Drug 1 atom importance: from ``attn_21`` (drug 2 atoms attending to drug 1),
        averaged over heads and summed over valid drug 2 atoms.
      - Drug 2 atom importance: from ``attn_12`` (drug 1 atoms attending to drug 2),
        averaged over heads and summed over valid drug 1 atoms.
    """
    a12_mean = attn_12.mean(dim=1)  # [B, N1, N2]
    a21_mean = attn_21.mean(dim=1)  # [B, N2, N1]

    imp2 = (a12_mean * mask1.unsqueeze(-1).to(a12_mean.dtype)).sum(dim=1)
    imp2 = imp2 * mask2.to(imp2.dtype)

    imp1 = (a21_mean * mask2.unsqueeze(-1).to(a21_mean.dtype)).sum(dim=1)
    imp1 = imp1 * mask1.to(imp1.dtype)
    return imp1, imp2


class DirectionalCrossAttention(nn.Module):
    """Multi-head cross-attention in one direction: queries from A attend to keys/values from B."""

    def __init__(self, hidden_dim: int, num_heads: int = 4, dropout: float = 0.1):
        super().__init__()
        assert hidden_dim % num_heads == 0, (
            f"hidden_dim ({hidden_dim}) must be divisible by num_heads ({num_heads})"
        )
        self.hidden_dim = hidden_dim
        self.num_heads = num_heads
        self.head_dim = hidden_dim // num_heads

        self.q_proj = nn.Linear(hidden_dim, hidden_dim)
        self.k_proj = nn.Linear(hidden_dim, hidden_dim)
        self.v_proj = nn.Linear(hidden_dim, hidden_dim)
        self.out_proj = nn.Linear(hidden_dim, hidden_dim)
        self.attn_dropout = nn.Dropout(dropout)

    def forward(
        self,
        h_q: torch.Tensor,
        h_kv: torch.Tensor,
        mask_q: torch.Tensor,
        mask_kv: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Compute cross-attention context [B, Nq, D] and weights [B, H, Nq, Nkv]."""
        bsz, n_q, _ = h_q.shape
        n_kv = h_kv.size(1)

        q = self.q_proj(h_q).view(bsz, n_q, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(h_kv).view(bsz, n_kv, self.num_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(h_kv).view(bsz, n_kv, self.num_heads, self.head_dim).transpose(1, 2)

        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.head_dim)
        kv_mask_4d = mask_kv.unsqueeze(1).unsqueeze(2)  # [B, 1, 1, Nkv]
        scores = scores.masked_fill(~kv_mask_4d, -1e9)

        attn_weights = torch.softmax(scores, dim=-1)
        q_mask_4d = mask_q.unsqueeze(1).unsqueeze(3).to(attn_weights.dtype)
        attn_weights = attn_weights * q_mask_4d * kv_mask_4d.to(attn_weights.dtype)

        attn_dropped = self.attn_dropout(attn_weights)
        context = torch.matmul(attn_dropped, v)
        context = context.transpose(1, 2).contiguous().view(bsz, n_q, self.hidden_dim)
        context = self.out_proj(context)
        context = context * mask_q.unsqueeze(-1).to(context.dtype)
        return context, attn_weights


class CoAttnPairGNN(nn.Module):
    """Pair GNN with bidirectional multi-head cross-attention and order-aware fusion."""

    def __init__(
        self,
        encoder: nn.Module,
        num_heads: int = 4,
        attn_dropout: float = 0.1,
        fusion_hidden_dim: Optional[int] = None,
        fusion_layers: int = 2,
        fusion_dropout: float = 0.2,
        batch_norm: bool = True,
        num_classes: int = NUM_CLASSES,
        pair_mode: str = "coattn",
        use_fingerprint: bool = False,
        fp_dim: int = 2048,
    ):
        super().__init__()
        assert fusion_layers >= 1, "fusion_layers must be at least 1"
        assert pair_mode in ("coattn", "siamese", "single_drug1", "single_drug2"), (
            f"Invalid pair_mode '{pair_mode}'"
        )

        self.encoder = encoder
        self.hidden_dim = encoder.hidden_dim
        self.num_heads = num_heads
        self.num_classes = num_classes
        self.fusion_hidden_dim = fusion_hidden_dim or encoder.hidden_dim
        self.fusion_dropout = fusion_dropout
        self.use_batch_norm = batch_norm
        self.pair_mode = pair_mode
        self.use_fingerprint = use_fingerprint
        self.fp_dim = fp_dim

        self.cross_1_to_2 = DirectionalCrossAttention(
            hidden_dim=self.hidden_dim, num_heads=num_heads, dropout=attn_dropout
        )
        self.cross_2_to_1 = DirectionalCrossAttention(
            hidden_dim=self.hidden_dim, num_heads=num_heads, dropout=attn_dropout
        )
        self.norm1 = nn.LayerNorm(self.hidden_dim)
        self.norm2 = nn.LayerNorm(self.hidden_dim)
        self.drop1 = nn.Dropout(attn_dropout)
        self.drop2 = nn.Dropout(attn_dropout)

        pooled_dim = 2 * self.hidden_dim if pair_mode == "coattn" else encoder.out_dim
        in_dim = 4 * pooled_dim if pair_mode in ("coattn", "siamese") else pooled_dim
        if use_fingerprint:
            in_dim += 2 * fp_dim

        mlp_layers: List[nn.Module] = []
        curr_dim = in_dim
        for _ in range(fusion_layers - 1):
            mlp_layers.append(nn.Linear(curr_dim, self.fusion_hidden_dim))
            if batch_norm:
                mlp_layers.append(nn.BatchNorm1d(self.fusion_hidden_dim))
            mlp_layers.append(nn.ReLU())
            if fusion_dropout > 0:
                mlp_layers.append(nn.Dropout(fusion_dropout))
            curr_dim = self.fusion_hidden_dim

        mlp_layers.append(nn.Linear(curr_dim, num_classes))
        self.fusion_mlp = nn.Sequential(*mlp_layers)

    def _fuse(
        self,
        z1: torch.Tensor,
        z2: torch.Tensor,
        fp1: Optional[torch.Tensor] = None,
        fp2: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        if self.pair_mode in ("coattn", "siamese"):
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

    def _run_coattn_from_dense(
        self,
        h1: torch.Tensor,
        mask1: torch.Tensor,
        h2: torch.Tensor,
        mask2: torch.Tensor,
        fp1: Optional[torch.Tensor] = None,
        fp2: Optional[torch.Tensor] = None,
        return_attention: bool = False,
    ) -> Union[torch.Tensor, Tuple[torch.Tensor, Dict[str, Any]]]:
        ctx1, attn_12 = self.cross_1_to_2(h1, h2, mask1, mask2)
        ctx2, attn_21 = self.cross_2_to_1(h2, h1, mask2, mask1)

        h1_prime = self.norm1(h1 + self.drop1(ctx1))
        h2_prime = self.norm2(h2 + self.drop2(ctx2))

        z1_prime = _masked_mean_max_pool(h1_prime, mask1)
        z2_prime = _masked_mean_max_pool(h2_prime, mask2)

        fused = self._fuse(z1_prime, z2_prime, fp1=fp1, fp2=fp2)
        logits = self.fusion_mlp(fused)

        if not return_attention:
            return logits

        attn_info = {
            "attn_12": attn_12,
            "attn_21": attn_21,
            "mask1": mask1,
            "mask2": mask2,
        }
        return logits, attn_info

    def forward_pairs(
        self,
        unique_batch: Batch,
        idx1: torch.Tensor,
        idx2: torch.Tensor,
        fp1: Optional[torch.Tensor] = None,
        fp2: Optional[torch.Tensor] = None,
        return_attention: bool = False,
    ) -> Union[torch.Tensor, Tuple[torch.Tensor, Dict[str, Any]]]:
        """Forward pass using unique-structure batching."""
        node_emb, graph_emb, batch_idx = self.encoder(
            unique_batch.x,
            unique_batch.edge_index,
            unique_batch.edge_attr,
            unique_batch.batch,
        )

        if self.pair_mode != "coattn":
            z1 = graph_emb[idx1]
            z2 = graph_emb[idx2]
            logits = self.fusion_mlp(self._fuse(z1, z2, fp1=fp1, fp2=fp2))
            if return_attention:
                return logits, {}
            return logits

        dense_nodes, dense_mask = to_dense_batch(node_emb, batch_idx)
        h1 = dense_nodes[idx1]
        mask1 = dense_mask[idx1]
        h2 = dense_nodes[idx2]
        mask2 = dense_mask[idx2]

        return self._run_coattn_from_dense(
            h1, mask1, h2, mask2, fp1=fp1, fp2=fp2, return_attention=return_attention
        )

    def forward(
        self,
        drug1_batch: Optional[Batch] = None,
        drug2_batch: Optional[Batch] = None,
        unique_batch: Optional[Batch] = None,
        idx1: Optional[torch.Tensor] = None,
        idx2: Optional[torch.Tensor] = None,
        fp1: Optional[torch.Tensor] = None,
        fp2: Optional[torch.Tensor] = None,
        return_attention: bool = False,
    ) -> Union[torch.Tensor, Tuple[torch.Tensor, Dict[str, Any]]]:
        """Unified forward pass supporting both unique-structure and per-pair batches."""
        if unique_batch is not None and idx1 is not None and idx2 is not None:
            return self.forward_pairs(
                unique_batch,
                idx1,
                idx2,
                fp1=fp1,
                fp2=fp2,
                return_attention=return_attention,
            )

        if drug1_batch is not None and drug2_batch is not None:
            n1, z1, b1 = self.encoder(
                drug1_batch.x,
                drug1_batch.edge_index,
                drug1_batch.edge_attr,
                drug1_batch.batch,
            )
            n2, z2, b2 = self.encoder(
                drug2_batch.x,
                drug2_batch.edge_index,
                drug2_batch.edge_attr,
                drug2_batch.batch,
            )
            if self.pair_mode != "coattn":
                logits = self.fusion_mlp(self._fuse(z1, z2, fp1=fp1, fp2=fp2))
                if return_attention:
                    return logits, {}
                return logits

            h1, mask1 = to_dense_batch(n1, b1)
            h2, mask2 = to_dense_batch(n2, b2)
            return self._run_coattn_from_dense(
                h1, mask1, h2, mask2, fp1=fp1, fp2=fp2, return_attention=return_attention
            )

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

