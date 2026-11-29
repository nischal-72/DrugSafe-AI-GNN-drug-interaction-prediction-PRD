"""Graph encoders for molecular graphs (GINE, GIN, GAT) (Milestones A3a & A3b)."""

from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import (
    GATConv,
    GINConv,
    GINEConv,
    global_add_pool,
    global_max_pool,
    global_mean_pool,
)


def _pool_nodes(h: torch.Tensor, batch: torch.Tensor, readout: str) -> torch.Tensor:
    """Apply readout pooling across graph nodes."""
    if readout == "mean":
        return global_mean_pool(h, batch)
    if readout == "sum":
        return global_add_pool(h, batch)
    if readout == "mean_max":
        return torch.cat([global_mean_pool(h, batch), global_max_pool(h, batch)], dim=-1)
    raise ValueError(f"Unknown readout mode: {readout}")


def _build_gin_mlp(hidden_dim: int, batch_norm: bool) -> nn.Sequential:
    """Build 2-layer MLP for GIN/GINE layers."""
    layers: list[nn.Module] = [nn.Linear(hidden_dim, hidden_dim)]
    if batch_norm:
        layers.append(nn.BatchNorm1d(hidden_dim))
    layers.extend([nn.ReLU(), nn.Linear(hidden_dim, hidden_dim)])
    return nn.Sequential(*layers)


class _BaseGraphEncoder(nn.Module):
    """Shared backbone for GINE, GIN, and GAT molecular encoders."""

    def __init__(
        self,
        node_dim: int = 45,
        edge_dim: int = 13,
        hidden_dim: int = 128,
        num_layers: int = 4,
        dropout: float = 0.1,
        batch_norm: bool = True,
        residual: bool = True,
        readout: str = "mean_max",
        use_edge_features: bool = True,
    ):
        super().__init__()
        assert num_layers >= 1, "num_layers must be at least 1"
        assert readout in ("mean_max", "sum", "mean"), f"Invalid readout mode: '{readout}'"

        self.node_dim = node_dim
        self.edge_dim = edge_dim
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        self.dropout = dropout
        self.use_batch_norm = batch_norm
        self.residual = residual
        self.readout = readout
        self.use_edge_features = use_edge_features

        self.node_proj = nn.Linear(node_dim, hidden_dim)
        self.convs = nn.ModuleList()
        self.layer_norms = nn.ModuleList() if batch_norm else None
        self.out_dim = 2 * hidden_dim if readout == "mean_max" else hidden_dim

    def _conv_step(
        self,
        conv: nn.Module,
        h: torch.Tensor,
        edge_index: torch.Tensor,
        edge_attr: Optional[torch.Tensor],
    ) -> torch.Tensor:
        raise NotImplementedError

    def forward(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor,
        edge_attr: Optional[torch.Tensor] = None,
        batch: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Forward pass returning (node_embeddings, graph_embeddings, batch)."""
        if batch is None:
            batch = torch.zeros(x.size(0), dtype=torch.long, device=x.device)

        h = self.node_proj(x)

        for i, conv in enumerate(self.convs):
            h_in = h
            h_conv = self._conv_step(conv, h, edge_index, edge_attr)

            if self.layer_norms is not None:
                h_conv = self.layer_norms[i](h_conv)

            h_conv = F.relu(h_conv)

            if self.residual:
                h = h_in + h_conv
            else:
                h = h_conv

            if self.dropout > 0:
                h = F.dropout(h, p=self.dropout, training=self.training)

        graph_embeddings = _pool_nodes(h, batch, self.readout)
        return h, graph_embeddings, batch


class GINEEncoder(_BaseGraphEncoder):
    """GINEConv stack encoding molecular graphs into atom and graph embeddings.

    When ``use_edge_features=False``, ``edge_attr`` is zeroed out before passing to
    ``GINEConv`` so the encoder ignores bond attributes while keeping layer structure.
    """

    def __init__(
        self,
        node_dim: int = 45,
        edge_dim: int = 13,
        hidden_dim: int = 128,
        num_layers: int = 4,
        dropout: float = 0.1,
        batch_norm: bool = True,
        residual: bool = True,
        readout: str = "mean_max",
        use_edge_features: bool = True,
    ):
        super().__init__(
            node_dim=node_dim,
            edge_dim=edge_dim,
            hidden_dim=hidden_dim,
            num_layers=num_layers,
            dropout=dropout,
            batch_norm=batch_norm,
            residual=residual,
            readout=readout,
            use_edge_features=use_edge_features,
        )
        for _ in range(num_layers):
            conv = GINEConv(_build_gin_mlp(hidden_dim, batch_norm), edge_dim=edge_dim)
            self.convs.append(conv)
            if self.layer_norms is not None:
                self.layer_norms.append(nn.BatchNorm1d(hidden_dim))

    def _conv_step(
        self,
        conv: nn.Module,
        h: torch.Tensor,
        edge_index: torch.Tensor,
        edge_attr: Optional[torch.Tensor],
    ) -> torch.Tensor:
        if edge_attr is None:
            edge_attr = torch.zeros(
                edge_index.size(1), self.edge_dim, dtype=h.dtype, device=h.device
            )
        elif not self.use_edge_features:
            edge_attr = torch.zeros_like(edge_attr)
        return conv(h, edge_index, edge_attr)


class GINEncoder(_BaseGraphEncoder):
    """GINConv stack encoding molecular graphs without edge features."""

    def __init__(
        self,
        node_dim: int = 45,
        edge_dim: int = 13,
        hidden_dim: int = 128,
        num_layers: int = 4,
        dropout: float = 0.1,
        batch_norm: bool = True,
        residual: bool = True,
        readout: str = "mean_max",
        use_edge_features: bool = False,
    ):
        super().__init__(
            node_dim=node_dim,
            edge_dim=edge_dim,
            hidden_dim=hidden_dim,
            num_layers=num_layers,
            dropout=dropout,
            batch_norm=batch_norm,
            residual=residual,
            readout=readout,
            use_edge_features=False,
        )
        for _ in range(num_layers):
            self.convs.append(GINConv(_build_gin_mlp(hidden_dim, batch_norm)))
            if self.layer_norms is not None:
                self.layer_norms.append(nn.BatchNorm1d(hidden_dim))

    def _conv_step(
        self,
        conv: nn.Module,
        h: torch.Tensor,
        edge_index: torch.Tensor,
        edge_attr: Optional[torch.Tensor],
    ) -> torch.Tensor:
        return conv(h, edge_index)


class GATEncoder(_BaseGraphEncoder):
    """GATConv stack encoding molecular graphs with optional edge features."""

    def __init__(
        self,
        node_dim: int = 45,
        edge_dim: int = 13,
        hidden_dim: int = 128,
        num_layers: int = 4,
        dropout: float = 0.1,
        batch_norm: bool = True,
        residual: bool = True,
        readout: str = "mean_max",
        use_edge_features: bool = True,
        gat_heads: int = 4,
    ):
        assert hidden_dim % gat_heads == 0, (
            f"hidden_dim ({hidden_dim}) must be divisible by gat_heads ({gat_heads})"
        )
        super().__init__(
            node_dim=node_dim,
            edge_dim=edge_dim,
            hidden_dim=hidden_dim,
            num_layers=num_layers,
            dropout=dropout,
            batch_norm=batch_norm,
            residual=residual,
            readout=readout,
            use_edge_features=use_edge_features,
        )
        self.gat_heads = gat_heads
        head_dim = hidden_dim // gat_heads
        conv_edge_dim = edge_dim if use_edge_features else None
        for _ in range(num_layers):
            self.convs.append(
                GATConv(
                    in_channels=hidden_dim,
                    out_channels=head_dim,
                    heads=gat_heads,
                    concat=True,
                    dropout=dropout,
                    edge_dim=conv_edge_dim,
                )
            )
            if self.layer_norms is not None:
                self.layer_norms.append(nn.BatchNorm1d(hidden_dim))

    def _conv_step(
        self,
        conv: nn.Module,
        h: torch.Tensor,
        edge_index: torch.Tensor,
        edge_attr: Optional[torch.Tensor],
    ) -> torch.Tensor:
        if self.use_edge_features and edge_attr is not None:
            return conv(h, edge_index, edge_attr=edge_attr)
        return conv(h, edge_index)


def build_encoder(
    encoder_type: str = "gine",
    node_dim: int = 45,
    edge_dim: int = 13,
    hidden_dim: int = 128,
    num_layers: int = 4,
    dropout: float = 0.1,
    batch_norm: bool = True,
    residual: bool = True,
    readout: str = "mean_max",
    use_edge_features: bool = True,
    gat_heads: int = 4,
) -> _BaseGraphEncoder:
    """Factory for GNN molecular encoders in {'gine', 'gin', 'gat'}."""
    enc = encoder_type.lower()
    if enc == "gine":
        return GINEEncoder(
            node_dim=node_dim,
            edge_dim=edge_dim,
            hidden_dim=hidden_dim,
            num_layers=num_layers,
            dropout=dropout,
            batch_norm=batch_norm,
            residual=residual,
            readout=readout,
            use_edge_features=use_edge_features,
        )
    if enc == "gin":
        return GINEncoder(
            node_dim=node_dim,
            edge_dim=edge_dim,
            hidden_dim=hidden_dim,
            num_layers=num_layers,
            dropout=dropout,
            batch_norm=batch_norm,
            residual=residual,
            readout=readout,
            use_edge_features=False,
        )
    if enc == "gat":
        return GATEncoder(
            node_dim=node_dim,
            edge_dim=edge_dim,
            hidden_dim=hidden_dim,
            num_layers=num_layers,
            dropout=dropout,
            batch_norm=batch_norm,
            residual=residual,
            readout=readout,
            use_edge_features=use_edge_features,
            gat_heads=gat_heads,
        )
    raise ValueError(f"Unknown encoder type '{encoder_type}'. Expected one of: gine, gin, gat.")


