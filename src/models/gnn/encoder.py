"""GINE graph encoder for molecular graphs (Milestone A3a)."""

from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GINEConv, global_add_pool, global_max_pool, global_mean_pool


class GINEEncoder(nn.Module):
    """GINEConv stack encoding molecular graphs into atom and graph embeddings.

    Uses node features and edge features via PyG GINEConv layers.
    Returns (node_embeddings, graph_embeddings, batch_index) to allow node-level reuse in A3b.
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
    ):
        """Initialize GINEEncoder.

        Args:
            node_dim: Dimension of input node features (default 45).
            edge_dim: Dimension of input edge features (default 13).
            hidden_dim: Hidden dimension for GNN layers (default 128).
            num_layers: Number of GINEConv layers (3 to 5, default 4).
            dropout: Dropout probability (default 0.1).
            batch_norm: Whether to apply batch normalization (default True).
            residual: Whether to use residual skip connections (default True).
            readout: Graph pooling method in {'mean_max', 'sum', 'mean'} (default 'mean_max').
        """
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

        # Initial node feature projection
        self.node_proj = nn.Linear(node_dim, hidden_dim)

        # GINEConv layers stack
        self.convs = nn.ModuleList()
        self.layer_norms = nn.ModuleList() if batch_norm else None

        for _ in range(num_layers):
            mlp_modules: list[nn.Module] = [
                nn.Linear(hidden_dim, hidden_dim),
            ]
            if batch_norm:
                mlp_modules.append(nn.BatchNorm1d(hidden_dim))
            mlp_modules.extend([
                nn.ReLU(),
                nn.Linear(hidden_dim, hidden_dim),
            ])
            mlp = nn.Sequential(*mlp_modules)

            conv = GINEConv(mlp, edge_dim=edge_dim)
            self.convs.append(conv)

            if batch_norm:
                self.layer_norms.append(nn.BatchNorm1d(hidden_dim))

        # Output graph embedding dimension based on readout pooling
        if readout == "mean_max":
            self.out_dim = 2 * hidden_dim
        else:
            self.out_dim = hidden_dim

    def _pool(self, h: torch.Tensor, batch: torch.Tensor) -> torch.Tensor:
        """Apply readout pooling across graph nodes."""
        if self.readout == "mean":
            return global_mean_pool(h, batch)
        elif self.readout == "sum":
            return global_add_pool(h, batch)
        elif self.readout == "mean_max":
            mean_pooled = global_mean_pool(h, batch)
            max_pooled = global_max_pool(h, batch)
            return torch.cat([mean_pooled, max_pooled], dim=-1)
        else:
            raise ValueError(f"Unknown readout mode: {self.readout}")

    def forward(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor,
        edge_attr: torch.Tensor,
        batch: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Forward pass.

        Args:
            x: Node feature tensor [num_nodes, node_dim].
            edge_index: Graph edge indices [2, num_edges].
            edge_attr: Edge feature tensor [num_edges, edge_dim].
            batch: Batch assignment vector [num_nodes]. If None, assumes all nodes belong to one graph.

        Returns:
            Tuple of:
              - node_embeddings: [num_nodes, hidden_dim]
              - graph_embeddings: [num_graphs, out_dim]
              - batch: [num_nodes]
        """
        if batch is None:
            batch = torch.zeros(x.size(0), dtype=torch.long, device=x.device)

        h = self.node_proj(x)

        for i, conv in enumerate(self.convs):
            h_in = h
            h_conv = conv(h, edge_index, edge_attr)

            if self.layer_norms is not None:
                h_conv = self.layer_norms[i](h_conv)

            h_conv = F.relu(h_conv)

            if self.residual:
                h = h_in + h_conv
            else:
                h = h_conv

            if self.dropout > 0:
                h = F.dropout(h, p=self.dropout, training=self.training)

        graph_embeddings = self._pool(h, batch)
        return h, graph_embeddings, batch

