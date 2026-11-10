"""Dataset and graph store loading for GNN models (Milestone A3a)."""

import logging
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple, Union

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset
from torch_geometric.data import Batch, Data

logger = logging.getLogger(__name__)

_IN_MEMORY_GRAPH_STORE: Dict[str, Data] = {}


def validate_graph_feature_dims(
    graph: Data,
    structure_id: str,
    expected_node_dim: int = 45,
    expected_edge_dim: int = 13,
) -> None:
    """Validate that graph node and edge tensor dimensions match configuration.

    Raises:
        ValueError: If graph node_dim != expected_node_dim or edge_dim != expected_edge_dim.
    """
    if graph.x is not None:
        if graph.x.ndim != 2 or graph.x.shape[1] != expected_node_dim:
            actual = graph.x.shape[1] if graph.x.ndim == 2 else tuple(graph.x.shape)
            raise ValueError(
                f"Graph '{structure_id}' has node feature dim {actual}, expected {expected_node_dim} "
                "per configs/featurisation.yaml. Stale graph cache detected!"
            )
    if graph.edge_attr is not None and graph.edge_attr.numel() > 0:
        if graph.edge_attr.ndim != 2 or graph.edge_attr.shape[1] != expected_edge_dim:
            actual = graph.edge_attr.shape[1] if graph.edge_attr.ndim == 2 else tuple(graph.edge_attr.shape)
            raise ValueError(
                f"Graph '{structure_id}' has edge feature dim {actual}, expected {expected_edge_dim} "
                "per configs/featurisation.yaml. Stale graph cache detected!"
            )


def load_graph_store(
    graphs_dir: Union[str, Path] = "data/graphs",
    structure_ids: Optional[Iterable[str]] = None,
    use_cache: bool = True,
    expected_node_dim: int = 45,
    expected_edge_dim: int = 13,
) -> Dict[str, Data]:
    """Load cached molecular graphs into an in-memory dictionary structure_id -> PyG Data.

    Args:
        graphs_dir: Directory containing individual <structure_id>.pt files.
        structure_ids: Optional subset of structure IDs to load. If None, loads all available.
        use_cache: If True, uses process-level in-memory cache to avoid duplicate disk I/O.
        expected_node_dim: Expected node feature dimension (default 45).
        expected_edge_dim: Expected edge feature dimension (default 13).

    Returns:
        Dictionary mapping structure_id to torch_geometric.data.Data object.
    """
    global _IN_MEMORY_GRAPH_STORE

    graphs_dir = Path(graphs_dir)
    target_ids = set(structure_ids) if structure_ids is not None else None

    # Check consolidated cache file if available and needed
    consolidated_path = graphs_dir.parent / "graphs_store.pt"
    if use_cache and consolidated_path.is_file() and not _IN_MEMORY_GRAPH_STORE:
        try:
            logger.info("Loading consolidated graph store from %s", consolidated_path)
            loaded = torch.load(consolidated_path, weights_only=False)
            if isinstance(loaded, dict):
                for sid, g in loaded.items():
                    validate_graph_feature_dims(g, sid, expected_node_dim, expected_edge_dim)
                _IN_MEMORY_GRAPH_STORE.update(loaded)
        except Exception as e:
            logger.warning("Could not load consolidated graph store: %s", e)

    store: Dict[str, Data] = {}

    # If target_ids specified and already in cache
    if target_ids is not None:
        missing = [sid for sid in target_ids if sid not in _IN_MEMORY_GRAPH_STORE]
        for sid in missing:
            fpath = graphs_dir / f"{sid}.pt"
            if fpath.is_file():
                g = torch.load(fpath, weights_only=False)
                validate_graph_feature_dims(g, sid, expected_node_dim, expected_edge_dim)
                _IN_MEMORY_GRAPH_STORE[sid] = g
            else:
                raise FileNotFoundError(f"Graph file for structure {sid} not found at {fpath}")

        for sid in target_ids:
            store[sid] = _IN_MEMORY_GRAPH_STORE[sid]
        return store

    # Otherwise load all available graphs
    if not _IN_MEMORY_GRAPH_STORE:
        if not graphs_dir.is_dir():
            raise FileNotFoundError(f"Graphs directory {graphs_dir} does not exist.")
        for p in graphs_dir.glob("*.pt"):
            g = torch.load(p, weights_only=False)
            validate_graph_feature_dims(g, p.stem, expected_node_dim, expected_edge_dim)
            _IN_MEMORY_GRAPH_STORE[p.stem] = g

    return _IN_MEMORY_GRAPH_STORE


class PairGraphDataset(Dataset):
    """PyTorch Dataset for directed drug pairs backed by a graph store."""

    def __init__(
        self,
        pairs_df: pd.DataFrame,
        graph_store: Dict[str, Data],
    ):
        """Initialize dataset.

        Args:
            pairs_df: DataFrame containing at least structure1_id, structure2_id, label.
            graph_store: In-memory dictionary mapping structure_id to PyG Data.
        """
        self.pairs_df = pairs_df.reset_index(drop=True)
        self.graph_store = graph_store

        self.s1_ids = self.pairs_df["structure1_id"].tolist()
        self.s2_ids = self.pairs_df["structure2_id"].tolist()
        self.labels = self.pairs_df["label"].values.astype(int)

        if "is_symmetric" in self.pairs_df.columns:
            self.is_symmetric = self.pairs_df["is_symmetric"].values.astype(bool)
        else:
            self.is_symmetric = np.zeros(len(self.pairs_df), dtype=bool)

        # Verify all structures exist in graph store
        missing_s1 = set(self.s1_ids) - set(self.graph_store.keys())
        missing_s2 = set(self.s2_ids) - set(self.graph_store.keys())
        all_missing = missing_s1.union(missing_s2)
        if all_missing:
            raise KeyError(
                f"Graph store is missing {len(all_missing)} structures: {list(all_missing)[:5]}"
            )

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, idx: int) -> Tuple[str, str, int, bool]:
        return (
            self.s1_ids[idx],
            self.s2_ids[idx],
            int(self.labels[idx]),
            bool(self.is_symmetric[idx]),
        )


class PairBatchCollate:
    """Collate function building a single PyG Batch of UNIQUE structures for a pair batch."""

    def __init__(self, graph_store: Dict[str, Data]):
        self.graph_store = graph_store

    def __call__(self, batch: List[Tuple[str, str, int, bool]]) -> Dict[str, Any]:
        """Collate pair samples.

        Args:
            batch: List of tuples (s1_id, s2_id, label, is_symmetric).

        Returns:
            Dict containing:
              - unique_batch: Batch containing one instance of each unique structure in batch.
              - idx1: LongTensor [B] indexing drug 1's position in unique_batch.
              - idx2: LongTensor [B] indexing drug 2's position in unique_batch.
              - labels: LongTensor [B] class labels.
              - is_symmetric: BoolTensor [B] symmetry flags.
              - batch_size: int number of pairs.
        """
        # Collect unique structures in deterministic first-seen order
        unique_ids = list(dict.fromkeys(s for item in batch for s in (item[0], item[1])))
        id_to_idx = {sid: i for i, sid in enumerate(unique_ids)}

        unique_graphs = [self.graph_store[sid] for sid in unique_ids]
        unique_batch = Batch.from_data_list(unique_graphs)

        idx1 = torch.tensor([id_to_idx[item[0]] for item in batch], dtype=torch.long)
        idx2 = torch.tensor([id_to_idx[item[1]] for item in batch], dtype=torch.long)
        labels = torch.tensor([item[2] for item in batch], dtype=torch.long)
        is_symmetric = torch.tensor([item[3] for item in batch], dtype=torch.bool)

        return {
            "unique_batch": unique_batch,
            "idx1": idx1,
            "idx2": idx2,
            "labels": labels,
            "is_symmetric": is_symmetric,
            "batch_size": len(batch),
        }

