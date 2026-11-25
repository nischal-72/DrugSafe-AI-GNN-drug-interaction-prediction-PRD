"""Environment and dependency verification script for local and Colab execution.

Verifies:
1. Core library versions and CUDA availability.
2. Molecular graph featurisation on a fixture SMILES.
3. Siamese GNN forward pass on CUDA (if available) or CPU.
Exits with code 0 on success, non-zero on any failure.
"""

import sys
import traceback
from pathlib import Path

# Ensure repo root is on sys.path
repo_root = Path(__file__).resolve().parent.parent
if str(repo_root) not in sys.path:
    sys.path.insert(0, str(repo_root))


def main() -> int:
    try:
        from rdkit import RDLogger

        RDLogger.DisableLog("rdApp.*")

        print("=" * 60)
        print("DrugSafe AI — Environment Verification (check_env.py)")
        print("=" * 60)

        # 1. Print core library versions
        import numpy as np
        import pandas as pd
        import rdkit
        import torch
        import torch_geometric
        import xgboost as xgb

        print(f"Python:          {sys.version.split()[0]} ({sys.executable})")
        print(f"pandas:          {pd.__version__}")
        print(f"numpy:           {np.__version__}")
        print(f"torch:           {torch.__version__}")
        print(f"torch_geometric: {torch_geometric.__version__}")
        print(f"rdkit:           {rdkit.__version__}")
        print(f"xgboost:         {xgb.__version__}")

        cuda_available = torch.cuda.is_available()
        print(f"CUDA Available:  {cuda_available}")
        if cuda_available:
            print(f"CUDA Device:     {torch.cuda.get_device_name(0)}")
            print(f"CUDA Capability: {torch.cuda.get_device_capability(0)}")

        # 2. Featurise one fixture molecule
        print("\n--- Step 1: Featurise Fixture Molecule ---")
        from src.data.featurisation import smiles_to_data

        aspirin_smiles = "CC(=O)Oc1ccccc1C(=O)O"
        pyg_data = smiles_to_data(aspirin_smiles)
        assert pyg_data.x is not None, "Featurised node features cannot be None"
        assert pyg_data.edge_index is not None, "Featurised edge_index cannot be None"
        assert pyg_data.x.ndim == 2, f"Expected 2D node features, got {pyg_data.x.shape}"
        assert pyg_data.edge_index.ndim == 2, f"Expected 2D edge_index, got {pyg_data.edge_index.shape}"
        print(
            f"Successfully featurised Aspirin: {pyg_data.num_nodes} atoms, "
            f"{pyg_data.num_edges} directed edges, node_dim={pyg_data.x.shape[1]}, edge_dim={pyg_data.edge_attr.shape[1]}"
        )

        # 3. Siamese GNN forward pass on CUDA (if available) or CPU
        print("\n--- Step 2: Siamese GNN Forward Pass ---")
        from torch_geometric.data import Batch

        from src.models.gnn.encoder import GINEEncoder
        from src.models.gnn.siamese import SiamesePairGNN

        device = torch.device("cuda" if cuda_available else "cpu")
        print(f"Target forward device: {device}")

        encoder = GINEEncoder(
            node_dim=pyg_data.x.shape[1],
            edge_dim=pyg_data.edge_attr.shape[1],
            hidden_dim=32,
            num_layers=2,
            dropout=0.0,
        )
        model = SiamesePairGNN(
            encoder=encoder,
            fusion_hidden_dim=32,
            fusion_layers=2,
            fusion_dropout=0.0,
            batch_norm=False,
            num_classes=86,
        ).to(device)
        model.eval()

        batch_graphs = Batch.from_data_list([pyg_data, pyg_data]).to(device)
        idx1 = torch.tensor([0], dtype=torch.long, device=device)
        idx2 = torch.tensor([1], dtype=torch.long, device=device)

        with torch.no_grad():
            logits = model(unique_batch=batch_graphs, idx1=idx1, idx2=idx2)

        assert logits.shape == (1, 86), f"Expected logits shape (1, 86), got {logits.shape}"
        assert not torch.isnan(logits).any(), "Logits contain NaN values"
        assert not torch.isinf(logits).any(), "Logits contain Inf values"
        print(f"Forward pass completed successfully on {device}. Logits shape: {tuple(logits.shape)}")

        print("\n" + "=" * 60)
        print("All environment checks passed successfully!")
        print("=" * 60)
        return 0

    except Exception:
        print("\n[ERROR] Environment check failed:", file=sys.stderr)
        traceback.print_exc(file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())

