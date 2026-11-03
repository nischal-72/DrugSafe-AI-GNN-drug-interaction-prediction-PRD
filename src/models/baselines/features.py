"""Feature extraction and caching for baselines."""

import logging
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
import pandas as pd
from rdkit import Chem
from rdkit.Chem import AllChem, DataStructs
from scipy.sparse import csr_matrix, hstack
from sklearn.decomposition import PCA

logger = logging.getLogger(__name__)

_FP_CACHE: Dict[Tuple[str, int], Dict[str, Any]] = {}


def augment_symmetric_pairs(df: pd.DataFrame) -> pd.DataFrame:
    """Add swapped copies (drug2, drug1) for symmetric-class training rows.

    For rows where is_symmetric is True, creates duplicate rows with drug1 and drug2
    swapped, preserving the same label. Non-symmetric (directional) rows are untouched.
    """
    if "is_symmetric" not in df.columns or df.empty:
        return df.copy()

    sym_rows = df[df["is_symmetric"]].copy()
    if sym_rows.empty:
        return df.copy()

    swapped = sym_rows.copy()
    swapped["drug1_id"] = sym_rows["drug2_id"].values
    swapped["drug2_id"] = sym_rows["drug1_id"].values
    if "structure1_id" in sym_rows.columns and "structure2_id" in sym_rows.columns:
        swapped["structure1_id"] = sym_rows["structure2_id"].values
        swapped["structure2_id"] = sym_rows["structure1_id"].values

    return pd.concat([df, swapped], ignore_index=True)


def get_structure_smiles_map(data_dir: Union[str, Path] = "data") -> Dict[str, str]:
    """Load structure_id -> canonical_smiles mapping from drugs.parquet or drugs.csv."""
    p_parq = Path(data_dir) / "processed" / "drugs.parquet"
    p_csv = Path(data_dir) / "processed" / "drugs.csv"
    if p_parq.is_file():
        drugs_df = pd.read_parquet(p_parq)
    elif p_csv.is_file():
        drugs_df = pd.read_csv(p_csv)
    else:
        raise FileNotFoundError(f"Neither {p_parq} nor {p_csv} found.")

    smiles_col = "canonical_smiles" if "canonical_smiles" in drugs_df.columns else "smiles"
    struct_map = (
        drugs_df.drop_duplicates(subset=["structure_id"])
        .set_index("structure_id")[smiles_col]
        .to_dict()
    )
    return struct_map


def compute_morgan_fingerprints(
    structure_smiles: Dict[str, str],
    n_bits: int = 2048,
    radius: int = 2,
    cache_path: Optional[Union[str, Path]] = None,
) -> Dict[str, Tuple[Any, np.ndarray]]:
    """Compute and cache Morgan fingerprints for each unique structure.

    Returns dict mapping structure_id -> (rdkit_bitvect, numpy_bool_array).
    """
    # Cache key includes structure keys fingerprint to prevent cross-dataset collisions
    first_keys = tuple(sorted(structure_smiles.keys())[:3])
    cache_key = (str(cache_path), n_bits, len(structure_smiles), first_keys)
    if cache_key in _FP_CACHE:
        return _FP_CACHE[cache_key]

    fps: Dict[str, Tuple[Any, np.ndarray]] = {}
    for sid, smi in structure_smiles.items():
        mol = Chem.MolFromSmiles(smi)
        if mol is None:
            raise ValueError(f"Failed to parse SMILES for structure {sid}: {smi}")
        bv = AllChem.GetMorganFingerprintAsBitVect(mol, radius=radius, nBits=n_bits)
        arr = np.zeros(n_bits, dtype=np.float32)
        DataStructs.ConvertToNumpyArray(bv, arr)
        fps[sid] = (bv, arr)

    _FP_CACHE[cache_key] = fps
    return fps


def build_pair_morgan_features(
    df: pd.DataFrame,
    fps: Dict[str, Tuple[Any, np.ndarray]],
    n_bits: int = 2048,
) -> csr_matrix:
    """Build order-aware concatenated pair features [fp1, fp2] as scipy CSR float32.

    Never creates a dense N x (2*n_bits) matrix in memory.
    """
    n_samples = len(df)
    if n_samples == 0:
        return csr_matrix((0, 2 * n_bits), dtype=np.float32)

    s1_ids = df["structure1_id"].values
    s2_ids = df["structure2_id"].values

    # Pre-extract arrays
    arr1 = np.vstack([fps[s][1] for s in s1_ids])
    arr2 = np.vstack([fps[s][1] for s in s2_ids])

    csr1 = csr_matrix(arr1, dtype=np.float32)
    csr2 = csr_matrix(arr2, dtype=np.float32)

    return hstack([csr1, csr2], format="csr", dtype=np.float32)


class DeepDDIPreprocessor:
    """DeepDDI-style structural similarity profiler and PCA projector.

    Reference set and PCA are fitted strictly on TRAIN structures.
    """

    def __init__(self, n_components: int = 50, seed: int = 42):
        self.n_components = n_components
        self.seed = seed
        self.ref_structures: List[str] = []
        self.ref_fps: List[Any] = []
        self.ref_idx_map: Dict[str, int] = {}
        self.pca: Optional[PCA] = None
        self.cached_projections: Dict[str, np.ndarray] = {}

    def fit(
        self,
        train_df: pd.DataFrame,
        fps: Dict[str, Tuple[Any, np.ndarray]],
    ) -> "DeepDDIPreprocessor":
        """Fit reference set and PCA on train structures only."""
        train_s1 = set(train_df["structure1_id"])
        train_s2 = set(train_df["structure2_id"])
        self.ref_structures = sorted(list(train_s1 | train_s2))
        self.ref_idx_map = {sid: idx for idx, sid in enumerate(self.ref_structures)}
        self.ref_fps = [fps[sid][0] for sid in self.ref_structures]

        m_ref = len(self.ref_structures)
        if m_ref == 0:
            raise ValueError("Training DataFrame contains no structures.")

        # Compute similarity matrix for reference structures against each other
        v_train = np.zeros((m_ref, m_ref), dtype=np.float32)
        for i, sid in enumerate(self.ref_structures):
            sims = DataStructs.BulkTanimotoSimilarity(self.ref_fps[i], self.ref_fps)
            sims = np.array(sims, dtype=np.float32)
            # Zero the self-similarity entry
            sims[i] = 0.0
            v_train[i] = sims

        n_comp = min(self.n_components, m_ref, v_train.shape[1])
        self.pca = PCA(n_components=n_comp, random_state=self.seed)
        self.pca.fit(v_train)

        # Cache projections for ref structures
        transformed = self.pca.transform(v_train)
        # Pad to n_components if n_comp < self.n_components
        if n_comp < self.n_components:
            pad = np.zeros((m_ref, self.n_components - n_comp), dtype=np.float32)
            transformed = np.hstack([transformed, pad])

        for i, sid in enumerate(self.ref_structures):
            self.cached_projections[sid] = transformed[i].astype(np.float32)

        return self

    def transform_structure(
        self,
        sid: str,
        fps: Dict[str, Tuple[Any, np.ndarray]],
    ) -> np.ndarray:
        """Compute 50-dim PCA representation for a single structure."""
        if sid in self.cached_projections:
            return self.cached_projections[sid]

        if self.pca is None or not self.ref_fps:
            raise RuntimeError("DeepDDIPreprocessor is not fitted.")

        bv = fps[sid][0]
        sims = DataStructs.BulkTanimotoSimilarity(bv, self.ref_fps)
        sims = np.array(sims, dtype=np.float32)

        # Zero self-similarity if structure is in the reference set
        if sid in self.ref_idx_map:
            sims[self.ref_idx_map[sid]] = 0.0

        proj = self.pca.transform(sims.reshape(1, -1))[0].astype(np.float32)
        if len(proj) < self.n_components:
            pad = np.zeros(self.n_components - len(proj), dtype=np.float32)
            proj = np.concatenate([proj, pad])

        self.cached_projections[sid] = proj
        return proj

    def transform_pairs(
        self,
        df: pd.DataFrame,
        fps: Dict[str, Tuple[Any, np.ndarray]],
    ) -> np.ndarray:
        """Build pair features by concatenating the two PCA vectors."""
        n_samples = len(df)
        if n_samples == 0:
            return np.zeros((0, 2 * self.n_components), dtype=np.float32)

        s1_ids = df["structure1_id"].values
        s2_ids = df["structure2_id"].values

        p1 = np.vstack([self.transform_structure(sid, fps) for sid in s1_ids])
        p2 = np.vstack([self.transform_structure(sid, fps) for sid in s2_ids])

        return np.hstack([p1, p2]).astype(np.float32)
