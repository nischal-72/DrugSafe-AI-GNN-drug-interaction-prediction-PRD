"""Offline fixtures for the BC-1 verification tests (no data/, no checkpoints, no network)."""

from pathlib import Path

import pandas as pd

from src.verify.evidence import RecordStore, load_categories
from src.verify.normalise import Normaliser

ROOT = Path(__file__).resolve().parents[2]
CATEGORIES = load_categories(ROOT / "configs" / "effect_categories.csv")
CATEGORY_NAMES = sorted(CATEGORIES["effect_category"].unique())

IB, AP, WA, AS, FL, SI = "DB01050", "DB06605", "DB00682", "DB00945", "DB00196", "DB00641"
LITHIUM_CATION, LITHIUM_CARBONATE = "DB01356", "DB14507"

NAMES = pd.DataFrame([
    {"drugbank_id": IB, "canonical_name": "Ibuprofen", "synonyms": ["Brufen"], "brand_names": ["Advil", "Motrin"]},
    {"drugbank_id": AP, "canonical_name": "Apixaban", "synonyms": [], "brand_names": ["Eliquis"]},
    {"drugbank_id": WA, "canonical_name": "Warfarin", "synonyms": ["Warfarine"], "brand_names": ["Coumadin"]},
    {"drugbank_id": AS, "canonical_name": "Acetylsalicylic acid", "synonyms": ["Aspirin"], "brand_names": []},
    {"drugbank_id": FL, "canonical_name": "Fluconazole", "synonyms": [], "brand_names": ["Diflucan"]},
    {"drugbank_id": SI, "canonical_name": "Simvastatin", "synonyms": [], "brand_names": ["Zocor"]},
    {"drugbank_id": LITHIUM_CATION, "canonical_name": "Lithium cation", "synonyms": ["Lithium"], "brand_names": []},
    {"drugbank_id": LITHIUM_CARBONATE, "canonical_name": "Lithium carbonate", "synonyms": ["Lithium"],
     "brand_names": []},
])
NAME_OF = dict(zip(NAMES.drugbank_id, NAMES.canonical_name))
SMILES = {
    IB: "CC(C)CC1=CC=C(C=C1)C(C)C(O)=O",
    AP: "COC1=CC=C(C=C1)N1N=C(C(N)=O)C2=C1C(=O)N(CC2)C1=CC=C(C=C1)N1CCCCC1=O",
    WA: "CC(=O)CC(C1=CC=CC=C1)C1=C(O)C2=CC=CC=C2OC1=O",
    AS: "CC(=O)OC1=CC=CC=C1C(O)=O",
    FL: "OC(CN1C=NC=N1)(CN1C=NC=N1)C1=C(F)C=C(F)C=C1",
    SI: "CCC(C)(C)C(=O)OC1CC(C)C=C2C=CC(C)C(CCC3CC(O)CC(=O)O3)C12",
}

# Directed records (#Drug1 -> #Drug2, reindexed label):
#   apixaban -> ibuprofen  5  anticoagulant_activity_increased (directional, as in the benchmark)
#   ibuprofen -> warfarin  52 antiplatelet_activity_increased (directional)
#   warfarin -> aspirin    65 bleeding_risk (symmetric)
#   fluconazole -> warfarin 46 metabolism_decreased (directional)
#   aspirin -> fluconazole  3 metabolism_increased (fixture only, for implication/opposite tests)
#   aspirin -> ibuprofen   51 "decrease the analgesic activities" (fixture only, imprecise category)
#   simvastatin: no records; listed (DrugBank id list, no effect) with fluconazole only
PAIRS = pd.DataFrame({"drug1_id": [AP, IB, WA, FL, AS, AS], "drug2_id": [IB, WA, AS, WA, FL, IB],
                      "label": [5, 52, 65, 46, 3, 51]})
MULTILABEL = pd.DataFrame({"drug1_id": [FL], "drug2_id": [WA], "label": [72]})
LISTED = pd.DataFrame({"drug_a": [AP, FL], "drug_b": [IB, SI]})  # unordered; AP-IB also has a TDC record


def normaliser(threshold: float = 88.0) -> Normaliser:
    return Normaliser(NAMES, threshold=threshold)


def store(exclude=(), listed=LISTED) -> RecordStore:
    return RecordStore(PAIRS, CATEGORIES, NAME_OF, MULTILABEL, exclude_drugs=exclude, listed=listed)
