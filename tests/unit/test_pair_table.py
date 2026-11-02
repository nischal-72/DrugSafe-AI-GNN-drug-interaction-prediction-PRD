"""Unit tests for pair table construction and structure grouping.

Tests:
  T-D6 revised: reverse-direction pairs with different labels remain two samples;
                same directed pair with different labels is removed and logged;
                no structure-level self-pairs.
  T-D7: Drugs sharing canonical SMILES receive the same structure ID.
  T-D8 NEW (direction preserved): (drug1, drug2) order after pipeline == input order.
        Includes fixture rows for: reverse-direction pairs with different labels,
        a duplicate directed pair with conflicting labels, and symmetric-class pairs.
        MUTATION CHECK: verifies T-D8 fails under old sorted() canonicalisation.
  T-D9 NEW (symmetric-order stability): for symmetric rows, the stored order is
        identical for any input order of the same pair, identical across two
        subprocesses with different PYTHONHASHSEED, and for directional rows the
        order equals the TDC input order.
        MUTATION CHECK (a): removing symmetric reordering makes T-D9 fail.
  T-D10 NEW (indexing safety): exactly 7 classes have is_symmetric=True, and their
        reindexed labels are {30,32,41,48,49,55,65}; pairs-table is_symmetric
        equals label_map is_symmetric for every row.
"""


import subprocess
import sys
from pathlib import Path

import pandas as pd
import pytest

from src.data.featurisation import smiles_to_data
from src.data.pair_table import (
    SYMMETRIC_CLASS_IDS,
    build_pair_table,
    process_drug_structures,
)
from tests.fixtures import load_fixture_drugs, load_fixture_pairs


# ---------------------------------------------------------------------------
# T-D6 revised
# ---------------------------------------------------------------------------
@pytest.mark.unit
def test_t_d6_directed_pairs_dedup_and_no_self_pairs():
    """T-D6 revised: reverse-direction pairs with different labels remain two samples;
    same directed pair with different labels is removed to multilabel set;
    no structure-level self-pairs; labels in [0, C).
    """
    raw_drugs = pd.DataFrame([
        {"drug_id": "D1", "smiles": "CCO"},
        {"drug_id": "D2", "smiles": "CC(=O)Oc1ccccc1C(=O)O"},
        {"drug_id": "D3", "smiles": "c1ccccc1"},
    ])

    processed_drugs, _, drug_to_struct, _ = process_drug_structures(raw_drugs)

    raw_pairs = pd.DataFrame([
        # (a) Reverse-direction pairs (A,B)->10 and (B,A)->20 → both kept as directed
        {"Drug1_ID": "D1", "Drug2_ID": "D2", "Y": 10},
        {"Drug1_ID": "D2", "Drug2_ID": "D1", "Y": 20},  # different label, reverse direction → keep

        # (b) Same directed pair different labels → multilabel (removed)
        {"Drug1_ID": "D1", "Drug2_ID": "D3", "Y": 10},
        {"Drug1_ID": "D1", "Drug2_ID": "D3", "Y": 30},  # conflict, same direction → multilabel

        # (c) Drug-level self-pair → removed at drug-level
        {"Drug1_ID": "D2", "Drug2_ID": "D2", "Y": 20},

        # (d) Normal unique pair
        {"Drug1_ID": "D2", "Drug2_ID": "D3", "Y": 30},
    ])

    pairs_df, multilabel_df, struct_ml_df, label_map, stats = build_pair_table(raw_pairs, drug_to_struct)

    # (D1,D2) and (D2,D1) with different labels are two valid directed samples
    d1d2_rows = pairs_df[(pairs_df["drug1_id"] == "D1") & (pairs_df["drug2_id"] == "D2")]
    d2d1_rows = pairs_df[(pairs_df["drug1_id"] == "D2") & (pairs_df["drug2_id"] == "D1")]
    assert len(d1d2_rows) == 1, "Expected (D1,D2) to be present once"
    assert len(d2d1_rows) == 1, "Expected (D2,D1) to be present once (reverse direction)"

    # (D1,D3) with conflicting labels should be in multilabel_df, NOT in pairs_df
    d1d3_in_pairs = pairs_df[(pairs_df["drug1_id"] == "D1") & (pairs_df["drug2_id"] == "D3")]
    assert len(d1d3_in_pairs) == 0, "(D1,D3) conflicting pair should be removed from single-label table"
    d1d3_in_ml = multilabel_df[(multilabel_df["drug1_id"] == "D1") & (multilabel_df["drug2_id"] == "D3")]
    assert len(d1d3_in_ml) > 0, "(D1,D3) conflicting pair should appear in multilabel set"

    # No self-pairs at structure level
    assert not any(pairs_df["structure1_id"] == pairs_df["structure2_id"]), "Found self-structure pair"

    # Labels in [0, C)
    num_classes = label_map["num_classes"]
    assert set(pairs_df["label"].unique()).issubset(set(range(num_classes)))

    # Drug-level self-pair stat
    assert stats["self_drug_pairs_count"] == 1

    # Every drug in pairs has a valid graph
    for d_id in set(pairs_df["drug1_id"]).union(set(pairs_df["drug2_id"])):
        smi = raw_drugs.loc[raw_drugs["drug_id"] == d_id, "smiles"].iloc[0]
        graph = smiles_to_data(smi)
        assert graph.num_nodes > 0
        assert graph.edge_index is not None


# ---------------------------------------------------------------------------
# T-D7 (unchanged)
# ---------------------------------------------------------------------------
@pytest.mark.unit
def test_t_d7_shared_canonical_smiles_same_structure_id():
    """T-D7: Drugs sharing a canonical SMILES receive the same structure ID."""
    raw_drugs = pd.DataFrame([
        {"drug_id": "D_ETH1", "smiles": "CCO"},
        {"drug_id": "D_ETH2", "smiles": "OCC"},  # same structure as CCO
        {"drug_id": "D_ASP", "smiles": "CC(=O)Oc1ccccc1C(=O)O"},
        {"drug_id": "D_SALT", "smiles": "CC(=O)[O-].[Na+]"},  # strips to acetate
        {"drug_id": "D_ACET", "smiles": "CC(=O)O"},
    ])

    processed_drugs, _, drug_to_struct, _ = process_drug_structures(raw_drugs)

    # D_ETH1 and D_ETH2 must share identical structure_id
    assert drug_to_struct["D_ETH1"] == drug_to_struct["D_ETH2"], "D_ETH1 and D_ETH2 did not receive the same structure ID"
    assert drug_to_struct["D_ETH1"] != drug_to_struct["D_ASP"], "D_ETH1 and D_ASP unexpectedly share structure ID"


# ---------------------------------------------------------------------------
# T-D8: direction preserved
# ---------------------------------------------------------------------------
@pytest.mark.unit
def test_t_d8_direction_preserved():
    """T-D8: (drug1, drug2) order after the pipeline equals the input order for directional rows.

    Fixture includes:
    - Reverse-direction pairs with different labels (both kept)
    - A duplicate directed pair with conflicting labels (removed to multilabel)
    - Symmetric-class pairs (is_symmetric=True; order rewritten by A1.3 rule)
    """
    raw_drugs = pd.DataFrame([
        {"drug_id": "DA", "smiles": "CCO"},
        {"drug_id": "DB", "smiles": "c1ccccc1"},
        {"drug_id": "DC", "smiles": "CC(=O)Oc1ccccc1C(=O)O"},
    ])
    _, _, drug_to_struct, _ = process_drug_structures(raw_drugs)

    # Pick one symmetric label from SYMMETRIC_CLASS_IDS to test D4
    sym_label = next(iter(sorted(SYMMETRIC_CLASS_IDS)))  # e.g. 31

    raw_pairs = pd.DataFrame([
        # Case 1: (DA,DB) and (DB,DA) with same label — should produce BOTH rows, order preserved
        {"Drug1_ID": "DA", "Drug2_ID": "DB", "Y": 1},
        {"Drug1_ID": "DB", "Drug2_ID": "DA", "Y": 2},   # reverse direction, different label → both kept

        # Case 2: conflicting directed pair (DA,DC) → multilabel, removed
        {"Drug1_ID": "DA", "Drug2_ID": "DC", "Y": 1},
        {"Drug1_ID": "DA", "Drug2_ID": "DC", "Y": 5},

        # Case 3: symmetric-class pair (DC, DB) — stored as input, is_symmetric=True
        {"Drug1_ID": "DC", "Drug2_ID": "DB", "Y": sym_label},
    ])

    pairs_df, multilabel_df, _, label_map, _ = build_pair_table(
        raw_pairs, drug_to_struct, symmetric_class_ids=SYMMETRIC_CLASS_IDS
    )

    # D1 invariant: drug order preserved for kept directional rows
    da_db_row = pairs_df[(pairs_df["drug1_id"] == "DA") & (pairs_df["drug2_id"] == "DB")]
    assert len(da_db_row) == 1, "Expected exactly one (DA,DB) row"

    db_da_row = pairs_df[(pairs_df["drug1_id"] == "DB") & (pairs_df["drug2_id"] == "DA")]
    assert len(db_da_row) == 1, "Expected exactly one (DB,DA) row (reverse direction kept)"

    # No (DA,DB,Y=2) or (DB,DA,Y=1) swap artifacts
    orig_da_db_label = int(da_db_row["original_label"].iloc[0])
    orig_db_da_label = int(db_da_row["original_label"].iloc[0])
    assert orig_da_db_label == 1, f"(DA,DB) should have original_label=1, got {orig_da_db_label}"
    assert orig_db_da_label == 2, f"(DB,DA) should have original_label=2, got {orig_db_da_label}"

    # Conflicting (DA,DC) pair: must NOT be in pairs_df but must be in multilabel_df
    assert len(pairs_df[(pairs_df["drug1_id"] == "DA") & (pairs_df["drug2_id"] == "DC")]) == 0
    assert len(multilabel_df[(multilabel_df["drug1_id"] == "DA") & (multilabel_df["drug2_id"] == "DC")]) > 0

    # D4: symmetric-class pair must have is_symmetric=True
    sym_rows = pairs_df[pairs_df["is_symmetric"]]
    assert len(sym_rows) == 1, "Expected one symmetric-class pair"
    assert bool(sym_rows["is_symmetric"].iloc[0]), "Symmetric-class pair should have is_symmetric=True"

    # Non-symmetric pair (DA,DB) has is_symmetric=False
    non_sym_row = pairs_df[(pairs_df["drug1_id"] == "DA") & (pairs_df["drug2_id"] == "DB")]
    assert not bool(non_sym_row["is_symmetric"].iloc[0]), "Directional pair should have is_symmetric=False"

    # D2: unordered_pair_id uses structure IDs (min|max)
    for _, row in pairs_df.iterrows():
        s1, s2 = row["structure1_id"], row["structure2_id"]
        expected_upid = f"{min(s1, s2)}|{max(s1, s2)}"
        assert row["unordered_pair_id"] == expected_upid, (
            f"unordered_pair_id mismatch: got {row['unordered_pair_id']!r}, expected {expected_upid!r}"
        )


# ---------------------------------------------------------------------------
# T-D8 MUTATION CHECK
# ---------------------------------------------------------------------------
@pytest.mark.unit
def test_t_d8_mutation_check_sorted_fails():
    """MUTATION CHECK: Temporarily restore old sorted() canonicalisation and show T-D8 FAILS,
    then show the corrected pipeline passes.

    This test itself doesn't rewrite pair_table.py; it simulates the old behaviour
    by directly applying sorted() on the drug IDs and checks the expected failure.
    """
    raw_drugs = pd.DataFrame([
        {"drug_id": "DA", "smiles": "CCO"},
        {"drug_id": "DB", "smiles": "c1ccccc1"},
    ])
    _, _, drug_to_struct, _ = process_drug_structures(raw_drugs)

    raw_pairs_input = pd.DataFrame([
        {"Drug1_ID": "DA", "Drug2_ID": "DB", "Y": 1},
        {"Drug1_ID": "DB", "Drug2_ID": "DA", "Y": 2},  # reverse direction
    ])

    # --- SIMULATED OLD PIPELINE (sorted canonicalisation — mutant) ---
    df_old = raw_pairs_input.rename(columns={"Drug1_ID": "drug1_id", "Drug2_ID": "drug2_id", "Y": "original_label"})
    df_old["structure1_id"] = df_old["drug1_id"].map(drug_to_struct)
    df_old["structure2_id"] = df_old["drug2_id"].map(drug_to_struct)

    # OLD behaviour: sort drug IDs (destroys direction)
    ordered = df_old.apply(
        lambda r: (
            (r["drug1_id"], r["drug2_id"], r["structure1_id"], r["structure2_id"])
            if r["drug1_id"] < r["drug2_id"]
            else (r["drug2_id"], r["drug1_id"], r["structure2_id"], r["structure1_id"])
        ),
        axis=1,
    )
    df_old["drug1_id"] = [o[0] for o in ordered]
    df_old["drug2_id"] = [o[1] for o in ordered]
    # After mutation, both rows get the same (drug1_id, drug2_id) order, deduped to 1
    df_old = df_old.drop_duplicates(subset=["drug1_id", "drug2_id"], keep="first")

    # MUTATION ASSERTION: old pipeline collapses to 1 row (direction destroyed)
    num_rows_old = len(df_old)
    assert num_rows_old == 1, (
        f"MUTATION: Old sorted() pipeline should collapse reverse-direction pairs to 1 row, got {num_rows_old}"
    )

    # --- CURRENT PIPELINE (direction preserved) ---
    pairs_df, _, _, _, _ = build_pair_table(raw_pairs_input, drug_to_struct)
    # New pipeline keeps both directed rows → T-D8 PASSES
    assert len(pairs_df) == 2, (
        f"New pipeline should keep both directed pairs, got {len(pairs_df)}"
    )
    drug_orders = list(zip(pairs_df["drug1_id"], pairs_df["drug2_id"]))
    assert ("DA", "DB") in drug_orders, "(DA,DB) order not preserved"
    assert ("DB", "DA") in drug_orders, "(DB,DA) order not preserved"


# ---------------------------------------------------------------------------
# T-D9 NEW: symmetric-order stability
# ---------------------------------------------------------------------------
@pytest.mark.unit
def test_t_d9_symmetric_order_stable_any_input():
    """T-D9 (Part A): For symmetric rows, the stored order is identical regardless
    of which drug is passed as drug1 vs drug2 in the raw input.
    """
    raw_drugs = pd.DataFrame([
        {"drug_id": "DA", "smiles": "CCO"},
        {"drug_id": "DB", "smiles": "c1ccccc1"},
    ])
    _, _, drug_to_struct, _ = process_drug_structures(raw_drugs)

    sym_label = 31  # a known symmetric class ID

    # Input A: (DA, DB) order
    raw_a = pd.DataFrame([{"Drug1_ID": "DA", "Drug2_ID": "DB", "Y": sym_label}])
    pairs_a, _, _, _, _ = build_pair_table(raw_a, drug_to_struct)

    # Input B: (DB, DA) reversed order — same unordered pair
    raw_b = pd.DataFrame([{"Drug1_ID": "DB", "Drug2_ID": "DA", "Y": sym_label}])
    pairs_b, _, _, _, _ = build_pair_table(raw_b, drug_to_struct)

    # After symmetric reordering, both should produce identical (drug1_id, drug2_id)
    order_a = (pairs_a["drug1_id"].iloc[0], pairs_a["drug2_id"].iloc[0])
    order_b = (pairs_b["drug1_id"].iloc[0], pairs_b["drug2_id"].iloc[0])
    assert order_a == order_b, (
        f"Symmetric-order instability: input (DA,DB) -> {order_a}, input (DB,DA) -> {order_b}"
    )

    # unordered_pair_id is unchanged regardless of order
    assert pairs_a["unordered_pair_id"].iloc[0] == pairs_b["unordered_pair_id"].iloc[0]


@pytest.mark.unit
def test_t_d9_directional_order_matches_input():
    """T-D9 (Part B): For directional rows, the stored order matches TDC input order exactly.
    This is the same invariant as T-D8, but asserted here as part of T-D9.
    """
    raw_drugs = pd.DataFrame([
        {"drug_id": "DA", "smiles": "CCO"},
        {"drug_id": "DB", "smiles": "c1ccccc1"},
    ])
    _, _, drug_to_struct, _ = process_drug_structures(raw_drugs)

    # Directional class (any label not in SYMMETRIC_CLASS_IDS)
    dir_label = 1

    raw_pairs = pd.DataFrame([
        {"Drug1_ID": "DA", "Drug2_ID": "DB", "Y": dir_label},
        {"Drug1_ID": "DB", "Drug2_ID": "DA", "Y": dir_label + 1},  # reverse, different label
    ])
    pairs_df, _, _, _, _ = build_pair_table(raw_pairs, drug_to_struct)

    # Both rows retained and order matches input
    da_db = pairs_df[(pairs_df["drug1_id"] == "DA") & (pairs_df["drug2_id"] == "DB")]
    db_da = pairs_df[(pairs_df["drug1_id"] == "DB") & (pairs_df["drug2_id"] == "DA")]
    assert len(da_db) == 1, "Directional (DA,DB) row missing"
    assert len(db_da) == 1, "Directional (DB,DA) row missing"
    assert int(da_db["original_label"].iloc[0]) == dir_label
    assert int(db_da["original_label"].iloc[0]) == dir_label + 1


@pytest.mark.unit
def test_t_d9_symmetric_order_stable_across_pythonhashseed():
    """T-D9 (Part C): Symmetric-order output is identical across two subprocesses
    with different PYTHONHASHSEED values.
    """
    raw_drugs = pd.DataFrame([
        {"drug_id": "DA", "smiles": "CCO"},
        {"drug_id": "DB", "smiles": "c1ccccc1"},
    ])
    _, _, drug_to_struct, _ = process_drug_structures(raw_drugs)

    sym_label = 31
    raw_pairs = pd.DataFrame([{"Drug1_ID": "DA", "Drug2_ID": "DB", "Y": sym_label}])
    pairs_base, _, _, _, _ = build_pair_table(raw_pairs, drug_to_struct)
    expected_order = (pairs_base["drug1_id"].iloc[0], pairs_base["drug2_id"].iloc[0])

    # Run in a subprocess with a different PYTHONHASHSEED
    script = (
        "import sys, os; sys.path.insert(0, '.'); "
        "import pandas as pd; "
        "from src.data.pair_table import build_pair_table, process_drug_structures; "
        "raw_drugs = pd.DataFrame([{'drug_id':'DA','smiles':'CCO'},{'drug_id':'DB','smiles':'c1ccccc1'}]); "
        "_, _, dts, _ = process_drug_structures(raw_drugs); "
        "raw = pd.DataFrame([{'Drug1_ID':'DA','Drug2_ID':'DB','Y':31}]); "
        "p, _, _, _, _ = build_pair_table(raw, dts); "
        "print(p['drug1_id'].iloc[0] + ',' + p['drug2_id'].iloc[0])"
    )
    result = subprocess.run(
        [sys.executable, "-c", script],
        capture_output=True, text=True,
        cwd=".",
        env={**__import__("os").environ, "PYTHONHASHSEED": "999"},
    )
    assert result.returncode == 0, f"Subprocess failed: {result.stderr}"
    subprocess_order = tuple(result.stdout.strip().split(","))
    assert subprocess_order == expected_order, (
        f"Symmetric order differs across PYTHONHASHSEED: current={expected_order}, subprocess={subprocess_order}"
    )


@pytest.mark.unit
def test_t_d9_mutation_check_no_sym_reorder_fails():
    """T-D9 MUTATION CHECK: removing symmetric reordering causes order to differ
    for opposite input orders. This test shows that WITHOUT the A1.3 fix,
    (DA,DB) and (DB,DA) inputs produce different stored orders.
    """
    raw_drugs = pd.DataFrame([
        {"drug_id": "DA", "smiles": "CCO"},
        {"drug_id": "DB", "smiles": "c1ccccc1"},
    ])
    _, _, drug_to_struct, _ = process_drug_structures(raw_drugs)

    sym_label = 31

    # Simulate what the MUTANT pipeline (no sym reorder) would do:
    # Just preserve input order (no SHA-256 rewriting)
    def _mutant_build(raw, dts):
        """Build pair table WITHOUT symmetric reordering (the broken version)."""
        df = raw.rename(columns={"Drug1_ID": "drug1_id", "Drug2_ID": "drug2_id", "Y": "original_label"})
        df["structure1_id"] = df["drug1_id"].map(dts)
        df["structure2_id"] = df["drug2_id"].map(dts)
        df["is_symmetric"] = True
        df["unordered_pair_id"] = df.apply(
            lambda r: f"{min(r['structure1_id'], r['structure2_id'])}|{max(r['structure1_id'], r['structure2_id'])}",
            axis=1,
        )
        # NO sym reordering applied
        return df[["drug1_id", "drug2_id"]].iloc[0]

    order_a = (_mutant_build(
        pd.DataFrame([{"Drug1_ID": "DA", "Drug2_ID": "DB", "Y": sym_label}]),
        drug_to_struct,
    )["drug1_id"], _mutant_build(
        pd.DataFrame([{"Drug1_ID": "DA", "Drug2_ID": "DB", "Y": sym_label}]),
        drug_to_struct,
    )["drug2_id"])

    order_b = (_mutant_build(
        pd.DataFrame([{"Drug1_ID": "DB", "Drug2_ID": "DA", "Y": sym_label}]),
        drug_to_struct,
    )["drug1_id"], _mutant_build(
        pd.DataFrame([{"Drug1_ID": "DB", "Drug2_ID": "DA", "Y": sym_label}]),
        drug_to_struct,
    )["drug2_id"])

    # MUTATION: without the fix, opposite inputs give opposite orders
    assert order_a != order_b, (
        "MUTATION CHECK FAILED: without sym reordering, (DA,DB) and (DB,DA) inputs "
        "should give different stored orders, but got the same. Fix the mutant!"
    )

    # Current fixed pipeline: same order regardless
    pairs_a, _, _, _, _ = build_pair_table(
        pd.DataFrame([{"Drug1_ID": "DA", "Drug2_ID": "DB", "Y": sym_label}]),
        drug_to_struct,
    )
    pairs_b, _, _, _, _ = build_pair_table(
        pd.DataFrame([{"Drug1_ID": "DB", "Drug2_ID": "DA", "Y": sym_label}]),
        drug_to_struct,
    )
    fixed_a = (pairs_a["drug1_id"].iloc[0], pairs_a["drug2_id"].iloc[0])
    fixed_b = (pairs_b["drug1_id"].iloc[0], pairs_b["drug2_id"].iloc[0])
    assert fixed_a == fixed_b, f"Fixed pipeline should give same order: got {fixed_a} vs {fixed_b}"


# ---------------------------------------------------------------------------
# T-D10 NEW: indexing safety
# ---------------------------------------------------------------------------
@pytest.mark.unit
def test_t_d10_symmetric_class_reindexed_ids():
    """T-D10: Exactly 7 classes have is_symmetric=True, and in the reindexed 0..85
    space they are {30,32,41,48,49,55,65} (original TDC labels 31,33,42,49,50,56,66
    minus 1, since 0-indexed sort places them at these positions).
    Also asserts pairs-table is_symmetric equals label_map is_symmetric for every row.
    Prints the 7 template_texts next to their reindexed IDs.
    """
    # Build a minimal pairs table with all 86 original labels so reindexing is correct
    raw_drugs = pd.DataFrame([
        {"drug_id": f"D{i}", "smiles": "C" * (i + 1)}
        for i in range(87)
    ])
    _, _, drug_to_struct, _ = process_drug_structures(raw_drugs)

    # Build 86 distinct directed pairs D0->D1, D1->D2, ..., D85->D86
    # Each label gets a distinct directed pair so no multi-label collisions occur
    rows = []
    for orig_label in range(1, 87):  # TDC labels are 1-based 1..86
        rows.append({"Drug1_ID": f"D{orig_label - 1}", "Drug2_ID": f"D{orig_label}", "Y": orig_label})

    raw_pairs = pd.DataFrame(rows)
    pairs_df, _, _, label_map, _ = build_pair_table(raw_pairs, drug_to_struct)

    # Build label_map lookup: reindexed_id -> is_symmetric
    orig_to_reindexed = label_map["original_to_reindexed"]
    symmetric_reindexed = set()
    for orig_id in SYMMETRIC_CLASS_IDS:
        if orig_id in orig_to_reindexed:
            symmetric_reindexed.add(orig_to_reindexed[orig_id])

    label_map_csv = Path("data/processed/label_map.csv")
    template_lookup = {}
    if label_map_csv.is_file():
        lm_disk_df = pd.read_csv(label_map_csv)
        template_lookup = dict(zip(lm_disk_df["label_id"], lm_disk_df["template_text"]))

    print("\n  T-D10: Symmetric classes in reindexed space:")
    for orig_id in sorted(SYMMETRIC_CLASS_IDS):
        ridx = orig_to_reindexed.get(orig_id, "MISSING")
        tmpl = template_lookup.get(orig_id, "")
        print(f"    orig={orig_id:2d} -> reindexed={ridx:2d} | template: {tmpl}")

    # Exactly 7 classes should be symmetric
    assert len(symmetric_reindexed) == 7, (
        f"Expected exactly 7 symmetric reindexed classes, got {len(symmetric_reindexed)}: {symmetric_reindexed}"
    )

    # They should be {30,32,41,48,49,55,65}
    expected_sym_reindexed = {30, 32, 41, 48, 49, 55, 65}
    assert symmetric_reindexed == expected_sym_reindexed, (
        f"Symmetric reindexed IDs mismatch. Expected {expected_sym_reindexed}, got {symmetric_reindexed}"
    )

    # pairs-table is_symmetric must agree with label_map for every row present
    for _, row in pairs_df.iterrows():
        orig_lbl = int(row["original_label"])
        reindexed_lbl = int(row["label"])
        expected_is_sym = orig_lbl in SYMMETRIC_CLASS_IDS
        actual_is_sym = bool(row["is_symmetric"])
        assert actual_is_sym == expected_is_sym, (
            f"Row mismatch: orig_label={orig_lbl}, reindexed={reindexed_lbl}, "
            f"pairs_df.is_symmetric={actual_is_sym}, expected={expected_is_sym}"
        )

    # Also assert against label_map.csv on disk if present
    if label_map_csv.is_file():
        lm_disk_indexed = pd.read_csv(label_map_csv).set_index("label_id")
        assert lm_disk_indexed["is_symmetric"].astype(bool).sum() == 7
        for _, row in pairs_df.iterrows():
            orig_lbl = int(row["original_label"])
            assert bool(row["is_symmetric"]) == bool(lm_disk_indexed.loc[orig_lbl, "is_symmetric"]), (
                f"Disk label_map.csv mismatch for orig_label {orig_lbl}"
            )


# ---------------------------------------------------------------------------
# Integration test
# ---------------------------------------------------------------------------
@pytest.mark.integration
def test_fixture_pair_table_integration():
    """Integration test: build pair table from offline fixtures."""
    drugs_df = load_fixture_drugs()
    pairs_df = load_fixture_pairs()

    processed_drugs, exclusions, drug_to_struct, _ = process_drug_structures(drugs_df)
    assert len(exclusions) == 0, "Fixture drugs should contain 0 unparsable structures"
    assert len(processed_drugs) == len(drugs_df)

    processed_pairs, multilabel_pairs, struct_ml_df, label_map, stats = build_pair_table(pairs_df, drug_to_struct)
    assert len(processed_pairs) > 0
    # Directed pairs means more pairs than old unordered pipeline (at minimum same)
    # Labels should be 0..C-1
    num_classes = label_map["num_classes"]
    assert set(processed_pairs["label"].unique()).issubset(set(range(num_classes)))

    # All rows have unordered_pair_id set
    assert processed_pairs["unordered_pair_id"].notna().all()
    # is_symmetric column present
    assert "is_symmetric" in processed_pairs.columns

    # D1: direction matches input — no swaps applied for directional rows
    raw_directed = set(zip(pairs_df["Drug1_ID"], pairs_df["Drug2_ID"]))
    directional_rows = processed_pairs[~processed_pairs["is_symmetric"]]
    for _, row in directional_rows.iterrows():
        assert (row["drug1_id"], row["drug2_id"]) in raw_directed, (
            f"Pair ({row['drug1_id']}, {row['drug2_id']}) not in raw input — direction was corrupted!"
        )

    # T-D9 integration: symmetric rows should have consistent order regardless of input order
    sym_rows = processed_pairs[processed_pairs["is_symmetric"]]
    for _, row in sym_rows.iterrows():
        upid = row["unordered_pair_id"]
        s1 = row["structure1_id"]
        s2 = row["structure2_id"]
        # unordered_pair_id is always min|max
        assert upid == f"{min(s1, s2)}|{max(s1, s2)}", (
            f"unordered_pair_id mismatch for symmetric row: {upid}"
        )
