# DrugSafe AI — Label Directionality Investigation

*Investigation Report for Phase A Milestone A1 (PRD Section 7.2 FR-A3)*

## Executive Summary
An exhaustive investigation of the 86 interaction classes in the TDC DrugBank benchmark was conducted. The investigation revealed that:
1. **79 out of 86 classes (91.86%) are directional**, representing **129,125 pairs (67.93%)** of the processed dataset.
2. Only **7 out of 86 classes (8.14%) are symmetric**, representing **60,974 pairs (32.07%)**.
3. In raw TDC data, `#Drug1` serves as the grammatical and biological subject (the precipitant/perpetrator drug), while `#Drug2` serves as the object (the victim/affected drug whose pharmacokinetic or pharmacodynamic profile is modified).
4. Canonical pair sorting (`min(id1, id2), max(id1, id2)`) in `src/data/pair_table.py` swaps drug positions whenever `Drug1_ID > Drug2_ID`, thereby inverting the semantic subject/object role for directional classes without updating the label.
5. In raw TDC, exactly **406 duplicate unordered pairs** exist:
   - **117 pairs** occur in both directions `(A, B)` and `(B, A)` with distinct labels.
   - **289 pairs** occur in the *exact same direction* `(A, B)` twice with distinct labels (representing multi-label biological phenomena).
   - Zero other bidirectional pairs exist in raw TDC.

---

## 1. Classification of the 86 TDC Label Templates

The 86 label templates retrieved via `tdc.utils.get_label_map(name='DrugBank', path='data/raw', task='DDI')` and stored in `data/processed/label_map.csv` were classified based on linguistic and pharmacological symmetry.

### Summary Statistics
| Category | Template Count | Percentage (%) | Dataset Pair Count | Pair Share (%) |
| --- | --- | --- | --- | --- |
| **Directional** | 79 | 91.86% | 129,125 | 67.93% |
| **Symmetric** | 7 | 8.14% | 60,974 | 32.07% |
| **Total** | 86 | 100.00% | 190,099 | 100.00% |

### The 7 Symmetric Classes
The 7 symmetric classes all follow the template:
*"The risk or severity of [Condition] can be increased when #Drug1 is combined with #Drug2."*
1. **Class 31**: Hypertension
2. **Class 33**: QTc prolongation
3. **Class 42**: Hyperkalemia
4. **Class 49**: Adverse effects (the single largest class in the dataset: 60,326 pairs, 31.73%)
5. **Class 50**: Heart failure
6. **Class 56**: Hypotension
7. **Class 66**: Bleeding

In these classes, both drugs synergistically elevate clinical risk; swapping `#Drug1` and `#Drug2` does not alter clinical interpretation.

### The 79 Directional Classes
All other 79 classes describe asymmetric pharmacokinetic (PK) or pharmacodynamic (PD) interactions:
- **Metabolism modulation**: *"The metabolism of #Drug2 can be decreased when combined with #Drug1."* (Class 47: 34,237 pairs, 18.01%)
- **Serum concentration**: *"The serum concentration of #Drug2 can be increased when it is combined with #Drug1."* (Class 73: 23,461 pairs, 12.34%)
- **Activity modulation**: *"#Drug1 may increase the photosensitizing activities of #Drug2."* (Class 1)
- **Clearance / Excretion**: *"#Drug1 may decrease the excretion rate of #Drug2 which could result in a higher serum level."* (Class 77)

In these classes, `#Drug1` is the **precipitant** (the enzyme inhibitor/inducer, displacing agent, or perpetrator), and `#Drug2` is the **object drug** (whose plasma level, half-life, or toxicity is altered).

---

## 2. Analysis of the 406 Conflicting Unordered Pairs

When raw TDC rows are grouped by unordered pair `{Drug1_ID, Drug2_ID}`, exactly 406 pairs have duplicate entries with different labels.

### Breakdown of the 406 Conflicts
- **Bidirectional Pairs (117 pairs):** In 117 cases, raw TDC contains both `(Drug_A, Drug_B)` with label $Y_1$ and `(Drug_B, Drug_A)` with label $Y_2$. These represent mutual or dual interactions where each drug affects the other differently.
- **Same-Direction Multi-Label Pairs (289 pairs):** In 289 cases, raw TDC contains `(Drug_A, Drug_B)` with label $Y_1$ and another row with the *identical ordered pair* `(Drug_A, Drug_B)` with label $Y_2$.

### 10 Concrete Examples from `data/processed/conflicts.csv`
| # | Pair | Order in Raw TDC | Label & Description | Interaction Type |
|---|---|---|---|---|
| 1 | (DB00091, DB00541) | (DB00541, DB00091)<br>(DB00091, DB00541) | **Y=47:** Metabolism of #Drug2 decreased with #Drug1<br>**Y=75:** Serum concentration of #Drug2 decreased with #Drug1 | Bidirectional (Reversed directions) |
| 2 | (DB00091, DB00997) | (DB00091, DB00997)<br>(DB00997, DB00091) | **Y=57:** #Drug1 may increase nephrotoxic activities of #Drug2<br>**Y=73:** Serum concentration of #Drug2 increased with #Drug1 | Bidirectional (Reversed directions) |
| 3 | (DB00091, DB09027) | (DB09027, DB00091)<br>(DB00091, DB09027) | **Y=73:** Serum concentration of #Drug2 increased with #Drug1<br>**Y=75:** Serum concentration of #Drug2 decreased with #Drug1 | Bidirectional (Reversed directions) |
| 4 | (DB00169, DB00997) | (DB00997, DB00169)<br>(DB00997, DB00169) | **Y=47:** Metabolism of #Drug2 decreased with #Drug1<br>**Y=73:** Serum concentration of #Drug2 increased with #Drug1 | Same Direction (Multi-label PK effect) |
| 5 | (DB00176, DB00541) | (DB00541, DB00176)<br>(DB00541, DB00176) | **Y=47:** Metabolism of #Drug2 decreased with #Drug1<br>**Y=73:** Serum concentration of #Drug2 increased with #Drug1 | Same Direction (Multi-label PK effect) |
| 6 | (DB00176, DB00997) | (DB00997, DB00176)<br>(DB00997, DB00176) | **Y=47:** Metabolism of #Drug2 decreased with #Drug1<br>**Y=73:** Serum concentration of #Drug2 increased with #Drug1 | Same Direction (Multi-label PK effect) |
| 7 | (DB00182, DB00327) | (DB00182, DB00327)<br>(DB00327, DB00182) | **Y=49:** Risk of adverse effects increased (#Drug1 combined #Drug2)<br>**Y=69:** #Drug1 may increase analgesic activities of #Drug2 | Bidirectional (Symmetric + Directional) |
| 8 | (DB00182, DB00921) | (DB00921, DB00182)<br>(DB00921, DB00182) | **Y=49:** Risk of adverse effects increased (#Drug1 combined #Drug2)<br>**Y=69:** #Drug1 may increase analgesic activities of #Drug2 | Same Direction (Symmetric + Directional) |
| 9 | (DB00182, DB00956) | (DB00182, DB00956)<br>(DB00956, DB00182) | **Y=49:** Risk of adverse effects increased (#Drug1 combined #Drug2)<br>**Y=69:** #Drug1 may increase analgesic activities of #Drug2 | Bidirectional (Symmetric + Directional) |
| 10 | (DB00182, DB01156) | (DB00182, DB01156)<br>(DB00182, DB01156) | **Y=47:** Metabolism of #Drug2 decreased with #Drug1<br>**Y=49:** Risk of adverse effects increased (#Drug1 combined #Drug2) | Same Direction (PK decrease + Adverse risk) |

### Key Insight on Examples 4, 5, 6, 8, 10
Notice that in Examples 4, 5, and 6, the exact same ordered pair `(DB00997, DB00169)` has both **Y=47** (*metabolism of Drug2 decreased by Drug1*) and **Y=73** (*serum concentration of Drug2 increased by Drug1*). Mechanistically, enzyme inhibition that slows metabolism of Drug2 directly causes Drug2's serum concentration to rise. These are not contradictions; they are multi-label co-occurring pharmacological consequences.

---

## 3. Impact of Pair Table ID Sorting (`src/data/pair_table.py`)

In `src/data/pair_table.py`:
```python
ordered_drug_ids = sorted([d1, d2])
drug1_id, drug2_id = ordered_drug_ids[0], ordered_drug_ids[1]
```
Whenever `d1 > d2` alphabetically:
1. `drug1_id` is assigned `d2`, and `drug2_id` is assigned `d1`.
2. The integer label $Y$ is left unchanged.
3. Because 67.93% of the dataset consists of directional interactions where `#Drug1` is the actor and `#Drug2` is the victim, swapping the columns inverts the biological assertion. For example, if Ketoconazole (`DB01026`) inhibits the metabolism of Midazolam (`DB00683`), sorted order makes `drug1_id = DB00683` and `drug2_id = DB01026`, incorrectly asserting that Midazolam inhibits the metabolism of Ketoconazole.

---

## 4. Architectural Options & Recommendation

### Option A: Retain Directed Input Tuples `(Drug1, Drug2)` with Unordered Split Boundaries (Recommended)
- **Design:**
  - Store pairs with their true directed order `(drug1_id, drug2_id, label)`.
  - Add an auxiliary column `canonical_pair_id = min(d1, d2) + "_" + max(d1, d2)`.
  - Split generators partition on `canonical_pair_id` (for S1) and on drug structure sets (for S2/S3). This guarantees zero cross-partition leakage: if `(A, B)` is in train, `(B, A)` can never leak into val or test.
  - The model interaction module is directed: $\mathbf{h}_{pair} = \text{MLP}([\mathbf{z}_1, \mathbf{z}_2, \mathbf{z}_1 - \mathbf{z}_2, \mathbf{z}_1 \odot \mathbf{z}_2])$, preserving the asymmetric role of actor vs. victim.
- **Pros:**
  - 100% faithful to biological reality.
  - Fixes the semantic inversion bug without complex label mappings.
  - Completely leak-free splits.
- **Cons:**
  - The 289 same-direction duplicate pairs require either multi-label treatment or deterministic single-label assignment.

### Option B: Symmetrize Directional Labels via Inverse Class Mapping
- **Design:**
  - Canonicalize `(min, max)`. If drugs are swapped, map the label to its inverse class (e.g. $Y \to Y^{-1}$).
- **Pros:**
  - Retains strictly canonical `(id1 < id2)` ordering throughout the pipeline.
- **Cons:**
  - TDC's 86 classes do not contain inverse counterparts for all directional templates. Constructing synthetic inverse classes expands the label space beyond the standardized 86-class benchmark.

### Option C: Bidirectional Data Augmentation
- **Design:**
  - For every directed pair `(A, B, Y)`, also train on `(B, A, Y_{rev})` or train models with symmetric pooling and accept direction ambiguity as noise.
- **Pros:**
  - Standard practice in older DDI literature (e.g., Decagon).
- **Cons:**
  - Obscures directionality: predicting that Drug A causes adverse bleeding in Drug B vs Drug B causes bleeding in Drug A is clinically critical.

### Decision for Milestone A1
Per user instructions, **no pipeline code changes are made during this milestone review**. This document records the complete investigation, analysis, and architecture trade-offs for discussion prior to Phase B modeling.
