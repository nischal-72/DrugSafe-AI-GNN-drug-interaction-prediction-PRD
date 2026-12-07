# DrugSafe AI — Product Requirements Document

*Graph-neural drug–drug interaction prediction with an evidence-verified medication query assistant*

*Version 1.1 · Updated for Label Directionality (Milestone A1.2) · 26 October 2026 · Readers: project owner, academic supervisor, implementing AI agent*

---

## Revision 1.1 (Label Directionality & Split Refinement) — Changelog

- **FR-A3 (Directed Pairs & Deduplication):** Investigation of 86 TDC DrugBank classes revealed 79 classes (91.86%, 128,924 pairs) are pharmacologically directional (`#Drug1` precipitant, `#Drug2` victim/object) and only 7 classes (8.14%, 61,093 pairs) are symmetric. Drug ID sorting (`min, max`) corrupted biological meaning for directional interactions. Pairs are now strictly **DIRECTED** (D1). Cross-partition leakage unit is `unordered_pair_id = f"{min(s1,s2)}|{max(s1,s2)}"` from structure IDs (D2). Conflicting directed pairs `(A,B,x)` and `(A,B,y)` (289 pairs) are isolated to `data/processed/multilabel_pairs.csv`; reverse-direction pairs `(A,B,x)` and `(B,A,y)` are preserved as distinct samples (D3).
- **FR-A5 (Order-Aware Baselines):** XGBoost Morgan fingerprints concatenate `[fp1, fp2]` directly, preserving order; never symmetrise.
- **FR-A7 (Order-Aware Fusion):** Pair fusion uses order-aware concatenation `[z1, z2, z1 - z2, z1 * z2]` into an MLP. For the 7 symmetric classes, training augments with reverse-order pairs `(B, A)` with identical label.
- **FR-A9 (Evaluation Metrics):** Metrics include directional vs symmetric class breakdown; cold-drug S3 reports performance over classes present in the test partition alongside class count.
- **FR-A12 (Inference Interface):** `predict_pair(smiles_a, smiles_b)` evaluates both input orderings (A as Drug1 and B as Drug1) and renders corresponding label template descriptions.
- **Phase B Alignment:** Claim decomposer and verdict engine explicitly track precipitant (`#Drug1`) vs affected (`#Drug2`) drug roles.
- **Test Invariants:** T-M4 split into T-M4a (directional asymmetry) and T-M4b (symmetric invariance). T-S4 and T-D6 updated for `unordered_pair_id` and directed pairs; T-D8 added.

---

## 1. Executive Summary

DrugSafe AI is a two-layer medication-safety system. The **prediction layer** is a graph neural network (GNN) that predicts the interaction type between two drugs directly from their molecular structures, including drugs never seen during training. The **verification layer** takes an assistant’s answer to a question such as “Can I take ibuprofen with apixaban?”, breaks it into atomic claims, and checks each claim against the GNN’s prediction and against retrieved DrugBank evidence. Every claim shown to the user is labelled *supported*, *contradicted*, or *unverifiable*, with its evidence attached.

The project runs for 14 weeks and contains two substantial systems, so this PRD fixes a strict priority order. **Phase A (the GNN) is the non-negotiable core.** Phase B ships with a deliberately simpler evidence path: GNN predictions plus DrugBank retrieval, with a rule-based claim verifier. The richer path (PubMed hybrid retrieval and a fine-tuned NLI verifier) is specified in section 8.6 as an **optional extension**, built only if the core exit criteria are met.

## 2. Problem Statement

Patients receive medication suggestions from friends, forums and general-purpose chatbots that can hallucinate interactions or fabricate safety claims. Checking a drug–drug interaction (DDI) today means asking a clinician, who is not always accessible, or trusting an answer with no verifiable basis. Experimental screening of all drug combinations is impossible: the number of pairs grows quadratically and new drugs keep appearing.

Two gaps motivate the work. First, published DDI models often report inflated results because random train/test splits leak easy pairs and drugs; the deployment-relevant setting is a **new drug** the model has never seen. Second, ML predictions are rarely connected to a user-facing workflow in which the output can be checked, so users must trust a black box.

## 3. Goals, Non-Goals and Success Metrics

### 3.1 Goals

- **G1** Predict DDI types from molecular graphs, evaluated honestly under random, cold-pair and cold-drug splits.
- **G2** Show which molecular substructures drive a prediction.
- **G3** Decompose a medication answer into atomic claims and verify each against two evidence sources, abstaining when evidence is insufficient.
- **G4** Deliver a working web app and a quantified before/after comparison of unverified versus verified answers.

### 3.2 Non-goals

- Not a diagnostic tool or a substitute for a clinician or pharmacist. No dosing, prescribing or treatment recommendations.
- No pairwise-plus modelling of three or more drugs at once; multi-drug queries are decomposed into pairs.
- No user accounts, production hosting, or storage of personal health data.
- No large-scale molecular pretraining and no fine-tuning of large language models.

### 3.3 Success metrics (initial targets, to be revisited after the pilot annotation round)

| ID | Metric | Target |
| --- | --- | --- |
| M1 | GNN vs Morgan-fingerprint + XGBoost on cold-drug splits (macro-AUPRC, macro-F1, ≥3 seeds) | GNN ≥ baseline with bootstrap CIs reported; otherwise documented as a negative result with analysis |
| M2 | Random vs cold-pair vs cold-drug performance gap | Reported for every model |
| M3 | False-support rate: incorrect claims labelled SUPPORTED ÷ all incorrect claims | ≤ 5% |
| M4 | Unflagged error rate (incorrect claims shown with no warning): unverified LLM vs verified system | ≥ 50% relative reduction |
| M5 | Three-way verdict quality on annotated queries | Per-class precision/recall plus abstention-rate vs accuracy curve |
| M6 | End-to-end latency for a two-drug query | ≤ 20 s at p95; GNN inference ≤ 1 s on CPU |
| M7 | Software quality | All tests pass; ≥ 80% line coverage on `src/` excluding training scripts |

## 4. Scope and Prioritization

| Priority | Item | Rule |
| --- | --- | --- |
| P0 | **Phase A:** data pipeline, baselines, GNN encoder, co-attention pair model, random / cold-pair / cold-drug experiments, per-type breakdown, ablations | Never cut |
| P0 | **Phase B core:** drug normalisation, claim decomposition, GNN + DrugBank evidence, rule-based verdict engine with abstention | Cut features, never abstention |
| P0 | **Phase C:** minimal web app | Streamlit fallback allowed |
| P1 | Interpretability (attention maps plus one cross-check method) | First to shrink, to 3 case studies |
| P1 | TWOSIDES secondary benchmark | Skipped if milestone A3 slips by more than one week |
| P1 | Annotated end-to-end set of 100–200 queries and 5–10 case studies | Minimum 100 queries |
| P2 | **Optional extension:** PubMed hybrid retrieval (FAISS + BM25), fine-tuned DeBERTa-v3 NLI verifier, NLI calibration, 300–500 annotated queries | Starts only after Phase B core exit criteria are met |

**De-scoping triggers**

- End of week 5, baselines not trained: drop TWOSIDES and the GAT variant.
- End of week 8, co-attention not outperforming or not stable: ship the siamese GNN as the main model and report co-attention as a documented partial result.
- Start of week 11, Phase A not frozen: build Phase B against the baseline checkpoint behind the same inference interface and swap the GNN in later.
- The optional extension never starts before milestone B4 is complete.

## 5. Users and Use Cases

| Persona | Need |
| --- | --- |
| Patient / caregiver (primary) | A quick, understandable check of whether two medications may interact, with an honest statement of what is and is not known |
| Pharmacist or pharmacy student (secondary) | Traceable evidence for each statement, and model output with confidence |
| Evaluator / supervisor | Reproducible experiments and a clear comparison against an unverified chatbot |

**User stories and acceptance criteria**

- **US1** As a patient I type “Can I take ibuprofen with apixaban?” and receive an answer in which each statement carries a verdict. *Accepted when* every claim has a verdict, an evidence citation or an abstention reason, and the page shows a disclaimer.
- **US2** As a user I see the GNN’s predicted interaction type and calibrated confidence. *Accepted when* the top-3 types with probabilities are displayed and labelled as model predictions, not facts.
- **US3** As a user I am told when the system cannot verify something. *Accepted when* claims without evidence show UNVERIFIABLE with a reason, and the system never states a pair is “safe”.
- **US4** As an evaluator I can compare the verified answer with the raw LLM answer. *Accepted when* a toggle shows the unverified answer next to the verified one.

## 6. System Architecture

```
User question: “Can I take ibuprofen with apixaban?”
        |
        v
[Query parser + drug normaliser]   brand/generic/synonym -> DrugBank ID
        |
        v
[Assistant layer]                   LLM answer, grounded with DrugBank pair record
        |
        v
[Claim decomposer]                  atomic, structured claims
        |
        v
[Evidence per claim]
   (1) GNN DDI predictor (Phase A)  co-attention over two molecular graphs
   (2) DrugBank retrieval           exact pair lookup + BM25 passages
   (optional) PubMed hybrid retrieval FAISS + BM25, and NLI verifier DeBERTa-v3
        |
        v
[Verdict engine]                    SUPPORTED / CONTRADICTED / UNVERIFIABLE
        |
        v
[Web app]                           color-coded claims, GNN panel, citations, summary
```

The LLM sits behind a provider-agnostic interface so that tests can use a deterministic stub and the provider can be changed without touching pipeline code. The GNN is exposed only through the frozen inference function defined in FR-A12.

## 7. Phase A — DDI Prediction Model (P0)

### 7.1 Objective

Train and honestly evaluate a GNN that predicts the interaction type for a drug pair from SMILES-derived molecular graphs, and show that it holds up on unseen drugs.

### 7.2 Functional requirements

| ID | Requirement |
| --- | --- |
| FR-A1 | **Ingestion.** Load the DrugBank multi-class DDI dataset (86 interaction types) from a licensed DrugBank export or a TDC loader. Map every drug to a SMILES via PubChem/DrugBank. Drugs with no parsable small-molecule structure are excluded and listed in a report. |
| FR-A2 | **Featurisation.** RDKit converts SMILES to a PyTorch Geometric `Data` object: keep the largest fragment, strip salts, canonicalise. Node features (45 dims): atomic number (12), degree (7), formal charge (6), hybridisation (6), aromaticity (2), hydrogen count (6), ring membership (2), chirality (4). Edge features (13 dims): bond type (5), conjugation (2), ring membership (2), stereo (4). Cache graphs on disk. |
| FR-A3 | **Pair table.** Directed pairs (drug1_id, drug2_id, label) preserving raw TDC ordering. Drug1 is the #Drug1 (precipitant) slot and Drug2 is #Drug2 (victim/object). Never swap or sort IDs. The cross-partition leakage unit is `unordered_pair_id = f"{min(s1,s2)}|{max(s1,s2)}"` from structure IDs; in random and cold-pair splits, all directed pairs with the same `unordered_pair_id` land in the same partition. Duplicate resolution: reverse-direction pairs (A,B,x) and (B,A,y) are preserved as two valid distinct samples; same directed pair with conflicting labels is treated as multi-label and isolated to `data/processed/multilabel_pairs.csv`; same directed pair with identical label retains first instance. Output table carries `is_symmetric` flag (true for 7 symmetric risk-synergy classes). For symmetric rows, stored (drug1_id, drug2_id) order is balanced near 50% via deterministic hashing `SHA-256(f"{seed}|{unordered_pair_id}")` before splitting, while directional rows are never reordered. |
| FR-A4 | **Splits.** Implement four seed-controlled strategies, below. Validation sets are built by the same strategy as the test set. |
| FR-A5 | **Baselines.** (a) Morgan fingerprints (radius 2, 2048 bits) with order-aware concatenated pair features `[fp1, fp2]` (never symmetrised) + XGBoost; (b) DeepDDI-style structural-similarity profiles + MLP. Same splits, same tuning budget as the GNN. |
| FR-A6 | **Encoder.** Shared-weight GIN (with edge features, GINE) as the default; GAT as an alternative. 3–5 layers, hidden size 128–256, residual connections, normalisation, dropout. The encoder returns node embeddings and a pooled graph embedding. |
| FR-A7 | **Pair model.** Multi-head cross-attention between the atom embeddings of the two molecules (A attends to B and B attends to A), pooling, then an **order-aware** asymmetric fusion `[z1, z2, z1 - z2, z1 * z2]` into an MLP classifier with C outputs. For the 7 symmetric interaction classes, data augmentation during training adds the reverse-order sample `(B, A)` with the identical label to learn rotational invariance on symmetric types without corrupting directional types. Class imbalance handled by class-weighted cross-entropy or focal loss (configurable). |
| FR-A8 | **Training protocol.** AdamW, early stopping on validation macro-AUPRC, ≥3 seeds per configuration, identical small hyper-parameter search budget for GNN and baselines, all settings in versioned YAML configs. |
| FR-A9 | **Metrics.** Accuracy, macro-F1, macro and micro AUROC, macro AUPRC. Per-interaction-type evaluation table reporting directional vs symmetric class performance and test support counts. For cold-drug S3, metrics are evaluated over the classes present in the test set and reported with the count of evaluated classes. Mean ± std over K=5 seeds plus bootstrap CIs. |
| FR-A10 | **Calibration.** Temperature scaling fitted on validation data; report expected calibration error. |
| FR-A11 | **Interpretability (P1).** Export cross-attention weights as per-atom importance and render RDKit heat-maps. Cross-check with a second method (gradient saliency or GNNExplainer). Produce 5–10 case studies and run attention sanity checks (weight randomisation, comparison with known pharmacophores such as CYP-inhibiting groups where applicable). |
| FR-A12 | **Inference interface.** `predict_pair(smiles_a, smiles_b)` evaluates both input orderings (A as Drug1 and B as Drug1), returning top-k interaction types, calibrated probabilities, confidence, template description text with drug placeholders filled, and atom-level attention for both directions. Frozen artefacts: checkpoint, config, label map (with `is_symmetric` and `template_text`), temperature, version hash. |

**Split definitions (FR-A4)**

- **Random:** pairs assigned at random. Reported for comparison only, as the optimistic upper bound.
- **Cold-pair (S1):** test pairs never appear in training, but both drugs appear in other training pairs.
- **Cold-drug S2:** a held-out drug set is removed from training; every test pair contains exactly one held-out drug.
- **Cold-drug S3:** every test pair has both drugs in the held-out set. Hardest setting and the headline result. Pairs mixing test and validation drugs are discarded.

### 7.3 Experiments

1. Full matrix: {XGBoost-fingerprint, DeepDDI-style, siamese GNN, co-attention GNN} × {random, S1, S2, S3}.
2. Ablations on S2/S3: co-attention vs none; GIN vs GAT; with/without edge features; graph-only vs graph + fingerprint concatenation (tests the claim that learning is not from fingerprints alone); single-drug-input control; label-shuffle control.
3. Per-type breakdown and a short error analysis of the worst and best classes.
4. (P1) The same pipeline on TWOSIDES, treated as multi-label side-effect prediction with its own metrics.

### 7.4 Phase A milestones

| ID | Week | Milestone | Exit criteria |
| --- | --- | --- | --- |
| A1 | 1–2 | Data pipeline and project setup | All drugs featurised or reported as excluded; split generators pass the leakage tests in section 16; CI green |
| A2 | 3–5 | Baselines and GNN encoder | Baselines trained on all four splits; siamese GNN trains end to end; tiny-batch overfit test passes |
| A3 | 6–8 | Co-attention model, cold-start experiments, ablations | Full experiment matrix complete with ≥3 seeds; result tables and plots generated by a single script |
| A4 | 9–10 | Interpretability and freeze | Case studies done; calibration fitted; artefacts versioned; `predict_pair` contract tests pass |

## 8. Phase B — Medication Query Verification Layer (P0 core, P2 extension)

### 8.1 Objective

Turn a free-text medication answer into atomic claims and label each one with a verdict backed by two evidence sources: the GNN prediction (first-class evidence) and DrugBank. The layer must abstain rather than guess.

### 8.2 Design principles

- **Abstain by default.** Without matching evidence, a claim is UNVERIFIABLE.
- **Absence is not safety.** “No record found” never produces a SUPPORTED verdict for a claim that two drugs do not interact.
- **Evidence is always shown.** Each verdict carries the passage or model output it rests on.
- **Deterministic verdicts.** The LLM generates and decomposes text; verdicts come from rules over evidence, so they are testable.

### 8.3 Core functional requirements

| ID | Requirement |
| --- | --- |
| FR-B1 | **Drug normalisation.** Extract drug mentions from the query and map brand names, generics and synonyms to DrugBank IDs using the DrugBank synonym table plus fuzzy matching with a threshold. Only exact (case-insensitive) matches resolve; a fuzzy hit is never accepted automatically and returns `needs_confirmation` with its candidates and score (Rev 1.3). Words in `configs/name_stoplist.txt` are never drug mentions; synonyms and brands need at least 5 characters; a name that is the canonical name of exactly one drug resolves to it (Rev 1.5). A name shared by several drugs is ambiguous and returned for confirmation; unknown names are reported as unrecognised. |
| FR-B2 | **Answer generation.** The LLM answers the question given the DrugBank pair record when one exists. The same LLM without the verification layer is the baseline in the headline comparison. |
| FR-B3 | **Claim decomposition.** The LLM, constrained to a JSON schema, outputs atomic claims: `id`, `text`, `drug_a`, `drug_b`, `precipitant_drug`, `affected_drug`, `claim_type` (interaction\_present, interaction\_absent, effect, severity, advice, other), `effect_category`, `effect_label_id` (one of the 86 label templates, or null), `polarity`. One relation per claim. Claims of type advice or other (dosing, timing, lifestyle) are always UNVERIFIABLE with reason `out_of_scope`. |
| FR-B4 | **GNN evidence.** Call `predict_pair`; convert the top-k types and calibrated probabilities into structured evidence with a canonical sentence. A confidence threshold τ\_high (tuned on validation data) decides whether the model “asserts” an interaction. |
| FR-B5 | **DrugBank evidence.** (i) Exact lookup of the pair in the DDI table, returning the interaction type and description text; (ii) BM25 retrieval over DrugBank interaction descriptions and drug monograph fields (pharmacodynamics, toxicity, metabolism) for claims the pair lookup does not cover. Top-k passages are returned with source IDs. |
| FR-B6 | **Claim–evidence matching.** A curated mapping table (built in week 11) links claim `effect_category` values to the 86 DrugBank interaction types and their direction (for example, “increases bleeding risk” → anticoagulant / bleeding-related types). Matching compares pair, type and direction (distinguishing precipitant from affected drug for the 79 directional classes). |
| FR-B7 | **Verdict engine.** Applies the decision table in 8.4. Pure function of claim, GNN evidence and DrugBank evidence. |
| FR-B8 | **Abstention.** UNVERIFIABLE verdicts carry a reason code: `no_evidence`, `low_model_confidence`, `no_matching_record`, `out_of_scope`, `unrecognised_drug`, `ambiguous_claim`. |
| FR-B9 | **Safety summary.** If any pair has a DrugBank-confirmed or model-predicted interaction, show a caution banner recommending a pharmacist or doctor. If none is found, say “no interaction found in the available sources; this is not proof of safety”. |

### 8.4 Verdict decision table

| DrugBank evidence | GNN evidence | Verdict | Display |
| --- | --- | --- | --- |
| Confirms the claim, or records a category that implies it (`configs/effect_implications.csv`, same direction unless the claimed category is symmetric). For a category or label with `precise=false` (`configs/effect_categories.csv`) the record must have the claim's `effect_label_id` | any | SUPPORTED (tag `implied_by_record` for an implication) | ✓ with DrugBank citation |
| Claim says the drugs interact, no effect or mechanism named (`interaction_present`), and a record exists or DrugBank's id list names the pair | any | SUPPORTED, tag `listed_unspecified` | ✓ with citation and the note “Listed as interacting in DrugBank; no mechanism or direction verified.” |
| Claim typed `interaction_present` but its text names an effect or mechanism (cue words such as increase, inhibit, metabolism, levels, bleeding, risk of) | any | Re-typed as an effect claim (tag `retyped_as_effect`) when the decomposer gave an effect category or label; otherwise UNVERIFIABLE (`ambiguous_claim`, tag `mechanism_unspecified`) | as for the resulting row |
| Contradicts the claim: claim says no interaction and a record exists or the pair is in DrugBank's id list; reversed direction on a directional category; or the opposite direction of the same quantity (`opposite_category` in `configs/effect_categories.csv`) | any | CONTRADICTED | ✗ with citation; conflict note if the GNN agrees with the claim |
| Records exist for the pair, but only of other effects (none matches, implies or opposes the claim) | any | UNVERIFIABLE (`no_matching_record`, tag `different_effect_recorded`) | ⚠ with the recorded effects shown |
| A record of the claimed category exists but is `precise=false` and names another label (or the claim names none) | any | UNVERIFIABLE (`no_matching_record`, tag `category_level_only`) | ⚠ with the recorded effects shown |
| No matching record, but DrugBank's id list names the pair (no effect text) | any | UNVERIFIABLE (`no_matching_record`, tag `listed_in_drugbank_no_detail`) | ⚠ “DrugBank lists an interaction, effect not given” |
| No matching record | Predicts the claimed interaction with confidence ≥ τ\_high in the **claimed order** (claim's precipitant as #Drug1) for a directional effect; in either order for a symmetric effect or a pair-level claim (Rev 1.5) | UNVERIFIABLE, tag `model_predicted_unconfirmed` | ⚠ “Predicted by model, not confirmed in DrugBank” |
| No matching record | Directional effect predicted ≥ τ\_high only in the reverse order | UNVERIFIABLE (`low_model_confidence`), tag `model_reverse_order_only` (no `model_predicted_unconfirmed`) | ⚠ |
| No matching record | Does not predict it, or confidence < τ\_high | UNVERIFIABLE (`no_evidence` or `low_model_confidence`) | ⚠ |
| Claim is advice / dosing / other | any | UNVERIFIABLE (`out_of_scope`) | ⚠ |
| A drug name came from a fuzzy match and was not confirmed | any | UNVERIFIABLE (`ambiguous_claim`, tag `name_needs_confirmation`); the pipeline asks for confirmation before calling the LLM | ⚠ |

A claim asserting “no interaction” can only be SUPPORTED by explicit evidence, never by the lack of a record. A record of one effect never shows that a different effect is false (Rev 1.2, DECISIONS #34). Rev 1.3 (DECISIONS #35-#37): name confirmation, `precise` labels and the DrugBank id-list tier. Rev 1.4 (DECISIONS #41): the mechanism guard is applied in the verdict stage, not only in the prompt. Rev 1.5 (DECISIONS #46-#47): stoplist words and synonyms or brands shorter than 5 characters are never drug names, and a canonical name of exactly one drug wins over other drugs' synonyms; the GNN asserts a directional effect only in the claimed order. A category counts as symmetric only if all its labels are, unless the claim names a symmetric label.

### 8.5 Documented design decisions

1. **GNN predicts, literature silent.** Resolved by the `model_predicted_unconfirmed` tag in row 3; the system neither promotes it to SUPPORTED nor hides it. Report how often this occurs and, where possible, how often later evidence agrees.
2. **Evidence non-independence.** The GNN is trained on DrugBank DDI labels, and retrieval uses the same source, so the two channels are not independent. To measure the GNN’s real contribution, run a *masked-index* evaluation: remove all records of held-out drugs from the retrieval index and check how the verifier behaves with the GNN as the only evidence.
3. **Human ground truth is imperfect.** Annotators are students, not clinicians; document this and report inter-annotator agreement (Cohen’s κ on a ≥30-item overlap).
4. **Label directionality in claim verification (Rev 1.1):** Because 91.86% of DrugBank DDI classes are directional, the claim matcher and verdict engine must strictly verify that the claim's semantic subject matches the precipitant drug (#Drug1) in the predicted or retrieved interaction. Inverting perpetrator and victim roles is treated as a direction mismatch and contradicted/flagged.

### 8.6 Optional extension (P2) — richer evidence path

Started only after milestone B4 is complete and the core evaluation is written up. Items are independent and ordered by value:

- **O1 Literature channel.** Index PubMed abstracts with hybrid dense (FAISS) and BM25 retrieval.
- **O2 NLI verifier.** Fine-tune DeBERTa-v3 for SUPPORTED / CONTRADICTED / UNVERIFIABLE on FEVER and ANLI plus a domain-adaptation set of annotated biomedical claim–evidence pairs. It replaces or complements the rule-based matcher (FR-B6) when evidence is free text.
- **O3 Calibrated abstention.** Temperature-scale the NLI output and publish the abstention-rate vs accuracy trade-off.
- **O4 Larger evaluation set.** Grow the annotated queries to 300–500.

The core verdict-engine interface is designed so that O1–O3 plug in as additional evidence providers without changing the web app or API.

### 8.7 Phase B milestones

| ID | Week | Milestone | Exit criteria |
| --- | --- | --- | --- |
| B1 | 11 | Normalisation, claim schema, decomposer with LLM stub | Golden-set tests for normalisation and decomposition pass |
| B2 | 11 | DrugBank evidence channel | Exact-pair recall tests pass; BM25 index builds reproducibly |
| B3 | 12 | GNN as evidence source, matcher mapping table, verdict engine | Decision-table tests exhaustive and green; hallucination-injection tests pass |
| B4 | 12 | End-to-end pipeline with real LLM | Pipeline returns schema-valid output for the pilot queries; latency within M6 |
| B5 | 13–14 | (P2) Optional extension | Only if B4 done and evaluation drafted |

## 9. Phase C — End-User Application (P0)

### 9.1 Requirements

| ID | Requirement |
| --- | --- |
| FR-C1 | Single text box for a medication question; example queries provided. |
| FR-C2 | Drug-confirmation step when names are ambiguous or unrecognised. |
| FR-C3 | Results page: answer text with each claim colour-coded (✓ supported, ✗ contradicted, ⚠ unverifiable), reason codes, and expandable evidence (DrugBank citation or model output). |
| FR-C4 | GNN panel: top-3 interaction types, calibrated confidence, a label stating that this is a model prediction; atom heat-maps when available (P1). |
| FR-C5 | Overall safety summary (FR-B9) and a persistent medical disclaimer on every response. |
| FR-C6 | Toggle to display the raw, unverified LLM answer beside the verified view. |
| FR-C7 | Backend API (FastAPI) with `POST /api/check`, `POST /api/predict`, `GET /api/health`. Pydantic-validated request and response schemas. |

### 9.2 Response contract (abridged)

```
{ drugs: [{input, drugbank_id, status}],
  answer_text: str,
  claims: [{id, text, verdict, reason_code, tags[], evidence: [{source, ref, text}]}],
  gnn: {pair, top_k: [{type, prob}], confidence, model_version},
  summary: {level, message},
  disclaimer: str }
```

### 9.3 Phase C milestone

| ID | Week | Milestone | Exit criteria |
| --- | --- | --- | --- |
| C1 | 13 | Web app and annotation round | App serves the full pipeline; API tests pass; ≥100 annotated queries labelled with κ computed |

## 10. Datasets

| Purpose | Dataset | Notes |
| --- | --- | --- |
| DDI training and evaluation | DrugBank DDI (86 types) | Requires a DrugBank account and acceptance of its licence terms; raw data is not redistributed in the repository |
| Secondary benchmark (P1) | TWOSIDES | Multi-label pair side-effect task; separate metrics and a separate data module |
| Molecular structures | PubChem and DrugBank SMILES, parsed with RDKit | Cached graphs; exclusion report for unparsable structures |
| Verification evidence (core) | DrugBank interaction descriptions and monograph fields | Indexed for exact pair lookup and BM25 |
| Verification evidence (optional) | PubMed abstracts | Only for extension O1 |
| NLI fine-tuning (optional) | FEVER, ANLI plus a domain-adaptation set annotated by the team | Only for extension O2 |
| End-to-end evaluation | 100–200 annotated medication queries (core); 300–500 (optional O4) | Built by the team and classmates |

**Annotation protocol.** The query set mixes plain pair questions, brand-name questions, forum-style suggestions (“a friend told me to take X with Y”), misspellings, a drug unknown to the system, pairs with no DrugBank record, and a few three-drug questions. For each answer produced by the LLM, annotators label every atomic claim as *correct*, *incorrect* or *not checkable*, citing the source used. At least 30 items are labelled by two annotators to compute Cohen’s κ. Annotators are not clinicians; this limitation is stated in all reports.

## 11. Evaluation Plan

### 11.1 Prediction layer

- AUROC, AUPRC, macro-F1 and accuracy for every model on random, cold-pair (S1), cold-drug S2 and S3 splits; mean ± std over ≥3 seeds with bootstrap CIs.
- Per-interaction-type breakdown with support counts.
- GNN vs both baselines; ablation table (section 7.3); calibration (ECE before/after temperature scaling).
- The random-to-cold-drug performance gap is a first-class result for every model.

### 11.2 Verification layer (core)

- Claim-level precision and recall of each verdict class against human labels.
- Abstention rate vs accuracy: sweep τ\_high and report the trade-off curve.
- Masked-index evaluation (section 8.5) to isolate the GNN’s contribution.
- Frequency and later agreement of the `model_predicted_unconfirmed` tag.
- Optional: NLI verifier precision/recall and calibration error once extension O2 exists.

### 11.3 End-to-end and headline result

The same LLM answers each annotated query twice conceptually: once shown as-is (unverified baseline) and once passed through the verification layer. Three numbers are reported:

1. **Error exposure:** incorrect claims per 100 claims shown without a warning. For the unverified baseline every claim counts; for the verified system only claims labelled SUPPORTED count.
2. **False-support rate (M3):** incorrect claims labelled SUPPORTED ÷ all incorrect claims.
3. **Coverage cost:** correct claims labelled SUPPORTED ÷ all correct claims, the price paid for abstention.

Add 5–10 qualitative case studies, including one query where the system correctly refuses to verify and one where the GNN and DrugBank disagree. **The before/after contrast on error exposure is the headline result.**

## 12. Timeline (14 weeks)

| Weeks | Phase | Deliverables | Milestone |
| --- | --- | --- | --- |
| 1–2 | A | Literature review, repo, CI, data pipeline, featurisation, split generators with leakage tests | A1 |
| 3–5 | A | Morgan + XGBoost and DeepDDI-style baselines; siamese GNN encoder; first results on all splits | A2 |
| 6–8 | A | Co-attention pair model; full experiment matrix; ablations | A3 |
| 9–10 | A | Interpretability, calibration, TWOSIDES if on track; **Phase A freeze** | A4 |
| 11 | B | Drug normalisation, claim schema and decomposer, DrugBank retrieval | B1, B2 |
| 12 | B | GNN as evidence, matcher mapping table, verdict engine, full pipeline | B3, B4 |
| 13 | C | Web app, annotation round, end-to-end evaluation | C1 |
| 14 | — | Buffer, write-up, final demo; optional extension only if B4 is done and results are drafted | B5 (optional) |

**Decision gates:** end of week 5 (baselines), end of week 8 (co-attention vs siamese), end of week 10 (freeze). Each gate applies the de-scoping triggers in section 4.

## 13. Technical Stack and Repository Layout

- **Language and ML:** Python 3.10+, PyTorch, PyTorch Geometric, RDKit, scikit-learn, XGBoost.
- **Retrieval and verification (core):** `rank_bm25`, pydantic schemas, a provider-agnostic LLM client. *Optional extension:* faiss-cpu, sentence-transformers, Hugging Face Transformers (DeBERTa-v3).
- **App:** FastAPI backend with a lightweight frontend (Streamlit acceptable).
- **Tooling:** pytest, pytest-cov, hypothesis, ruff, pre-commit, YAML configs, MLflow or Weights & Biases for experiment tracking, GitHub Actions or equivalent CI.
- **Compute:** a single GPU (local or Colab-class) is sufficient; all inference paths must also run on CPU.

```
drugsafe/
  configs/                 YAML experiment and pipeline configs
  src/
    data/                  ingestion, featurisation, pair table, splits
    models/                encoders, co-attention pair model, baselines
    train/ eval/           training loops, metrics, calibration
    interpret/             attribution and rendering
    verify/                normaliser, decomposer, evidence, matcher, verdict engine
    llm/                   provider interface and stub
    app/                   FastAPI routes, schemas, frontend
  tests/
    fixtures/              tiny offline dataset (see 16.1)
    unit/ integration/ slow/ gates/
  results/                 generated tables, plots, case studies
  docs/                    model card, annotation guide, this PRD
```

## 14. Non-Functional Requirements, Safety and Ethics

- **Medical safety:** every response carries a disclaimer; no dosing or treatment advice; interaction findings always recommend consulting a pharmacist or doctor; the system never declares a combination safe.
- **Privacy:** no accounts; query text is not logged or stored by default; any logging is opt-in and anonymised.
- **Licensing:** DrugBank data used under its licence; the repository contains no raw DrugBank data, only scripts that download or load it.
- **Transparency:** a model card documents data, splits, metrics, calibration and known limits (coverage of approved small-molecule drugs only, label noise, no dose or patient context).
- **Reproducibility:** fixed seeds, versioned configs and data hashes; one command regenerates every table and figure.
- **Reliability:** LLM timeouts or invalid JSON degrade to a clear error or to GNN + DrugBank evidence only, never to an unverified answer presented as verified.
- **Accessibility:** verdicts use an icon and text label in addition to colour.

## 15. Risks and Mitigations

| Risk | Impact | Mitigation |
| --- | --- | --- |
| Two systems exceed 14 weeks | High | Priority tiers and de-scoping triggers (section 4); Phase B core is rule-based |
| GNN does not beat the fingerprint baseline on cold-drug splits | Medium | Treat as a valid negative result with ablations and error analysis; the verification layer still works with either model |
| Data leakage inflates results | High | Leakage tests T-S1 to T-S8 and the label-shuffle gate T-E5 |
| DrugBank access or licence delay | High | Request access in week 1; develop on the TDC loader or a fixture dataset meanwhile |
| Severe class imbalance across 86 types | Medium | Class-weighted loss or focal loss, macro metrics, support counts reported |
| LLM decomposition is inconsistent | Medium | JSON-schema-constrained output, retries, golden-set tests, stub for CI |
| Evidence non-independence overstates agreement | Medium | Masked-index evaluation; documented in the report |
| Annotation quality and time | Medium | Written guide, κ on an overlap subset, 100-query minimum |
| Users over-trust the tool | High | Disclaimers, “absence is not safety” wording, confidence shown as model output |

## 16. Verification and Testing Specification (for the implementing agent)

### 16.1 Ground rules

- Use **pytest**. Write the tests for a module before or together with the module. A milestone is not complete until its tests are green.
- Markers: `unit` (fast, no I/O), `integration`, `slow` (training runs, minutes), `gate` (scientific acceptance checks on real results). CI runs `pytest -m "not slow and not gate"` on every commit; `slow` and `gate` run before each milestone sign-off.
- Create `tests/fixtures/`: about 40 drugs with SMILES, about 300 labelled pairs over 6 classes, a mini DrugBank-style description table, and 20 recorded LLM outputs. All tests run offline; **no network calls and no real LLM in CI**.
- Fix all random seeds. Use `hypothesis` for property-based tests on splits and verdict logic. Target ≥ 80% line coverage on `src/` excluding training scripts.
- If a test exposes a real problem, fix the code; never loosen a tolerance to make a test pass without recording why.

### 16.2 Data and featurisation (milestone A1)

| ID | Check |
| --- | --- |
| T-D1 | Ethanol `CCO` gives 3 nodes and 4 directed edges; aspirin `CC(=O)Oc1ccccc1C(=O)O` gives 13 nodes and 26 directed edges; feature dimensions equal the config values |
| T-D2 | `CCO` and `OCC` produce graphs that are isomorphic with identical features |
| T-D3 | Invalid SMILES (`not_a_smiles`, `C1CC`) are rejected with a typed error or `None`, appear in the exclusion report, and never crash batch processing |
| T-D4 | Salt stripping: `CC(=O)[O-].[Na+]` keeps only the 4-heavy-atom acetate fragment |
| T-D5 | All node and edge features are finite; each one-hot block sums to 1 |
| T-D6 | Pair table (directed): reverse-direction pairs (A,B,x) and (B,A,y) are preserved as distinct samples; conflicting directed pairs isolated to multilabel_pairs.csv; no self-pairs; labels reindexed in [0, C); every drug has a graph |
| T-D7 | Drugs sharing a canonical SMILES receive the same structure ID |
| T-D8 | Direction preserved: directed pairs (A,B) retain raw TDC input order without ID sorting; mutation test demonstrates that applying ID sorting collapses reverse-direction pairs and fails invariants |

### 16.3 Split and leakage tests (milestone A1, re-run at every change)

| ID | Check |
| --- | --- |
| T-S1 | Cold-drug S3: train, validation and test drug sets are pairwise disjoint; both drugs of every test pair are in the test drug set |
| T-S2 | Cold-drug S2: every test pair has exactly one held-out drug and one drug seen in training |
| T-S3 | Cold-pair S1: no unordered test pair occurs in training, and every test drug occurs in some training pair |
| T-S4 | Random and cold-pair S1: no unordered_pair_id appears in more than one partition; S2 and S3: held-out structure sets are strictly disjoint from train; discarded pairs are counted and logged |
| T-S5 | Same seed gives identical splits; different seeds give different splits |
| T-S6 | Drugs with the same structure ID always land in the same partition |
| T-S7 | Partition sizes are within ±2 percentage points of target (random, cold-pair) or within a documented tolerance (cold-drug); no empty partition |
| T-S8 | Property-based: S1–S3 invariants hold on randomly generated synthetic pair tables |

### 16.4 Model tests (milestones A2–A4)

| ID | Check |
| --- | --- |
| T-M1 | Logits have shape \[B, C\] for batch sizes 1 and 32 and for graphs of different sizes |
| T-M2 | One forward and backward pass gives finite loss; every trainable parameter receives a non-zero gradient (explicit allow-list for unused heads) |
| T-M3 | Permuting the node order of a graph leaves its embedding and the logits unchanged (atol 1e-5) |
| T-M4a | Directional asymmetry: for directional classes, swapping inputs changes model logits (logits(A,B) != logits(B,A)) |
| T-M4b | Symmetric consistency: for the 7 symmetric risk-synergy classes, prediction is invariant to input order after symmetry data augmentation (atol 1e-2) |
| T-M5 | In eval mode, a sample’s output is the same alone and inside a batch; two forward passes are identical (dropout off) |
| T-M6 | Cross-attention padding or masking does not change results when dummy nodes are added |
| T-M7 | Attention weights are non-negative, rows sum to 1, shape is \[atoms\_A, atoms\_B\], masked positions are 0 |
| T-M8 | Overfit test: on 16 fixture pairs the loss falls below 0.05 and accuracy reaches 100% within 300 steps on CPU |
| T-M9 | Initial loss of an untrained model is within ±25% of ln(C) |
| T-M10 | With a fixed seed, five training steps give the same loss on repeated runs (CPU) |
| T-M11 | Checkpoint save and load reproduces identical outputs; the config hash is stored in the checkpoint |
| T-M12 | Temperature scaling leaves argmax unchanged and does not increase validation NLL on synthetic over-confident logits |

### 16.5 Evaluation and experiment integrity (milestones A2–A4)

| ID | Check |
| --- | --- |
| T-E1 | Metric functions match scikit-learn on toy inputs: perfect predictions give AUROC 1 and macro-F1 1; constant scores give AUPRC equal to prevalence; random scores on a large synthetic set give AUROC 0.5 ± 0.03 |
| T-E2 | Classes absent from a test split are skipped with a logged warning; aggregate metrics contain no NaN |
| T-E3 | ECE is below 0.02 on synthetic perfectly calibrated data and above 0.10 on synthetic over-confident data |
| T-E4 | Bootstrap CIs are seeded and contain the point estimate |
| T-E5 (`slow`) | **Label-shuffle control:** training on shuffled labels under S3 gives macro-AUROC within 0.5 ± 0.05; anything higher indicates leakage and fails the build |
| T-E6 (`gate`) | **Baseline comparison:** a script writes GNN vs XGBoost results for S2 and S3; if the GNN is lower, the gate requires `results/NEGATIVE_RESULT.md` with analysis rather than silently passing |
| T-E7 (`slow`) | Two runs with the same seed on the fixture give identical metrics |
| T-E8 | Warning if cold-drug performance exceeds random-split performance by a wide margin (likely a bug) |
| T-E9 | Attribution has one value per atom; randomising model weights changes the attribution map (similarity below a set threshold); the heat-map renderer returns a non-empty SVG for aspirin |
| T-E10 | `predict_pair` contract: probabilities sum to 1 ±1e-5, top-k sorted, evaluates both input orderings (A as Drug1 and B as Drug1) with directional template text, invalid SMILES raise a typed error, CPU latency under 1 s |

### 16.6 Verification layer tests (milestones B1–B4)

| ID | Check |
| --- | --- |
| T-B1 | Normalisation: a brand name, its upper-case form and its generic name resolve to the same DrugBank ID (for example Advil / ADVIL / ibuprofen; Eliquis / apixaban); a close misspelling returns `needs_confirmation` (never resolves automatically), and look-alike names (hydroxyzine/hydralazine, clonidine/clonazepam, metformin/metronidazole, lamotrigine/lamivudine, prednisone/prednisolone) never resolve to each other; `xyzzyx` is reported unrecognised; ambiguous input returns candidates |
| T-B2 | Decomposer: the 20 recorded LLM outputs produce the expected claims; every claim validates against the schema and contains a single relation; malformed JSON triggers a bounded retry and then a graceful failure; dosing and lifestyle claims get type advice or other |
| T-B3 | DrugBank lookup: every fixture pair is found, in either drug order; an unknown pair returns an empty result; BM25 recall@3 ≥ 0.95 on queries derived from fixture descriptions |
| T-B4 | Verdict engine: parametrised over every row of the decision table, crossed with claim polarity and GNN confidence above and below τ\_high; SUPPORTED always has non-empty evidence; an interaction\_absent claim is never SUPPORTED without explicit evidence; output is deterministic; raising GNN confidence never changes a SUPPORTED or CONTRADICTED verdict |
| T-B5 | **Hallucination injection:** inject fabricated claims. A “no interaction” claim for a pair DrugBank lists must be CONTRADICTED; an interaction claim for a pair with no record and GNN confidence below τ\_high must be UNVERIFIABLE; a claim about an unknown drug must be UNVERIFIABLE (`unrecognised_drug`); a dosing claim must be UNVERIFIABLE (`out_of_scope`). Across the injected set, at least 95% must avoid the SUPPORTED label |
| T-B6 | Masked-index run: with a held-out drug’s records removed, the pipeline completes using the GNN and returns `model_predicted_unconfirmed` or UNVERIFIABLE, never an exception |
| T-B7 | The safety summary uses only approved templates and never claims a combination is safe |
| T-B8 | Integration with the LLM stub: output validates against the response schema; every evidence reference resolves to an existing source ID; LLM timeout and invalid output degrade as specified in section 14 |
| T-B9 | Evaluation scripts: on a tiny hand-computed annotated file, error exposure, false-support rate and coverage equal the expected values exactly |

### 16.7 Web app and API tests (milestone C1)

| ID | Check |
| --- | --- |
| T-C1 | With FastAPI `TestClient`: `/api/health` returns 200; `/api/check` with a valid query returns a schema-valid body |
| T-C2 | Empty query, single drug, the same drug twice, and more than five drugs return clear 4xx messages or documented handling |
| T-C3 | A script-injection string in the query is escaped in the rendered output |
| T-C4 | Every response contains the disclaimer; query text is absent from logs by default |
| T-C5 | Smoke test (Playwright or Streamlit test harness, optional): the example query renders colour-coded claims, each with an icon and a text label |

### 16.8 Optional-extension tests (only if built)

NLI output is one of three labels with probabilities summing to 1; calibration reduces ECE on a validation set; FAISS and BM25 hybrid retrieval returns the known abstract for a set of known queries; the NLI verifier is evaluated on a held-out annotated set and logged.

### 16.9 Definition of done per milestone

A milestone is done when (1) its listed tests pass in CI, (2) its `slow` and `gate` checks have been run and the outputs saved under `results/`, (3) configs and data hashes are committed, and (4) the exit criteria in sections 7.4, 8.7 and 9.3 are met and noted in a short milestone report.

## 17. Assumptions and Open Questions

- DrugBank access will be granted in week 1; if not, development continues on the TDC loader and fixtures.
- The LLM provider and budget are chosen by the project owner; the pipeline must work with any provider behind the interface.
- The core annotated set is reduced from the original 300–500 queries to 100–200 because of the time constraint; the larger set is extension O4.
- Open: confirm the exact interaction label set (86 types) and whether severity is available in the chosen DrugBank export.
- Open: agree the value of τ\_high and the annotation guide with the supervisor before week 13.
