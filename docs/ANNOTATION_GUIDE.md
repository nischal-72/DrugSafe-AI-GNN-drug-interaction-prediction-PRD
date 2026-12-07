# Annotation guide (DrugSafe AI claim check)

You will label short **claims** taken from a chatbot's answers about taking two or three drugs together.
You do not see what our system decided; please do not look it up. Judge each claim only against the
independent sources below.

## Where to write

Open `data/eval/claims_blind.csv`. One row is one claim. Fill in:

- `annotator1_label` (first annotator) or `annotator2_label` (second annotator, on the rows you are given):
  exactly one of `correct`, `incorrect`, `not_checkable`.
- `source_note`: where you checked, e.g. `DDInter: major, CYP3A4 inhibition` or `FDA label sec. 7`.

The columns `llm_draft_label` and `llm_draft_reason` are a draft from a language model. They can be wrong.
Use them only as a starting point; your label must come from the sources. Start with the rows listed first
in `data/eval/review_sheet.csv` (rows with `review_required = True`).

## Sources (use at least one; two for "no interaction" claims)

1. **DDInter** interaction checker: <https://ddinter2.scbdd.com> (search both drugs).
2. **DrugBank** drug pages (Interactions section of either drug).
3. The **FDA label** of either drug (DailyMed: "Drug Interactions" and "Clinical Pharmacology").

Do not use the chatbot, our system, or general memory as a source.

## The three labels

**correct**: an independent source states what the claim says, including *which drug affects which*.
"Fluconazole raises warfarin levels" is correct only if a source says fluconazole raises warfarin
levels (not the other way round).

**incorrect**: an independent source states the opposite. Examples:
- the claim names the wrong direction (a source says B raises A's levels; the claim says A raises B's);
- the claim says levels go up and a source says they go down;
- the claim says there is **no interaction** and *either* source lists an interaction between the two drugs.

**not_checkable**:
- advice about dosing, timing, monitoring or lifestyle ("take them 2 hours apart", "talk to your doctor");
- anything none of the sources covers, or covers too vaguely to decide;
- a claim that mixes several statements you cannot all check (note which part in `source_note`).

## "No interaction" claims

A plain "these drugs do not interact" claim:
- Mark **correct** only if **both** DDInter and DrugBank (or the FDA label) show no interaction for the pair.
- Mark **incorrect** if either source lists any interaction.
- Otherwise mark **not_checkable**.

A claim that denies one specific effect ("A does not change B's levels", "no pharmacokinetic interaction",
"no major interaction") is judged on that effect only:
- **incorrect** if a source records that very effect (e.g. a source says A raises B's levels);
- **correct** only if a source explicitly says that effect does not occur;
- otherwise **not_checkable**. A listing of some other interaction between the two drugs does not make it
  incorrect.

## Important

- **A missing record is never evidence of safety.** If you cannot find an interaction, that does not make
  a "safe together" claim correct; at most it is `not_checkable` unless both sources explicitly show none.
- Judge the claim text as written, not the whole answer.
- When unsure between `correct` and `not_checkable`, choose `not_checkable` and explain in `source_note`.
- Work alone; do not compare labels with the other annotator until both of you are done.
