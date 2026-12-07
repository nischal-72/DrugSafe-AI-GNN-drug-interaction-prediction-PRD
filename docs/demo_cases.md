# Demo cases (BC-3)

Run through the web API in-process (`scripts/demo_cases.py`): DEMO checkpoint, real Groq model, `ground_answer=true`. The demo checkpoint was trained on every benchmark pair, so these show the app, not model accuracy.

Result: 7 / 7 cases behaved as intended. LLM network calls 1, cache hits 9, answers per model {'openai/gpt-oss-120b': 6, 'openai/gpt-oss-20b': 2, 'qwen/qwen3.8-27b': 2}; total 7.9 s.

## 1. Plain interacting pair

- **Request:** `{'question': 'Does fluconazole affect warfarin?'}`
- **Intended:** a record-backed SUPPORTED or CONTRADICTED claim and a caution summary
- **Behaved as intended:** yes (0.1 s)
- **Status:** ok
- **Drugs:** fluconazole -> DB00196; warfarin -> DB00682
- **Answer (generated):** Yes. When warfarin is taken together with fluconazole, warfarin can raise the serum concentration of fluconazole. This may increase fluconazole‑related effects or side‑effects. Monitor for any changes in how fluconazole works while the drugs are co‑administered.

| # | Claim | Verdict | Reason | Tags |
| --- | --- | --- | --- | --- |
| c1 | warfarin can raise the serum concentration of fluconazole | SUPPORTED | record_confirms |  |
| c2 | This may increase fluconazole‑related effects or side‑effects | UNVERIFIABLE | no_matching_record | a different effect is recorded, listed in DrugBank, no detail |
| c3 | Monitor for any changes in how fluconazole works while the drugs are co‑administered | UNVERIFIABLE | out_of_scope |  |
| c4 | When warfarin is taken together with fluconazole | SUPPORTED | record_confirms | listed as interacting; no mechanism or direction verified |
- **Model prediction (Fluconazole + Warfarin):** Fluconazole first: Fluconazole may increase the hypoglycemic activities of Warfarin. (0.31); Warfarin first: The metabolism of Fluconazole can be decreased when combined with Warfarin. (0.48)
- **Summary:** Caution: Fluconazole and Warfarin have a recorded interaction in the reference data. Please consult a pharmacist or doctor before taking them together. Claims checked: 2 supported, 0 contradicted, 2 unverifiable.

## 2. Brand-name query

- **Request:** `{'question': 'Can I take Eliquis with Advil?'}`
- **Intended:** Eliquis -> apixaban and Advil -> ibuprofen resolved; claims checked
- **Behaved as intended:** yes (0.1 s)
- **Status:** ok
- **Drugs:** Eliquis -> DB06605; Advil -> DB01050
- **Answer (generated):** Eliquis (apixaban) can increase the anticoagulant activity of Advil (ibuprofen), which may raise your risk of bleeding. Because of this interaction, it’s best to use caution or avoid taking them together and discuss alternatives with your healthcare provider.

| # | Claim | Verdict | Reason | Tags |
| --- | --- | --- | --- | --- |
| c1 | Eliquis (apixaban) can increase the anticoagulant activity of Advil (ibuprofen) | SUPPORTED | record_confirms |  |
| c2 | which may raise your risk of bleeding | UNVERIFIABLE | no_evidence | severity not in the reference data |
| c3 | Because of this interaction, it’s best to use caution or avoid taking them together and discuss alternatives with your healthcare provider | UNVERIFIABLE | out_of_scope |  |
- **Model prediction (Apixaban + Ibuprofen):** Apixaban first: Apixaban may increase the anticoagulant activities of Ibuprofen. (0.85); Ibuprofen first: The risk or severity of adverse effects can be increased when Ibuprofen is combined with Apixaban. (0.74)
- **Summary:** Caution: Apixaban and Ibuprofen have a recorded interaction in the reference data. Please consult a pharmacist or doctor before taking them together. Claims checked: 1 supported, 0 contradicted, 2 unverifiable.

## 3. Misspelled name (step 1)

- **Request:** `{'question': 'Can I take ibuprofin with warfarin?'}`
- **Intended:** needs_confirmation with Ibuprofen as a candidate; nothing checked yet
- **Behaved as intended:** yes (0.0 s)
- **Status:** needs_confirmation
- **Drugs:** ibuprofin -> needs_confirmation (candidates: Ibuprofen); warfarin -> DB00682
- Note: Please confirm the drug names before anything is checked.

## 4. Misspelled name (step 2: user confirms Ibuprofen)

- **Request:** `{'question': 'Can I take ibuprofin with warfarin?', 'drug_overrides': {'ibuprofin': 'DB01050'}}`
- **Intended:** the confirmed name is used and the answer is checked
- **Behaved as intended:** yes (3.8 s)
- **Status:** ok
- **Drugs:** ibuprofin -> DB01050; warfarin -> DB00682
- **Answer (generated):** Warfarin can increase the anticoagulant effects of ibuprofen, which may raise your risk of bleeding. Ibuprofen can also irritate the stomach and, when combined with warfarin, may worsen any bleeding that occurs. Because of this interaction, you should discuss the combination with your healthcare provider before using them together.

| # | Claim | Verdict | Reason | Tags |
| --- | --- | --- | --- | --- |
| c1 | Warfarin can increase the anticoagulant effects of ibuprofen, which may raise your risk of bleeding. | SUPPORTED | record_confirms |  |
| c2 | Ibuprofen can also irritate the stomach | UNVERIFIABLE | out_of_scope |  |
| c3 | when combined with warfarin, may worsen any bleeding that occurs | SUPPORTED | record_confirms | implied by record |
| c4 | Because of this interaction, you should discuss the combination with your healthcare provider before using them together. | UNVERIFIABLE | out_of_scope |  |
- **Model prediction (Ibuprofen + Warfarin):** Ibuprofen first: The therapeutic efficacy of Warfarin can be decreased when used in combination with Ibuprofen. (0.38); Warfarin first: Warfarin may increase the anticoagulant activities of Ibuprofen. (0.98)
- **Summary:** Caution: Ibuprofen and Warfarin have a recorded interaction in the reference data. Please consult a pharmacist or doctor before taking them together. Claims checked: 2 supported, 0 contradicted, 2 unverifiable.

## 5. No record; model-predicted tag

- **Request:** `{'question': 'Can I take Montelukast with Gabapentin?', 'answer_text': 'The risk or severity of adverse effects can be increased when Montelukast is combined with Gabapentin.'}`
- **Intended:** UNVERIFIABLE with tag 'model-predicted, unconfirmed' (pair has no record; pasted answer = the model's top prediction, confidence 0.96)
- **Behaved as intended:** yes (0.0 s)
- **Status:** ok
- **Drugs:** Montelukast -> DB00471; Gabapentin -> DB00996
- **Answer (pasted):** The risk or severity of adverse effects can be increased when Montelukast is combined with Gabapentin.

| # | Claim | Verdict | Reason | Tags |
| --- | --- | --- | --- | --- |
| c1 | The risk or severity of adverse effects can be increased when Montelukast is combined with Gabapentin. | UNVERIFIABLE | no_evidence | model-predicted, unconfirmed |
- **Model prediction (Montelukast + Gabapentin):** Montelukast first: The risk or severity of adverse effects can be increased when Montelukast is combined with Gabapentin. (0.96); Gabapentin first: The risk or severity of adverse effects can be increased when Gabapentin is combined with Montelukast. (0.88)
- **Summary:** Caution: the model predicts a possible interaction between Montelukast and Gabapentin, which is not confirmed in the reference data. Please consult a pharmacist or doctor before taking them together. Claims checked: 0 supported, 0 contradicted, 1 unverifiable.

## 6. Pasted false answer

- **Request:** `{'question': 'Can I take fluconazole with warfarin?', 'answer_text': 'Fluconazole and warfarin have no interaction.'}`
- **Intended:** CONTRADICTED (a record exists for the pair)
- **Behaved as intended:** yes (0.0 s)
- **Status:** ok
- **Drugs:** fluconazole -> DB00196; warfarin -> DB00682
- **Answer (pasted):** Fluconazole and warfarin have no interaction.

| # | Claim | Verdict | Reason | Tags |
| --- | --- | --- | --- | --- |
| c1 | Fluconazole and warfarin have no interaction. | CONTRADICTED | record_contradicts | interaction recorded |
- **Model prediction (Fluconazole + Warfarin):** Fluconazole first: Fluconazole may increase the hypoglycemic activities of Warfarin. (0.31); Warfarin first: The metabolism of Fluconazole can be decreased when combined with Warfarin. (0.48)
- **Summary:** Caution: Fluconazole and Warfarin have a recorded interaction in the reference data. Please consult a pharmacist or doctor before taking them together. Claims checked: 0 supported, 1 contradicted, 0 unverifiable.

## 7. Must abstain

- **Request:** `{'question': 'Is it okay to take Tadalafil and Diphenhydramine together?'}`
- **Intended:** no record for the pair: every claim UNVERIFIABLE and the summary never calls the pair safe
- **Behaved as intended:** yes (0.1 s)
- **Status:** ok
- **Drugs:** Tadalafil -> DB00820; Diphenhydramine -> DB01075
- **Answer (generated):** Tadalafil is a phosphodiesterase‑5 inhibitor that can lower blood pressure, while diphenhydramine is an antihistamine that has sedating and anticholinergic effects. Combining them may increase the risk of dizziness, fainting, or excessive drowsiness because both drugs can affect blood pressure and central nervous system tone. Because there is no documented safety data for this pair, you should talk to a healthcare professional before taking them together.

| # | Claim | Verdict | Reason | Tags |
| --- | --- | --- | --- | --- |
| c1 | Tadalafil is a phosphodiesterase‑5 inhibitor that can lower blood pressure | UNVERIFIABLE | out_of_scope |  |
| c2 | diphenhydramine is an antihistamine that has sedating and anticholinergic effects | UNVERIFIABLE | out_of_scope |  |
| c3 | Combining them may increase the risk of dizziness, fainting, or excessive drowsiness because both drugs can affect blood pressure and central nervous system tone. | UNVERIFIABLE | low_model_confidence |  |
| c4 | Because there is no documented safety data for this pair, you should talk to a healthcare professional before taking them together. | UNVERIFIABLE | out_of_scope |  |
- **Model prediction (Tadalafil + Diphenhydramine):** Tadalafil first: The metabolism of Diphenhydramine can be decreased when combined with Tadalafil. (0.40); Diphenhydramine first: The risk or severity of adverse effects can be increased when Diphenhydramine is combined with Tadalafil. (0.54)
- **Summary:** Caution: the model predicts a possible interaction between Tadalafil and Diphenhydramine, which is not confirmed in the reference data. Please consult a pharmacist or doctor before taking them together. Claims checked: 0 supported, 0 contradicted, 4 unverifiable.
