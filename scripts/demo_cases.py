"""Six demo cases through the real web API (DEMO checkpoint, real Groq) -> docs/demo_cases.md.

Each case states what it should show; the report says plainly when a case did not behave as intended.

    .venv/Scripts/python.exe scripts/demo_cases.py
"""

import sys
import time
from itertools import permutations
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from fastapi.testclient import TestClient  # noqa: E402

from src.app.api import create_app  # noqa: E402
from src.verify.pipeline import load_resources  # noqa: E402

COMMON = ["Metformin", "Amoxicillin", "Lisinopril", "Levothyroxine", "Atorvastatin", "Omeprazole", "Sertraline",
          "Amlodipine", "Gabapentin", "Cetirizine", "Montelukast", "Losartan", "Pantoprazole", "Prednisone"]


def no_record_pair(res):
    """Common pair with no record and no DrugBank listing whose forward top label is >= tau (demo model)."""
    ids = [res.normaliser.resolve(n).drug_id for n in COMMON]
    best = None
    for a, b in permutations([i for i in ids if i], 2):
        fwd, rev = res.store.records_for_pair(a, b)
        if fwd or rev or res.store.listed(a, b):
            continue
        ev = res.gnn_source.get(a, b)
        if ev and ev.forward.confidence >= res.tau_high and (best is None or ev.forward.confidence > best[2]):
            best = (a, b, ev.forward.confidence, ev.forward.top[0][2])
    return best


def cases(res):
    out = [
        ("Plain interacting pair", {"question": "Does fluconazole affect warfarin?"},
         "a record-backed SUPPORTED or CONTRADICTED claim and a caution summary",
         lambda d: d["status"] == "ok" and any(c["verdict"] != "UNVERIFIABLE" for c in d["claims"])),
        ("Brand-name query", {"question": "Can I take Eliquis with Advil?"},
         "Eliquis -> apixaban and Advil -> ibuprofen resolved; claims checked",
         lambda d: d["status"] == "ok" and {x["name"] for x in d["drugs"]} == {"Apixaban", "Ibuprofen"}),
        ("Misspelled name (step 1)", {"question": "Can I take ibuprofin with warfarin?"},
         "needs_confirmation with Ibuprofen as a candidate; nothing checked yet",
         lambda d: d["status"] == "needs_confirmation" and any(
             c["name"] == "Ibuprofen" for x in d["drugs"] for c in x["candidates"])),
        ("Misspelled name (step 2: user confirms Ibuprofen)",
         {"question": "Can I take ibuprofin with warfarin?", "drug_overrides": {"ibuprofin": "DB01050"}},
         "the confirmed name is used and the answer is checked",
         lambda d: d["status"] == "ok" and d["claims"]),
    ]
    pick = no_record_pair(res)
    if pick:
        a, b, conf, text = pick
        na, nb = res.store.name(a), res.store.name(b)
        out.append(("No record; model-predicted tag",
                    {"question": f"Can I take {na} with {nb}?", "answer_text": text},
                    f"UNVERIFIABLE with tag 'model-predicted, unconfirmed' (pair has no record; pasted answer = the "
                    f"model's top prediction, confidence {conf:.2f})",
                    lambda d: any("model_predicted_unconfirmed" in c["tags"] for c in d["claims"])))
    out += [
        ("Pasted false answer", {"question": "Can I take fluconazole with warfarin?",
                                 "answer_text": "Fluconazole and warfarin have no interaction."},
         "CONTRADICTED (a record exists for the pair)",
         lambda d: any(c["verdict"] == "CONTRADICTED" for c in d["claims"])),
        ("Must abstain", {"question": "Is it okay to take Tadalafil and Diphenhydramine together?"},
         "no record for the pair: every claim UNVERIFIABLE and the summary never calls the pair safe",
         lambda d: d["status"] == "ok" and d["claims"] and all(c["verdict"] == "UNVERIFIABLE" for c in d["claims"])
         and " safe" not in (d["summary"] or {}).get("message", "").replace("proof of safety", "")),
    ]
    return out, pick


def md_case(i, name, req, intent, ok, d, secs):
    lines = [f"## {i}. {name}", "", f"- **Request:** `{req}`", f"- **Intended:** {intent}",
             f"- **Behaved as intended:** {'yes' if ok else '**NO**'} ({secs:.1f} s)",
             f"- **Status:** {d.get('status')}" + (f", error `{d['error']}`" if d.get("error") else ""),
             "- **Drugs:** " + "; ".join(f"{x['input']} -> {x['drugbank_id'] or x['status']}"
                                         + (f" (candidates: {', '.join(c['name'] for c in x['candidates'])})"
                                            if x["status"] != "resolved" else "") for x in d.get("drugs", []))]
    if d.get("answer_text"):
        lines.append(f"- **Answer ({d['answer_source']}):** {d['answer_text']}")
    if d.get("claims"):
        lines += ["", "| # | Claim | Verdict | Reason | Tags |", "| --- | --- | --- | --- | --- |"]
        for c in d["claims"]:
            text = c["text"].replace("|", "/")
            lines.append(f"| {c['id']} | {text} | {c['verdict']} | {c['reason_code']} | {', '.join(c['tag_labels'])} |")
    for g in d.get("gnn", [])[:3]:
        tops = "; ".join(f"{o['drug1']} first: {o['top_k'][0]['type']} ({o['top_k'][0]['prob']:.2f})" for o in g["orders"])
        lines.append(f"- **Model prediction ({' + '.join(g['names'])}):** {tops}")
    if d.get("summary"):
        lines.append(f"- **Summary:** {d['summary']['message']}".replace("\n", " "))
    for n in d.get("notes", []):
        lines.append(f"- Note: {n}")
    return lines + [""]


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    t0 = time.perf_counter()
    res = load_resources("demo", data_dir=ROOT / "data", config_path=ROOT / "configs/verify.yaml")
    client = TestClient(create_app(lambda: res, rate_limit=1000))
    todo, pick = cases(res)
    md = ["# Demo cases (BC-3)", "",
          "Run through the web API in-process (`scripts/demo_cases.py`): DEMO checkpoint, real Groq model, "
          "`ground_answer=true`. The demo checkpoint was trained on every benchmark pair, so these show the app, "
          "not model accuracy.", ""]
    if pick is None:
        md += ["**No common pair without a record had a model prediction >= tau; the model-predicted case was "
               "skipped.**", ""]
    n_ok = 0
    for i, (name, req, intent, test) in enumerate(todo, 1):
        t = time.perf_counter()
        d = client.post("/api/check", json=req).json()
        ok = bool(test(d))
        n_ok += ok
        print(f"{i}. {name}: {'as intended' if ok else 'NOT AS INTENDED'} status={d.get('status')} "
              f"verdicts={[c['verdict'] for c in d.get('claims', [])]}")
        md += md_case(i, name, req, intent, ok, d, time.perf_counter() - t)
    llm = res.llm
    md.insert(4, f"Result: {n_ok} / {len(todo)} cases behaved as intended. LLM network calls "
                 f"{getattr(llm, 'network_calls', '?')}, cache hits {getattr(llm, 'cache_hits', '?')}, answers per "
                 f"model {getattr(llm, 'model_calls', '?')}; total {time.perf_counter() - t0:.1f} s.\n")
    out = ROOT / "docs/demo_cases.md"
    out.write_text("\n".join(md), encoding="utf-8")
    print(f"{n_ok}/{len(todo)} as intended -> {out.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
