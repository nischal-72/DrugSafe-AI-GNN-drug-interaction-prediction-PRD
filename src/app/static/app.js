// DrugSafe AI page. All dynamic text goes through textContent (never markup injection).
"use strict";

const VERDICTS = {
  SUPPORTED: { cls: "supported", icon: "✓", text: "Supported" },
  CONTRADICTED: { cls: "contradicted", icon: "✗", text: "Contradicted" },
  UNVERIFIABLE: { cls: "unverifiable", icon: "⚠", text: "Unverifiable" },
};

const $ = (id) => document.getElementById(id);
let overrides = {};
let lastRequest = null;

function el(tag, opts = {}, children = []) {
  const node = document.createElement(tag);
  if (opts.cls) node.className = opts.cls;
  if (opts.text !== undefined && opts.text !== null) node.textContent = String(opts.text);
  if (opts.attrs) for (const [k, v] of Object.entries(opts.attrs)) node.setAttribute(k, v);
  for (const c of children) if (c) node.appendChild(c);
  return node;
}

function clear(node) {
  while (node.firstChild) node.removeChild(node.firstChild);
}

function setStatus(kind, message) {
  const s = $("status");
  s.hidden = !message;
  s.className = "status " + (kind || "");
  s.textContent = message || "";
}

async function postJSON(url, body) {
  const resp = await fetch(url, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
  });
  let data = null;
  try {
    data = await resp.json();
  } catch (e) {
    data = null;
  }
  if (data && data.disclaimer) $("disclaimer").textContent = data.disclaimer;
  if (!resp.ok) {
    const msg = (data && data.message) || "The request failed (" + resp.status + ").";
    throw new Error(msg);
  }
  return data;
}

function pct(p) {
  return (p * 100).toFixed(1) + "%";
}

function renderConfirm(drugs) {
  const list = $("confirm-list");
  clear(list);
  for (const d of drugs.filter((x) => x.status !== "resolved")) {
    const item = el("div", { cls: "confirm-item" });
    const why = d.status === "ambiguous" ? "could mean more than one drug" : "is not an exact drug name";
    item.appendChild(el("p", { text: "“" + d.input + "” " + why + ". Did you mean:" }));
    const row = el("div", { cls: "candidates" });
    for (const c of d.candidates) {
      const b = el("button", { cls: "candidate", text: c.name + " (" + c.drugbank_id + ")", attrs: { type: "button" } });
      b.addEventListener("click", () => {
        overrides[d.input] = c.drugbank_id;
        submit(lastRequest, true);
      });
      row.appendChild(b);
    }
    if (!d.candidates.length) row.appendChild(el("span", { cls: "muted", text: "No candidates; please rephrase." }));
    item.appendChild(row);
    list.appendChild(item);
  }
  $("confirm").hidden = false;
}

function verdictChip(v) {
  return el("span", { cls: "verdict" }, [
    el("span", { text: v.icon, attrs: { "aria-hidden": "true" } }),
    el("span", { text: v.text }),
  ]);
}

function renderClaim(c) {
  const v = VERDICTS[c.verdict] || VERDICTS.UNVERIFIABLE;
  const li = el("li", { cls: "claim " + v.cls });
  // The verdict and its reason lead; the claim itself is the card's headline.
  li.appendChild(el("div", { cls: "claim-head" }, [
    verdictChip(v),
    el("span", { cls: "claim-reason", text: c.reason }),
  ]));
  li.appendChild(el("p", { cls: "claim-text", text: c.text }));
  if (c.note) li.appendChild(el("p", { cls: "claim-note", text: c.note }));
  if (c.tag_labels.length) {
    const badges = el("div", { cls: "badges" });
    for (const t of c.tag_labels) badges.appendChild(el("span", { cls: "badge", text: t }));
    li.appendChild(badges);
  }
  if (c.evidence.length) {
    const det = el("details");
    det.appendChild(el("summary", { text: "Evidence (" + c.evidence.length + ")" }));
    const ul = el("ul");
    for (const e of c.evidence) {
      const what = e.source === "gnn" ? "Model output" + (e.order ? " (" + e.order + " order)" : "")
        : e.source === "listed" ? "DrugBank list" : "Reference record";
      const item = el("li");
      item.appendChild(el("strong", { text: what + ": " }));
      item.appendChild(el("span", { text: e.text }));
      if (e.probability !== null && e.probability !== undefined) {
        item.appendChild(el("span", { cls: "prob", text: " — p = " + e.probability.toFixed(2) }));
      }
      item.appendChild(el("div", { cls: "ref", text: e.ref }));
      ul.appendChild(item);
    }
    det.appendChild(ul);
    li.appendChild(det);
  }
  return li;
}

/* Verdict tally as a tall segmented bar: one whole split into parts, with a legend and a
   table view, because colour alone never carries the counts. */
function renderTally(claims) {
  const card = $("tally-card");
  // Amber sits between green and red deliberately: adjacent green/red segments measure only
  // ΔE 4.0 under deuteranopia (red/green colour blindness) and would read as one block, while
  // green→amber→red measures 8.9. The order is also the natural ramp: matched, no record,
  // disagrees. Counts repeat in the legend and the table view, so colour is never the only cue.
  const order = ["SUPPORTED", "UNVERIFIABLE", "CONTRADICTED"];
  const counts = {};
  for (const k of order) counts[k] = 0;
  for (const c of claims) if (counts[c.verdict] !== undefined) counts[c.verdict] += 1;
  const total = order.reduce((n, k) => n + counts[k], 0);
  card.hidden = total === 0;
  if (!total) return;

  const bar = $("tally"), legend = $("tally-legend");
  const tbody = $("tally-table").querySelector("tbody");
  clear(bar);
  clear(legend);
  clear(tbody);

  const parts = order.map((k) => [k, counts[k], VERDICTS[k]]).filter(([, n]) => n > 0);
  bar.setAttribute("aria-label", "Of " + total + " claims checked: "
    + parts.map(([, n, v]) => n + " " + v.text.toLowerCase()).join(", ") + ".");

  for (const [, n, v] of parts) {
    const share = n / total;
    const seg = el("div", {
      cls: "tally-seg " + v.cls,
      // A block too narrow for its label prints none; the value stays in the table view.
      text: share >= 0.12 ? String(n) : "",
      attrs: { title: v.text + ": " + n + " of " + total + " (" + pct(share) + ")" },
    });
    seg.style.flexGrow = String(n);
    bar.appendChild(seg);
  }
  for (const [, n, v] of parts) {
    legend.appendChild(el("li", {}, [
      el("span", { cls: "swatch " + v.cls, attrs: { "aria-hidden": "true" } }),
      el("span", { text: v.text }),
    ]));
    const row = el("tr");
    row.appendChild(el("th", { text: v.text, attrs: { scope: "row" } }));
    row.appendChild(el("td", { text: String(n) }));
    row.appendChild(el("td", { text: pct(n / total) }));
    tbody.appendChild(row);
  }
}

function renderGNN(gnn) {
  const box = $("gnn");
  clear(box);
  $("gnn-card").hidden = !gnn.length;
  if (!gnn.length) return;
  $("gnn-label").textContent = gnn[0].label;
  for (const g of gnn) {
    const pair = el("div", { cls: "gnn-pair" });
    pair.appendChild(el("h4", { text: g.names[0] + " + " + g.names[1] }));
    for (const o of g.orders) {
      const col = el("div", { cls: "gnn-order" });
      // Direction shown explicitly: the model is order-aware and the two orders often differ.
      col.appendChild(el("div", { cls: "direction" }, [
        el("span", { cls: "dir-drug", text: o.drug1 }),
        el("span", { cls: "dir-arrow", text: "affects ▶", attrs: { "aria-label": "affects" } }),
        el("span", { cls: "dir-drug", text: o.drug2 }),
        el("span", { cls: "dir-conf", text: "top probability " + pct(o.confidence) }),
      ]));
      const bars = el("div", { cls: "bars" });
      for (const t of o.top_k) {
        const row = el("div", { cls: "bar-row", attrs: { title: t.type + " — " + pct(t.prob) } });
        row.appendChild(el("div", { cls: "bar-label", text: t.type }));
        const fill = el("span", { cls: "bar-fill" });
        fill.style.width = (t.prob * 100).toFixed(1) + "%";
        row.appendChild(el("div", { cls: "bar-track" }, [fill]));
        row.appendChild(el("span", { cls: "bar-value", text: pct(t.prob) }));
        bars.appendChild(row);
      }
      col.appendChild(bars);
      pair.appendChild(col);
    }
    pair.appendChild(el("p", { cls: "muted model-version", text: "Model version " + g.model_version }));
    box.appendChild(pair);
  }
}

function renderResults(data) {
  $("confirm").hidden = true;
  $("results").hidden = false;
  $("explainer").hidden = true;  // the legend has done its job once real verdicts are on screen
  const sum = $("summary");
  sum.className = "card summary " + (data.summary ? data.summary.level : "");
  sum.textContent = data.summary ? data.summary.message : "No summary is available for this question.";

  const notes = $("notes");
  clear(notes);
  for (const n of data.notes) notes.appendChild(el("li", { text: n }));

  const claims = $("claims");
  clear(claims);
  const src = $("answer-source");
  if (data.answer_text) {
    src.textContent = data.answer_source === "pasted" ? "Pasted answer, checked claim by claim:"
      : "Generated answer, checked claim by claim:";
  } else {
    src.textContent = "No answer was produced; only the reference data was checked.";
  }
  if (data.answer_text && !data.claims_checked) {
    src.textContent = "This answer could not be checked claim by claim. Treat it as unverified.";
  }
  for (const c of data.claims) claims.appendChild(renderClaim(c));
  renderTally(data.claims);
  $("raw-answer").textContent = data.answer_text || "(no answer)";
  renderGNN(data.gnn);
}

async function submit(body, keepOverrides) {
  if (!keepOverrides) overrides = {};
  const req = Object.assign({}, body, { drug_overrides: overrides });
  lastRequest = body;
  $("submit").disabled = true;
  setStatus("loading", "Checking… this can take up to a minute.");
  $("results").hidden = true;
  $("skeleton").hidden = false;  // the Groq round-trip is slow; show the shape of what is coming
  try {
    const data = await postJSON("/api/check", req);
    setStatus("", "");
    if (data.status === "needs_confirmation") {
      renderConfirm(data.drugs);
    } else if (data.status === "error") {
      $("confirm").hidden = true;
      setStatus("error", data.notes.join(" ") || "The question could not be checked.");
    } else {
      renderResults(data);
    }
  } catch (err) {
    setStatus("error", err.message || "Something went wrong.");
  } finally {
    $("submit").disabled = false;
    $("skeleton").hidden = true;
  }
}

document.addEventListener("DOMContentLoaded", () => {
  for (const b of document.querySelectorAll(".example")) {
    b.addEventListener("click", () => {
      $("question").value = b.textContent;
      $("question").focus();
    });
  }
  $("paste-toggle").addEventListener("change", (e) => {
    $("paste-box").hidden = !e.target.checked;
  });
  $("raw-toggle").addEventListener("change", (e) => {
    $("raw-view").hidden = !e.target.checked;
    $("answer-views").classList.toggle("side-by-side", e.target.checked);
  });
  $("ask-form").addEventListener("submit", (e) => {
    e.preventDefault();
    const question = $("question").value.trim();
    if (!question) {
      setStatus("error", "Please enter a question.");
      return;
    }
    const body = { question: question, ground_answer: true };
    const pasted = $("answer-text").value.trim();
    if ($("paste-toggle").checked && pasted) body.answer_text = pasted;
    submit(body, false);
  });
});
