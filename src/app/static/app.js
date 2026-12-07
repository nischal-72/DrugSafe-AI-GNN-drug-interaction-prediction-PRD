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

function renderClaim(c) {
  const v = VERDICTS[c.verdict] || VERDICTS.UNVERIFIABLE;
  const li = el("li", { cls: "claim " + v.cls });
  li.appendChild(el("span", { cls: "verdict" }, [
    el("span", { text: v.icon, attrs: { "aria-hidden": "true" } }),
    el("span", { text: v.text }),
  ]));
  li.appendChild(el("p", { cls: "claim-text", text: c.text }));
  li.appendChild(el("p", { cls: "reason", text: c.reason }));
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

function renderGNN(gnn) {
  const box = $("gnn");
  clear(box);
  $("gnn-card").hidden = !gnn.length;
  if (!gnn.length) return;
  $("gnn-label").textContent = gnn[0].label;
  for (const g of gnn) {
    const pair = el("div", { cls: "gnn-pair" });
    pair.appendChild(el("h4", { text: g.names[0] + " + " + g.names[1] }));
    const orders = el("div", { cls: "gnn-orders" });
    for (const o of g.orders) {
      const col = el("div", { cls: "gnn-order" });
      col.appendChild(el("h5", { text: o.drug1 + " as the affecting drug (confidence " + pct(o.confidence) + ")" }));
      const ol = el("ol");
      for (const t of o.top_k) {
        ol.appendChild(el("li", {}, [el("span", { text: t.type + " " }), el("span", { cls: "prob", text: pct(t.prob) })]));
      }
      col.appendChild(ol);
      orders.appendChild(col);
    }
    pair.appendChild(orders);
    pair.appendChild(el("p", { cls: "muted", text: "Model version " + g.model_version }));
    box.appendChild(pair);
  }
}

function renderResults(data) {
  $("confirm").hidden = true;
  $("results").hidden = false;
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
