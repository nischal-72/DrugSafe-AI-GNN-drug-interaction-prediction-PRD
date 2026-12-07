"""DrugSafe AI web API (PRD 9, FR-C7): POST /api/check, POST /api/predict, GET /api/health, and the page.

Uses the DEMO checkpoint (DECISIONS #28: never for evaluation). Resources (name table, records, predictor,
Groq client) load lazily on the first request. Safety: no query or answer text in logs; JSON errors without
stack traces; an in-memory rate limit per client (the Groq key is limited); a request size limit; JSON with
<, > and & escaped; no CORS. Every response carries DISCLAIMER. The app never states that a combination is safe.

    .venv/Scripts/python.exe -m uvicorn src.app.api:app --host 127.0.0.1 --port 8000
"""

import json
import logging
import re
import time
from collections import defaultdict, deque
from pathlib import Path
from typing import Callable, Deque, Dict, List, Optional

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from starlette.exceptions import HTTPException as StarletteHTTPException

from src.interfaces.llm import load_env
from src.verify.pipeline import MAX_DRUGS, CheckResult, Resources, check, load_resources

ROOT = Path(__file__).resolve().parents[2]
STATIC = Path(__file__).resolve().parent / "static"
logger = logging.getLogger("drugsafe.api")

DISCLAIMER = ("DrugSafe AI is a student research prototype, not medical advice. It can be wrong or incomplete, "
              "and the absence of a warning never means a combination is safe. Always ask a pharmacist or "
              "doctor before combining medicines.")
MODEL_LABEL = "Model prediction (graph neural network, demo checkpoint); not confirmed by a reference record."
MAX_BODY = 16_384  # bytes
DB_ID = re.compile(r"^DB\d{5}$")

TAG_LABELS = {
    "model_predicted_unconfirmed": "model-predicted, unconfirmed",
    "model_reverse_order_only": "model predicts the other direction only",
    "listed_in_drugbank_no_detail": "listed in DrugBank, no detail",
    "listed_unspecified": "listed as interacting; no mechanism or direction verified",
    "implied_by_record": "implied by record",
    "category_level_only": "category level only",
    "different_effect_recorded": "a different effect is recorded",
    "direction_reversed": "record shows the other direction",
    "opposite_effect_recorded": "record shows the opposite effect",
    "interaction_recorded": "interaction recorded",
    "interaction_listed": "listed as interacting in DrugBank",
    "absence_not_provable": "absence cannot be proven",
    "negation_not_provable": "denial cannot be proven",
    "recorded_effect_denied": "denies a recorded effect",
    "implied_effect_denied": "denies an implied effect",
    "conflict_gnn_agrees_with_claim": "model agrees with the claim",
    "mechanism_unspecified": "mechanism not specified",
    "retyped_as_effect": "checked as an effect claim",
    "name_needs_confirmation": "drug name needs confirmation",
    "no_effect_category": "effect not recognised",
    "severity_not_recorded": "severity not in the reference data",
}
REASON_LABELS = {
    "record_confirms": "A reference record supports this.",
    "record_contradicts": "A reference record contradicts this.",
    "no_matching_record": "No reference record for this exact statement.",
    "no_evidence": "No reference record; not confirmed.",
    "low_model_confidence": "No reference record, and the model is not confident.",
    "out_of_scope": "Advice or general statement; not checked.",
    "ambiguous_claim": "The statement is too unclear to check.",
    "unrecognised_drug": "A drug in this statement is not in the reference data.",
}


class SafeJSONResponse(JSONResponse):
    """JSON with <, > and & as \\u escapes, so text from users or the LLM can never be read as markup."""

    def render(self, content) -> bytes:
        s = json.dumps(content, ensure_ascii=False, separators=(",", ":"))
        return s.replace("<", "\\u003c").replace(">", "\\u003e").replace("&", "\\u0026").encode("utf-8")


# ---- schemas (PRD 9.2) ----
class CheckRequest(BaseModel):
    question: str = Field(min_length=1, max_length=1000)
    answer_text: Optional[str] = Field(default=None, max_length=4000)
    ground_answer: bool = True
    drug_overrides: Dict[str, str] = Field(default_factory=dict, max_length=MAX_DRUGS * 2)


class PredictRequest(BaseModel):
    drug_a: str = Field(min_length=1, max_length=100)
    drug_b: str = Field(min_length=1, max_length=100)


class Candidate(BaseModel):
    drugbank_id: str
    name: str


class DrugOut(BaseModel):
    input: str
    drugbank_id: Optional[str] = None
    name: Optional[str] = None
    status: str
    candidates: List[Candidate] = []


class EvidenceOut(BaseModel):
    source: str
    ref: str
    text: str
    probability: Optional[float] = None
    order: Optional[str] = None


class ClaimOut(BaseModel):
    id: str
    text: str
    verdict: str
    reason_code: str
    reason: str
    tags: List[str] = []
    tag_labels: List[str] = []
    note: str = ""
    evidence: List[EvidenceOut] = []


class TypeProb(BaseModel):
    label: int
    type: str
    prob: float


class OrderOut(BaseModel):
    drug1: str
    drug2: str
    top_k: List[TypeProb]
    confidence: float


class GNNOut(BaseModel):
    pair: List[str]
    names: List[str]
    orders: List[OrderOut]  # both drug orders
    model_version: str
    label: str = MODEL_LABEL


class SummaryOut(BaseModel):
    level: str  # caution | no_record_found
    message: str


class CheckResponse(BaseModel):
    status: str
    error: Optional[str] = None
    notes: List[str] = []
    drugs: List[DrugOut] = []
    answer_text: Optional[str] = None
    answer_source: Optional[str] = None  # generated | pasted
    claims_checked: bool = False
    claims: List[ClaimOut] = []
    gnn: List[GNNOut] = []
    summary: Optional[SummaryOut] = None
    disclaimer: str = DISCLAIMER


class PredictResponse(BaseModel):
    gnn: GNNOut
    disclaimer: str = DISCLAIMER


# ---- conversion ----
def gnn_out(res: Resources, a: str, b: str) -> Optional[GNNOut]:
    ev = res.gnn_source.get(a, b) if res.gnn_source is not None else None
    if ev is None:
        return None
    na, nb = res.store.name(a), res.store.name(b)
    orders = [OrderOut(drug1=d1, drug2=d2, confidence=round(o.confidence, 4),
                       top_k=[TypeProb(label=lbl, type=text, prob=round(p, 4)) for lbl, p, text in o.top[:3]])
              for o, d1, d2 in ((ev.forward, na, nb), (ev.reverse, nb, na))]
    return GNNOut(pair=[a, b], names=[na, nb], orders=orders, model_version=ev.model_version)


def check_response(r: CheckResult, res: Resources, pasted: bool) -> CheckResponse:
    drugs = [DrugOut(input=d.text, drugbank_id=d.drug_id, name=d.name, status=d.status,
                     candidates=[Candidate(drugbank_id=c, name=res.store.name(c)) for c in d.candidate_ids])
             for d in r.drugs]
    claims = [ClaimOut(id=c.id, text=c.text, verdict=v.verdict, reason_code=v.reason_code,
                       reason=REASON_LABELS.get(v.reason_code, v.reason_code), tags=v.tags,
                       tag_labels=[TAG_LABELS.get(t, t.replace("_", " ")) for t in v.tags], note=v.note,
                       evidence=[EvidenceOut(source=e.source, ref=e.source_id, text=e.text,
                                             probability=e.probability, order=e.order) for e in v.evidence])
              for c, v in zip(r.claims, r.verdicts)]
    gnn = [g for g in (gnn_out(res, a, b) for a, b in r.pairs) if g is not None]
    summary = None
    if r.summary:
        summary = SummaryOut(level="caution" if "Caution" in r.summary else "no_record_found", message=r.summary)
    return CheckResponse(status=r.status, error=r.error, notes=r.notes, drugs=drugs, answer_text=r.answer,
                         answer_source=("pasted" if pasted else "generated") if r.answer else None,
                         claims_checked=r.claims_checked, claims=claims, gnn=gnn, summary=summary)


def _error(status: int, code: str, message: str, **extra) -> SafeJSONResponse:
    return SafeJSONResponse({"error": code, "message": message, **extra, "disclaimer": DISCLAIMER}, status_code=status)


# ---- app ----
def create_app(resources_factory: Optional[Callable[[], Resources]] = None, rate_limit: int = 20,
               window_s: float = 60.0, env_path: Optional[Path] = ROOT / ".env") -> FastAPI:
    if env_path is not None:
        load_env(env_path)  # names only are set; values are never printed
    app = FastAPI(title="DrugSafe AI", docs_url=None, redoc_url=None, openapi_url=None,
                  default_response_class=SafeJSONResponse)
    state: Dict[str, Optional[Resources]] = {"res": None}
    factory = resources_factory or (lambda: load_resources("demo", data_dir=ROOT / "data",
                                                           config_path=ROOT / "configs/verify.yaml"))
    hits: Dict[str, Deque[float]] = defaultdict(deque)

    def resources() -> Resources:
        if state["res"] is None:
            state["res"] = factory()
        return state["res"]

    @app.middleware("http")
    async def guard(request: Request, call_next):
        if request.url.path.startswith("/api/") and request.method == "POST":
            size = request.headers.get("content-length")
            if size is None or not size.isdigit() or int(size) > MAX_BODY:
                return _error(413, "request_too_large", f"Requests are limited to {MAX_BODY} bytes.")
            client = request.client.host if request.client else "unknown"
            now, q = time.monotonic(), hits[client]
            while q and now - q[0] > window_s:
                q.popleft()
            if len(q) >= rate_limit:
                return _error(429, "rate_limited", f"Too many requests: at most {rate_limit} per minute.")
            q.append(now)
        response = await call_next(request)
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["Content-Security-Policy"] = ("default-src 'self'; script-src 'self'; style-src 'self'; "
                                                       "img-src 'self' data:; object-src 'none'; frame-ancestors 'none'")
        response.headers["Referrer-Policy"] = "no-referrer"
        return response

    @app.exception_handler(RequestValidationError)
    async def invalid(request: Request, exc: RequestValidationError):
        # field names and messages only: never echo the submitted values
        problems = [f"{'.'.join(str(p) for p in e.get('loc', ())[1:]) or 'body'}: {e.get('msg', 'invalid')}"
                    for e in exc.errors()]
        return _error(422, "invalid_request", "The request is not valid.", problems=problems)

    @app.exception_handler(StarletteHTTPException)
    async def http_error(request: Request, exc: StarletteHTTPException):
        return _error(exc.status_code, "http_error", str(exc.detail))

    @app.exception_handler(Exception)
    async def crashed(request: Request, exc: Exception):
        logger.error("unhandled %s on %s", type(exc).__name__, request.url.path)
        return _error(500, "internal_error", "Something went wrong; please try again.")

    @app.get("/api/health")
    def health():
        return {"status": "ok", "predictor": "demo", "resources_loaded": state["res"] is not None,
                "disclaimer": DISCLAIMER}

    @app.post("/api/check", response_model=CheckResponse)
    def api_check(req: CheckRequest):
        if not req.question.strip():
            return _error(422, "invalid_request", "Please enter a question.", problems=["question: empty"])
        res = resources()
        bad = [v for v in req.drug_overrides.values() if not DB_ID.match(v) or v not in res.store.names]
        if bad:
            return _error(400, "unknown_drug_id", "A confirmed drug id is not in the reference data.")
        t0 = time.perf_counter()
        r = check(req.question, ground_answer=req.ground_answer, resources=res,
                  answer_text=(req.answer_text or "").strip() or None, drug_overrides=req.drug_overrides)
        out = check_response(r, res, pasted=bool((req.answer_text or "").strip()))
        logger.info("check status=%s error=%s drugs=%d claims=%d pasted=%s ms=%d", out.status, out.error,
                    len(out.drugs), len(out.claims), out.answer_source == "pasted", (time.perf_counter() - t0) * 1000)
        return out

    @app.post("/api/predict", response_model=PredictResponse)
    def api_predict(req: PredictRequest):
        res = resources()
        ids = []
        for field, value in (("drug_a", req.drug_a.strip()), ("drug_b", req.drug_b.strip())):
            if DB_ID.match(value) and value in res.store.names:
                ids.append(value)
                continue
            m = res.normaliser.resolve(value)
            if m.status != "resolved":
                return _error(400, "drug_not_resolved", f"{field} is {m.status.replace('_', ' ')}.", field=field,
                              drug_status=m.status, candidates=[{"drugbank_id": c, "name": res.store.name(c)}
                                                           for c in m.candidates])
            ids.append(m.drug_id)
        if ids[0] == ids[1]:
            return _error(400, "same_drug", "Please choose two different drugs.")
        g = gnn_out(res, ids[0], ids[1])
        if g is None:
            return _error(422, "no_structure", "No model prediction is available for this pair.")
        logger.info("predict ok")
        return PredictResponse(gnn=g)

    @app.get("/", include_in_schema=False)
    def page():
        return FileResponse(STATIC / "index.html")

    app.mount("/static", StaticFiles(directory=STATIC), name="static")
    return app


app = create_app()  # resources load on the first /api request, not at import
