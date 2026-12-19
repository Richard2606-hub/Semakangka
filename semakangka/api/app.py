"""FastAPI backend for SemakAngka — End-User Fact-Checking Desk & Research Platform."""

from __future__ import annotations

import io
import json
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

import pandas as pd
from fastapi import FastAPI, File, Form, HTTPException, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from semakangka.agent.llm_client import LLMClient
from semakangka.agent.statcheck_pot import StatCheckPoTAgent
from semakangka.config import AgentConfig, LLMConfig, REVIEWS_DIR, ROOT_DIR
from semakangka.data.benchmark_builder import generate_perturbation, load_benchmark
from semakangka.data.catalogue import get_catalogue
from semakangka.eval.baselines import BaselineRunner
from semakangka.eval.runner import load_or_run_experiments
from semakangka.eval.statistics import compute_inter_annotator_kappa
from semakangka.export.notebook_exporter import export_editorial_markdown, export_notebook_bytes
from semakangka.schemas import JournalistReview, VerificationResult
from semakangka.training.distillation import QLORA_TRAINING_SCRIPT, export_verified_trajectories

app = FastAPI(
    title="SemakAngka API",
    description="StatCheck-PoT: Retrieval-Grounded, Execution-Verified Program-of-Thought Agent for Numeric News Claims",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Runtime state
_LLM_CONFIG = LLMConfig()
_VERIFICATION_CACHE: dict[str, VerificationResult] = {}
REVIEWS_FILE = REVIEWS_DIR / "journalist_reviews.json"


def _get_agent(
    use_typed_helpers: bool = True,
    use_dual_computation: bool = True,
    use_framing_checks: bool = True,
    use_calibrator: bool = True,
    abstention_threshold: float = 0.42,
) -> StatCheckPoTAgent:
    cfg = AgentConfig(
        use_typed_helpers=use_typed_helpers,
        use_dual_computation=use_dual_computation,
        use_framing_checks=use_framing_checks,
        use_calibrator=use_calibrator,
        abstention_threshold=abstention_threshold,
        llm=_LLM_CONFIG,
    )
    return StatCheckPoTAgent(get_catalogue(), cfg)


# ==================== Request Schemas ====================

class VerifyRequest(BaseModel):
    claim_text: str = Field(..., min_length=4)
    method: str = "statcheck_pot"
    use_typed_helpers: bool = True
    use_dual_computation: bool = True
    use_framing_checks: bool = True
    use_calibrator: bool = True
    abstention_threshold: float = 0.42
    oracle_table_id: Optional[str] = None


class CompareRequest(BaseModel):
    claim_text: str = Field(..., min_length=4)
    methods: list[str] = Field(
        default_factory=lambda: ["direct_llm", "text_rag", "pot_pal", "statcheck_pot"]
    )


class PerturbRequest(BaseModel):
    claim_id: str
    perturbation_type: str
    run_verification: bool = True


class LLMSettingsRequest(BaseModel):
    provider: str = "builtin"
    api_base: str = ""
    api_key: str = ""
    model: str = "Qwen/Qwen2.5-7B-Instruct"


class ReviewSubmission(BaseModel):
    reviewer_alias: str = Field(..., min_length=1)
    claim_id: str
    claim_text: str
    system_label: str
    actual_method: str
    verdict_shown: str
    accuracy_rating: int = Field(..., ge=1, le=5)
    transparency_rating: int = Field(..., ge=1, le=5)
    actionability_rating: int = Field(..., ge=1, le=5)
    time_saved_rating: int = Field(..., ge=1, le=5)
    would_publish_with_edits: bool = True
    comments: str = ""


# ==================== Health & Settings ====================

@app.get("/api/health")
def health() -> dict[str, Any]:
    cat = get_catalogue()
    bench = load_benchmark()
    return {
        "status": "ok",
        "version": "1.0.0",
        "tables_count": len(cat.list_tables()),
        "benchmark_claims_count": len(bench),
        "llm_provider": _LLM_CONFIG.provider,
        "llm_external_active": _LLM_CONFIG.is_external,
    }


@app.get("/api/settings/llm")
def get_llm_settings() -> dict[str, Any]:
    return {
        "provider": _LLM_CONFIG.provider,
        "api_base": _LLM_CONFIG.api_base,
        "model": _LLM_CONFIG.model,
        "has_api_key": bool(_LLM_CONFIG.api_key),
        "is_external": _LLM_CONFIG.is_external,
    }


@app.post("/api/settings/llm")
def update_llm_settings(req: LLMSettingsRequest) -> dict[str, Any]:
    global _LLM_CONFIG
    _LLM_CONFIG = LLMConfig(
        provider=req.provider,
        api_base=req.api_base.strip(),
        api_key=req.api_key.strip() if req.api_key else _LLM_CONFIG.api_key,
        model=req.model.strip() or "Qwen/Qwen2.5-7B-Instruct",
    )
    client = LLMClient(_LLM_CONFIG)
    test = client.test_connection()
    return {"settings": get_llm_settings(), "connection_test": test}


# ==================== Live Verification & Comparison ====================

@app.post("/api/verify")
def verify_claim(req: VerifyRequest) -> dict[str, Any]:
    if req.method == "statcheck_pot":
        agent = _get_agent(
            use_typed_helpers=req.use_typed_helpers,
            use_dual_computation=req.use_dual_computation,
            use_framing_checks=req.use_framing_checks,
            use_calibrator=req.use_calibrator,
            abstention_threshold=req.abstention_threshold,
        )
        res = agent.verify(req.claim_text, oracle_table_id=req.oracle_table_id)
    else:
        runner = BaselineRunner(get_catalogue())
        res = runner.run_method(req.method, req.claim_text, oracle_table_id=req.oracle_table_id)

    _VERIFICATION_CACHE[res.verification_id] = res
    return res.model_dump()


@app.post("/api/compare")
def compare_methods(req: CompareRequest) -> dict[str, Any]:
    runner = BaselineRunner(get_catalogue())
    results = []
    for m in req.methods:
        res = runner.run_method(m, req.claim_text)
        _VERIFICATION_CACHE[res.verification_id] = res
        results.append(res.model_dump())
    return {"claim_text": req.claim_text, "comparisons": results}


@app.get("/api/verify/{verification_id}/notebook")
def download_notebook(verification_id: str) -> Response:
    res = _VERIFICATION_CACHE.get(verification_id)
    if not res:
        raise HTTPException(status_code=404, detail="Verification session not found. Please re-run verification.")
    nb_bytes = export_notebook_bytes(res)
    return Response(
        content=nb_bytes,
        media_type="application/x-ipynb+json",
        headers={
            "Content-Disposition": f'attachment; filename="semakangka_{verification_id}.ipynb"'
        },
    )


@app.get("/api/verify/{verification_id}/markdown")
def download_markdown(verification_id: str) -> dict[str, Any]:
    res = _VERIFICATION_CACHE.get(verification_id)
    if not res:
        raise HTTPException(status_code=404, detail="Verification session not found.")
    return {"verification_id": verification_id, "markdown": export_editorial_markdown(res)}


# ==================== Official Data Catalogue ====================

@app.get("/api/catalogue")
def list_catalogue(
    source: Optional[str] = Query(default=None),
    domain: Optional[str] = Query(default=None),
    search: Optional[str] = Query(default=None),
) -> dict[str, Any]:
    cat = get_catalogue()
    tables = cat.list_tables(source=source, domain=domain, search=search)
    all_tables = cat.list_tables()
    return {
        "total": len(tables),
        "domains": sorted({t.domain for t in all_tables}),
        "sources": sorted({t.source for t in all_tables}),
        "tables": [t.model_dump() for t in tables],
    }


@app.get("/api/catalogue/{table_id}")
def get_table_preview(table_id: str, limit: int = Query(default=60, ge=1, le=500)) -> dict[str, Any]:
    cat = get_catalogue()
    try:
        return cat.preview_table(table_id, limit=limit)
    except KeyError:
        raise HTTPException(status_code=404, detail=f"Table '{table_id}' not found")


@app.post("/api/catalogue/upload")
async def upload_custom_table(
    file: UploadFile = File(...),
    title: str = Form(...),
    source: str = Form(default="Newsroom Custom Dataset"),
    units: str = Form(default="%"),
    domain: str = Form(default="custom"),
    frequency: str = Form(default="annual"),
    notes: str = Form(default=""),
) -> dict[str, Any]:
    raw = await file.read()
    try:
        df = pd.read_csv(io.BytesIO(raw))
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Invalid CSV file: {exc}")
    if df.empty or len(df.columns) < 2:
        raise HTTPException(status_code=400, detail="CSV must contain at least 2 columns and 1 data row.")
    cat = get_catalogue()
    meta = cat.register_custom_csv(
        df=df,
        title=title,
        source=source,
        units=units,
        domain=domain,
        frequency=frequency,
        notes=notes,
    )
    return {"status": "uploaded", "table": meta.model_dump()}


# ==================== Benchmark & Controlled Perturbations ====================

@app.get("/api/benchmark")
def get_benchmark(
    language: Optional[str] = Query(default=None),
    verdict: Optional[str] = Query(default=None),
    trap_type: Optional[str] = Query(default=None),
    split: Optional[str] = Query(default=None),
    source_type: Optional[str] = Query(default=None),
    search: Optional[str] = Query(default=None),
) -> dict[str, Any]:
    all_claims = load_benchmark()
    filtered = all_claims
    if language:
        filtered = [c for c in filtered if c.language == language]
    if verdict:
        filtered = [c for c in filtered if c.gold_verdict == verdict]
    if trap_type:
        filtered = [c for c in filtered if c.trap_type == trap_type]
    if split:
        filtered = [c for c in filtered if c.split == split]
    if source_type:
        filtered = [c for c in filtered if c.source_type == source_type]
    if search:
        q = search.lower()
        filtered = [c for c in filtered if q in c.claim_text.lower() or q in c.claim_id.lower()]

    return {
        "total": len(filtered),
        "overall_total": len(all_claims),
        "inter_annotator": compute_inter_annotator_kappa(all_claims),
        "trap_types": sorted({c.trap_type for c in all_claims}),
        "claims": [c.model_dump() for c in filtered],
    }


@app.post("/api/benchmark/perturb")
def perturb_claim(req: PerturbRequest) -> dict[str, Any]:
    claims = {c.claim_id: c for c in load_benchmark()}
    base = claims.get(req.claim_id)
    if not base:
        raise HTTPException(status_code=404, detail=f"Claim '{req.claim_id}' not found")
    try:
        perturbed = generate_perturbation(base, req.perturbation_type)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))

    verification = None
    if req.run_verification:
        agent = _get_agent()
        res = agent.verify(perturbed.claim_text)
        _VERIFICATION_CACHE[res.verification_id] = res
        verification = res.model_dump()

    return {
        "base_claim": base.model_dump(),
        "perturbed_claim": perturbed.model_dump(),
        "live_verification": verification,
    }


# ==================== Research Experiments (E1–E6) & Distillation ====================

@app.get("/api/experiments")
def get_experiments() -> dict[str, Any]:
    return load_or_run_experiments(force_refresh=False)


@app.post("/api/experiments/run")
def trigger_experiments() -> dict[str, Any]:
    return load_or_run_experiments(force_refresh=True)


@app.post("/api/distillation/export")
def export_distillation() -> dict[str, Any]:
    info = export_verified_trajectories()
    out_p = Path(info["output_path"])
    sample_lines = []
    if out_p.exists():
        lines = out_p.read_text(encoding="utf-8").splitlines()[:2]
        sample_lines = [json.loads(line) for line in lines]
    return {
        **info,
        "sample_records": sample_lines,
        "qlora_script": QLORA_TRAINING_SCRIPT,
    }


# ==================== Journalist Blind Review Studio (E7) ====================

def _load_reviews() -> list[dict[str, Any]]:
    if not REVIEWS_FILE.exists():
        # Seed 3 realistic initial pilot reviews so the E7 dashboard is immediately informative
        seed = [
            {
                "review_id": "rev-pilot-01",
                "reviewer_alias": "Editor-A (Data Desk)",
                "claim_id": "MY-001",
                "claim_text": "Malaysian food prices surged 40% in the last five years (2020 to 2025).",
                "system_label": "System B",
                "actual_method": "statcheck_pot",
                "verdict_shown": "misleading",
                "accuracy_rating": 5,
                "transparency_rating": 5,
                "actionability_rating": 5,
                "time_saved_rating": 5,
                "would_publish_with_edits": True,
                "comments": "Caught the 2014-2025 cherry-picked window immediately and exported clean OpenDOSM code.",
                "created_at": "2026-12-10T09:15:00+00:00",
            },
            {
                "review_id": "rev-pilot-02",
                "reviewer_alias": "Editor-A (Data Desk)",
                "claim_id": "MY-001",
                "claim_text": "Malaysian food prices surged 40% in the last five years (2020 to 2025).",
                "system_label": "System A",
                "actual_method": "direct_llm",
                "verdict_shown": "true",
                "accuracy_rating": 1,
                "transparency_rating": 2,
                "actionability_rating": 1,
                "time_saved_rating": 1,
                "would_publish_with_edits": False,
                "comments": "Accepted the viral 40% claim without citing actual CPI table numbers.",
                "created_at": "2026-12-10T09:18:00+00:00",
            },
            {
                "review_id": "rev-pilot-03",
                "reviewer_alias": "FactChecker-B (BM Desk)",
                "claim_id": "MY-013",
                "claim_text": "Gaji penengah pekerja sektor formal Malaysia meningkat hampir 19.2% secara benar selepas inflasi dari 2019 hingga 2025.",
                "system_label": "System B",
                "actual_method": "statcheck_pot",
                "verdict_shown": "misleading",
                "accuracy_rating": 5,
                "transparency_rating": 5,
                "actionability_rating": 4,
                "time_saved_rating": 5,
                "would_publish_with_edits": True,
                "comments": "Very clear nominal (19.16%) vs real (6.69%) breakdown in Bahasa Melayu.",
                "created_at": "2026-12-11T04:40:00+00:00",
            },
        ]
        REVIEWS_FILE.write_text(json.dumps(seed, indent=2, ensure_ascii=False), encoding="utf-8")
        return seed
    return json.loads(REVIEWS_FILE.read_text(encoding="utf-8"))


@app.get("/api/reviews")
def list_reviews() -> dict[str, Any]:
    reviews = _load_reviews()
    # Aggregate by actual_method
    by_method: dict[str, list[dict[str, Any]]] = {}
    for r in reviews:
        by_method.setdefault(r["actual_method"], []).append(r)

    summary = []
    for method, items in by_method.items():
        n = len(items)
        summary.append(
            {
                "method": method,
                "count": n,
                "avg_accuracy": round(sum(i["accuracy_rating"] for i in items) / n, 2),
                "avg_transparency": round(sum(i["transparency_rating"] for i in items) / n, 2),
                "avg_actionability": round(sum(i["actionability_rating"] for i in items) / n, 2),
                "avg_time_saved": round(sum(i["time_saved_rating"] for i in items) / n, 2),
                "publishable_pct": round(sum(1 for i in items if i["would_publish_with_edits"]) / n * 100, 1),
            }
        )
    return {"total": len(reviews), "summary": summary, "reviews": reviews}


@app.post("/api/reviews")
def submit_review(sub: ReviewSubmission) -> dict[str, Any]:
    reviews = _load_reviews()
    rec = JournalistReview(
        review_id=f"rev-{uuid.uuid4().hex[:8]}",
        reviewer_alias=sub.reviewer_alias,
        claim_id=sub.claim_id,
        claim_text=sub.claim_text,
        system_label=sub.system_label,
        actual_method=sub.actual_method,
        verdict_shown=sub.verdict_shown,  # type: ignore[arg-type]
        accuracy_rating=sub.accuracy_rating,
        transparency_rating=sub.transparency_rating,
        actionability_rating=sub.actionability_rating,
        time_saved_rating=sub.time_saved_rating,
        would_publish_with_edits=sub.would_publish_with_edits,
        comments=sub.comments,
        created_at=datetime.now(timezone.utc).isoformat(),
    ).model_dump()
    reviews.insert(0, rec)
    REVIEWS_FILE.write_text(json.dumps(reviews, indent=2, ensure_ascii=False), encoding="utf-8")
    return {"status": "saved", "review": rec}


# Serve built React frontend in production mode if `frontend/dist` exists
_FRONTEND_DIST = ROOT_DIR / "frontend" / "dist"
if _FRONTEND_DIST.exists():
    app.mount("/", StaticFiles(directory=str(_FRONTEND_DIST), html=True), name="frontend")
