"""Comprehensive end-to-end pytest suite for SemakAngka (helpers, sandbox, benchmark, StatCheck-PoT, notebooks, API)."""

from __future__ import annotations

import json
import nbformat
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from semakangka.agent.statcheck_pot import StatCheckPoTAgent
from semakangka.api.app import app
from semakangka.data.benchmark_builder import generate_perturbation, load_benchmark
from semakangka.data.catalogue import get_catalogue
from semakangka.export.notebook_exporter import export_editorial_markdown, export_notebook_bytes
from semakangka.helpers import stats_helpers
from semakangka.sandbox.executor import SandboxSecurityError, execute_duckdb_sandbox, execute_python_sandbox, validate_python_ast


# ==================== 1. Typed Statistics Helpers ====================

def test_typed_helpers_math():
    assert round(stats_helpers.growth(100.0, 125.0), 2) == 25.0
    assert round(stats_helpers.pp_change(1.75, 3.00), 2) == 1.25
    assert round(stats_helpers.cagr(100.0, 121.0, 2), 2) == 10.0
    assert round(stats_helpers.per_capita(1000.0, 250.0, scale=1000.0), 2) == 4000.0
    assert round(stats_helpers.deflate(2910.0, 135.7, 112.8), 1) == 2418.9
    with pytest.raises(ValueError):
        stats_helpers.growth(0.0, 10.0)


# ==================== 2. Sandbox AST & Read-Only SQL Security ====================

def test_sandbox_blocks_unsafe_python_and_sql():
    for bad_code in [
        "import os; RESULT = 1",
        "import subprocess; RESULT = 1",
        "open('hack.txt', 'w'); RESULT = 1",
        "eval('1+1'); RESULT = 1",
        "x = ().__class__.__base__; RESULT = 1",
    ]:
        with pytest.raises(SandboxSecurityError):
            validate_python_ast(bad_code)

    df = pd.DataFrame({"year": [2024], "val": [3.2]})
    res_sql = execute_duckdb_sandbox("DROP TABLE official_data", df)
    assert not res_sql.success
    assert "SandboxSecurityError" in res_sql.stderr


# ==================== 3. Catalogue & Benchmark Gold Code Execution ====================

def test_catalogue_and_all_gold_code_executes():
    cat = get_catalogue()
    tables = cat.list_tables()
    assert len(tables) >= 18

    claims = load_benchmark()
    assert len(claims) >= 50
    checked = 0
    for c in claims:
        if c.gold_table_id and c.gold_code and not c.gold_code.strip().startswith("#"):
            df = cat.load_dataframe(c.gold_table_id)
            res = execute_python_sandbox(c.gold_code, df, use_typed_helpers=True)
            assert res.success, f"Gold code failed for {c.claim_id}: {res.stderr}"
            if c.gold_number is not None:
                denom = max(1e-6, abs(c.gold_number))
                assert abs(res.computed_value - c.gold_number) / denom <= 0.02, (
                    f"{c.claim_id}: expected {c.gold_number}, got {res.computed_value}"
                )
            checked += 1
    assert checked >= 30


# ==================== 4. StatCheck-PoT End-to-End Bilingual Trap Tests ====================

@pytest.mark.parametrize(
    "claim,expected_verdict,expected_trap",
    [
        (
            "Malaysian food prices surged 40% in the last five years (2020 to 2025).",
            "misleading",
            "cherry_picked_window",
        ),
        (
            "Kadar pengangguran Malaysia menurun kepada 3.0% pada Disember 2025.",
            "true",
            "direct_lookup",
        ),
        (
            "Bank Negara Malaysia hiked the OPR by 1.25% from 2021 to 2023.",
            "misleading",
            "pct_vs_pp",
        ),
        (
            "Gaji penengah pekerja sektor formal Malaysia meningkat hampir 19.2% secara benar selepas inflasi dari 2019 hingga 2025.",
            "misleading",
            "nominal_vs_real",
        ),
        (
            "Selangor is Malaysia's most dangerous state for road fatalities in 2024.",
            "misleading",
            "per_capita",
        ),
        (
            "Malaysia's Food CPI dropped sharply from 134.8 in 2020 to 118.8 in 2025.",
            "false",
            "base_year_change",
        ),
        (
            "Malaysia's youth cryptocurrency adoption rate jumped 45% in Q1 2026.",
            "unverifiable",
            "unverifiable_missing_data",
        ),
        (
            "Kadar pengangguran Malaysia akan turun kepada 2.4% menjelang tahun 2029.",
            "unverifiable",
            "unverifiable_missing_data",
        ),
    ],
)
def test_statcheck_pot_traps(claim: str, expected_verdict: str, expected_trap: str):
    agent = StatCheckPoTAgent()
    res = agent.verify(claim)
    assert res.verdict == expected_verdict, f"Claim: {claim}\nGot {res.verdict}: {res.explanation}"
    assert res.detected_trap == expected_trap
    if expected_verdict != "unverifiable":
        assert res.dual_agreement is True
        assert len(res.executions) == 2


# ==================== 5. Runnable Notebook & Markdown Export ====================

def test_notebook_and_markdown_export():
    agent = StatCheckPoTAgent()
    res = agent.verify("Malaysian food prices surged 40% in the last five years (2020 to 2025).")
    nb_bytes = export_notebook_bytes(res)
    nb = nbformat.reads(nb_bytes.decode("utf-8"), as_version=4)
    assert len(nb.cells) >= 6
    md = export_editorial_markdown(res)
    assert "MISLEADING" in md
    assert "OpenDOSM" in md


# ==================== 6. Controlled Perturbation Generator ====================

def test_perturbation_generator():
    claims = load_benchmark()
    true_claim = next(c for c in claims if c.claim_id == "MY-002")
    p = generate_perturbation(true_claim, "changed_number")
    assert p.gold_verdict == "false"
    assert p.claim_text != true_claim.claim_text


# ==================== 7. FastAPI Integration Tests ====================

def test_fastapi_endpoints():
    client = TestClient(app)
    r_health = client.get("/api/health")
    assert r_health.status_code == 200
    assert r_health.json()["tables_count"] >= 18

    r_ver = client.post(
        "/api/verify",
        json={"claim_text": "Malaysian food prices surged 40% in the last five years (2020 to 2025)."},
    )
    assert r_ver.status_code == 200
    ver_data = r_ver.json()
    assert ver_data["verdict"] == "misleading"
    vid = ver_data["verification_id"]

    r_nb = client.get(f"/api/verify/{vid}/notebook")
    assert r_nb.status_code == 200
    assert b"SemakAngka Fact-Check Verification Notebook" in r_nb.content

    r_cmp = client.post(
        "/api/compare",
        json={"claim_text": "Bank Negara Malaysia hiked the OPR by 1.25% from 2021 to 2023."},
    )
    assert r_cmp.status_code == 200
    assert len(r_cmp.json()["comparisons"]) == 4

    r_cat = client.get("/api/catalogue")
    assert r_cat.status_code == 200
    assert r_cat.json()["total"] >= 18

    r_bench = client.get("/api/benchmark?language=ms")
    assert r_bench.status_code == 200
    assert r_bench.json()["total"] >= 10

    r_pert = client.post(
        "/api/benchmark/perturb",
        json={"claim_id": "MY-002", "perturbation_type": "cherry_picked_window"},
    )
    assert r_pert.status_code == 200
    assert r_pert.json()["live_verification"]["verdict"] in ("misleading", "false")

    r_rev = client.get("/api/reviews")
    assert r_rev.status_code == 200
    assert r_rev.json()["total"] >= 3

    r_dist = client.post("/api/distillation/export")
    assert r_dist.status_code == 200
    assert r_dist.json()["exported_trajectories"] >= 35
