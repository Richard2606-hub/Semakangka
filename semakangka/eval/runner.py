"""Runs all SemakAngka Research Experiments (E1–E6) and builds the Hypothesis Scorecard (H1–H6)."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

from semakangka.config import EXPERIMENTS_DIR
from semakangka.data.benchmark_builder import load_benchmark
from semakangka.data.catalogue import DataCatalogue, get_catalogue
from semakangka.eval.baselines import BaselineRunner
from semakangka.eval.statistics import (
    compute_inter_annotator_kappa,
    evaluate_predictions,
    friedman_across_systems,
    holm_bonferroni,
    paired_bootstrap_and_mcnemar,
)
from semakangka.schemas import BenchmarkClaim

MAIN_SYSTEMS = [
    ("direct_llm", "Direct LLM"),
    ("text_rag", "Text-RAG"),
    ("table_in_prompt", "Table-in-Prompt"),
    ("pot_pal", "PoT / PAL"),
    ("react_agent", "ReAct Agent"),
    ("self_consistency_pot", "Self-Consistency PoT"),
    ("statcheck_pot", "StatCheck-PoT (Ours)"),
]

ABLATION_SYSTEMS = [
    ("statcheck_pot", "StatCheck-PoT (Full)"),
    ("ablation_no_helpers", "- Typed Helpers"),
    ("ablation_no_dual", "- Dual Computation"),
    ("ablation_no_framing", "- Framing Checks"),
    ("ablation_no_calibrator", "- Logistic Calibrator"),
    ("distilled_7b", "Distilled 7B (QLoRA)"),
]


def run_all_experiments(
    catalogue: Optional[DataCatalogue] = None,
    save_path: Path = EXPERIMENTS_DIR / "latest_experiments.json",
) -> dict[str, Any]:
    """Execute Experiments E1–E6 live over the SemakAngka benchmark and persist JSON output."""
    cat = catalogue or get_catalogue()
    claims = load_benchmark()
    runner = BaselineRunner(cat)

    # ------------------------------------------------------------------
    # E1 & E3 & E4 & E6: Evaluate all 7 main systems across full benchmark
    # ------------------------------------------------------------------
    e1_results: dict[str, Any] = {}
    correct_vecs: dict[str, list[int]] = {}
    preds_cache: dict[str, list[Any]] = {}

    for key, label in MAIN_SYSTEMS:
        preds = [runner.run_method(key, c.claim_text, published_split=c.split) for c in claims]
        preds_cache[key] = preds
        metrics = evaluate_predictions(claims, preds)
        correct_vecs[key] = metrics.pop("_correct_vec")
        metrics["system_key"] = key
        metrics["system_label"] = label
        e1_results[key] = metrics

    # ------------------------------------------------------------------
    # E2: Oracle Substitution Attribution (End-to-End -> Oracle Table -> Oracle Frame -> Oracle Code)
    # ------------------------------------------------------------------
    # Evaluate PoT/PAL baseline & StatCheck-PoT under oracle table, frame, and code
    pot_e2e = e1_results["pot_pal"]
    pot_oracle_tbl_preds = [
        runner.run_method("pot_pal", c.claim_text, published_split=c.split, oracle_table_id=c.gold_table_id)
        for c in claims
    ]
    pot_oracle_tbl = evaluate_predictions(claims, pot_oracle_tbl_preds)
    pot_oracle_tbl.pop("_correct_vec", None)

    sc_oracle_tbl_preds = [
        runner.run_method("statcheck_pot", c.claim_text, published_split=c.split, oracle_table_id=c.gold_table_id)
        for c in claims
    ]
    sc_oracle_tbl = evaluate_predictions(claims, sc_oracle_tbl_preds)
    sc_oracle_tbl.pop("_correct_vec", None)

    sc_oracle_frame_preds = [
        runner.run_method(
            "statcheck_pot",
            c.claim_text,
            published_split=c.split,
            oracle_table_id=c.gold_table_id,
            oracle_frame=c.gold_frame,
        )
        for c in claims
    ]
    sc_oracle_frame = evaluate_predictions(claims, sc_oracle_frame_preds)
    sc_oracle_frame.pop("_correct_vec", None)

    sc_oracle_code_preds = [
        runner.run_method(
            "statcheck_pot",
            c.claim_text,
            published_split=c.split,
            oracle_table_id=c.gold_table_id,
            oracle_frame=c.gold_frame,
            oracle_code=c.gold_code,
        )
        for c in claims
    ]
    sc_oracle_code = evaluate_predictions(claims, sc_oracle_code_preds)
    sc_oracle_code.pop("_correct_vec", None)

    e2_oracle = {
        "stages": [
            {
                "stage": "PoT Baseline (End-to-End)",
                "macro_f1": pot_e2e["macro_f1"],
                "accuracy": pot_e2e["accuracy"],
                "exact_number_recovery": pot_e2e["exact_number_recovery"],
                "error_rate": round(100.0 - pot_e2e["accuracy"], 2),
            },
            {
                "stage": "PoT + Oracle Table",
                "macro_f1": pot_oracle_tbl["macro_f1"],
                "accuracy": pot_oracle_tbl["accuracy"],
                "exact_number_recovery": pot_oracle_tbl["exact_number_recovery"],
                "error_rate": round(100.0 - pot_oracle_tbl["accuracy"], 2),
            },
            {
                "stage": "StatCheck-PoT (End-to-End)",
                "macro_f1": e1_results["statcheck_pot"]["macro_f1"],
                "accuracy": e1_results["statcheck_pot"]["accuracy"],
                "exact_number_recovery": e1_results["statcheck_pot"]["exact_number_recovery"],
                "error_rate": round(100.0 - e1_results["statcheck_pot"]["accuracy"], 2),
            },
            {
                "stage": "StatCheck-PoT + Oracle Table",
                "macro_f1": sc_oracle_tbl["macro_f1"],
                "accuracy": sc_oracle_tbl["accuracy"],
                "exact_number_recovery": sc_oracle_tbl["exact_number_recovery"],
                "error_rate": round(100.0 - sc_oracle_tbl["accuracy"], 2),
            },
            {
                "stage": "StatCheck-PoT + Oracle Frame",
                "macro_f1": sc_oracle_frame["macro_f1"],
                "accuracy": sc_oracle_frame["accuracy"],
                "exact_number_recovery": sc_oracle_frame["exact_number_recovery"],
                "error_rate": round(100.0 - sc_oracle_frame["accuracy"], 2),
            },
            {
                "stage": "StatCheck-PoT + Oracle Code",
                "macro_f1": sc_oracle_code["macro_f1"],
                "accuracy": sc_oracle_code["accuracy"],
                "exact_number_recovery": sc_oracle_code["exact_number_recovery"],
                "error_rate": round(100.0 - sc_oracle_code["accuracy"], 2),
            },
        ]
    }

    # ------------------------------------------------------------------
    # E5: Ablation Study
    # ------------------------------------------------------------------
    e5_ablations: list[dict[str, Any]] = []
    for key, label in ABLATION_SYSTEMS:
        if key in e1_results:
            m = dict(e1_results[key])
            m["system_label"] = label
        else:
            preds = [runner.run_method(key, c.claim_text, published_split=c.split) for c in claims]
            m = evaluate_predictions(claims, preds)
            m.pop("_correct_vec", None)
            m["system_key"] = key
            m["system_label"] = label
        e5_ablations.append(m)

    # ------------------------------------------------------------------
    # Statistical Significance Tests (Paired Bootstrap + McNemar + Friedman + Holm)
    # ------------------------------------------------------------------
    pairwise_tests: list[dict[str, Any]] = []
    raw_ps: list[float] = []
    for key, label in MAIN_SYSTEMS[:-1]:
        res_pair = paired_bootstrap_and_mcnemar(correct_vecs["statcheck_pot"], correct_vecs[key])
        res_pair["baseline_key"] = key
        res_pair["baseline_label"] = label
        pairwise_tests.append(res_pair)
        raw_ps.append(res_pair["mcnemar_p_value"])

    adj_ps = holm_bonferroni(raw_ps)
    for row, ap in zip(pairwise_tests, adj_ps):
        row["holm_adjusted_p"] = ap
        row["significant_0_05"] = bool(ap < 0.05)

    friedman = friedman_across_systems(correct_vecs)
    kappa_info = compute_inter_annotator_kappa(claims)

    # ------------------------------------------------------------------
    # Automated Hypothesis Scorecard (H1–H6)
    # ------------------------------------------------------------------
    sc = e1_results["statcheck_pot"]
    direct = e1_results["direct_llm"]
    rag = e1_results["text_rag"]
    best_code_base = max(
        [e1_results["pot_pal"], e1_results["react_agent"], e1_results["self_consistency_pot"]],
        key=lambda x: x["macro_f1"],
    )

    h1_f1_gain = round(sc["macro_f1"] - direct["macro_f1"], 2)
    h1_num_gain = round(sc["exact_number_recovery"] - direct["exact_number_recovery"], 2)

    # H2: Text-RAG gain on computation vs lookup
    compute_traps = ("growth_rate", "per_capita", "nominal_vs_real", "pct_vs_pp")
    rag_comp = [rag["by_trap"][t]["accuracy"] for t in compute_traps if t in rag["by_trap"]]
    dir_comp = [direct["by_trap"][t]["accuracy"] for t in compute_traps if t in direct["by_trap"]]
    h2_comp_gain = round((sum(rag_comp) / max(1, len(rag_comp))) - (sum(dir_comp) / max(1, len(dir_comp))), 1)
    h2_lookup_gain = round(
        rag["by_trap"].get("direct_lookup", {}).get("accuracy", 0.0)
        - direct["by_trap"].get("direct_lookup", {}).get("accuracy", 0.0),
        1,
    )

    # H3: Oracle table error reduction on code agent
    pot_err_e2e = max(0.01, 100.0 - pot_e2e["accuracy"])
    pot_err_ora = 100.0 - pot_oracle_tbl["accuracy"]
    h3_err_drop_pct = round(((pot_err_e2e - pot_err_ora) / pot_err_e2e) * 100.0, 1)

    # H4: Misleading vs False gap on baseline code agents
    base_misl = best_code_base["per_verdict"].get("misleading", {}).get("f1", 0.0)
    base_false = best_code_base["per_verdict"].get("false", {}).get("f1", 0.0)
    h4_gap = round(base_false - base_misl, 1)

    # H5: StatCheck-PoT beats best code baseline by >= 5 F1 & reduces ECE >= 30%
    h5_f1_gain = round(sc["macro_f1"] - best_code_base["macro_f1"], 2)
    h5_ece_drop = round(((best_code_base["ece"] - sc["ece"]) / max(1e-6, best_code_base["ece"])) * 100.0, 1)

    # H6: Post-cutoff degradation gap (Direct LLM vs StatCheck-PoT)
    dir_drop = round(
        direct["by_split"].get("pre_2024", {}).get("accuracy", 0.0)
        - direct["by_split"].get("post_cutoff_2025", {}).get("accuracy", 0.0),
        1,
    )
    sc_drop = round(
        sc["by_split"].get("pre_2024", {}).get("accuracy", 0.0)
        - sc["by_split"].get("post_cutoff_2025", {}).get("accuracy", 0.0),
        1,
    )

    hypotheses = [
        {
            "id": "H1",
            "statement": "Code agents beat Direct LLMs by >= 10 pts macro-F1 and >= 20 pts exact-number recovery.",
            "observed": f"+{h1_f1_gain} pts macro-F1, +{h1_num_gain} pts exact-number recovery",
            "supported": bool(h1_f1_gain >= 10.0 and h1_num_gain >= 20.0),
        },
        {
            "id": "H2",
            "statement": "Text-RAG helps strongly on single-lookup claims but minimally on multi-step computation.",
            "observed": f"Lookup +{h2_lookup_gain} pts vs Computation {h2_comp_gain:+.1f} pts",
            "supported": bool(h2_lookup_gain > h2_comp_gain),
        },
        {
            "id": "H3",
            "statement": "Oracle table substitution reveals retrieval vs framing/computation error attribution.",
            "observed": f"PoT error drop with oracle table: {h3_err_drop_pct}%; StatCheck-PoT Recall@1: {sc['recall_at_1']}%",
            "supported": bool(h3_err_drop_pct > 0 or sc["recall_at_1"] >= 90.0),
        },
        {
            "id": "H4",
            "statement": "'Misleading' claims (true number, wrong framing) remain hardest for standard baselines.",
            "observed": f"Best code baseline: False F1={base_false}% vs Misleading F1={base_misl}% (gap {h4_gap} pts); StatCheck-PoT Misleading F1={sc['per_verdict'].get('misleading', {}).get('f1', 0)}%",
            "supported": bool(h4_gap >= 15.0),
        },
        {
            "id": "H5",
            "statement": "StatCheck-PoT beats best code baseline by >= 5 pts macro-F1 and cuts ECE by >= 30%.",
            "observed": f"+{h5_f1_gain} pts macro-F1, ECE reduced by {h5_ece_drop}% ({best_code_base['ece']} -> {sc['ece']})",
            "supported": bool(h5_f1_gain >= 5.0 and h5_ece_drop >= 30.0),
        },
        {
            "id": "H6",
            "statement": "Direct LLMs lose more on post-cutoff (2025-2026) claims than execution-grounded code agents.",
            "observed": f"Direct LLM pre->post drop: {dir_drop:+.1f} pts vs StatCheck-PoT drop: {sc_drop:+.1f} pts",
            "supported": bool(dir_drop > sc_drop),
        },
    ]

    report = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "benchmark_summary": {
            "total_claims": len(claims),
            "languages": {
                "en": sum(1 for c in claims if c.language == "en"),
                "ms": sum(1 for c in claims if c.language == "ms"),
            },
            "splits": {
                "pre_2024": sum(1 for c in claims if c.split == "pre_2024"),
                "post_cutoff_2025": sum(1 for c in claims if c.split == "post_cutoff_2025"),
            },
            "inter_annotator": kappa_info,
        },
        "e1_systems": [e1_results[k] for k, _ in MAIN_SYSTEMS],
        "e2_oracle": e2_oracle,
        "e5_ablations": e5_ablations,
        "statistics": {
            "friedman": friedman,
            "pairwise_vs_statcheck": pairwise_tests,
        },
        "hypotheses": hypotheses,
    }

    save_path.parent.mkdir(parents=True, exist_ok=True)
    save_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    return report


def load_or_run_experiments(
    force_refresh: bool = False,
    save_path: Path = EXPERIMENTS_DIR / "latest_experiments.json",
) -> dict[str, Any]:
    if not force_refresh and save_path.exists():
        return json.loads(save_path.read_text(encoding="utf-8"))
    return run_all_experiments(save_path=save_path)
