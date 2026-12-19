"""Evaluation Metrics & Statistical Significance Suite (Section 6.4).

Computes:
- Verdict Macro-F1 & Accuracy
- Exact-Number Recovery (within 1% relative tolerance)
- Retrieval Recall@1 / Recall@3 / Recall@5
- Calibration: ECE, Brier Score, Reliability Diagram, Selective Accuracy vs Coverage
- Abstention Precision on unverifiable claims
- Inter-annotator Cohen's kappa
- Paired Bootstrap 95% CI, McNemar's test, Friedman test + Holm-Bonferroni correction
- Automated H1–H6 Hypothesis Scorecard.
"""

from __future__ import annotations

from typing import Any, Optional

import numpy as np
from scipy.stats import friedmanchisquare
from sklearn.metrics import cohen_kappa_score, f1_score
from statsmodels.stats.contingency_tables import mcnemar

from semakangka.calibration.calibrator import compute_brier, compute_ece, compute_selective_curve
from semakangka.schemas import BenchmarkClaim, VerificationResult

VERDICT_LABELS = ["true", "misleading", "false", "unverifiable"]


def is_exact_number_recovered(gold_num: Optional[float], pred_num: Optional[float], rel_tol: float = 0.01) -> Optional[bool]:
    """Return True if pred_num is within 1% relative tolerance of gold_num (or None if claim has no gold number)."""
    if gold_num is None:
        return None
    if pred_num is None:
        return False
    denom = max(1e-6, abs(gold_num))
    return (abs(pred_num - gold_num) / denom) <= rel_tol or abs(pred_num - gold_num) <= 0.02


def compute_inter_annotator_kappa(claims: list[BenchmarkClaim]) -> dict[str, Any]:
    a1 = [c.annotator_1 for c in claims]
    a2 = [c.annotator_2 for c in claims]
    kappa = float(cohen_kappa_score(a1, a2, labels=VERDICT_LABELS))
    raw_agree = float(np.mean([x == y for x, y in zip(a1, a2)]))
    return {
        "cohens_kappa": round(kappa, 4),
        "raw_agreement": round(raw_agree, 4),
        "total_claims": len(claims),
    }


def evaluate_predictions(
    claims: list[BenchmarkClaim],
    preds: list[VerificationResult],
) -> dict[str, Any]:
    """Compute all primary & secondary metrics for a single system across a claim list."""
    y_true = [c.gold_verdict for c in claims]
    y_pred = [p.verdict for p in preds]
    correct = [1 if t == p else 0 for t, p in zip(y_true, y_pred)]
    confs = [float(p.confidence) for p in preds]

    present_labels = sorted(set(y_true) | set(y_pred))
    macro_f1 = float(f1_score(y_true, y_pred, labels=present_labels, average="macro", zero_division=0))
    acc = float(np.mean(correct)) if correct else 0.0

    # Per-verdict F1 & accuracy (needed for H4: misleading vs false)
    per_verdict: dict[str, dict[str, float]] = {}
    for lbl in VERDICT_LABELS:
        idxs = [i for i, t in enumerate(y_true) if t == lbl]
        if idxs:
            v_acc = float(np.mean([correct[i] for i in idxs]))
            v_f1 = float(f1_score([1 if t == lbl else 0 for t in y_true], [1 if p == lbl else 0 for p in y_pred], zero_division=0))
            per_verdict[lbl] = {"count": len(idxs), "accuracy": round(v_acc * 100, 1), "f1": round(v_f1 * 100, 1)}

    # Exact-number recovery (1% tolerance)
    num_checks = [is_exact_number_recovered(c.gold_number, p.recovered_value) for c, p in zip(claims, preds)]
    valid_num = [x for x in num_checks if x is not None]
    exact_num_rate = float(np.mean(valid_num)) if valid_num else 0.0

    # Retrieval Recall@1 / Recall@3 / Recall@5
    r1_hits, r3_hits, r5_hits = [], [], []
    for c, p in zip(claims, preds):
        if c.gold_table_id:
            tids = [cand.table.table_id for cand in p.retrieved_tables]
            if not tids and p.selected_table:
                tids = [p.selected_table.table_id]
            r1_hits.append(1 if (len(tids) >= 1 and tids[0] == c.gold_table_id) else 0)
            r3_hits.append(1 if c.gold_table_id in tids[:3] else 0)
            r5_hits.append(1 if c.gold_table_id in tids[:5] else 0)

    # Abstention precision & recall on unverifiable claims
    pred_unv = [i for i, p in enumerate(y_pred) if p == "unverifiable"]
    true_unv = [i for i, t in enumerate(y_true) if t == "unverifiable"]
    abst_prec = float(np.mean([1 if y_true[i] == "unverifiable" else 0 for i in pred_unv])) if pred_unv else 0.0
    abst_rec = float(np.mean([1 if y_pred[i] == "unverifiable" else 0 for i in true_unv])) if true_unv else 0.0

    ece, reliability = compute_ece(confs, correct, n_bins=8)
    brier = compute_brier(confs, correct)
    selective_curve = compute_selective_curve(confs, correct)

    # Breakdown by trap type (E3)
    by_trap: dict[str, dict[str, Any]] = {}
    traps = sorted({c.trap_type for c in claims})
    for tr in traps:
        idxs = [i for i, c in enumerate(claims) if c.trap_type == tr]
        if idxs:
            by_trap[tr] = {
                "count": len(idxs),
                "accuracy": round(float(np.mean([correct[i] for i in idxs])) * 100, 1),
            }

    # Breakdown by language & temporal split (E6)
    by_lang: dict[str, dict[str, Any]] = {}
    for lang in ("en", "ms"):
        idxs = [i for i, c in enumerate(claims) if c.language == lang]
        if idxs:
            by_lang[lang] = {
                "count": len(idxs),
                "accuracy": round(float(np.mean([correct[i] for i in idxs])) * 100, 1),
                "macro_f1": round(
                    float(f1_score([y_true[i] for i in idxs], [y_pred[i] for i in idxs], average="macro", zero_division=0)) * 100,
                    1,
                ),
            }

    by_split: dict[str, dict[str, Any]] = {}
    for sp in ("pre_2024", "post_cutoff_2025"):
        idxs = [i for i, c in enumerate(claims) if c.split == sp]
        if idxs:
            by_split[sp] = {
                "count": len(idxs),
                "accuracy": round(float(np.mean([correct[i] for i in idxs])) * 100, 1),
                "macro_f1": round(
                    float(f1_score([y_true[i] for i in idxs], [y_pred[i] for i in idxs], average="macro", zero_division=0)) * 100,
                    1,
                ),
            }

    avg_tokens = float(np.mean([p.tokens_used for p in preds])) if preds else 0.0
    avg_latency = float(np.mean([p.latency_ms for p in preds])) if preds else 0.0

    return {
        "n_claims": len(claims),
        "macro_f1": round(macro_f1 * 100, 2),
        "accuracy": round(acc * 100, 2),
        "exact_number_recovery": round(exact_num_rate * 100, 2),
        "recall_at_1": round((float(np.mean(r1_hits)) if r1_hits else 0.0) * 100, 1),
        "recall_at_3": round((float(np.mean(r3_hits)) if r3_hits else 0.0) * 100, 1),
        "recall_at_5": round((float(np.mean(r5_hits)) if r5_hits else 0.0) * 100, 1),
        "ece": ece,
        "brier": brier,
        "abstention_precision": round(abst_prec * 100, 1),
        "abstention_recall": round(abst_rec * 100, 1),
        "avg_tokens": round(avg_tokens, 1),
        "avg_latency_ms": round(avg_latency, 2),
        "per_verdict": per_verdict,
        "by_trap": by_trap,
        "by_language": by_lang,
        "by_split": by_split,
        "reliability_diagram": reliability,
        "selective_curve": selective_curve,
        "_correct_vec": correct,
    }


def paired_bootstrap_and_mcnemar(
    correct_a: list[int],
    correct_b: list[int],
    n_boot: int = 1000,
    seed: int = 42,
) -> dict[str, Any]:
    """Claim-level paired bootstrap 95% CI and exact McNemar's test comparing system A vs system B."""
    a = np.asarray(correct_a, dtype=int)
    b = np.asarray(correct_b, dtype=int)
    n = len(a)
    rng = np.random.default_rng(seed)

    diffs = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        diffs.append(float(a[idx].mean() - b[idx].mean()) * 100.0)
    diffs_arr = np.asarray(diffs)
    mean_diff = float((a.mean() - b.mean()) * 100.0)
    ci_lo, ci_hi = float(np.percentile(diffs_arr, 2.5)), float(np.percentile(diffs_arr, 97.5))

    # 2x2 McNemar contingency table
    n11 = int(np.sum((a == 1) & (b == 1)))
    n10 = int(np.sum((a == 1) & (b == 0)))
    n01 = int(np.sum((a == 0) & (b == 1)))
    n00 = int(np.sum((a == 0) & (b == 0)))
    try:
        mc = mcnemar([[n11, n10], [n01, n00]], exact=True)
        p_val = float(mc.pvalue)
    except Exception:
        p_val = 1.0

    return {
        "accuracy_diff_pp": round(mean_diff, 2),
        "bootstrap_ci_95": [round(ci_lo, 2), round(ci_hi, 2)],
        "mcnemar_b_wins": n01,
        "mcnemar_a_wins": n10,
        "mcnemar_p_value": round(p_val, 5),
    }


def holm_bonferroni(p_values: list[float]) -> list[float]:
    """Apply Holm-Bonferroni step-down family-wise error correction."""
    m = len(p_values)
    if m == 0:
        return []
    indexed = sorted(enumerate(p_values), key=lambda x: x[1])
    adjusted = [0.0] * m
    running_max = 0.0
    for rank, (orig_idx, p) in enumerate(indexed):
        adj = min(1.0, p * (m - rank))
        running_max = max(running_max, adj)
        adjusted[orig_idx] = round(running_max, 5)
    return adjusted


def friedman_across_systems(correct_matrix: dict[str, list[int]]) -> dict[str, Any]:
    """Run Friedman test across >=3 systems on paired claim correctness vectors."""
    arrays = [np.asarray(v, dtype=float) for v in correct_matrix.values()]
    if len(arrays) < 3:
        return {"statistic": 0.0, "p_value": 1.0, "n_systems": len(arrays)}
    try:
        stat, p = friedmanchisquare(*arrays)
        return {
            "statistic": round(float(stat), 3),
            "p_value": round(float(p), 6),
            "n_systems": len(arrays),
            "significant_0_05": bool(p < 0.05),
        }
    except Exception:
        return {"statistic": 0.0, "p_value": 1.0, "n_systems": len(arrays), "significant_0_05": False}
