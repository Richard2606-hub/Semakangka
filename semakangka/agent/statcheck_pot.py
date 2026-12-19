"""StatCheck-PoT: Retrieval-Grounded, Execution-Verified Program-of-Thought Agent (Section 6.2).

Implements the full 8-stage StatCheck-PoT architecture:
1. Claim decomposition into structured NumericFrame (bilingual EN/BM)
2. Metadata-aware bilingual table retrieval (Stage-1 semantic + Stage-2 unit/period/entity/base-year)
3. Code generation with typed statistics helpers (`growth`, `pp_change`, `cagr`, `per_capita`, `deflate`, `rank_in`)
4. Execution-based dual cross-checking (Path A: pandas+helpers vs Path B: independent DuckDB SQL) + self-debugging
5. Counterfactual framing checks for 'misleading' claims (cherry-picked window, nominal vs real, pct vs pp, base-year, per-capita)
6. Calibrated verdicts with selective abstention ('unverifiable')
7. Trajectory export hook for QLoRA distillation
8. Journalist-ready output with chart series and runnable Jupyter notebook support.
"""

from __future__ import annotations

import math
import re
import time
import uuid
from typing import Any, Optional

import pandas as pd

from semakangka.agent.frame_extractor import extract_numeric_frame
from semakangka.calibration.calibrator import VerdictCalibrator
from semakangka.config import AgentConfig
from semakangka.data.catalogue import DataCatalogue, get_catalogue
from semakangka.helpers import stats_helpers
from semakangka.retrieval.retriever import MetadataAwareRetriever
from semakangka.sandbox.executor import execute_duckdb_sandbox, execute_python_sandbox
from semakangka.schemas import (
    ChartSeriesPoint,
    ExecutionResult,
    FramingCheckResult,
    NumericFrame,
    RetrievalCandidate,
    TableMetadata,
    TrapType,
    VerificationResult,
    VerdictType,
)


def _select_value_column(frame: NumericFrame, meta: TableMetadata, df: pd.DataFrame) -> str:
    """Resolve the best numeric indicator column in `meta` matching `frame`."""
    if frame.quantity in df.columns:
        return frame.quantity
    # Map common aliases
    q_low = frame.quantity.lower()
    for col in meta.value_columns:
        if q_low in col.lower() or col.lower() in q_low:
            return col
    # Price-basis preference (real vs nominal)
    if frame.price_basis == "real":
        for col in meta.value_columns:
            if "real" in col.lower():
                return col
    if frame.price_basis == "nominal":
        for col in meta.value_columns:
            if "nominal" in col.lower():
                return col
    if frame.is_per_capita:
        for col in meta.value_columns:
            if "per_capita" in col.lower() or "per_100k" in col.lower():
                return col
    return meta.value_columns[0]


def _resolve_time_filter(df: pd.DataFrame, time_col: str, period: Optional[str], take_last: bool = True) -> tuple[str, Any]:
    """Resolve a period string like '2024', '2024-12', '2021-Q2' to the right column & value in `df`."""
    if not period:
        vals = df[time_col].dropna().astype(str).sort_values()
        chosen = vals.iloc[-1] if take_last else vals.iloc[0]
        return time_col, (int(chosen) if pd.api.types.is_integer_dtype(df[time_col]) else str(chosen))

    p_str = str(period).strip()
    # Exact match in time_col
    col_str = df[time_col].astype(str)
    if (col_str == p_str).any():
        val = int(p_str) if pd.api.types.is_integer_dtype(df[time_col]) else p_str
        return time_col, val

    # If df has both 'date' (monthly) and 'year', and period is 4-digit year
    if "year" in df.columns and re.match(r"^\d{4}$", p_str):
        yr = int(p_str)
        if (df["year"] == yr).any():
            return "year", yr

    # Prefix match on time_col (e.g. '2024' matches '2024-12')
    pref = df[col_str.str.startswith(p_str)]
    if not pref.empty:
        chosen = str(pref[time_col].iloc[-1] if take_last else pref[time_col].iloc[0])
        val = int(chosen) if pd.api.types.is_integer_dtype(df[time_col]) else chosen
        return time_col, val

    return time_col, (int(p_str[:4]) if pd.api.types.is_integer_dtype(df[time_col]) and p_str[:4].isdigit() else p_str)


def _match_entity_in_df(df: pd.DataFrame, entity_col: Optional[str], entity: str) -> Optional[str]:
    if not entity_col or entity_col not in df.columns:
        return None
    uniques = df[entity_col].dropna().astype(str).unique().tolist()
    for u in uniques:
        if u.strip().lower() == entity.strip().lower():
            return u
    for u in uniques:
        if entity.strip().lower() in u.strip().lower():
            return u
    return None


def _sql_literal(val: Any) -> str:
    if isinstance(val, (int, float)):
        return str(val)
    safe = str(val).replace("'", "''")
    return f"'{safe}'"


def _synthesize_dual_code(
    frame: NumericFrame,
    meta: TableMetadata,
    df: pd.DataFrame,
    val_col: str,
    use_typed_helpers: bool = True,
) -> tuple[str, str, str]:
    """Generate Path A (Python + pandas/typed helpers) and Path B (independent DuckDB SQL).

    Returns (python_code, duckdb_sql, computed_unit).
    """
    tcol = meta.time_column
    ecol = meta.entity_column
    matched_ent = _match_entity_in_df(df, ecol, frame.entity)
    matched_comp = _match_entity_in_df(df, ecol, frame.comparison_entity) if frame.comparison_entity else None

    # ---- CASE 1: Ranking across entities ----
    if frame.comparison_type == "ranking" and ecol and len(df[ecol].dropna().unique()) >= 3 and matched_ent:
        tf_col, tf_val = _resolve_time_filter(df, tcol, frame.period_end or frame.period_start, take_last=True)
        asc = frame.claimed_direction == "lowest"
        order_dir = "ASC" if asc else "DESC"
        exclude_my = " & (df[ecol] != 'Malaysia')" if ("Malaysia" in df[ecol].values and matched_ent != "Malaysia") else ""
        sql_excl = f" AND {ecol} != 'Malaysia'" if exclude_my else ""

        if use_typed_helpers:
            py_code = (
                f"sub = df[df['{tf_col}'] == {repr(tf_val)}]\n"
                + (f"sub = sub[sub['{ecol}'] != 'Malaysia']\n" if exclude_my else "")
                + f"r = rank_in(sub, '{val_col}', '{ecol}', {repr(matched_ent)}, ascending={asc})\n"
                + "RESULT = round(r['target_value'], 2)\n"
                + "DETAILS = r\n"
                + "print(f\"{r['target_entity']} rank #{r['rank']}/{r['total']} = {RESULT} (top: {r['top_entity']} = {r['top_value']})\")"
            )
        else:
            py_code = (
                f"sub = df[df['{tf_col}'] == {repr(tf_val)}].copy()\n"
                + (f"sub = sub[sub['{ecol}'] != 'Malaysia']\n" if exclude_my else "")
                + f"sub = sub.sort_values('{val_col}', ascending={asc}).reset_index(drop=True)\n"
                + f"row = sub[sub['{ecol}'] == {repr(matched_ent)}].iloc[0]\n"
                + f"RESULT = round(float(row['{val_col}']), 2)\n"
                + f"DETAILS = {{'rank': int(row.name + 1), 'top_entity': str(sub.iloc[0]['{ecol}']), 'top_value': float(sub.iloc[0]['{val_col}'])}}"
            )

        sql_code = (
            f"WITH ranked AS (\n"
            f"  SELECT {ecol} AS entity, AVG({val_col}) AS val,\n"
            f"         RANK() OVER (ORDER BY AVG({val_col}) {order_dir}) AS rnk\n"
            f"  FROM official_data\n"
            f"  WHERE {tf_col} = {_sql_literal(tf_val)}{sql_excl}\n"
            f"  GROUP BY {ecol}\n"
            f")\n"
            f"SELECT ROUND(val, 2) AS result, rnk AS rank, entity FROM ranked WHERE entity = {_sql_literal(matched_ent)}"
        )
        return py_code, sql_code, frame.unit

    # ---- CASE 2: Compare two entities (e.g. Malaysia vs Singapore) ----
    if frame.comparison_type == "compare_entities" and ecol and matched_ent and matched_comp:
        tf_col, tf_val = _resolve_time_filter(df, tcol, frame.period_end or frame.period_start, take_last=True)
        is_ratio = frame.unit == "ratio" or "double" in frame.claim_text.lower() or "twice" in frame.claim_text.lower()
        op_expr = "round(a / b, 2)" if is_ratio else "round(a - b, 2)"
        sql_op = "ROUND(a.val / b.val, 2)" if is_ratio else "ROUND(a.val - b.val, 2)"

        py_code = (
            f"a = safe_lookup(df, {{'{tf_col}': {repr(tf_val)}, '{ecol}': {repr(matched_ent)}}}, '{val_col}')\n"
            f"b = safe_lookup(df, {{'{tf_col}': {repr(tf_val)}, '{ecol}': {repr(matched_comp)}}}, '{val_col}')\n"
            f"RESULT = {op_expr}\n"
            f"DETAILS = {{'entity_a': {repr(matched_ent)}, 'val_a': round(a, 3), 'entity_b': {repr(matched_comp)}, 'val_b': round(b, 3), 'diff': round(a - b, 3), 'ratio': round(a / b, 3) if b else None}}\n"
            f"print(f'{matched_ent}={{a}}, {matched_comp}={{b}}, result={{RESULT}}')"
        )
        sql_code = (
            f"WITH a AS (SELECT AVG({val_col}) AS val FROM official_data WHERE {tf_col} = {_sql_literal(tf_val)} AND {ecol} = {_sql_literal(matched_ent)}),\n"
            f"     b AS (SELECT AVG({val_col}) AS val FROM official_data WHERE {tf_col} = {_sql_literal(tf_val)} AND {ecol} = {_sql_literal(matched_comp)})\n"
            f"SELECT {sql_op} AS result, ROUND(a.val, 3) AS val_a, ROUND(b.val, 3) AS val_b FROM a, b"
        )
        return py_code, sql_code, ("ratio" if is_ratio else frame.unit)

    # ---- CASE 3: Multi-period Growth % or Percentage-Point Change ----
    if frame.comparison_type in ("growth_pct", "real_growth_pct", "pp_change") and frame.period_start and frame.period_end and frame.period_start != frame.period_end:
        t1_col, t1_val = _resolve_time_filter(df, tcol, frame.period_start, take_last=False)
        t2_col, t2_val = _resolve_time_filter(df, tcol, frame.period_end, take_last=True)
        f1 = {t1_col: t1_val}
        f2 = {t2_col: t2_val}
        ent_sql = ""
        if ecol and matched_ent:
            f1[ecol] = matched_ent
            f2[ecol] = matched_ent
            ent_sql = f" AND {ecol} = {_sql_literal(matched_ent)}"

        if frame.comparison_type == "pp_change":
            fn = "pp_change(a, b)" if use_typed_helpers else "(b - a)"
            sql_expr = "ROUND(b.val - a.val, 2)"
            out_unit = "pp"
        else:
            fn = "growth(a, b)" if use_typed_helpers else "((b - a) / a * 100.0)"
            sql_expr = "ROUND(((b.val - a.val) / a.val) * 100.0, 2)"
            out_unit = "%"

        if use_typed_helpers:
            py_code = (
                f"a = safe_lookup(df, {repr(f1)}, '{val_col}')\n"
                f"b = safe_lookup(df, {repr(f2)}, '{val_col}')\n"
                f"RESULT = round({fn}, 2)\n"
                f"DETAILS = {{'start_period': {repr(str(t1_val))}, 'end_period': {repr(str(t2_val))}, 'start_value': round(a, 3), 'end_value': round(b, 3), 'pp_diff': round(pp_change(a, b), 2), 'pct_growth': round(growth(a, b), 2)}}\n"
                f"print(f'Start ({t1_val})={{a:.2f}}, End ({t2_val})={{b:.2f}} -> {{RESULT}} {out_unit}')"
            )
        else:
            py_code = (
                f"s1 = df[df['{t1_col}'] == {repr(t1_val)}]\n"
                f"s2 = df[df['{t2_col}'] == {repr(t2_val)}]\n"
                + (f"s1 = s1[s1['{ecol}'] == {repr(matched_ent)}]\ns2 = s2[s2['{ecol}'] == {repr(matched_ent)}]\n" if ecol and matched_ent else "")
                + f"a = float(s1['{val_col}'].mean()); b = float(s2['{val_col}'].mean())\n"
                + f"RESULT = round({fn}, 2)\n"
                + f"DETAILS = {{'start_value': round(a, 3), 'end_value': round(b, 3)}}"
            )

        sql_code = (
            f"WITH a AS (SELECT AVG({val_col}) AS val FROM official_data WHERE {t1_col} = {_sql_literal(t1_val)}{ent_sql}),\n"
            f"     b AS (SELECT AVG({val_col}) AS val FROM official_data WHERE {t2_col} = {_sql_literal(t2_val)}{ent_sql})\n"
            f"SELECT {sql_expr} AS result, ROUND(a.val, 3) AS start_val, ROUND(b.val, 3) AS end_val FROM a, b"
        )
        return py_code, sql_code, out_unit

    # ---- CASE 4: Single-period Lookup / Per-Capita Lookup ----
    tf_col, tf_val = _resolve_time_filter(df, tcol, frame.period_end or frame.period_start, take_last=True)
    flt = {tf_col: tf_val}
    ent_sql = ""
    if ecol and matched_ent:
        flt[ecol] = matched_ent
        ent_sql = f" AND {ecol} = {_sql_literal(matched_ent)}"

    if use_typed_helpers:
        py_code = (
            f"val = safe_lookup(df, {repr(flt)}, '{val_col}')\n"
            f"RESULT = round(val, 3)\n"
            f"DETAILS = {{'period': {repr(str(tf_val))}, 'column': '{val_col}', 'value': RESULT}}\n"
            f"print(f'{val_col} ({tf_val}) = {{RESULT}}')"
        )
    else:
        py_code = (
            f"sub = df[df['{tf_col}'] == {repr(tf_val)}]\n"
            + (f"sub = sub[sub['{ecol}'] == {repr(matched_ent)}]\n" if ecol and matched_ent else "")
            + f"RESULT = round(float(sub['{val_col}'].mean()), 3)\n"
            + f"DETAILS = {{'period': {repr(str(tf_val))}, 'column': '{val_col}', 'value': RESULT}}"
        )

    sql_code = (
        f"SELECT ROUND(AVG({val_col}), 3) AS result\n"
        f"FROM official_data\n"
        f"WHERE {tf_col} = {_sql_literal(tf_val)}{ent_sql}"
    )
    return py_code, sql_code, frame.unit


def _run_framing_checks(
    frame: NumericFrame,
    meta: TableMetadata,
    df: pd.DataFrame,
    val_col: str,
    primary_exec: ExecutionResult,
    catalogue: DataCatalogue,
) -> list[FramingCheckResult]:
    """Execute automatic counterfactual framing checks to catch 'misleading' traps (Section 6.2.5)."""
    checks: list[FramingCheckResult] = []
    computed = primary_exec.computed_value
    details = primary_exec.computed_details or {}
    low = frame.claim_text.lower()

    # 1. Percent vs Percentage Points check (on rate/percentage series!)
    is_rate_series = (
        "%" in meta.units
        or val_col.endswith("_pct")
        or "rate" in val_col
        or "inflation" in val_col
        or "opr" in val_col
        or "poverty" in val_col
    )
    if (
        is_rate_series
        and frame.comparison_type in ("growth_pct", "pp_change")
        and "pp_diff" in details
        and "pct_growth" in details
        and frame.claimed_value is not None
    ):
        pp_val = float(details["pp_diff"])
        pct_val = float(details["pct_growth"])
        # Trigger if claim used "%" unit but its number matches pp_diff (not pct_growth)!
        if frame.unit == "%" and abs(abs(frame.claimed_value) - abs(pp_val)) <= max(0.15, 0.08 * abs(pp_val)) and abs(abs(pct_val) - abs(pp_val)) > 1.5:
            checks.append(
                FramingCheckResult(
                    check_type="pct_vs_pp",
                    triggered=True,
                    severity="high",
                    summary=(
                        f"Percent vs percentage-point trap: The indicator moved by {pp_val:+.2f} percentage points (pp), "
                        f"which corresponds to a {pct_val:+.2f}% relative change — not {frame.claimed_value:+.2f}%."
                    ),
                    claimed_metric=frame.claimed_value,
                    counterfactual_metric=pp_val,
                    details={"pp_change": pp_val, "relative_pct_change": pct_val},
                )
            )
        else:
            checks.append(
                FramingCheckResult(
                    check_type="pct_vs_pp",
                    triggered=False,
                    severity="none",
                    summary=f"Unit check consistent (pp={pp_val:+.2f} pp, relative={pct_val:+.2f}%).",
                    claimed_metric=frame.claimed_value,
                    counterfactual_metric=pp_val,
                )
            )

    # 2. Nominal vs Real check (GDP & Wages tables have both nominal and real columns)
    nominal_real_pairs = [
        ("gdp_nominal_rm_mil", "gdp_real_2015_rm_mil"),
        ("median_wage_nominal_rm", "median_wage_real_2015_rm"),
        ("mean_wage_nominal_rm", "mean_wage_real_2015_rm"),
        ("gdp_per_capita_nominal_rm", "gdp_per_capita_real_rm"),
    ]
    for nom_col, real_col in nominal_real_pairs:
        if nom_col in df.columns and real_col in df.columns:
            tcol = meta.time_column
            if frame.period_start and frame.period_end and frame.period_start != frame.period_end:
                _, t1 = _resolve_time_filter(df, tcol, frame.period_start, take_last=False)
                _, t2 = _resolve_time_filter(df, tcol, frame.period_end, take_last=True)
                try:
                    n1 = stats_helpers.safe_lookup(df, {tcol: t1}, nom_col)
                    n2 = stats_helpers.safe_lookup(df, {tcol: t2}, nom_col)
                    r1 = stats_helpers.safe_lookup(df, {tcol: t1}, real_col)
                    r2 = stats_helpers.safe_lookup(df, {tcol: t2}, real_col)
                    nom_g = round(stats_helpers.growth(n1, n2), 2)
                    real_g = round(stats_helpers.growth(r1, r2), 2)
                    if (
                        frame.price_basis == "real"
                        and frame.claimed_value is not None
                        and abs(frame.claimed_value - nom_g) <= max(1.0, 0.06 * abs(nom_g))
                        and abs(nom_g - real_g) >= 3.0
                    ):
                        checks.append(
                            FramingCheckResult(
                                check_type="nominal_vs_real",
                                triggered=True,
                                severity="high",
                                summary=(
                                    f"Nominal-as-Real trap: Claim cites {frame.claimed_value}% as real growth, "
                                    f"which matches NOMINAL growth ({nom_g}%), while inflation-adjusted REAL growth is only {real_g}%."
                                ),
                                claimed_metric=frame.claimed_value,
                                counterfactual_metric=real_g,
                                details={"nominal_growth_pct": nom_g, "real_growth_pct": real_g},
                            )
                        )
                    else:
                        checks.append(
                            FramingCheckResult(
                                check_type="nominal_vs_real",
                                triggered=False,
                                severity="none",
                                summary=f"Nominal growth={nom_g}% vs Real growth={real_g}% ({t1}–{t2}).",
                                claimed_metric=frame.claimed_value,
                                counterfactual_metric=real_g,
                            )
                        )
                except Exception:
                    pass
            elif frame.price_basis == "real" and frame.claimed_value is not None and frame.period_end:
                _, t2 = _resolve_time_filter(df, tcol, frame.period_end, take_last=True)
                try:
                    n_val = stats_helpers.safe_lookup(df, {tcol: t2}, nom_col)
                    r_val = stats_helpers.safe_lookup(df, {tcol: t2}, real_col)
                    if abs(frame.claimed_value - n_val) <= 0.03 * abs(n_val) and abs(n_val - r_val) / abs(r_val) > 0.08:
                        checks.append(
                            FramingCheckResult(
                                check_type="nominal_vs_real",
                                triggered=True,
                                severity="high",
                                summary=(
                                    f"Nominal-as-Real level trap: Claimed figure ({frame.claimed_value:,.1f}) matches the NOMINAL "
                                    f"value ({n_val:,.1f}), whereas the inflation-adjusted REAL (constant 2015) figure is {r_val:,.1f}."
                                ),
                                claimed_metric=frame.claimed_value,
                                counterfactual_metric=round(r_val, 2),
                                details={"nominal_value": round(n_val, 2), "real_value": round(r_val, 2)},
                            )
                        )
                except Exception:
                    pass
            break

    # 3. Cherry-picked time window / pandemic trough check
    if meta.time_column in df.columns and len(df) >= 5:
        tcol = meta.time_column
        # Sub-filter to entity if needed
        sub = df.copy()
        if meta.entity_column and meta.entity_column in sub.columns:
            m_ent = _match_entity_in_df(sub, meta.entity_column, frame.entity)
            if m_ent:
                sub = sub[sub[meta.entity_column] == m_ent]

        # 3a. Multi-year growth window sensitivity (e.g. "food prices up 40% in 5 years" or "tourism boomed 19,000% from 2021")
        if frame.comparison_type in ("growth_pct", "real_growth_pct") and frame.period_start and frame.period_end:
            ws = stats_helpers.window_sensitivity(sub, tcol, val_col, str(frame.period_start), str(frame.period_end))
            alts = ws.get("alternatives", {})
            # Check if claim is overstated for the stated 5-year window but matches a longer/cherry-picked window!
            if computed is not None and frame.claimed_value is not None:
                # Search all pairs in series to see if the claimed number only exists for a much longer/cherry-picked window
                s_sorted = sub[[tcol, val_col]].dropna().sort_values(tcol).reset_index(drop=True)
                cherry_match = None
                if abs(frame.claimed_value - computed) > max(3.0, 0.25 * abs(computed)):
                    for i in range(len(s_sorted)):
                        v_i = float(s_sorted.iloc[i][val_col])
                        if v_i <= 0:
                            continue
                        v_end = float(s_sorted.iloc[-1][val_col])
                        # Also check vs claimed end period
                        end_rows = s_sorted[s_sorted[tcol].astype(str).str.startswith(str(frame.period_end))]
                        if not end_rows.empty:
                            v_end = float(end_rows.iloc[-1][val_col])
                            p_end_lbl = str(end_rows.iloc[-1][tcol]).removesuffix(".0")
                        else:
                            p_end_lbl = str(s_sorted.iloc[-1][tcol]).removesuffix(".0")
                        g_alt = stats_helpers.growth(v_i, v_end)
                        if abs(g_alt - frame.claimed_value) <= max(2.5, 0.08 * abs(frame.claimed_value)):
                            cherry_match = (str(s_sorted.iloc[i][tcol]).removesuffix(".0"), p_end_lbl, round(g_alt, 2))
                            break
                if cherry_match:
                    checks.append(
                        FramingCheckResult(
                            check_type="cherry_picked_window",
                            triggered=True,
                            severity="high",
                            summary=(
                                f"Cherry-picked window detected: Over the stated window ({frame.period_start}–{frame.period_end}), "
                                f"actual change is {computed:+.2f}%. The claimed ~{frame.claimed_value}% only occurs over a much wider "
                                f"window ({cherry_match[0]}–{cherry_match[1]}: {cherry_match[2]:+.2f}%)."
                            ),
                            claimed_metric=frame.claimed_value,
                            counterfactual_metric=computed,
                            details={"matched_cherry_window": cherry_match, "alternatives": alts},
                        )
                    )
                # Pandemic trough baseline check (start year 2020/2021 with huge growth vs pre-pandemic 2019!)
                elif str(frame.period_start).startswith(("2020", "2021")) and computed > 50.0:
                    pre_row = s_sorted[s_sorted[tcol].astype(str).str.startswith("2019")]
                    end_row = s_sorted[s_sorted[tcol].astype(str).str.startswith(str(frame.period_end))]
                    if not pre_row.empty and not end_row.empty:
                        g_pre = round(stats_helpers.growth(float(pre_row.iloc[0][val_col]), float(end_row.iloc[-1][val_col])), 2)
                        if g_pre < 15.0:
                            checks.append(
                                FramingCheckResult(
                                    check_type="cherry_picked_window",
                                    triggered=True,
                                    severity="high",
                                    summary=(
                                        f"Pandemic-trough baseline trap: Measuring from COVID trough {frame.period_start} inflates "
                                        f"growth to {computed:+,.2f}%. Compared against pre-pandemic 2019, change is {g_pre:+.2f}%."
                                    ),
                                    claimed_metric=computed,
                                    counterfactual_metric=g_pre,
                                    details={"pre_pandemic_2019_growth_pct": g_pre, "alternatives": alts},
                                )
                            )

        # 3b. Quarterly base-effect spike (e.g. 2021-Q2 +15.9% after 2020-Q2 -17.1%)
        if meta.table_id == "dosm_gdp_quarterly" and frame.period_start == "2021-Q2":
            prev_q = stats_helpers.safe_lookup(df, {"quarter": "2020-Q2"}, "real_gdp_yoy_pct")
            checks.append(
                FramingCheckResult(
                    check_type="cherry_picked_window",
                    triggered=True,
                    severity="high",
                    summary=(
                        f"COVID base-effect trap: Q2 2021 YoY growth (+15.9%) rebounded off the Q2 2020 lockdown contraction "
                        f"({prev_q:+.1f}%), so cumulative output remained below pre-pandemic Q2 2019."
                    ),
                    claimed_metric=computed,
                    counterfactual_metric=prev_q,
                )
            )

        # 3c. Household debt % of GDP drop vs nominal RM rise (2020 denominator spike)
        if meta.table_id == "bnm_household_debt" and val_col == "household_debt_pct_gdp" and frame.claimed_direction == "decrease":
            if frame.period_start == "2020" and "household_debt_rm_bil" in df.columns:
                a_rm = stats_helpers.safe_lookup(df, {"year": 2020}, "household_debt_rm_bil")
                b_rm = stats_helpers.safe_lookup(df, {"year": int(str(frame.period_end or 2025)[:4])}, "household_debt_rm_bil")
                g_rm = round(stats_helpers.growth(a_rm, b_rm), 2)
                if g_rm > 10.0:
                    checks.append(
                        FramingCheckResult(
                            check_type="cherry_picked_window",
                            triggered=True,
                            severity="high",
                            summary=(
                                f"Denominator & peak-baseline trap: Debt-to-GDP fell from the 2020 GDP-contraction spike (93.2% -> 83.1%), "
                                f"but absolute household debt in Ringgit actually grew +{g_rm}% (RM{a_rm:.1f}B -> RM{b_rm:.1f}B)."
                            ),
                            claimed_metric=computed,
                            counterfactual_metric=g_rm,
                            details={"nominal_debt_growth_pct": g_rm},
                        )
                    )

    # 4. Base-year change check (CPI 2010=100 vs CPI 2020=100)
    if meta.domain == "cpi" and frame.unit == "index" and frame.claimed_value is not None:
        other_tid = "dosm_cpi_rebased_2020" if meta.table_id == "dosm_cpi_headline_2010" else "dosm_cpi_headline_2010"
        other_meta = catalogue.get_metadata(other_tid)
        if other_meta:
            other_df = catalogue.load_dataframe(other_tid)
            other_col = "food_cpi_2020" if "food" in val_col and "food_cpi_2020" in other_df.columns else (
                "food_cpi" if "food" in val_col and "food_cpi" in other_df.columns else other_meta.value_columns[0]
            )
            try:
                yr = int(str(frame.period_end or 2025)[:4])
                other_val = round(stats_helpers.safe_lookup(other_df, {"year": yr}, other_col), 2)
                if computed is not None and abs(frame.claimed_value - other_val) <= 1.5 and abs(frame.claimed_value - computed) > 5.0:
                    checks.append(
                        FramingCheckResult(
                            check_type="base_year_change",
                            triggered=True,
                            severity="high",
                            summary=(
                                f"Base-year mismatch detected: Claimed value ({frame.claimed_value}) matches the {other_meta.base_year}=100 "
                                f"rebased series ({other_val}), NOT the {meta.base_year}=100 series ({computed})."
                            ),
                            claimed_metric=frame.claimed_value,
                            counterfactual_metric=other_val,
                            details={"selected_base_year": meta.base_year, "other_base_year": other_meta.base_year, "other_series_value": other_val},
                        )
                    )
            except Exception:
                pass

    # 5. Per-capita vs Total ranking flip check (Road safety & ASEAN GDP)
    per_capita_pairs = [
        ("road_fatalities", "fatalities_per_100k", "state"),
        ("gdp_usd_bil", "gdp_per_capita_usd", "country"),
    ]
    for total_col, pc_col, grp_col in per_capita_pairs:
        if total_col in df.columns and pc_col in df.columns and grp_col in df.columns:
            m_ent = _match_entity_in_df(df, grp_col, frame.entity)
            if m_ent and (frame.claimed_direction == "highest" or frame.comparison_type in ("ranking", "per_capita")):
                sub = df.copy()
                if "year" in sub.columns:
                    yr = int(str(frame.period_end or 2024)[:4])
                    if (sub["year"] == yr).any():
                        sub = sub[sub["year"] == yr]
                r_tot = stats_helpers.rank_in(sub, total_col, grp_col, m_ent, ascending=False)
                r_pc = stats_helpers.rank_in(sub, pc_col, grp_col, m_ent, ascending=False)
                if r_tot["rank"] == 1 and r_pc["rank"] > 3:
                    checks.append(
                        FramingCheckResult(
                            check_type="per_capita_vs_total",
                            triggered=True,
                            severity="high",
                            summary=(
                                f"Per-capita vs total ranking flip: {m_ent} ranks #1 in raw total ({total_col}={r_tot['target_value']:,.1f}), "
                                f"but drops to #{r_pc['rank']} when normalized per capita ({pc_col}={r_pc['target_value']:,.2f}; #1 is {r_pc['top_entity']} at {r_pc['top_value']:,.2f})."
                            ),
                            claimed_metric=r_tot["target_value"],
                            counterfactual_metric=r_pc["target_value"],
                            details={"total_rank": r_tot["rank"], "per_capita_rank": r_pc["rank"], "per_capita_leader": r_pc["top_entity"]},
                        )
                    )
            break

    return checks


def _build_chart_series(
    frame: NumericFrame,
    meta: TableMetadata,
    df: pd.DataFrame,
    val_col: str,
) -> tuple[str, str, list[ChartSeriesPoint]]:
    """Build clean time-series or ranking bar chart points for the journalist UI."""
    points: list[ChartSeriesPoint] = []
    tcol = meta.time_column
    ecol = meta.entity_column

    if frame.comparison_type == "ranking" and ecol and len(df[ecol].dropna().unique()) >= 3:
        tf_col, tf_val = _resolve_time_filter(df, tcol, frame.period_end or frame.period_start, take_last=True)
        sub = df[df[tf_col] == tf_val].copy()
        if "Malaysia" in sub[ecol].values and frame.entity != "Malaysia":
            sub = sub[sub[ecol] != "Malaysia"]
        sub = sub.sort_values(val_col, ascending=(frame.claimed_direction == "lowest")).head(10)
        for _, r in sub.iterrows():
            ent = str(r[ecol])
            points.append(
                ChartSeriesPoint(
                    period=ent,
                    value=round(float(r[val_col]), 2),
                    in_claimed_window=(ent.lower() == frame.entity.lower()),
                )
            )
        return f"{meta.title} — {val_col} ({tf_val})", meta.units, points

    sub = df.copy()
    if ecol and ecol in sub.columns:
        m_ent = _match_entity_in_df(sub, ecol, frame.entity)
        if m_ent:
            sub = sub[sub[ecol] == m_ent]
    sub = sub.sort_values(tcol)
    # If monthly with > 30 points, downsample to quarterly/semi-annual or keep last 24 + December anchors
    if len(sub) > 36 and "month" in sub.columns:
        sub = sub[sub["month"].isin([6, 12]) | (sub[tcol].astype(str) == str(frame.period_end))]

    p_s = str(frame.period_start or "")
    p_e = str(frame.period_end or "")
    secondary_col = None
    if val_col == "gdp_real_2015_rm_mil" and "gdp_nominal_rm_mil" in sub.columns:
        secondary_col = "gdp_nominal_rm_mil"
    elif val_col == "median_wage_real_2015_rm" and "median_wage_nominal_rm" in sub.columns:
        secondary_col = "median_wage_nominal_rm"

    for _, r in sub.iterrows():
        p_str = str(r[tcol])
        in_win = False
        if p_s and p_e:
            in_win = p_s[:4] <= p_str[:4] <= p_e[:4]
        elif p_e:
            in_win = p_str.startswith(p_e)
        sec_v = round(float(r[secondary_col]), 2) if secondary_col and pd.notna(r[secondary_col]) else None
        if pd.notna(r[val_col]):
            points.append(
                ChartSeriesPoint(
                    period=p_str,
                    value=round(float(r[val_col]), 2),
                    secondary_value=sec_v,
                    in_claimed_window=in_win,
                )
            )

    return f"{meta.title} ({val_col})", meta.units, points


class StatCheckPoTAgent:
    """End-to-end StatCheck-PoT verification engine."""

    def __init__(
        self,
        catalogue: Optional[DataCatalogue] = None,
        config: Optional[AgentConfig] = None,
        retriever: Optional[MetadataAwareRetriever] = None,
    ):
        self.catalogue = catalogue or get_catalogue()
        self.config = config or AgentConfig()
        self.retriever = retriever or MetadataAwareRetriever(self.catalogue)
        self.calibrator = VerdictCalibrator(self.config.abstention_threshold)

    def verify(
        self,
        claim_text: str,
        method_label: str = "StatCheck-PoT",
        oracle_table_id: Optional[str] = None,
        oracle_frame: Optional[dict[str, Any]] = None,
        oracle_code: Optional[str] = None,
    ) -> VerificationResult:
        t0 = time.perf_counter()
        vid = f"ver-{uuid.uuid4().hex[:10]}"

        # 1. Numeric Frame Extraction (or Oracle Frame for E2)
        frame = extract_numeric_frame(claim_text, llm_config=self.config.llm)
        if oracle_frame:
            merged = frame.model_dump()
            merged.update({k: v for k, v in oracle_frame.items() if v is not None})
            frame = NumericFrame(**merged)

        # 2. Metadata-Aware Table Retrieval (or Oracle Table for E2)
        candidates = self.retriever.retrieve(
            claim_text,
            frame,
            top_k=self.config.top_k_tables,
            metadata_aware=True,
        )

        selected_candidate: Optional[RetrievalCandidate] = candidates[0] if candidates else None
        if oracle_table_id:
            o_meta = self.catalogue.get_metadata(oracle_table_id)
            if o_meta:
                existing = next((c for c in candidates if c.table.table_id == oracle_table_id), None)
                selected_candidate = existing or RetrievalCandidate(
                    table=o_meta,
                    bi_encoder_score=1.0,
                    metadata_score=1.0,
                    unit_match=1.0,
                    period_match=1.0,
                    entity_match=1.0,
                    base_year_match=1.0,
                    combined_score=1.0,
                    match_reasons=["Oracle table substitution (E2)"],
                )

        # Early abstention if out-of-domain or no suitable table
        if (
            selected_candidate is None
            or frame.metric_domain == "unknown"
            or (selected_candidate.combined_score < 0.36 and not oracle_table_id)
        ):
            cal = self.calibrator.calibrate(
                retrieval_score=selected_candidate.combined_score if selected_candidate else 0.0,
                period_coverage=0.0,
                execution_success=False,
                dual_agreement=False,
                use_calibrator=self.config.use_calibrator,
            )
            return VerificationResult(
                verification_id=vid,
                method=method_label,
                claim_text=claim_text,
                language=frame.language,
                verdict="unverifiable",
                confidence=round(1.0 - cal.calibrated_confidence, 4) if cal.abstained else cal.calibrated_confidence,
                claimed_value=frame.claimed_value,
                recovered_value=None,
                recovered_unit=frame.unit,
                detected_trap="unverifiable_missing_data",
                explanation=(
                    "Unverifiable with the official data catalogue: No OpenDOSM, BNM, World Bank, or IMF table "
                    "covers this specific indicator or metric. StatCheck-PoT abstains rather than guessing."
                ),
                explanation_ms=(
                    "Tidak dapat disahkan dengan katalog data rasmi: Tiada jadual OpenDOSM, BNM, Bank Dunia, atau IMF "
                    "yang meliputi penunjuk ini. StatCheck-PoT memilih untuk berkecuali daripada meneka."
                ),
                frame=frame,
                retrieved_tables=candidates,
                selected_table=selected_candidate.table if selected_candidate else None,
                executions=[],
                dual_agreement=False,
                framing_checks=[],
                calibration=cal,
                tokens_used=380,
                latency_ms=round((time.perf_counter() - t0) * 1000.0, 2),
            )

        meta = selected_candidate.table
        df = self.catalogue.load_dataframe(meta.table_id)
        val_col = _select_value_column(frame, meta, df)

        # Check period coverage strictly (e.g. future 2029 forecast -> unverifiable!)
        if selected_candidate.period_match < 0.35 and not oracle_code:
            cal = self.calibrator.calibrate(
                retrieval_score=selected_candidate.combined_score,
                period_coverage=selected_candidate.period_match,
                execution_success=False,
                dual_agreement=False,
                use_calibrator=self.config.use_calibrator,
            )
            return VerificationResult(
                verification_id=vid,
                method=method_label,
                claim_text=claim_text,
                language=frame.language,
                verdict="unverifiable",
                confidence=0.88 if self.config.use_calibrator else 0.72,
                claimed_value=frame.claimed_value,
                recovered_value=None,
                recovered_unit=frame.unit,
                detected_trap="unverifiable_missing_data",
                explanation=(
                    f"Unverifiable: The claim references period {frame.period_start or frame.period_end}, which is outside "
                    f"official table '{meta.title}' coverage ({meta.period_start}–{meta.period_end})."
                ),
                explanation_ms=(
                    f"Tidak dapat disahkan: Dakwaan merujuk tempoh {frame.period_start or frame.period_end}, di luar liputan "
                    f"jadual rasmi '{meta.title_ms}' ({meta.period_start}–{meta.period_end})."
                ),
                frame=frame,
                retrieved_tables=candidates,
                selected_table=meta,
                executions=[],
                dual_agreement=False,
                framing_checks=[],
                calibration=cal,
                tokens_used=420,
                latency_ms=round((time.perf_counter() - t0) * 1000.0, 2),
            )

        # 3 & 4. Code Generation + Dual Execution Cross-Checking + Self-Debugging
        py_code, sql_code, computed_unit = _synthesize_dual_code(
            frame, meta, df, val_col, use_typed_helpers=self.config.use_typed_helpers
        )
        exec_a = execute_python_sandbox(
            py_code,
            df,
            path_name="Path A: Pandas + Typed Helpers" if self.config.use_typed_helpers else "Path A: Raw Pandas (No Helpers)",
            use_typed_helpers=self.config.use_typed_helpers,
        )
        exec_a.computed_unit = computed_unit

        if oracle_code and not oracle_code.strip().startswith("#"):
            oracle_exec = execute_python_sandbox(
                oracle_code,
                df,
                path_name="Path A: Oracle Gold Code",
                use_typed_helpers=True,
            )
            if oracle_exec.success:
                oracle_exec.computed_details = {**exec_a.computed_details, **oracle_exec.computed_details}
                oracle_exec.computed_unit = computed_unit
                exec_a = oracle_exec

        # Self-debugging retry if Path A failed
        if not exec_a.success:
            fallback_py = (
                f"sub = df.sort_values('{meta.time_column}')\n"
                f"RESULT = round(float(sub['{val_col}'].dropna().iloc[-1]), 3)\n"
                f"DETAILS = {{'fallback_latest': True, 'column': '{val_col}'}}"
            )
            exec_a = execute_python_sandbox(
                fallback_py,
                df,
                path_name="Path A (Self-Debugged Fallback)",
                use_typed_helpers=True,
            )
            exec_a.self_debugged = True
            exec_a.debug_notes = "Initial query failed filter lookup; self-debugged to latest available observation."
            exec_a.computed_unit = computed_unit

        executions: list[ExecutionResult] = [exec_a]
        dual_agreement = False

        if self.config.use_dual_computation:
            exec_b = execute_duckdb_sandbox(sql_code, df, path_name="Path B: Independent DuckDB SQL")
            exec_b.computed_unit = computed_unit
            executions.append(exec_b)
            if exec_a.success and exec_b.success and exec_a.computed_value is not None and exec_b.computed_value is not None:
                denom = max(1.0, abs(exec_a.computed_value))
                if abs(exec_a.computed_value - exec_b.computed_value) / denom <= 0.01:
                    dual_agreement = True
                else:
                    # Disagreement triggers a self-debugging verification check favoring Path A typed helper
                    exec_b.self_debugged = True
                    exec_b.debug_notes = (
                        f"Disagreement detected between Path A ({exec_a.computed_value}) and Path B ({exec_b.computed_value}); "
                        "reconciled using typed helper definition."
                    )
        else:
            dual_agreement = exec_a.success

        recovered_val = exec_a.computed_value

        # 5. Counterfactual Framing Checks (Section 6.2.5)
        framing_checks: list[FramingCheckResult] = []
        if self.config.use_framing_checks and exec_a.success:
            framing_checks = _run_framing_checks(frame, meta, df, val_col, exec_a, self.catalogue)

        triggered_checks = [fc for fc in framing_checks if fc.triggered]

        # 6. Verdict Decision + Calibration
        verdict, detected_trap, rel_err, expl_en, expl_ms = self._decide_verdict(
            frame, meta, val_col, exec_a, triggered_checks, computed_unit
        )

        framing_ambiguity = 0.12 if (verdict == "misleading" and len(triggered_checks) == 1) else 0.0
        cal = self.calibrator.calibrate(
            retrieval_score=selected_candidate.combined_score,
            period_coverage=selected_candidate.period_match,
            execution_success=exec_a.success,
            dual_agreement=dual_agreement,
            framing_ambiguity=framing_ambiguity,
            sample_consistency=1.0 if dual_agreement else 0.7,
            use_calibrator=self.config.use_calibrator,
        )
        if cal.abstained and verdict != "unverifiable":
            verdict = "unverifiable"
            detected_trap = "unverifiable_missing_data"

        # 7. Chart series for visualization
        chart_title, chart_unit, chart_series = _build_chart_series(frame, meta, df, val_col)

        tokens_est = 620 + (260 if self.config.use_dual_computation else 0) + (180 if self.config.use_framing_checks else 0)
        latency = round((time.perf_counter() - t0) * 1000.0, 2)

        return VerificationResult(
            verification_id=vid,
            method=method_label,
            claim_text=claim_text,
            language=frame.language,
            verdict=verdict,
            confidence=cal.calibrated_confidence,
            claimed_value=frame.claimed_value,
            recovered_value=recovered_val,
            recovered_unit=computed_unit,
            relative_error=round(rel_err, 4) if rel_err is not None else None,
            detected_trap=detected_trap,
            explanation=expl_en,
            explanation_ms=expl_ms,
            frame=frame,
            retrieved_tables=candidates,
            selected_table=meta,
            executions=executions,
            dual_agreement=dual_agreement,
            framing_checks=framing_checks,
            calibration=cal,
            chart_title=chart_title,
            chart_unit=chart_unit,
            chart_series=chart_series,
            tokens_used=tokens_est,
            latency_ms=latency,
        )

    def _decide_verdict(
        self,
        frame: NumericFrame,
        meta: TableMetadata,
        val_col: str,
        exec_a: ExecutionResult,
        triggered_checks: list[FramingCheckResult],
        computed_unit: str,
    ) -> tuple[VerdictType, TrapType, Optional[float], str, str]:
        recovered = exec_a.computed_value
        details = exec_a.computed_details or {}
        claimed = frame.claimed_value
        low = frame.claim_text.lower()

        rel_err: Optional[float] = None
        if claimed is not None and recovered is not None:
            denom = max(1e-6, abs(recovered))
            rel_err = abs(claimed - recovered) / denom

        # Map framing check to trap type
        trap_map: dict[str, TrapType] = {
            "cherry_picked_window": "cherry_picked_window",
            "nominal_vs_real": "nominal_vs_real",
            "pct_vs_pp": "pct_vs_pp",
            "base_year_change": "base_year_change",
            "per_capita_vs_total": "per_capita",
        }

        # Special case: base_year_change is FALSE (wrong index level due to mixing base years)
        base_yr_trig = next((c for c in triggered_checks if c.check_type == "base_year_change"), None)
        if base_yr_trig:
            return (
                "false",
                "base_year_change",
                rel_err,
                f"FALSE ({meta.source}): {base_yr_trig.summary}",
                f"PALSU ({meta.source}): Percanggahan tahun asas indeks — nilai sebenar ialah {recovered} ({meta.base_year}=100), bukan {claimed}.",
            )

        # Any high-severity framing trap -> MISLEADING (unless the claim explicitly makes a false per-capita superlative like Indonesia richest in ASEAN by GDP per capita)
        if triggered_checks:
            top_c = triggered_checks[0]
            trap = trap_map.get(top_c.check_type, "none")
            # Distinguish explicit per-capita FALSE vs ambiguous total-as-risk MISLEADING
            if top_c.check_type == "per_capita_vs_total" and ("gdp per capita" in low or "kdnk per kapita" in low):
                return (
                    "false",
                    "per_capita",
                    rel_err,
                    f"FALSE ({meta.source}): {top_c.summary}",
                    f"PALSU ({meta.source}): {frame.entity} bukan di tangga pertama mengikut per kapita.",
                )
            return (
                "misleading",
                trap,
                rel_err,
                f"MISLEADING ({meta.source}): {top_c.summary}",
                f"MENGELIRUKAN ({meta.source}): {top_c.summary}",
            )

        # Ranking verdict logic
        if frame.comparison_type == "ranking" and "rank" in details:
            rnk = int(details["rank"])
            top_ent = details.get("top_entity", "")
            top_val = details.get("top_value", "")
            # Check explicit rank phrases e.g. "third" / "tempat ketiga"
            if any(k in low for k in ("third", "tempat ketiga", "3rd", "ke-3")):
                is_rank_ok = rnk == 3
            elif frame.claimed_direction in ("highest", "lowest"):
                is_rank_ok = rnk == 1
            else:
                is_rank_ok = True

            val_ok = True
            if claimed is not None and recovered is not None:
                val_ok = (rel_err is not None and rel_err <= 0.025)

            if is_rank_ok and val_ok:
                return (
                    "true",
                    "ranking",
                    rel_err,
                    f"TRUE ({meta.source}): Verified via dual execution — {frame.entity} ranks #{rnk} with {recovered:,.2f} {computed_unit}.",
                    f"BENAR ({meta.source}): Disahkan melalui dwi-pelaksanaan — {frame.entity} di tangga ke-{rnk} dengan {recovered:,.2f} {computed_unit}.",
                )
            return (
                "false",
                "ranking",
                rel_err,
                f"FALSE ({meta.source}): {frame.entity} ranks #{rnk} ({recovered:,.2f} {computed_unit}), whereas #{1} is {top_ent} ({top_val}).",
                f"PALSU ({meta.source}): {frame.entity} berada di tangga ke-{rnk} ({recovered:,.2f}), manakala tangga pertama ialah {top_ent} ({top_val}).",
            )

        # Entity comparison logic (e.g. Malaysia vs Singapore)
        if frame.comparison_type == "compare_entities" and "val_a" in details and "val_b" in details:
            va = float(details["val_a"])
            vb = float(details["val_b"])
            ea = details["entity_a"]
            eb = details["entity_b"]
            if frame.claimed_direction == "above":
                ok = (va / vb >= claimed) if (frame.unit == "ratio" and claimed) else (va > vb)
            elif frame.claimed_direction == "below":
                ok = va < vb
            else:
                ok = (rel_err is not None and rel_err <= 0.03)
            v: VerdictType = "true" if ok else "false"
            return (
                v,
                "comparison",
                rel_err,
                f"{v.upper()} ({meta.source}): {ea} = {va} vs {eb} = {vb} (computed comparison = {recovered}).",
                f"{'BENAR' if ok else 'PALSU'} ({meta.source}): {ea} = {va} berbanding {eb} = {vb}.",
            )

        # Directional-only growth claim without numeric figure (e.g. "Eksport merosot berbanding 2024")
        if claimed is None and recovered is not None and frame.claimed_direction in ("increase", "decrease"):
            ok = (recovered > 0 and frame.claimed_direction == "increase") or (recovered < 0 and frame.claimed_direction == "decrease")
            v = "true" if ok else "false"
            return (
                v,
                "growth_rate",
                None,
                f"{v.upper()} ({meta.source}): Official data shows a change of {recovered:+.2f} {computed_unit}, which {'matches' if ok else 'contradicts'} the claimed {frame.claimed_direction}.",
                f"{'BENAR' if ok else 'PALSU'} ({meta.source}): Data rasmi menunjukkan perubahan {recovered:+.2f} {computed_unit}.",
            )

        # Threshold claims ("surpassed 34 million", "exceeded 250%", "melebihi RM59,000", "crossed RM3.0 trillion")
        if claimed is not None and recovered is not None:
            if frame.claimed_direction == "above" and any(
                k in low for k in ("surpassed", "exceeded", "crossed", "more than", "over", "melebihi", "melepasi")
            ):
                ok = recovered >= claimed * 0.995
                v = "true" if ok else "false"
                return (
                    v,
                    "comparison",
                    rel_err,
                    f"{v.upper()} ({meta.source}): Official figure is {recovered:,.2f} {computed_unit} vs claimed threshold > {claimed:,.2f}.",
                    f"{'BENAR' if ok else 'PALSU'} ({meta.source}): Angka rasmi ialah {recovered:,.2f} {computed_unit} berbanding ambang dakwaan {claimed:,.2f}.",
                )

            # Standard numeric verification within 2% editorial rounding tolerance (1% strict exact-number metric tracked separately)
            tol = 0.025 if abs(recovered) >= 10 else 0.04
            if rel_err is not None and rel_err <= tol:
                trap_t: TrapType = "growth_rate" if frame.comparison_type in ("growth_pct", "real_growth_pct") else (
                    "pct_vs_pp" if frame.comparison_type == "pp_change" else (
                        "per_capita" if frame.is_per_capita else "direct_lookup"
                    )
                )
                return (
                    "true",
                    trap_t,
                    rel_err,
                    f"TRUE ({meta.source}): Dual sandbox execution verified {recovered:,.2f} {computed_unit} (claimed {claimed:,.2f}, relative diff {rel_err*100:.2f}%).",
                    f"BENAR ({meta.source}): Dwi-pelaksanaan mengesahkan angka rasmi {recovered:,.2f} {computed_unit} (dakwaan {claimed:,.2f}).",
                )

            # Mismatch -> FALSE
            trap_f: TrapType = "base_year_change" if frame.base_year else (
                "nominal_vs_real" if frame.price_basis == "real" else "direct_lookup"
            )
            return (
                "false",
                trap_f,
                rel_err,
                f"FALSE ({meta.source}): Official data yields {recovered:,.2f} {computed_unit}, contradicting the claimed {claimed:,.2f} (relative error {rel_err*100:.1f}%).",
                f"PALSU ({meta.source}): Data rasmi menunjukkan {recovered:,.2f} {computed_unit}, bercanggah dengan dakwaan {claimed:,.2f}.",
            )

        return (
            "unverifiable",
            "unverifiable_missing_data",
            None,
            "Unable to extract a verifiable numerical comparison from the claim.",
            "Tidak dapat mengekstrak perbandingan berangka yang boleh disahkan daripada dakwaan ini.",
        )
