"""Typed statistics helper library for SemakAngka (Section 6.2.3).

Verified, auditable numerical helper functions used by StatCheck-PoT code generation
to prevent arithmetic, percentage vs percentage-point, deflation, and ranking bugs.
"""

from __future__ import annotations

import math
from typing import Any, Optional, Union
import numpy as np
import pandas as pd


def growth(a: float, b: float) -> float:
    """Percentage growth rate from baseline value `a` to new value `b`: ((b - a) / a) * 100.

    Raises ValueError if `a` is zero or non-finite.
    """
    if a is None or b is None or not (math.isfinite(a) and math.isfinite(b)):
        raise ValueError("growth() requires finite numeric inputs")
    if abs(a) < 1e-12:
        raise ValueError("growth() baseline `a` cannot be zero")
    return float(((b - a) / a) * 100.0)


def pp_change(a: float, b: float) -> float:
    """Percentage-point (pp) change from rate `a` to rate `b`: (b - a).

    Use for differences between percentages/rates (e.g. unemployment rate 3.6% -> 3.2% = -0.4 pp,
    or OPR 1.75% -> 3.00% = +1.25 pp, NOT +71.4% unless explicitly talking about relative % change).
    """
    if a is None or b is None or not (math.isfinite(a) and math.isfinite(b)):
        raise ValueError("pp_change() requires finite numeric inputs")
    return float(b - a)


def cagr(start_val: float, end_val: float, n_periods: float) -> float:
    """Compound Annual Growth Rate (%) over `n_periods`."""
    if start_val <= 0 or end_val <= 0 or n_periods <= 0:
        raise ValueError("cagr() requires positive start_val, end_val, and n_periods")
    return float(((end_val / start_val) ** (1.0 / n_periods) - 1.0) * 100.0)


def per_capita(total_val: float, population: float, scale: float = 1.0) -> float:
    """Compute per-capita value: (total_val * scale) / population.

    Example: GDP in RM millions (scale=1e6) divided by population in thousands (population*1e3),
    or scale=1000.0 if total is in millions and population is in thousands.
    """
    if population is None or population <= 0:
        raise ValueError("per_capita() requires positive population")
    return float((total_val * scale) / population)


def deflate(nominal_val: float, cpi_current: float, cpi_base: float) -> float:
    """Convert a nominal value into real (inflation-adjusted) terms at `cpi_base` prices."""
    if cpi_current <= 0 or cpi_base <= 0:
        raise ValueError("deflate() requires positive CPI values")
    return float(nominal_val * (cpi_base / cpi_current))


def deflate_series(
    values: Union[pd.Series, list[float]],
    cpi: Union[pd.Series, list[float]],
    base_cpi: Optional[float] = None,
) -> pd.Series:
    """Deflate a whole nominal series using a CPI series."""
    v = pd.Series(values, dtype=float)
    c = pd.Series(cpi, dtype=float)
    b = float(c.iloc[0]) if base_cpi is None else float(base_cpi)
    if b <= 0 or (c <= 0).any():
        raise ValueError("deflate_series() requires positive CPI values")
    return v * (b / c)


def rebase_index(
    values: Union[pd.Series, list[float]],
    base_value: float,
    new_base: float = 100.0,
) -> pd.Series:
    """Rebase an index series so that `base_value` maps to `new_base` (default 100.0)."""
    if base_value <= 0:
        raise ValueError("rebase_index() requires positive base_value")
    return pd.Series(values, dtype=float) * (new_base / base_value)


def rank_in(
    df: pd.DataFrame,
    value_col: str,
    group_col: str,
    target: str,
    ascending: bool = False,
) -> dict[str, Any]:
    """Rank `target` entity within `df` by `value_col`.

    Returns dict with rank (1-based), total_entities, target_value, top_entity, top_value,
    and full sorted leaderboard.
    """
    clean = df[[group_col, value_col]].dropna().copy()
    clean = clean.groupby(group_col, as_index=False)[value_col].mean()
    clean = clean.sort_values(value_col, ascending=ascending).reset_index(drop=True)
    clean["rank"] = np.arange(1, len(clean) + 1)

    norm_target = target.strip().lower()
    matches = clean[clean[group_col].astype(str).str.strip().str.lower() == norm_target]
    if matches.empty:
        # Substring fallback
        matches = clean[clean[group_col].astype(str).str.lower().str.contains(norm_target, regex=False)]
    if matches.empty:
        raise ValueError(f"Target entity '{target}' not found in column '{group_col}'")

    row = matches.iloc[0]
    top = clean.iloc[0]
    return {
        "rank": int(row["rank"]),
        "total": int(len(clean)),
        "target_entity": str(row[group_col]),
        "target_value": float(row[value_col]),
        "top_entity": str(top[group_col]),
        "top_value": float(top[value_col]),
        "is_top": int(row["rank"]) == 1,
        "leaderboard": [
            {"rank": int(r["rank"]), "entity": str(r[group_col]), "value": float(r[value_col])}
            for _, r in clean.head(8).iterrows()
        ],
    }


def window_sensitivity(
    df: pd.DataFrame,
    time_col: str,
    value_col: str,
    claimed_start: str,
    claimed_end: str,
) -> dict[str, Any]:
    """Compare growth over a claimed time window vs alternative standard windows (1y, 3y, 5y, full).

    Used by StatCheck-PoT's counterfactual framing engine to detect cherry-picked time windows.
    """
    s = df[[time_col, value_col]].dropna().copy()
    s[time_col] = s[time_col].astype(str)
    s = s.sort_values(time_col).reset_index(drop=True)
    if len(s) < 2:
        return {"insufficient_data": True}

    def _val_at(prefix: str, take_last: bool = False) -> Optional[tuple[str, float]]:
        sub = s[s[time_col].str.startswith(str(prefix))]
        if sub.empty:
            return None
        row = sub.iloc[-1] if take_last else sub.iloc[0]
        return str(row[time_col]), float(row[value_col])

    p_start = _val_at(claimed_start, take_last=False)
    p_end = _val_at(claimed_end, take_last=True)
    full_start = (str(s.iloc[0][time_col]), float(s.iloc[0][value_col]))
    full_end = (str(s.iloc[-1][time_col]), float(s.iloc[-1][value_col]))

    # Latest 5-year / 3-year / 1-year windows relative to series end
    end_year = int(full_end[0][:4])
    alternatives: dict[str, dict[str, Any]] = {}
    for label, years_back in [("latest_1y", 1), ("latest_3y", 3), ("latest_5y", 5), ("full_series", None)]:
        if years_back is None:
            st = full_start
        else:
            target_y = str(end_year - years_back)
            st = _val_at(target_y, take_last=False)
        if st is not None and abs(st[1]) > 1e-12:
            alternatives[label] = {
                "start_period": st[0],
                "end_period": full_end[0],
                "start_value": st[1],
                "end_value": full_end[1],
                "growth_pct": round(growth(st[1], full_end[1]), 2),
                "pp_change": round(pp_change(st[1], full_end[1]), 2),
            }

    claimed_growth = None
    if p_start and p_end and abs(p_start[1]) > 1e-12:
        claimed_growth = round(growth(p_start[1], p_end[1]), 2)

    return {
        "claimed_start": p_start[0] if p_start else claimed_start,
        "claimed_end": p_end[0] if p_end else claimed_end,
        "claimed_growth_pct": claimed_growth,
        "alternatives": alternatives,
    }


def safe_lookup(
    df: pd.DataFrame,
    filters: dict[str, Any],
    value_col: str,
    agg: str = "mean",
) -> float:
    """Safely filter a DataFrame and aggregate `value_col`."""
    sub = df.copy()
    for col, val in filters.items():
        if col not in sub.columns:
            raise KeyError(f"Column '{col}' not found in table")
        if isinstance(val, str):
            mask = sub[col].astype(str).str.strip().str.lower() == val.strip().lower()
            if not mask.any():
                mask = sub[col].astype(str).str.startswith(val.strip())
            sub = sub[mask]
        else:
            sub = sub[sub[col] == val]
    if sub.empty:
        raise ValueError(f"No rows matched filters {filters}")
    series = pd.to_numeric(sub[value_col], errors="coerce").dropna()
    if series.empty:
        raise ValueError(f"No numeric values in column '{value_col}' after filtering")
    if agg == "mean":
        return float(series.mean())
    if agg == "sum":
        return float(series.sum())
    if agg == "last":
        return float(series.iloc[-1])
    if agg == "first":
        return float(series.iloc[0])
    if agg == "max":
        return float(series.max())
    if agg == "min":
        return float(series.min())
    raise ValueError(f"Unsupported agg '{agg}'")
