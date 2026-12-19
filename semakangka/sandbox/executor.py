"""Network-isolated, AST-validated code execution sandbox for pandas + DuckDB verification (Section 10)."""

from __future__ import annotations

import ast
import io
import math
import statistics
import threading
import time
from contextlib import redirect_stdout
from typing import Any, Optional

import duckdb
import numpy as np
import pandas as pd

from semakangka.helpers import stats_helpers
from semakangka.schemas import ExecutionResult

_DUCKDB_LOCAL = threading.local()


def _get_duckdb_con() -> duckdb.DuckDBPyConnection:
    con = getattr(_DUCKDB_LOCAL, "con", None)
    if con is None:
        con = duckdb.connect(database=":memory:")
        _DUCKDB_LOCAL.con = con
    return con

FORBIDDEN_MODULES = {
    "os",
    "sys",
    "subprocess",
    "shutil",
    "socket",
    "urllib",
    "http",
    "requests",
    "httpx",
    "pathlib",
    "glob",
    "ctypes",
    "importlib",
    "builtins",
    "pickle",
    "marshal",
    "multiprocessing",
    "threading",
    "signal",
}

FORBIDDEN_CALLS = {
    "eval",
    "exec",
    "compile",
    "__import__",
    "open",
    "input",
    "getattr",
    "setattr",
    "delattr",
    "globals",
    "locals",
    "vars",
    "breakpoint",
}

SAFE_BUILTINS = {
    "abs": abs,
    "all": all,
    "any": any,
    "bool": bool,
    "dict": dict,
    "enumerate": enumerate,
    "filter": filter,
    "float": float,
    "int": int,
    "isinstance": isinstance,
    "len": len,
    "list": list,
    "map": map,
    "max": max,
    "min": min,
    "pow": pow,
    "print": print,
    "range": range,
    "round": round,
    "set": set,
    "sorted": sorted,
    "str": str,
    "sum": sum,
    "tuple": tuple,
    "zip": zip,
    "None": None,
    "True": True,
    "False": False,
}


class SandboxSecurityError(RuntimeError):
    """Raised when generated code violates sandbox AST safety rules."""


def validate_python_ast(code: str) -> None:
    """Inspect AST to reject unsafe imports, dunder attribute access, and dangerous calls."""
    try:
        tree = ast.parse(code)
    except SyntaxError as exc:
        raise SandboxSecurityError(f"SyntaxError in generated code: {exc}") from exc

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                root = alias.name.split(".")[0]
                if root in FORBIDDEN_MODULES:
                    raise SandboxSecurityError(f"Forbidden import: {alias.name}")
        elif isinstance(node, ast.ImportFrom):
            mod = (node.module or "").split(".")[0]
            if mod in FORBIDDEN_MODULES:
                raise SandboxSecurityError(f"Forbidden import from: {node.module}")
        elif isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name) and node.func.id in FORBIDDEN_CALLS:
                raise SandboxSecurityError(f"Forbidden call: {node.func.id}()")
        elif isinstance(node, ast.Attribute):
            if node.attr.startswith("__") and node.attr.endswith("__"):
                raise SandboxSecurityError(f"Forbidden dunder attribute access: {node.attr}")


def execute_python_sandbox(
    code: str,
    df: pd.DataFrame,
    extra_tables: Optional[dict[str, pd.DataFrame]] = None,
    path_name: str = "Path A: Pandas + Typed Helpers",
    use_typed_helpers: bool = True,
) -> ExecutionResult:
    """Execute verified pandas + stats_helpers Python snippet in a restricted namespace."""
    t0 = time.perf_counter()
    stdout_buf = io.StringIO()
    try:
        validate_python_ast(code)
        env: dict[str, Any] = {
            "__builtins__": SAFE_BUILTINS,
            "pd": pd,
            "np": np,
            "math": math,
            "statistics": statistics,
            "df": df.copy(),
            "RESULT": None,
            "DETAILS": {},
        }
        if extra_tables:
            for k, v in extra_tables.items():
                env[k] = v.copy()
        if use_typed_helpers:
            env.update(
                {
                    "growth": stats_helpers.growth,
                    "pp_change": stats_helpers.pp_change,
                    "cagr": stats_helpers.cagr,
                    "per_capita": stats_helpers.per_capita,
                    "deflate": stats_helpers.deflate,
                    "deflate_series": stats_helpers.deflate_series,
                    "rebase_index": stats_helpers.rebase_index,
                    "rank_in": stats_helpers.rank_in,
                    "window_sensitivity": stats_helpers.window_sensitivity,
                    "safe_lookup": stats_helpers.safe_lookup,
                }
            )

        with redirect_stdout(stdout_buf):
            exec(compile(code, "<semakangka_sandbox>", "exec"), env, env)

        raw_res = env.get("RESULT")
        computed_val: Optional[float] = None
        if raw_res is not None and not isinstance(raw_res, bool):
            computed_val = float(raw_res)
            if not math.isfinite(computed_val):
                computed_val = None

        details = env.get("DETAILS") if isinstance(env.get("DETAILS"), dict) else {}
        elapsed = (time.perf_counter() - t0) * 1000.0
        return ExecutionResult(
            path_name=path_name,
            language="python_pandas",
            code=code,
            success=computed_val is not None,
            computed_value=round(computed_val, 4) if computed_val is not None else None,
            computed_details=details,
            stdout=stdout_buf.getvalue().strip(),
            stderr="" if computed_val is not None else "Code executed without assigning a finite numeric RESULT.",
            runtime_ms=round(elapsed, 2),
        )
    except Exception as exc:
        elapsed = (time.perf_counter() - t0) * 1000.0
        return ExecutionResult(
            path_name=path_name,
            language="python_pandas",
            code=code,
            success=False,
            computed_value=None,
            stdout=stdout_buf.getvalue().strip(),
            stderr=f"{type(exc).__name__}: {exc}",
            runtime_ms=round(elapsed, 2),
        )


def execute_duckdb_sandbox(
    sql: str,
    df: pd.DataFrame,
    table_name: str = "official_data",
    extra_tables: Optional[dict[str, pd.DataFrame]] = None,
    path_name: str = "Path B: Independent DuckDB SQL",
) -> ExecutionResult:
    """Execute read-only SQL query over registered official table(s) using in-memory DuckDB."""
    t0 = time.perf_counter()
    # Reject write/DDL statements
    upper_sql = sql.strip().upper()
    forbidden_sql = ("INSERT ", "UPDATE ", "DELETE ", "DROP ", "ALTER ", "CREATE TABLE", "COPY ", "ATTACH ", "EXPORT ")
    if any(tok in upper_sql for tok in forbidden_sql):
        return ExecutionResult(
            path_name=path_name,
            language="duckdb_sql",
            code=sql,
            success=False,
            stderr="SandboxSecurityError: Read-only SELECT queries only in DuckDB sandbox.",
            runtime_ms=round((time.perf_counter() - t0) * 1000.0, 2),
        )

    con = _get_duckdb_con()
    registered = [table_name]
    try:
        con.register(table_name, df)
        if extra_tables:
            for k, v in extra_tables.items():
                con.register(k, v)
                registered.append(k)
        res_df = con.execute(sql).df()
        val: Optional[float] = None
        details: dict[str, Any] = {}
        if not res_df.empty:
            first_row = res_df.iloc[0].to_dict()
            details = {
                str(k): (None if pd.isna(v) else (float(v) if isinstance(v, (int, float, np.number)) else str(v)))
                for k, v in first_row.items()
            }
            if "result" in res_df.columns and pd.notna(res_df["result"].iloc[0]):
                val = float(res_df["result"].iloc[0])
            else:
                for col in res_df.columns:
                    if pd.api.types.is_numeric_dtype(res_df[col]) and pd.notna(res_df[col].iloc[0]):
                        val = float(res_df[col].iloc[0])
                        break
        elapsed = (time.perf_counter() - t0) * 1000.0
        return ExecutionResult(
            path_name=path_name,
            language="duckdb_sql",
            code=sql,
            success=val is not None and math.isfinite(val),
            computed_value=round(val, 4) if val is not None and math.isfinite(val) else None,
            computed_details=details,
            stdout=res_df.head(5).to_string(index=False) if not res_df.empty else "",
            stderr="" if val is not None else "SQL query returned no numeric result.",
            runtime_ms=round(elapsed, 2),
        )
    except Exception as exc:
        elapsed = (time.perf_counter() - t0) * 1000.0
        return ExecutionResult(
            path_name=path_name,
            language="duckdb_sql",
            code=sql,
            success=False,
            stderr=f"{type(exc).__name__}: {exc}",
            runtime_ms=round(elapsed, 2),
        )
    finally:
        for name in registered:
            try:
                con.unregister(name)
            except Exception:
                pass
