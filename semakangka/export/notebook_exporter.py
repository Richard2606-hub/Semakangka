"""Journalist-Ready Runnable Jupyter Notebook (.ipynb) & Editorial Markdown Exporter (Section 6.2.8)."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

import nbformat as nbf

from semakangka.config import CATALOGUE_DIR, EXPORTS_DIR
from semakangka.schemas import VerificationResult


def build_reproducible_notebook(result: VerificationResult) -> nbf.NotebookNode:
    """Construct a runnable Jupyter Notebook reproducing every step of a StatCheck-PoT verification."""
    nb = nbf.v4.new_notebook()
    cells = []

    verdict_badge = result.verdict.upper()
    tbl = result.selected_table
    src_line = f"[{tbl.source} — {tbl.title}]({tbl.source_url})" if tbl else "No matching official table"

    # Cell 1: Editorial Fact-Check Header
    header_md = f"""# SemakAngka Fact-Check Verification Notebook

- **Verification ID:** `{result.verification_id}`
- **Generated (UTC):** {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M UTC')}
- **Method:** `{result.method}`
- **Claim ({result.language.upper()}):** > "{result.claim_text}"

## Calibrated Verdict: `{verdict_badge}` ({result.confidence * 100:.1f}% calibrated confidence)

| Metric | Value |
|---|---|
| Claimed Number | `{result.claimed_value}` {result.frame.unit} |
| Official Verified Number | `{result.recovered_value}` {result.recovered_unit or ''} |
| Statistical Trap Detected | `{result.detected_trap}` |
| Dual-Path Agreement | `{'YES' if result.dual_agreement else 'NO'}` |
| Official Data Source | {src_line} |

### Journalist Summary
{result.explanation}
"""
    if result.explanation_ms:
        header_md += f"\n**Ringkasan (BM):** {result.explanation_ms}\n"

    cells.append(nbf.v4.new_markdown_cell(header_md))

    # Cell 2: Structured Numeric Frame
    frame_json = json.dumps(result.frame.model_dump(), indent=2, ensure_ascii=False)
    cells.append(
        nbf.v4.new_markdown_cell("## Step 1: Extracted Numeric Frame (Constrained JSON Schema)")
    )
    cells.append(
        nbf.v4.new_code_cell(
            f"numeric_frame = {frame_json}\n"
            "import json\n"
            "print(json.dumps(numeric_frame, indent=2))"
        )
    )

    # Cell 3: Load Official Table & Typed Statistics Helpers
    if tbl:
        csv_rel = str((CATALOGUE_DIR / tbl.file_name).resolve()).replace("\\", "/")
        cells.append(
            nbf.v4.new_markdown_cell(
                f"## Step 2: Load Official Statistical Table\n\n"
                f"- **Table ID:** `{tbl.table_id}`\n"
                f"- **Units:** `{tbl.units}` | **Frequency:** `{tbl.frequency}` | **Coverage:** `{tbl.period_start}` to `{tbl.period_end}`\n"
                f"- **Base Year:** `{tbl.base_year}`\n"
                f"- **Notes:** {tbl.notes}"
            )
        )
        cells.append(
            nbf.v4.new_code_cell(
                "import pandas as pd\n"
                "import duckdb\n"
                "from semakangka.helpers.stats_helpers import (\n"
                "    growth, pp_change, cagr, per_capita, deflate, rank_in, window_sensitivity, safe_lookup\n"
                ")\n\n"
                f"df = pd.read_csv(r'{csv_rel}')\n"
                "print(f'Loaded {len(df)} rows x {len(df.columns)} columns')\n"
                "df.head(10)"
            )
        )

    # Cell 4 & 5: Dual Execution Cells (Path A Pandas + Path B DuckDB SQL)
    if result.executions:
        cells.append(
            nbf.v4.new_markdown_cell("## Step 3: Dual Execution Cross-Check (Pandas + Helpers vs Independent DuckDB SQL)")
        )
        for ex in result.executions:
            if ex.language == "python_pandas":
                cells.append(
                    nbf.v4.new_code_cell(
                        f"# {ex.path_name}\n"
                        f"{ex.code}\n"
                        "print('Path A Verified Result:', RESULT)"
                    )
                )
            else:
                cells.append(
                    nbf.v4.new_code_cell(
                        f"# {ex.path_name}\n"
                        "con = duckdb.connect(':memory:')\n"
                        "con.register('official_data', df)\n"
                        f"sql = '''\n{ex.code}\n'''\n"
                        "res_sql = con.execute(sql).df()\n"
                        "display(res_sql) if 'display' in globals() else print(res_sql)"
                    )
                )

    # Cell 6: Counterfactual Framing Checks
    if result.framing_checks:
        lines = ["## Step 4: Counterfactual Framing Checks (Misleading Trap Audit)\n"]
        for fc in result.framing_checks:
            icon = "TRIGGERED" if fc.triggered else "CLEAR"
            lines.append(f"- **[{icon}] `{fc.check_type}`** ({fc.severity}): {fc.summary}")
        cells.append(nbf.v4.new_markdown_cell("\n".join(lines)))

    # Cell 7: Reproducible Visualization Cell
    if result.chart_series:
        series_json = json.dumps([pt.model_dump() for pt in result.chart_series], indent=2)
        cells.append(nbf.v4.new_markdown_cell("## Step 5: Evidence Chart"))
        cells.append(
            nbf.v4.new_code_cell(
                "import matplotlib.pyplot as plt\n\n"
                f"series = {series_json}\n"
                "periods = [p['period'] for p in series]\n"
                "values = [p['value'] for p in series]\n"
                "colors = ['#d97706' if p['in_claimed_window'] else '#1e3a8a' for p in series]\n\n"
                "fig, ax = plt.subplots(figsize=(10, 4.5))\n"
                "ax.bar(periods, values, color=colors) if len(periods) <= 12 else ax.plot(periods, values, marker='o', color='#1e3a8a')\n"
                f"ax.set_title({repr(result.chart_title or 'Official Statistical Evidence')})\n"
                f"ax.set_ylabel({repr(result.chart_unit or '')})\n"
                "plt.xticks(rotation=45, ha='right')\n"
                "plt.tight_layout()\n"
                "plt.show()"
            )
        )

    nb["cells"] = cells
    nb["metadata"] = {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python", "version": "3.12"},
    }
    return nb


def export_notebook_bytes(result: VerificationResult) -> bytes:
    nb = build_reproducible_notebook(result)
    return nbf.writes(nb).encode("utf-8")


def save_notebook_file(result: VerificationResult, out_dir: Path = EXPORTS_DIR) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"semakangka_{result.verification_id}.ipynb"
    path.write_bytes(export_notebook_bytes(result))
    return path


def export_editorial_markdown(result: VerificationResult) -> str:
    """Export a clean newsroom CMS-ready Markdown fact-check card."""
    tbl = result.selected_table
    lines = [
        f"# Fact-Check: {result.verdict.upper()} ({result.confidence * 100:.1f}% confidence)",
        "",
        f"> **Claim:** {result.claim_text}",
        "",
        f"**Official Figure:** `{result.recovered_value}` {result.recovered_unit or ''} (Claimed: `{result.claimed_value}` {result.frame.unit})",
        f"**Trap Classification:** `{result.detected_trap}`",
        "",
        "## Editorial Finding",
        result.explanation,
    ]
    if result.explanation_ms:
        lines.extend(["", "**Bahasa Melayu:**", result.explanation_ms])
    if result.framing_checks:
        lines.extend(["", "## Counterfactual Framing Checks"])
        for fc in result.framing_checks:
            status = "TRIGGERED" if fc.triggered else "OK"
            lines.append(f"- [{status}] **{fc.check_type}**: {fc.summary}")
    if tbl:
        lines.extend(
            [
                "",
                "## Data Citation",
                f"- **Source:** {tbl.source}",
                f"- **Table:** {tbl.title} (`{tbl.table_id}`)",
                f"- **Coverage:** {tbl.period_start} – {tbl.period_end} ({tbl.units})",
                f"- **Link:** {tbl.source_url}",
            ]
        )
    return "\n".join(lines)
