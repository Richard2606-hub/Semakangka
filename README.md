# SemakAngka — StatCheck-PoT Numeric Fact-Checking Platform

**Can Code-Writing LLM Agents Check the Numbers in the News?**

**SemakAngka** (*"check the numbers"*) is a bilingual (English + Bahasa Melayu) end-user newsroom fact-checking application and controlled research platform implementing **StatCheck-PoT** (*Retrieval-Grounded, Execution-Verified Program-of-Thought Agent with Calibrated Verdicts*).

---

## Key Features Implemented

1. **StatCheck-PoT 8-Stage Verification Engine (`semakangka/agent/`)**
   - **Bilingual Numeric Frame Decomposition** (`frame_extractor.py`): Parses EN/BM news claims into a constrained JSON schema (`NumericFrame`).
   - **Two-Stage Metadata-Aware Bilingual Table Retrieval** (`semakangka/retrieval/retriever.py`): Stage-1 semantic retrieval + Stage-2 metadata compatibility scoring (units, frequency, period coverage, entity/geography, base year).
   - **Typed Statistics Helper Library** (`semakangka/helpers/stats_helpers.py`): Auditable `growth`, `pp_change`, `cagr`, `per_capita`, `deflate`, `rebase_index`, `rank_in`, `window_sensitivity`, `safe_lookup`.
   - **Network-Isolated AST-Validated Dual Sandbox** (`semakangka/sandbox/executor.py`): Executes **Path A (Pandas + Typed Helpers)** and **Path B (Independent Read-Only DuckDB SQL)**, comparing outputs within 1% relative tolerance with self-debugging fallback.
   - **Counterfactual Framing Audit**: Automatically tests cherry-picked time windows, nominal vs real inflation-adjusted growth, percent vs percentage points (`%` vs `pp`), base-year rebasing (`2010=100` vs `2020=100`), and per-capita vs raw totals.
   - **Calibrated Verdicts & Selective Abstention** (`semakangka/calibration/calibrator.py`): Logistic calibration with ECE/Brier tracking and automatic abstention (`unverifiable`) below threshold $\tau$ or when official data coverage is absent.
   - **Runnable Jupyter Notebook & CMS Export** (`semakangka/export/notebook_exporter.py`): Downloads a ready-to-run `.ipynb` reproducing every query, dual check, and chart, plus one-click Markdown export.
   - **QLoRA Local 7B Newsroom Distillation** (`semakangka/training/distillation.py`): Rejection-samples execution-verified trajectories into Hugging Face TRL JSONL + provides `train_qlora.py`.

2. **Official Data Catalogue (`data/catalogue/`)**
   - 18 grounded OpenDOSM, Bank Negara Malaysia (BNM), World Bank, and IMF tables covering CPI (2010 & 2020 base), Labour Force / Unemployment (monthly & state), GDP (nominal/real/quarterly), Household Income & Poverty, Wages, External Trade, OPR, FX, Household & Public Debt, ASEAN GDP per Capita, Tourism, and Road Safety.
   - Supports **custom CSV upload** directly in the UI for newsroom datasets.

3. **SemakAngka-MY + QuanTemp Benchmark & Perturbation Suite (`data/benchmark/`)**
   - Bilingual (EN + BM), Pre-2024 vs Post-Cutoff-2025 temporal splits, double-annotated (Cohen's $\kappa$ reported), execution-verified gold code, and programmatic controlled perturbations (`changed_number`, `pct_vs_pp`, `base_year_change`, `nominal_vs_real`, `cherry_picked_window`).

4. **All 6 Baselines + Experiments E1–E7 + Statistical Significance (`semakangka/eval/`)**
   - Direct LLM, Text-RAG, Table-in-Prompt, PoT/PAL, ReAct Agent, Self-Consistency PoT, and StatCheck-PoT ablations.
   - Paired Bootstrap 95% CI, exact McNemar's test, Friedman $\chi^2$ test with Holm-Bonferroni correction, Reliability / Selective-Accuracy curves, H1–H6 Hypothesis Scorecard, and Blind Journalist Review Studio (E7).

---

## Quick Start

### 1. Run Backend & Built UI (Single Command)
```powershell
.\.venv\Scripts\uvicorn.exe semakangka.api.app:app --host 127.0.0.1 --port 8000
```
Then open **http://127.0.0.1:8000** in your browser.

### 2. CLI Commands
```powershell
# Rebuild catalogue & bilingual benchmark
.\.venv\Scripts\python.exe -m semakangka.cli init

# Fact-check any claim & export runnable Jupyter Notebook
.\.venv\Scripts\python.exe -m semakangka.cli verify "Malaysian food prices surged 40% in the last five years (2020 to 2025)." --export-notebook

# Run full E1-E6 research evaluation suite
.\.venv\Scripts\python.exe -m semakangka.cli experiments

# Export execution-verified QLoRA distillation trajectories
.\.venv\Scripts\python.exe -m semakangka.cli distill-export
```

### 3. Run Automated Tests
```powershell
.\.venv\Scripts\pytest.exe -v
```
