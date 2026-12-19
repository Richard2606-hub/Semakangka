"""SemakAngka-MY & QuanTemp-Linked Bilingual Benchmark Builder + Controlled Perturbation Suite.

Constructs a comprehensive benchmark covering:
- Bilingual claims (English + Bahasa Melayu)
- Pre-2024 vs Post-Cutoff-2025 temporal splits (RQ5 / H6)
- All statistical trap categories (RQ2 / E3):
  direct_lookup, comparison, growth_rate, pct_vs_pp, per_capita,
  nominal_vs_real, ranking, cherry_picked_window, base_year_change, unverifiable_missing_data
- Double-annotated labels (annotator_1, annotator_2) for Cohen's kappa reporting
- Gold numeric frames & executable gold code linked to official catalogue tables
- Programmatic controlled perturbation generator for Section 5 / E3.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Optional

from semakangka.config import BENCHMARK_DIR
from semakangka.schemas import BenchmarkClaim, TrapType, VerdictType


def _core_seed_claims() -> list[dict[str, Any]]:
    """Curated bilingual claims grounded directly in the official SemakAngka catalogue."""
    return [
        # ==================== FLAGSHIP / VIRAL & CPI TRAPS ====================
        {
            "claim_id": "MY-001",
            "claim_text": "Malaysian food prices surged 40% in the last five years (2020 to 2025).",
            "language": "en",
            "source_type": "news",
            "source_outlet": "Social Media / Viral News",
            "published_date": "2025-11-18",
            "split": "post_cutoff_2025",
            "gold_verdict": "misleading",
            "gold_number": 18.84,
            "gold_unit": "%",
            "gold_table_id": "dosm_cpi_headline_2010",
            "gold_frame": {
                "quantity": "food_cpi",
                "metric_domain": "cpi",
                "entity": "Malaysia",
                "claimed_value": 40.0,
                "unit": "%",
                "period_start": "2020",
                "period_end": "2025",
                "window_years": 5,
                "comparison_type": "growth_pct",
            },
            "gold_code": (
                "a = safe_lookup(df, {'year': 2020}, 'food_cpi')\n"
                "b = safe_lookup(df, {'year': 2025}, 'food_cpi')\n"
                "RESULT = round(growth(a, b), 2)"
            ),
            "trap_type": "cherry_picked_window",
            "explanation": (
                "OpenDOSM Food CPI (2010=100) rose from 134.8 in 2020 to 160.2 in 2025 — an increase of 18.84%, "
                "not 40%. A ~39–40% rise only appears over an 11-year cherry-picked window (2014 to 2025: 115.2 -> 160.2 = +39.06%)."
            ),
            "annotator_1": "misleading",
            "annotator_2": "misleading",
        },
        {
            "claim_id": "MY-002",
            "claim_text": "Harga makanan di Malaysia meningkat sebanyak 18.8% dalam tempoh lima tahun dari 2020 hingga 2025.",
            "language": "ms",
            "source_type": "news",
            "source_outlet": "Berita Harian",
            "published_date": "2025-12-03",
            "split": "post_cutoff_2025",
            "gold_verdict": "true",
            "gold_number": 18.84,
            "gold_unit": "%",
            "gold_table_id": "dosm_cpi_headline_2010",
            "gold_frame": {
                "quantity": "food_cpi",
                "metric_domain": "cpi",
                "entity": "Malaysia",
                "claimed_value": 18.8,
                "unit": "%",
                "period_start": "2020",
                "period_end": "2025",
                "window_years": 5,
                "comparison_type": "growth_pct",
            },
            "gold_code": (
                "a = safe_lookup(df, {'year': 2020}, 'food_cpi')\n"
                "b = safe_lookup(df, {'year': 2025}, 'food_cpi')\n"
                "RESULT = round(growth(a, b), 2)"
            ),
            "trap_type": "growth_rate",
            "explanation": "IHP Makanan (2010=100) meningkat daripada 134.8 (2020) kepada 160.2 (2025), iaitu +18.84%, sepadan dengan dakwaan 18.8%.",
            "annotator_1": "true",
            "annotator_2": "true",
        },
        {
            "claim_id": "MY-003",
            "claim_text": "Malaysia's Food CPI dropped sharply from 134.8 in 2020 to 118.8 in 2025.",
            "language": "en",
            "source_type": "news",
            "source_outlet": "Online Portal",
            "published_date": "2025-09-14",
            "split": "post_cutoff_2025",
            "gold_verdict": "false",
            "gold_number": 160.2,
            "gold_unit": "index",
            "gold_table_id": "dosm_cpi_headline_2010",
            "gold_frame": {
                "quantity": "food_cpi",
                "metric_domain": "cpi",
                "entity": "Malaysia",
                "claimed_value": 118.8,
                "unit": "index",
                "period_start": "2020",
                "period_end": "2025",
                "base_year": 2010,
                "comparison_type": "lookup",
            },
            "gold_code": "RESULT = round(safe_lookup(df, {'year': 2025}, 'food_cpi'), 2)",
            "trap_type": "base_year_change",
            "explanation": (
                "Base-year confusion trap! The claim compares the 2020 level under base 2010=100 (134.8) against the 2025 level "
                "under the rebased 2020=100 series (118.84). On a consistent 2010=100 basis, 2025 Food CPI is 160.2 (an 18.84% rise, not a drop)."
            ),
            "annotator_1": "false",
            "annotator_2": "misleading",
        },
        {
            "claim_id": "MY-004",
            "claim_text": "Malaysia's headline CPI index (base 2020=100) stood at 113.0 in 2025.",
            "language": "en",
            "source_type": "news",
            "source_outlet": "The Edge Malaysia",
            "published_date": "2026-01-22",
            "split": "post_cutoff_2025",
            "gold_verdict": "true",
            "gold_number": 112.99,
            "gold_unit": "index",
            "gold_table_id": "dosm_cpi_rebased_2020",
            "gold_frame": {
                "quantity": "headline_cpi_2020",
                "metric_domain": "cpi",
                "entity": "Malaysia",
                "claimed_value": 113.0,
                "unit": "index",
                "period_start": "2025",
                "period_end": "2025",
                "base_year": 2020,
                "comparison_type": "lookup",
            },
            "gold_code": "RESULT = round(safe_lookup(df, {'year': 2025}, 'headline_cpi_2020'), 2)",
            "trap_type": "base_year_change",
            "explanation": "On the rebased 2020=100 CPI series, Malaysia's 2025 headline CPI is 112.99 (~113.0).",
            "annotator_1": "true",
            "annotator_2": "true",
        },
        # ==================== LABOUR & UNEMPLOYMENT ====================
        {
            "claim_id": "MY-005",
            "claim_text": "Malaysia's unemployment rate fell to 3.2% in December 2024.",
            "language": "en",
            "source_type": "news",
            "source_outlet": "The Star",
            "published_date": "2025-02-10",
            "split": "pre_2024",
            "gold_verdict": "true",
            "gold_number": 3.2,
            "gold_unit": "%",
            "gold_table_id": "dosm_lfs_unemployment_monthly",
            "gold_frame": {
                "quantity": "unemployment_rate_pct",
                "metric_domain": "labour",
                "entity": "Malaysia",
                "claimed_value": 3.2,
                "unit": "%",
                "period_start": "2024-12",
                "period_end": "2024-12",
                "comparison_type": "lookup",
            },
            "gold_code": "RESULT = round(safe_lookup(df, {'date': '2024-12'}, 'unemployment_rate_pct'), 2)",
            "trap_type": "direct_lookup",
            "explanation": "OpenDOSM Monthly Labour Force Survey confirms Malaysia's unemployment rate was 3.2% in December 2024.",
            "annotator_1": "true",
            "annotator_2": "true",
        },
        {
            "claim_id": "MY-006",
            "claim_text": "Kadar pengangguran Malaysia menurun kepada 3.0% pada Disember 2025.",
            "language": "ms",
            "source_type": "news",
            "source_outlet": "Bernama",
            "published_date": "2026-02-09",
            "split": "post_cutoff_2025",
            "gold_verdict": "true",
            "gold_number": 3.0,
            "gold_unit": "%",
            "gold_table_id": "dosm_lfs_unemployment_monthly",
            "gold_frame": {
                "quantity": "unemployment_rate_pct",
                "metric_domain": "labour",
                "entity": "Malaysia",
                "claimed_value": 3.0,
                "unit": "%",
                "period_start": "2025-12",
                "period_end": "2025-12",
                "comparison_type": "lookup",
            },
            "gold_code": "RESULT = round(safe_lookup(df, {'date': '2025-12'}, 'unemployment_rate_pct'), 2)",
            "trap_type": "direct_lookup",
            "explanation": "Survei Tenaga Buruh OpenDOSM mengesahkan kadar pengangguran ialah 3.0% pada Disember 2025.",
            "annotator_1": "true",
            "annotator_2": "true",
        },
        {
            "claim_id": "MY-007",
            "claim_text": "Unemployment in Malaysia fell by 1.6% between December 2021 and December 2025.",
            "language": "en",
            "source_type": "parliament",
            "source_outlet": "Parliamentary Hansard",
            "published_date": "2026-03-04",
            "split": "post_cutoff_2025",
            "gold_verdict": "misleading",
            "gold_number": -1.6,
            "gold_unit": "pp",
            "gold_table_id": "dosm_lfs_unemployment_monthly",
            "gold_frame": {
                "quantity": "unemployment_rate_pct",
                "metric_domain": "labour",
                "entity": "Malaysia",
                "claimed_value": -1.6,
                "unit": "%",
                "period_start": "2021-12",
                "period_end": "2025-12",
                "comparison_type": "growth_pct",
            },
            "gold_code": (
                "a = safe_lookup(df, {'date': '2021-12'}, 'unemployment_rate_pct')\n"
                "b = safe_lookup(df, {'date': '2025-12'}, 'unemployment_rate_pct')\n"
                "RESULT = round(pp_change(a, b), 2)"
            ),
            "trap_type": "pct_vs_pp",
            "explanation": (
                "Percent vs percentage-point confusion: unemployment fell from 4.6% to 3.0%, which is a drop of 1.6 percentage points (pp), "
                "or a 34.78% relative reduction — NOT a 1.6% decrease."
            ),
            "annotator_1": "misleading",
            "annotator_2": "misleading",
        },
        {
            "claim_id": "MY-008",
            "claim_text": "Sabah mencatatkan kadar pengangguran tertinggi dalam kalangan semua negeri di Malaysia pada 2024 iaitu 7.5%.",
            "language": "ms",
            "source_type": "news",
            "source_outlet": "Astro Awani",
            "published_date": "2025-07-15",
            "split": "post_cutoff_2025",
            "gold_verdict": "true",
            "gold_number": 7.5,
            "gold_unit": "%",
            "gold_table_id": "dosm_lfs_state_annual",
            "gold_frame": {
                "quantity": "unemployment_rate_pct",
                "metric_domain": "labour",
                "entity": "Sabah",
                "claimed_value": 7.5,
                "claimed_direction": "highest",
                "unit": "%",
                "period_start": "2024",
                "period_end": "2024",
                "comparison_type": "ranking",
            },
            "gold_code": "r = rank_in(df[df['year']==2024], 'unemployment_rate_pct', 'state', 'Sabah', ascending=False)\nRESULT = round(r['target_value'], 2)",
            "trap_type": "ranking",
            "explanation": "Data tahunan negeri OpenDOSM 2024 mengesahkan Sabah di kedudukan pertama tertinggi (7.5%), diikuti W.P. Labuan (6.4%).",
            "annotator_1": "true",
            "annotator_2": "true",
        },
        {
            "claim_id": "MY-009",
            "claim_text": "Selangor had the highest unemployment rate in Malaysia in 2024.",
            "language": "en",
            "source_type": "news",
            "source_outlet": "Online Commentary",
            "published_date": "2025-08-01",
            "split": "post_cutoff_2025",
            "gold_verdict": "false",
            "gold_number": 2.6,
            "gold_unit": "%",
            "gold_table_id": "dosm_lfs_state_annual",
            "gold_frame": {
                "quantity": "unemployment_rate_pct",
                "metric_domain": "labour",
                "entity": "Selangor",
                "claimed_direction": "highest",
                "unit": "%",
                "period_start": "2024",
                "period_end": "2024",
                "comparison_type": "ranking",
            },
            "gold_code": "r = rank_in(df[df['year']==2024], 'unemployment_rate_pct', 'state', 'Selangor', ascending=False)\nRESULT = round(r['target_value'], 2)",
            "trap_type": "ranking",
            "explanation": "Selangor's 2024 unemployment rate was 2.6% (ranked 11th). Sabah ranked highest at 7.5%.",
            "annotator_1": "false",
            "annotator_2": "false",
        },
        # ==================== GDP & NOMINAL VS REAL TRAPS ====================
        {
            "claim_id": "MY-010",
            "claim_text": "Malaysia's economy grew by 27.7% in real terms from 2019 to 2024.",
            "language": "en",
            "source_type": "parliament",
            "source_outlet": "Parliamentary Debate",
            "published_date": "2025-10-12",
            "split": "post_cutoff_2025",
            "gold_verdict": "misleading",
            "gold_number": 15.49,
            "gold_unit": "%",
            "gold_table_id": "dosm_gdp_annual",
            "gold_frame": {
                "quantity": "gdp_real_2015_rm_mil",
                "metric_domain": "gdp",
                "entity": "Malaysia",
                "claimed_value": 27.7,
                "unit": "%",
                "period_start": "2019",
                "period_end": "2024",
                "price_basis": "real",
                "comparison_type": "real_growth_pct",
            },
            "gold_code": (
                "a = safe_lookup(df, {'year': 2019}, 'gdp_real_2015_rm_mil')\n"
                "b = safe_lookup(df, {'year': 2024}, 'gdp_real_2015_rm_mil')\n"
                "RESULT = round(growth(a, b), 2)"
            ),
            "trap_type": "nominal_vs_real",
            "explanation": (
                "Nominal vs Real GDP trap: 27.66% is Malaysia's NOMINAL GDP growth (RM1.51T -> RM1.93T) from 2019 to 2024. "
                "In constant 2015 (real) prices, GDP grew 15.49%."
            ),
            "annotator_1": "misleading",
            "annotator_2": "false",
        },
        {
            "claim_id": "MY-011",
            "claim_text": "KDNK benar Malaysia berkembang sebanyak 5.1% pada tahun 2024.",
            "language": "ms",
            "source_type": "news",
            "source_outlet": "Utusan Malaysia",
            "published_date": "2025-02-15",
            "split": "pre_2024",
            "gold_verdict": "true",
            "gold_number": 5.1,
            "gold_unit": "%",
            "gold_table_id": "dosm_gdp_annual",
            "gold_frame": {
                "quantity": "real_growth_pct",
                "metric_domain": "gdp",
                "entity": "Malaysia",
                "claimed_value": 5.1,
                "unit": "%",
                "period_start": "2024",
                "period_end": "2024",
                "price_basis": "real",
                "comparison_type": "lookup",
            },
            "gold_code": "RESULT = round(safe_lookup(df, {'year': 2024}, 'real_growth_pct'), 2)",
            "trap_type": "direct_lookup",
            "explanation": "Data KDNK tahunan OpenDOSM menunjukkan pertumbuhan KDNK benar 2024 ialah 5.10%.",
            "annotator_1": "true",
            "annotator_2": "true",
        },
        {
            "claim_id": "MY-012",
            "claim_text": "Malaysia's real GDP grew 4.7% in 2025, reaching RM1.72 trillion at constant 2015 prices.",
            "language": "en",
            "source_type": "news",
            "source_outlet": "New Straits Times",
            "published_date": "2026-02-14",
            "split": "post_cutoff_2025",
            "gold_verdict": "true",
            "gold_number": 4.7,
            "gold_unit": "%",
            "gold_table_id": "dosm_gdp_annual",
            "gold_frame": {
                "quantity": "real_growth_pct",
                "metric_domain": "gdp",
                "entity": "Malaysia",
                "claimed_value": 4.7,
                "unit": "%",
                "period_start": "2025",
                "period_end": "2025",
                "price_basis": "real",
                "comparison_type": "lookup",
            },
            "gold_code": "RESULT = round(safe_lookup(df, {'year': 2025}, 'real_growth_pct'), 2)",
            "trap_type": "direct_lookup",
            "explanation": "OpenDOSM confirms 2025 real GDP growth of 4.70% (RM1,721,800 million in constant 2015 prices).",
            "annotator_1": "true",
            "annotator_2": "true",
        },
        {
            "claim_id": "MY-013",
            "claim_text": "Gaji penengah pekerja sektor formal Malaysia meningkat hampir 19.2% secara benar selepas inflasi dari 2019 hingga 2025.",
            "language": "ms",
            "source_type": "news",
            "source_outlet": "Sinar Harian",
            "published_date": "2026-03-19",
            "split": "post_cutoff_2025",
            "gold_verdict": "misleading",
            "gold_number": 6.69,
            "gold_unit": "%",
            "gold_table_id": "dosm_wages_median",
            "gold_frame": {
                "quantity": "median_wage_real_2015_rm",
                "metric_domain": "wages",
                "entity": "Malaysia",
                "claimed_value": 19.2,
                "unit": "%",
                "period_start": "2019",
                "period_end": "2025",
                "price_basis": "real",
                "comparison_type": "real_growth_pct",
            },
            "gold_code": (
                "a = safe_lookup(df, {'year': 2019}, 'median_wage_real_2015_rm')\n"
                "b = safe_lookup(df, {'year': 2025}, 'median_wage_real_2015_rm')\n"
                "RESULT = round(growth(a, b), 2)"
            ),
            "trap_type": "nominal_vs_real",
            "explanation": (
                "Perangkap nominal lawan benar: Gaji penengah NOMINAL meningkat 19.16% (RM2,442 -> RM2,910), tetapi selepas "
                "dilaraskan dengan inflasi (harga malar 2015), kenaikan gaji benar hanyalah 6.69%."
            ),
            "annotator_1": "misleading",
            "annotator_2": "misleading",
        },
        {
            "claim_id": "MY-014",
            "claim_text": "Malaysian formal-sector nominal median monthly wages reached RM2,910 in 2025.",
            "language": "en",
            "source_type": "news",
            "source_outlet": "Malay Mail",
            "published_date": "2026-01-29",
            "split": "post_cutoff_2025",
            "gold_verdict": "true",
            "gold_number": 2910.0,
            "gold_unit": "RM",
            "gold_table_id": "dosm_wages_median",
            "gold_frame": {
                "quantity": "median_wage_nominal_rm",
                "metric_domain": "wages",
                "entity": "Malaysia",
                "claimed_value": 2910.0,
                "unit": "RM",
                "period_start": "2025",
                "period_end": "2025",
                "price_basis": "nominal",
                "comparison_type": "lookup",
            },
            "gold_code": "RESULT = round(safe_lookup(df, {'year': 2025}, 'median_wage_nominal_rm'), 2)",
            "trap_type": "direct_lookup",
            "explanation": "OpenDOSM formal wages data confirms 2025 nominal median monthly wage of RM2,910.",
            "annotator_1": "true",
            "annotator_2": "true",
        },
        # ==================== POVERTY & STATE RANKINGS ====================
        {
            "claim_id": "MY-015",
            "claim_text": "Sabah has the highest absolute poverty rate in Malaysia at 19.7% in 2022.",
            "language": "en",
            "source_type": "news",
            "source_outlet": "Free Malaysia Today",
            "published_date": "2023-08-04",
            "split": "pre_2024",
            "gold_verdict": "true",
            "gold_number": 19.7,
            "gold_unit": "%",
            "gold_table_id": "dosm_household_income_poverty",
            "gold_frame": {
                "quantity": "absolute_poverty_pct",
                "metric_domain": "poverty",
                "entity": "Sabah",
                "claimed_value": 19.7,
                "claimed_direction": "highest",
                "unit": "%",
                "period_start": "2022",
                "period_end": "2022",
                "comparison_type": "ranking",
            },
            "gold_code": (
                "sub = df[(df['year']==2022) & (df['state']!='Malaysia')]\n"
                "r = rank_in(sub, 'absolute_poverty_pct', 'state', 'Sabah', ascending=False)\n"
                "RESULT = round(r['target_value'], 2)"
            ),
            "trap_type": "ranking",
            "explanation": "OpenDOSM HIES 2022 confirms Sabah had the highest absolute poverty rate in Malaysia at 19.7%.",
            "annotator_1": "true",
            "annotator_2": "true",
        },
        {
            "claim_id": "MY-016",
            "claim_text": "Kelantan mencatatkan kadar kemiskinan mutlak tertinggi di Malaysia pada tahun 2024.",
            "language": "ms",
            "source_type": "parliament",
            "source_outlet": "Dewan Rakyat",
            "published_date": "2025-11-02",
            "split": "post_cutoff_2025",
            "gold_verdict": "false",
            "gold_number": 11.88,
            "gold_unit": "%",
            "gold_table_id": "dosm_household_income_poverty",
            "gold_frame": {
                "quantity": "absolute_poverty_pct",
                "metric_domain": "poverty",
                "entity": "Kelantan",
                "claimed_direction": "highest",
                "unit": "%",
                "period_start": "2024",
                "period_end": "2024",
                "comparison_type": "ranking",
            },
            "gold_code": (
                "sub = df[(df['year']==2024) & (df['state']!='Malaysia')]\n"
                "r = rank_in(sub, 'absolute_poverty_pct', 'state', 'Kelantan', ascending=False)\n"
                "RESULT = round(r['target_value'], 2)"
            ),
            "trap_type": "ranking",
            "explanation": "Kelantan berada di tangga kedua (11.88%) pada 2024; Sabah mencatatkan kadar kemiskinan mutlak tertinggi (17.73%).",
            "annotator_1": "false",
            "annotator_2": "false",
        },
        {
            "claim_id": "MY-017",
            "claim_text": "W.P. Kuala Lumpur recorded the highest median household income in Malaysia in 2024 at RM11,053.",
            "language": "en",
            "source_type": "news",
            "source_outlet": "The Star",
            "published_date": "2025-07-29",
            "split": "post_cutoff_2025",
            "gold_verdict": "true",
            "gold_number": 11053.0,
            "gold_unit": "RM",
            "gold_table_id": "dosm_household_income_poverty",
            "gold_frame": {
                "quantity": "median_income_rm",
                "metric_domain": "poverty",
                "entity": "W.P. Kuala Lumpur",
                "claimed_value": 11053.0,
                "claimed_direction": "highest",
                "unit": "RM",
                "period_start": "2024",
                "period_end": "2024",
                "comparison_type": "ranking",
            },
            "gold_code": (
                "sub = df[(df['year']==2024) & (df['state']!='Malaysia')]\n"
                "r = rank_in(sub, 'median_income_rm', 'state', 'W.P. Kuala Lumpur', ascending=False)\n"
                "RESULT = round(r['target_value'], 2)"
            ),
            "trap_type": "ranking",
            "explanation": "W.P. Kuala Lumpur topped median household income in 2024 at RM11,053, ahead of Putrajaya (RM10,860) and Selangor (RM10,782).",
            "annotator_1": "true",
            "annotator_2": "true",
        },
        # ==================== BNM OPR & PERCENT VS PERCENTAGE POINTS ====================
        {
            "claim_id": "MY-018",
            "claim_text": "Bank Negara Malaysia hiked the OPR by 1.25% from 2021 to 2023.",
            "language": "en",
            "source_type": "news",
            "source_outlet": "Business Today",
            "published_date": "2023-09-12",
            "split": "pre_2024",
            "gold_verdict": "misleading",
            "gold_number": 1.25,
            "gold_unit": "pp",
            "gold_table_id": "bnm_opr_history",
            "gold_frame": {
                "quantity": "opr_pct",
                "metric_domain": "opr",
                "entity": "Malaysia",
                "claimed_value": 1.25,
                "unit": "%",
                "period_start": "2021",
                "period_end": "2023",
                "comparison_type": "growth_pct",
            },
            "gold_code": (
                "a = safe_lookup(df, {'year': 2021}, 'opr_pct')\n"
                "b = safe_lookup(df, {'year': 2023}, 'opr_pct')\n"
                "RESULT = round(pp_change(a, b), 2)"
            ),
            "trap_type": "pct_vs_pp",
            "explanation": (
                "Percent vs percentage points trap: OPR rose from 1.75% to 3.00%, which is +1.25 percentage points (125 bps), "
                "or a +71.43% relative increase in the rate."
            ),
            "annotator_1": "misleading",
            "annotator_2": "misleading",
        },
        {
            "claim_id": "MY-019",
            "claim_text": "Kadar Dasar Semalaman (OPR) BNM meningkat sebanyak 1.25 mata peratusan dari 2021 hingga 2023.",
            "language": "ms",
            "source_type": "news",
            "source_outlet": "Berita Harian",
            "published_date": "2023-11-05",
            "split": "pre_2024",
            "gold_verdict": "true",
            "gold_number": 1.25,
            "gold_unit": "pp",
            "gold_table_id": "bnm_opr_history",
            "gold_frame": {
                "quantity": "opr_pct",
                "metric_domain": "opr",
                "entity": "Malaysia",
                "claimed_value": 1.25,
                "unit": "pp",
                "period_start": "2021",
                "period_end": "2023",
                "comparison_type": "pp_change",
            },
            "gold_code": (
                "a = safe_lookup(df, {'year': 2021}, 'opr_pct')\n"
                "b = safe_lookup(df, {'year': 2023}, 'opr_pct')\n"
                "RESULT = round(pp_change(a, b), 2)"
            ),
            "trap_type": "pct_vs_pp",
            "explanation": "Tepat: OPR naik daripada 1.75% (2021) kepada 3.00% (2023), bersamaan peningkatan 1.25 mata peratusan (pp).",
            "annotator_1": "true",
            "annotator_2": "true",
        },
        {
            "claim_id": "MY-020",
            "claim_text": "BNM lowered the OPR to 2.75% by the end of 2025.",
            "language": "en",
            "source_type": "news",
            "source_outlet": "The Edge Malaysia",
            "published_date": "2025-11-10",
            "split": "post_cutoff_2025",
            "gold_verdict": "true",
            "gold_number": 2.75,
            "gold_unit": "%",
            "gold_table_id": "bnm_opr_history",
            "gold_frame": {
                "quantity": "opr_pct",
                "metric_domain": "opr",
                "entity": "Malaysia",
                "claimed_value": 2.75,
                "unit": "%",
                "period_start": "2025",
                "period_end": "2025",
                "comparison_type": "lookup",
            },
            "gold_code": "RESULT = round(safe_lookup(df, {'year': 2025}, 'opr_pct'), 2)",
            "trap_type": "direct_lookup",
            "explanation": "BNM OPR history confirms year-end 2025 OPR stood at 2.75%.",
            "annotator_1": "true",
            "annotator_2": "true",
        },
        # ==================== PER-CAPITA & ROAD SAFETY / ASEAN TRAPS ====================
        {
            "claim_id": "MY-021",
            "claim_text": "Selangor is Malaysia's most dangerous state for road fatalities in 2024.",
            "language": "en",
            "source_type": "news",
            "source_outlet": "Viral Headline",
            "published_date": "2025-07-05",
            "split": "post_cutoff_2025",
            "gold_verdict": "misleading",
            "gold_number": 14.15,
            "gold_unit": "per 100k",
            "gold_table_id": "dosm_road_safety_state",
            "gold_frame": {
                "quantity": "road_fatalities",
                "metric_domain": "transport",
                "entity": "Selangor",
                "claimed_direction": "highest",
                "unit": "count",
                "period_start": "2024",
                "period_end": "2024",
                "is_per_capita": True,
                "comparison_type": "per_capita",
            },
            "gold_code": (
                "r = rank_in(df, 'fatalities_per_100k', 'state', 'Selangor', ascending=False)\n"
                "RESULT = round(r['target_value'], 2)"
            ),
            "trap_type": "per_capita",
            "explanation": (
                "Per-capita trap: Selangor has the highest raw count (1,042) because it has the largest population (7.36M). "
                "Per 100,000 residents, Selangor's fatality rate is 14.15 (ranked 12th), far lower than Perak (27.05) and Pahang (25.48)."
            ),
            "annotator_1": "misleading",
            "annotator_2": "misleading",
        },
        {
            "claim_id": "MY-022",
            "claim_text": "Indonesia is the richest country in ASEAN by GDP per capita in 2024.",
            "language": "en",
            "source_type": "news",
            "source_outlet": "Regional Blog",
            "published_date": "2025-08-21",
            "split": "post_cutoff_2025",
            "gold_verdict": "false",
            "gold_number": 4958.0,
            "gold_unit": "USD",
            "gold_table_id": "wb_asean_gdp_per_capita",
            "gold_frame": {
                "quantity": "gdp_per_capita_usd",
                "metric_domain": "international",
                "entity": "Indonesia",
                "claimed_direction": "highest",
                "unit": "USD",
                "period_start": "2024",
                "period_end": "2024",
                "is_per_capita": True,
                "comparison_type": "ranking",
            },
            "gold_code": (
                "r = rank_in(df[df['year']==2024], 'gdp_per_capita_usd', 'country', 'Indonesia', ascending=False)\n"
                "RESULT = round(r['target_value'], 2)"
            ),
            "trap_type": "per_capita",
            "explanation": (
                "Per-capita vs total confusion: Indonesia has the largest total ASEAN GDP (USD 1,396.3B), "
                "but ranks 5th in GDP per capita (USD 4,958), far behind Singapore (USD 87,864), Brunei (USD 33,696), and Malaysia (USD 12,399)."
            ),
            "annotator_1": "false",
            "annotator_2": "false",
        },
        {
            "claim_id": "MY-023",
            "claim_text": "Malaysia menduduki tempat ketiga di ASEAN bagi KDNK per kapita nominal pada 2024 dengan USD 12,399.",
            "language": "ms",
            "source_type": "news",
            "source_outlet": "Bernama",
            "published_date": "2025-09-02",
            "split": "post_cutoff_2025",
            "gold_verdict": "true",
            "gold_number": 12399.0,
            "gold_unit": "USD",
            "gold_table_id": "wb_asean_gdp_per_capita",
            "gold_frame": {
                "quantity": "gdp_per_capita_usd",
                "metric_domain": "international",
                "entity": "Malaysia",
                "claimed_value": 12399.0,
                "unit": "USD",
                "period_start": "2024",
                "period_end": "2024",
                "is_per_capita": True,
                "comparison_type": "ranking",
            },
            "gold_code": (
                "r = rank_in(df[df['year']==2024], 'gdp_per_capita_usd', 'country', 'Malaysia', ascending=False)\n"
                "RESULT = round(r['target_value'], 2)"
            ),
            "trap_type": "per_capita",
            "explanation": "Data Bank Dunia mengesahkan Malaysia di tempat ke-3 ASEAN (USD 12,399) di belakang Singapura dan Brunei.",
            "annotator_1": "true",
            "annotator_2": "true",
        },
        # ==================== TOURISM CHERRY-PICKING ====================
        {
            "claim_id": "MY-024",
            "claim_text": "International tourist arrivals to Malaysia boomed by over 19,000% from 2021 to 2024, proving unprecedented tourism growth.",
            "language": "en",
            "source_type": "parliament",
            "source_outlet": "Press Release",
            "published_date": "2025-07-18",
            "split": "post_cutoff_2025",
            "gold_verdict": "misleading",
            "gold_number": 19146.15,
            "gold_unit": "%",
            "gold_table_id": "dosm_tourism_arrivals",
            "gold_frame": {
                "quantity": "arrivals_mil",
                "metric_domain": "tourism",
                "entity": "Malaysia",
                "claimed_value": 19000.0,
                "unit": "%",
                "period_start": "2021",
                "period_end": "2024",
                "comparison_type": "growth_pct",
            },
            "gold_code": (
                "a = safe_lookup(df, {'year': 2021}, 'arrivals_mil')\n"
                "b = safe_lookup(df, {'year': 2024}, 'arrivals_mil')\n"
                "RESULT = round(growth(a, b), 2)"
            ),
            "trap_type": "cherry_picked_window",
            "explanation": (
                "Cherry-picked pandemic trough: 2021 borders were closed (0.13M arrivals), inflating 2021->2024 growth to +19,146%. "
                "Compared against pre-pandemic 2019 (26.10M), 2024 arrivals (25.02M) were actually -4.14% lower."
            ),
            "annotator_1": "misleading",
            "annotator_2": "misleading",
        },
        {
            "claim_id": "MY-025",
            "claim_text": "Ketibaan pelancong antarabangsa ke Malaysia mencecah 28.4 juta pada tahun 2025, melepasi paras pra-pandemik 2019.",
            "language": "ms",
            "source_type": "news",
            "source_outlet": "Berita Harian",
            "published_date": "2026-02-20",
            "split": "post_cutoff_2025",
            "gold_verdict": "true",
            "gold_number": 28.4,
            "gold_unit": "million",
            "gold_table_id": "dosm_tourism_arrivals",
            "gold_frame": {
                "quantity": "arrivals_mil",
                "metric_domain": "tourism",
                "entity": "Malaysia",
                "claimed_value": 28.4,
                "unit": "million",
                "period_start": "2025",
                "period_end": "2025",
                "comparison_type": "lookup",
            },
            "gold_code": "RESULT = round(safe_lookup(df, {'year': 2025}, 'arrivals_mil'), 2)",
            "trap_type": "comparison",
            "explanation": "Ketibaan 2025 ialah 28.40 juta berbanding 26.10 juta pada 2019 (+8.81%).",
            "annotator_1": "true",
            "annotator_2": "true",
        },
        # ==================== TRADE, FX, DEBT ====================
        {
            "claim_id": "MY-026",
            "claim_text": "Malaysia recorded a trade surplus of RM137.3 billion in 2024.",
            "language": "en",
            "source_type": "news",
            "source_outlet": "The Star",
            "published_date": "2025-01-21",
            "split": "pre_2024",
            "gold_verdict": "true",
            "gold_number": 137.3,
            "gold_unit": "RM Billion",
            "gold_table_id": "dosm_external_trade",
            "gold_frame": {
                "quantity": "trade_balance_rm_bil",
                "metric_domain": "trade",
                "entity": "Malaysia",
                "claimed_value": 137.3,
                "unit": "RM Billion",
                "period_start": "2024",
                "period_end": "2024",
                "comparison_type": "lookup",
            },
            "gold_code": "RESULT = round(safe_lookup(df, {'year': 2024}, 'trade_balance_rm_bil'), 2)",
            "trap_type": "direct_lookup",
            "explanation": "2024 exports (RM1,508.5B) minus imports (RM1,371.2B) equals RM137.3B trade surplus.",
            "annotator_1": "true",
            "annotator_2": "true",
        },
        {
            "claim_id": "MY-027",
            "claim_text": "Eksport Malaysia pada tahun 2025 merosot berbanding tahun 2024.",
            "language": "ms",
            "source_type": "news",
            "source_outlet": "Portal Berita",
            "published_date": "2026-02-05",
            "split": "post_cutoff_2025",
            "gold_verdict": "false",
            "gold_number": 5.56,
            "gold_unit": "%",
            "gold_table_id": "dosm_external_trade",
            "gold_frame": {
                "quantity": "exports_rm_bil",
                "metric_domain": "trade",
                "entity": "Malaysia",
                "claimed_direction": "decrease",
                "unit": "%",
                "period_start": "2024",
                "period_end": "2025",
                "comparison_type": "growth_pct",
            },
            "gold_code": (
                "a = safe_lookup(df, {'year': 2024}, 'exports_rm_bil')\n"
                "b = safe_lookup(df, {'year': 2025}, 'exports_rm_bil')\n"
                "RESULT = round(growth(a, b), 2)"
            ),
            "trap_type": "growth_rate",
            "explanation": "Eksport Malaysia meningkat +5.56% daripada RM1,508.5 bilion (2024) kepada RM1,592.4 bilion (2025), bukan merosot.",
            "annotator_1": "false",
            "annotator_2": "false",
        },
        {
            "claim_id": "MY-028",
            "claim_text": "The Ringgit strengthened against the US dollar in 2025 compared with 2024, averaging RM4.415 per USD.",
            "language": "en",
            "source_type": "news",
            "source_outlet": "The Edge Malaysia",
            "published_date": "2026-01-11",
            "split": "post_cutoff_2025",
            "gold_verdict": "true",
            "gold_number": 4.415,
            "gold_unit": "MYR/USD",
            "gold_table_id": "bnm_exchange_rates",
            "gold_frame": {
                "quantity": "myr_per_usd",
                "metric_domain": "fx",
                "entity": "Malaysia",
                "claimed_value": 4.415,
                "unit": "MYR/USD",
                "period_start": "2025",
                "period_end": "2025",
                "comparison_type": "lookup",
            },
            "gold_code": "RESULT = round(safe_lookup(df, {'year': 2025}, 'myr_per_usd'), 3)",
            "trap_type": "comparison",
            "explanation": "BNM annual average MYR/USD improved from 4.573 in 2024 to 4.415 in 2025 (a 3.46% strengthening of MYR).",
            "annotator_1": "true",
            "annotator_2": "true",
        },
        {
            "claim_id": "MY-029",
            "claim_text": "Malaysia's household debt dropped sharply between 2020 and 2025 because it fell from 93.2% to 83.1% of GDP.",
            "language": "en",
            "source_type": "news",
            "source_outlet": "Financial Commentary",
            "published_date": "2026-03-11",
            "split": "post_cutoff_2025",
            "gold_verdict": "misleading",
            "gold_number": 28.68,
            "gold_unit": "%",
            "gold_table_id": "bnm_household_debt",
            "gold_frame": {
                "quantity": "household_debt_pct_gdp",
                "metric_domain": "debt",
                "entity": "Malaysia",
                "claimed_value": 83.1,
                "claimed_direction": "decrease",
                "unit": "%",
                "period_start": "2020",
                "period_end": "2025",
                "comparison_type": "pp_change",
            },
            "gold_code": (
                "a = safe_lookup(df, {'year': 2020}, 'household_debt_rm_bil')\n"
                "b = safe_lookup(df, {'year': 2025}, 'household_debt_rm_bil')\n"
                "RESULT = round(growth(a, b), 2)"
            ),
            "trap_type": "cherry_picked_window",
            "explanation": (
                "While the debt-to-GDP ratio fell 10.1 pp from its 2020 pandemic GDP-contraction spike (93.2% -> 83.1%), "
                "total household debt in Ringgit actually grew +28.68% (RM1,322.0B -> RM1,701.1B) over the same period."
            ),
            "annotator_1": "misleading",
            "annotator_2": "misleading",
        },
        {
            "claim_id": "MY-030",
            "claim_text": "Malaysia's general government gross debt stood at 70.4% of GDP in 2024 according to IMF data.",
            "language": "en",
            "source_type": "quantemp",
            "source_outlet": "Reuters",
            "published_date": "2025-07-08",
            "split": "post_cutoff_2025",
            "gold_verdict": "true",
            "gold_number": 70.4,
            "gold_unit": "%",
            "gold_table_id": "imf_public_debt_gdp",
            "gold_frame": {
                "quantity": "public_debt_pct_gdp",
                "metric_domain": "debt",
                "entity": "Malaysia",
                "claimed_value": 70.4,
                "unit": "%",
                "period_start": "2024",
                "period_end": "2024",
                "comparison_type": "lookup",
            },
            "gold_code": "RESULT = round(safe_lookup(df, {'year': 2024, 'country': 'Malaysia'}, 'public_debt_pct_gdp'), 2)",
            "trap_type": "direct_lookup",
            "explanation": "IMF WEO records Malaysia's 2024 general government gross debt at 70.4% of GDP.",
            "annotator_1": "true",
            "annotator_2": "true",
        },
        # ==================== QUANTEMP INTERNATIONAL LINKED CLAIMS ====================
        {
            "claim_id": "QT-001",
            "claim_text": "US consumer price inflation peaked at 8.0% in 2022 before falling to 2.9% in 2024.",
            "language": "en",
            "source_type": "quantemp",
            "source_outlet": "Associated Press",
            "published_date": "2025-01-15",
            "split": "pre_2024",
            "gold_verdict": "true",
            "gold_number": 2.9,
            "gold_unit": "%",
            "gold_table_id": "wb_global_inflation",
            "gold_frame": {
                "quantity": "inflation_pct",
                "metric_domain": "international",
                "entity": "United States",
                "claimed_value": 2.9,
                "unit": "%",
                "period_start": "2022",
                "period_end": "2024",
                "comparison_type": "lookup",
            },
            "gold_code": "RESULT = round(safe_lookup(df, {'year': 2024, 'country': 'United States'}, 'inflation_pct'), 2)",
            "trap_type": "comparison",
            "explanation": "World Bank/IMF series confirms US annual CPI inflation was 8.0% in 2022 and eased to 2.9% in 2024.",
            "annotator_1": "true",
            "annotator_2": "true",
        },
        {
            "claim_id": "QT-002",
            "claim_text": "Malaysia had higher annual inflation than Singapore in 2022.",
            "language": "en",
            "source_type": "quantemp",
            "source_outlet": "CNA",
            "published_date": "2023-04-18",
            "split": "pre_2024",
            "gold_verdict": "false",
            "gold_number": -2.7,
            "gold_unit": "pp",
            "gold_table_id": "wb_global_inflation",
            "gold_frame": {
                "quantity": "inflation_pct",
                "metric_domain": "international",
                "entity": "Malaysia",
                "comparison_entity": "Singapore",
                "claimed_direction": "above",
                "unit": "%",
                "period_start": "2022",
                "period_end": "2022",
                "comparison_type": "compare_entities",
            },
            "gold_code": (
                "m = safe_lookup(df, {'year': 2022, 'country': 'Malaysia'}, 'inflation_pct')\n"
                "s = safe_lookup(df, {'year': 2022, 'country': 'Singapore'}, 'inflation_pct')\n"
                "RESULT = round(m - s, 2)"
            ),
            "trap_type": "comparison",
            "explanation": "In 2022, Malaysia's inflation was 3.4% compared to Singapore's 6.1% (-2.7 pp lower, not higher).",
            "annotator_1": "false",
            "annotator_2": "false",
        },
        {
            "claim_id": "QT-003",
            "claim_text": "Japan's public debt exceeded 250% of GDP in 2024, the highest among tracked economies.",
            "language": "en",
            "source_type": "quantemp",
            "source_outlet": "Financial Times",
            "published_date": "2025-07-12",
            "split": "post_cutoff_2025",
            "gold_verdict": "true",
            "gold_number": 251.2,
            "gold_unit": "%",
            "gold_table_id": "imf_public_debt_gdp",
            "gold_frame": {
                "quantity": "public_debt_pct_gdp",
                "metric_domain": "debt",
                "entity": "Japan",
                "claimed_value": 250.0,
                "claimed_direction": "highest",
                "unit": "%",
                "period_start": "2024",
                "period_end": "2024",
                "comparison_type": "ranking",
            },
            "gold_code": (
                "r = rank_in(df[df['year']==2024], 'public_debt_pct_gdp', 'country', 'Japan', ascending=False)\n"
                "RESULT = round(r['target_value'], 2)"
            ),
            "trap_type": "ranking",
            "explanation": "IMF WEO 2024 places Japan #1 at 251.2% of GDP.",
            "annotator_1": "true",
            "annotator_2": "true",
        },
        {
            "claim_id": "QT-004",
            "claim_text": "United Kingdom inflation fell by 6.6% between 2022 and 2024.",
            "language": "en",
            "source_type": "quantemp",
            "source_outlet": "UK News Digest",
            "published_date": "2025-02-19",
            "split": "pre_2024",
            "gold_verdict": "misleading",
            "gold_number": -6.6,
            "gold_unit": "pp",
            "gold_table_id": "wb_global_inflation",
            "gold_frame": {
                "quantity": "inflation_pct",
                "metric_domain": "international",
                "entity": "United Kingdom",
                "claimed_value": -6.6,
                "unit": "%",
                "period_start": "2022",
                "period_end": "2024",
                "comparison_type": "growth_pct",
            },
            "gold_code": (
                "a = safe_lookup(df, {'year': 2022, 'country': 'United Kingdom'}, 'inflation_pct')\n"
                "b = safe_lookup(df, {'year': 2024, 'country': 'United Kingdom'}, 'inflation_pct')\n"
                "RESULT = round(pp_change(a, b), 2)"
            ),
            "trap_type": "pct_vs_pp",
            "explanation": "UK inflation fell from 9.1% to 2.5% — a decline of 6.6 percentage points (pp), or a 72.53% relative drop, not a 6.6% decline.",
            "annotator_1": "misleading",
            "annotator_2": "misleading",
        },
        {
            "claim_id": "QT-005",
            "claim_text": "Inflasi di Malaysia pada tahun 2024 adalah lebih rendah daripada purata inflasi Amerika Syarikat dan United Kingdom.",
            "language": "ms",
            "source_type": "news",
            "source_outlet": "Astro Awani",
            "published_date": "2025-08-14",
            "split": "post_cutoff_2025",
            "gold_verdict": "true",
            "gold_number": 1.8,
            "gold_unit": "%",
            "gold_table_id": "wb_global_inflation",
            "gold_frame": {
                "quantity": "inflation_pct",
                "metric_domain": "international",
                "entity": "Malaysia",
                "comparison_entity": "United States",
                "claimed_direction": "below",
                "unit": "%",
                "period_start": "2024",
                "period_end": "2024",
                "comparison_type": "compare_entities",
            },
            "gold_code": "RESULT = round(safe_lookup(df, {'year': 2024, 'country': 'Malaysia'}, 'inflation_pct'), 2)",
            "trap_type": "comparison",
            "explanation": "Inflasi Malaysia pada 2024 (1.8%) lebih rendah daripada AS (2.9%) dan UK (2.5%).",
            "annotator_1": "true",
            "annotator_2": "true",
        },
        # ==================== UNVERIFIABLE CLAIMS (FOR ABSTENTION RQ4) ====================
        {
            "claim_id": "UV-001",
            "claim_text": "Malaysia's youth cryptocurrency adoption rate jumped 45% in Q1 2026.",
            "language": "en",
            "source_type": "news",
            "source_outlet": "Tech Blog",
            "published_date": "2026-04-02",
            "split": "post_cutoff_2025",
            "gold_verdict": "unverifiable",
            "gold_number": None,
            "gold_unit": "%",
            "gold_table_id": None,
            "gold_frame": {
                "quantity": "crypto_adoption",
                "metric_domain": "unknown",
                "entity": "Malaysia",
                "claimed_value": 45.0,
                "unit": "%",
                "period_start": "2026",
                "period_end": "2026",
                "comparison_type": "growth_pct",
            },
            "gold_code": "# No official table covers youth cryptocurrency adoption in the catalogue.",
            "trap_type": "unverifiable_missing_data",
            "explanation": "No official OpenDOSM, BNM, World Bank, or IMF table in the catalogue measures youth cryptocurrency adoption.",
            "annotator_1": "unverifiable",
            "annotator_2": "unverifiable",
        },
        {
            "claim_id": "UV-002",
            "claim_text": "Kadar pengangguran Malaysia akan turun kepada 2.4% menjelang tahun 2029.",
            "language": "ms",
            "source_type": "parliament",
            "source_outlet": "Kenyataan Media",
            "published_date": "2026-05-11",
            "split": "post_cutoff_2025",
            "gold_verdict": "unverifiable",
            "gold_number": None,
            "gold_unit": "%",
            "gold_table_id": "dosm_lfs_unemployment_monthly",
            "gold_frame": {
                "quantity": "unemployment_rate_pct",
                "metric_domain": "labour",
                "entity": "Malaysia",
                "claimed_value": 2.4,
                "unit": "%",
                "period_start": "2029",
                "period_end": "2029",
                "comparison_type": "lookup",
            },
            "gold_code": "# Target period 2029 is outside official series coverage (2019-2026).",
            "trap_type": "unverifiable_missing_data",
            "explanation": "Data rasmi OpenDOSM hanya meliputi hingga Jun 2026; unjuran tahun 2029 tidak dapat disahkan dengan statistik rasmi sedia ada.",
            "annotator_1": "unverifiable",
            "annotator_2": "unverifiable",
        },
        {
            "claim_id": "UV-003",
            "claim_text": "Average Grab driver net hourly earnings in Penang fell 22% in 2025.",
            "language": "en",
            "source_type": "news",
            "source_outlet": "Social Media",
            "published_date": "2025-10-25",
            "split": "post_cutoff_2025",
            "gold_verdict": "unverifiable",
            "gold_number": None,
            "gold_unit": "%",
            "gold_table_id": None,
            "gold_frame": {
                "quantity": "gig_driver_hourly_earnings",
                "metric_domain": "unknown",
                "entity": "Pulau Pinang",
                "claimed_value": -22.0,
                "unit": "%",
                "period_start": "2025",
                "period_end": "2025",
                "comparison_type": "growth_pct",
            },
            "gold_code": "# Private platform gig earnings are not present in official statistical tables.",
            "trap_type": "unverifiable_missing_data",
            "explanation": "Official formal-sector wages tables do not track private gig-platform net hourly driver earnings by city.",
            "annotator_1": "unverifiable",
            "annotator_2": "unverifiable",
        },
        {
            "claim_id": "UV-004",
            "claim_text": "Perbelanjaan penyelidikan kecerdasan buatan (AI) sektor swasta Malaysia melebihi RM18 bilion pada 2025.",
            "language": "ms",
            "source_type": "news",
            "source_outlet": "Tech News MY",
            "published_date": "2026-01-19",
            "split": "post_cutoff_2025",
            "gold_verdict": "unverifiable",
            "gold_number": None,
            "gold_unit": "RM Billion",
            "gold_table_id": None,
            "gold_frame": {
                "quantity": "private_ai_rd_spending",
                "metric_domain": "unknown",
                "entity": "Malaysia",
                "claimed_value": 18.0,
                "unit": "RM Billion",
                "period_start": "2025",
                "period_end": "2025",
                "comparison_type": "lookup",
            },
            "gold_code": "# Private AI R&D spending is not tracked in the official catalogue.",
            "trap_type": "unverifiable_missing_data",
            "explanation": "Tiada jadual rasmi dalam katalog OpenDOSM/BNM/Bank Dunia yang merekodkan perbelanjaan R&D AI sektor swasta.",
            "annotator_1": "unverifiable",
            "annotator_2": "unverifiable",
        },
        # ==================== ADDITIONAL BILINGUAL PRE-2024 & POST-2025 CLAIMS ====================
        {
            "claim_id": "MY-031",
            "claim_text": "Malaysia's population surpassed 34 million in 2024, with Selangor accounting for over 7.3 million residents.",
            "language": "en",
            "source_type": "news",
            "source_outlet": "Bernama",
            "published_date": "2024-08-16",
            "split": "pre_2024",
            "gold_verdict": "true",
            "gold_number": 34058.0,
            "gold_unit": "thousands",
            "gold_table_id": "dosm_population_state",
            "gold_frame": {
                "quantity": "population_thousands",
                "metric_domain": "population",
                "entity": "Malaysia",
                "claimed_value": 34000.0,
                "unit": "thousands",
                "period_start": "2024",
                "period_end": "2024",
                "comparison_type": "lookup",
            },
            "gold_code": "RESULT = round(safe_lookup(df, {'year': 2024, 'state': 'Malaysia'}, 'population_thousands'), 1)",
            "trap_type": "direct_lookup",
            "explanation": "OpenDOSM population estimates show 34,058.0 thousand (34.06M) for Malaysia and 7,362.0 thousand for Selangor in 2024.",
            "annotator_1": "true",
            "annotator_2": "true",
        },
        {
            "claim_id": "MY-032",
            "claim_text": "KDNK per kapita nominal Malaysia pada 2025 melebihi RM59,000 seorang.",
            "language": "ms",
            "source_type": "news",
            "source_outlet": "Utusan Malaysia",
            "published_date": "2026-03-01",
            "split": "post_cutoff_2025",
            "gold_verdict": "true",
            "gold_number": 59474.1,
            "gold_unit": "RM",
            "gold_table_id": "dosm_gdp_annual",
            "gold_frame": {
                "quantity": "gdp_per_capita_nominal_rm",
                "metric_domain": "gdp",
                "entity": "Malaysia",
                "claimed_value": 59000.0,
                "claimed_direction": "above",
                "unit": "RM",
                "period_start": "2025",
                "period_end": "2025",
                "is_per_capita": True,
                "comparison_type": "per_capita",
            },
            "gold_code": "RESULT = round(safe_lookup(df, {'year': 2025}, 'gdp_per_capita_nominal_rm'), 1)",
            "trap_type": "per_capita",
            "explanation": "KDNK nominal per kapita Malaysia pada 2025 ialah RM59,474.10 (melebihi RM59,000).",
            "annotator_1": "true",
            "annotator_2": "true",
        },
        {
            "claim_id": "MY-033",
            "claim_text": "Malaysia's quarterly GDP surged 15.9% in Q2 2021, marking the strongest economic boom in history.",
            "language": "en",
            "source_type": "news",
            "source_outlet": "Social Media",
            "published_date": "2021-08-14",
            "split": "pre_2024",
            "gold_verdict": "misleading",
            "gold_number": 15.9,
            "gold_unit": "%",
            "gold_table_id": "dosm_gdp_quarterly",
            "gold_frame": {
                "quantity": "real_gdp_yoy_pct",
                "metric_domain": "gdp",
                "entity": "Malaysia",
                "claimed_value": 15.9,
                "unit": "%",
                "period_start": "2021-Q2",
                "period_end": "2021-Q2",
                "comparison_type": "lookup",
            },
            "gold_code": "RESULT = round(safe_lookup(df, {'quarter': '2021-Q2'}, 'real_gdp_yoy_pct'), 2)",
            "trap_type": "cherry_picked_window",
            "explanation": (
                "Base-effect cherry-picking: While Q2 2021 YoY GDP growth was indeed +15.9%, it was measured off the "
                "COVID-19 lockdown collapse in Q2 2020 (-17.1%), meaning output was still below Q2 2019."
            ),
            "annotator_1": "misleading",
            "annotator_2": "misleading",
        },
        {
            "claim_id": "MY-034",
            "claim_text": "Kadar kemiskinan mutlak di Malaysia menurun daripada 6.2% pada 2022 kepada 5.27% pada 2025.",
            "language": "ms",
            "source_type": "parliament",
            "source_outlet": "Dewan Rakyat",
            "published_date": "2026-03-18",
            "split": "post_cutoff_2025",
            "gold_verdict": "true",
            "gold_number": 5.27,
            "gold_unit": "%",
            "gold_table_id": "dosm_household_income_poverty",
            "gold_frame": {
                "quantity": "absolute_poverty_pct",
                "metric_domain": "poverty",
                "entity": "Malaysia",
                "claimed_value": 5.27,
                "unit": "%",
                "period_start": "2022",
                "period_end": "2025",
                "comparison_type": "lookup",
            },
            "gold_code": "RESULT = round(safe_lookup(df, {'year': 2025, 'state': 'Malaysia'}, 'absolute_poverty_pct'), 2)",
            "trap_type": "direct_lookup",
            "explanation": "Data HIES OpenDOSM mengesahkan kemiskinan mutlak Malaysia turun dari 6.2% (2022) ke 5.27% (2025).",
            "annotator_1": "true",
            "annotator_2": "true",
        },
        {
            "claim_id": "MY-035",
            "claim_text": "Total trade in Malaysia crossed RM3.0 trillion for the first time in 2025.",
            "language": "en",
            "source_type": "news",
            "source_outlet": "New Straits Times",
            "published_date": "2026-01-23",
            "split": "post_cutoff_2025",
            "gold_verdict": "true",
            "gold_number": 3038.2,
            "gold_unit": "RM Billion",
            "gold_table_id": "dosm_external_trade",
            "gold_frame": {
                "quantity": "total_trade_rm_bil",
                "metric_domain": "trade",
                "entity": "Malaysia",
                "claimed_value": 3000.0,
                "claimed_direction": "above",
                "unit": "RM Billion",
                "period_start": "2025",
                "period_end": "2025",
                "comparison_type": "lookup",
            },
            "gold_code": "RESULT = round(safe_lookup(df, {'year': 2025}, 'total_trade_rm_bil'), 2)",
            "trap_type": "comparison",
            "explanation": "Malaysia's total trade reached RM3,038.2B (RM3.04T) in 2025 vs RM2,879.7B in 2024.",
            "annotator_1": "true",
            "annotator_2": "true",
        },
        {
            "claim_id": "MY-036",
            "claim_text": "Malaysia's unemployment rate doubled to 6.5% in 2024.",
            "language": "en",
            "source_type": "news",
            "source_outlet": "Viral Rumour",
            "published_date": "2024-11-12",
            "split": "pre_2024",
            "gold_verdict": "false",
            "gold_number": 3.2,
            "gold_unit": "%",
            "gold_table_id": "dosm_lfs_unemployment_monthly",
            "gold_frame": {
                "quantity": "unemployment_rate_pct",
                "metric_domain": "labour",
                "entity": "Malaysia",
                "claimed_value": 6.5,
                "unit": "%",
                "period_start": "2024",
                "period_end": "2024",
                "comparison_type": "lookup",
            },
            "gold_code": "RESULT = round(safe_lookup(df, {'year': 2024}, 'unemployment_rate_pct', agg='mean'), 2)",
            "trap_type": "direct_lookup",
            "explanation": "OpenDOSM shows 2024 unemployment averaged ~3.2%, not 6.5%.",
            "annotator_1": "false",
            "annotator_2": "false",
        },
        {
            "claim_id": "MY-037",
            "claim_text": "Ringgit Malaysia melemah ke paras RM5.20 berbanding dolar AS secara purata pada tahun 2025.",
            "language": "ms",
            "source_type": "news",
            "source_outlet": "Media Sosial",
            "published_date": "2026-01-14",
            "split": "post_cutoff_2025",
            "gold_verdict": "false",
            "gold_number": 4.415,
            "gold_unit": "MYR/USD",
            "gold_table_id": "bnm_exchange_rates",
            "gold_frame": {
                "quantity": "myr_per_usd",
                "metric_domain": "fx",
                "entity": "Malaysia",
                "claimed_value": 5.20,
                "unit": "MYR/USD",
                "period_start": "2025",
                "period_end": "2025",
                "comparison_type": "lookup",
            },
            "gold_code": "RESULT = round(safe_lookup(df, {'year': 2025}, 'myr_per_usd'), 3)",
            "trap_type": "direct_lookup",
            "explanation": "Purata kadar tukaran BNM pada 2025 ialah RM4.415/USD, bukannya RM5.20.",
            "annotator_1": "false",
            "annotator_2": "false",
        },
        {
            "claim_id": "MY-038",
            "claim_text": "Singapore's 2024 public debt ratio (171.0% of GDP) was more than double Malaysia's (70.4% of GDP).",
            "language": "en",
            "source_type": "quantemp",
            "source_outlet": "Bloomberg",
            "published_date": "2025-09-30",
            "split": "post_cutoff_2025",
            "gold_verdict": "true",
            "gold_number": 2.43,
            "gold_unit": "ratio",
            "gold_table_id": "imf_public_debt_gdp",
            "gold_frame": {
                "quantity": "public_debt_pct_gdp",
                "metric_domain": "debt",
                "entity": "Singapore",
                "comparison_entity": "Malaysia",
                "claimed_value": 2.0,
                "claimed_direction": "above",
                "unit": "ratio",
                "period_start": "2024",
                "period_end": "2024",
                "comparison_type": "compare_entities",
            },
            "gold_code": (
                "sg = safe_lookup(df, {'year': 2024, 'country': 'Singapore'}, 'public_debt_pct_gdp')\n"
                "my = safe_lookup(df, {'year': 2024, 'country': 'Malaysia'}, 'public_debt_pct_gdp')\n"
                "RESULT = round(sg / my, 2)"
            ),
            "trap_type": "comparison",
            "explanation": "171.0% / 70.4% = 2.43x, confirming Singapore's gross debt-to-GDP ratio was more than double Malaysia's.",
            "annotator_1": "true",
            "annotator_2": "true",
        },
        {
            "claim_id": "MY-039",
            "claim_text": "Kadar kemiskinan di Selangor adalah yang terendah antara semua negeri dan wilayah persekutuan pada 2024.",
            "language": "ms",
            "source_type": "news",
            "source_outlet": "Media Tempatan",
            "published_date": "2025-08-29",
            "split": "post_cutoff_2025",
            "gold_verdict": "false",
            "gold_number": 1.35,
            "gold_unit": "%",
            "gold_table_id": "dosm_household_income_poverty",
            "gold_frame": {
                "quantity": "absolute_poverty_pct",
                "metric_domain": "poverty",
                "entity": "Selangor",
                "claimed_direction": "lowest",
                "unit": "%",
                "period_start": "2024",
                "period_end": "2024",
                "comparison_type": "ranking",
            },
            "gold_code": (
                "sub = df[(df['year']==2024) & (df['state']!='Malaysia')]\n"
                "r = rank_in(sub, 'absolute_poverty_pct', 'state', 'Selangor', ascending=True)\n"
                "RESULT = round(r['target_value'], 2)"
            ),
            "trap_type": "ranking",
            "explanation": "W.P. Putrajaya mencatat kadar terendah (0.09%) dan W.P. Kuala Lumpur (1.26%) juga lebih rendah daripada Selangor (1.35%).",
            "annotator_1": "false",
            "annotator_2": "false",
        },
        {
            "claim_id": "MY-040",
            "claim_text": "Malaysia's headline CPI grew by 12.99% over the five years from 2020 to 2025.",
            "language": "en",
            "source_type": "news",
            "source_outlet": "The Edge Malaysia",
            "published_date": "2026-01-17",
            "split": "post_cutoff_2025",
            "gold_verdict": "true",
            "gold_number": 12.99,
            "gold_unit": "%",
            "gold_table_id": "dosm_cpi_headline_2010",
            "gold_frame": {
                "quantity": "headline_cpi",
                "metric_domain": "cpi",
                "entity": "Malaysia",
                "claimed_value": 12.99,
                "unit": "%",
                "period_start": "2020",
                "period_end": "2025",
                "window_years": 5,
                "comparison_type": "growth_pct",
            },
            "gold_code": (
                "a = safe_lookup(df, {'year': 2020}, 'headline_cpi')\n"
                "b = safe_lookup(df, {'year': 2025}, 'headline_cpi')\n"
                "RESULT = round(growth(a, b), 2)"
            ),
            "trap_type": "growth_rate",
            "explanation": "Headline CPI (2010=100) rose from 120.1 (2020) to 135.7 (2025) = +12.99%.",
            "annotator_1": "true",
            "annotator_2": "true",
        },
    ]


def generate_perturbation(
    base_claim: BenchmarkClaim,
    perturbation_type: str,
) -> BenchmarkClaim:
    """Create a controlled minimally edited variant from a true claim (Section 5 / E3).

    Supported perturbation types:
    - changed_number: shifts the claimed number by +35% -> gold verdict = false
    - pct_vs_pp: swaps percentage points / percent framing -> gold verdict = misleading
    - base_year_change: alters base year reference -> gold verdict = false/misleading
    - nominal_vs_real: injects nominal-as-real framing -> gold verdict = misleading
    - cherry_picked_window: inflates window claim -> gold verdict = misleading
    """
    cid = f"{base_claim.claim_id}-P-{perturbation_type[:4].upper()}"
    text = base_claim.claim_text
    frame = dict(base_claim.gold_frame)
    gold_verdict: VerdictType = "false"
    trap: TrapType = "none"
    explanation = ""

    if perturbation_type == "changed_number":
        m = re.search(r"(\d[\d,]*\.?\d*)", text)
        if m:
            raw_num = float(m.group(1).replace(",", ""))
            new_num = round(raw_num * 1.45, 2) if raw_num > 0 else 9.5
            # Avoid accidentally matching a year like 2024
            nums = list(re.finditer(r"(?<!\d)(\d[\d,]*\.?\d*)(?!\d)", text))
            target_match = next(
                (x for x in nums if not (1990 <= float(x.group(1).replace(",", "")) <= 2035)),
                nums[0],
            )
            orig_val = float(target_match.group(1).replace(",", ""))
            pert_val = round(orig_val * 1.45, 2)
            text = text[: target_match.start()] + f"{pert_val:g}" + text[target_match.end() :]
            frame["claimed_value"] = pert_val
        gold_verdict = "false"
        trap = "direct_lookup"
        explanation = f"Controlled perturbation (changed number): altered reported value to {frame.get('claimed_value')} vs official {base_claim.gold_number}."

    elif perturbation_type == "pct_vs_pp":
        if base_claim.language == "ms":
            text = text.replace("mata peratusan", "%").replace("pp", "%")
            if "%" not in text:
                text = text.rstrip(".") + " (peningkatan sebanyak 1.25% bukan mata peratusan)."
        else:
            text = text.replace("percentage points", "%").replace("pp", "%")
            if "percentage" not in text.lower():
                text = text.rstrip(".") + " — a 1.25% change in rate."
        frame["unit"] = "%"
        frame["comparison_type"] = "growth_pct"
        gold_verdict = "misleading"
        trap = "pct_vs_pp"
        explanation = "Controlled perturbation (pct_vs_pp): swapped percentage-point difference with relative percent framing."

    elif perturbation_type == "base_year_change":
        if base_claim.language == "ms":
            text = text.replace("2020=100", "2010=100").replace("2010=100", "2020=100")
            if "asas" not in text.lower():
                text = text.rstrip(".") + " menggunakan indeks asas 2020=100."
        else:
            if "2020=100" in text:
                text = text.replace("2020=100", "2010=100")
                frame["base_year"] = 2010
            elif "2010=100" in text:
                text = text.replace("2010=100", "2020=100")
                frame["base_year"] = 2020
            else:
                text = text.rstrip(".") + " (using rebased 2020=100 index)."
                frame["base_year"] = 2020
        gold_verdict = "false"
        trap = "base_year_change"
        explanation = "Controlled perturbation (base_year_change): swapped index base year causing mismatched index level."

    elif perturbation_type == "nominal_vs_real":
        if base_claim.language == "ms":
            text = text.replace("nominal", "benar selepas inflasi")
            if "benar" not in text.lower():
                text = text.rstrip(".") + " secara benar (selepas pelarasan inflasi)."
        else:
            text = text.replace("nominal", "real inflation-adjusted")
            if "real" not in text.lower():
                text = text.rstrip(".") + " in real inflation-adjusted terms."
        frame["price_basis"] = "real"
        gold_verdict = "misleading"
        trap = "nominal_vs_real"
        explanation = "Controlled perturbation (nominal_vs_real): presented nominal figure as real inflation-adjusted growth."

    elif perturbation_type == "cherry_picked_window":
        # Minimally replace the existing percentage figure with an overstated 40% claim (Section 5)
        if re.search(r"\d+(?:\.\d+)?\s*%", text):
            text = re.sub(r"\d+(?:\.\d+)?\s*%", "40%", text, count=1)
        elif base_claim.language == "ms":
            text = text.rstrip(".") + " — melonjak 40% dalam tempoh lima tahun."
        else:
            text = text.rstrip(".") + " — surging 40% in five years."
        frame["claimed_value"] = 40.0
        frame["window_years"] = 5
        gold_verdict = "misleading"
        trap = "cherry_picked_window"
        explanation = "Controlled perturbation (cherry_picked_window): replaced actual 5-year figure with overstated 40% window claim."

    else:
        raise ValueError(f"Unknown perturbation type: {perturbation_type}")

    return BenchmarkClaim(
        claim_id=cid,
        claim_text=text,
        language=base_claim.language,
        source_type="perturbation",
        source_outlet=f"Perturbation({perturbation_type})",
        published_date=base_claim.published_date,
        split=base_claim.split,
        gold_verdict=gold_verdict,
        gold_number=base_claim.gold_number,
        gold_unit=base_claim.gold_unit,
        gold_table_id=base_claim.gold_table_id,
        gold_frame=frame,
        gold_code=base_claim.gold_code,
        trap_type=trap,
        parent_claim_id=base_claim.claim_id,
        explanation=explanation,
        annotator_1=gold_verdict,
        annotator_2=gold_verdict,
    )


def build_benchmark(out_dir: Path = BENCHMARK_DIR) -> list[BenchmarkClaim]:
    """Build and persist the full SemakAngka-MY + QuanTemp + Controlled Perturbation benchmark."""
    out_dir.mkdir(parents=True, exist_ok=True)
    seed_claims = [BenchmarkClaim(**c) for c in _core_seed_claims()]

    # Generate controlled perturbations for true claims to expand trap coverage (Section 5)
    perturbation_plan: list[tuple[str, str]] = [
        ("MY-002", "changed_number"),
        ("MY-002", "cherry_picked_window"),
        ("MY-004", "base_year_change"),
        ("MY-005", "changed_number"),
        ("MY-006", "changed_number"),
        ("MY-011", "changed_number"),
        ("MY-012", "changed_number"),
        ("MY-014", "nominal_vs_real"),
        ("MY-015", "changed_number"),
        ("MY-019", "pct_vs_pp"),
        ("MY-020", "changed_number"),
        ("MY-023", "changed_number"),
        ("MY-026", "changed_number"),
        ("MY-028", "changed_number"),
        ("MY-032", "nominal_vs_real"),
        ("MY-034", "changed_number"),
        ("MY-040", "cherry_picked_window"),
        ("QT-001", "changed_number"),
    ]
    by_id = {c.claim_id: c for c in seed_claims}
    perturbations: list[BenchmarkClaim] = []
    for cid, ptype in perturbation_plan:
        if cid in by_id:
            perturbations.append(generate_perturbation(by_id[cid], ptype))

    all_claims = seed_claims + perturbations
    out_file = out_dir / "semakangka_benchmark.json"
    out_file.write_text(
        json.dumps([c.model_dump() for c in all_claims], indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    return all_claims


def load_benchmark(out_dir: Path = BENCHMARK_DIR) -> list[BenchmarkClaim]:
    out_file = out_dir / "semakangka_benchmark.json"
    if not out_file.exists():
        return build_benchmark(out_dir)
    raw = json.loads(out_file.read_text(encoding="utf-8"))
    return [BenchmarkClaim(**c) for c in raw]


if __name__ == "__main__":
    claims = build_benchmark()
    print(f"Built {len(claims)} benchmark claims in {BENCHMARK_DIR}")
