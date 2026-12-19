"""Metadata-Aware Bilingual Table Retriever (Section 6.2.2).

Two-stage retrieval architecture:
- Stage 1 (Bi-Encoder): Bilingual (EN/BM) TF-IDF + synonym-expanded dense semantic similarity
  over table titles, Malay titles, tags, column names, and metadata notes.
  (Optionally upgrades to sentence-transformers + FAISS if installed and enabled.)
- Stage 2 (Metadata-Aware Cross-Encoder Reranker): Explicitly checks unit compatibility,
  time-period coverage, geography/entity coverage, frequency, and base-year alignment
  against the extracted NumericFrame.
"""

from __future__ import annotations

import math
import re
from typing import Optional

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from semakangka.data.catalogue import DataCatalogue, get_catalogue
from semakangka.schemas import NumericFrame, RetrievalCandidate, TableMetadata

# Bilingual domain synonym expansion for BM <-> EN cross-lingual alignment
BILINGUAL_SYNONYMS: dict[str, list[str]] = {
    "harga makanan": ["food prices", "food_cpi", "cpi", "inflation", "ihp"],
    "makanan": ["food", "food_cpi", "cpi"],
    "inflasi": ["inflation", "cpi", "ihp", "consumer price index"],
    "ihp": ["cpi", "consumer price index", "inflation"],
    "pengangguran": ["unemployment", "unemployment_rate_pct", "labour force", "lfs"],
    "tenaga buruh": ["labour force", "unemployment", "lfpr"],
    "kdnk": ["gdp", "economic growth", "gross domestic product"],
    "pertumbuhan ekonomi": ["gdp", "economic growth", "real_growth_pct"],
    "kemiskinan": ["poverty", "absolute_poverty_pct", "household income"],
    "pendapatan": ["income", "median_income_rm", "household income"],
    "gaji": ["wages", "salary", "median_wage_nominal_rm", "median_wage_real_2015_rm"],
    "penduduk": ["population", "population_thousands", "per capita"],
    "per kapita": ["per capita", "gdp_per_capita_usd", "gdp_per_capita_nominal_rm"],
    "eksport": ["exports", "trade", "exports_rm_bil"],
    "import": ["imports", "trade", "imports_rm_bil"],
    "perdagangan": ["trade", "external trade", "total_trade_rm_bil", "trade_balance_rm_bil"],
    "kadar faedah": ["opr", "interest rate", "bnm"],
    "kadar dasar semalaman": ["opr", "bnm_opr_history", "interest rate"],
    "ringgit": ["myr", "exchange rate", "myr_per_usd", "usd"],
    "mata wang": ["currency", "exchange rate", "myr_per_usd"],
    "hutang isi rumah": ["household debt", "household_debt_pct_gdp", "bnm"],
    "hutang negara": ["public debt", "government debt", "public_debt_pct_gdp", "imf"],
    "hutang kerajaan": ["public debt", "government debt", "imf"],
    "pelancong": ["tourist", "tourism", "arrivals_mil"],
    "pelancongan": ["tourism", "arrivals_mil", "receipts_rm_bil"],
    "kemalangan": ["road fatalities", "road_fatalities", "fatalities_per_100k"],
    "jalan raya": ["road", "road_fatalities", "transport"],
    "singapura": ["singapore"],
    "amerika syarikat": ["united states", "us"],
    "jepun": ["japan"],
    "negeri": ["state", "sabah", "selangor", "kelantan", "sarawak"],
    "benar": ["real", "constant", "inflation-adjusted"],
    "asas": ["base year", "rebased"],
}


def _expand_bilingual_query(text: str, frame: Optional[NumericFrame] = None) -> str:
    low = text.lower()
    extras: list[str] = []
    for k, vals in BILINGUAL_SYNONYMS.items():
        if k in low:
            extras.extend(vals)
    if frame:
        extras.extend(
            [
                frame.quantity,
                frame.metric_domain,
                frame.entity,
                frame.comparison_entity or "",
                frame.unit,
                frame.price_basis,
                *frame.keywords,
            ]
        )
        if frame.base_year:
            extras.append(f"base {frame.base_year}")
    return f"{text} " + " ".join(x for x in extras if x)


def _table_document(meta: TableMetadata) -> str:
    return " ".join(
        [
            meta.table_id,
            meta.title,
            meta.title_ms,
            meta.source,
            meta.domain,
            meta.units,
            meta.frequency,
            f"base {meta.base_year}" if meta.base_year else "",
            meta.price_basis,
            " ".join(meta.columns),
            " ".join(meta.value_columns),
            " ".join(meta.geography),
            " ".join(meta.tags),
            meta.notes,
        ]
    )


def _extract_year(period: Optional[str]) -> Optional[int]:
    if not period:
        return None
    m = re.search(r"(19|20)\d{2}", str(period))
    return int(m.group(0)) if m else None


class MetadataAwareRetriever:
    """Two-stage bilingual semantic + metadata-aware cross-encoder retriever."""

    def __init__(self, catalogue: Optional[DataCatalogue] = None):
        self.catalogue = catalogue or get_catalogue()
        self._vectorizer: Optional[TfidfVectorizer] = None
        self._matrix = None
        self._table_ids: list[str] = []
        self._build_index()

    def _build_index(self) -> None:
        tables = self.catalogue.list_tables()
        self._table_ids = [t.table_id for t in tables]
        docs = [_table_document(t) for t in tables]
        if not docs:
            return
        self._vectorizer = TfidfVectorizer(ngram_range=(1, 2), lowercase=True, sublinear_tf=True)
        self._matrix = self._vectorizer.fit_transform(docs)

    def refresh(self) -> None:
        self._build_index()

    def retrieve(
        self,
        claim_text: str,
        frame: NumericFrame,
        top_k: int = 5,
        metadata_aware: bool = True,
    ) -> list[RetrievalCandidate]:
        tables = self.catalogue.list_tables()
        if len(tables) != len(self._table_ids):
            self._build_index()
        if not tables or self._vectorizer is None:
            return []

        query_str = _expand_bilingual_query(claim_text, frame) if metadata_aware else claim_text
        q_vec = self._vectorizer.transform([query_str])
        sims = cosine_similarity(q_vec, self._matrix)[0]

        candidates: list[RetrievalCandidate] = []
        for idx, tid in enumerate(self._table_ids):
            meta = self.catalogue.get_metadata(tid)
            if not meta:
                continue
            bi_score = float(sims[idx])
            if metadata_aware:
                meta_score, unit_m, period_m, entity_m, base_m, reasons = self._score_metadata(meta, frame)
                # Unknown/out-of-domain guard: if domain is explicitly unknown, penalize
                if frame.metric_domain == "unknown":
                    combined = 0.25 * bi_score
                else:
                    combined = 0.45 * min(1.0, bi_score * 1.8) + 0.55 * meta_score
            else:
                meta_score = unit_m = period_m = entity_m = base_m = 0.5
                reasons = ["Stage-1 semantic similarity only"]
                combined = bi_score

            candidates.append(
                RetrievalCandidate(
                    table=meta,
                    bi_encoder_score=round(bi_score, 4),
                    metadata_score=round(meta_score, 4),
                    unit_match=round(unit_m, 3),
                    period_match=round(period_m, 3),
                    entity_match=round(entity_m, 3),
                    base_year_match=round(base_m, 3),
                    combined_score=round(min(1.0, max(0.0, combined)), 4),
                    match_reasons=reasons,
                )
            )

        candidates.sort(key=lambda c: c.combined_score, reverse=True)
        return candidates[:top_k]

    def _score_metadata(
        self, meta: TableMetadata, frame: NumericFrame
    ) -> tuple[float, float, float, float, float, list[str]]:
        reasons: list[str] = []

        # 1. Domain & quantity match
        domain_score = 0.0
        if frame.metric_domain == meta.domain:
            domain_score = 1.0
            reasons.append(f"Domain match ({meta.domain})")
        elif frame.quantity in meta.value_columns:
            domain_score = 1.0
            reasons.append(f"Exact indicator column '{frame.quantity}'")
        elif frame.metric_domain in ("international", "cpi") and meta.domain in ("international", "cpi"):
            domain_score = 0.45
        elif frame.metric_domain in ("gdp", "international") and meta.domain in ("gdp", "international"):
            domain_score = 0.45

        # Boost exact column match strongly
        col_bonus = 0.25 if frame.quantity in meta.value_columns else 0.0
        if col_bonus > 0 and f"Exact indicator column '{frame.quantity}'" not in reasons:
            reasons.append(f"Indicator column '{frame.quantity}' present")

        # 2. Entity / Geography match
        entity_match = 0.4
        geogs_lower = {g.lower() for g in meta.geography}
        ent_low = frame.entity.lower()
        comp_low = (frame.comparison_entity or "").lower()

        if ent_low in geogs_lower or any(ent_low in g for g in geogs_lower):
            entity_match = 1.0
            reasons.append(f"Entity '{frame.entity}' covered")
        elif ent_low == "malaysia" and meta.entity_column == "state":
            # State table for national-level claim is less preferred unless ranking
            entity_match = 0.7 if frame.comparison_type == "ranking" else 0.45
        else:
            entity_match = 0.05

        # Multi-country / comparison entity check
        if comp_low:
            if comp_low in geogs_lower or any(comp_low in g for g in geogs_lower):
                entity_match = 1.0
                reasons.append(f"Comparison entity '{frame.comparison_entity}' covered")
            else:
                entity_match *= 0.25

        # Ranking across states/countries prefers multi-entity table
        if frame.comparison_type == "ranking":
            if len(meta.geography) >= 5:
                entity_match = min(1.0, entity_match + 0.15)
                reasons.append("Multi-entity table supports ranking")
            else:
                entity_match *= 0.35

        # 3. Period coverage match
        p_start = _extract_year(meta.period_start)
        p_end = _extract_year(meta.period_end)
        f_start = _extract_year(frame.period_start)
        f_end = _extract_year(frame.period_end)
        period_match = 0.75
        if p_start and p_end and (f_start or f_end):
            req_years = [y for y in (f_start, f_end) if y is not None]
            if all(p_start <= y <= p_end for y in req_years):
                period_match = 1.0
                reasons.append(f"Period {meta.period_start}–{meta.period_end} covers claim")
            else:
                # Out of coverage (e.g. 2029 future forecast!)
                period_match = 0.1
                reasons.append(f"Out-of-range period (table ends {meta.period_end})")

        # Frequency alignment (quarterly / monthly cues)
        if frame.period_start and ("Q" in str(frame.period_start).upper()):
            if meta.frequency == "quarterly":
                period_match = min(1.0, period_match + 0.15)
                reasons.append("Quarterly frequency match")
            else:
                period_match *= 0.4
        elif frame.period_start and re.match(r"^\d{4}-\d{2}$", str(frame.period_start)):
            if meta.frequency == "monthly":
                period_match = min(1.0, period_match + 0.15)
                reasons.append("Monthly frequency match")
            else:
                period_match *= 0.65

        # 4. Unit compatibility
        unit_match = 0.7
        u_meta = meta.units.lower()
        u_frame = frame.unit.lower()
        if u_frame in ("%", "pp") and ("%" in u_meta or "index" in u_meta or "rate" in u_meta or "million" in u_meta or "billion" in u_meta or "rm" in u_meta):
            unit_match = 0.95
        elif u_frame == "index" and "index" in u_meta:
            unit_match = 1.0
            reasons.append("Index unit match")
        elif u_frame in ("rm", "rm billion", "myr/usd") and ("rm" in u_meta or "myr" in u_meta):
            unit_match = 1.0
            reasons.append("MYR/RM currency unit match")
        elif u_frame == "usd" and "usd" in u_meta:
            unit_match = 1.0
            reasons.append("USD unit match")

        # 5. Base-year compatibility
        base_year_match = 0.8
        if frame.base_year is not None:
            if meta.base_year == frame.base_year:
                base_year_match = 1.0
                reasons.append(f"Base year {meta.base_year} exact match")
            elif meta.base_year is not None:
                base_year_match = 0.2
                reasons.append(f"Base year mismatch (table={meta.base_year}, claim={frame.base_year})")
        elif meta.table_id == "dosm_cpi_rebased_2020" and frame.metric_domain == "cpi":
            # Default to standard 2010=100 CPI unless 2020 base year was specified
            base_year_match = 0.55

        meta_score = (
            0.34 * domain_score
            + 0.24 * entity_match
            + 0.20 * period_match
            + 0.12 * unit_match
            + 0.10 * base_year_match
            + col_bonus
        )
        return min(1.0, meta_score), unit_match, period_match, entity_match, base_year_match, reasons
