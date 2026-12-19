"""Bilingual (EN + BM) Claim Decomposition into a Structured Numeric Frame (Section 6.2.1)."""

from __future__ import annotations

import re
from typing import Literal, Optional

from semakangka.agent.llm_client import LLMClient
from semakangka.config import LLMConfig
from semakangka.schemas import ComparisonType, NumericFrame

MALAY_MARKERS = {
    "kadar", "pengangguran", "harga", "makanan", "meningkat", "menurun", "merosot",
    "pada", "tahun", "negeri", "tertinggi", "terendah", "kdnk", "kemiskinan",
    "gaji", "penduduk", "eksport", "import", "hutang", "pelancong", "inflasi",
    "mata peratusan", "sebenar", "benar", "daripada", "kepada", "dalam", "tempoh",
    "berbanding", "melebihi", "mencecah", "ringgit", "malaysia", "mencatatkan", "sebanyak",
}

MONTH_MAP = {
    "january": "01", "jan": "01", "januari": "01",
    "february": "02", "feb": "02", "februari": "02",
    "march": "03", "mar": "03", "mac": "03",
    "april": "04", "apr": "04",
    "may": "05", "mei": "05",
    "june": "06", "jun": "06",
    "july": "07", "jul": "07", "julai": "07",
    "august": "08", "aug": "08", "ogos": "08",
    "september": "09", "sep": "09", "sept": "09",
    "october": "10", "oct": "10", "oktober": "10", "okt": "10",
    "november": "11", "nov": "11",
    "december": "12", "dec": "12", "disember": "12", "dis": "12",
}

ENTITY_ALIASES: list[tuple[str, str]] = [
    ("w.p. kuala lumpur", "W.P. Kuala Lumpur"),
    ("kuala lumpur", "W.P. Kuala Lumpur"),
    ("w.p. putrajaya", "W.P. Putrajaya"),
    ("putrajaya", "W.P. Putrajaya"),
    ("w.p. labuan", "W.P. Labuan"),
    ("labuan", "W.P. Labuan"),
    ("pulau pinang", "Pulau Pinang"),
    ("penang", "Pulau Pinang"),
    ("negeri sembilan", "Negeri Sembilan"),
    ("sabah", "Sabah"),
    ("sarawak", "Sarawak"),
    ("selangor", "Selangor"),
    ("kelantan", "Kelantan"),
    ("johor", "Johor"),
    ("kedah", "Kedah"),
    ("perak", "Perak"),
    ("pahang", "Pahang"),
    ("terengganu", "Terengganu"),
    ("melaka", "Melaka"),
    ("malacca", "Melaka"),
    ("perlis", "Perlis"),
    ("united states", "United States"),
    ("amerika syarikat", "United States"),
    ("u.s.", "United States"),
    ("us ", "United States"),
    ("united kingdom", "United Kingdom"),
    ("uk ", "United Kingdom"),
    ("singapore", "Singapore"),
    ("singapura", "Singapore"),
    ("indonesia", "Indonesia"),
    ("thailand", "Thailand"),
    ("vietnam", "Vietnam"),
    ("philippines", "Philippines"),
    ("filipina", "Philippines"),
    ("brunei", "Brunei"),
    ("cambodia", "Cambodia"),
    ("myanmar", "Myanmar"),
    ("laos", "Laos"),
    ("japan", "Japan"),
    ("jepun", "Japan"),
    ("euro area", "Euro Area"),
    ("malaysia", "Malaysia"),
]

OUT_OF_DOMAIN_SIGNALS = [
    "cryptocurrency", "crypto", "bitcoin", "grab driver", "gig driver", "e-hailing",
    "private ai", "kecerdasan buatan", "tiktok", "netflix", "ev charger", "semiconductor yield",
    "kripto", "nft", "drone", "mars", "spacex",
]


def detect_language(text: str) -> Literal["en", "ms"]:
    tokens = set(re.findall(r"[a-zA-Z]+", text.lower()))
    ms_hits = len(tokens & (MALAY_MARKERS - {"malaysia", "import", "ringgit"}))
    return "ms" if ms_hits >= 2 else "en"


def _extract_entities(text: str) -> tuple[str, Optional[str]]:
    low = f" {text.lower()} "
    found: list[tuple[int, str]] = []
    seen: set[str] = set()
    for alias, canonical in ENTITY_ALIASES:
        # Use word-boundary style match for short aliases
        pattern = rf"(?<![a-z]){re.escape(alias.strip())}(?![a-z])"
        m = re.search(pattern, low)
        if m and canonical not in seen:
            found.append((m.start(), canonical))
            seen.add(canonical)
    found.sort(key=lambda x: x[0])
    # If a specific Malaysian state AND "Malaysia" both appear (e.g. "Sabah has highest poverty in Malaysia"),
    # prioritize the state as primary entity!
    states = {
        "Sabah", "Sarawak", "Selangor", "Kelantan", "Johor", "Kedah", "Perak", "Pahang",
        "Terengganu", "Melaka", "Perlis", "Pulau Pinang", "Negeri Sembilan",
        "W.P. Kuala Lumpur", "W.P. Putrajaya", "W.P. Labuan",
    }
    ordered = [e for _, e in found]
    if len(ordered) >= 2:
        state_hits = [e for e in ordered if e in states]
        if state_hits:
            primary = state_hits[0]
            other = next((e for e in ordered if e != primary and e != "Malaysia"), None)
            return primary, other
        return ordered[0], ordered[1]
    if len(ordered) == 1:
        return ordered[0], None
    return "Malaysia", None


def _extract_periods(text: str) -> tuple[Optional[str], Optional[str], Optional[int]]:
    low = text.lower()
    # Check quarterly first e.g. Q2 2021 or 2021-Q2
    qm = re.findall(r"(?:q([1-4])\s*(20\d{2})|(20\d{2})[- ]?q([1-4]))", low)
    if qm:
        quarters = []
        for g in qm:
            q_num = g[0] or g[3]
            yr = g[1] or g[2]
            quarters.append(f"{yr}-Q{q_num}")
        return quarters[0], quarters[-1], None

    # Check month + year e.g. December 2024 / Disember 2025
    month_pat = "|".join(sorted(MONTH_MAP.keys(), key=len, reverse=True))
    mm = re.findall(rf"\b({month_pat})\s+(20\d{{2}})\b", low)
    if mm:
        dates = [f"{yr}-{MONTH_MAP[mon]}" for mon, yr in mm]
        return dates[0], dates[-1], None

    # Check explicit years (excluding base-year markers like 2010=100 or constant 2015 prices)
    cleaned = re.sub(r"(?:base|asas|constant|harga malar)\s*(?:year\s*)?(20\d{2})(?:=100)?", " ", low)
    cleaned = re.sub(r"(20\d{2})=100", " ", cleaned)
    years = re.findall(r"\b(19\d{2}|20\d{2})\b", cleaned)
    window_years = None
    wm = re.search(r"\b(?:(\d+)\s*(?:years?|tahun)|(?:five|lima)\s*(?:years?|tahun)|(?:three|tiga)\s*(?:years?|tahun)|(?:ten|sepuluh)\s*(?:years?|tahun))\b", low)
    if wm:
        if wm.group(1):
            window_years = int(wm.group(1))
        elif "five" in wm.group(0) or "lima" in wm.group(0):
            window_years = 5
        elif "three" in wm.group(0) or "tiga" in wm.group(0):
            window_years = 3
        elif "ten" in wm.group(0) or "sepuluh" in wm.group(0):
            window_years = 10

    if len(years) >= 2:
        # Keep chronological order
        y_sorted = sorted(set(years))
        return y_sorted[0], y_sorted[-1], window_years
    if len(years) == 1:
        y = int(years[0])
        if window_years and any(k in low for k in ("past ", "last ", "in ", "dalam tempoh", "over ")):
            return str(y - window_years), str(y), window_years
        return str(y), str(y), window_years

    # No explicit year but relative window like "in five years" -> default latest complete year 2025
    if window_years:
        return str(2025 - window_years), "2025", window_years
    return None, None, None


def _extract_claimed_value_and_unit(text: str) -> tuple[Optional[float], str]:
    low = text.lower()
    # Remove years, base years, quarters, and "per 100k" / "five years" so we don't pick them as claimed values
    scrubbed = re.sub(r"\b(?:19|20)\d{2}(?:=100)?\b", " ", text)
    scrubbed = re.sub(r"\bQ[1-4]\b", " ", scrubbed, flags=re.IGNORECASE)
    scrubbed = re.sub(r"\bper\s+100,?000\b", " ", scrubbed, flags=re.IGNORECASE)

    # Check percentage points first
    m_pp = re.search(r"([+-]?\d[\d,]*\.?\d*)\s*(?:percentage\s+points?|mata\s+peratusan|\bpp\b)", scrubbed, re.IGNORECASE)
    if m_pp:
        val = float(m_pp.group(1).replace(",", ""))
        if any(w in low for w in ("fell", "dropped", "declined", "turun", "menurun", "merosot")) and val > 0:
            val = -val
        return val, "pp"

    # Check basis points
    m_bps = re.search(r"([+-]?\d[\d,]*\.?\d*)\s*(?:basis\s+points?|\bbps\b|mata\s+asas)", scrubbed, re.IGNORECASE)
    if m_bps:
        return round(float(m_bps.group(1).replace(",", "")) / 100.0, 2), "pp"

    # Check percent
    pct_matches = list(re.finditer(r"([+-]?\d[\d,]*\.?\d*)\s*(?:%|percent|per\s+cent|peratus)", scrubbed, re.IGNORECASE))
    if pct_matches:
        # If there are two numbers like "from 1.75% to 3.00%" or "from 6.2% to 5.27%" pick the last/target value,
        # unless the sentence specifies a change amount ("by X%", "sebanyak X%", "peaked at 8% before falling to 2.9%").
        if re.search(r"(?:by|sebanyak|surged|rose|grew|jumped|boomed|fell\s+by|dropped\s+by)\s+(?:over\s+|nearly\s+|hampir\s+|lebih\s+)?[+-]?\d", low):
            m = pct_matches[0]
        else:
            m = pct_matches[-1]
        val = float(m.group(1).replace(",", ""))
        if any(w in low for w in ("fell by", "dropped by", "declined by", "turun sebanyak", "merosot sebanyak")) and val > 0:
            val = -val
        return val, "%"

    # Check currency RM / USD
    m_rm_t = re.search(r"rm\s*([\d,]+(?:\.\d+)?)\s*(?:trillion|trilion)", scrubbed, re.IGNORECASE)
    if m_rm_t:
        return round(float(m_rm_t.group(1).replace(",", "")) * 1000.0, 2), "RM Billion"

    m_rm_b = re.search(r"rm\s*([\d,]+(?:\.\d+)?)\s*(?:billion|bilion)", scrubbed, re.IGNORECASE)
    if m_rm_b:
        return float(m_rm_b.group(1).replace(",", "")), "RM Billion"

    m_usd = re.search(r"(?:usd|us\$|\$)\s*([\d,]+(?:\.\d+)?)", scrubbed, re.IGNORECASE)
    if m_usd:
        return float(m_usd.group(1).replace(",", "")), "USD"

    m_rm = re.search(r"rm\s*([\d,]+(?:\.\d+)?)", scrubbed, re.IGNORECASE)
    if m_rm:
        val = float(m_rm.group(1).replace(",", ""))
        if any(k in low for k in ("usd", "dolar", "dollar", "ringgit", "exchange", "tukaran")):
            return val, "MYR/USD"
        return val, "RM"

    # Check millions (e.g. 28.4 million / 34 million / 28.4 juta)
    m_mil = re.search(r"([\d,]+(?:\.\d+)?)\s*(?:million|juta)", scrubbed, re.IGNORECASE)
    if m_mil:
        val = float(m_mil.group(1).replace(",", ""))
        if any(k in low for k in ("population", "penduduk", "residents")):
            return round(val * 1000.0, 1), "thousands"
        return val, "million"

    # Check "double" / "triple" ratio phrases
    if "double" in low or "dua kali ganda" in low:
        return 2.0, "ratio"

    # Generic numeric value (e.g. CPI index level 113.0 or 118.8)
    m_any = re.findall(r"(?<![a-zA-Z])(\d[\d,]*\.\d+|\d{2,})(?![a-zA-Z])", scrubbed)
    if m_any:
        val = float(m_any[-1].replace(",", ""))
        if any(k in low for k in ("cpi", "ihp", "index", "indeks")):
            return val, "index"
        return val, "count"

    return None, "%"


def _infer_domain_and_quantity(text: str, entity: str, comparison_entity: Optional[str], base_year: Optional[int], price_basis: str) -> tuple[str, str]:
    low = text.lower()

    if any(sig in low for sig in OUT_OF_DOMAIN_SIGNALS):
        return "unknown", "out_of_domain_metric"

    # Road safety / fatalities
    if any(k in low for k in ("road fatal", "traffic fatal", "kemalangan", "jalan raya", "road death")):
        if any(k in low for k in ("per 100", "per capita", "rate", "dangerous", "berbahaya", "per kapita")):
            return "transport", "fatalities_per_100k"
        return "transport", "road_fatalities"

    # Tourism
    if any(k in low for k in ("tourist", "tourism", "pelancong", "pelancongan", "arrivals", "ketibaan")):
        if any(k in low for k in ("receipt", "revenue", "pendapatan", "rm")):
            return "tourism", "receipts_rm_bil"
        return "tourism", "arrivals_mil"

    # OPR / Interest Rate
    if any(k in low for k in ("opr", "overnight policy", "kadar dasar semalaman", "interest rate", "kadar faedah")):
        return "opr", "opr_pct"

    # Exchange rate
    if any(k in low for k in ("ringgit", "myr/usd", "exchange rate", "kadar tukaran", "per usd", "dolar as", "mata wang")):
        if "sgd" in low:
            return "fx", "myr_per_sgd"
        if "eur" in low:
            return "fx", "myr_per_eur"
        return "fx", "myr_per_usd"

    # Household debt vs Public debt
    if any(k in low for k in ("household debt", "hutang isi rumah")):
        if "rm" in low and "%" not in low and "gdp" not in low:
            return "debt", "household_debt_rm_bil"
        return "debt", "household_debt_pct_gdp"

    if any(k in low for k in ("public debt", "government debt", "hutang negara", "hutang kerajaan", "gross debt", "sovereign debt")):
        return "debt", "public_debt_pct_gdp"

    # Wages / salary
    if any(k in low for k in ("wage", "wages", "salary", "gaji")):
        if price_basis == "real" or any(k in low for k in ("real", "benar", "inflation-adjusted", "selepas inflasi")):
            return "wages", "median_wage_real_2015_rm"
        return "wages", "median_wage_nominal_rm"

    # Poverty & household income
    if any(k in low for k in ("poverty", "kemiskinan")):
        if "relative" in low or "relatif" in low:
            return "poverty", "relative_poverty_pct"
        return "poverty", "absolute_poverty_pct"
    if any(k in low for k in ("household income", "pendapatan isi rumah", "median income", "pendapatan penengah")):
        return "poverty", "median_income_rm"
    if "gini" in low:
        return "poverty", "gini_coefficient"

    # Unemployment / Labour force
    if any(k in low for k in ("unemployment", "pengangguran", "jobless", "labour force", "tenaga buruh")):
        if "participation" in low or "penyertaan" in low or "lfpr" in low:
            return "labour", "lfpr_pct"
        return "labour", "unemployment_rate_pct"

    # External trade
    if any(k in low for k in ("trade surplus", "trade balance", "imbangan dagangan", "lebihan dagangan")):
        return "trade", "trade_balance_rm_bil"
    if any(k in low for k in ("total trade", "jumlah perdagangan")):
        return "trade", "total_trade_rm_bil"
    if any(k in low for k in ("export", "eksport")):
        return "trade", "exports_rm_bil"
    if any(k in low for k in ("import",)):
        return "trade", "imports_rm_bil"

    # International ASEAN GDP per capita vs Malaysia GDP
    if any(k in low for k in ("gdp", "kdnk", "economy", "ekonomi", "richest", "terkaya")):
        if (
            "asean" in low
            or entity not in ("Malaysia",)
            or (comparison_entity is not None and comparison_entity != "Malaysia")
            or "usd" in low
        ):
            if "ppp" in low:
                return "international", "gdp_per_capita_ppp_usd"
            if any(k in low for k in ("per capita", "per kapita", "richest", "terkaya")):
                return "international", "gdp_per_capita_usd"
            return "international", "gdp_usd_bil"
        if re.search(r"q[1-4]|quarterly|suku tahun", low):
            return "gdp", "real_gdp_yoy_pct"
        if any(k in low for k in ("per capita", "per kapita")):
            return "gdp", "gdp_per_capita_real_rm" if price_basis == "real" else "gdp_per_capita_nominal_rm"
        if any(k in low for k in ("grew", "growth", "berkembang", "pertumbuhan")) and not re.search(r"(?:20\d{2}).*(?:to|hingga|-).*(?:20\d{2})", low):
            return "gdp", "real_growth_pct" if price_basis != "nominal" else "nominal_growth_pct"
        return "gdp", "gdp_real_2015_rm_mil" if price_basis == "real" else "gdp_nominal_rm_mil"

    # CPI / Inflation / Food prices
    if any(k in low for k in ("food price", "food cpi", "harga makanan", "ihp makanan", "groceries")):
        if base_year == 2020:
            return "cpi", "food_cpi_2020"
        return "cpi", "food_cpi"

    if any(k in low for k in ("cpi", "ihp", "consumer price index", "indeks harga pengguna")):
        if base_year == 2020:
            return "cpi", "headline_cpi_2020"
        return "cpi", "headline_cpi"

    if any(k in low for k in ("inflation", "inflasi", "prices rose", "harga meningkat")):
        if entity != "Malaysia" or comparison_entity is not None or any(k in low for k in ("asean", "global", "us", "uk", "singapore", "amerika")):
            return "international", "inflation_pct"
        return "cpi", "headline_yoy_pct"

    # Population
    if any(k in low for k in ("population", "penduduk", "residents")):
        return "population", "population_thousands"

    return "general", "value"


def extract_numeric_frame(claim_text: str, llm_config: Optional[LLMConfig] = None) -> NumericFrame:
    """Decompose a raw news claim into a structured NumericFrame (with optional LLM override)."""
    lang = detect_language(claim_text)
    low = claim_text.lower()

    # Optional external LLM structured extraction if configured
    if llm_config and llm_config.is_external:
        client = LLMClient(llm_config)
        llm_out = client.complete_json(
            system_prompt=(
                "You are a statistical claim parser for Malaysian & international news. "
                "Return JSON matching fields: quantity, metric_domain, entity, comparison_entity, "
                "claimed_value, claimed_direction, unit, period_start, period_end, window_years, "
                "comparison_type, base_year, price_basis, is_per_capita, keywords."
            ),
            user_prompt=f"Claim ({lang}): {claim_text}",
        )
        if llm_out and "quantity" in llm_out:
            try:
                return NumericFrame(claim_text=claim_text, language=lang, **llm_out)
            except Exception:
                pass  # Fallback cleanly to built-in parser

    entity, comp_entity = _extract_entities(claim_text)
    p_start, p_end, window_years = _extract_periods(claim_text)
    claimed_val, unit = _extract_claimed_value_and_unit(claim_text)

    # Base year detection
    base_year: Optional[int] = None
    bm = re.search(r"(?:base|asas|constant|harga malar)\s*(?:year\s*)?(20\d{2})|(20\d{2})=100", low)
    if bm:
        base_year = int(bm.group(1) or bm.group(2))

    # Price basis
    price_basis: Literal["nominal", "real", "unspecified"] = "unspecified"
    if any(k in low for k in ("real terms", "real gdp", "constant 2015", "inflation-adjusted", "kdnk benar", "secara benar", "selepas inflasi", "gaji benar", "real inflation")):
        price_basis = "real"
    elif "nominal" in low or "current prices" in low or "harga semasa" in low:
        price_basis = "nominal"

    is_per_capita = any(k in low for k in ("per capita", "per kapita", "per 100", "per resident", "seorang", "richest", "dangerous"))

    domain, quantity = _infer_domain_and_quantity(claim_text, entity, comp_entity, base_year, price_basis)

    # Claimed direction
    direction = None
    if any(k in low for k in ("highest", "tertinggi", "top", "most dangerous", "richest", "terkaya", "largest")):
        direction = "highest"
    elif any(k in low for k in ("lowest", "terendah", "least", "smallest")):
        direction = "lowest"
    elif any(k in low for k in ("more than", "exceeded", "surpassed", "crossed", "higher than", "melebihi", "lebih tinggi", "melepasi", "above")):
        direction = "above"
    elif any(k in low for k in ("lower than", "below", "lebih rendah", "kurang daripada")):
        direction = "below"
    elif any(k in low for k in ("rose", "surged", "grew", "jumped", "hiked", "boomed", "increased", "meningkat", "naik", "melonjak", "berkembang")):
        direction = "increase"
    elif any(k in low for k in ("fell", "dropped", "declined", "lowered", "weakened", "turun", "menurun", "merosot", "melemah")):
        direction = "decrease"

    # Comparison type
    comp_type: ComparisonType = "lookup"
    if direction in ("highest", "lowest") or any(k in low for k in ("ranked", "rank", "tempat ketiga", "kedudukan", "tangga")):
        comp_type = "ranking"
    elif comp_entity is not None:
        comp_type = "compare_entities"
    elif unit == "pp":
        comp_type = "pp_change"
    elif is_per_capita and domain in ("transport", "gdp", "international"):
        comp_type = "per_capita"
    elif p_start and p_end and p_start != p_end and (
        unit == "%"
        or any(k in low for k in ("surged", "rose", "grew", "jumped", "boomed", "hiked", "fell by", "dropped by", "meningkat", "merosot", "melonjak"))
    ) and not any(k in low for k in ("from ", "daripada ", "peaked at", "dropped sharply from")):
        comp_type = "real_growth_pct" if price_basis == "real" else "growth_pct"
    elif p_start and p_end and p_start != p_end and unit == "%" and any(
        k in low for k in ("by ", "sebanyak ", "over ", "in five", "in the last", "dalam tempoh", "hiked", "boomed", "grew")
    ):
        comp_type = "real_growth_pct" if price_basis == "real" else "growth_pct"

    # Special refinement: "Malaysia's economy grew by 27.7% in real terms from 2019 to 2024" -> real_growth_pct
    if p_start and p_end and p_start != p_end and any(
        k in low for k in ("grew by", "rose", "surged", "hiked", "boomed", "fell by", "dropped by", "meningkat sebanyak", "meningkat hampir", "merosot berbanding")
    ):
        if unit == "pp":
            comp_type = "pp_change"
        elif price_basis == "real":
            comp_type = "real_growth_pct"
        else:
            comp_type = "growth_pct"

    # Special refinement: "Malaysia's Food CPI dropped sharply from 134.8 in 2020 to 118.8 in 2025" -> lookup level at 2025
    if unit == "index":
        comp_type = "lookup"

    # Extract useful keywords
    kw = [w for w in re.findall(r"[a-zA-Z]{3,}", low) if w not in {"the", "and", "for", "from", "with", "that", "this", "was", "were", "has", "have", "pada", "yang", "dari", "dalam", "untuk", "dengan"}]

    return NumericFrame(
        claim_text=claim_text,
        language=lang,
        quantity=quantity,
        metric_domain=domain,
        entity=entity,
        comparison_entity=comp_entity,
        claimed_value=claimed_val,
        claimed_direction=direction,
        unit=unit,
        period_start=p_start,
        period_end=p_end,
        window_years=window_years,
        comparison_type=comp_type,
        base_year=base_year,
        price_basis=price_basis,
        is_per_capita=is_per_capita,
        keywords=kw[:12],
        extraction_confidence=0.92 if domain != "unknown" else 0.40,
    )
