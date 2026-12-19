"""Pydantic schemas for SemakAngka claims, numeric frames, retrieval, execution, verdicts, and benchmarks."""

from __future__ import annotations

from typing import Any, Literal, Optional
from pydantic import BaseModel, Field

VerdictType = Literal["true", "misleading", "false", "unverifiable"]

TrapType = Literal[
    "none",
    "direct_lookup",
    "comparison",
    "growth_rate",
    "pct_vs_pp",
    "per_capita",
    "nominal_vs_real",
    "ranking",
    "cherry_picked_window",
    "base_year_change",
    "unverifiable_missing_data",
]

ComparisonType = Literal[
    "lookup",
    "growth_pct",
    "pp_change",
    "cagr",
    "ratio",
    "difference",
    "ranking",
    "per_capita",
    "real_growth_pct",
    "compare_entities",
    "share_pct",
]


class NumericFrame(BaseModel):
    """Structured 'numeric frame' extracted from a news claim (Section 6.2.1)."""

    claim_text: str
    language: Literal["en", "ms"] = "en"
    quantity: str = Field(..., description="Target indicator / metric name (e.g. 'food_cpi', 'unemployment_rate')")
    metric_domain: str = Field(
        default="general",
        description="Statistical domain: cpi, labour, gdp, poverty, population, trade, opr, fx, debt, international",
    )
    entity: str = Field(default="Malaysia", description="Primary geographic or demographic entity")
    comparison_entity: Optional[str] = Field(default=None, description="Secondary entity if comparing two entities")
    claimed_value: Optional[float] = Field(default=None, description="Numeric figure claimed in the text")
    claimed_direction: Optional[Literal["increase", "decrease", "highest", "lowest", "equal", "above", "below"]] = None
    unit: str = Field(default="%", description="Unit of the claimed value: %, pp, index, RM, USD, count, ratio, rank")
    period_start: Optional[str] = Field(default=None, description="Start period YYYY or YYYY-MM")
    period_end: Optional[str] = Field(default=None, description="End period YYYY or YYYY-MM")
    window_years: Optional[int] = Field(default=None, description="Relative window mentioned e.g. 'in five years'")
    comparison_type: ComparisonType = "lookup"
    base_year: Optional[int] = Field(default=None, description="Explicitly mentioned base year if any")
    price_basis: Literal["nominal", "real", "unspecified"] = "unspecified"
    is_per_capita: bool = False
    keywords: list[str] = Field(default_factory=list)
    extraction_confidence: float = 0.85


class TableMetadata(BaseModel):
    """Metadata for an official statistical table in the SemakAngka catalogue."""

    table_id: str
    title: str
    title_ms: str
    source: str
    source_url: str
    domain: str
    units: str
    frequency: Literal["monthly", "quarterly", "annual", "biennial"]
    base_year: Optional[int] = None
    price_basis: Literal["nominal", "real", "index", "rate", "count"] = "rate"
    period_start: str
    period_end: str
    geography: list[str] = Field(default_factory=list)
    columns: list[str] = Field(default_factory=list)
    value_columns: list[str] = Field(default_factory=list)
    entity_column: Optional[str] = None
    time_column: str = "date"
    notes: str = ""
    file_name: str
    row_count: int = 0
    tags: list[str] = Field(default_factory=list)


class RetrievalCandidate(BaseModel):
    """Scored candidate table returned by the two-stage metadata-aware retriever."""

    table: TableMetadata
    bi_encoder_score: float
    metadata_score: float
    unit_match: float
    period_match: float
    entity_match: float
    base_year_match: float
    combined_score: float
    match_reasons: list[str] = Field(default_factory=list)


class ExecutionResult(BaseModel):
    """Output of a single sandboxed code execution."""

    path_name: str
    language: Literal["python_pandas", "duckdb_sql"]
    code: str
    success: bool
    computed_value: Optional[float] = None
    computed_unit: Optional[str] = None
    computed_details: dict[str, Any] = Field(default_factory=dict)
    stdout: str = ""
    stderr: str = ""
    runtime_ms: float = 0.0
    self_debugged: bool = False
    debug_notes: Optional[str] = None


class FramingCheckResult(BaseModel):
    """Result of one counterfactual framing check to detect 'misleading' claims (Section 6.2.5)."""

    check_type: Literal[
        "cherry_picked_window",
        "nominal_vs_real",
        "pct_vs_pp",
        "base_year_change",
        "per_capita_vs_total",
        "ranking_context",
    ]
    triggered: bool
    severity: Literal["none", "moderate", "high"] = "none"
    summary: str
    claimed_metric: Optional[float] = None
    counterfactual_metric: Optional[float] = None
    details: dict[str, Any] = Field(default_factory=dict)


class CalibrationBreakdown(BaseModel):
    """Transparent confidence calibration features (Section 6.2.6)."""

    raw_score: float
    calibrated_confidence: float
    abstained: bool
    abstention_threshold: float
    features: dict[str, float] = Field(default_factory=dict)


class ChartSeriesPoint(BaseModel):
    period: str
    value: float
    secondary_value: Optional[float] = None
    in_claimed_window: bool = False
    annotation: Optional[str] = None


class VerificationResult(BaseModel):
    """Complete journalist-ready verification output from StatCheck-PoT or any baseline."""

    verification_id: str
    method: str
    claim_text: str
    language: Literal["en", "ms"]
    verdict: VerdictType
    confidence: float
    claimed_value: Optional[float] = None
    recovered_value: Optional[float] = None
    recovered_unit: Optional[str] = None
    relative_error: Optional[float] = None
    detected_trap: TrapType = "none"
    explanation: str
    explanation_ms: Optional[str] = None
    frame: NumericFrame
    retrieved_tables: list[RetrievalCandidate] = Field(default_factory=list)
    selected_table: Optional[TableMetadata] = None
    executions: list[ExecutionResult] = Field(default_factory=list)
    dual_agreement: bool = False
    framing_checks: list[FramingCheckResult] = Field(default_factory=list)
    calibration: Optional[CalibrationBreakdown] = None
    chart_title: Optional[str] = None
    chart_unit: Optional[str] = None
    chart_series: list[ChartSeriesPoint] = Field(default_factory=list)
    tokens_used: int = 0
    latency_ms: float = 0.0
    notebook_available: bool = True


class BenchmarkClaim(BaseModel):
    """Annotated claim in the SemakAngka-MY / QuanTemp-linked benchmark (Section 5)."""

    claim_id: str
    claim_text: str
    language: Literal["en", "ms"]
    source_type: Literal["news", "parliament", "quantemp", "perturbation"]
    source_outlet: str
    published_date: str
    split: Literal["pre_2024", "post_cutoff_2025"]
    gold_verdict: VerdictType
    gold_number: Optional[float] = None
    gold_unit: Optional[str] = None
    gold_table_id: Optional[str] = None
    gold_frame: dict[str, Any] = Field(default_factory=dict)
    gold_code: str = ""
    trap_type: TrapType = "none"
    parent_claim_id: Optional[str] = None
    explanation: str
    annotator_1: VerdictType
    annotator_2: VerdictType


class JournalistReview(BaseModel):
    """Blind journalist usefulness evaluation entry for Experiment E7."""

    review_id: str
    reviewer_alias: str
    claim_id: str
    claim_text: str
    system_label: str  # Blinded e.g. System A / System B
    actual_method: str
    verdict_shown: VerdictType
    accuracy_rating: int = Field(..., ge=1, le=5)
    transparency_rating: int = Field(..., ge=1, le=5)
    actionability_rating: int = Field(..., ge=1, le=5)
    time_saved_rating: int = Field(..., ge=1, le=5)
    would_publish_with_edits: bool = True
    comments: str = ""
    created_at: str
