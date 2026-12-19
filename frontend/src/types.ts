export type VerdictType = 'true' | 'misleading' | 'false' | 'unverifiable';

export interface NumericFrame {
  claim_text: string;
  language: 'en' | 'ms';
  quantity: string;
  metric_domain: string;
  entity: string;
  comparison_entity?: string | null;
  claimed_value?: number | null;
  claimed_direction?: string | null;
  unit: string;
  period_start?: string | null;
  period_end?: string | null;
  window_years?: number | null;
  comparison_type: string;
  base_year?: number | null;
  price_basis: string;
  is_per_capita: boolean;
  keywords: string[];
  extraction_confidence: number;
}

export interface TableMetadata {
  table_id: string;
  title: string;
  title_ms: string;
  source: string;
  source_url: string;
  domain: string;
  units: string;
  frequency: string;
  base_year?: number | null;
  price_basis: string;
  period_start: string;
  period_end: string;
  geography: string[];
  columns: string[];
  value_columns: string[];
  entity_column?: string | null;
  time_column: string;
  notes: string;
  file_name: string;
  row_count: number;
  tags: string[];
}

export interface RetrievalCandidate {
  table: TableMetadata;
  bi_encoder_score: number;
  metadata_score: number;
  unit_match: number;
  period_match: number;
  entity_match: number;
  base_year_match: number;
  combined_score: number;
  match_reasons: string[];
}

export interface ExecutionResult {
  path_name: string;
  language: 'python_pandas' | 'duckdb_sql';
  code: string;
  success: boolean;
  computed_value?: number | null;
  computed_unit?: string | null;
  computed_details: Record<string, unknown>;
  stdout: string;
  stderr: string;
  runtime_ms: number;
  self_debugged: boolean;
  debug_notes?: string | null;
}

export interface FramingCheckResult {
  check_type: string;
  triggered: boolean;
  severity: 'none' | 'moderate' | 'high';
  summary: string;
  claimed_metric?: number | null;
  counterfactual_metric?: number | null;
  details: Record<string, unknown>;
}

export interface CalibrationBreakdown {
  raw_score: number;
  calibrated_confidence: number;
  abstained: boolean;
  abstention_threshold: number;
  features: Record<string, number>;
}

export interface ChartSeriesPoint {
  period: string;
  value: number;
  secondary_value?: number | null;
  in_claimed_window: boolean;
  annotation?: string | null;
}

export interface VerificationResult {
  verification_id: string;
  method: string;
  claim_text: string;
  language: 'en' | 'ms';
  verdict: VerdictType;
  confidence: number;
  claimed_value?: number | null;
  recovered_value?: number | null;
  recovered_unit?: string | null;
  relative_error?: number | null;
  detected_trap: string;
  explanation: string;
  explanation_ms?: string | null;
  frame: NumericFrame;
  retrieved_tables: RetrievalCandidate[];
  selected_table?: TableMetadata | null;
  executions: ExecutionResult[];
  dual_agreement: boolean;
  framing_checks: FramingCheckResult[];
  calibration?: CalibrationBreakdown | null;
  chart_title?: string | null;
  chart_unit?: string | null;
  chart_series: ChartSeriesPoint[];
  tokens_used: number;
  latency_ms: number;
  notebook_available: boolean;
}

export interface BenchmarkClaim {
  claim_id: string;
  claim_text: string;
  language: 'en' | 'ms';
  source_type: string;
  source_outlet: string;
  published_date: string;
  split: 'pre_2024' | 'post_cutoff_2025';
  gold_verdict: VerdictType;
  gold_number?: number | null;
  gold_unit?: string | null;
  gold_table_id?: string | null;
  gold_frame: Record<string, unknown>;
  gold_code: string;
  trap_type: string;
  parent_claim_id?: string | null;
  explanation: string;
  annotator_1: VerdictType;
  annotator_2: VerdictType;
}

export interface SystemMetrics {
  system_key: string;
  system_label: string;
  n_claims: number;
  macro_f1: number;
  accuracy: number;
  exact_number_recovery: number;
  recall_at_1: number;
  recall_at_3: number;
  recall_at_5: number;
  ece: number;
  brier: number;
  abstention_precision: number;
  abstention_recall: number;
  avg_tokens: number;
  avg_latency_ms: number;
  per_verdict: Record<string, { count: number; accuracy: number; f1: number }>;
  by_trap: Record<string, { count: number; accuracy: number }>;
  by_language: Record<string, { count: number; accuracy: number; macro_f1: number }>;
  by_split: Record<string, { count: number; accuracy: number; macro_f1: number }>;
  reliability_diagram: Array<{
    bin_label: string;
    bin_mid: number;
    count: number;
    avg_confidence: number;
    empirical_accuracy: number;
    gap: number;
  }>;
  selective_curve: Array<{ coverage: number; selective_accuracy: number }>;
}

export interface ExperimentReport {
  generated_at: string;
  benchmark_summary: {
    total_claims: number;
    languages: { en: number; ms: number };
    splits: { pre_2024: number; post_cutoff_2025: number };
    inter_annotator: { cohens_kappa: number; raw_agreement: number; total_claims: number };
  };
  e1_systems: SystemMetrics[];
  e2_oracle: {
    stages: Array<{
      stage: string;
      macro_f1: number;
      accuracy: number;
      exact_number_recovery: number;
      error_rate: number;
    }>;
  };
  e5_ablations: SystemMetrics[];
  statistics: {
    friedman: { statistic: number; p_value: number; n_systems: number; significant_0_05: boolean };
    pairwise_vs_statcheck: Array<{
      baseline_key: string;
      baseline_label: string;
      accuracy_diff_pp: number;
      bootstrap_ci_95: [number, number];
      mcnemar_a_wins: number;
      mcnemar_b_wins: number;
      mcnemar_p_value: number;
      holm_adjusted_p: number;
      significant_0_05: boolean;
    }>;
  };
  hypotheses: Array<{
    id: string;
    statement: string;
    observed: string;
    supported: boolean;
  }>;
}
