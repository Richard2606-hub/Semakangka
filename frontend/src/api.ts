import type { BenchmarkClaim, ExperimentReport, TableMetadata, VerificationResult } from './types';

const API_BASE = '/api';

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  const res = await fetch(`${API_BASE}${path}`, {
    headers: { 'Content-Type': 'application/json', ...(init?.headers || {}) },
    ...init,
  });
  if (!res.ok) {
    const text = await res.text();
    throw new Error(text || `HTTP ${res.status}`);
  }
  return res.json() as Promise<T>;
}

export const api = {
  health: () =>
    request<{
      status: string;
      version: string;
      tables_count: number;
      benchmark_claims_count: number;
      llm_provider: string;
      llm_external_active: boolean;
    }>('/health'),

  verify: (payload: {
    claim_text: string;
    method?: string;
    use_typed_helpers?: boolean;
    use_dual_computation?: boolean;
    use_framing_checks?: boolean;
    use_calibrator?: boolean;
    abstention_threshold?: number;
    oracle_table_id?: string | null;
  }) =>
    request<VerificationResult>('/verify', {
      method: 'POST',
      body: JSON.stringify(payload),
    }),

  compare: (claim_text: string, methods?: string[]) =>
    request<{ claim_text: string; comparisons: VerificationResult[] }>('/compare', {
      method: 'POST',
      body: JSON.stringify({ claim_text, methods }),
    }),

  notebookUrl: (verificationId: string) => `${API_BASE}/verify/${verificationId}/notebook`,

  getMarkdown: (verificationId: string) =>
    request<{ verification_id: string; markdown: string }>(`/verify/${verificationId}/markdown`),

  listCatalogue: (params?: { source?: string; domain?: string; search?: string }) => {
    const qs = new URLSearchParams();
    if (params?.source) qs.set('source', params.source);
    if (params?.domain) qs.set('domain', params.domain);
    if (params?.search) qs.set('search', params.search);
    const suffix = qs.toString() ? `?${qs.toString()}` : '';
    return request<{ total: number; domains: string[]; sources: string[]; tables: TableMetadata[] }>(
      `/catalogue${suffix}`
    );
  },

  previewTable: (tableId: string, limit = 60) =>
    request<{ metadata: TableMetadata; columns: string[]; total_rows: number; rows: Record<string, unknown>[] }>(
      `/catalogue/${tableId}?limit=${limit}`
    ),

  uploadTable: async (formData: FormData) => {
    const res = await fetch(`${API_BASE}/catalogue/upload`, {
      method: 'POST',
      body: formData,
    });
    if (!res.ok) throw new Error(await res.text());
    return res.json() as Promise<{ status: string; table: TableMetadata }>;
  },

  listBenchmark: (params?: {
    language?: string;
    verdict?: string;
    trap_type?: string;
    split?: string;
    source_type?: string;
    search?: string;
  }) => {
    const qs = new URLSearchParams();
    if (params) {
      Object.entries(params).forEach(([k, v]) => {
        if (v) qs.set(k, v);
      });
    }
    const suffix = qs.toString() ? `?${qs.toString()}` : '';
    return request<{
      total: number;
      overall_total: number;
      inter_annotator: { cohens_kappa: number; raw_agreement: number; total_claims: number };
      trap_types: string[];
      claims: BenchmarkClaim[];
    }>(`/benchmark${suffix}`);
  },

  perturbClaim: (claim_id: string, perturbation_type: string) =>
    request<{
      base_claim: BenchmarkClaim;
      perturbed_claim: BenchmarkClaim;
      live_verification: VerificationResult;
    }>('/benchmark/perturb', {
      method: 'POST',
      body: JSON.stringify({ claim_id, perturbation_type, run_verification: true }),
    }),

  getExperiments: () => request<ExperimentReport>('/experiments'),

  runExperiments: () => request<ExperimentReport>('/experiments/run', { method: 'POST' }),

  exportDistillation: () =>
    request<{
      output_path: string;
      exported_trajectories: number;
      filtered_out: number;
      retention_rate_pct: number;
      sample_records: unknown[];
      qlora_script: string;
    }>('/distillation/export', { method: 'POST' }),

  listReviews: () =>
    request<{
      total: number;
      summary: Array<{
        method: string;
        count: number;
        avg_accuracy: number;
        avg_transparency: number;
        avg_actionability: number;
        avg_time_saved: number;
        publishable_pct: number;
      }>;
      reviews: Array<Record<string, unknown>>;
    }>('/reviews'),

  submitReview: (payload: Record<string, unknown>) =>
    request<{ status: string; review: Record<string, unknown> }>('/reviews', {
      method: 'POST',
      body: JSON.stringify(payload),
    }),

  getLlmSettings: () =>
    request<{
      provider: string;
      api_base: string;
      model: string;
      has_api_key: boolean;
      is_external: boolean;
    }>('/settings/llm'),

  updateLlmSettings: (payload: { provider: string; api_base: string; api_key: string; model: string }) =>
    request<{ settings: Record<string, unknown>; connection_test: Record<string, unknown> }>('/settings/llm', {
      method: 'POST',
      body: JSON.stringify(payload),
    }),
};
