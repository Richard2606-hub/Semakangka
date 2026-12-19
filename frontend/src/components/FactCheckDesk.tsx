import React, { useEffect, useState } from 'react';
import {
  AlertTriangle,
  ArrowRight,
  Check,
  CheckCircle2,
  Code2,
  Columns3,
  Copy,
  Database,
  Download,
  ExternalLink,
  FileCode2,
  Gauge,
  Layers,
  Loader2,
  Scale,
  Search,
  ShieldCheck,
  Sliders,
  Sparkles,
} from 'lucide-react';
import {
  Bar,
  BarChart,
  CartesianGrid,
  Cell,
  Legend,
  Line,
  LineChart,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts';
import { api } from '../api';
import type { VerificationResult } from '../types';
import { TrapBadge, VerdictBadge } from './VerdictBadge';

const DEMO_CLAIMS = [
  {
    label: 'Viral Cherry-Pick (EN)',
    tag: 'cherry_picked_window',
    text: 'Malaysian food prices surged 40% in the last five years (2020 to 2025).',
  },
  {
    label: 'Pengangguran 2025 (BM)',
    tag: 'direct_lookup',
    text: 'Kadar pengangguran Malaysia menurun kepada 3.0% pada Disember 2025.',
  },
  {
    label: 'OPR Pct vs PP Trap (EN)',
    tag: 'pct_vs_pp',
    text: 'Bank Negara Malaysia hiked the OPR by 1.25% from 2021 to 2023.',
  },
  {
    label: 'Gaji Nominal vs Benar (BM)',
    tag: 'nominal_vs_real',
    text: 'Gaji penengah pekerja sektor formal Malaysia meningkat hampir 19.2% secara benar selepas inflasi dari 2019 hingga 2025.',
  },
  {
    label: 'Road Safety Per-Capita (EN)',
    tag: 'per_capita',
    text: "Selangor is Malaysia's most dangerous state for road fatalities in 2024.",
  },
  {
    label: 'Base-Year Rebase Trap (EN)',
    tag: 'base_year_change',
    text: "Malaysia's Food CPI dropped sharply from 134.8 in 2020 to 118.8 in 2025.",
  },
  {
    label: 'Unverifiable Abstention (EN)',
    tag: 'unverifiable',
    text: "Malaysia's youth cryptocurrency adoption rate jumped 45% in Q1 2026.",
  },
];

interface Props {
  initialClaim?: string;
}

export const FactCheckDesk: React.FC<Props> = ({ initialClaim }) => {
  const [claimText, setClaimText] = useState(
    initialClaim || DEMO_CLAIMS[0].text
  );
  const [mode, setMode] = useState<'single' | 'compare'>('single');
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [result, setResult] = useState<VerificationResult | null>(null);
  const [comparisons, setComparisons] = useState<VerificationResult[]>([]);
  const [showControls, setShowControls] = useState(false);
  const [copiedMd, setCopiedMd] = useState(false);
  const [showRawFrame, setShowRawFrame] = useState(false);

  // Interactive StatCheck-PoT ablation toggles
  const [useHelpers, setUseHelpers] = useState(true);
  const [useDual, setUseDual] = useState(true);
  const [useFraming, setUseFraming] = useState(true);
  const [useCalibrator, setUseCalibrator] = useState(true);
  const [abstentionThreshold, setAbstentionThreshold] = useState(0.42);

  useEffect(() => {
    if (initialClaim) {
      setClaimText(initialClaim);
      runCheck(initialClaim, 'single');
    } else if (!result) {
      runCheck(DEMO_CLAIMS[0].text, 'single');
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [initialClaim]);

  const runCheck = async (overrideClaim?: string, overrideMode?: 'single' | 'compare') => {
    const q = (overrideClaim ?? claimText).trim();
    const activeMode = overrideMode ?? mode;
    if (!q) return;
    setLoading(true);
    setError(null);
    setCopiedMd(false);
    try {
      if (activeMode === 'compare') {
        const resp = await api.compare(q, ['direct_llm', 'text_rag', 'pot_pal', 'statcheck_pot']);
        setComparisons(resp.comparisons);
        const sc = resp.comparisons.find((c) => c.method === 'StatCheck-PoT') || resp.comparisons[resp.comparisons.length - 1];
        setResult(sc);
      } else {
        const res = await api.verify({
          claim_text: q,
          method: 'statcheck_pot',
          use_typed_helpers: useHelpers,
          use_dual_computation: useDual,
          use_framing_checks: useFraming,
          use_calibrator: useCalibrator,
          abstention_threshold: abstentionThreshold,
        });
        setResult(res);
        setComparisons([]);
      }
    } catch (e) {
      setError(e instanceof Error ? e.message : 'Verification failed');
    } finally {
      setLoading(false);
    }
  };

  const handleCopyMarkdown = async () => {
    if (!result) return;
    try {
      const { markdown } = await api.getMarkdown(result.verification_id);
      await navigator.clipboard.writeText(markdown);
      setCopiedMd(true);
      setTimeout(() => setCopiedMd(false), 2500);
    } catch {
      // ignore clipboard errors
    }
  };

  const isRankingChart = result?.frame.comparison_type === 'ranking';
  const hasSecondarySeries = Boolean(result?.chart_series.some((p) => p.secondary_value != null));

  return (
    <div className="space-y-6">
      {/* Claim Input Desk */}
      <section className="editorial-card p-6">
        <div className="flex flex-wrap items-start justify-between gap-4 mb-4">
          <div>
            <div className="inline-flex items-center gap-2 text-xs font-semibold uppercase tracking-wider text-indigo-700 mb-1">
              <Sparkles className="w-3.5 h-3.5" />
              <span>StatCheck-PoT Verification Desk · Bilingual EN / BM</span>
            </div>
            <h1 className="font-serif text-2xl sm:text-3xl font-bold text-slate-900 tracking-tight">
              Check the Numbers Behind the Headline
            </h1>
            <p className="text-sm text-slate-600 mt-1 max-w-2xl">
              Enter any numerical claim from Malaysian or international news. StatCheck-PoT extracts its numeric frame,
              retrieves official OpenDOSM / BNM / World Bank / IMF tables, executes dual-path Python &amp; DuckDB code,
              audits statistical framing traps, and exports a runnable Jupyter notebook.
            </p>
          </div>

          <div className="flex items-center gap-2 bg-slate-100 p-1 rounded-lg border border-slate-200">
            <button
              onClick={() => setMode('single')}
              className={`px-3 py-1.5 rounded-md text-xs font-semibold flex items-center gap-1.5 transition ${
                mode === 'single' ? 'bg-white text-slate-900 shadow-sm' : 'text-slate-600 hover:text-slate-900'
              }`}
            >
              <ShieldCheck className="w-3.5 h-3.5" />
              StatCheck-PoT
            </button>
            <button
              onClick={() => setMode('compare')}
              className={`px-3 py-1.5 rounded-md text-xs font-semibold flex items-center gap-1.5 transition ${
                mode === 'compare' ? 'bg-white text-slate-900 shadow-sm' : 'text-slate-600 hover:text-slate-900'
              }`}
            >
              <Columns3 className="w-3.5 h-3.5" />
              Side-by-Side vs Baselines
            </button>
          </div>
        </div>

        <div className="relative">
          <textarea
            value={claimText}
            onChange={(e) => setClaimText(e.target.value)}
            rows={2}
            placeholder="Paste a numerical claim in English or Bahasa Melayu..."
            className="w-full rounded-xl border border-slate-300 bg-slate-50/50 px-4 py-3 text-base text-slate-900 focus:bg-white focus:border-indigo-500 focus:ring-2 focus:ring-indigo-100 outline-none transition resize-none"
            onKeyDown={(e) => {
              if (e.key === 'Enter' && (e.metaKey || e.ctrlKey)) {
                runCheck();
              }
            }}
          />
          <div className="flex flex-wrap items-center justify-between gap-3 mt-3">
            <div className="flex items-center gap-2">
              <button
                onClick={() => setShowControls((v) => !v)}
                className="text-xs font-medium text-slate-600 hover:text-slate-900 inline-flex items-center gap-1.5 px-2.5 py-1.5 rounded-lg border border-slate-200 bg-white"
              >
                <Sliders className="w-3.5 h-3.5" />
                {showControls ? 'Hide Pipeline Controls' : 'Pipeline Controls & Ablations'}
              </button>
              <span className="text-[11px] text-slate-400 hidden sm:inline">Ctrl + Enter to verify</span>
            </div>

            <button
              onClick={() => runCheck()}
              disabled={loading || !claimText.trim()}
              className="inline-flex items-center gap-2 px-5 py-2.5 rounded-lg bg-slate-900 hover:bg-slate-800 disabled:opacity-50 text-white text-sm font-semibold shadow-sm transition"
            >
              {loading ? <Loader2 className="w-4 h-4 animate-spin" /> : <Search className="w-4 h-4" />}
              <span>{mode === 'compare' ? 'Compare 4 Systems Live' : 'Verify with Code Sandbox'}</span>
            </button>
          </div>
        </div>

        {/* Pipeline Controls Drawer */}
        {showControls && (
          <div className="mt-4 p-4 rounded-xl bg-slate-50 border border-slate-200 grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-5 gap-3 text-xs">
            <label className="flex items-center gap-2 cursor-pointer">
              <input type="checkbox" checked={useHelpers} onChange={(e) => setUseHelpers(e.target.checked)} className="rounded" />
              <span className="font-medium text-slate-700">Typed Stats Helpers</span>
            </label>
            <label className="flex items-center gap-2 cursor-pointer">
              <input type="checkbox" checked={useDual} onChange={(e) => setUseDual(e.target.checked)} className="rounded" />
              <span className="font-medium text-slate-700">Dual Compute (Py + SQL)</span>
            </label>
            <label className="flex items-center gap-2 cursor-pointer">
              <input type="checkbox" checked={useFraming} onChange={(e) => setUseFraming(e.target.checked)} className="rounded" />
              <span className="font-medium text-slate-700">Counterfactual Framing</span>
            </label>
            <label className="flex items-center gap-2 cursor-pointer">
              <input type="checkbox" checked={useCalibrator} onChange={(e) => setUseCalibrator(e.target.checked)} className="rounded" />
              <span className="font-medium text-slate-700">Logistic Calibrator</span>
            </label>
            <div className="flex flex-col gap-1">
              <span className="font-medium text-slate-700">
                Abstention τ: <strong className="tabular-nums">{abstentionThreshold.toFixed(2)}</strong>
              </span>
              <input
                type="range"
                min={0.2}
                max={0.75}
                step={0.05}
                value={abstentionThreshold}
                onChange={(e) => setAbstentionThreshold(parseFloat(e.target.value))}
              />
            </div>
          </div>
        )}

        {/* Quick Demo Claim Chips */}
        <div className="mt-4 pt-4 border-t border-slate-100">
          <div className="text-[11px] font-semibold uppercase tracking-wider text-slate-500 mb-2">
            Try Live Newsroom Claims &amp; Statistical Traps
          </div>
          <div className="flex flex-wrap gap-2">
            {DEMO_CLAIMS.map((d) => (
              <button
                key={d.label}
                onClick={() => {
                  setClaimText(d.text);
                  runCheck(d.text);
                }}
                className={`text-xs px-3 py-1.5 rounded-full border transition ${
                  claimText === d.text
                    ? 'bg-indigo-50 border-indigo-300 text-indigo-800 font-semibold'
                    : 'bg-white border-slate-200 text-slate-700 hover:border-slate-300 hover:bg-slate-50'
                }`}
              >
                {d.label}
              </button>
            ))}
          </div>
        </div>
      </section>

      {error && (
        <div className="p-4 rounded-xl bg-rose-50 border border-rose-200 text-rose-800 text-sm">
          {error}
        </div>
      )}

      {/* Side-by-Side Comparison Grid (When mode === 'compare') */}
      {comparisons.length > 0 && (
        <section className="editorial-card p-6">
          <div className="flex items-center justify-between mb-4">
            <div>
              <h2 className="font-serif text-xl font-bold text-slate-900">
                Live Head-to-Head: Plain LLM vs Text-RAG vs PoT vs StatCheck-PoT
              </h2>
              <p className="text-xs text-slate-500 mt-0.5">
                Same claim evaluated simultaneously across four architectures — illustrating why code execution + framing checks matter.
              </p>
            </div>
          </div>
          <div className="grid grid-cols-1 md:grid-cols-2 xl:grid-cols-4 gap-4">
            {comparisons.map((c) => {
              const isOurs = c.method === 'StatCheck-PoT';
              return (
                <div
                  key={c.verification_id}
                  onClick={() => setResult(c)}
                  className={`p-4 rounded-xl border cursor-pointer transition ${
                    isOurs
                      ? 'bg-indigo-50/40 border-indigo-300 ring-1 ring-indigo-200'
                      : 'bg-white border-slate-200 hover:border-slate-300'
                  }`}
                >
                  <div className="flex items-center justify-between gap-2 mb-2">
                    <span className={`text-xs font-bold ${isOurs ? 'text-indigo-900' : 'text-slate-700'}`}>
                      {c.method}
                    </span>
                    <span className="text-[11px] font-mono text-slate-500 tabular-nums">
                      {(c.confidence * 100).toFixed(0)}% conf
                    </span>
                  </div>
                  <div className="mb-3">
                    <VerdictBadge verdict={c.verdict} size="sm" />
                  </div>
                  <div className="text-xs space-y-1.5 text-slate-600 mb-3">
                    <div className="flex justify-between">
                      <span>Recovered #:</span>
                      <strong className="font-mono text-slate-900 tabular-nums">
                        {c.recovered_value != null ? `${c.recovered_value} ${c.recovered_unit || ''}` : 'N/A'}
                      </strong>
                    </div>
                    <div className="flex justify-between">
                      <span>Table Used:</span>
                      <span className="font-mono text-[11px] truncate max-w-[130px]" title={c.selected_table?.table_id || 'None'}>
                        {c.selected_table?.table_id || 'None (Memory)'}
                      </span>
                    </div>
                    <div className="flex justify-between">
                      <span>Dual Check:</span>
                      <span>{c.dual_agreement ? 'Verified' : 'No'}</span>
                    </div>
                  </div>
                  <p className="text-xs text-slate-600 line-clamp-3 leading-relaxed">{c.explanation}</p>
                </div>
              );
            })}
          </div>
        </section>
      )}

      {/* Primary StatCheck-PoT Verification Report */}
      {result && (
        <div className="space-y-6">
          {/* Verdict Banner + Metrics + Export */}
          <section className="editorial-card p-6">
            <div className="flex flex-wrap items-start justify-between gap-4 pb-5 border-b border-slate-100">
              <div className="space-y-2">
                <div className="flex flex-wrap items-center gap-2.5">
                  <VerdictBadge verdict={result.verdict} size="lg" language={result.language} />
                  <TrapBadge trap={result.detected_trap} />
                  {result.dual_agreement && (
                    <span className="inline-flex items-center gap-1 px-2.5 py-0.5 rounded-md text-xs font-semibold bg-sky-50 text-sky-800 border border-sky-200">
                      <CheckCircle2 className="w-3.5 h-3.5" />
                      Dual-Path Verified (Py + DuckDB)
                    </span>
                  )}
                </div>
                <p className="text-base text-slate-800 font-medium leading-relaxed max-w-3xl">
                  {result.explanation}
                </p>
                {result.explanation_ms && result.language === 'ms' && (
                  <p className="text-sm text-slate-600 italic">{result.explanation_ms}</p>
                )}
              </div>

              <div className="flex flex-wrap items-center gap-2">
                {result.notebook_available && (
                  <a
                    href={api.notebookUrl(result.verification_id)}
                    download
                    className="inline-flex items-center gap-1.5 px-3.5 py-2 rounded-lg bg-indigo-600 hover:bg-indigo-700 text-white text-xs font-semibold shadow-sm transition"
                  >
                    <Download className="w-3.5 h-3.5" />
                    Download Runnable Notebook (.ipynb)
                  </a>
                )}
                <button
                  onClick={handleCopyMarkdown}
                  className="inline-flex items-center gap-1.5 px-3.5 py-2 rounded-lg bg-white hover:bg-slate-50 border border-slate-300 text-slate-700 text-xs font-semibold transition"
                >
                  {copiedMd ? <Check className="w-3.5 h-3.5 text-emerald-600" /> : <Copy className="w-3.5 h-3.5" />}
                  {copiedMd ? 'Copied CMS Markdown' : 'Copy Editorial Card'}
                </button>
              </div>
            </div>

            {/* KPI Strip */}
            <div className="grid grid-cols-2 sm:grid-cols-4 gap-4 pt-5">
              <div className="p-3.5 rounded-lg bg-slate-50 border border-slate-200/80">
                <div className="text-[11px] font-semibold uppercase tracking-wider text-slate-500">Claimed Figure</div>
                <div className="text-xl font-bold font-mono text-slate-900 mt-1 tabular-nums">
                  {result.claimed_value != null ? `${result.claimed_value.toLocaleString()} ${result.frame.unit}` : 'Directional'}
                </div>
              </div>
              <div className="p-3.5 rounded-lg bg-indigo-50/60 border border-indigo-200/80">
                <div className="text-[11px] font-semibold uppercase tracking-wider text-indigo-700">Official Verified</div>
                <div className="text-xl font-bold font-mono text-indigo-950 mt-1 tabular-nums">
                  {result.recovered_value != null
                    ? `${result.recovered_value.toLocaleString()} ${result.recovered_unit || ''}`
                    : 'Abstained'}
                </div>
              </div>
              <div className="p-3.5 rounded-lg bg-slate-50 border border-slate-200/80">
                <div className="text-[11px] font-semibold uppercase tracking-wider text-slate-500">Calibrated Confidence</div>
                <div className="flex items-center gap-2 mt-1">
                  <span className="text-xl font-bold font-mono text-slate-900 tabular-nums">
                    {(result.confidence * 100).toFixed(1)}%
                  </span>
                  <div className="flex-1 h-2 bg-slate-200 rounded-full overflow-hidden">
                    <div
                      className="h-full bg-indigo-600 rounded-full"
                      style={{ width: `${Math.min(100, result.confidence * 100)}%` }}
                    />
                  </div>
                </div>
              </div>
              <div className="p-3.5 rounded-lg bg-slate-50 border border-slate-200/80">
                <div className="text-[11px] font-semibold uppercase tracking-wider text-slate-500">Execution Cost</div>
                <div className="text-sm font-mono font-semibold text-slate-900 mt-1.5 tabular-nums">
                  {result.latency_ms.toFixed(1)} ms · ~{result.tokens_used} tok
                </div>
                <div className="text-[11px] text-slate-500 truncate mt-0.5">
                  {result.selected_table?.source || 'No table linked'}
                </div>
              </div>
            </div>
          </section>

          {/* Evidence Chart + Counterfactual Framing Checks */}
          <div className="grid grid-cols-1 lg:grid-cols-12 gap-6">
            {result.chart_series.length > 0 && (
              <section className="editorial-card p-6 lg:col-span-7">
                <div className="flex items-start justify-between gap-2 mb-4">
                  <div>
                    <div className="text-[11px] font-semibold uppercase tracking-wider text-slate-500">
                      Official Statistical Series
                    </div>
                    <h3 className="font-serif text-lg font-bold text-slate-900">
                      {result.chart_title}
                    </h3>
                  </div>
                  {result.selected_table?.source_url && (
                    <a
                      href={result.selected_table.source_url}
                      target="_blank"
                      rel="noreferrer"
                      className="text-xs text-indigo-700 hover:underline inline-flex items-center gap-1 shrink-0"
                    >
                      Source <ExternalLink className="w-3 h-3" />
                    </a>
                  )}
                </div>

                <div className="h-64 w-full">
                  <ResponsiveContainer width="100%" height="100%">
                    {isRankingChart ? (
                      <BarChart data={result.chart_series} margin={{ top: 8, right: 16, left: 4, bottom: 28 }}>
                        <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
                        <XAxis dataKey="period" tick={{ fontSize: 11 }} angle={-28} textAnchor="end" interval={0} />
                        <YAxis tick={{ fontSize: 11 }} />
                        <Tooltip />
                        <Bar dataKey="value" name={result.frame.quantity} radius={[4, 4, 0, 0]}>
                          {result.chart_series.map((entry, idx) => (
                            <Cell key={idx} fill={entry.in_claimed_window ? '#d97706' : '#1e3a8a'} />
                          ))}
                        </Bar>
                      </BarChart>
                    ) : (
                      <LineChart data={result.chart_series} margin={{ top: 8, right: 16, left: 4, bottom: 8 }}>
                        <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
                        <XAxis dataKey="period" tick={{ fontSize: 11 }} />
                        <YAxis tick={{ fontSize: 11 }} domain={['auto', 'auto']} />
                        <Tooltip />
                        <Legend wrapperStyle={{ fontSize: 12 }} />
                        <Line
                          type="monotone"
                          dataKey="value"
                          name={hasSecondarySeries ? 'Real (Constant 2015)' : result.frame.quantity}
                          stroke="#1e3a8a"
                          strokeWidth={2.5}
                          dot={(props: { cx?: number; cy?: number; payload?: { in_claimed_window?: boolean } }) => (
                            <circle
                              key={`${props.cx}-${props.cy}`}
                              cx={props.cx}
                              cy={props.cy}
                              r={props.payload?.in_claimed_window ? 5 : 3}
                              fill={props.payload?.in_claimed_window ? '#d97706' : '#1e3a8a'}
                              stroke="#fff"
                              strokeWidth={1.5}
                            />
                          )}
                        />
                        {hasSecondarySeries && (
                          <Line
                            type="monotone"
                            dataKey="secondary_value"
                            name="Nominal (Current Prices)"
                            stroke="#dc2626"
                            strokeWidth={2}
                            strokeDasharray="5 4"
                            dot={{ r: 3 }}
                          />
                        )}
                      </LineChart>
                    )}
                  </ResponsiveContainer>
                </div>
                <div className="mt-2 flex items-center gap-4 text-[11px] text-slate-500">
                  <span className="inline-flex items-center gap-1.5">
                    <span className="w-2.5 h-2.5 rounded-full bg-amber-600 inline-block" />
                    Claimed entity / window
                  </span>
                  <span className="inline-flex items-center gap-1.5">
                    <span className="w-2.5 h-2.5 rounded-full bg-blue-900 inline-block" />
                    Full official context ({result.chart_unit})
                  </span>
                </div>
              </section>
            )}

            {/* Counterfactual Framing Checks */}
            <section className={`editorial-card p-6 ${result.chart_series.length > 0 ? 'lg:col-span-5' : 'lg:col-span-12'}`}>
              <div className="flex items-center gap-2 mb-3">
                <Scale className="w-4 h-4 text-amber-700" />
                <h3 className="font-serif text-lg font-bold text-slate-900">
                  Counterfactual Framing Audit
                </h3>
              </div>
              <p className="text-xs text-slate-500 mb-4">
                Tests alternative windows, real vs nominal prices, percent vs pp, base-year shifts, and per-capita normalization.
              </p>

              {result.framing_checks.length === 0 ? (
                <div className="p-4 rounded-lg bg-slate-50 border border-slate-200 text-xs text-slate-600">
                  No counterfactual framing traps triggered for this claim.
                </div>
              ) : (
                <div className="space-y-3">
                  {result.framing_checks.map((fc, idx) => (
                    <div
                      key={idx}
                      className={`p-3.5 rounded-lg border text-xs ${
                        fc.triggered
                          ? 'bg-amber-50/90 border-amber-300 text-amber-950'
                          : 'bg-emerald-50/50 border-emerald-200 text-emerald-950'
                      }`}
                    >
                      <div className="flex items-center justify-between gap-2 mb-1">
                        <span className="font-bold uppercase tracking-wide flex items-center gap-1.5">
                          {fc.triggered ? (
                            <AlertTriangle className="w-3.5 h-3.5 text-amber-700" />
                          ) : (
                            <CheckCircle2 className="w-3.5 h-3.5 text-emerald-700" />
                          )}
                          {fc.check_type.replace(/_/g, ' ')}
                        </span>
                        <span className="font-mono text-[11px] font-semibold">
                          {fc.triggered ? 'TRIGGERED' : 'CLEAR'}
                        </span>
                      </div>
                      <p className="leading-relaxed">{fc.summary}</p>
                    </div>
                  ))}
                </div>
              )}

              {/* Calibration Feature Strip */}
              {result.calibration && (
                <div className="mt-5 pt-4 border-t border-slate-100">
                  <div className="flex items-center gap-1.5 text-xs font-semibold text-slate-700 mb-2.5">
                    <Gauge className="w-3.5 h-3.5 text-indigo-600" />
                    Calibration Signals (Threshold τ = {result.calibration.abstention_threshold})
                  </div>
                  <div className="space-y-1.5">
                    {Object.entries(result.calibration.features).map(([k, v]) => (
                      <div key={k} className="flex items-center gap-2 text-[11px]">
                        <span className="w-32 text-slate-600 capitalize">{k.replace(/_/g, ' ')}</span>
                        <div className="flex-1 h-1.5 bg-slate-100 rounded-full overflow-hidden">
                          <div className="h-full bg-slate-700 rounded-full" style={{ width: `${Math.min(100, v * 100)}%` }} />
                        </div>
                        <span className="w-10 text-right font-mono text-slate-700 tabular-nums">{v.toFixed(2)}</span>
                      </div>
                    ))}
                  </div>
                </div>
              )}
            </section>
          </div>

          {/* Step-by-Step Auditable Pipeline: Frame + Retrieval + Dual Sandbox */}
          <div className="grid grid-cols-1 lg:grid-cols-12 gap-6">
            {/* Step 1: Numeric Frame */}
            <section className="editorial-card p-5 lg:col-span-5">
              <div className="flex items-center justify-between mb-3">
                <div className="flex items-center gap-2">
                  <Layers className="w-4 h-4 text-indigo-700" />
                  <h3 className="font-semibold text-sm text-slate-900">Stage 1 · Extracted Numeric Frame</h3>
                </div>
                <button
                  onClick={() => setShowRawFrame((v) => !v)}
                  className="text-[11px] font-mono text-indigo-700 hover:underline"
                >
                  {showRawFrame ? 'Badges' : 'Raw JSON'}
                </button>
              </div>
              {showRawFrame ? (
                <pre className="code-surface max-h-64">{JSON.stringify(result.frame, null, 2)}</pre>
              ) : (
                <dl className="grid grid-cols-2 gap-2.5 text-xs">
                  {[
                    ['Language', result.frame.language.toUpperCase()],
                    ['Domain', result.frame.metric_domain],
                    ['Indicator', result.frame.quantity],
                    ['Entity', result.frame.entity],
                    ['Period', `${result.frame.period_start || '—'} → ${result.frame.period_end || '—'}`],
                    ['Comparison', result.frame.comparison_type],
                    ['Price Basis', result.frame.price_basis],
                    ['Base Year / Per-Capita', `${result.frame.base_year || '—'} / ${result.frame.is_per_capita ? 'Yes' : 'No'}`],
                  ].map(([k, v]) => (
                    <div key={k} className="p-2.5 rounded-lg bg-slate-50 border border-slate-100">
                      <dt className="text-[10px] uppercase tracking-wider text-slate-500">{k}</dt>
                      <dd className="font-mono font-semibold text-slate-900 mt-0.5 truncate" title={String(v)}>
                        {v}
                      </dd>
                    </div>
                  ))}
                </dl>
              )}
            </section>

            {/* Step 2: Metadata-Aware Table Retrieval */}
            <section className="editorial-card p-5 lg:col-span-7">
              <div className="flex items-center gap-2 mb-3">
                <Database className="w-4 h-4 text-indigo-700" />
                <h3 className="font-semibold text-sm text-slate-900">
                  Stage 2 · Metadata-Aware Table Retrieval (Top Candidates)
                </h3>
              </div>
              {result.retrieved_tables.length === 0 ? (
                <p className="text-xs text-slate-500">No table retrieval performed for this baseline.</p>
              ) : (
                <div className="space-y-2.5">
                  {result.retrieved_tables.slice(0, 4).map((cand, i) => {
                    const isSelected = result.selected_table?.table_id === cand.table.table_id;
                    return (
                      <div
                        key={cand.table.table_id}
                        className={`p-3 rounded-lg border text-xs ${
                          isSelected ? 'bg-indigo-50/50 border-indigo-300' : 'bg-white border-slate-200'
                        }`}
                      >
                        <div className="flex items-start justify-between gap-2">
                          <div>
                            <div className="font-semibold text-slate-900 flex items-center gap-1.5">
                              <span className="font-mono text-[11px] text-slate-400">#{i + 1}</span>
                              <span>{cand.table.title}</span>
                              {isSelected && (
                                <span className="px-1.5 py-0.5 text-[10px] rounded bg-indigo-600 text-white font-semibold">
                                  SELECTED
                                </span>
                              )}
                            </div>
                            <div className="text-[11px] text-slate-500 mt-0.5">
                              {cand.table.source} · {cand.table.period_start}–{cand.table.period_end} · {cand.table.units}
                            </div>
                          </div>
                          <span className="font-mono font-bold text-indigo-800 tabular-nums">
                            {(cand.combined_score * 100).toFixed(0)}%
                          </span>
                        </div>
                        <div className="mt-2 flex flex-wrap gap-1.5">
                          <span className="px-2 py-0.5 rounded bg-slate-100 text-[10px] font-mono">
                            Bi-Enc: {cand.bi_encoder_score.toFixed(2)}
                          </span>
                          <span className="px-2 py-0.5 rounded bg-slate-100 text-[10px] font-mono">
                            Period: {cand.period_match.toFixed(2)}
                          </span>
                          <span className="px-2 py-0.5 rounded bg-slate-100 text-[10px] font-mono">
                            Entity: {cand.entity_match.toFixed(2)}
                          </span>
                          <span className="px-2 py-0.5 rounded bg-slate-100 text-[10px] font-mono">
                            BaseYr: {cand.base_year_match.toFixed(2)}
                          </span>
                        </div>
                      </div>
                    );
                  })}
                </div>
              )}
            </section>
          </div>

          {/* Step 3: Dual Sandbox Execution */}
          {result.executions.length > 0 && (
            <section className="editorial-card p-6">
              <div className="flex flex-wrap items-center justify-between gap-2 mb-4">
                <div className="flex items-center gap-2">
                  <Code2 className="w-4 h-4 text-indigo-700" />
                  <h3 className="font-serif text-lg font-bold text-slate-900">
                    Stage 3 · Isolated Dual-Path Code Execution Sandbox
                  </h3>
                </div>
                <span className="text-xs text-slate-500">
                  AST-validated · Network-isolated · Read-only DuckDB + Pandas Typed Helpers
                </span>
              </div>
              <div className="grid grid-cols-1 lg:grid-cols-2 gap-4">
                {result.executions.map((ex, i) => (
                  <div key={i} className="rounded-xl border border-slate-200 overflow-hidden bg-slate-50/40">
                    <div className="px-4 py-2.5 bg-slate-100 border-b border-slate-200 flex items-center justify-between text-xs">
                      <span className="font-semibold text-slate-800 flex items-center gap-1.5">
                        <FileCode2 className="w-3.5 h-3.5 text-indigo-700" />
                        {ex.path_name}
                      </span>
                      <div className="flex items-center gap-2 font-mono">
                        <span className={ex.success ? 'text-emerald-700 font-bold' : 'text-rose-700 font-bold'}>
                          {ex.success ? `= ${ex.computed_value} ${ex.computed_unit || ''}` : 'ERROR'}
                        </span>
                        <span className="text-slate-400">({ex.runtime_ms} ms)</span>
                      </div>
                    </div>
                    <div className="p-3 space-y-2">
                      <pre className="code-surface">{ex.code}</pre>
                      {ex.stdout && (
                        <div className="px-3 py-2 rounded-md bg-emerald-950/95 text-emerald-200 font-mono text-[11px] overflow-x-auto">
                          <span className="text-emerald-400 mr-2">stdout <ArrowRight className="w-3 h-3 inline" /></span>
                          {ex.stdout}
                        </div>
                      )}
                      {ex.stderr && (
                        <div className="px-3 py-2 rounded-md bg-rose-950 text-rose-200 font-mono text-[11px]">
                          {ex.stderr}
                        </div>
                      )}
                    </div>
                  </div>
                ))}
              </div>
            </section>
          )}
        </div>
      )}
    </div>
  );
};
