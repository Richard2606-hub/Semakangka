import React, { useEffect, useState } from 'react';
import {
  Award,
  CheckCircle2,
  Cpu,
  Loader2,
  RefreshCw,
  Terminal,
  XCircle,
} from 'lucide-react';
import {
  Bar,
  BarChart,
  CartesianGrid,
  Legend,
  Line,
  LineChart,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts';
import { api } from '../api';
import type { ExperimentReport } from '../types';
import { TRAP_LABELS } from './VerdictBadge';

const formatP = (p: number) => (p < 0.0001 ? '< 0.0001' : p.toFixed(4));

const SHORT_SYS_HEADER: Record<string, string> = {
  direct_llm: 'Direct LLM',
  text_rag: 'Text-RAG',
  table_in_prompt: 'Table-Prompt',
  pot_pal: 'PoT / PAL',
  react_agent: 'ReAct',
  self_consistency_pot: 'SC-PoT (k=5)',
  statcheck_pot: 'StatCheck-PoT',
};

export const ExperimentsDashboard: React.FC = () => {
  const [report, setReport] = useState<ExperimentReport | null>(null);
  const [loading, setLoading] = useState(true);
  const [running, setRunning] = useState(false);
  const [distillInfo, setDistillInfo] = useState<{
    output_path: string;
    exported_trajectories: number;
    retention_rate_pct: number;
    qlora_script: string;
  } | null>(null);
  const [exportingDistill, setExportingDistill] = useState(false);

  useEffect(() => {
    api
      .getExperiments()
      .then(setReport)
      .finally(() => setLoading(false));
  }, []);

  const handleRerun = async () => {
    setRunning(true);
    try {
      const fresh = await api.runExperiments();
      setReport(fresh);
    } finally {
      setRunning(false);
    }
  };

  const handleExportDistill = async () => {
    setExportingDistill(true);
    try {
      const info = await api.exportDistillation();
      setDistillInfo(info);
    } finally {
      setExportingDistill(false);
    }
  };

  if (loading || !report) {
    return (
      <div className="editorial-card p-12 text-center text-sm text-slate-600 flex items-center justify-center gap-2">
        <Loader2 className="w-4 h-4 animate-spin" />
        Loading SemakAngka research evaluation suite (E1–E6)...
      </div>
    );
  }

  const statcheckSys = report.e1_systems.find((s) => s.system_key === 'statcheck_pot')!;
  const directSys = report.e1_systems.find((s) => s.system_key === 'direct_llm')!;
  const potSys = report.e1_systems.find((s) => s.system_key === 'pot_pal')!;

  const allTrapKeys = Object.keys(statcheckSys.by_trap);

  // Language & Cutoff E6 dataset
  const e6SplitData = report.e1_systems.map((s) => ({
    name: s.system_label.replace(' (Ours)', ''),
    'Pre-2024': s.by_split.pre_2024?.accuracy || 0,
    'Post-Cutoff 2025+': s.by_split.post_cutoff_2025?.accuracy || 0,
    English: s.by_language.en?.accuracy || 0,
    'Bahasa Melayu': s.by_language.ms?.accuracy || 0,
  }));

  return (
    <div className="space-y-6">
      {/* Masthead */}
      <div className="editorial-card p-6 flex flex-wrap items-center justify-between gap-4">
        <div>
          <div className="text-xs font-semibold uppercase tracking-wider text-indigo-700">
            Research Track Evaluation · UCCD3094 Pre-Registered Metrics
          </div>
          <h2 className="font-serif text-2xl font-bold text-slate-900">
            Experiments E1–E6, Statistical Tests &amp; Hypothesis Scorecard
          </h2>
          <p className="text-xs text-slate-500 mt-1">
            Evaluated on {report.benchmark_summary.total_claims} bilingual claims (EN={report.benchmark_summary.languages.en},
            BM={report.benchmark_summary.languages.ms}; Pre-2024={report.benchmark_summary.splits.pre_2024},
            Post-2025={report.benchmark_summary.splits.post_cutoff_2025}) · Cohen&apos;s κ ={' '}
            <strong className="font-mono">{report.benchmark_summary.inter_annotator.cohens_kappa}</strong>
          </p>
        </div>
        <button
          onClick={handleRerun}
          disabled={running}
          className="inline-flex items-center gap-2 px-4 py-2 rounded-lg bg-slate-900 hover:bg-slate-800 disabled:opacity-50 text-white text-xs font-semibold transition"
        >
          {running ? <Loader2 className="w-3.5 h-3.5 animate-spin" /> : <RefreshCw className="w-3.5 h-3.5" />}
          {running ? 'Executing Live Benchmark...' : 'Re-Run All Experiments Live'}
        </button>
      </div>

      {/* Hypothesis Scorecard H1–H6 */}
      <section className="editorial-card p-6">
        <div className="flex items-center gap-2 mb-4">
          <Award className="w-4 h-4 text-indigo-700" />
          <h3 className="font-serif text-lg font-bold text-slate-900">Pre-Registered Hypothesis Scorecard (H1–H6)</h3>
        </div>
        <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-3 gap-3.5">
          {report.hypotheses.map((h) => (
            <div
              key={h.id}
              className={`p-4 rounded-xl border text-xs ${
                h.supported ? 'bg-emerald-50/50 border-emerald-200' : 'bg-amber-50/50 border-amber-200'
              }`}
            >
              <div className="flex items-center justify-between mb-1.5">
                <span className="font-mono font-bold text-sm text-slate-900">{h.id}</span>
                <span
                  className={`inline-flex items-center gap-1 px-2 py-0.5 rounded-full text-[10px] font-bold ${
                    h.supported ? 'bg-emerald-100 text-emerald-800' : 'bg-amber-100 text-amber-800'
                  }`}
                >
                  {h.supported ? <CheckCircle2 className="w-3 h-3" /> : <XCircle className="w-3 h-3" />}
                  {h.supported ? 'SUPPORTED' : 'PARTIAL'}
                </span>
              </div>
              <p className="text-slate-700 leading-snug mb-2">{h.statement}</p>
              <div className="font-mono text-[11px] font-semibold text-slate-900 bg-white/80 px-2.5 py-1.5 rounded border border-slate-200/70">
                {h.observed}
              </div>
            </div>
          ))}
        </div>
      </section>

      {/* E1: Main Baselines vs StatCheck-PoT */}
      <section className="editorial-card p-6 space-y-5">
        <div>
          <h3 className="font-serif text-lg font-bold text-slate-900">
            Experiment E1 &amp; E4 · All 6 Baselines vs StatCheck-PoT
          </h3>
          <p className="text-xs text-slate-500">
            Verdict Macro-F1, Exact-Number Recovery (within 1% tolerance), Retrieval Recall@1, Expected Calibration Error (ECE ↓), and Brier Score (↓).
          </p>
        </div>

        <div className="h-72 w-full">
          <ResponsiveContainer width="100%" height="100%">
            <BarChart data={report.e1_systems} margin={{ top: 8, right: 16, left: 0, bottom: 12 }}>
              <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
              <XAxis dataKey="system_label" tick={{ fontSize: 11 }} />
              <YAxis domain={[0, 100]} tick={{ fontSize: 11 }} />
              <Tooltip />
              <Legend wrapperStyle={{ fontSize: 12 }} />
              <Bar dataKey="macro_f1" name="Verdict Macro-F1 (%)" fill="#1e3a8a" radius={[4, 4, 0, 0]} />
              <Bar dataKey="exact_number_recovery" name="Exact-Number Recovery (%)" fill="#0d9488" radius={[4, 4, 0, 0]} />
              <Bar dataKey="recall_at_1" name="Table Recall@1 (%)" fill="#d97706" radius={[4, 4, 0, 0]} />
            </BarChart>
          </ResponsiveContainer>
        </div>

        <div className="overflow-x-auto border border-slate-200 rounded-xl">
          <table className="min-w-full text-xs text-left tabular-nums">
            <thead className="bg-slate-50 text-slate-600 text-[10px] uppercase tracking-wider">
              <tr>
                <th className="px-3 py-2.5 border-b">System</th>
                <th className="px-3 py-2.5 border-b text-right">Macro-F1</th>
                <th className="px-3 py-2.5 border-b text-right">Accuracy</th>
                <th className="px-3 py-2.5 border-b text-right">Exact # (1%)</th>
                <th className="px-3 py-2.5 border-b text-right">Recall@1</th>
                <th className="px-3 py-2.5 border-b text-right">ECE ↓</th>
                <th className="px-3 py-2.5 border-b text-right">Brier ↓</th>
                <th className="px-3 py-2.5 border-b text-right">Abst. Prec</th>
                <th className="px-3 py-2.5 border-b text-right">Avg Tokens</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-100 font-mono">
              {report.e1_systems.map((s) => {
                const isOurs = s.system_key === 'statcheck_pot';
                return (
                  <tr key={s.system_key} className={isOurs ? 'bg-indigo-50/70 font-bold' : 'hover:bg-slate-50'}>
                    <td className="px-3 py-2.5 font-sans font-semibold text-slate-900">{s.system_label}</td>
                    <td className="px-3 py-2.5 text-right text-indigo-900">{s.macro_f1.toFixed(1)}%</td>
                    <td className="px-3 py-2.5 text-right">{s.accuracy.toFixed(1)}%</td>
                    <td className="px-3 py-2.5 text-right">{s.exact_number_recovery.toFixed(1)}%</td>
                    <td className="px-3 py-2.5 text-right">{s.recall_at_1.toFixed(1)}%</td>
                    <td className="px-3 py-2.5 text-right">{s.ece.toFixed(4)}</td>
                    <td className="px-3 py-2.5 text-right">{s.brier.toFixed(4)}</td>
                    <td className="px-3 py-2.5 text-right">{s.abstention_precision.toFixed(1)}%</td>
                    <td className="px-3 py-2.5 text-right text-slate-600">{Math.round(s.avg_tokens)}</td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
      </section>

      {/* E2 (Oracle Substitution) & E5 (Ablations) Side-by-Side */}
      <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
        <section className="editorial-card p-6">
          <h3 className="font-serif text-lg font-bold text-slate-900 mb-1">
            Experiment E2 · Oracle Substitution Attribution
          </h3>
          <p className="text-xs text-slate-500 mb-4">
            Isolating retrieval vs frame extraction vs code execution error across controlled substitutions.
          </p>
          <div className="h-64 w-full">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={report.e2_oracle.stages} layout="vertical" margin={{ top: 4, right: 20, left: 20, bottom: 4 }}>
                <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
                <XAxis type="number" domain={[0, 100]} tick={{ fontSize: 11 }} />
                <YAxis type="category" dataKey="stage" width={155} tick={{ fontSize: 10 }} />
                <Tooltip />
                <Bar dataKey="macro_f1" name="Macro-F1 (%)" fill="#4338ca" radius={[0, 4, 4, 0]} />
              </BarChart>
            </ResponsiveContainer>
          </div>
        </section>

        <section className="editorial-card p-6">
          <h3 className="font-serif text-lg font-bold text-slate-900 mb-1">
            Experiment E5 · StatCheck-PoT Ablation Study
          </h3>
          <p className="text-xs text-slate-500 mb-4">
            Impact of removing Typed Helpers, Dual Computation, Counterfactual Framing Checks, and Logistic Calibration vs Distilled 7B.
          </p>
          <div className="h-64 w-full">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={report.e5_ablations} margin={{ top: 8, right: 16, left: 0, bottom: 20 }}>
                <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
                <XAxis dataKey="system_label" tick={{ fontSize: 10 }} angle={-15} textAnchor="end" interval={0} />
                <YAxis domain={[0, 100]} tick={{ fontSize: 11 }} />
                <Tooltip />
                <Legend wrapperStyle={{ fontSize: 11 }} />
                <Bar dataKey="macro_f1" name="Macro-F1 (%)" fill="#1e3a8a" radius={[4, 4, 0, 0]} />
                <Bar dataKey="accuracy" name="Accuracy (%)" fill="#10b981" radius={[4, 4, 0, 0]} />
              </BarChart>
            </ResponsiveContainer>
          </div>
        </section>
      </div>

      {/* E3: Trap-Type Accuracy Heatmap Matrix */}
      <section className="editorial-card p-6">
        <h3 className="font-serif text-lg font-bold text-slate-900 mb-1">
          Experiment E3 · Statistical Trap Accuracy Matrix (RQ2 &amp; H4)
        </h3>
        <p className="text-xs text-slate-500 mb-4">
          Accuracy (%) per statistical trap category across systems. Notice how standard code agents fail on framing traps until counterfactual checks are added.
        </p>
        <div className="overflow-x-auto border border-slate-200 rounded-xl">
          <table className="min-w-full text-xs text-left tabular-nums">
            <thead className="bg-slate-50 text-slate-600 text-[10px] uppercase">
              <tr>
                <th className="px-3 py-2.5 border-b">Trap Category</th>
                <th className="px-2 py-2.5 border-b text-center">n</th>
                {report.e1_systems.map((s) => (
                  <th key={s.system_key} className="px-2 py-2.5 border-b text-right whitespace-nowrap">
                    {SHORT_SYS_HEADER[s.system_key] || s.system_label}
                  </th>
                ))}
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-100">
              {allTrapKeys.map((tk) => (
                <tr key={tk}>
                  <td className="px-3 py-2 font-medium text-slate-800 whitespace-nowrap">
                    {TRAP_LABELS[tk] || tk}
                  </td>
                  <td className="px-2 py-2 text-center font-mono text-slate-500">
                    {statcheckSys.by_trap[tk]?.count || 0}
                  </td>
                  {report.e1_systems.map((s) => {
                    const val = s.by_trap[tk]?.accuracy ?? 0;
                    const bg =
                      val >= 85
                        ? 'bg-emerald-100/80 text-emerald-900'
                        : val >= 55
                        ? 'bg-amber-50 text-amber-900'
                        : 'bg-rose-50 text-rose-800';
                    return (
                      <td key={s.system_key} className={`px-2.5 py-2 text-right font-mono font-semibold ${bg}`}>
                        {val.toFixed(0)}%
                      </td>
                    );
                  })}
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </section>

      {/* E6 (Pre vs Post Cutoff & Bilingual) + Calibration Curves */}
      <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
        <section className="editorial-card p-6">
          <h3 className="font-serif text-lg font-bold text-slate-900 mb-1">
            Experiment E6 · Temporal Contamination (Pre-2024 vs Post-2025)
          </h3>
          <p className="text-xs text-slate-500 mb-4">
            Direct LLMs suffer sharply on post-cutoff 2025–2026 data (H6), while execution-grounded StatCheck-PoT remains invariant.
          </p>
          <div className="h-64 w-full">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={e6SplitData} margin={{ top: 8, right: 12, left: 0, bottom: 20 }}>
                <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
                <XAxis dataKey="name" tick={{ fontSize: 10 }} angle={-15} textAnchor="end" interval={0} />
                <YAxis domain={[0, 100]} tick={{ fontSize: 11 }} />
                <Tooltip />
                <Legend wrapperStyle={{ fontSize: 11 }} />
                <Bar dataKey="Pre-2024" fill="#64748b" radius={[4, 4, 0, 0]} />
                <Bar dataKey="Post-Cutoff 2025+" fill="#4f46e5" radius={[4, 4, 0, 0]} />
              </BarChart>
            </ResponsiveContainer>
          </div>
        </section>

        <section className="editorial-card p-6">
          <h3 className="font-serif text-lg font-bold text-slate-900 mb-1">
            RQ4 · Selective Accuracy vs Coverage Curve
          </h3>
          <p className="text-xs text-slate-500 mb-4">
            Calibrated StatCheck-PoT (ECE={statcheckSys.ece}) vs PoT/PAL (ECE={potSys.ece}) and Direct LLM (ECE={directSys.ece}).
          </p>
          <div className="h-64 w-full">
            <ResponsiveContainer width="100%" height="100%">
              <LineChart
                data={statcheckSys.selective_curve.map((pt, i) => ({
                  coverage: `${Math.round(pt.coverage * 100)}%`,
                  StatCheckPoT: Math.round(pt.selective_accuracy * 1000) / 10,
                  PoTPAL: Math.round((potSys.selective_curve[i]?.selective_accuracy || 0) * 1000) / 10,
                  DirectLLM: Math.round((directSys.selective_curve[i]?.selective_accuracy || 0) * 1000) / 10,
                }))}
              >
                <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
                <XAxis dataKey="coverage" tick={{ fontSize: 11 }} />
                <YAxis domain={[0, 100]} tick={{ fontSize: 11 }} />
                <Tooltip />
                <Legend wrapperStyle={{ fontSize: 11 }} />
                <Line type="monotone" dataKey="StatCheckPoT" name="StatCheck-PoT" stroke="#1e3a8a" strokeWidth={2.5} />
                <Line type="monotone" dataKey="PoTPAL" name="PoT / PAL" stroke="#d97706" strokeWidth={2} />
                <Line type="monotone" dataKey="DirectLLM" name="Direct LLM" stroke="#dc2626" strokeWidth={2} strokeDasharray="4 4" />
              </LineChart>
            </ResponsiveContainer>
          </div>
        </section>
      </div>

      {/* Statistical Significance & QLoRA Distillation Export */}
      <div className="grid grid-cols-1 lg:grid-cols-12 gap-6">
        <section className="editorial-card p-6 lg:col-span-7">
          <h3 className="font-serif text-lg font-bold text-slate-900 mb-1">
            Statistical Significance (Paired Bootstrap, McNemar, Friedman + Holm)
          </h3>
          <p className="text-xs text-slate-500 mb-4">
            Omnibus Friedman test across all {report.statistics.friedman.n_systems} systems: χ² ={' '}
            <strong className="font-mono text-slate-900">{report.statistics.friedman.statistic}</strong>, p{' '}
            <strong className="font-mono text-emerald-700">{formatP(report.statistics.friedman.p_value)}</strong>.
          </p>
          <div className="overflow-x-auto border border-slate-200 rounded-xl">
            <table className="min-w-full text-xs text-left font-mono tabular-nums">
              <thead className="bg-slate-50 text-slate-600 text-[10px] uppercase font-sans">
                <tr>
                  <th className="px-3 py-2 border-b">StatCheck-PoT vs Baseline</th>
                  <th className="px-3 py-2 border-b text-right">Δ Acc (pp)</th>
                  <th className="px-3 py-2 border-b text-right">95% Bootstrap CI</th>
                  <th className="px-3 py-2 border-b text-right">Holm adj. p</th>
                  <th className="px-3 py-2 border-b text-center">Sig.</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-100">
                {report.statistics.pairwise_vs_statcheck.map((row) => (
                  <tr key={row.baseline_key}>
                    <td className="px-3 py-2 font-sans font-medium text-slate-900">{row.baseline_label}</td>
                    <td className="px-3 py-2 text-right font-bold text-emerald-800">+{row.accuracy_diff_pp}</td>
                    <td className="px-3 py-2 text-right text-slate-600">
                      [{row.bootstrap_ci_95[0]}, {row.bootstrap_ci_95[1]}]
                    </td>
                    <td className="px-3 py-2 text-right">{formatP(row.holm_adjusted_p)}</td>
                    <td className="px-3 py-2 text-center">
                      {row.significant_0_05 ? (
                        <span className="px-1.5 py-0.5 rounded bg-emerald-100 text-emerald-800 text-[10px] font-bold">p&lt;0.05</span>
                      ) : (
                        <span className="text-slate-400">n.s.</span>
                      )}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </section>

        <section className="editorial-card p-6 lg:col-span-5 flex flex-col justify-between space-y-4">
          <div>
            <div className="flex items-center gap-2 mb-1">
              <Cpu className="w-4 h-4 text-indigo-700" />
              <h3 className="font-serif text-lg font-bold text-slate-900">
                Local Newsroom QLoRA Distillation (7B)
              </h3>
            </div>
            <p className="text-xs text-slate-600 leading-relaxed">
              Rejection-samples execution-verified, dual-agreed StatCheck-PoT trajectories into Hugging Face TRL JSONL
              format so newsrooms can fine-tune a local 4-bit QLoRA 7B model on 1×24 GB GPU with zero cloud data leakage.
            </p>
          </div>

          <button
            onClick={handleExportDistill}
            disabled={exportingDistill}
            className="inline-flex items-center justify-center gap-2 px-4 py-2.5 rounded-lg bg-indigo-600 hover:bg-indigo-700 text-white text-xs font-semibold transition"
          >
            {exportingDistill ? <Loader2 className="w-3.5 h-3.5 animate-spin" /> : <Terminal className="w-3.5 h-3.5" />}
            Export Verified QLoRA Dataset &amp; Training Recipe
          </button>

          {distillInfo && (
            <div className="space-y-2 text-xs">
              <div className="p-3 rounded-lg bg-emerald-50 border border-emerald-200 text-emerald-900">
                Exported <strong>{distillInfo.exported_trajectories}</strong> dual-verified trajectories (
                {distillInfo.retention_rate_pct}% retention) to{' '}
                <code className="font-mono text-[10px]">{distillInfo.output_path}</code>.
              </div>
              <pre className="code-surface max-h-44">{distillInfo.qlora_script.slice(0, 900)}...</pre>
            </div>
          )}
        </section>
      </div>
    </div>
  );
};
