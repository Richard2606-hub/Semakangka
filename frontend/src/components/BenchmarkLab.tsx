import React, { useEffect, useState } from 'react';
import { ArrowUpRight, FlaskConical, Loader2, Search, Shuffle, Sparkles } from 'lucide-react';
import { api } from '../api';
import type { BenchmarkClaim, VerificationResult } from '../types';
import { TRAP_LABELS, TrapBadge, VerdictBadge } from './VerdictBadge';

const PERTURB_TYPES = [
  { id: 'changed_number', label: 'Changed Number (+45%) → False' },
  { id: 'pct_vs_pp', label: 'Percent vs Percentage Points → Misleading' },
  { id: 'base_year_change', label: 'Base-Year Swap (2010 vs 2020) → False' },
  { id: 'nominal_vs_real', label: 'Nominal-as-Real Swap → Misleading' },
  { id: 'cherry_picked_window', label: 'Cherry-Picked 5Y Window → Misleading' },
];

interface Props {
  onVerifyInDesk: (claimText: string) => void;
}

export const BenchmarkLab: React.FC<Props> = ({ onVerifyInDesk }) => {
  const [claims, setClaims] = useState<BenchmarkClaim[]>([]);
  const [kappa, setKappa] = useState<{ cohens_kappa: number; raw_agreement: number; total_claims: number } | null>(null);
  const [trapTypes, setTrapTypes] = useState<string[]>([]);

  const [lang, setLang] = useState('');
  const [verdict, setVerdict] = useState('');
  const [trap, setTrap] = useState('');
  const [split, setSplit] = useState('');
  const [search, setSearch] = useState('');

  // Perturbation lab state
  const [selectedBaseId, setSelectedBaseId] = useState('MY-002');
  const [perturbType, setPerturbType] = useState('cherry_picked_window');
  const [perturbing, setPerturbing] = useState(false);
  const [perturbOut, setPerturbOut] = useState<{
    base_claim: BenchmarkClaim;
    perturbed_claim: BenchmarkClaim;
    live_verification: VerificationResult;
  } | null>(null);

  useEffect(() => {
    api
      .listBenchmark({
        language: lang || undefined,
        verdict: verdict || undefined,
        trap_type: trap || undefined,
        split: split || undefined,
        search: search || undefined,
      })
      .then((res) => {
        setClaims(res.claims);
        setKappa(res.inter_annotator);
        setTrapTypes(res.trap_types);
      });
  }, [lang, verdict, trap, split, search]);

  const trueSeedClaims = claims.filter((c) => c.gold_verdict === 'true' && c.source_type !== 'perturbation');

  const runPerturbation = async () => {
    setPerturbing(true);
    try {
      const res = await api.perturbClaim(selectedBaseId, perturbType);
      setPerturbOut(res);
    } finally {
      setPerturbing(false);
    }
  };

  return (
    <div className="space-y-6">
      {/* Header + Kappa */}
      <div className="editorial-card p-6 flex flex-wrap items-center justify-between gap-4">
        <div>
          <div className="text-xs font-semibold uppercase tracking-wider text-indigo-700">
            SemakAngka-MY + QuanTemp-Linked + Controlled Perturbations
          </div>
          <h2 className="font-serif text-2xl font-bold text-slate-900">Bilingual Benchmark &amp; Trap Perturbation Lab</h2>
          <p className="text-sm text-slate-600 mt-0.5">
            Every claim is linked to an official table, double-annotated for Cohen&apos;s κ, labelled by statistical trap,
            and split into pre-2024 vs post-cutoff-2025 splits.
          </p>
        </div>
        {kappa && (
          <div className="flex items-center gap-3">
            <div className="px-4 py-2.5 rounded-xl bg-slate-50 border border-slate-200 text-center">
              <div className="text-[10px] uppercase tracking-wider text-slate-500">Total Claims</div>
              <div className="text-lg font-bold font-mono text-slate-900 tabular-nums">{kappa.total_claims}</div>
            </div>
            <div className="px-4 py-2.5 rounded-xl bg-emerald-50 border border-emerald-200 text-center">
              <div className="text-[10px] uppercase tracking-wider text-emerald-700">Cohen&apos;s κ (2 Annotators)</div>
              <div className="text-lg font-bold font-mono text-emerald-900 tabular-nums">{kappa.cohens_kappa.toFixed(3)}</div>
            </div>
          </div>
        )}
      </div>

      {/* Controlled Perturbation Generator (Section 5 / E3) */}
      <section className="editorial-card p-6 border-indigo-200/80 bg-gradient-to-br from-white to-indigo-50/30">
        <div className="flex items-center gap-2 mb-2">
          <FlaskConical className="w-4 h-4 text-indigo-700" />
          <h3 className="font-serif text-lg font-bold text-slate-900">
            Interactive Controlled Perturbation Generator (E3)
          </h3>
        </div>
        <p className="text-xs text-slate-600 mb-4">
          Pick any verified TRUE claim and inject a minimal statistical trap edit, then run StatCheck-PoT live to verify whether the trap is caught.
        </p>

        <div className="grid grid-cols-1 md:grid-cols-12 gap-3 items-end">
          <div className="md:col-span-5">
            <label className="block text-[11px] font-semibold text-slate-600 mb-1">Base Verified True Claim</label>
            <select
              value={selectedBaseId}
              onChange={(e) => setSelectedBaseId(e.target.value)}
              className="w-full px-3 py-2 text-xs rounded-lg border border-slate-300 bg-white"
            >
              {(trueSeedClaims.length > 0 ? trueSeedClaims : claims.slice(0, 12)).map((c) => (
                <option key={c.claim_id} value={c.claim_id}>
                  [{c.claim_id} · {c.language.toUpperCase()}] {c.claim_text.slice(0, 72)}...
                </option>
              ))}
            </select>
          </div>
          <div className="md:col-span-4">
            <label className="block text-[11px] font-semibold text-slate-600 mb-1">Statistical Trap Perturbation</label>
            <select
              value={perturbType}
              onChange={(e) => setPerturbType(e.target.value)}
              className="w-full px-3 py-2 text-xs rounded-lg border border-slate-300 bg-white"
            >
              {PERTURB_TYPES.map((p) => (
                <option key={p.id} value={p.id}>
                  {p.label}
                </option>
              ))}
            </select>
          </div>
          <div className="md:col-span-3">
            <button
              onClick={runPerturbation}
              disabled={perturbing}
              className="w-full inline-flex items-center justify-center gap-2 px-4 py-2 rounded-lg bg-indigo-600 hover:bg-indigo-700 text-white text-xs font-semibold transition"
            >
              {perturbing ? <Loader2 className="w-3.5 h-3.5 animate-spin" /> : <Shuffle className="w-3.5 h-3.5" />}
              Generate &amp; Test Live
            </button>
          </div>
        </div>

        {perturbOut && (
          <div className="mt-4 grid grid-cols-1 lg:grid-cols-2 gap-4 text-xs">
            <div className="p-4 rounded-xl bg-white border border-slate-200 space-y-2">
              <div className="text-[11px] font-semibold uppercase text-slate-500">Generated Perturbed Variant</div>
              <p className="text-sm font-medium text-slate-900">&ldquo;{perturbOut.perturbed_claim.claim_text}&rdquo;</p>
              <div className="flex flex-wrap gap-2 pt-1">
                <span className="text-[11px] text-slate-500">Expected Gold:</span>
                <VerdictBadge verdict={perturbOut.perturbed_claim.gold_verdict} size="sm" />
                <TrapBadge trap={perturbOut.perturbed_claim.trap_type} />
              </div>
              <p className="text-slate-600">{perturbOut.perturbed_claim.explanation}</p>
            </div>
            <div className="p-4 rounded-xl bg-indigo-50/50 border border-indigo-200 space-y-2">
              <div className="flex items-center justify-between">
                <span className="text-[11px] font-semibold uppercase text-indigo-800 flex items-center gap-1">
                  <Sparkles className="w-3.5 h-3.5" /> StatCheck-PoT Live Output
                </span>
                <span className="font-mono text-[11px] text-indigo-900">
                  {(perturbOut.live_verification.confidence * 100).toFixed(1)}% conf
                </span>
              </div>
              <div className="flex flex-wrap gap-2">
                <VerdictBadge verdict={perturbOut.live_verification.verdict} size="sm" />
                <TrapBadge trap={perturbOut.live_verification.detected_trap} />
              </div>
              <p className="text-slate-800 leading-relaxed">{perturbOut.live_verification.explanation}</p>
              <button
                onClick={() => onVerifyInDesk(perturbOut.perturbed_claim.claim_text)}
                className="text-indigo-700 font-semibold hover:underline inline-flex items-center gap-1 pt-1"
              >
                Inspect full dual-code trace in Desk <ArrowUpRight className="w-3.5 h-3.5" />
              </button>
            </div>
          </div>
        )}
      </section>

      {/* Filter Bar & Benchmark Table */}
      <section className="editorial-card p-5 space-y-4">
        <div className="flex flex-wrap gap-2.5 text-xs">
          <div className="relative flex-1 min-w-[200px]">
            <Search className="w-3.5 h-3.5 text-slate-400 absolute left-3 top-2.5" />
            <input
              value={search}
              onChange={(e) => setSearch(e.target.value)}
              placeholder="Filter claims by keyword or ID..."
              className="w-full pl-8 pr-3 py-2 rounded-lg border border-slate-300 bg-white"
            />
          </div>
          <select value={lang} onChange={(e) => setLang(e.target.value)} className="px-3 py-2 rounded-lg border border-slate-300 bg-white">
            <option value="">All Languages</option>
            <option value="en">English (EN)</option>
            <option value="ms">Bahasa Melayu (BM)</option>
          </select>
          <select value={verdict} onChange={(e) => setVerdict(e.target.value)} className="px-3 py-2 rounded-lg border border-slate-300 bg-white">
            <option value="">All Verdicts</option>
            <option value="true">True</option>
            <option value="misleading">Misleading</option>
            <option value="false">False</option>
            <option value="unverifiable">Unverifiable</option>
          </select>
          <select value={trap} onChange={(e) => setTrap(e.target.value)} className="px-3 py-2 rounded-lg border border-slate-300 bg-white">
            <option value="">All Trap Types</option>
            {trapTypes.map((t) => (
              <option key={t} value={t}>
                {TRAP_LABELS[t] || t}
              </option>
            ))}
          </select>
          <select value={split} onChange={(e) => setSplit(e.target.value)} className="px-3 py-2 rounded-lg border border-slate-300 bg-white">
            <option value="">All Splits</option>
            <option value="pre_2024">Pre-2024</option>
            <option value="post_cutoff_2025">Post-Cutoff (2025–2026)</option>
          </select>
        </div>

        <div className="overflow-x-auto border border-slate-200 rounded-xl">
          <table className="w-full text-xs text-left">
            <thead className="bg-slate-50 text-slate-600 uppercase text-[10px] tracking-wider">
              <tr>
                <th className="px-2.5 py-2.5 border-b">ID / Split</th>
                <th className="px-2.5 py-2.5 border-b">Claim Text &amp; Source</th>
                <th className="px-2.5 py-2.5 border-b">Gold Verdict &amp; Trap</th>
                <th className="px-2.5 py-2.5 border-b">Gold # / Table</th>
                <th className="px-2.5 py-2.5 border-b text-right">Action</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-100">
              {claims.map((c) => (
                <tr key={c.claim_id} className="hover:bg-slate-50/70">
                  <td className="px-2.5 py-2.5 font-mono whitespace-nowrap">
                    <div className="font-bold text-slate-900">{c.claim_id}</div>
                    <div className="flex items-center gap-1 mt-0.5">
                      <span className="px-1.5 py-0.5 rounded bg-slate-100 text-[10px] text-slate-600 uppercase">
                        {c.language}
                      </span>
                      <span
                        className={`px-1.5 py-0.5 rounded text-[10px] ${
                          c.split === 'post_cutoff_2025'
                            ? 'bg-purple-50 text-purple-800 border border-purple-200'
                            : 'bg-slate-100 text-slate-700'
                        }`}
                      >
                        {c.split === 'post_cutoff_2025' ? 'Post-25' : 'Pre-24'}
                      </span>
                    </div>
                  </td>
                  <td className="px-2.5 py-2.5 min-w-[200px]">
                    <div className="text-slate-900 font-medium leading-snug">{c.claim_text}</div>
                    <div className="text-[11px] text-slate-500 mt-0.5">
                      {c.source_outlet} · {c.published_date}
                    </div>
                  </td>
                  <td className="px-2.5 py-2.5 whitespace-nowrap">
                    <div className="flex flex-col items-start gap-1">
                      <VerdictBadge verdict={c.gold_verdict} size="sm" />
                      <TrapBadge trap={c.trap_type} />
                    </div>
                  </td>
                  <td className="px-2.5 py-2.5 font-mono whitespace-nowrap tabular-nums">
                    <div className="font-semibold text-slate-900">
                      {c.gold_number != null ? `${c.gold_number} ${c.gold_unit || ''}` : 'N/A'}
                    </div>
                    <div className="text-[10px] text-slate-500 max-w-[130px] truncate" title={c.gold_table_id || 'none'}>
                      {c.gold_table_id || 'none'}
                    </div>
                  </td>
                  <td className="px-2.5 py-2.5 text-right whitespace-nowrap">
                    <button
                      onClick={() => onVerifyInDesk(c.claim_text)}
                      className="px-2.5 py-1.5 rounded-lg bg-slate-900 hover:bg-slate-800 text-white text-[11px] font-semibold inline-flex items-center gap-1"
                    >
                      Verify <ArrowUpRight className="w-3 h-3" />
                    </button>
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </section>
    </div>
  );
};
