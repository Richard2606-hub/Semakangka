import React, { useEffect, useState } from 'react';
import { CheckCircle2, ClipboardCheck, Loader2, Send, Users } from 'lucide-react';
import { api } from '../api';
import type { BenchmarkClaim, VerificationResult } from '../types';
import { VerdictBadge } from './VerdictBadge';

const anonymizeExplanation = (text: string): string =>
  text
    .replace(/Direct LLM \(parametric memory, no dataset execution\):\s*/gi, 'Automated assessment: ')
    .replace(/StatCheck-PoT/gi, 'Verification System')
    .replace(/Text-RAG/gi, 'Verification System')
    .replace(/without running code over official tables\.?/gi, '(no external statistical computation attached).');

export const JournalistReviewStudio: React.FC = () => {
  const [claims, setClaims] = useState<BenchmarkClaim[]>([]);
  const [selectedClaimId, setSelectedClaimId] = useState('MY-001');
  const [blindOutputs, setBlindOutputs] = useState<
    Array<{ systemLabel: string; actualMethod: string; result: VerificationResult }>
  >([]);
  const [loadingPair, setLoadingPair] = useState(false);

  // Rating form
  const [reviewerAlias, setReviewerAlias] = useState('Journalist-C (News Desk)');
  const [selectedSysIdx, setSelectedSysIdx] = useState(0);
  const [accuracy, setAccuracy] = useState(5);
  const [transparency, setTransparency] = useState(5);
  const [actionability, setActionability] = useState(5);
  const [timeSaved, setTimeSaved] = useState(5);
  const [publishable, setPublishable] = useState(true);
  const [comments, setComments] = useState('');
  const [savedMsg, setSavedMsg] = useState<string | null>(null);

  const [reviewData, setReviewData] = useState<{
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
  } | null>(null);

  const refreshReviews = () => api.listReviews().then(setReviewData);

  useEffect(() => {
    api.listBenchmark().then((res) => setClaims(res.claims.slice(0, 20)));
    refreshReviews();
  }, []);

  const loadBlindPair = async (cid: string) => {
    const claim = claims.find((c) => c.claim_id === cid);
    if (!claim) return;
    setLoadingPair(true);
    try {
      const resp = await api.compare(claim.claim_text, ['direct_llm', 'statcheck_pot']);
      // Deterministic blind ordering based on claim ID hash so reviewers don't know which is A vs B
      const flip = cid.charCodeAt(cid.length - 1) % 2 === 1;
      const ordered = flip ? [resp.comparisons[1], resp.comparisons[0]] : [resp.comparisons[0], resp.comparisons[1]];
      setBlindOutputs([
        {
          systemLabel: 'System A',
          actualMethod: ordered[0].method === 'StatCheck-PoT' ? 'statcheck_pot' : 'direct_llm',
          result: ordered[0],
        },
        {
          systemLabel: 'System B',
          actualMethod: ordered[1].method === 'StatCheck-PoT' ? 'statcheck_pot' : 'direct_llm',
          result: ordered[1],
        },
      ]);
      setSelectedSysIdx(0);
    } finally {
      setLoadingPair(false);
    }
  };

  useEffect(() => {
    if (claims.length > 0) {
      loadBlindPair(selectedClaimId);
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [claims, selectedClaimId]);

  const handleSubmit = async (e: React.FormEvent) => {
    e.preventDefault();
    const target = blindOutputs[selectedSysIdx];
    const claim = claims.find((c) => c.claim_id === selectedClaimId);
    if (!target || !claim) return;
    await api.submitReview({
      reviewer_alias: reviewerAlias,
      claim_id: claim.claim_id,
      claim_text: claim.claim_text,
      system_label: target.systemLabel,
      actual_method: target.actualMethod,
      verdict_shown: target.result.verdict,
      accuracy_rating: accuracy,
      transparency_rating: transparency,
      actionability_rating: actionability,
      time_saved_rating: timeSaved,
      would_publish_with_edits: publishable,
      comments,
    });
    setComments('');
    setSavedMsg(`Saved blind rating for ${target.systemLabel} on ${claim.claim_id}.`);
    setTimeout(() => setSavedMsg(null), 3000);
    await refreshReviews();
  };

  return (
    <div className="space-y-6">
      <div className="editorial-card p-6 flex flex-wrap items-center justify-between gap-4">
        <div>
          <div className="text-xs font-semibold uppercase tracking-wider text-indigo-700">
            Experiment E7 · Human Usefulness Evaluation (Blind Likert 1–5)
          </div>
          <h2 className="font-serif text-2xl font-bold text-slate-900">Journalist Blind Review Studio</h2>
          <p className="text-sm text-slate-600 mt-0.5">
            Fact-checkers inspect anonymized System A vs System B outputs without seeing model identities and rate
            Accuracy, Transparency, Actionability, and Time Saved.
          </p>
        </div>
        <div className="flex items-center gap-2 text-xs font-mono bg-slate-50 px-4 py-2 rounded-xl border border-slate-200">
          <Users className="w-4 h-4 text-indigo-700" />
          <span>{reviewData?.total ?? 0} blind ratings logged</span>
        </div>
      </div>

      {/* Blind Claim Selector & Side-by-Side Anonymized Outputs */}
      <section className="editorial-card p-6 space-y-4">
        <div className="flex flex-wrap items-center justify-between gap-3">
          <label className="text-xs font-semibold text-slate-700">Select Claim for Blind Evaluation:</label>
          <select
            value={selectedClaimId}
            onChange={(e) => setSelectedClaimId(e.target.value)}
            className="flex-1 max-w-2xl px-3 py-2 text-xs rounded-lg border border-slate-300 bg-white"
          >
            {claims.map((c) => (
              <option key={c.claim_id} value={c.claim_id}>
                [{c.claim_id} · {c.language.toUpperCase()}] {c.claim_text}
              </option>
            ))}
          </select>
        </div>

        {loadingPair ? (
          <div className="py-10 text-center text-xs text-slate-500 flex items-center justify-center gap-2">
            <Loader2 className="w-4 h-4 animate-spin" /> Generating anonymized outputs...
          </div>
        ) : (
          <div className="grid grid-cols-1 lg:grid-cols-2 gap-4">
            {blindOutputs.map((item, idx) => (
              <div
                key={item.systemLabel}
                onClick={() => setSelectedSysIdx(idx)}
                className={`p-5 rounded-xl border cursor-pointer transition space-y-3 ${
                  selectedSysIdx === idx
                    ? 'border-indigo-400 bg-indigo-50/30 ring-2 ring-indigo-100'
                    : 'border-slate-200 bg-white hover:border-slate-300'
                }`}
              >
                <div className="flex items-center justify-between">
                  <span className="font-bold text-sm text-slate-900">{item.systemLabel} (Anonymized)</span>
                  <span className="text-xs font-mono text-slate-500">
                    Conf: {(item.result.confidence * 100).toFixed(0)}%
                  </span>
                </div>
                <VerdictBadge verdict={item.result.verdict} size="sm" />
                <p className="text-xs text-slate-800 leading-relaxed">{anonymizeExplanation(item.result.explanation)}</p>
                <div className="text-[11px] font-mono text-slate-600 bg-slate-50 p-2.5 rounded-lg border border-slate-100">
                  <div>Reported Figure: {item.result.recovered_value ?? 'None'}</div>
                  <div>Source Citation: {item.result.selected_table?.title || 'None cited'}</div>
                  <div>Reproducible Evidence: {item.result.executions.length > 0 ? 'Runnable code & table linked' : 'None attached'}</div>
                </div>
              </div>
            ))}
          </div>
        )}

        {/* Rating Form */}
        <form onSubmit={handleSubmit} className="pt-4 border-t border-slate-100 space-y-4">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <h3 className="font-semibold text-sm text-slate-900 flex items-center gap-2">
              <ClipboardCheck className="w-4 h-4 text-indigo-700" />
              Rate {blindOutputs[selectedSysIdx]?.systemLabel || 'System A'} (1 = Poor, 5 = Newsroom Ready)
            </h3>
            <input
              value={reviewerAlias}
              onChange={(e) => setReviewerAlias(e.target.value)}
              placeholder="Reviewer Alias"
              className="px-3 py-1.5 text-xs rounded-lg border border-slate-300 bg-white"
            />
          </div>

          <div className="grid grid-cols-2 md:grid-cols-4 gap-4 text-xs">
            {[
              ['Accuracy', accuracy, setAccuracy],
              ['Transparency', transparency, setTransparency],
              ['Actionability', actionability, setActionability],
              ['Time Saved', timeSaved, setTimeSaved],
            ].map(([label, val, setter]) => (
              <div key={String(label)} className="p-3 rounded-lg bg-slate-50 border border-slate-200">
                <div className="flex justify-between mb-1.5">
                  <span className="font-semibold text-slate-700">{String(label)}</span>
                  <strong className="font-mono text-indigo-700">{Number(val)}/5</strong>
                </div>
                <input
                  type="range"
                  min={1}
                  max={5}
                  value={Number(val)}
                  onChange={(e) => (setter as React.Dispatch<React.SetStateAction<number>>)(Number(e.target.value))}
                  className="w-full"
                />
              </div>
            ))}
          </div>

          <div className="flex flex-wrap items-center gap-4 text-xs">
            <label className="flex items-center gap-2 cursor-pointer">
              <input
                type="checkbox"
                checked={publishable}
                onChange={(e) => setPublishable(e.target.checked)}
                className="rounded"
              />
              <span className="font-medium text-slate-700">Would use this verification in editorial workflow</span>
            </label>
            <input
              value={comments}
              onChange={(e) => setComments(e.target.value)}
              placeholder="Optional editorial feedback..."
              className="flex-1 min-w-[220px] px-3 py-2 rounded-lg border border-slate-300 bg-white"
            />
            <button
              type="submit"
              className="inline-flex items-center gap-1.5 px-4 py-2 rounded-lg bg-indigo-600 hover:bg-indigo-700 text-white font-semibold"
            >
              <Send className="w-3.5 h-3.5" /> Submit Blind Rating
            </button>
          </div>
          {savedMsg && (
            <div className="text-xs text-emerald-700 font-medium flex items-center gap-1.5">
              <CheckCircle2 className="w-4 h-4" /> {savedMsg}
            </div>
          )}
        </form>
      </section>

      {/* Unblinded Aggregate Results */}
      {reviewData && (
        <section className="editorial-card p-6 space-y-4">
          <h3 className="font-serif text-lg font-bold text-slate-900">Aggregated Human Usefulness Summary (Unblinded)</h3>
          <div className="overflow-x-auto border border-slate-200 rounded-xl">
            <table className="min-w-full text-xs text-left font-mono tabular-nums">
              <thead className="bg-slate-50 text-slate-600 text-[10px] uppercase font-sans">
                <tr>
                  <th className="px-3 py-2.5 border-b">Underlying System</th>
                  <th className="px-3 py-2.5 border-b text-right">Reviews</th>
                  <th className="px-3 py-2.5 border-b text-right">Accuracy (/5)</th>
                  <th className="px-3 py-2.5 border-b text-right">Transparency (/5)</th>
                  <th className="px-3 py-2.5 border-b text-right">Actionability (/5)</th>
                  <th className="px-3 py-2.5 border-b text-right">Time Saved (/5)</th>
                  <th className="px-3 py-2.5 border-b text-right">Newsroom Usable</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-100">
                {reviewData.summary.map((row) => (
                  <tr key={row.method} className={row.method === 'statcheck_pot' ? 'bg-emerald-50/50 font-bold' : ''}>
                    <td className="px-3 py-2.5 font-sans font-semibold text-slate-900">{row.method}</td>
                    <td className="px-3 py-2.5 text-right">{row.count}</td>
                    <td className="px-3 py-2.5 text-right">{row.avg_accuracy}</td>
                    <td className="px-3 py-2.5 text-right">{row.avg_transparency}</td>
                    <td className="px-3 py-2.5 text-right">{row.avg_actionability}</td>
                    <td className="px-3 py-2.5 text-right">{row.avg_time_saved}</td>
                    <td className="px-3 py-2.5 text-right">{row.publishable_pct}%</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </section>
      )}
    </div>
  );
};
