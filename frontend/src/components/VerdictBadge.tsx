import React from 'react';
import { AlertTriangle, CheckCircle2, HelpCircle, XCircle } from 'lucide-react';
import type { VerdictType } from '../types';

const VERDICT_STYLES: Record<
  VerdictType,
  { bg: string; text: string; border: string; label: string; labelMs: string; Icon: React.FC<{ className?: string }> }
> = {
  true: {
    bg: 'bg-emerald-50',
    text: 'text-emerald-800',
    border: 'border-emerald-200',
    label: 'VERIFIED TRUE',
    labelMs: 'BENAR',
    Icon: CheckCircle2,
  },
  misleading: {
    bg: 'bg-amber-50',
    text: 'text-amber-900',
    border: 'border-amber-300',
    label: 'MISLEADING FRAMING',
    labelMs: 'MENGELIRUKAN',
    Icon: AlertTriangle,
  },
  false: {
    bg: 'bg-rose-50',
    text: 'text-rose-800',
    border: 'border-rose-200',
    label: 'FALSE',
    labelMs: 'PALSU',
    Icon: XCircle,
  },
  unverifiable: {
    bg: 'bg-slate-100',
    text: 'text-slate-700',
    border: 'border-slate-300',
    label: 'UNVERIFIABLE / ABSTAIN',
    labelMs: 'TIDAK DAPAT DISAHKAN',
    Icon: HelpCircle,
  },
};

export const VerdictBadge: React.FC<{
  verdict: VerdictType;
  size?: 'sm' | 'md' | 'lg';
  language?: 'en' | 'ms';
}> = ({ verdict, size = 'md', language = 'en' }) => {
  const cfg = VERDICT_STYLES[verdict] || VERDICT_STYLES.unverifiable;
  const Icon = cfg.Icon;
  const sizeCls =
    size === 'lg'
      ? 'px-3.5 py-1.5 text-sm font-bold gap-2'
      : size === 'sm'
      ? 'px-2 py-0.5 text-[11px] font-semibold gap-1'
      : 'px-2.5 py-1 text-xs font-semibold gap-1.5';

  return (
    <span
      className={`inline-flex items-center rounded-full border tracking-wide uppercase ${cfg.bg} ${cfg.text} ${cfg.border} ${sizeCls}`}
    >
      <Icon className={size === 'lg' ? 'w-4 h-4' : 'w-3.5 h-3.5'} />
      <span>{language === 'ms' && size === 'lg' ? `${cfg.label} · ${cfg.labelMs}` : cfg.label}</span>
    </span>
  );
};

export const TRAP_LABELS: Record<string, string> = {
  none: 'No Trap',
  direct_lookup: 'Direct Lookup',
  comparison: 'Entity / Threshold Comparison',
  growth_rate: 'Growth Rate',
  pct_vs_pp: 'Percent vs Percentage Points',
  per_capita: 'Per-Capita vs Total',
  nominal_vs_real: 'Nominal vs Real (Inflation)',
  ranking: 'Ranking Claim',
  cherry_picked_window: 'Cherry-Picked Time Window',
  base_year_change: 'Base-Year Rebase Trap',
  unverifiable_missing_data: 'Missing Official Data',
};

export const TrapBadge: React.FC<{ trap: string }> = ({ trap }) => {
  const isRisk = ['pct_vs_pp', 'per_capita', 'nominal_vs_real', 'cherry_picked_window', 'base_year_change'].includes(
    trap
  );
  return (
    <span
      className={`inline-flex items-center px-2.5 py-0.5 rounded-md text-xs font-medium border ${
        isRisk
          ? 'bg-orange-50 text-orange-800 border-orange-200'
          : 'bg-slate-50 text-slate-600 border-slate-200'
      }`}
    >
      {TRAP_LABELS[trap] || trap}
    </span>
  );
};
