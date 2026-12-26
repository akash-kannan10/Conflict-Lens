import React from 'react';

interface KpiCardProps {
  label: string;
  value: string | number;
  subtext?: string;
  tone?: 'blue' | 'amber' | 'red' | 'green';
}

const TONE_BORDER: Record<string, string> = {
  blue: 'border-t-blue-500',
  amber: 'border-t-amber-500',
  red: 'border-t-red-500',
  green: 'border-t-green-500',
};

export const KpiCard: React.FC<KpiCardProps> = ({ label, value, subtext, tone = 'blue' }) => (
  <div
    className={`rounded-xl border border-navy-600 bg-navy-700 p-4 border-t-[3px] ${TONE_BORDER[tone] ?? TONE_BORDER.blue} flex flex-col justify-between min-h-[112px]`}
  >
    <div className="text-[11px] font-semibold uppercase tracking-wider text-slate-400">{label}</div>
    <div className="text-2xl font-bold text-slate-100 mt-1 leading-tight">{value}</div>
    {subtext ? <div className="text-xs text-slate-400 mt-2">{subtext}</div> : null}
  </div>
);
