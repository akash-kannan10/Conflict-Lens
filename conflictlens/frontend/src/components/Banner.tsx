import React from 'react';
import { AlertTriangle, CheckCircle2, Info, ShieldAlert } from 'lucide-react';

interface BannerProps {
  kind?: 'info' | 'warn' | 'danger' | 'success';
  children: React.ReactNode;
}

const STYLES = {
  info: 'bg-blue-500/10 border-blue-500/40 text-blue-100',
  warn: 'bg-amber-500/10 border-amber-500/40 text-amber-100',
  danger: 'bg-red-500/10 border-red-500/40 text-red-100',
  success: 'bg-green-500/10 border-green-500/40 text-green-100',
};

const ICONS = {
  info: Info,
  warn: AlertTriangle,
  danger: ShieldAlert,
  success: CheckCircle2,
};

export const Banner: React.FC<BannerProps> = ({ kind = 'info', children }) => {
  const Icon = ICONS[kind];
  return (
    <div
      className={`flex items-start gap-2.5 rounded-lg border px-3.5 py-2.5 text-sm leading-relaxed ${STYLES[kind]}`}
      role={kind === 'danger' ? 'alert' : 'note'}
    >
      <Icon className="w-4 h-4 mt-0.5 shrink-0 opacity-90" />
      <div className="min-w-0 flex-1">{children}</div>
    </div>
  );
};
