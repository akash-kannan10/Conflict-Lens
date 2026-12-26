import React from 'react';
import { Inbox } from 'lucide-react';

interface EmptyStateProps {
  title: string;
  description: string;
  action?: React.ReactNode;
}

export const EmptyState: React.FC<EmptyStateProps> = ({ title, description, action }) => (
  <div className="rounded-xl border border-dashed border-navy-600 bg-navy-800/70 px-6 py-10 text-center">
    <Inbox className="w-8 h-8 mx-auto text-slate-500 mb-3" />
    <h3 className="text-base font-semibold text-slate-100">{title}</h3>
    <p className="text-sm text-slate-400 max-w-xl mx-auto mt-1.5 leading-relaxed">{description}</p>
    {action ? <div className="mt-4">{action}</div> : null}
  </div>
);
