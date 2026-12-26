import React from 'react';
import {
  Activity,
  BarChart3,
  ClipboardCheck,
  FileText,
  Flame,
  GitCompareArrows,
  Info,
  Menu,
  Search,
  Video,
  X,
} from 'lucide-react';
import type { HealthResponse, NavPage, SessionSummary } from '../types';

const NAV_ITEMS: { id: NavPage; label: string; icon: React.ComponentType<{ className?: string }> }[] = [
  { id: 'overview', label: 'Overview', icon: BarChart3 },
  { id: 'analyze', label: 'Analyze Video', icon: Video },
  { id: 'investigation', label: 'Conflict Investigation', icon: Search },
  { id: 'heatmaps', label: 'Heatmaps', icon: Flame },
  { id: 'recommendations', label: 'Recommendations', icon: ClipboardCheck },
  { id: 'comparison', label: 'Before-and-After', icon: GitCompareArrows },
  { id: 'reports', label: 'Reports & Sessions', icon: FileText },
  { id: 'about', label: 'About & Limitations', icon: Info },
];

interface SidebarProps {
  page: NavPage;
  onSelectPage: (p: NavPage) => void;
  sessions: SessionSummary[];
  activeSessionId: string | null;
  onSelectSession: (id: string) => void;
  health: HealthResponse | null;
  mobileOpen: boolean;
  onToggleMobile: () => void;
}

export const Sidebar: React.FC<SidebarProps> = ({
  page,
  onSelectPage,
  sessions,
  activeSessionId,
  onSelectSession,
  health,
  mobileOpen,
  onToggleMobile,
}) => {
  const isFullWorker = health?.heavy_processing_available === true;

  const content = (
    <div className="flex h-full flex-col bg-navy-950 border-r border-navy-600 p-3.5">
      <div className="rounded-xl border border-navy-600 bg-gradient-to-br from-[#0f1e3a] to-[#15284a] p-3.5 mb-4 flex items-center justify-between">
        <div>
          <div className="text-lg font-extrabold tracking-tight text-slate-100">◈ ConflictLens</div>
          <div className="text-[10px] font-semibold uppercase tracking-widest text-sky-400 mt-0.5">
            Road Safety Intelligence
          </div>
        </div>
        <button
          type="button"
          className="lg:hidden text-slate-400 hover:text-white"
          onClick={onToggleMobile}
          aria-label="Close navigation"
        >
          <X className="w-5 h-5" />
        </button>
      </div>

      <nav className="flex-1 space-y-1 overflow-y-auto" aria-label="Main navigation">
        {NAV_ITEMS.map(({ id, label, icon: Icon }) => {
          const active = page === id;
          return (
            <button
              key={id}
              type="button"
              onClick={() => {
                onSelectPage(id);
                if (mobileOpen) onToggleMobile();
              }}
              className={`w-full flex items-center gap-2.5 rounded-lg px-3 py-2 text-sm font-medium transition-colors text-left ${
                active
                  ? 'bg-blue-600/20 text-sky-300 border border-blue-500/40'
                  : 'text-slate-300 hover:bg-navy-800 hover:text-white border border-transparent'
              }`}
            >
              <Icon className="w-4 h-4 shrink-0" />
              <span className="truncate">{label}</span>
            </button>
          );
        })}
      </nav>

      <div className="border-t border-navy-600 pt-3 mt-3 space-y-3">
        <div>
          <label htmlFor="active-session-select" className="block text-[11px] font-semibold uppercase tracking-wider text-slate-400 mb-1.5">
            Active Session
          </label>
          {sessions.length > 0 ? (
            <select
              id="active-session-select"
              value={activeSessionId || ''}
              onChange={(e) => onSelectSession(e.target.value)}
              className="w-full rounded-lg border border-navy-600 bg-navy-800 px-2.5 py-2 text-xs text-slate-100 focus:outline-none focus:ring-1 focus:ring-blue-500"
            >
              {sessions.map((s) => (
                <option key={s.session_id} value={s.session_id}>
                  {s.session_name} ({s.session_id})
                </option>
              ))}
            </select>
          ) : (
            <p className="text-xs text-slate-500">No saved sessions yet.</p>
          )}
        </div>

        <div className="rounded-lg border border-navy-600 bg-navy-800/80 px-2.5 py-2 text-[11px]">
          <div className="flex items-center gap-1.5 text-slate-300 font-medium">
            <Activity className={`w-3.5 h-3.5 ${isFullWorker ? 'text-green-400' : 'text-amber-400'}`} />
            <span>{health ? (isFullWorker ? 'Full Worker Connected' : 'Serverless Mode') : 'Checking API…'}</span>
          </div>
          <div className="text-slate-500 mt-0.5">
            {health?.mode || 'offline'} · Road Safety Hackathon 2027
          </div>
        </div>
      </div>
    </div>
  );

  return (
    <>
      <button
        type="button"
        onClick={onToggleMobile}
        className="lg:hidden fixed top-3 left-3 z-40 rounded-lg border border-navy-600 bg-navy-800 p-2 text-slate-200 shadow-lg"
        aria-label="Open navigation"
      >
        <Menu className="w-5 h-5" />
      </button>

      {/* Desktop */}
      <aside className="hidden lg:block w-64 shrink-0 h-screen sticky top-0">{content}</aside>

      {/* Mobile drawer */}
      {mobileOpen ? (
        <div className="lg:hidden fixed inset-0 z-50 flex">
          <div className="w-64 h-full">{content}</div>
          <div className="flex-1 bg-black/60" onClick={onToggleMobile} />
        </div>
      ) : null}
    </>
  );
};
