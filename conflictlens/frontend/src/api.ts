import type {
  AnalysisJob,
  AuditRecommendation,
  ComparisonResponse,
  ConflictEvent,
  HealthResponse,
  ProjectInfo,
  SessionDetail,
  SessionSummary,
  ValidateVideoResponse,
} from './types';

export const API_BASE_URL = (import.meta.env.VITE_API_BASE_URL || '').replace(/\/$/, '');

export function apiUrl(path: string): string {
  return `${API_BASE_URL}${path}`;
}

async function handleJson<T>(res: Response): Promise<T> {
  if (!res.ok) {
    let detail = `Request failed (${res.status})`;
    try {
      const body = await res.json();
      if (body?.detail) detail = String(body.detail);
    } catch {
      // ignore non-json error body
    }
    throw new Error(detail);
  }
  return res.json() as Promise<T>;
}

export const api = {
  health: () => fetch(apiUrl('/api/health')).then((r) => handleJson<HealthResponse>(r)),

  info: () => fetch(apiUrl('/api/info')).then((r) => handleJson<ProjectInfo>(r)),

  listSessions: () =>
    fetch(apiUrl('/api/sessions')).then((r) =>
      handleJson<{ sessions: SessionSummary[]; mode?: string; note?: string }>(r)
    ),

  getSession: (sessionId: string) =>
    fetch(apiUrl(`/api/sessions/${encodeURIComponent(sessionId)}`)).then((r) =>
      handleJson<{ session: SessionDetail; events: ConflictEvent[] }>(r)
    ),

  deleteSession: (sessionId: string, deleteFiles = true) =>
    fetch(
      apiUrl(`/api/sessions/${encodeURIComponent(sessionId)}?delete_files=${deleteFiles}`),
      { method: 'DELETE' }
    ).then((r) => handleJson<{ deleted: boolean; removed_files: string[] }>(r)),

  validateVideo: (file: File) => {
    const fd = new FormData();
    fd.append('file', file);
    return fetch(apiUrl('/api/videos/validate'), { method: 'POST', body: fd }).then((r) =>
      handleJson<ValidateVideoResponse>(r)
    );
  },

  startAnalysisJob: (fd: FormData) =>
    fetch(apiUrl('/api/analysis/jobs'), { method: 'POST', body: fd }).then((r) =>
      handleJson<AnalysisJob>(r)
    ),

  getJob: (jobId: string) =>
    fetch(apiUrl(`/api/analysis/jobs/${encodeURIComponent(jobId)}`)).then((r) =>
      handleJson<AnalysisJob>(r)
    ),

  updateEventReview: (eventId: string, review_status: string, review_notes: string) =>
    fetch(apiUrl(`/api/events/${encodeURIComponent(eventId)}/review`), {
      method: 'PATCH',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ review_status, review_notes }),
    }).then((r) =>
      handleJson<{ event_id: string; review_status: string; review_notes: string }>(r)
    ),

  getRecommendations: (sessionId: string) =>
    fetch(apiUrl(`/api/sessions/${encodeURIComponent(sessionId)}/recommendations`)).then((r) =>
      handleJson<{ label: string; recommendations: AuditRecommendation[] }>(r)
    ),

  compareSessions: (session_id_before: string, session_id_after: string) =>
    fetch(apiUrl('/api/comparison'), {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ session_id_before, session_id_after }),
    }).then((r) => handleJson<ComparisonResponse>(r)),

  generateReport: (sessionId: string, reportType: 'pdf' | 'events_csv' | 'stats_csv' | 'json') =>
    fetch(
      apiUrl(`/api/sessions/${encodeURIComponent(sessionId)}/reports/${reportType}`),
      { method: 'POST' }
    ).then((r) =>
      handleJson<{ session_id: string; report_type: string; filename: string; download_url: string }>(r)
    ),

  heatmapUrl: (sessionId: string, kind: string) =>
    apiUrl(`/api/sessions/${encodeURIComponent(sessionId)}/heatmaps/${kind}`),

  frame0Url: (sessionId: string) =>
    apiUrl(`/api/sessions/${encodeURIComponent(sessionId)}/frame0`),

  annotatedVideoUrl: (sessionId: string) =>
    apiUrl(`/api/sessions/${encodeURIComponent(sessionId)}/media/annotated`),

  eventClipUrl: (eventId: string) =>
    apiUrl(`/api/events/${encodeURIComponent(eventId)}/clip`),

  reportDownloadUrl: (sessionId: string, reportType: string) =>
    apiUrl(`/api/sessions/${encodeURIComponent(sessionId)}/reports/${reportType}/download`),
};
