import React, { useEffect, useRef, useState } from "react";
import {
  BarChart3,
  Database,
  ExternalLink,
  Trash2,
  Upload,
  Video,
} from "lucide-react";
import { api } from "./api";
import { Banner } from "./components/Banner";
import { ConfirmDialog } from "./components/ConfirmDialog";
import { EmptyState } from "./components/EmptyState";
import { KpiCard } from "./components/KpiCard";
import { Sidebar } from "./components/Sidebar";
import type {
  AnalysisJob,
  AuditRecommendation,
  ComparisonResponse,
  ConflictEvent,
  HealthResponse,
  NavPage,
  ProjectInfo,
  SessionDetail,
  SessionSummary,
  ValidateVideoResponse,
} from "./types";

const PAGE_TITLES: Record<NavPage, string> = {
  overview: "Overview",
  analyze: "Analyze Video",
  investigation: "Conflict Investigation",
  heatmaps: "Heatmaps",
  recommendations: "Safety Recommendations",
  comparison: "Before-and-After Comparison",
  reports: "Reports & Sessions",
  about: "About & Limitations",
};

function App() {
  const [page, setPage] = useState<NavPage>("overview");
  const [mobileOpen, setMobileOpen] = useState(false);
  const [health, setHealth] = useState<HealthResponse | null>(null);
  const [info, setInfo] = useState<ProjectInfo | null>(null);
  const [sessions, setSessions] = useState<SessionSummary[]>([]);
  const [activeSessionId, setActiveSessionId] = useState<string | null>(null);
  const [activeDetail, setActiveDetail] = useState<SessionDetail | null>(null);
  const [activeEvents, setActiveEvents] = useState<ConflictEvent[]>([]);
  const [recommendations, setRecommendations] = useState<AuditRecommendation[]>(
    [],
  );
  const [comparison, setComparison] = useState<ComparisonResponse | null>(null);
  const [comparisonBefore, setComparisonBefore] = useState("");
  const [comparisonAfter, setComparisonAfter] = useState("");
  const [deleteDialogOpen, setDeleteDialogOpen] = useState(false);
  const [apiError, setApiError] = useState("");
  const [validation, setValidation] = useState<ValidateVideoResponse | null>(
    null,
  );
  const [uploading, setUploading] = useState(false);
  const [selectedFile, setSelectedFile] = useState<File | null>(null);
  const [sessionName, setSessionName] = useState("");
  const [zone, setZone] = useState({
    x: 0,
    y: 0,
    width: 100,
    height: 100,
  });
  const [confidence, setConfidence] = useState(0.3);
  const [frameSkip, setFrameSkip] = useState(1);
  const [starting, setStarting] = useState(false);
  const [analysisJob, setAnalysisJob] = useState<AnalysisJob | null>(null);
  const fileRef = useRef<HTMLInputElement>(null);

  const refresh = async () => {
    try {
      setApiError("");
      const [h, i, s] = await Promise.all([
        api.health(),
        api.info(),
        api.listSessions(),
      ]);
      setHealth(h);
      setInfo(i);
      setSessions(s.sessions || []);
      setActiveSessionId((current) => {
        const valid = s.sessions?.some(
          (session) => session.session_id === current,
        );
        return valid ? current : s.sessions?.[0]?.session_id || null;
      });
    } catch (error) {
      setApiError(
        error instanceof Error ? error.message : "Unable to reach the API",
      );
    }
  };

  useEffect(() => {
    void refresh();
  }, []);

  useEffect(() => {
    if (!activeSessionId) {
      setActiveDetail(null);
      setActiveEvents([]);
      setRecommendations([]);
      return;
    }
    void Promise.all([
      api.getSession(activeSessionId),
      api.getRecommendations(activeSessionId),
    ])
      .then(([detail, recs]) => {
        setActiveDetail(detail.session);
        setActiveEvents(detail.events);
        setRecommendations(recs.recommendations);
      })
      .catch((error) =>
        setApiError(
          error instanceof Error
            ? error.message
            : "Could not load session data",
        ),
      );
  }, [activeSessionId]);

  const activeSession =
    sessions.find((s) => s.session_id === activeSessionId) || null;

  const validateFile = async (file: File) => {
    setUploading(true);
    setValidation(null);
    setSelectedFile(file);
    try {
      const result = await api.validateVideo(file);
      setValidation(result);
      setZone(result.default_zone);
      setSessionName(
        file.name.replace(/\.[^.]+$/, "") || "Intersection Analysis",
      );
    } catch (error) {
      setSelectedFile(null);
      setApiError(
        error instanceof Error ? error.message : "Video validation failed",
      );
    } finally {
      setUploading(false);
    }
  };

  const startAnalysis = async () => {
    if (!selectedFile || !validation || !zone.width || !zone.height) return;
    setStarting(true);
    setAnalysisJob(null);
    setApiError("");
    try {
      const fd = new FormData();
      fd.append("file", selectedFile);
      fd.append("session_name", sessionName);
      fd.append("zone_x", String(zone.x));
      fd.append("zone_y", String(zone.y));
      fd.append("zone_width", String(zone.width));
      fd.append("zone_height", String(zone.height));
      fd.append("confidence", String(confidence));
      fd.append("imgsz", "640");
      fd.append("frame_skip", String(frameSkip));
      fd.append("max_duration_sec", "600");
      fd.append("pet_threshold_sec", "3");
      fd.append("include_same_category", "false");
      fd.append("save_annotated_video", "true");
      fd.append("extract_clips", "true");
      fd.append("delete_temp_after", "false");

      const job = await api.startAnalysisJob(fd);
      setAnalysisJob(job);

      const poll = window.setInterval(async () => {
        try {
          const updated = await api.getJob(job.job_id);
          setAnalysisJob(updated);
          if (updated.status === "completed" || updated.status === "failed") {
            window.clearInterval(poll);
            setStarting(false);
            if (updated.status === "completed") {
              await refresh();
              if (updated.session_id) setActiveSessionId(updated.session_id);
            }
          }
        } catch (error) {
          window.clearInterval(poll);
          setStarting(false);
          setApiError(
            error instanceof Error
              ? error.message
              : "Could not track analysis progress",
          );
        }
      }, 1500);
    } catch (error) {
      setStarting(false);
      setApiError(
        error instanceof Error ? error.message : "Could not start analysis",
      );
    }
  };

  const renderOverview = () => {
    const stats = activeSession?.stats || {};
    const exposure = activeSession?.exposure || {};
    return (
      <div className="space-y-5">
        {health && !health.heavy_processing_available && (
          <Banner kind="warn">
            <strong>Demo-ready serverless deployment.</strong> Full video
            processing requires a persistent FastAPI worker. Set{" "}
            <code className="text-amber-200">VITE_API_BASE_URL</code> to its
            public URL in Vercel.
          </Banner>
        )}
        {apiError && <Banner kind="danger">{apiError}</Banner>}
        <div className="grid grid-cols-1 sm:grid-cols-2 xl:grid-cols-4 gap-3">
          <KpiCard
            label="Saved Sessions"
            value={sessions.length}
            subtext="Local or worker database"
            tone="blue"
          />
          <KpiCard
            label="Zone Passages"
            value={Number(exposure.zone_passages || 0).toLocaleString()}
            subtext="Detected road-user passages"
            tone="green"
          />
          <KpiCard
            label="Conflict Candidates"
            value={stats.conflict_candidates || 0}
            subtext="Requires human verification"
            tone="amber"
          />
          <KpiCard
            label="Candidates / 1k"
            value={exposure.candidates_per_1000_passages ?? "—"}
            subtext="Exposure-normalized screening metric"
            tone="red"
          />
        </div>
        {activeSession ? (
          <div className="rounded-xl border border-navy-600 bg-navy-800 p-5">
            <div className="flex items-center gap-2 mb-3">
              <Database className="w-5 h-5 text-sky-400" />
              <h2 className="font-semibold">Active session</h2>
            </div>
            <p className="text-lg text-slate-100">
              {activeSession.session_name}
            </p>
            <p className="text-sm text-slate-400 mt-1">
              Created {new Date(activeSession.created_at).toLocaleString()}
            </p>
          </div>
        ) : (
          <EmptyState
            title="No analysis sessions yet"
            description="Run an analysis on the connected worker or deploy one to unlock video processing, heatmaps, comparisons, and reports."
            action={
              <button
                onClick={() => setPage("analyze")}
                className="rounded-lg bg-blue-600 hover:bg-blue-500 px-4 py-2 text-sm font-semibold"
              >
                Open video analysis
              </button>
            }
          />
        )}
      </div>
    );
  };

  const renderAnalyze = () => (
    <div className="space-y-5">
      <Banner kind="info">
        ConflictLens supports stationary-camera MP4, AVI, MOV, and MKV footage.
        Outputs are screening candidates—not collision predictions.
      </Banner>
      {health && !health.heavy_processing_available && (
        <Banner kind="warn">
          The Vercel API does not run YOLO or OpenCV. Connect a persistent
          Python worker through <code>VITE_API_BASE_URL</code>.
        </Banner>
      )}
      <div className="rounded-xl border border-navy-600 bg-navy-800 p-5">
        <input
          ref={fileRef}
          type="file"
          accept="video/mp4,video/x-msvideo,video/quicktime,.mkv"
          className="hidden"
          onChange={(e) =>
            e.target.files?.[0] && validateFile(e.target.files[0])
          }
        />
        <button
          type="button"
          disabled={uploading || health?.heavy_processing_available === false}
          onClick={() => fileRef.current?.click()}
          className="flex items-center gap-2 rounded-lg bg-blue-600 hover:bg-blue-500 disabled:opacity-50 disabled:cursor-not-allowed px-4 py-2.5 text-sm font-semibold"
        >
          <Upload className="w-4 h-4" />
          {uploading ? "Validating…" : "Choose road safety video"}
        </button>
      </div>
      {validation && (
        <div className="grid lg:grid-cols-2 gap-4">
          {validation.frame0_data_url && (
            <img
              src={validation.frame0_data_url}
              alt="First video frame"
              className="w-full rounded-xl border border-navy-600"
            />
          )}
          <div className="rounded-xl border border-navy-600 bg-navy-800 p-5 space-y-3 text-sm">
            <h2 className="font-semibold text-base">Video validated</h2>
            <p>
              <span className="text-slate-400">Resolution:</span>{" "}
              {validation.metadata.width} × {validation.metadata.height}
            </p>
            <p>
              <span className="text-slate-400">Duration:</span>{" "}
              {validation.metadata.duration_sec.toFixed(1)} s
            </p>
            <p>
              <span className="text-slate-400">FPS:</span>{" "}
              {validation.metadata.fps.toFixed(2)}
            </p>
            <p>
              <span className="text-slate-400">Camera check:</span>{" "}
              {validation.stability.status}
            </p>

            <label className="block pt-2">
              <span className="block text-xs text-slate-400 mb-1">
                Session name
              </span>
              <input
                value={sessionName}
                onChange={(e) => setSessionName(e.target.value)}
                className="w-full rounded-lg border border-navy-600 bg-navy-900 px-3 py-2 text-slate-100"
              />
            </label>

            <div className="grid grid-cols-2 gap-2">
              {(["x", "y", "width", "height"] as const).map((key) => (
                <label key={key} className="block">
                  <span className="block text-xs text-slate-400 mb-1 capitalize">
                    Zone {key}
                  </span>
                  <input
                    type="number"
                    value={zone[key]}
                    min={0}
                    onChange={(e) =>
                      setZone((v) => ({ ...v, [key]: Number(e.target.value) }))
                    }
                    className="w-full rounded-lg border border-navy-600 bg-navy-900 px-3 py-2 text-slate-100"
                  />
                </label>
              ))}
            </div>

            <div className="grid grid-cols-2 gap-2">
              <label className="block">
                <span className="block text-xs text-slate-400 mb-1">
                  Confidence
                </span>
                <input
                  type="number"
                  value={confidence}
                  min={0.05}
                  max={0.95}
                  step={0.05}
                  onChange={(e) => setConfidence(Number(e.target.value))}
                  className="w-full rounded-lg border border-navy-600 bg-navy-900 px-3 py-2 text-slate-100"
                />
              </label>
              <label className="block">
                <span className="block text-xs text-slate-400 mb-1">
                  Frame skip
                </span>
                <input
                  type="number"
                  value={frameSkip}
                  min={1}
                  max={10}
                  onChange={(e) => setFrameSkip(Number(e.target.value))}
                  className="w-full rounded-lg border border-navy-600 bg-navy-900 px-3 py-2 text-slate-100"
                />
              </label>
            </div>

            {analysisJob && (
              <div className="rounded-lg border border-navy-600 bg-navy-900 p-3">
                <div className="flex justify-between text-xs">
                  <span>{analysisJob.message}</span>
                  <span>{Math.round(analysisJob.progress * 100)}%</span>
                </div>
                <div className="mt-2 h-2 overflow-hidden rounded-full bg-navy-700">
                  <div
                    className="h-full bg-blue-500 transition-all"
                    style={{
                      width: `${Math.round(analysisJob.progress * 100)}%`,
                    }}
                  />
                </div>
                {analysisJob.status === "failed" && (
                  <p className="mt-2 text-red-300">
                    {analysisJob.error || "Analysis failed"}
                  </p>
                )}
              </div>
            )}

            <button
              type="button"
              disabled={starting || !validation}
              onClick={() => void startAnalysis()}
              className="w-full rounded-lg bg-blue-600 hover:bg-blue-500 disabled:opacity-50 disabled:cursor-not-allowed px-4 py-2.5 text-sm font-semibold"
            >
              {starting ? "Analyzing video…" : "Run ConflictLens analysis"}
            </button>
          </div>
        </div>
      )}
    </div>
  );

  const renderInvestigation = () => {
    if (!activeSession)
      return (
        <EmptyState
          title="No active session"
          description="Run an analysis or select a saved session first."
        />
      );
    if (activeEvents.length === 0) {
      const stats = activeSession.stats || {};
      const uniqueByClass = stats.unique_by_class || {};
      const trackClasses = activeDetail?.track_classes || {};
      return (
        <div className="space-y-4">
          <Banner kind="info">
            No conflict candidates met the configured PET and confidence
            criteria. This is a screening result, not evidence that the
            intersection is safe.
          </Banner>
          <div className="grid grid-cols-2 lg:grid-cols-4 gap-3">
            <KpiCard
              label="Unique Tracks"
              value={
                stats.unique_road_users || Object.keys(trackClasses).length || 0
              }
              subtext="Detected persistent road users"
              tone="blue"
            />
            <KpiCard
              label="Zone Passages"
              value={stats.zone_passages || 0}
              subtext="Tracked entries through the zone"
              tone="green"
            />
            <KpiCard
              label="Processed Frames"
              value={stats.processed_frames || 0}
              subtext="Frames analysed by the worker"
              tone="amber"
            />
            <KpiCard
              label="Conflict Candidates"
              value={stats.conflict_candidates || 0}
              subtext="Human verification required"
              tone="red"
            />
          </div>
          <div className="rounded-xl border border-navy-600 bg-navy-800 p-5">
            <h2 className="font-semibold">Detected road-user classes</h2>
            {Object.keys(uniqueByClass).length > 0 ? (
              <div className="mt-3 grid sm:grid-cols-2 lg:grid-cols-3 gap-2">
                {Object.entries(uniqueByClass).map(([name, count]) => (
                  <div
                    key={name}
                    className="rounded-lg border border-navy-600 bg-navy-900 px-3 py-2 text-sm"
                  >
                    <span className="text-slate-400">{name}</span>
                    <span className="float-right font-semibold text-slate-100">
                      {String(count)}
                    </span>
                  </div>
                ))}
              </div>
            ) : (
              <p className="mt-2 text-sm text-slate-400">
                No persistent object classes were recorded.
              </p>
            )}
          </div>
          {activeDetail?.annotated_video_path && (
            <div className="rounded-xl border border-navy-600 bg-navy-800 p-4">
              <h2 className="mb-3 font-semibold">Annotated detection video</h2>
              <video
                controls
                preload="metadata"
                className="w-full max-h-[520px] rounded-lg bg-black"
                src={api.annotatedVideoUrl(activeSession.session_id)}
              >
                Your browser does not support embedded video playback.
              </video>
            </div>
          )}
        </div>
      );
    }
    return (
      <div className="space-y-4">
        {activeDetail?.annotated_video_path && (
          <div className="rounded-xl border border-navy-600 bg-navy-800 p-4">
            <h2 className="mb-3 font-semibold">Annotated detection video</h2>
            <video
              controls
              preload="metadata"
              className="w-full max-h-[520px] rounded-lg bg-black"
              src={api.annotatedVideoUrl(activeSession.session_id)}
            >
              Your browser does not support embedded video playback.
            </video>
          </div>
        )}
        <div className="overflow-x-auto rounded-xl border border-navy-600 bg-navy-800">
          <table className="w-full text-left text-xs">
            <thead className="bg-navy-900 text-slate-400">
              <tr>
                <th className="px-3 py-3">Pair</th>
                <th className="px-3 py-3">Type</th>
                <th className="px-3 py-3">PET / overlap</th>
                <th className="px-3 py-3">Confidence</th>
                <th className="px-3 py-3">Review</th>
                <th className="px-3 py-3">Clip</th>
              </tr>
            </thead>
            <tbody>
              {activeEvents.map((event) => (
                <tr
                  key={event.event_id}
                  className="border-t border-navy-600 align-top"
                >
                  <td className="px-3 py-3">
                    <span className="font-semibold text-slate-100">
                      {event.pair_category}
                    </span>
                    <div className="text-slate-500">
                      {event.class_first} / {event.class_second}
                    </div>
                  </td>
                  <td className="px-3 py-3 text-slate-300">
                    <div>{event.event_type}</div>
                    <div className="text-slate-500">{event.movement_type}</div>
                  </td>
                  <td className="px-3 py-3 text-slate-300">
                    {event.is_overlap
                      ? `${event.overlap_duration_sec.toFixed(2)} s overlap`
                      : `${event.pet_seconds?.toFixed(2) ?? "—"} s PET`}
                  </td>
                  <td className="px-3 py-3 text-slate-300">
                    {Math.round(event.min_confidence * 100)}%
                  </td>
                  <td className="px-3 py-3">
                    <select
                      value={event.review_status}
                      onChange={async (e) => {
                        await api.updateEventReview(
                          event.event_id,
                          e.target.value,
                          event.review_notes,
                        );
                        if (activeSessionId) {
                          const detail = await api.getSession(activeSessionId);
                          setActiveEvents(detail.events);
                        }
                      }}
                      className="rounded border border-navy-600 bg-navy-900 px-2 py-1 text-slate-100"
                    >
                      <option>Needs Review</option>
                      <option>Confirmed</option>
                      <option>Rejected</option>
                    </select>
                  </td>
                  <td className="px-3 py-3">
                    {event.clip_path ? (
                      <a
                        href={api.eventClipUrl(event.event_id)}
                        target="_blank"
                        rel="noreferrer"
                        className="text-sky-400 hover:text-sky-300"
                      >
                        Open
                      </a>
                    ) : (
                      <span className="text-slate-500">Not available</span>
                    )}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </div>
    );
  };

  const renderHeatmaps = () => {
    if (!activeSessionId)
      return (
        <EmptyState
          title="No active session"
          description="Select a completed analysis session to view heatmaps."
        />
      );
    return (
      <div className="grid xl:grid-cols-2 gap-4">
        {[
          ["traffic_all", "Traffic-density heatmap"],
          ["conflict_all", "Conflict-candidate heatmap"],
        ].map(([kind, title]) => (
          <div
            key={kind}
            className="rounded-xl border border-navy-600 bg-navy-800 p-4"
          >
            <h2 className="mb-3 font-semibold">{title}</h2>
            <img
              src={api.heatmapUrl(activeSessionId, kind)}
              alt={title}
              className="w-full rounded-lg border border-navy-600 bg-navy-900"
            />
          </div>
        ))}
      </div>
    );
  };

  const renderRecommendations = () =>
    recommendations.length ? (
      <div className="grid lg:grid-cols-2 gap-4">
        {recommendations.map((rec) => (
          <div
            key={rec.rule_id}
            className="rounded-xl border border-navy-600 bg-navy-800 p-4"
          >
            <div className="flex items-center justify-between">
              <h2 className="font-semibold">{rec.category}</h2>
              <span className="text-xs text-amber-300">{rec.priority}</span>
            </div>
            <p className="mt-2 text-sm text-slate-300">{rec.trigger_summary}</p>
            <ul className="mt-3 list-disc space-y-1 pl-5 text-sm text-slate-300">
              {rec.audit_checks.map((check) => (
                <li key={check}>{check}</li>
              ))}
            </ul>
          </div>
        ))}
      </div>
    ) : (
      <EmptyState
        title="No recommendations"
        description="No deterministic audit triggers were generated for this session."
      />
    );

  const runComparison = async () => {
    if (
      !comparisonBefore ||
      !comparisonAfter ||
      comparisonBefore === comparisonAfter
    )
      return;
    try {
      setComparison(
        await api.compareSessions(comparisonBefore, comparisonAfter),
      );
    } catch (error) {
      setApiError(error instanceof Error ? error.message : "Comparison failed");
    }
  };

  const renderComparison = () => (
    <div className="space-y-4">
      <div className="grid md:grid-cols-2 gap-3 rounded-xl border border-navy-600 bg-navy-800 p-4">
        <select
          value={comparisonBefore}
          onChange={(e) => setComparisonBefore(e.target.value)}
          className="rounded-lg border border-navy-600 bg-navy-900 px-3 py-2 text-slate-100"
        >
          <option value="">Before session</option>
          {sessions.map((s) => (
            <option key={s.session_id} value={s.session_id}>
              {s.session_name}
            </option>
          ))}
        </select>
        <select
          value={comparisonAfter}
          onChange={(e) => setComparisonAfter(e.target.value)}
          className="rounded-lg border border-navy-600 bg-navy-900 px-3 py-2 text-slate-100"
        >
          <option value="">After session</option>
          {sessions.map((s) => (
            <option key={s.session_id} value={s.session_id}>
              {s.session_name}
            </option>
          ))}
        </select>
        <button
          type="button"
          onClick={() => void runComparison()}
          className="md:col-span-2 rounded-lg bg-blue-600 px-4 py-2 font-semibold"
        >
          Compare sessions
        </button>
      </div>
      {comparison && (
        <div className="space-y-4">
          <Banner kind="info">{comparison.disclaimer}</Banner>
          {comparison.warnings.length > 0 && (
            <Banner kind="warn">{comparison.warnings.join(" • ")}</Banner>
          )}
          <div className="overflow-x-auto rounded-xl border border-navy-600">
            <table className="w-full text-sm">
              <thead className="bg-navy-900 text-slate-400">
                <tr>
                  <th className="px-3 py-3 text-left">Metric</th>
                  <th className="px-3 py-3 text-right">Before</th>
                  <th className="px-3 py-3 text-right">After</th>
                  <th className="px-3 py-3 text-right">Change</th>
                </tr>
              </thead>
              <tbody>
                {comparison.metrics.map((metric) => (
                  <tr key={metric.metric} className="border-t border-navy-600">
                    <td className="px-3 py-3">{metric.metric}</td>
                    <td className="px-3 py-3 text-right">
                      {metric.before ?? "—"}
                    </td>
                    <td className="px-3 py-3 text-right">
                      {metric.after ?? "—"}
                    </td>
                    <td className="px-3 py-3 text-right">
                      {metric.pct_change == null
                        ? "—"
                        : `${metric.pct_change.toFixed(1)}%`}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>
      )}
    </div>
  );

  const renderReports = () => {
    if (!activeSession)
      return (
        <EmptyState
          title="No reports available"
          description="Completed sessions and generated reports appear here."
        />
      );
    const generate = async (
      type: "pdf" | "events_csv" | "stats_csv" | "json",
    ) => {
      try {
        const result = await api.generateReport(activeSession.session_id, type);
        window.open(
          api.reportDownloadUrl(activeSession.session_id, type),
          "_blank",
          "noopener,noreferrer",
        );
        await refresh();
      } catch (error) {
        setApiError(
          error instanceof Error ? error.message : "Report generation failed",
        );
      }
    };
    return (
      <div className="space-y-4">
        <div className="flex flex-col sm:flex-row sm:items-center sm:justify-between gap-3 rounded-xl border border-navy-600 bg-navy-800 p-5">
          <div>
            <h2 className="font-semibold">{activeSession.session_name}</h2>
            <p className="mt-1 text-sm text-slate-400">
              Generated outputs and uploaded video files for the active session.
            </p>
          </div>
          <button
            type="button"
            onClick={() => setDeleteDialogOpen(true)}
            className="inline-flex items-center justify-center gap-2 rounded-lg border border-red-500/50 bg-red-500/10 px-3.5 py-2 text-sm font-semibold text-red-300 hover:bg-red-500/20"
          >
            <Trash2 className="h-4 w-4" />
            Delete analysis
          </button>
        </div>
        <div className="grid sm:grid-cols-2 lg:grid-cols-4 gap-3">
          <button
            onClick={() => void generate("pdf")}
            className="rounded-xl border border-navy-600 bg-navy-800 p-4 text-left hover:border-blue-500"
          >
            <span className="font-semibold">PDF Report</span>
            <p className="mt-1 text-xs text-slate-400">
              Charts, findings, and limitations
            </p>
          </button>
          <button
            onClick={() => void generate("events_csv")}
            className="rounded-xl border border-navy-600 bg-navy-800 p-4 text-left hover:border-blue-500"
          >
            <span className="font-semibold">Events CSV</span>
            <p className="mt-1 text-xs text-slate-400">
              One row per conflict candidate
            </p>
          </button>
          <button
            onClick={() => void generate("stats_csv")}
            className="rounded-xl border border-navy-600 bg-navy-800 p-4 text-left hover:border-blue-500"
          >
            <span className="font-semibold">Statistics CSV</span>
            <p className="mt-1 text-xs text-slate-400">
              Exposure and road-user totals
            </p>
          </button>
          <button
            onClick={() => void generate("json")}
            className="rounded-xl border border-navy-600 bg-navy-800 p-4 text-left hover:border-blue-500"
          >
            <span className="font-semibold">JSON Summary</span>
            <p className="mt-1 text-xs text-slate-400">
              Full structured session summary
            </p>
          </button>
        </div>
        <section className="space-y-4">
          <div className="flex items-center justify-between">
            <h2 className="text-lg font-semibold">Session Statistics</h2>
            <span className="text-xs text-slate-400">
              Available directly on this page
            </span>
          </div>
          <div className="grid grid-cols-2 lg:grid-cols-4 gap-3">
            <KpiCard
              label="Road-User Tracks"
              value={activeSession.stats?.unique_road_users || 0}
              subtext="Persistent tracked objects"
              tone="blue"
            />
            <KpiCard
              label="Total Detections"
              value={activeSession.stats?.total_detections || 0}
              subtext="Bounding boxes across frames"
              tone="green"
            />
            <KpiCard
              label="Zone Passages"
              value={activeSession.exposure?.zone_passages || 0}
              subtext="Observed exposure denominator"
              tone="amber"
            />
            <KpiCard
              label="Conflict Candidates"
              value={
                activeSession.stats?.conflict_candidates ||
                activeEvents.length ||
                0
              }
              subtext="Potential interactions"
              tone="red"
            />
            <KpiCard
              label="Processed Frames"
              value={activeSession.stats?.processed_frames || 0}
              subtext={`${
                activeSession.video_metadata?.duration_sec?.toFixed?.(1) || 0
              } seconds analysed`}
              tone="blue"
            />
            <KpiCard
              label="Candidates / 1k"
              value={activeSession.exposure?.rate_per_1000_passages ?? "—"}
              subtext="Exposure-normalised rate"
              tone="red"
            />
            <KpiCard
              label="Overlap Events"
              value={activeSession.stats?.overlap_events || 0}
              subtext="Simultaneous zone occupancy"
              tone="amber"
            />
            <KpiCard
              label="Low-Confidence Events"
              value={activeSession.stats?.low_confidence_events || 0}
              subtext="Require manual verification"
              tone="amber"
            />
          </div>

          <div className="grid lg:grid-cols-2 gap-4">
            <div className="rounded-xl border border-navy-600 bg-navy-800 p-4">
              <h3 className="font-semibold">Detected Road-User Classes</h3>
              <div className="mt-3 overflow-x-auto">
                <table className="w-full text-sm">
                  <thead className="text-slate-400">
                    <tr>
                      <th className="py-2 text-left">Class</th>
                      <th className="py-2 text-right">Unique Tracks</th>
                      <th className="py-2 text-right">Zone Passages</th>
                    </tr>
                  </thead>
                  <tbody>
                    {Object.entries(
                      activeSession.stats?.unique_by_class || {},
                    ).map(([name, count]) => (
                      <tr key={name} className="border-t border-navy-600">
                        <td className="py-2">{name}</td>
                        <td className="py-2 text-right font-semibold">
                          {String(count)}
                        </td>
                        <td className="py-2 text-right">
                          {String(
                            activeSession.exposure?.passages_by_class?.[name] ||
                              0,
                          )}
                        </td>
                      </tr>
                    ))}
                    {Object.keys(activeSession.stats?.unique_by_class || {})
                      .length === 0 && (
                      <tr>
                        <td
                          colSpan={3}
                          className="py-4 text-center text-slate-500"
                        >
                          No class totals recorded
                        </td>
                      </tr>
                    )}
                  </tbody>
                </table>
              </div>
            </div>

            <div className="rounded-xl border border-navy-600 bg-navy-800 p-4">
              <h3 className="font-semibold">PET and Session Summary</h3>
              <dl className="mt-3 grid grid-cols-2 gap-x-4 gap-y-3 text-sm">
                {(
                  [
                    ["Mean PET", activeSession.pet_summary?.mean_pet],
                    ["Median PET", activeSession.pet_summary?.median_pet],
                    ["Minimum PET", activeSession.pet_summary?.min_pet],
                    ["Maximum PET", activeSession.pet_summary?.max_pet],
                    [
                      "Non-overlap Events",
                      activeSession.pet_summary?.non_overlap_count,
                    ],
                    [
                      "Overlap Events",
                      activeSession.pet_summary?.overlap_count,
                    ],
                    ["Confidence", activeSession.config?.confidence],
                    ["Frame Skip", activeSession.config?.frame_skip],
                  ] as const
                ).map(([label, value]) => (
                  <div
                    key={String(label)}
                    className="border-b border-navy-600 pb-2"
                  >
                    <dt className="text-xs text-slate-400">{String(label)}</dt>
                    <dd className="mt-1 font-semibold text-slate-100">
                      {typeof value === "number"
                        ? String(label).includes("PET")
                          ? `${value.toFixed(2)} s`
                          : String(value)
                        : "—"}
                    </dd>
                  </div>
                ))}
              </dl>
            </div>
          </div>

          <div className="rounded-xl border border-navy-600 bg-navy-800 p-4">
            <div className="flex items-center justify-between">
              <h3 className="font-semibold">Conflict Event Statistics</h3>
              <span className="text-xs text-slate-400">
                {activeEvents.length} rows
              </span>
            </div>
            {activeEvents.length > 0 ? (
              <div className="mt-3 overflow-x-auto">
                <table className="w-full text-sm">
                  <thead className="text-slate-400">
                    <tr>
                      <th className="py-2 text-left">Road-User Pair</th>
                      <th className="py-2 text-left">Movement</th>
                      <th className="py-2 text-right">PET / Overlap</th>
                      <th className="py-2 text-right">Confidence</th>
                      <th className="py-2 text-right">Review</th>
                    </tr>
                  </thead>
                  <tbody>
                    {activeEvents.slice(0, 100).map((event) => (
                      <tr
                        key={event.event_id}
                        className="border-t border-navy-600"
                      >
                        <td className="py-2">{event.pair_category}</td>
                        <td className="py-2 text-slate-300">
                          {event.movement_type}
                        </td>
                        <td className="py-2 text-right">
                          {event.is_overlap
                            ? `${event.overlap_duration_sec.toFixed(2)} s`
                            : event.pet_seconds == null
                              ? "—"
                              : `${event.pet_seconds.toFixed(2)} s`}
                        </td>
                        <td className="py-2 text-right">
                          {Math.round(event.min_confidence * 100)}%
                        </td>
                        <td className="py-2 text-right">
                          {event.review_status}
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            ) : (
              <p className="mt-3 text-sm text-slate-400">
                No conflict events met the screening threshold. Detection and
                passage totals remain displayed above.
              </p>
            )}
          </div>
        </section>
      </div>
    );
  };

  const deleteActiveSession = async () => {
    if (!activeSessionId) return;
    try {
      await api.deleteSession(activeSessionId, true);
      setDeleteDialogOpen(false);
      await refresh();
    } catch (error) {
      setDeleteDialogOpen(false);
      setApiError(
        error instanceof Error
          ? error.message
          : "Could not delete the analyzed session",
      );
    }
  };

  useEffect(() => {
    const handleKeyDown = (e: KeyboardEvent) => {
      if (e.key === "Escape") {
        setMobileOpen(false);
        setDeleteDialogOpen(false);
      }
    };
    window.addEventListener("keydown", handleKeyDown);
    return () => window.removeEventListener("keydown", handleKeyDown);
  }, []);

  let content: React.ReactNode;
  switch (page) {
    case "overview":
      content = renderOverview();
      break;
    case "analyze":
      content = renderAnalyze();
      break;
    case "investigation":
      content = renderInvestigation();
      break;
    case "heatmaps":
      content = renderHeatmaps();
      break;
    case "recommendations":
      content = renderRecommendations();
      break;
    case "comparison":
      content = renderComparison();
      break;
    case "reports":
      content = renderReports();
      break;
    case "about":
      content = (
        <div className="space-y-4 max-w-5xl">
          <Banner kind="warn">
            ConflictLens is a road-safety screening tool. Every candidate,
            metric, heatmap, and recommendation requires qualified human and
            engineering verification.
          </Banner>
          <div className="grid lg:grid-cols-2 gap-4">
            <section className="rounded-xl border border-navy-600 bg-navy-800 p-5">
              <h2 className="text-lg font-semibold">Project Context</h2>
              <p className="mt-3 text-sm leading-relaxed text-slate-300">
                ConflictLens converts fixed-camera intersection recordings into
                structured near-miss screening evidence for the Indian
                mixed-traffic environment. It helps engineers identify locations
                and interactions that deserve formal on-site review.
              </p>
              <p className="mt-3 text-sm leading-relaxed text-slate-300">
                It does not claim that a candidate caused a crash or predict
                future collisions. It identifies situations where objects occupy
                or approach the same conflict zone closely in time.
              </p>
            </section>
            <section className="rounded-xl border border-navy-600 bg-navy-800 p-5">
              <h2 className="text-lg font-semibold">Detection and Tracking</h2>
              <p className="mt-3 text-sm leading-relaxed text-slate-300">
                Ultralytics YOLO nano detection identifies supported COCO
                road-user classes. ByteTrack assigns persistent track IDs across
                frames. The system uses each object's bottom-centre point as its
                spatial reference.
              </p>
              <p className="mt-3 text-sm leading-relaxed text-slate-300">
                Pedestrians, cycles, bikes/motorcycles, cars, buses,
                lorries/trucks, tempos, auto-rickshaws/autos, and selected
                animals may be detected. When a vehicle cannot be identified
                confidently, it is displayed as a generic Vehicle instead of a
                false specific label.
              </p>
            </section>
            <section className="rounded-xl border border-navy-600 bg-navy-800 p-5">
              <h2 className="text-lg font-semibold">
                Conflict-Zone Methodology
              </h2>
              <p className="mt-3 text-sm leading-relaxed text-slate-300">
                The rectangular conflict zone is compared with each tracked
                object's reference point. Entry and exit times are calculated
                using the original source FPS.
              </p>
              <ul className="mt-3 list-disc space-y-2 pl-5 text-sm text-slate-300">
                <li>Overlapping zone intervals are simultaneous occupancy.</li>
                <li>
                  For non-overlapping intervals, PET is the later entry minus
                  the earlier exit.
                </li>
                <li>
                  Duplicate events for the same track pair and zone are
                  suppressed.
                </li>
              </ul>
            </section>
            <section className="rounded-xl border border-navy-600 bg-navy-800 p-5">
              <h2 className="text-lg font-semibold">
                Exposure and Recommendations
              </h2>
              <p className="mt-3 text-sm leading-relaxed text-slate-300">
                Candidates per 1,000 zone passages normalise candidate counts
                against observed exposure. This is not a crash-risk probability
                and must not be compared across incompatible sites.
              </p>
              <p className="mt-3 text-sm leading-relaxed text-slate-300">
                Recommendations are deterministic audit prompts, not engineering
                designs or legal safety certifications.
              </p>
            </section>
          </div>
          <section className="rounded-xl border border-navy-600 bg-navy-800 p-5">
            <h2 className="text-lg font-semibold">
              Scientific and Operational Limitations
            </h2>
            <div className="mt-3 grid md:grid-cols-2 gap-3 text-sm text-slate-300">
              <div className="rounded-lg border border-navy-600 p-3">
                <strong className="text-slate-100">
                  No physical calibration:
                </strong>{" "}
                The platform does not derive speed, acceleration, stopping
                distance, or collision probability from uncalibrated 2D
                coordinates.
              </div>
              <div className="rounded-lg border border-navy-600 p-3">
                <strong className="text-slate-100">
                  Stationary camera required:
                </strong>
                Moving or poorly mounted cameras can invalidate zones and
                trajectories.
              </div>
              <div className="rounded-lg border border-navy-600 p-3">
                <strong className="text-slate-100">
                  PET threshold caveat:
                </strong>{" "}
                The default is not a universal crash-risk boundary.
              </div>
              <div className="rounded-lg border border-navy-600 p-3">
                <strong className="text-slate-100">
                  Environmental effects:
                </strong>{" "}
                Glare, rain, low light, occlusion, and frame skipping can reduce
                detection quality.
              </div>
              <div className="rounded-lg border border-navy-600 p-3">
                <strong className="text-slate-100">No causality:</strong>{" "}
                Before-and-after differences do not independently prove that a
                change caused an effect.
              </div>
              <div className="rounded-lg border border-navy-600 p-3">
                <strong className="text-slate-100">
                  Human verification required:
                </strong>
                Review every candidate using the annotated video and event
                clips.
              </div>
            </div>
          </section>
          <section className="rounded-xl border border-navy-600 bg-navy-800 p-5">
            <h2 className="text-lg font-semibold">Privacy and Data Handling</h2>
            <ul className="mt-3 list-disc space-y-2 pl-5 text-sm text-slate-300">
              <li>
                Processing is performed by the connected persistent worker
                rather than the serverless interface.
              </li>
              <li>
                No facial recognition, licence-plate recognition, or individual
                identification is performed.
              </li>
              <li>
                Sessions and generated files are stored by the worker and can be
                deleted through session management.
              </li>
              <li>
                Uploaded footage should be handled according to applicable
                privacy and retention policies.
              </li>
            </ul>
          </section>
        </div>
      );
      break;
  }

  return (
    <>
      <div className="flex min-h-screen bg-navy-900 text-slate-100">
        <Sidebar
          page={page}
          onSelectPage={setPage}
          sessions={sessions}
          activeSessionId={activeSessionId}
          onSelectSession={setActiveSessionId}
          health={health}
          mobileOpen={mobileOpen}
          onToggleMobile={() => setMobileOpen((v) => !v)}
        />
        <main className="min-w-0 flex-1 px-4 pb-8 pt-16 lg:px-8 lg:pt-7">
          <header className="mb-5 flex items-end justify-between gap-4">
            <div>
              <div className="text-[11px] font-semibold uppercase tracking-widest text-sky-400">
                ConflictLens
              </div>
              <h1 className="mt-1 text-2xl font-bold text-slate-100">
                {PAGE_TITLES[page]}
              </h1>
            </div>
            {info && (
              <div className="hidden sm:flex items-center gap-2 text-xs text-slate-500">
                <Video className="w-4 h-4" />v{info.version}
              </div>
            )}
          </header>
          {content}
        </main>
      </div>
      <ConfirmDialog
        open={deleteDialogOpen}
        title="Delete analysis and videos?"
        message="This permanently deletes the session database record, annotated video, original uploaded video, preview frame, event clips, and generated reports. This action cannot be undone."
        confirmLabel="Delete permanently"
        onConfirm={() => void deleteActiveSession()}
        onCancel={() => setDeleteDialogOpen(false)}
      />
    </>
  );
}

export default App;
