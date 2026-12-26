import React, { useEffect, useRef, useState } from "react";
import { BarChart3, Database, ExternalLink, Upload, Video } from "lucide-react";
import { api } from "./api";
import { Banner } from "./components/Banner";
import { EmptyState } from "./components/EmptyState";
import { KpiCard } from "./components/KpiCard";
import { Sidebar } from "./components/Sidebar";
import type {
  AnalysisJob,
  HealthResponse,
  NavPage,
  ProjectInfo,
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
  const [confidence, setConfidence] = useState(0.5);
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
      setActiveSessionId(
        (current) => current || s.sessions?.[0]?.session_id || null,
      );
    } catch (error) {
      setApiError(
        error instanceof Error ? error.message : "Unable to reach the API",
      );
    }
  };

  useEffect(() => {
    void refresh();
  }, []);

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

  const renderPlaceholder = (title: string, description: string) => (
    <EmptyState title={title} description={description} />
  );

  let content: React.ReactNode;
  switch (page) {
    case "overview":
      content = renderOverview();
      break;
    case "analyze":
      content = renderAnalyze();
      break;
    case "investigation":
      content = renderPlaceholder(
        "No investigation selected",
        "Select an analysis session with detected conflict candidates to review events.",
      );
      break;
    case "heatmaps":
      content = renderPlaceholder(
        "Heatmap unavailable",
        "Heatmaps are generated from a completed worker analysis.",
      );
      break;
    case "recommendations":
      content = renderPlaceholder(
        "No recommendations yet",
        "Complete an analysis to generate deterministic, human-reviewed safety audit checks.",
      );
      break;
    case "comparison":
      content = renderPlaceholder(
        "Comparison requires two sessions",
        "Save before-and-after analysis sessions on the worker to compare them.",
      );
      break;
    case "reports":
      content = activeSession ? (
        <div className="rounded-xl border border-navy-600 bg-navy-800 p-5">
          <h2 className="font-semibold">{activeSession.session_name}</h2>
          <p className="text-sm text-slate-400 mt-2">
            PDF, CSV, and JSON exports are available through the persistent
            worker API.
          </p>
        </div>
      ) : (
        renderPlaceholder(
          "No reports available",
          "Completed sessions and generated reports appear here.",
        )
      );
      break;
    case "about":
      content = (
        <div className="max-w-3xl space-y-4">
          <Banner kind="warn">
            ConflictLens is a road-safety screening tool. Every output requires
            qualified human verification.
          </Banner>
          <div className="rounded-xl border border-navy-600 bg-navy-800 p-5 text-sm leading-relaxed text-slate-300">
            <p>
              <strong className="text-slate-100">ConflictLens</strong> converts
              fixed-camera intersection footage into structured near-miss
              candidates using detection, tracking, conflict-zone occupancy,
              approximate PET, exposure normalization, and audit prompts.
            </p>
            <p className="mt-3">
              It does not estimate physical speeds, collision probability, or
              crash causation.
            </p>
          </div>
        </div>
      );
      break;
  }

  return (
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
  );
}

export default App;
