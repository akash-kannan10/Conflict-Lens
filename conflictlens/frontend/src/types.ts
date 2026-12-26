export type NavPage =
  | 'overview'
  | 'analyze'
  | 'investigation'
  | 'heatmaps'
  | 'recommendations'
  | 'comparison'
  | 'reports'
  | 'about';

export interface HealthResponse {
  status: string;
  mode: 'full-worker' | 'vercel-serverless' | string;
  heavy_processing_available: boolean;
  storage_backend: string;
  max_upload_mb?: number;
  version: string;
  sessions_count?: number;
  note?: string;
}

export interface ProjectInfo {
  app_name: string;
  app_title: string;
  version: string;
  hackathon_name: string;
  hackathon_theme: string;
  model_candidates: string[];
  supported_classes: string[];
  defaults: {
    confidence: number;
    imgsz: number;
    frame_skip: number;
    max_duration_sec: number;
    pet_threshold_sec: number;
  };
  labels: {
    candidate_label: string;
    audit_label: string;
    review_statuses: string[];
  };
  disclaimers: {
    calibration: string;
    pet_threshold: string;
    exposure: string;
    comparison: string;
    stationary_camera: string;
    indian_traffic_classes: string;
  };
}

export interface ConflictZoneConfig {
  x: number;
  y: number;
  width: number;
  height: number;
  zone_id?: string;
  name?: string;
}

export interface VideoMetadata {
  filename: string;
  path?: string;
  width: number;
  height: number;
  fps: number;
  total_frames: number;
  duration_sec: number;
  file_size_mb: number;
  codec: string;
  is_valid: boolean;
  error_message?: string;
}

export interface StabilityResult {
  status: string;
  is_stationary_likely: boolean;
  median_shift_px: number;
  max_shift_px: number;
  note: string;
}

export interface ValidateVideoResponse {
  upload_token: string;
  metadata: VideoMetadata;
  stability: StabilityResult;
  default_zone: ConflictZoneConfig;
  frame0_data_url: string | null;
}

export interface AnalysisJob {
  job_id: string;
  session_name: string;
  status: 'queued' | 'running' | 'completed' | 'failed';
  progress: number;
  message: string;
  session_id: string | null;
  error: string | null;
  created_at: string;
  updated_at: string;
}

export interface SessionSummary {
  session_id: string;
  session_name: string;
  created_at: string;
  video_metadata: VideoMetadata;
  stats: Record<string, any>;
  exposure: Record<string, any>;
  pet_summary: Record<string, any>;
  config: Record<string, any>;
  export_paths?: Record<string, string>;
}

export interface ConflictEvent {
  event_id: string;
  session_id?: string;
  zone_id: string;
  track_id_first: number;
  track_id_second: number;
  class_first: string;
  class_second: string;
  pair_category: string;
  movement_type: string;
  event_type: string;
  is_overlap: boolean;
  pet_seconds: number | null;
  overlap_duration_sec: number;
  event_timestamp: number;
  first_entry_time: number;
  first_exit_time: number;
  second_entry_time: number;
  second_exit_time: number;
  confidence_first: number;
  confidence_second: number;
  min_confidence: number;
  involves_pedestrian: boolean;
  involves_two_wheeler: boolean;
  involves_animal: boolean;
  is_low_confidence: boolean;
  reliability_flags: string[];
  event_point: [number, number];
  trajectory_first: number[][];
  trajectory_second: number[][];
  review_status: 'Needs Review' | 'Confirmed' | 'Rejected' | string;
  review_notes: string;
  clip_path: string | null;
}

export interface SessionDetail extends SessionSummary {
  trajectories: Record<string, number[][]>;
  track_classes: Record<string, string>;
  zone_intervals: Record<string, any>[];
  model_info: Record<string, any>;
  annotated_video_path: string | null;
  preview_frame_path: string | null;
}

export interface AuditRecommendation {
  rule_id: string;
  category: string;
  priority: string;
  trigger_summary: string;
  supporting_event_count: number;
  audit_checks: string[];
  label: string;
}

export interface ComparisonResponse {
  before: Record<string, any>;
  after: Record<string, any>;
  metrics: {
    metric: string;
    unit: string;
    before: number | null;
    after: number | null;
    abs_change: number | null;
    pct_change: number | null;
  }[];
  categories: {
    pair_category: string;
    before: number;
    after: number;
    abs_change: number;
    pct_change: number | null;
  }[];
  warnings: string[];
  disclaimer: string;
}
