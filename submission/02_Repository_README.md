# ConflictLens

**AI-Assisted Near-Miss Detection and Road Safety Intelligence Platform for Indian Mixed-Traffic Intersections**

*Built for Road Safety Hackathon 2027, IIT Madras — Theme: Protecting Two-Wheeler Riders and Pedestrians.*

---

## 1. Overview

**ConflictLens** is a local-first Python and Streamlit application that converts ordinary fixed-camera intersection videos into structured, human-verifiable road-safety screening intelligence. All video decoding, object detection, tracking, Post-Encroachment Time (PET) screening, SQLite persistence, and PDF/CSV/JSON reporting happen entirely on the user's machine—with **no login**, **no external API keys**, and **no cloud uploads**.

## 2. Real-World Problem Statement

Traditional road-safety assessments rely heavily on historical crash records and brief manual observations. Dangerous interactions involving pedestrians, two-wheelers, and motor vehicles occur far more often than actual collisions and frequently go unrecorded in crash databases.

## 3. Proposed Solution

ConflictLens detects and tracks supported road users in stationary camera footage, monitors passages through a user-configured rectangular conflict zone, estimates approximate zone-based PET between pairs of tracks, normalizes counts against observed zone exposure, and guides human reviewers toward relevant engineering audit checks.

## 4. Key Features

- **Video Upload & Validation:** Supports MP4, AVI, MOV, and MKV (where OpenCV supports the codec), displaying duration, resolution, FPS, and a preview. Includes an optical-flow camera-stability heuristic warning when footage appears handheld or shaky.
- **YOLO Nano Detection & ByteTrack Tracking:** Uses a lightweight pretrained Ultralytics YOLO nano model (preferring `yolo26n.pt`, falling back transparently to `yolo11n.pt` or `yolov8n.pt`) paired with ByteTrack persistent IDs.
- **Configurable Conflict Zone:** Adjustable X, Y, width, and height controls overlaid live on the first video frame. Tracks occupancy via bottom-centre bounding-box points.
- **Approximate Zone-Based PET Analysis:** Separates simultaneous zone occupancy from non-overlapping PET gaps (`PET = Second entry − First exit` in true temporal order), prevents duplicate events per track pair and zone, flags low-confidence or short tracks, and labels all outputs **Potential Conflict Candidates – Human Verification Required**.
- **Conflict Classification:** Canonical road-user pair categories (e.g., `Pedestrian–Motorcycle`, `Motorcycle–Car`, `Bicycle–Vehicle`, `Animal–Vehicle`) and conservative movement types (`Crossing`, `Turning`, `Other`, `Unclassified`).
- **Exposure-Aware Screening Metric:** `Candidates per 1,000 detected zone passages` with explicit denominators shown alongside every rate.
- **Dashboard & Heatmaps:** Dark-navy Plotly dashboard with 6 KPI cards, 6 charts, empty states, and clearly distinguished ordinary traffic-density vs. conflict-candidate heatmaps in original image coordinates.
- **Conflict Investigation:** Filterable event table, event trajectory plots, extracted verification clips, and local SQLite persistence for human review decisions (`Confirmed` / `Rejected` / `Needs Review`) and notes.
- **Rule-Based Safety Audit Recommendations:** Deterministic audit-check prompts labelled **Suggested Safety Audit Checks – Engineering Review Required**.
- **Before-and-After Comparison:** Observational comparison across two saved SQLite sessions with percentage differences and automatic warnings for mismatched duration, resolution, conflict zone, threshold, or traffic volume.
- **Reports & Session Management:** Exportable ReportLab PDF report (with charts and heatmaps), CSV event data, CSV road-user statistics, and JSON summary, plus full deletion of stored sessions and generated files.

## 5. Architecture

```text
conflictlens/
├── app.py                     # Main Streamlit entrypoint & sidebar navigation
├── config.py                  # Constants, COCO classes, thresholds, disclaimers
├── requirements.txt           # Lightweight Vercel API dependencies
├── requirements-local.txt     # Streamlit, YOLO, OpenCV, worker dependencies
├── README.md                  # This documentation
├── LICENSE_NOTICES.md         # Third-party software, model & dataset notices
├── .gitignore
├── core/
│   ├── conflict_zone.py       # ConflictZone geometry, overlay & occupancy tracker
│   ├── detector.py            # Ultralytics YOLO nano loader (yolo26n -> yolo11n)
│   ├── tracker.py             # ByteTrack integration, TrackStore & frame drawing
│   ├── video_processor.py     # Validation, stability check, processing & clip extraction
│   ├── pet_analyzer.py        # PET & overlap calculation, dedup, classification
│   ├── exposure_analyzer.py   # Exposure rates & before-and-after comparison math
│   ├── heatmap_generator.py   # Traffic-density vs conflict-candidate heatmaps
│   ├── recommendation_engine.py # Rule-based safety audit check library
│   ├── report_generator.py    # ReportLab PDF, CSV & JSON exports
│   └── session_manager.py     # Local SQLite persistence & file cleanup
├── ui/
│   ├── styles.py              # Dark-navy theme, KPI cards, badges, empty states
│   ├── dashboard.py           # Overview page
│   ├── video_analysis.py      # Analyze Video page
│   ├── investigation.py       # Conflict Investigation page
│   ├── heatmaps.py            # Heatmaps page
│   ├── recommendations.py     # Recommendations page
│   ├── comparison.py          # Before-and-After Comparison page
│   ├── reports.py             # Reports & Session Management page
│   └── about.py               # About and Limitations page
├── tests/
│   ├── test_pet.py            # Synthetic PET/zone/dedup/movement tests
│   ├── test_exposure.py       # Synthetic exposure-rate tests
│   ├── test_conflicts.py      # Synthetic classification/validation/PDF/CSV/JSON tests
│   └── test_comparison.py     # Synthetic comparison & SQLite persistence tests
├── data/                      # Local SQLite database & temp uploads (gitignored)
├── outputs/                   # Annotated videos, clips, reports (gitignored)
└── models/                    # Local YOLO weights cache (gitignored)
```

## 6. Technologies Used

- Python 3.11 (compatible with 3.11/3.12+)
- Streamlit
- Ultralytics YOLO + ByteTrack
- OpenCV
- NumPy, SciPy, Pandas
- Plotly (interactive UI charts) & Matplotlib (PDF charts)
- SQLite (stdlib `sqlite3`)
- ReportLab (PDF reporting)
- Pytest

## 7. Installation (Windows — Python Launcher)

1. Open PowerShell inside the `conflictlens` folder.
2. Check available Python versions:
   ```powershell
   py --list
   ```
3. Create a virtual environment (prefer Python 3.11 or 3.12):
   ```powershell
   py -3.11 -m venv .venv
   ```
4. Activate the virtual environment:
   ```powershell
   .\.venv\Scripts\Activate.ps1
   ```
5. Install dependencies:
   ```powershell
   python -m pip install --upgrade pip
   pip install -r requirements-local.txt
   ```

*(On Linux/macOS: `python3 -m venv .venv`, `source .venv/bin/activate`, `pip install -r requirements-local.txt`.)*

## 8. How to Run

With the virtual environment activated:

```powershell
python -m streamlit run app.py
```

The application opens locally in your browser (typically `http://localhost:8501`).

## 9. How to Analyse a Road Video

1. Go to **Analyze Video** in the sidebar.
2. Upload a stationary intersection video (`MP4`, `AVI`, `MOV`, or `MKV`).
3. Inspect the video metadata and camera-stability heuristic.
4. Adjust the rectangular **Conflict Zone** (`X`, `Y`, `Width`, `Height`) on the first frame.
5. Configure confidence threshold, YOLO processing resolution (`imgsz`), frame sampling interval, maximum duration limit, and PET screening threshold.
6. Click **Run ConflictLens Analysis**.
7. Review KPIs in **Overview**, inspect and verify candidates in **Conflict Investigation**, examine spatial patterns in **Heatmaps**, review **Recommendations**, compare two sessions in **Before-and-After Comparison**, and export PDF/CSV/JSON deliverables in **Reports**.

## 10. How PET Is Estimated

1. Each tracked object is represented by the **bottom-centre** point of its bounding box.
2. Timestamps are calculated strictly from the original source FPS (`frame_idx / fps`), accounting accurately for skipped frames.
3. Entry and exit times inside the user-defined rectangular conflict zone are recorded for each track passage (using a short grace period to absorb brief missed detections).
4. For pairs of distinct track IDs occupying the same zone:
   - If intervals overlap: flagged separately as **Simultaneous Zone Occupancy** with overlap duration recorded.
   - If intervals do not overlap: `PET = Second object's entry time − First object's exit time`.
5. Only non-overlapping gaps at or below the user-configured screening threshold (default `3.0 s`) and overlaps are kept. Duplicate events for the same track pair in the same zone are suppressed.

## 11. Running Unit Tests

All unit tests use clearly labelled **synthetic** data strictly for mathematical and integration verification:

```powershell
python -m pytest -v
```

## 12. Model & Dataset Attribution

Pretrained Ultralytics YOLO nano checkpoints are trained on the **MS COCO** dataset. Supported road-user classes are strictly limited to COCO classes (`person`, `bicycle`, `car`, `motorcycle`, `bus`, `truck`, `bird`, `cat`, `dog`, `horse`, `sheep`, `cow`, `elephant`, `bear`, `zebra`, `giraffe`).

See [`LICENSE_NOTICES.md`](LICENSE_NOTICES.md) for detailed software licenses and attribution notices.

## 13. Known Limitations

- **No camera calibration / no physical speeds:** Zone-based PET is computed in 2D image coordinates and video timestamps. Physical speed (km/h) and collision probability are intentionally not estimated.
- **No universal PET threshold:** The screening threshold is a user-adjustable filter for human review, not a validated crash-risk boundary.
- **Stationary camera required:** Handheld or moving camera footage invalidates conflict zones and trajectory interpretations.
- **Indian mixed-traffic classes:** Auto-rickshaws, e-rickshaws, tractors, and handcarts are not dedicated classes in standard COCO-pretrained weights and may be missed or misclassified.
- **Real-world conditions:** Occlusion, low light, night-time glare, rain, camera angle, and high frame-skip intervals reduce detection recall and increase tracker ID switches.
- **Observational comparisons:** Before-and-after differences do not independently prove causation without controlled study of traffic volume, weather, lighting, and exposure.
- **Privacy:** Local processing only; no facial recognition, licence-plate reading, or individual identification.

## 14. Future Scope

- Custom fine-tuning on annotated Indian mixed-traffic datasets (auto-rickshaws, e-rickshaws, tempo travellers, pushcarts).
- Optional manual homography calibration for ground-plane metric trajectories where site measurements are available.
- Multi-zone polygon conflict regions and lane-direction movement templates.
- Batch processing queue for multi-hour CCTV archives with configurable peak-hour sampling.

## 15. Deployment

For lightweight serverless deployment (e.g., Vercel):

1. Install [Vercel CLI](https://vercel.com/docs/cli):
   ```bash
   npm i -g vercel
   ```
2. In this project directory, run:
   ```bash
   vercel
   ```
3. Follow the prompts to deploy.

## 16. Deploy the website to Vercel

1. Push the project to GitHub.
2. Import the repository in Vercel and set the **Root Directory** to `conflictlens`.
3. Vercel will use `vercel.json` to build `frontend/` and deploy `api/index.py`.
4. Leave `VITE_API_BASE_URL` empty for same-origin serverless demo endpoints.
5. For full YOLO/ByteTrack analysis, deploy `backend.main:app` on a persistent Python host and set `VITE_API_BASE_URL` to that worker URL.
6. Set `ALLOWED_ORIGINS` on the worker to include the Vercel frontend origin.

The Vercel serverless API intentionally does not run heavy video processing.
