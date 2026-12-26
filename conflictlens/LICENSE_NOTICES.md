# Software, Model & Dataset License Notices

ConflictLens is a local-first research and hackathon prototype built for **Road Safety Hackathon 2027, IIT Madras**. Users deploying or redistributing this project must review and comply with the licenses of all bundled and installed third-party components.

## Core Python Dependencies

| Component | Purpose | Typical License | Notes |
| --- | --- | --- | --- |
| **Streamlit** | Local web UI framework | Apache-2.0 | Copyright Snowflake Inc. |
| **Ultralytics YOLO** | Object detection & ByteTrack wrapper | **AGPL-3.0** (or Enterprise license) | Review Ultralytics licensing before proprietary/commercial redistribution. |
| **ByteTrack** (via Ultralytics) | Multi-object tracking association | MIT (original ByteTrack repo) | Integrated via Ultralytics tracker configuration (`bytetrack.yaml`). |
| **OpenCV (`opencv-python`)** | Video I/O, optical flow, drawing, heatmaps | Apache-2.0 | Built with FFmpeg/platform codecs where available. |
| **NumPy** | Numerical arrays | BSD-3-Clause | |
| **SciPy** | Scientific computing utilities | BSD-3-Clause | |
| **Pandas** | Tabular analytics | BSD-3-Clause | |
| **Plotly** | Interactive dashboard visualisations | MIT | |
| **Matplotlib** | Static chart rendering for PDF reports | PSF-based | |
| **Pillow** | Image handling | HPND / MIT-CMU | |
| **ReportLab** | PDF report generation | BSD-3-Clause | |
| **lap** | Linear assignment solver for ByteTrack | BSD-2-Clause | |
| **SQLite** | Local embedded database (Python stdlib) | Public Domain | |
| **Pytest** | Unit testing framework | MIT | |

## Pretrained Model Weights & Dataset Attribution

- **YOLO Nano Checkpoints (`yolo26n.pt` / `yolo11n.pt` / `yolov8n.pt`):** Downloaded locally at runtime via Ultralytics if not already cached in `models/`. Model weights inherit Ultralytics' licensing terms (AGPL-3.0 unless covered by a commercial Enterprise license).
- **MS COCO Dataset:** Standard pretrained weights are trained on Microsoft Common Objects in Context (MS COCO; annotations licensed under CC BY 4.0). Attribution: Lin et al., *Microsoft COCO: Common Objects in Context*, ECCV 2014.

## Privacy & Ethical Use Statement

- ConflictLens processes all video locally on the host device without uploading footage or metadata to external cloud services.
- ConflictLens does not perform facial recognition, licence-plate reading (ANPR), or identification of individuals.
- Automatically detected interactions are strictly **Potential Conflict Candidates – Human Verification Required**, not verified crashes or enforcement evidence.
