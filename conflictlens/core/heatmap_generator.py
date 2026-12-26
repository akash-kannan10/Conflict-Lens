"""Trajectory-density and conflict-candidate heatmaps in actual video image coordinates."""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

from config import PEDESTRIAN_CLASSES, TWO_WHEELER_CLASSES
from core.conflict_zone import ConflictZone, draw_conflict_zone


def _build_density_grid(
    points: Sequence[Tuple[float, float]],
    width: int,
    height: int,
    sigma: float = 28.0,
) -> np.ndarray:
    """Accumulate 2D Gaussian-smoothed density map in original image coordinates."""
    w = max(1, int(width))
    h = max(1, int(height))
    grid = np.zeros((h, w), dtype=np.float32)

    for px, py in points:
        ix = int(round(px))
        iy = int(round(py))
        if 0 <= ix < w and 0 <= iy < h:
            grid[iy, ix] += 1.0

    if not np.any(grid):
        return grid

    ksize = int(max(3, round(sigma * 3) | 1))
    # Cap kernel size so very high-res videos remain fast on CPU.
    ksize = min(ksize, 151)
    if ksize % 2 == 0:
        ksize += 1
    density = cv2.GaussianBlur(grid, (ksize, ksize), sigmaX=sigma, sigmaY=sigma)
    max_val = float(density.max())
    if max_val > 0:
        density /= max_val
    return density


def extract_trajectory_points(
    trajectories: Dict[str, Any] | Dict[int, Sequence[Tuple[float, float, float]]],
    class_filter: Optional[set[str]] = None,
    track_classes: Optional[Dict[str, str]] = None,
) -> List[Tuple[float, float]]:
    """Extract (x, y) bottom-centre points from stored track trajectories."""
    points: List[Tuple[float, float]] = []
    for tid_key, traj in trajectories.items():
        if class_filter is not None and track_classes is not None:
            cls = str(track_classes.get(str(tid_key), track_classes.get(tid_key, ""))).lower()
            if cls not in class_filter:
                continue
        for item in traj:
            if len(item) >= 2:
                points.append((float(item[0]), float(item[1])))
    return points


def extract_event_points(
    events: Sequence[Dict[str, Any]],
    mode: str = "all",
) -> List[Tuple[float, float]]:
    """Extract spatial conflict-candidate coordinates for ``all``, ``pedestrian``, or ``two_wheeler``."""
    pts: List[Tuple[float, float]] = []
    for ev in events:
        if mode == "pedestrian" and not ev.get("involves_pedestrian"):
            continue
        if mode == "two_wheeler" and not ev.get("involves_two_wheeler"):
            continue
        ep = ev.get("event_point")
        if ep and len(ep) >= 2:
            pts.append((float(ep[0]), float(ep[1])))
    return pts


def render_heatmap_overlay(
    background_bgr: Optional[np.ndarray],
    points: Sequence[Tuple[float, float]],
    width: int,
    height: int,
    colormap: int = cv2.COLORMAP_TURBO,
    sigma: float = 28.0,
    alpha: float = 0.58,
    zone: Optional[ConflictZone] = None,
    title: Optional[str] = None,
    draw_markers: bool = False,
) -> np.ndarray:
    """Render a heat-density overlay onto a background video frame (or dark canvas).

    Returns a BGR uint8 image matching ``(height, width, 3)``.
    """
    w = max(1, int(width))
    h = max(1, int(height))

    if background_bgr is not None and background_bgr.size > 0:
        if background_bgr.shape[1] != w or background_bgr.shape[0] != h:
            canvas = cv2.resize(background_bgr, (w, h))
        else:
            canvas = background_bgr.copy()
        # Slightly darken background frame so heatmap stands out clearly.
        canvas = cv2.convertScaleAbs(canvas, alpha=0.68, beta=-10)
    else:
        canvas = np.full((h, w, 3), (32, 17, 10), dtype=np.uint8)  # dark navy BGR

    density = _build_density_grid(points, w, h, sigma=sigma)
    if np.any(density):
        heat_u8 = np.clip(density * 255.0, 0, 255).astype(np.uint8)
        colored = cv2.applyColorMap(heat_u8, colormap)
        mask = (density > 0.04).astype(np.float32)[..., None] * alpha
        blended = canvas.astype(np.float32) * (1.0 - mask) + colored.astype(np.float32) * mask
        canvas = np.clip(blended, 0, 255).astype(np.uint8)

    if draw_markers:
        for px, py in points:
            ix, iy = int(round(px)), int(round(py))
            if 0 <= ix < w and 0 <= iy < h:
                cv2.circle(canvas, (ix, iy), max(4, int(min(w, h) / 110)), (255, 255, 255), 1, cv2.LINE_AA)
                cv2.circle(canvas, (ix, iy), max(3, int(min(w, h) / 140)), (68, 68, 239), -1, cv2.LINE_AA)

    if zone is not None:
        canvas = draw_conflict_zone(
            canvas,
            zone,
            color_bgr=(248, 189, 56),  # cyan-blue in BGR
            alpha=0.06,
            thickness=2,
            label="Conflict Zone",
        )

    if title:
        bar_h = max(30, int(h * 0.065))
        overlay = canvas.copy()
        cv2.rectangle(overlay, (0, 0), (w, bar_h), (24, 14, 10), -1)
        cv2.addWeighted(overlay, 0.72, canvas, 0.28, 0, canvas)
        scale = max(0.48, min(0.85, w / 1400.0))
        cv2.putText(
            canvas,
            title,
            (12, int(bar_h * 0.68)),
            cv2.FONT_HERSHEY_SIMPLEX,
            scale,
            (241, 245, 249),
            1,
            cv2.LINE_AA,
        )

    return canvas


def generate_heatmap_bundle(
    background_bgr: Optional[np.ndarray],
    trajectories: Dict[str, Any],
    track_classes: Dict[str, str],
    events: Sequence[Dict[str, Any]],
    width: int,
    height: int,
    zone: Optional[ConflictZone] = None,
) -> Dict[str, Dict[str, Any]]:
    """Generate distinct traffic-density and conflict-candidate heatmaps."""
    all_traj_pts = extract_trajectory_points(trajectories)
    ped_traj_pts = extract_trajectory_points(trajectories, PEDESTRIAN_CLASSES, track_classes)
    tw_traj_pts = extract_trajectory_points(trajectories, TWO_WHEELER_CLASSES, track_classes)

    all_ev_pts = extract_event_points(events, "all")
    ped_ev_pts = extract_event_points(events, "pedestrian")
    tw_ev_pts = extract_event_points(events, "two_wheeler")

    return {
        "traffic_all": {
            "title": "Ordinary Traffic Trajectory Density (All Road Users)",
            "kind": "traffic_density",
            "point_count": len(all_traj_pts),
            "image_bgr": render_heatmap_overlay(
                background_bgr,
                all_traj_pts,
                width,
                height,
                colormap=cv2.COLORMAP_VIRIDIS,
                sigma=max(14.0, min(w := width, height) * 0.045),
                alpha=0.58,
                zone=zone,
                title=f"Traffic Trajectory Density (All Users, n={len(all_traj_pts)} pts)",
            ),
        },
        "conflict_all": {
            "title": "Potential Conflict Candidate Concentration (All Pairs)",
            "kind": "conflict_candidate",
            "point_count": len(all_ev_pts),
            "image_bgr": render_heatmap_overlay(
                background_bgr,
                all_ev_pts,
                width,
                height,
                colormap=cv2.COLORMAP_INFERNO,
                sigma=max(20.0, min(w, height) * 0.07),
                alpha=0.68,
                zone=zone,
                title=f"Conflict Candidates (All Pairs, n={len(all_ev_pts)} events)",
                draw_markers=True,
            ),
        },
        "conflict_pedestrian": {
            "title": "Pedestrian-Related Conflict Candidate Concentration",
            "kind": "conflict_candidate",
            "point_count": len(ped_ev_pts),
            "image_bgr": render_heatmap_overlay(
                background_bgr,
                ped_ev_pts,
                width,
                height,
                colormap=cv2.COLORMAP_HOT,
                sigma=max(22.0, min(w, height) * 0.075),
                alpha=0.68,
                zone=zone,
                title=f"Pedestrian-Involved Candidates (n={len(ped_ev_pts)} events)",
                draw_markers=True,
            ),
        },
        "conflict_two_wheeler": {
            "title": "Two-Wheeler-Related Conflict Candidate Concentration",
            "kind": "conflict_candidate",
            "point_count": len(tw_ev_pts),
            "image_bgr": render_heatmap_overlay(
                background_bgr,
                tw_ev_pts,
                width,
                height,
                colormap=cv2.COLORMAP_PLASMA,
                sigma=max(22.0, min(w, height) * 0.075),
                alpha=0.68,
                zone=zone,
                title=f"Two-Wheeler-Involved Candidates (n={len(tw_ev_pts)} events)",
                draw_markers=True,
            ),
        },
        "traffic_pedestrian": {
            "title": "Pedestrian Movement Density (Ordinary Traffic)",
            "kind": "traffic_density",
            "point_count": len(ped_traj_pts),
            "image_bgr": render_heatmap_overlay(
                background_bgr,
                ped_traj_pts,
                width,
                height,
                colormap=cv2.COLORMAP_OCEAN,
                sigma=max(14.0, min(w, height) * 0.045),
                alpha=0.58,
                zone=zone,
                title=f"Pedestrian Movement Density (n={len(ped_traj_pts)} pts)",
            ),
        },
        "traffic_two_wheeler": {
            "title": "Two-Wheeler Movement Density (Ordinary Traffic)",
            "kind": "traffic_density",
            "point_count": len(tw_traj_pts),
            "image_bgr": render_heatmap_overlay(
                background_bgr,
                tw_traj_pts,
                width,
                height,
                colormap=cv2.COLORMAP_CIVIDIS,
                sigma=max(14.0, min(w, height) * 0.045),
                alpha=0.58,
                zone=zone,
                title=f"Two-Wheeler Movement Density (n={len(tw_traj_pts)} pts)",
            ),
        },
    }
