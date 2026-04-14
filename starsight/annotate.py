"""Overlay constellation lines, star names, and labels on a solved image.

Given a solved (RA, DEC, FOV, roll) and the original photograph, projects
catalog stars and constellation stick figures into pixel coordinates and
draws them as a green overlay matching the astrometry.net visual style.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import cv2
import numpy as np

from . import parse
from .camera import CameraParams, _rotation_matrix, _equatorial_to_cartesian

# Path to Stellarium modern sky culture JSON (constellation lines as HIP IDs)
_CONSTELLATION_DATA = (
    Path(__file__).resolve().parent.parent / "sky_constellations_modern.json"
)

# Full constellation names keyed by 3-letter abbreviation
_CON_NAMES: dict[str, str] = {}


def _load_constellations() -> list[dict]:
    """Load constellation line data from Stellarium JSON.

    Returns list of dicts with keys:
        abbr: str  — 3-letter abbreviation (e.g. "Sgr")
        name: str  — full Latin name (e.g. "Sagittarius")
        lines: list[list[int]]  — polylines as lists of HIP IDs
    """
    if not _CONSTELLATION_DATA.exists():
        return []
    with open(_CONSTELLATION_DATA) as f:
        data = json.load(f)
    result = []
    for c in data.get("constellations", []):
        abbr = c["id"].split()[-1]
        cn = c.get("common_name", {})
        name = cn.get("native", abbr)
        _CON_NAMES[abbr] = name
        result.append({"abbr": abbr, "name": name, "lines": c["lines"]})
    return result


def _project_radec_to_pixel(
    ra_rad: np.ndarray,
    dec_rad: np.ndarray,
    params: CameraParams,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Project arrays of (RA, DEC) to pixel (x, y) through the camera model.

    Returns (px, py, visible) where visible is a boolean mask for points
    in front of the camera and within image bounds (with margin).
    """
    xyz = _equatorial_to_cartesian(ra_rad, dec_rad)
    R = _rotation_matrix(params.ra_rad, params.dec_rad, params.roll_rad)
    cam = (R @ xyz.T).T

    in_front = cam[:, 2] > 1e-6
    gx = np.where(in_front, cam[:, 0] / np.maximum(cam[:, 2], 1e-10), 0.0)
    gy = np.where(in_front, cam[:, 1] / np.maximum(cam[:, 2], 1e-10), 0.0)

    f = params.focal_length
    cx, cy = params.width / 2, params.height / 2
    px = gx * f + cx
    py = gy * f + cy

    margin = 50
    visible = (
        in_front
        & (px >= -margin) & (px < params.width + margin)
        & (py >= -margin) & (py < params.height + margin)
    )
    return px, py, visible


def _draw_polyline(
    img: np.ndarray,
    pts: list[tuple[float, float]],
    color: tuple[int, int, int],
    max_seg_len: float,
) -> None:
    """Draw a polyline, skipping segments longer than max_seg_len."""
    for j in range(len(pts) - 1):
        dx = pts[j + 1][0] - pts[j][0]
        dy = pts[j + 1][1] - pts[j][1]
        if math.sqrt(dx * dx + dy * dy) > max_seg_len:
            continue
        p1 = (int(round(pts[j][0])), int(round(pts[j][1])))
        p2 = (int(round(pts[j + 1][0])), int(round(pts[j + 1][1])))
        cv2.line(img, p1, p2, color, 1, cv2.LINE_AA)


def annotate_image(
    image: np.ndarray,
    catalog: parse.StarCatalog,
    ra_rad: float,
    dec_rad: float,
    roll_rad: float = 0.0,
    fov_deg: float = 40.0,
    mag_limit: float = 6.5,
    color: tuple[int, int, int] = (0, 255, 0),
    label_mag_limit: float = 5.0,
    constellation_name_mag: float = 4.5,
) -> np.ndarray:
    """Draw constellation overlay on a solved image.

    Parameters
    ----------
    image : BGR image (original photograph)
    catalog : loaded star catalog
    ra_rad, dec_rad : solved boresight in radians
    roll_rad : solved roll angle (0 if unknown)
    fov_deg : horizontal field of view in degrees
    mag_limit : draw stars brighter than this
    color : BGR color for the overlay
    label_mag_limit : label stars brighter than this
    constellation_name_mag : show constellation name if brightest star < this

    Returns
    -------
    Annotated BGR image (copy of input).
    """
    h, w = image.shape[:2]
    out = image.copy()

    params = CameraParams(
        ra_rad=ra_rad, dec_rad=dec_rad, roll_rad=roll_rad,
        fov_deg=fov_deg, width=w, height=h,
    )

    # --- Project catalog stars ---
    diag_fov = fov_deg * math.sqrt(1 + (h / w) ** 2)
    search_radius = math.radians(diag_fov / 2 * 1.3)
    bright = catalog.cone_search(ra_rad, dec_rad, search_radius, mag_limit=mag_limit)

    if len(bright) == 0:
        return out

    ra_arr = bright["ra_rad"].astype(np.float64)
    dec_arr = bright["dec_rad"].astype(np.float64)
    px, py, vis = _project_radec_to_pixel(ra_arr, dec_arr, params)

    hip_to_idx = catalog.hip_lookup()
    # Map HIP → pixel for constellation line drawing
    hip_px: dict[int, tuple[float, float]] = {}
    for i in range(len(bright)):
        if vis[i]:
            hip_id = int(bright[i]["hip"])
            if hip_id > 0:
                hip_px[hip_id] = (float(px[i]), float(py[i]))

    # --- Draw constellation lines ---
    constellations = _load_constellations()
    con_label_positions: dict[str, tuple[float, float]] = {}
    max_seg_len = math.sqrt(w ** 2 + h ** 2) / 5  # skip segments spanning > 1/5 diagonal

    for con in constellations:
        abbr = con["abbr"]
        polyline_points = []
        for polyline in con["lines"]:
            pts = []
            for hip in polyline:
                if hip in hip_px:
                    pts.append(hip_px[hip])
                else:
                    # Break the polyline at missing stars
                    if len(pts) >= 2:
                        _draw_polyline(out, pts, color, max_seg_len)
                        polyline_points.extend(pts)
                    pts = []
            if len(pts) >= 2:
                _draw_polyline(out, pts, color, max_seg_len)
                polyline_points.extend(pts)

        # Constellation name: place near the centroid of visible segments
        if polyline_points and abbr not in con_label_positions:
            in_frame = [(p[0], p[1]) for p in polyline_points
                        if 0 <= p[0] < w and 0 <= p[1] < h]
            if in_frame:
                cx = np.mean([p[0] for p in in_frame])
                cy = np.mean([p[1] for p in in_frame])
                con_label_positions[abbr] = (cx, cy)

    # Draw constellation names
    for abbr, (cx, cy) in con_label_positions.items():
        name = _CON_NAMES.get(abbr, abbr)
        cv2.putText(
            out, name,
            (int(cx) - len(name) * 3, int(cy) + 20),
            cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 1, cv2.LINE_AA,
        )

    # --- Draw stars and labels ---
    for i in range(len(bright)):
        if not vis[i]:
            continue
        x_i, y_i = int(round(px[i])), int(round(py[i]))
        if not (0 <= x_i < w and 0 <= y_i < h):
            continue

        mag = float(bright[i]["mag"])
        hyg_id = int(bright[i]["id"])

        # Circle radius scales with brightness
        radius = max(1, int(4 - mag))
        cv2.circle(out, (x_i, y_i), radius, color, 1, cv2.LINE_AA)

        # Label bright stars
        if mag <= label_mag_limit:
            name = catalog.names.get(hyg_id, "")
            bf = catalog.bayer_flamsteed.get(hyg_id, "")
            label = name if name else bf
            if label:
                cv2.putText(
                    out, label,
                    (x_i + radius + 3, y_i + 3),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.32, color, 1, cv2.LINE_AA,
                )

    return out


def estimate_roll(
    catalog: parse.StarCatalog,
    detected_stars: list,
    ra_rad: float,
    dec_rad: float,
    fov_deg: float,
    img_width: int,
    img_height: int,
    mag_limit: float = 6.5,
) -> float:
    """Estimate camera roll by matching detected star pattern to projected catalog.

    Searches over roll angles in 1-degree steps, returns the roll that
    maximizes spatial matches between projected catalog and detections.
    """
    params = CameraParams(
        ra_rad=ra_rad, dec_rad=dec_rad, roll_rad=0.0,
        fov_deg=fov_deg, width=img_width, height=img_height,
    )

    diag_fov = fov_deg * math.sqrt(1 + (img_height / img_width) ** 2)
    search_radius = math.radians(diag_fov / 2 * 1.2)
    bright = catalog.cone_search(ra_rad, dec_rad, search_radius, mag_limit=mag_limit)
    if len(bright) < 3:
        return 0.0

    cat_ra = bright["ra_rad"].astype(np.float64)
    cat_dec = bright["dec_rad"].astype(np.float64)

    det_xy = np.array([[s.x, s.y] for s in detected_stars[:30]], dtype=np.float64)
    if len(det_xy) < 3:
        return 0.0

    best_roll = 0.0
    best_matches = 0

    for roll_deg in range(0, 360):
        params_r = CameraParams(
            ra_rad=ra_rad, dec_rad=dec_rad,
            roll_rad=math.radians(roll_deg),
            fov_deg=fov_deg, width=img_width, height=img_height,
        )
        px, py, vis = _project_radec_to_pixel(cat_ra, cat_dec, params_r)
        cat_xy = np.column_stack([px[vis], py[vis]])
        if len(cat_xy) < 3:
            continue

        # Count detections within 20px of a projected catalog star
        d = np.sqrt(((cat_xy[:, None, :] - det_xy[None, :, :]) ** 2).sum(2))
        n = int((d.min(0) < 20).sum())
        if n > best_matches:
            best_matches = n
            best_roll = math.radians(roll_deg)

    return best_roll
