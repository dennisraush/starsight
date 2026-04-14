"""Quad construction and canonicalization for the starsight pipeline.

A "quad" is an ordered group of 4 stars. The canonicalization makes the
resulting feature vector invariant to translation, scale, and (most)
rotation, so the embedding network only needs to learn residual
ambiguities like reflection.

Pipeline:
1. Select top-N brightest stars from a projected star list
2. Enumerate all C(N,4) four-star combinations
3. Canonicalize each quad:
   a. Translate centroid to origin
   b. Scale so largest pairwise distance = 1
   c. Rotate so brightest star lies along +x axis
4. Build a 24-dim feature vector per quad:
   - 4 x (x_canon, y_canon, mag) = 12 dims
   - 6 pairwise distances (from canonical positions) = 6 dims
   - 6 pairwise magnitude differences = 6 dims
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from itertools import combinations, permutations

import cv2
import numpy as np

# All 24 permutations of (0,1,2,3) — used for multi-permutation query emission.
_ALL_PERMS = np.array(list(permutations(range(4))), dtype=np.intp)  # (24, 4)

from .camera import ProjectedStar, CameraParams, SyntheticImage


@dataclass
class Quad:
    """A canonicalized 4-star asterism."""

    # Canonical positions: centroid at origin, max pairwise dist = 1,
    # brightest star on +x axis. Shape (4, 2), ordered brightest-first.
    positions: np.ndarray  # (4, 2) float64

    # Apparent magnitudes of the 4 stars, brightest-first.
    mags: np.ndarray  # (4,) float32

    # The 24-dim feature vector for this quad.
    features: np.ndarray  # (24,) float32

    # Identity: HYG IDs and HIP IDs of the 4 stars (brightest-first).
    hyg_ids: tuple[int, int, int, int]
    hip_ids: tuple[int, int, int, int]

    # Scale factor used during canonicalization (= largest pairwise distance
    # in original pixel coordinates). Useful for recovering the original
    # geometry during refinement.
    scale: float


def _pairwise_distances(pts: np.ndarray) -> np.ndarray:
    """Compute all 6 pairwise distances for 4 points.

    Returns a 1-D array of 6 distances in combination order:
    (0,1), (0,2), (0,3), (1,2), (1,3), (2,3).
    """
    dists = []
    for i, j in combinations(range(4), 2):
        dists.append(np.linalg.norm(pts[i] - pts[j]))
    return np.array(dists, dtype=np.float64)


def _canonicalize(
    positions: np.ndarray,
    mags: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """Canonicalize a set of 4 star positions.

    Parameters
    ----------
    positions : (4, 2) pixel coordinates
    mags : (4,) magnitudes

    Returns
    -------
    canon_pos : (4, 2) canonical positions
    sorted_mags : (4,) magnitudes in brightness order
    order : (4,) original indices in brightness order
    scale : the largest pairwise distance (pre-normalization)
    """
    # Sort by brightness (lowest mag = brightest first)
    order = np.argsort(mags)
    pos = positions[order].copy()
    sorted_mags = mags[order].copy()

    # 1. Translate centroid to origin
    centroid = pos.mean(axis=0)
    pos -= centroid

    # 2. Scale so largest pairwise distance = 1
    max_dist = 0.0
    for i, j in combinations(range(4), 2):
        d = np.linalg.norm(pos[i] - pos[j])
        if d > max_dist:
            max_dist = d

    scale = max_dist
    if scale > 1e-8:
        pos /= scale
    else:
        # Degenerate quad — all stars at same position
        return pos, sorted_mags, order, 0.0

    # 3. Rotate so brightest star (index 0) lies along +x axis
    angle = math.atan2(pos[0, 1], pos[0, 0])
    cos_a, sin_a = math.cos(-angle), math.sin(-angle)
    rot = np.array([[cos_a, -sin_a], [sin_a, cos_a]])
    pos = (rot @ pos.T).T

    return pos, sorted_mags, order, scale


def build_features(positions: np.ndarray, mags: np.ndarray) -> np.ndarray:
    """Build the 24-dim feature vector from canonical positions and mags.

    Layout (24 dims):
      [0:8]   - 4 x (x, y) canonical positions
      [8:12]  - 4 magnitudes (normalized: subtract mean, divide by range)
      [12:18] - 6 pairwise distances (from canonical positions)
      [18:24] - 6 pairwise magnitude differences (normalized by within-quad range)
    """
    features = np.zeros(24, dtype=np.float32)

    # Canonical positions (already centered, scaled, rotated)
    features[0:8] = positions.ravel()

    # Normalized magnitudes
    mag_mean = mags.mean()
    mag_range = mags.max() - mags.min()
    if mag_range > 1e-6:
        features[8:12] = (mags - mag_mean) / mag_range
    else:
        features[8:12] = 0.0

    # Pairwise distances in canonical space
    features[12:18] = _pairwise_distances(positions).astype(np.float32)

    # Pairwise magnitude differences (normalized by within-quad range)
    idx = 18
    for i, j in combinations(range(4), 2):
        features[idx] = abs(mags[i] - mags[j])
        idx += 1
    if mag_range > 1e-6:
        features[18:24] /= mag_range

    return features


# ---------------------------------------------------------------------------
# Pairwise index table (precomputed for vectorized ops)
# ---------------------------------------------------------------------------
_PAIR_I = np.array([0, 0, 0, 1, 1, 2], dtype=np.intp)
_PAIR_J = np.array([1, 2, 3, 2, 3, 3], dtype=np.intp)


def extract_features_batch(
    stars: list[ProjectedStar],
    top_n: int = 15,
    max_quads: int | None = None,
    rng: np.random.Generator | None = None,
    random_perm: bool = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Vectorized quad feature extraction — fast path for training.

    Parameters
    ----------
    random_perm : if True, each quad is canonicalized with a random permutation
        of its 4 stars rather than brightness order. Used as a training-time
        augmentation so the model learns an embedding invariant to star
        ordering (needed when saturation scrambles the brightness ranking).

    Returns
    -------
    features : (Q, 24) float32 — feature vectors for each quad
    hyg_ids  : (Q, 4) int32 — star IDs in the order used for canonicalization
    hip_ids  : (Q, 4) int32 — same order as hyg_ids

    All arrays are empty (Q=0) if fewer than 4 stars available.
    """
    by_brightness = sorted(stars, key=lambda s: s.mag)[:top_n]
    n = len(by_brightness)

    if n < 4:
        return (
            np.empty((0, 24), dtype=np.float32),
            np.empty((0, 4), dtype=np.int32),
            np.empty((0, 4), dtype=np.int32),
        )

    # Pack star data into contiguous arrays
    xy = np.array([[s.x, s.y] for s in by_brightness], dtype=np.float64)  # (n, 2)
    mag = np.array([s.mag for s in by_brightness], dtype=np.float32)      # (n,)
    hyg = np.array([s.hyg_id for s in by_brightness], dtype=np.int32)     # (n,)
    hip = np.array([s.hip for s in by_brightness], dtype=np.int32)        # (n,)

    # Generate combination indices
    combos = np.array(list(combinations(range(n), 4)), dtype=np.intp)  # (C, 4)
    Q = len(combos)

    # Subsample if requested
    if max_quads is not None and Q > max_quads:
        rng = rng or np.random.default_rng()
        sel = rng.choice(Q, size=max_quads, replace=False)
        combos = combos[sel]
        Q = len(combos)

    # Gather positions and mags for all quads: (Q, 4, 2) and (Q, 4)
    all_pos = xy[combos]        # (Q, 4, 2)
    all_mag = mag[combos]       # (Q, 4)

    # --- Batch canonicalize ---

    qi = np.arange(Q)[:, None]  # (Q, 1) for advanced indexing

    if random_perm:
        # Random permutation per quad (training augmentation).
        rng_local = rng or np.random.default_rng()
        perm_idx = rng_local.integers(0, 24, size=Q)
        order = _ALL_PERMS[perm_idx]  # (Q, 4)
    else:
        # Sort each quad by brightness (ascending mag = brightest first)
        order = np.argsort(all_mag, axis=1)  # (Q, 4)

    all_pos = all_pos[qi, order]  # (Q, 4, 2)
    all_mag = all_mag[qi, order]  # (Q, 4)
    combos = combos[qi, order]    # (Q, 4) — reorder star indices too

    # 1. Translate centroid to origin
    centroids = all_pos.mean(axis=1, keepdims=True)  # (Q, 1, 2)
    all_pos = all_pos - centroids                     # (Q, 4, 2)

    # 2. Scale: max pairwise distance = 1
    # Pairwise diffs for the 6 pairs
    diffs = all_pos[:, _PAIR_I] - all_pos[:, _PAIR_J]  # (Q, 6, 2)
    pw_dist = np.sqrt((diffs ** 2).sum(axis=2))         # (Q, 6)
    scales = pw_dist.max(axis=1)                        # (Q,)

    # Filter degenerate quads
    valid = scales > 1e-8
    all_pos = all_pos[valid]
    all_mag = all_mag[valid]
    combos = combos[valid]
    pw_dist = pw_dist[valid]
    scales = scales[valid]
    Q = int(valid.sum())

    if Q == 0:
        return (
            np.empty((0, 24), dtype=np.float32),
            np.empty((0, 4), dtype=np.int32),
            np.empty((0, 4), dtype=np.int32),
        )

    all_pos = all_pos / scales[:, None, None]  # (Q, 4, 2)
    pw_dist = pw_dist / scales[:, None]        # (Q, 6) — normalized

    # 3. Rotate so brightest star (index 0) is along +x
    angles = np.arctan2(all_pos[:, 0, 1], all_pos[:, 0, 0])  # (Q,)
    cos_a = np.cos(-angles)
    sin_a = np.sin(-angles)
    # Build rotation matrices (Q, 2, 2)
    R = np.stack([
        np.stack([cos_a, -sin_a], axis=1),
        np.stack([sin_a,  cos_a], axis=1),
    ], axis=1)  # (Q, 2, 2)
    # Apply: (Q, 4, 2) = einsum('qij,qsj->qsi')
    all_pos = np.einsum('qij,qsj->qsi', R, all_pos)

    # --- Build feature vectors ---
    features = np.empty((Q, 24), dtype=np.float32)

    # [0:8] canonical positions
    features[:, 0:8] = all_pos.reshape(Q, 8)

    # [8:12] normalized magnitudes
    mag_mean = all_mag.mean(axis=1, keepdims=True)        # (Q, 1)
    mag_range = all_mag.max(axis=1) - all_mag.min(axis=1)  # (Q,)
    mag_range_safe = np.where(mag_range > 1e-6, mag_range, 1.0)
    features[:, 8:12] = (all_mag - mag_mean) / mag_range_safe[:, None]

    # [12:18] pairwise distances (already computed and normalized)
    features[:, 12:18] = pw_dist

    # [18:24] pairwise magnitude differences (normalized by within-quad range)
    features[:, 18:24] = np.abs(
        all_mag[:, _PAIR_I] - all_mag[:, _PAIR_J]
    ) / mag_range_safe[:, None]

    # Gather IDs in brightness order
    hyg_ids = hyg[combos]  # (Q, 4)
    hip_ids = hip[combos]  # (Q, 4)

    return features, hyg_ids, hip_ids


def extract_features_batch_all_perms(
    stars: list[ProjectedStar],
    top_n: int = 15,
    max_quads: int | None = None,
    rng: np.random.Generator | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Emit all 24 per-quad permutations as separate feature vectors.

    Used at query time when magnitudes may be unreliable (e.g. saturated
    stars). The catalog index is built assuming brightness ordering; if the
    query's observed mag order is scrambled, most of its features won't
    match. By emitting all 4! orderings of each quad, we guarantee one
    variant has the same ordering as the catalog entry.

    Returns
    -------
    features : (24Q, 24) float32
    hyg_ids  : (24Q, 4) int32 — reordered to match feature position order
    hip_ids  : (24Q, 4) int32 — reordered to match feature position order
    quad_id  : (24Q,)   int32 — original quad index (0..Q-1), for grouping
    """
    by_brightness = sorted(stars, key=lambda s: s.mag)[:top_n]
    n = len(by_brightness)

    if n < 4:
        return (
            np.empty((0, 24), dtype=np.float32),
            np.empty((0, 4), dtype=np.int32),
            np.empty((0, 4), dtype=np.int32),
            np.empty((0,), dtype=np.int32),
        )

    xy = np.array([[s.x, s.y] for s in by_brightness], dtype=np.float64)
    mag = np.array([s.mag for s in by_brightness], dtype=np.float32)
    hyg = np.array([s.hyg_id for s in by_brightness], dtype=np.int32)
    hip = np.array([s.hip for s in by_brightness], dtype=np.int32)

    combos = np.array(list(combinations(range(n), 4)), dtype=np.intp)
    Q = len(combos)

    if max_quads is not None and Q > max_quads:
        rng = rng or np.random.default_rng()
        sel = rng.choice(Q, size=max_quads, replace=False)
        combos = combos[sel]
        Q = len(combos)

    # Expand each quad into 24 permutations: (Q, 24, 4)
    # combos[:, perm] indexes each permutation order
    perm_combos = combos[:, _ALL_PERMS]  # (Q, 24, 4)
    perm_combos = perm_combos.reshape(Q * 24, 4)
    quad_id = np.repeat(np.arange(Q, dtype=np.int32), 24)

    # Gather positions and mags for all (quad, perm) rows
    all_pos = xy[perm_combos]  # (24Q, 4, 2)
    all_mag = mag[perm_combos]  # (24Q, 4)

    # Canonicalize (no mag-sort — use the permutation's own ordering)
    centroids = all_pos.mean(axis=1, keepdims=True)
    all_pos = all_pos - centroids

    diffs = all_pos[:, _PAIR_I] - all_pos[:, _PAIR_J]
    pw_dist = np.sqrt((diffs ** 2).sum(axis=2))
    scales = pw_dist.max(axis=1)

    valid = scales > 1e-8
    all_pos = all_pos[valid]
    all_mag = all_mag[valid]
    perm_combos = perm_combos[valid]
    pw_dist = pw_dist[valid]
    scales = scales[valid]
    quad_id = quad_id[valid]
    M = int(valid.sum())

    if M == 0:
        return (
            np.empty((0, 24), dtype=np.float32),
            np.empty((0, 4), dtype=np.int32),
            np.empty((0, 4), dtype=np.int32),
            np.empty((0,), dtype=np.int32),
        )

    all_pos = all_pos / scales[:, None, None]
    pw_dist = pw_dist / scales[:, None]

    # Rotate so position[0] (the "chosen anchor") is on +x
    angles = np.arctan2(all_pos[:, 0, 1], all_pos[:, 0, 0])
    cos_a = np.cos(-angles)
    sin_a = np.sin(-angles)
    R = np.stack([
        np.stack([cos_a, -sin_a], axis=1),
        np.stack([sin_a,  cos_a], axis=1),
    ], axis=1)
    all_pos = np.einsum('qij,qsj->qsi', R, all_pos)

    features = np.empty((M, 24), dtype=np.float32)
    features[:, 0:8] = all_pos.reshape(M, 8)

    mag_mean = all_mag.mean(axis=1, keepdims=True)
    mag_range = all_mag.max(axis=1) - all_mag.min(axis=1)
    mag_range_safe = np.where(mag_range > 1e-6, mag_range, 1.0)
    features[:, 8:12] = (all_mag - mag_mean) / mag_range_safe[:, None]

    features[:, 12:18] = pw_dist
    features[:, 18:24] = np.abs(
        all_mag[:, _PAIR_I] - all_mag[:, _PAIR_J]
    ) / mag_range_safe[:, None]

    hyg_ids = hyg[perm_combos]
    hip_ids = hip[perm_combos]

    return features, hyg_ids, hip_ids, quad_id


def extract_quads(
    stars: list[ProjectedStar],
    top_n: int = 15,
    max_quads: int | None = None,
    rng: np.random.Generator | None = None,
) -> list[Quad]:
    """Build quads from the brightest stars in a projected star list.

    Parameters
    ----------
    stars : projected stars from camera.project_stars()
    top_n : use the N brightest stars for quad construction
    max_quads : if set, randomly subsample to this many quads
    rng : random generator for subsampling

    Returns
    -------
    List of canonicalized Quads with feature vectors.
    """
    # Sort by magnitude (brightest first) and take top N
    by_brightness = sorted(stars, key=lambda s: s.mag)[:top_n]

    if len(by_brightness) < 4:
        return []

    all_combos = list(combinations(range(len(by_brightness)), 4))

    # Subsample if requested
    if max_quads is not None and len(all_combos) > max_quads:
        rng = rng or np.random.default_rng()
        indices = rng.choice(len(all_combos), size=max_quads, replace=False)
        all_combos = [all_combos[i] for i in indices]

    quads = []
    for combo in all_combos:
        quad_stars = [by_brightness[i] for i in combo]
        positions = np.array([[s.x, s.y] for s in quad_stars], dtype=np.float64)
        mags = np.array([s.mag for s in quad_stars], dtype=np.float32)

        canon_pos, sorted_mags, order, scale = _canonicalize(positions, mags)

        if scale < 1e-8:
            continue  # skip degenerate quads

        features = build_features(canon_pos, sorted_mags)

        ordered_stars = [quad_stars[i] for i in order]
        quads.append(Quad(
            positions=canon_pos,
            mags=sorted_mags,
            features=features,
            hyg_ids=tuple(s.hyg_id for s in ordered_stars),
            hip_ids=tuple(s.hip for s in ordered_stars),
            scale=scale,
        ))

    return quads


def render_debug(
    image: np.ndarray,
    stars: list[ProjectedStar],
    quads: list[Quad],
    catalog,
    params: CameraParams,
    max_show: int = 12,
) -> np.ndarray:
    """Draw quads on the image with canonical-frame insets for debugging.

    Shows the top max_show quads (by scale — largest asterisms first, since
    they're the most visually distinctive). Each quad gets:
    - Colored polygon on the main image connecting its 4 stars
    - A small inset showing the canonical frame
    """
    if image.ndim == 2:
        out = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    else:
        out = image.copy()

    # Sort quads by scale descending (show biggest, most interesting first)
    show_quads = sorted(quads, key=lambda q: q.scale, reverse=True)[:max_show]

    # Build a lookup from hyg_id -> ProjectedStar for pixel coords
    star_lut = {s.hyg_id: s for s in stars}

    # Colors for each quad
    palette = [
        (0, 255, 255),   # yellow
        (255, 100, 0),   # blue
        (0, 255, 100),   # green
        (255, 0, 255),   # magenta
        (100, 255, 255), # light yellow
        (255, 255, 0),   # cyan
        (100, 100, 255), # salmon
        (0, 200, 255),   # orange
        (200, 255, 100), # light green
        (255, 200, 100), # light blue
        (100, 255, 200), # mint
        (200, 100, 255), # pink
    ]

    inset_size = 80
    inset_margin = 5
    insets_per_row = min(max_show, params.width // (inset_size + inset_margin))

    for qi, quad in enumerate(show_quads):
        color = palette[qi % len(palette)]

        # Get pixel coords of the 4 stars (in brightness order matching quad)
        px_pts = []
        for hyg_id in quad.hyg_ids:
            s = star_lut.get(hyg_id)
            if s is None:
                break
            px_pts.append((int(round(s.x)), int(round(s.y))))

        if len(px_pts) != 4:
            continue

        # Draw polygon connecting stars in order
        pts_arr = np.array(px_pts, dtype=np.int32)
        cv2.polylines(out, [pts_arr], isClosed=True, color=color, thickness=1, lineType=cv2.LINE_AA)

        # Mark brightest star with a filled circle, others with open circles
        cv2.circle(out, px_pts[0], 5, color, -1, cv2.LINE_AA)
        for pt in px_pts[1:]:
            cv2.circle(out, pt, 4, color, 1, cv2.LINE_AA)

        # Label the quad number near the centroid
        cx = sum(p[0] for p in px_pts) // 4
        cy = sum(p[1] for p in px_pts) // 4
        cv2.putText(out, f"Q{qi}", (cx + 5, cy - 5),
                     cv2.FONT_HERSHEY_SIMPLEX, 0.35, color, 1, cv2.LINE_AA)

        # Draw canonical-frame inset at bottom of image
        row = qi // insets_per_row
        col = qi % insets_per_row
        ix0 = inset_margin + col * (inset_size + inset_margin)
        iy0 = params.height - (row + 1) * (inset_size + inset_margin)

        # Dark background for inset
        cv2.rectangle(out, (ix0, iy0), (ix0 + inset_size, iy0 + inset_size),
                       (30, 30, 30), -1)
        cv2.rectangle(out, (ix0, iy0), (ix0 + inset_size, iy0 + inset_size),
                       color, 1)

        # Draw canonical positions into the inset
        # Canonical coords are in [-1, 1] roughly — map to inset pixels
        half = inset_size // 2
        icx, icy = ix0 + half, iy0 + half
        scale = half * 0.8  # leave a little margin

        # Draw axes
        cv2.line(out, (ix0 + 4, icy), (ix0 + inset_size - 4, icy), (60, 60, 60), 1)
        cv2.line(out, (icx, iy0 + 4), (icx, iy0 + inset_size - 4), (60, 60, 60), 1)

        # Draw canonical star positions
        canon_px = []
        for si in range(4):
            sx = int(icx + quad.positions[si, 0] * scale)
            sy = int(icy + quad.positions[si, 1] * scale)
            canon_px.append((sx, sy))

        # Polygon
        cv2.polylines(out, [np.array(canon_px, dtype=np.int32)],
                       isClosed=True, color=color, thickness=1, lineType=cv2.LINE_AA)

        # Brightest star filled, others open
        cv2.circle(out, canon_px[0], 4, color, -1, cv2.LINE_AA)
        for pt in canon_px[1:]:
            cv2.circle(out, pt, 3, color, 1, cv2.LINE_AA)

        # Quad label
        cv2.putText(out, f"Q{qi}", (ix0 + 2, iy0 + 10),
                     cv2.FONT_HERSHEY_SIMPLEX, 0.3, color, 1, cv2.LINE_AA)

    # Star count / quad count HUD
    cv2.putText(out, f"Top-N stars: {min(len(stars), 15)}  Quads shown: {len(show_quads)}/{len(quads)}",
                (10, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 200, 0), 1, cv2.LINE_AA)

    return out


if __name__ == "__main__":
    import sys
    import time
    from . import parse, camera

    print("Loading catalog...")
    t0 = time.time()
    catalog = parse.load()
    print(f"  {catalog.count:,} stars in {time.time() - t0:.1f}s")

    seed = int(sys.argv[1]) if len(sys.argv) > 1 else 42
    rng = np.random.default_rng(seed)

    # Generate a synthetic scene
    params = camera.random_params(rng=rng, fov_range=(20.0, 20.0), distortion=False)
    result = camera.generate(catalog, params=params, debug=False, rng=rng)
    print(
        f"  Scene: RA={math.degrees(params.ra_rad):.1f}° "
        f"DEC={math.degrees(params.dec_rad):+.1f}° "
        f"FOV={params.fov_deg:.1f}° stars={len(result.stars)}"
    )

    # Extract quads from top 15 brightest
    t1 = time.time()
    quads = extract_quads(result.stars, top_n=15, max_quads=200, rng=rng)
    print(f"  Extracted {len(quads)} quads in {time.time() - t1:.3f}s")

    if quads:
        # Print stats on a few quads
        print("\n  Sample quads (brightest-first star order):")
        for i, q in enumerate(sorted(quads, key=lambda q: q.scale, reverse=True)[:5]):
            names = []
            for hid in q.hyg_ids:
                n = catalog.names.get(hid, catalog.bayer_flamsteed.get(hid, f"#{hid}"))
                names.append(n)
            print(f"    Q{i}: scale={q.scale:.0f}px  mags=[{', '.join(f'{m:.1f}' for m in q.mags)}]")
            print(f"         stars: {', '.join(names)}")
            print(f"         features[0:8] (canon pos): {q.features[0:8]}")
            print(f"         features[12:18] (pw dist): {q.features[12:18]}")

    # Render debug image
    base = camera.render(result.stars, params, rng=rng)
    debug = render_debug(base, result.stars, quads, catalog, params)
    fname = "debug_quads.png"
    cv2.imwrite(fname, debug)
    print(f"\n  Wrote {fname}")

    # Also verify canonicalization invariance: generate a second view of the
    # same sky region with different roll/jitter, check that feature vectors
    # for matching quads are similar.
    print("\n  Invariance check (same sky, different roll + jitter):")
    from dataclasses import replace
    params2 = replace(params, roll_rad=params.roll_rad + math.radians(45))
    result2 = camera.generate(catalog, params=params2, jitter_px=2.0, debug=False, rng=rng)
    quads2 = extract_quads(result2.stars, top_n=15, max_quads=200, rng=rng)

    # Match quads by HIP ID set
    id_to_q1 = {frozenset(q.hip_ids): q for q in quads}
    matched = 0
    dists = []
    for q2 in quads2:
        key = frozenset(q2.hip_ids)
        if key in id_to_q1:
            q1 = id_to_q1[key]
            d = np.linalg.norm(q1.features - q2.features)
            dists.append(d)
            matched += 1

    if dists:
        dists = np.array(dists)
        print(f"    Matched {matched} quads across views")
        print(f"    Feature distance: mean={dists.mean():.4f} median={np.median(dists):.4f} max={dists.max():.4f}")
    else:
        print("    No matching quads found (stars may differ between views)")
