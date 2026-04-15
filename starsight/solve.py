"""Plate-solving pipeline for starsight.

Given a list of detected stars (pixel positions + instrumental magnitudes),
solve for the sky coordinates by:
1. Building quads from the brightest stars and embedding them
2. Querying the FAISS sky index for nearest neighbors
3. Accumulating tile votes with consensus star-mapping filtering
4. Refining via affine tangent-plane fit of consensus correspondences

For real images where many bright stars are saturated (similar instrumental
magnitudes), the solver runs multiple trials with random magnitude jitter
to explore different brightness orderings during canonicalization.

Works with both real detected stars and synthetic projected stars.
"""

from __future__ import annotations

import copy
import math
from collections import Counter
from dataclasses import dataclass

import numpy as np
import torch

from . import parse, quads
from .build_index import SkyIndex, load_index
from .camera import ProjectedStar
from .model import QuadEmbedder


@dataclass
class SolveResult:
    """Result of a plate solve attempt."""

    success: bool
    ra_rad: float = 0.0          # Solved boresight RA (radians)
    dec_rad: float = 0.0         # Solved boresight DEC (radians)
    ra_deg: float = 0.0          # Solved boresight RA (degrees)
    dec_deg: float = 0.0         # Solved boresight DEC (degrees)
    n_quads: int = 0             # Number of quads used
    n_votes: float = 0.0         # Votes in winning cluster
    residual: float = float("inf")  # Tangent-plane fit residual
    n_consensus: int = 0         # Number of consensus star correspondences
    consensus: dict[int, int] | None = None  # detected_idx → catalog HIP
    confidence: float = 0.0      # Peak-vote / median-vote ratio (higher = sharper winner)
    failure_reason: str = ""     # Human-readable reason when success=False
    fov_deg: float = 0.0         # Estimated horizontal FOV (degrees)
    # Affine tangent-plane coefficients: pixel (x,y) → (xi, eta)
    #   xi  = affine_abc[0]*x + affine_abc[1]*y + affine_abc[2]
    #   eta = affine_def[0]*x + affine_def[1]*y + affine_def[2]
    # relative to tangent plane centered on (affine_ra0, affine_dec0)
    affine_abc: np.ndarray | None = None
    affine_def: np.ndarray | None = None
    affine_ra0: float = 0.0      # Tangent-plane reference RA (radians)
    affine_dec0: float = 0.0     # Tangent-plane reference DEC (radians)


def _filter_outlier_bright(
    stars: list[ProjectedStar],
    sigma: float = 2.0,
) -> tuple[list[ProjectedStar], int]:
    """Drop stars that are much brighter than the rest.

    A star with mag that is `sigma` stddevs brighter than the median of the
    NEXT-brightest group is treated as a likely planet / saturated artifact
    and removed. Returns the filtered star list and the drop count.

    Works in instrumental-magnitude units: smaller mag = brighter. We compare
    the brightest star's mag to the distribution of the remaining mags.
    """
    if len(stars) < 6:
        return stars, 0
    by_bright = sorted(stars, key=lambda s: s.mag)
    # Look at the top-5 brightest and see if any are outliers compared to
    # the distribution from rank 5 onward (the "typical" star mags).
    ref = np.array([s.mag for s in by_bright[5:25]], dtype=np.float64)
    if len(ref) < 4:
        return stars, 0
    ref_mean = float(ref.mean())
    ref_std = float(ref.std() + 1e-6)
    drop = set()
    for s in by_bright[:5]:
        # s.mag brighter than ref_mean by > sigma * ref_std ?
        if (ref_mean - s.mag) > sigma * ref_std:
            drop.add(id(s))
    if not drop:
        return stars, 0
    return [s for s in stars if id(s) not in drop], len(drop)


@torch.no_grad()
def _embed_batch(model: QuadEmbedder, features: np.ndarray) -> np.ndarray:
    """Embed a batch of feature vectors. Returns (N, D) numpy array."""
    device = next(model.parameters()).device
    t = torch.from_numpy(features).to(device)
    return model(t).cpu().numpy()


def _single_trial(
    stars: list[ProjectedStar],
    model: QuadEmbedder,
    sky_index: SkyIndex,
    catalog: parse.StarCatalog,
    img_width: int,
    img_height: int,
    top_n: int,
    k_neighbors: int,
    n_candidates: int,
    merge_radius_deg: float,
) -> SolveResult:
    """Run a single solve trial. Internal helper for solve()."""
    # Extract quads — 24 permutations per quad to tolerate bad mag ordering
    feats_all, hyg_ids_all, hip_ids_all, quad_id = (
        quads.extract_features_batch_all_perms(stars, top_n=top_n)
    )

    if len(feats_all) < 4:
        return SolveResult(success=False, n_quads=len(feats_all))

    # Embed and normalize
    emb = _embed_batch(model, feats_all)
    norms = np.linalg.norm(emb, axis=1, keepdims=True)
    emb = (emb / np.maximum(norms, 1e-8)).astype(np.float32)

    scores_all, indices_all = sky_index.query(emb, k=k_neighbors)

    # For each underlying quad (24 permutations), keep only the permutation
    # with the highest top-1 score. That's the one whose ordering matches
    # the catalog's brightness ordering.
    n_quads_unique = int(quad_id.max()) + 1 if len(quad_id) else 0
    order = np.lexsort((-scores_all[:, 0], quad_id))
    _, first_idx = np.unique(quad_id[order], return_index=True)
    keep_rows = order[first_idx]

    feats = feats_all[keep_rows]
    hyg_ids = hyg_ids_all[keep_rows]
    hip_ids = hip_ids_all[keep_rows]
    scores = scores_all[keep_rows]
    indices = indices_all[keep_rows]

    n_q = len(feats)

    # --- Star-consistency filtering ---
    top1_idx = indices[:, 0]
    top1_valid = top1_idx >= 0

    query_ids = hyg_ids  # (n_q, 4) — detected star indices
    match_hip = np.zeros((n_q, 4), dtype=np.int32)
    match_hip[top1_valid] = sky_index.hip_ids[top1_idx[top1_valid]]

    # Build consensus: for each detected star → most-voted catalog HIP
    star_votes: dict[int, Counter] = {}
    for qi in range(n_q):
        if not top1_valid[qi]:
            continue
        for si in range(4):
            qid = int(query_ids[qi, si])
            ch = int(match_hip[qi, si])
            if qid not in star_votes:
                star_votes[qid] = Counter()
            star_votes[qid][ch] += 1

    consensus: dict[int, int] = {}
    for qid, ctr in star_votes.items():
        consensus[qid] = ctr.most_common(1)[0][0]

    # Filter: keep quads where all 4 star assignments match consensus
    consistent = np.zeros(n_q, dtype=bool)
    for qi in range(n_q):
        if not top1_valid[qi]:
            continue
        ok = True
        for si in range(4):
            qid = int(query_ids[qi, si])
            ch = int(match_hip[qi, si])
            if consensus.get(qid) != ch:
                ok = False
                break
        consistent[qi] = ok

    # Use ALL k neighbors for consistent quads
    consistent_expanded = np.repeat(consistent, k_neighbors)
    flat_valid = indices.ravel() >= 0
    keep = consistent_expanded & flat_valid
    flat_idx = indices.ravel()[keep]
    flat_scores = scores.ravel()[keep]

    if len(flat_idx) < 3:
        flat_idx = indices.ravel()[flat_valid]
        flat_scores = scores.ravel()[flat_valid]

    tile_ra = sky_index.ra[flat_idx]
    tile_dec = sky_index.dec[flat_idx]
    vote_tile_ids = sky_index.tile_id[flat_idx]

    if len(tile_ra) < 3:
        return SolveResult(
            success=False, n_quads=len(feats),
            failure_reason="too few tile votes after consensus filtering",
        )

    vote_weights = np.clip(flat_scores, 0.0, None).astype(np.float64)

    # --- Tile-ID voting ---
    unique_tiles, inv = np.unique(vote_tile_ids, return_inverse=True)
    tile_scores_arr = np.bincount(
        inv, weights=vote_weights, minlength=len(unique_tiles)
    )

    # Tile-boundary vote merging
    n_ut = len(unique_tiles)
    if n_ut > 1:
        tile_center_ra = np.empty(n_ut, dtype=np.float64)
        tile_center_dec = np.empty(n_ut, dtype=np.float64)
        for ui in range(n_ut):
            mask_ui = vote_tile_ids == unique_tiles[ui]
            tile_center_ra[ui] = tile_ra[mask_ui][0]
            tile_center_dec[ui] = tile_dec[mask_ui][0]

        cos_dec = np.cos(tile_center_dec)
        tile_xyz = np.column_stack([
            cos_dec * np.cos(tile_center_ra),
            cos_dec * np.sin(tile_center_ra),
            np.sin(tile_center_dec),
        ])
        dots = tile_xyz @ tile_xyz.T
        np.clip(dots, -1, 1, out=dots)
        merge_rad = math.radians(merge_radius_deg)
        neighbors = dots > math.cos(merge_rad)

        merged_scores = np.array([
            tile_scores_arr[neighbors[i]].sum() for i in range(n_ut)
        ])
        tile_scores_arr = merged_scores

    n_cand = min(n_candidates, len(unique_tiles))
    top_tile_indices = np.argsort(tile_scores_arr)[::-1][:n_cand]
    n_cluster = tile_scores_arr[top_tile_indices[0]]

    # Confidence: ratio of peak votes to the median of non-peak tile scores.
    # Strong solves have a sharp winner (ratio >> 1); random accumulation on
    # real images produces a flat distribution (ratio ~ 1).
    if len(tile_scores_arr) > 3:
        non_peak = np.delete(tile_scores_arr, top_tile_indices[0])
        median_other = float(np.median(non_peak))
        confidence = float(n_cluster) / max(median_other, 1e-6)
    else:
        confidence = 1.0

    # --- Affine tangent-plane refinement ---
    hip_to_idx = catalog.hip_lookup()

    star_px: dict[int, tuple[float, float]] = {}
    for s in stars:
        star_px[s.hyg_id] = (s.x, s.y)

    px_list = []
    cat_ra_list = []
    cat_dec_list = []
    for qid, ch in consensus.items():
        if qid in star_px and ch in hip_to_idx:
            px_list.append(star_px[qid])
            cidx = hip_to_idx[ch]
            cat_ra_list.append(float(catalog.stars[cidx]["ra_rad"]))
            cat_dec_list.append(float(catalog.stars[cidx]["dec_rad"]))

    if len(px_list) >= 3:
        px_arr = np.array(px_list)
        c_ra = np.array(cat_ra_list)
        c_dec = np.array(cat_dec_list)
        img_cx = img_width / 2.0
        img_cy = img_height / 2.0

        best_residual = float("inf")
        best_inliers = 0
        best_ra = 0.0
        best_dec = 0.0
        best_abc = np.zeros(3)
        best_def = np.zeros(3)
        best_ra0 = 0.0
        best_dec0 = 0.0

        for ti in top_tile_indices:
            tile = unique_tiles[ti]
            tmask = vote_tile_ids == tile
            ra0 = float(tile_ra[tmask][0])
            dec0 = float(tile_dec[tmask][0])
            cos_dec0 = math.cos(dec0)
            sin_dec0 = math.sin(dec0)

            dra = c_ra - ra0
            cos_cd = np.cos(c_dec)
            sin_cd = np.sin(c_dec)
            cos_dra = np.cos(dra)
            D = sin_dec0 * sin_cd + cos_dec0 * cos_cd * cos_dra
            D = np.maximum(D, 1e-10)
            xi_full = cos_cd * np.sin(dra) / D
            eta_full = (sin_cd * cos_dec0 - cos_cd * sin_dec0 * cos_dra) / D

            # RANSAC: sample minimal 3-point subsets, fit affine tangent-plane,
            # count inliers, keep model with most inliers, then refit on all
            # inliers. Handles non-catalog detections with random HIPs.
            n_pts = len(px_arr)
            inlier_threshold = 0.05  # radians on tangent plane
            best_inlier_count = 0
            best_inlier_mask = np.ones(n_pts, dtype=bool)
            ransac_iters = min(200, n_pts * (n_pts - 1) * (n_pts - 2) // 6)
            rng_ransac = np.random.default_rng(42)

            for _ in range(ransac_iters):
                sample = rng_ransac.choice(n_pts, size=3, replace=False)
                A_s = np.column_stack([px_arr[sample], np.ones(3)])
                abc_s, _, _, _ = np.linalg.lstsq(A_s, xi_full[sample], rcond=None)
                def_s, _, _, _ = np.linalg.lstsq(A_s, eta_full[sample], rcond=None)

                A_all = np.column_stack([px_arr, np.ones(n_pts)])
                xi_p = A_all @ abc_s
                eta_p = A_all @ def_s
                err = np.sqrt((xi_p - xi_full) ** 2 + (eta_p - eta_full) ** 2)
                inliers = err < inlier_threshold
                n_in = int(inliers.sum())
                if n_in > best_inlier_count:
                    best_inlier_count = n_in
                    best_inlier_mask = inliers

            # Refit on all inliers
            idx = np.nonzero(best_inlier_mask)[0]
            if len(idx) < 3:
                idx = np.arange(n_pts)
            A = np.column_stack([px_arr[idx], np.ones(len(idx))])
            xi = xi_full[idx]
            eta = eta_full[idx]

            abc, _, _, _ = np.linalg.lstsq(A, xi, rcond=None)
            def_, _, _, _ = np.linalg.lstsq(A, eta, rcond=None)

            xi_pred = A @ abc
            eta_pred = A @ def_
            residual = float(np.sqrt(((xi_pred - xi) ** 2 + (eta_pred - eta) ** 2).mean()))
            n_inliers = len(idx)

            # Rank by inlier count first, residual as tiebreaker. A 3-inlier
            # refit always has residual~0 (6-param affine on 3 points is
            # exact), so residual alone biases toward degenerate fits.
            better = (n_inliers > best_inliers) or (
                n_inliers == best_inliers and residual < best_residual
            )
            if better:
                best_residual = residual
                best_inliers = n_inliers

                xi_c = abc[0] * img_cx + abc[1] * img_cy + abc[2]
                eta_c = def_[0] * img_cx + def_[1] * img_cy + def_[2]

                rho = math.sqrt(float(xi_c) ** 2 + float(eta_c) ** 2)
                if rho > 1e-10:
                    c_ang = math.atan(rho)
                    cos_c = math.cos(c_ang)
                    sin_c = math.sin(c_ang)
                    ref_dec = math.asin(
                        cos_c * sin_dec0
                        + float(eta_c) * sin_c * cos_dec0 / rho
                    )
                    ref_ra = ra0 + math.atan2(
                        float(xi_c) * sin_c,
                        rho * cos_dec0 * cos_c
                        - float(eta_c) * sin_dec0 * sin_c,
                    )
                else:
                    ref_ra, ref_dec = ra0, dec0

                best_ra = ref_ra
                best_dec = ref_dec
                best_abc = abc
                best_def = def_
                best_ra0 = ra0
                best_dec0 = dec0

        # Estimate FOV from the affine coefficients: pixel scale in
        # radians/pixel from the Jacobian of the (px → tangent-plane) map.
        est_fov = 0.0
        # Pixel scale ≈ sqrt(abc[0]^2 + def_[0]^2) rad/px in x direction
        sx = math.sqrt(float(best_abc[0]) ** 2 + float(best_def[0]) ** 2)
        est_fov = math.degrees(2 * math.atan(sx * img_width / 2))

        # Success criteria: require enough RANSAC inliers AND a plausible
        # FOV. The index only covers scales 5°-80°; a fit that reports ~180°
        # is a degenerate 3-point affine on bogus correspondences.
        min_inliers = 5
        fov_min, fov_max = 3.0, 120.0
        success = (
            best_inliers >= min_inliers
            and fov_min <= est_fov <= fov_max
            and best_residual <= 0.05
        )
        reason = ""
        if not success:
            if best_inliers < min_inliers:
                reason = (
                    f"only {best_inliers} RANSAC inliers (need {min_inliers}); "
                    f"consensus correspondences don't agree on a single pointing"
                )
            elif not (fov_min <= est_fov <= fov_max):
                reason = (
                    f"implausible FOV {est_fov:.1f}° (index covers 5°-80°); "
                    f"likely a degenerate fit on too-few inliers"
                )
            elif confidence < 2.0:
                reason = (
                    f"flat vote distribution (peak/median={confidence:.2f}); "
                    f"likely outside index FOV coverage or too many non-catalog sources"
                )
            else:
                reason = (
                    f"fit residual {best_residual:.3f} > 0.05; "
                    f"consensus stars may not match the pointed region"
                )
        return SolveResult(
            success=success,
            ra_rad=best_ra,
            dec_rad=best_dec,
            ra_deg=math.degrees(best_ra),
            dec_deg=math.degrees(best_dec),
            n_quads=len(feats),
            n_votes=float(n_cluster),
            residual=best_residual,
            n_consensus=len(px_list),
            consensus=consensus,
            confidence=confidence,
            failure_reason=reason,
            fov_deg=est_fov,
            affine_abc=best_abc,
            affine_def=best_def,
            affine_ra0=best_ra0,
            affine_dec0=best_dec0,
        )
    else:
        # Fall back to top tile center
        top_tile = unique_tiles[top_tile_indices[0]]
        tmask = vote_tile_ids == top_tile
        tc_ra = float(tile_ra[tmask][0])
        tc_dec = float(tile_dec[tmask][0])

        return SolveResult(
            success=True,
            ra_rad=tc_ra,
            dec_rad=tc_dec,
            ra_deg=math.degrees(tc_ra),
            dec_deg=math.degrees(tc_dec),
            n_quads=len(feats),
            n_votes=float(n_cluster),
            residual=float("inf"),
            n_consensus=0,
            confidence=confidence,
        )


def _jitter_magnitudes(
    stars: list[ProjectedStar],
    rng: np.random.Generator,
    jitter_scale: float,
) -> list[ProjectedStar]:
    """Create a copy of stars with random magnitude jitter added.

    Stars with similar magnitudes will get shuffled into different orderings,
    which produces different canonical forms during quad construction.
    """
    result = []
    for s in stars:
        jittered = ProjectedStar(
            x=s.x, y=s.y,
            mag=s.mag + rng.normal(0, jitter_scale),
            hyg_id=s.hyg_id, hip=s.hip,
        )
        result.append(jittered)
    return result


def solve(
    stars: list[ProjectedStar],
    model: QuadEmbedder,
    sky_index: SkyIndex,
    catalog: parse.StarCatalog,
    img_width: int,
    img_height: int,
    top_n: int = 15,
    k_neighbors: int = 20,
    n_candidates: int = 15,
    merge_radius_deg: float = 7.0,
    n_trials: int = 1,
    mag_jitter: float = 0.0,
    seed: int = 0,
    reject_outlier_bright: bool = True,
    outlier_sigma: float = 2.5,
) -> SolveResult:
    """Solve for sky coordinates given detected stars.

    Parameters
    ----------
    stars : detected stars with pixel positions and instrumental magnitudes
    model : trained QuadEmbedder
    sky_index : loaded FAISS sky index
    catalog : star catalog (for refinement correspondences)
    img_width, img_height : image dimensions
    top_n : number of brightest stars to use for quads
    k_neighbors : number of nearest neighbors per quad query
    n_candidates : number of top tile candidates to try
    merge_radius_deg : radius for merging neighboring tile votes
    n_trials : number of solve attempts with magnitude jitter (1 = no jitter)
    mag_jitter : std of magnitude jitter per trial (in mag units)
    seed : random seed for magnitude jitter

    Returns
    -------
    SolveResult with solved position or success=False
    """
    model.eval()
    rng = np.random.default_rng(seed)

    # Outlier-bright rejection: a detection that's >sigma stddevs brighter
    # than the rest is likely a planet, satellite, or saturated artifact.
    # Including it in top-N wastes ~27% of the quad budget on false matches.
    n_dropped = 0
    if reject_outlier_bright:
        stars, n_dropped = _filter_outlier_bright(stars, sigma=outlier_sigma)

    best_result = SolveResult(success=False)

    for trial in range(n_trials):
        if trial == 0 and mag_jitter == 0.0:
            trial_stars = stars
        elif trial == 0:
            # First trial: use original magnitudes
            trial_stars = stars
        else:
            trial_stars = _jitter_magnitudes(stars, rng, mag_jitter)

        result = _single_trial(
            trial_stars, model, sky_index, catalog,
            img_width, img_height,
            top_n, k_neighbors, n_candidates, merge_radius_deg,
        )

        # Prefer successful results; among equals, more consensus + lower
        # residual wins. A trial that produces a degenerate 3-point affine
        # (residual~0, bogus FOV) must not outrank a genuine fit.
        def _score(r: SolveResult) -> tuple:
            return (int(r.success), r.n_consensus, -r.residual)

        if _score(result) > _score(best_result):
            best_result = result

        # Early exit if we got a good solve
        if result.success and result.residual < 0.01:
            best_result = result
            break

    if n_dropped > 0 and best_result.failure_reason:
        best_result.failure_reason += f" (dropped {n_dropped} outlier-bright detections)"
    return best_result
