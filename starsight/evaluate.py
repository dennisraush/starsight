"""Evaluation and visualization for the quad embedding model.

Generates a set of debug images and plots for inspecting model quality:

1. Scene pairs with matched quads and embedding distances annotated
2. Distance histogram (positive vs negative pairs)
3. Retrieval accuracy (recall@k)
4. Failure gallery (worst positive pairs — where does it struggle?)
5. 2D embedding projection (PCA) colored by sky region
6. Per-FOV-band analysis (breakdown by FOV range)
7. Distortion stress test (heavy barrel/pincushion distortion)
8. Reflection invariance test (mirror a quad, check embedding distance)
9. Hard negative discrimination (nearby sky regions with similar quads)
10. Index-based end-to-end solve accuracy (if index provided)

All numeric metrics are saved to metrics.json for longitudinal comparison
across models and index configurations. Use `compare_reports()` or the
CLI `python -m starsight compare` to diff multiple runs.

Run:
    python -m starsight evaluate [--checkpoint model.pt] [--index sky_index]

If no checkpoint is given, trains a small model on the fly.
Outputs to eval_out/ directory.
"""

from __future__ import annotations

import json
import math
import os
import subprocess
import sys
import time
from datetime import datetime, timezone

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from . import parse, camera, quads
from .model import QuadEmbedder, TrainConfig, train


EVAL_DIR = "eval_out"


# ---------------------------------------------------------------------------
# Metadata collection
# ---------------------------------------------------------------------------

def _git_hash() -> str:
    """Return short git hash of HEAD, or 'unknown'."""
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            stderr=subprocess.DEVNULL, text=True,
        ).strip()
    except Exception:
        return "unknown"


def _collect_metadata(
    checkpoint: str | None,
    model: QuadEmbedder,
    index_path: str | None = None,
) -> dict:
    """Gather run metadata for the metrics report."""
    meta: dict = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "git_hash": _git_hash(),
        "checkpoint": checkpoint or "(trained on-the-fly)",
        "device": str(next(model.parameters()).device),
    }
    # Model architecture
    meta["model"] = {
        "embed_dim": model.net[-1].out_features,
        "hidden_dim": model.net[0].out_features,
        "input_dim": model.net[0].in_features,
        "param_count": sum(p.numel() for p in model.parameters()),
    }
    if index_path:
        meta["index"] = index_path
    return meta


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _load_or_train(catalog: parse.StarCatalog, checkpoint: str | None) -> QuadEmbedder:
    if checkpoint and os.path.exists(checkpoint):
        print(f"Loading model from {checkpoint}")
        state = torch.load(checkpoint, map_location="cpu", weights_only=True)
        model = QuadEmbedder()
        model.load_state_dict(state)
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        return model.to(device)

    print("No checkpoint — training a small model...")
    config = TrainConfig(pairs_per_epoch=10000, epochs=10, seed=42)
    return train(catalog, config)


def _make_second_view(
    params: camera.CameraParams,
    mag_limit: float,
    rng: np.random.Generator,
) -> camera.CameraParams:
    """Create a second camera view of the same sky region."""
    roll_offset = rng.uniform(math.radians(20), math.radians(340))
    return camera.CameraParams(
        ra_rad=params.ra_rad,
        dec_rad=params.dec_rad,
        roll_rad=params.roll_rad + roll_offset,
        fov_deg=params.fov_deg * rng.uniform(0.9, 1.1),
        width=params.width,
        height=params.height,
        k1=rng.normal(0, 0.03),
        k2=rng.normal(0, 0.005),
    )


@torch.no_grad()
def _embed_batch(
    model: QuadEmbedder, features: np.ndarray,
) -> np.ndarray:
    """Embed a batch of feature vectors. Returns (N, D) numpy array."""
    device = next(model.parameters()).device
    t = torch.from_numpy(features).to(device)
    return model(t).cpu().numpy()


# ---------------------------------------------------------------------------
# 1. Scene pair visualization
# ---------------------------------------------------------------------------

def scene_pair_images(
    model: QuadEmbedder,
    catalog: parse.StarCatalog,
    n_scenes: int = 6,
    seed: int = 100,
) -> None:
    """Render side-by-side scene pairs with matched quads annotated."""
    rng = np.random.default_rng(seed)
    model.eval()

    palette = [
        (0, 255, 255), (255, 100, 0), (0, 255, 100), (255, 0, 255),
        (100, 255, 255), (255, 255, 0), (100, 100, 255), (0, 200, 255),
    ]

    for si in range(n_scenes):
        params_a = camera.random_params(rng=rng, fov_range=(15.0, 50.0), distortion=False)
        result_a = camera.generate(catalog, params=params_a, jitter_px=1.0, debug=True, rng=rng)

        params_b = _make_second_view(params_a, result_a.mag_limit, rng)
        result_b = camera.generate(
            catalog, params=params_b, mag_limit=result_a.mag_limit,
            jitter_px=rng.uniform(0.5, 3.0), debug=True, rng=rng,
        )

        # Extract quads and embed
        feats_a, hyg_a, hip_a = quads.extract_features_batch(result_a.stars, top_n=15)
        feats_b, hyg_b, hip_b = quads.extract_features_batch(result_b.stars, top_n=15)

        if len(feats_a) == 0 or len(feats_b) == 0:
            continue

        emb_a = _embed_batch(model, feats_a)
        emb_b = _embed_batch(model, feats_b)

        # Match by HIP IDs
        b_lut: dict[tuple, int] = {}
        for i in range(len(hip_b)):
            row = hip_b[i]
            if np.any(row < 0):
                continue
            b_lut[tuple(sorted(row.tolist()))] = i

        # Build star pixel lookup
        star_lut_a = {s.hyg_id: s for s in result_a.stars}
        star_lut_b = {s.hyg_id: s for s in result_b.stars}

        img_a = result_a.image.copy()
        img_b = result_b.image.copy()

        matches_drawn = 0
        for i in range(len(hip_a)):
            row = hip_a[i]
            if np.any(row < 0):
                continue
            key = tuple(sorted(row.tolist()))
            if key not in b_lut:
                continue

            j = b_lut[key]
            dist = float(np.linalg.norm(emb_a[i] - emb_b[j]))
            color = palette[matches_drawn % len(palette)]

            # Draw quad polygon on both images
            for img, hyg_ids, star_lut in [
                (img_a, hyg_a[i], star_lut_a),
                (img_b, hyg_b[j], star_lut_b),
            ]:
                pts = []
                for hid in hyg_ids:
                    s = star_lut.get(int(hid))
                    if s:
                        pts.append((int(round(s.x)), int(round(s.y))))
                if len(pts) == 4:
                    cv2.polylines(
                        img, [np.array(pts, dtype=np.int32)],
                        True, color, 2, cv2.LINE_AA,
                    )
                    # Filled dot on brightest
                    cv2.circle(img, pts[0], 5, color, -1, cv2.LINE_AA)

            # Distance label on image A
            a_pts = []
            for hid in hyg_a[i]:
                s = star_lut_a.get(int(hid))
                if s:
                    a_pts.append((int(round(s.x)), int(round(s.y))))
            if a_pts:
                cx = sum(p[0] for p in a_pts) // len(a_pts)
                cy = sum(p[1] for p in a_pts) // len(a_pts)
                cv2.putText(
                    img_a, f"d={dist:.3f}", (cx + 8, cy),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.35, color, 1, cv2.LINE_AA,
                )

            matches_drawn += 1
            if matches_drawn >= 8:
                break

        # Stitch side by side
        combined = np.hstack([img_a, img_b])

        # Title bar
        ra_d = math.degrees(params_a.ra_rad)
        dec_d = math.degrees(params_a.dec_rad)
        cv2.putText(
            combined,
            f"Scene {si}: RA={ra_d:.1f} DEC={dec_d:+.1f} FOV={params_a.fov_deg:.1f}  |  "
            f"{matches_drawn} matched quads shown",
            (10, combined.shape[0] - 10),
            cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 220, 0), 1, cv2.LINE_AA,
        )

        path = os.path.join(EVAL_DIR, f"scene_pair_{si:02d}.png")
        cv2.imwrite(path, combined)
        print(f"  {path}: {matches_drawn} matched quads")


# ---------------------------------------------------------------------------
# 2. Distance histogram
# ---------------------------------------------------------------------------

@torch.no_grad()
def distance_histogram(
    model: QuadEmbedder,
    catalog: parse.StarCatalog,
    n_scenes: int = 100,
    seed: int = 200,
) -> dict:
    """Plot positive vs negative embedding distance distributions."""
    rng = np.random.default_rng(seed)
    model.eval()

    pos_dists = []
    all_emb = []

    for _ in range(n_scenes):
        params_a = camera.random_params(rng=rng, distortion=True)
        result_a = camera.project_scene(catalog, params=params_a, jitter_px=1.0, rng=rng)
        feats_a, _, hip_a = quads.extract_features_batch(result_a.stars, top_n=15)
        if len(feats_a) == 0:
            continue

        params_b = _make_second_view(params_a, result_a.mag_limit, rng)
        result_b = camera.project_scene(
            catalog, params=params_b, mag_limit=result_a.mag_limit,
            jitter_px=rng.uniform(0.5, 3.0), rng=rng,
        )
        feats_b, _, hip_b = quads.extract_features_batch(result_b.stars, top_n=15)
        if len(feats_b) == 0:
            continue

        emb_a = _embed_batch(model, feats_a)
        emb_b = _embed_batch(model, feats_b)

        # Collect all embeddings for negative sampling
        all_emb.append(emb_a)

        # Match positives
        b_lut: dict[tuple, int] = {}
        for i in range(len(hip_b)):
            row = hip_b[i]
            if np.any(row < 0):
                continue
            b_lut[tuple(sorted(row.tolist()))] = i

        for i in range(len(hip_a)):
            row = hip_a[i]
            if np.any(row < 0):
                continue
            key = tuple(sorted(row.tolist()))
            if key in b_lut:
                j = b_lut[key]
                pos_dists.append(float(np.linalg.norm(emb_a[i] - emb_b[j])))

    # Negative distances: random pairs from all collected embeddings
    all_emb = np.concatenate(all_emb, axis=0)
    n_sample = min(len(all_emb), 1000)
    idx = rng.choice(len(all_emb), size=n_sample, replace=False)
    sample = all_emb[idx]
    # Pairwise distances (upper triangle)
    diff = sample[:, None, :] - sample[None, :, :]
    pw = np.sqrt((diff ** 2).sum(axis=2))
    mask = np.triu(np.ones(n_sample, dtype=bool), k=1)
    neg_dists = pw[mask].tolist()

    pos = np.array(pos_dists)
    neg = np.array(neg_dists)

    fig, ax = plt.subplots(figsize=(8, 4))
    bins = np.linspace(0, 2.0, 80)
    ax.hist(pos, bins=bins, alpha=0.7, label=f"Positive ({len(pos)})", color="#2ecc71", density=True)
    ax.hist(neg, bins=bins, alpha=0.7, label=f"Negative ({len(neg)})", color="#e74c3c", density=True)
    ax.set_xlabel("L2 distance")
    ax.set_ylabel("Density")
    ax.set_title("Embedding Distance Distribution")
    ax.legend()

    separation = float((neg.mean() - pos.mean()) / (pos.std() + neg.std() + 1e-8))
    ax.text(
        0.98, 0.95,
        f"pos: {pos.mean():.4f} +/- {pos.std():.4f}\n"
        f"neg: {neg.mean():.4f} +/- {neg.std():.4f}\n"
        f"separation: {separation:.2f}",
        transform=ax.transAxes, ha="right", va="top",
        fontsize=9, family="monospace",
        bbox=dict(boxstyle="round", facecolor="white", alpha=0.8),
    )

    path = os.path.join(EVAL_DIR, "distance_histogram.png")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"  {path}: separation={separation:.2f}")

    # Compute overlap: fraction of positive distances above the negative median
    neg_median = float(np.median(neg))
    pos_above_neg_median = float((pos > neg_median).mean()) if len(pos) > 0 else 1.0

    # Equal error rate approximation: threshold where FPR ≈ FNR
    thresholds = np.linspace(0, 2.0, 500)
    best_eer = 1.0
    best_thr = 0.0
    for thr in thresholds:
        fnr = (pos > thr).mean() if len(pos) > 0 else 0.0
        fpr = (neg <= thr).mean() if len(neg) > 0 else 0.0
        eer = (fnr + fpr) / 2
        if abs(fnr - fpr) < abs(best_eer * 2 - 1):
            best_eer = eer
            best_thr = thr

    return {
        "pos_mean": float(pos.mean()),
        "pos_std": float(pos.std()),
        "pos_median": float(np.median(pos)),
        "pos_p90": float(np.percentile(pos, 90)) if len(pos) > 1 else 0.0,
        "pos_p99": float(np.percentile(pos, 99)) if len(pos) > 1 else 0.0,
        "neg_mean": float(neg.mean()),
        "neg_std": float(neg.std()),
        "neg_median": float(neg_median),
        "neg_p10": float(np.percentile(neg, 10)) if len(neg) > 1 else 0.0,
        "separation": separation,
        "eer": float(best_eer),
        "eer_threshold": float(best_thr),
        "pos_above_neg_median": pos_above_neg_median,
        "n_positive": len(pos),
        "n_negative": len(neg),
    }


# ---------------------------------------------------------------------------
# 3. Retrieval accuracy (recall@k)
# ---------------------------------------------------------------------------

@torch.no_grad()
def retrieval_accuracy(
    model: QuadEmbedder,
    catalog: parse.StarCatalog,
    n_scenes: int = 100,
    ks: tuple[int, ...] = (1, 5, 10, 20),
    seed: int = 300,
) -> dict:
    """Measure recall@k: how often is the true match among the k nearest?

    For each scene pair, embeds all quads from both views, then for each
    quad in view A that has a match in view B, checks if the correct
    match is among the k nearest neighbors in view B's embedding set.
    """
    rng = np.random.default_rng(seed)
    model.eval()

    hits = {k: 0 for k in ks}
    total = 0

    for _ in range(n_scenes):
        params_a = camera.random_params(rng=rng, distortion=True)
        result_a = camera.project_scene(catalog, params=params_a, jitter_px=1.0, rng=rng)
        feats_a, _, hip_a = quads.extract_features_batch(result_a.stars, top_n=15)

        params_b = _make_second_view(params_a, result_a.mag_limit, rng)
        result_b = camera.project_scene(
            catalog, params=params_b, mag_limit=result_a.mag_limit,
            jitter_px=rng.uniform(0.5, 3.0), rng=rng,
        )
        feats_b, _, hip_b = quads.extract_features_batch(result_b.stars, top_n=15)

        if len(feats_a) < 2 or len(feats_b) < 2:
            continue

        emb_a = _embed_batch(model, feats_a)
        emb_b = _embed_batch(model, feats_b)

        # Build B lookup
        b_lut: dict[tuple, int] = {}
        for i in range(len(hip_b)):
            row = hip_b[i]
            if np.any(row < 0):
                continue
            b_lut[tuple(sorted(row.tolist()))] = i

        # Distance matrix: (len_a, len_b)
        dists = np.linalg.norm(emb_a[:, None] - emb_b[None, :], axis=2)
        # Sorted neighbor indices for each query
        nn_indices = np.argsort(dists, axis=1)

        for i in range(len(hip_a)):
            row = hip_a[i]
            if np.any(row < 0):
                continue
            key = tuple(sorted(row.tolist()))
            if key not in b_lut:
                continue
            j_true = b_lut[key]
            total += 1
            for k in ks:
                if j_true in nn_indices[i, :k]:
                    hits[k] += 1

    recall = {k: hits[k] / max(total, 1) for k in ks}

    # Mean reciprocal rank — computed from the same data collected above
    mrr_sum = 0.0
    mrr_count = 0

    # Re-derive from the same seed (same scenes), but this time track ranks
    rng2 = np.random.default_rng(seed)
    for _ in range(n_scenes):
        params_a = camera.random_params(rng=rng2, distortion=True)
        result_a = camera.project_scene(catalog, params=params_a, jitter_px=1.0, rng=rng2)
        feats_a2, _, hip_a2 = quads.extract_features_batch(result_a.stars, top_n=15)

        params_b = _make_second_view(params_a, result_a.mag_limit, rng2)
        result_b = camera.project_scene(
            catalog, params=params_b, mag_limit=result_a.mag_limit,
            jitter_px=rng2.uniform(0.5, 3.0), rng=rng2,
        )
        feats_b2, _, hip_b2 = quads.extract_features_batch(result_b.stars, top_n=15)

        if len(feats_a2) < 2 or len(feats_b2) < 2:
            continue

        emb_a2 = _embed_batch(model, feats_a2)
        emb_b2 = _embed_batch(model, feats_b2)

        b_lut2: dict[tuple, int] = {}
        for i in range(len(hip_b2)):
            row = hip_b2[i]
            if np.any(row < 0):
                continue
            b_lut2[tuple(sorted(row.tolist()))] = i

        dists2 = np.linalg.norm(emb_a2[:, None] - emb_b2[None, :], axis=2)
        nn_idx = np.argsort(dists2, axis=1)

        for i in range(len(hip_a2)):
            row = hip_a2[i]
            if np.any(row < 0):
                continue
            key = tuple(sorted(row.tolist()))
            if key not in b_lut2:
                continue
            j_true = b_lut2[key]
            rank = int(np.where(nn_idx[i] == j_true)[0][0]) + 1
            mrr_sum += 1.0 / rank
            mrr_count += 1

    mrr = mrr_sum / max(mrr_count, 1)

    fig, ax = plt.subplots(figsize=(6, 3.5))
    ax.bar([str(k) for k in ks], [recall[k] * 100 for k in ks], color="#3498db")
    ax.set_xlabel("k")
    ax.set_ylabel("Recall@k (%)")
    ax.set_title(f"Retrieval Accuracy (n={total} queries, MRR={mrr:.3f})")
    ax.set_ylim(0, 105)
    for i, k in enumerate(ks):
        ax.text(i, recall[k] * 100 + 1.5, f"{recall[k]*100:.1f}%", ha="center", fontsize=9)

    path = os.path.join(EVAL_DIR, "recall_at_k.png")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"  {path}: " + " | ".join(f"R@{k}={recall[k]*100:.1f}%" for k in ks) + f" | MRR={mrr:.3f}")

    return {
        "total_queries": total,
        "recall": {f"R@{k}": recall[k] for k in ks},
        "mrr": mrr,
    }


# ---------------------------------------------------------------------------
# 4. Failure gallery
# ---------------------------------------------------------------------------

@torch.no_grad()
def failure_gallery(
    model: QuadEmbedder,
    catalog: parse.StarCatalog,
    n_scenes: int = 100,
    top_failures: int = 12,
    seed: int = 400,
) -> None:
    """Show the worst positive pairs — highest embedding distance despite
    being the same quad. Useful for spotting canonicalization issues."""
    rng = np.random.default_rng(seed)
    model.eval()

    failures = []  # (dist, feats_a, feats_b, hip_ids, fov, ra, dec)

    for _ in range(n_scenes):
        params_a = camera.random_params(rng=rng, distortion=True)
        result_a = camera.project_scene(catalog, params=params_a, jitter_px=1.0, rng=rng)
        feats_a, _, hip_a = quads.extract_features_batch(result_a.stars, top_n=15)

        params_b = _make_second_view(params_a, result_a.mag_limit, rng)
        result_b = camera.project_scene(
            catalog, params=params_b, mag_limit=result_a.mag_limit,
            jitter_px=rng.uniform(0.5, 3.0), rng=rng,
        )
        feats_b, _, hip_b = quads.extract_features_batch(result_b.stars, top_n=15)

        if len(feats_a) == 0 or len(feats_b) == 0:
            continue

        emb_a = _embed_batch(model, feats_a)
        emb_b = _embed_batch(model, feats_b)

        b_lut: dict[tuple, int] = {}
        for i in range(len(hip_b)):
            row = hip_b[i]
            if np.any(row < 0):
                continue
            b_lut[tuple(sorted(row.tolist()))] = i

        for i in range(len(hip_a)):
            row = hip_a[i]
            if np.any(row < 0):
                continue
            key = tuple(sorted(row.tolist()))
            if key in b_lut:
                j = b_lut[key]
                dist = float(np.linalg.norm(emb_a[i] - emb_b[j]))
                failures.append((
                    dist, feats_a[i], feats_b[j], hip_a[i],
                    params_a.fov_deg,
                    math.degrees(params_a.ra_rad),
                    math.degrees(params_a.dec_rad),
                ))

    # Sort by distance descending
    failures.sort(key=lambda x: x[0], reverse=True)
    worst = failures[:top_failures]

    if not worst:
        print("  No failures to show.")
        return

    # Plot: for each failure, show the two 24-dim feature vectors as bar charts
    cols = min(4, top_failures)
    rows = (top_failures + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(4 * cols, 3 * rows))
    if rows == 1 and cols == 1:
        axes = np.array([[axes]])
    elif rows == 1:
        axes = axes[None, :]
    elif cols == 1:
        axes = axes[:, None]

    for idx, (dist, fa, fb, hips, fov, ra, dec) in enumerate(worst):
        r, c = divmod(idx, cols)
        ax = axes[r, c]
        x = np.arange(24)
        ax.bar(x - 0.15, fa, width=0.3, alpha=0.8, label="View A", color="#3498db")
        ax.bar(x + 0.15, fb, width=0.3, alpha=0.8, label="View B", color="#e74c3c")
        ax.set_title(f"d={dist:.4f}\nFOV={fov:.0f} RA={ra:.0f} DEC={dec:+.0f}", fontsize=8)
        ax.set_xticks([0, 8, 12, 18, 23])
        ax.set_xticklabels(["pos", "mag", "pw_d", "pw_m", ""], fontsize=7)
        ax.tick_params(axis="y", labelsize=7)
        if idx == 0:
            ax.legend(fontsize=7)

    # Hide empty subplots
    for idx in range(len(worst), rows * cols):
        r, c = divmod(idx, cols)
        axes[r, c].set_visible(False)

    fig.suptitle(f"Top {len(worst)} worst positive pairs (highest embedding distance)", fontsize=11)
    path = os.path.join(EVAL_DIR, "failure_gallery.png")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"  {path}: worst dist = {worst[0][0]:.4f}")


# ---------------------------------------------------------------------------
# 5. PCA embedding projection
# ---------------------------------------------------------------------------

@torch.no_grad()
def embedding_pca(
    model: QuadEmbedder,
    catalog: parse.StarCatalog,
    n_scenes: int = 30,
    seed: int = 500,
) -> None:
    """Project embeddings to 2D via PCA, colored by sky region."""
    rng = np.random.default_rng(seed)
    model.eval()

    embeddings = []
    region_ids = []

    for scene_id in range(n_scenes):
        params = camera.random_params(rng=rng, distortion=True)
        result = camera.project_scene(catalog, params=params, jitter_px=1.0, rng=rng)
        feats, _, hip = quads.extract_features_batch(result.stars, top_n=15)
        if len(feats) == 0:
            continue

        # Subsample to keep visualization manageable
        if len(feats) > 50:
            sel = rng.choice(len(feats), size=50, replace=False)
            feats = feats[sel]

        emb = _embed_batch(model, feats)
        embeddings.append(emb)
        region_ids.extend([scene_id] * len(emb))

    all_emb = np.concatenate(embeddings, axis=0)
    region_ids = np.array(region_ids)

    # PCA
    centered = all_emb - all_emb.mean(axis=0)
    _, _, Vt = np.linalg.svd(centered, full_matrices=False)
    proj = centered @ Vt[:2].T  # (N, 2)

    fig, ax = plt.subplots(figsize=(8, 8))
    scatter = ax.scatter(
        proj[:, 0], proj[:, 1],
        c=region_ids, cmap="tab20", s=8, alpha=0.6,
    )
    ax.set_xlabel("PC1")
    ax.set_ylabel("PC2")
    ax.set_title(f"Embedding PCA — {n_scenes} sky regions, {len(all_emb)} quads")

    # Annotate cluster centers
    for sid in range(n_scenes):
        mask = region_ids == sid
        if mask.sum() < 3:
            continue
        cx, cy = proj[mask].mean(axis=0)
        ax.annotate(
            str(sid), (cx, cy), fontsize=6, ha="center", va="center",
            bbox=dict(boxstyle="round,pad=0.15", fc="white", alpha=0.6, lw=0.5),
        )

    path = os.path.join(EVAL_DIR, "embedding_pca.png")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"  {path}: {n_scenes} regions, {len(all_emb)} points")


# ---------------------------------------------------------------------------
# 6. Per-FOV-band analysis
# ---------------------------------------------------------------------------

@torch.no_grad()
def per_fov_analysis(
    model: QuadEmbedder,
    catalog: parse.StarCatalog,
    fov_bands: tuple[tuple[float, float], ...] = (
        (5.0, 15.0), (15.0, 35.0), (35.0, 60.0), (60.0, 90.0),
    ),
    n_scenes_per_band: int = 50,
    seed: int = 600,
) -> dict:
    """Evaluate embedding quality broken down by FOV range.

    This reveals if the model struggles more at specific FOV ranges
    (e.g., wide FOV with distortion, narrow FOV with few stars).
    """
    rng = np.random.default_rng(seed)
    model.eval()

    band_results = {}

    for fov_lo, fov_hi in fov_bands:
        pos_dists = []
        neg_dists = []
        all_emb = []

        for _ in range(n_scenes_per_band):
            params_a = camera.random_params(
                rng=rng, fov_range=(fov_lo, fov_hi), distortion=True,
            )
            result_a = camera.project_scene(
                catalog, params=params_a, jitter_px=1.0, rng=rng,
            )
            feats_a, _, hip_a = quads.extract_features_batch(
                result_a.stars, top_n=15,
            )
            if len(feats_a) < 2:
                continue

            params_b = _make_second_view(params_a, result_a.mag_limit, rng)
            result_b = camera.project_scene(
                catalog, params=params_b, mag_limit=result_a.mag_limit,
                jitter_px=rng.uniform(0.5, 3.0), rng=rng,
            )
            feats_b, _, hip_b = quads.extract_features_batch(
                result_b.stars, top_n=15,
            )
            if len(feats_b) < 2:
                continue

            emb_a = _embed_batch(model, feats_a)
            emb_b = _embed_batch(model, feats_b)
            all_emb.append(emb_a)

            b_lut: dict[tuple, int] = {}
            for i in range(len(hip_b)):
                row = hip_b[i]
                if np.any(row < 0):
                    continue
                b_lut[tuple(sorted(row.tolist()))] = i

            for i in range(len(hip_a)):
                row = hip_a[i]
                if np.any(row < 0):
                    continue
                key = tuple(sorted(row.tolist()))
                if key in b_lut:
                    j = b_lut[key]
                    pos_dists.append(
                        float(np.linalg.norm(emb_a[i] - emb_b[j]))
                    )

        # Negative distances from random pairs
        if all_emb:
            cat_emb = np.concatenate(all_emb, axis=0)
            n_sample = min(len(cat_emb), 500)
            idx = rng.choice(len(cat_emb), size=n_sample, replace=False)
            sample = cat_emb[idx]
            diff = sample[:, None, :] - sample[None, :, :]
            pw = np.sqrt((diff**2).sum(axis=2))
            triu_mask = np.triu(np.ones(n_sample, dtype=bool), k=1)
            neg_dists = pw[triu_mask].tolist()

        pos = np.array(pos_dists) if pos_dists else np.array([0.0])
        neg = np.array(neg_dists) if neg_dists else np.array([1.0])

        separation = float(
            (neg.mean() - pos.mean()) / (pos.std() + neg.std() + 1e-8)
        )

        band_label = f"{fov_lo:.0f}-{fov_hi:.0f}°"
        band_results[band_label] = {
            "pos_mean": float(pos.mean()),
            "pos_std": float(pos.std()),
            "neg_mean": float(neg.mean()),
            "neg_std": float(neg.std()),
            "separation": separation,
            "n_positive": len(pos_dists),
        }

    # Plot
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))

    labels = list(band_results.keys())
    seps = [band_results[l]["separation"] for l in labels]
    pos_means = [band_results[l]["pos_mean"] for l in labels]
    neg_means = [band_results[l]["neg_mean"] for l in labels]

    ax = axes[0]
    ax.bar(labels, seps, color="#3498db")
    ax.set_ylabel("Separation Score")
    ax.set_title("Separation by FOV Band")
    ax.axhline(y=4.0, color="green", linestyle="--", alpha=0.5, label="excellent (4.0)")
    ax.axhline(y=2.0, color="orange", linestyle="--", alpha=0.5, label="good (2.0)")
    ax.legend(fontsize=8)

    ax = axes[1]
    x = np.arange(len(labels))
    w = 0.35
    ax.bar(x - w / 2, pos_means, w, label="Positive", color="#2ecc71")
    ax.bar(x + w / 2, neg_means, w, label="Negative", color="#e74c3c")
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylabel("Mean L2 Distance")
    ax.set_title("Distance by FOV Band")
    ax.legend()

    path = os.path.join(EVAL_DIR, "per_fov_analysis.png")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"  {path}: " + " | ".join(
        f"{l}: sep={band_results[l]['separation']:.2f}" for l in labels
    ))

    return band_results


# ---------------------------------------------------------------------------
# 7. Distortion stress test
# ---------------------------------------------------------------------------

@torch.no_grad()
def distortion_stress_test(
    model: QuadEmbedder,
    catalog: parse.StarCatalog,
    n_scenes: int = 80,
    seed: int = 700,
) -> dict:
    """Test embedding quality under extreme lens distortion.

    Generates pairs where View B has heavy barrel/pincushion distortion
    (k1, k2 much larger than training range). This measures how well
    the model generalizes to real wide-angle phone cameras.
    """
    rng = np.random.default_rng(seed)
    model.eval()

    distortion_levels = {
        "none": (0.0, 0.0),
        "mild": (0.05, 0.01),
        "moderate": (0.12, 0.03),
        "heavy": (0.25, 0.06),
        "extreme": (0.40, 0.10),
    }

    results = {}

    for level_name, (k1_mag, k2_mag) in distortion_levels.items():
        pos_dists = []

        for _ in range(n_scenes):
            params_a = camera.random_params(
                rng=rng, fov_range=(25.0, 60.0), distortion=False,
            )
            result_a = camera.project_scene(
                catalog, params=params_a, jitter_px=1.0, rng=rng,
            )
            feats_a, _, hip_a = quads.extract_features_batch(
                result_a.stars, top_n=15,
            )
            if len(feats_a) < 2:
                continue

            # View B: same pointing, with specific distortion level
            k1_sign = rng.choice([-1, 1])
            k2_sign = rng.choice([-1, 1])
            roll_offset = rng.uniform(0, 2 * math.pi)
            params_b = camera.CameraParams(
                ra_rad=params_a.ra_rad,
                dec_rad=params_a.dec_rad,
                roll_rad=roll_offset,
                fov_deg=params_a.fov_deg,
                width=params_a.width,
                height=params_a.height,
                k1=k1_sign * k1_mag,
                k2=k2_sign * k2_mag,
            )
            result_b = camera.project_scene(
                catalog, params=params_b, mag_limit=result_a.mag_limit,
                jitter_px=1.0, rng=rng,
            )
            feats_b, _, hip_b = quads.extract_features_batch(
                result_b.stars, top_n=15,
            )
            if len(feats_b) < 2:
                continue

            emb_a = _embed_batch(model, feats_a)
            emb_b = _embed_batch(model, feats_b)

            b_lut: dict[tuple, int] = {}
            for i in range(len(hip_b)):
                row = hip_b[i]
                if np.any(row < 0):
                    continue
                b_lut[tuple(sorted(row.tolist()))] = i

            for i in range(len(hip_a)):
                row = hip_a[i]
                if np.any(row < 0):
                    continue
                key = tuple(sorted(row.tolist()))
                if key in b_lut:
                    j = b_lut[key]
                    pos_dists.append(
                        float(np.linalg.norm(emb_a[i] - emb_b[j]))
                    )

        pos = np.array(pos_dists) if pos_dists else np.array([0.0])
        results[level_name] = {
            "mean": float(pos.mean()),
            "std": float(pos.std()),
            "p90": float(np.percentile(pos, 90)) if len(pos) > 1 else 0.0,
            "n_pairs": len(pos_dists),
        }

    # Plot
    fig, ax = plt.subplots(figsize=(8, 4))
    labels = list(results.keys())
    means = [results[l]["mean"] for l in labels]
    stds = [results[l]["std"] for l in labels]
    p90s = [results[l]["p90"] for l in labels]

    x = np.arange(len(labels))
    ax.bar(x, means, yerr=stds, capsize=4, color="#3498db", alpha=0.8, label="Mean ± Std")
    ax.scatter(x, p90s, color="#e74c3c", zorder=5, label="90th percentile", s=40)
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylabel("Positive Pair L2 Distance")
    ax.set_title("Embedding Stability Under Distortion")
    ax.legend()

    for i, l in enumerate(labels):
        ax.text(i, means[i] + stds[i] + 0.02, f"n={results[l]['n_pairs']}",
                ha="center", fontsize=8)

    path = os.path.join(EVAL_DIR, "distortion_stress.png")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"  {path}: " + " | ".join(
        f"{l}: {results[l]['mean']:.4f}" for l in labels
    ))

    return results


# ---------------------------------------------------------------------------
# 8. Reflection invariance test
# ---------------------------------------------------------------------------

@torch.no_grad()
def reflection_invariance(
    model: QuadEmbedder,
    catalog: parse.StarCatalog,
    n_scenes: int = 100,
    seed: int = 800,
) -> dict:
    """Test whether the model produces similar embeddings for a quad and
    its mirror image (y-coordinates negated in canonical frame).

    This is the residual ambiguity that canonicalization doesn't resolve:
    two quads that are reflections of each other should map to nearby
    embeddings so that matching works regardless of which chirality the
    detector produces.
    """
    from .model import _reflect_features

    rng = np.random.default_rng(seed)
    model.eval()

    reflect_dists = []
    normal_dists = []  # positive pair distances for comparison

    for _ in range(n_scenes):
        params_a = camera.random_params(rng=rng, distortion=True)
        result_a = camera.project_scene(
            catalog, params=params_a, jitter_px=1.0, rng=rng,
        )
        feats_a, _, hip_a = quads.extract_features_batch(
            result_a.stars, top_n=15,
        )
        if len(feats_a) < 2:
            continue

        # Normal positive pair for comparison
        params_b = _make_second_view(params_a, result_a.mag_limit, rng)
        result_b = camera.project_scene(
            catalog, params=params_b, mag_limit=result_a.mag_limit,
            jitter_px=1.0, rng=rng,
        )
        feats_b, _, hip_b = quads.extract_features_batch(
            result_b.stars, top_n=15,
        )

        emb_a = _embed_batch(model, feats_a)

        # Reflected version of each quad in View A
        feats_reflected = np.array([_reflect_features(f) for f in feats_a])
        emb_reflected = _embed_batch(model, feats_reflected)

        # Distance: original vs reflected
        for i in range(len(emb_a)):
            reflect_dists.append(
                float(np.linalg.norm(emb_a[i] - emb_reflected[i]))
            )

        # Normal positive distances for comparison
        if len(feats_b) >= 2:
            emb_b = _embed_batch(model, feats_b)
            b_lut: dict[tuple, int] = {}
            for i in range(len(hip_b)):
                row = hip_b[i]
                if np.any(row < 0):
                    continue
                b_lut[tuple(sorted(row.tolist()))] = i

            for i in range(len(hip_a)):
                row = hip_a[i]
                if np.any(row < 0):
                    continue
                key = tuple(sorted(row.tolist()))
                if key in b_lut:
                    j = b_lut[key]
                    normal_dists.append(
                        float(np.linalg.norm(emb_a[i] - emb_b[j]))
                    )

    reflect = np.array(reflect_dists) if reflect_dists else np.array([0.0])
    normal = np.array(normal_dists) if normal_dists else np.array([0.0])

    fig, ax = plt.subplots(figsize=(8, 4))
    bins = np.linspace(0, 2.0, 60)
    ax.hist(normal, bins=bins, alpha=0.7, label=f"Normal pos ({len(normal)})",
            color="#2ecc71", density=True)
    ax.hist(reflect, bins=bins, alpha=0.7, label=f"Reflected ({len(reflect)})",
            color="#9b59b6", density=True)
    ax.set_xlabel("L2 Distance")
    ax.set_ylabel("Density")
    ax.set_title("Reflection Invariance: Original vs Mirrored Quads")
    ax.legend()
    ax.text(
        0.98, 0.95,
        f"reflect: {reflect.mean():.4f} ± {reflect.std():.4f}\n"
        f"normal: {normal.mean():.4f} ± {normal.std():.4f}",
        transform=ax.transAxes, ha="right", va="top",
        fontsize=9, family="monospace",
        bbox=dict(boxstyle="round", facecolor="white", alpha=0.8),
    )

    path = os.path.join(EVAL_DIR, "reflection_invariance.png")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"  {path}: reflect={reflect.mean():.4f} vs normal={normal.mean():.4f}")

    return {
        "reflect_mean": float(reflect.mean()),
        "reflect_std": float(reflect.std()),
        "normal_mean": float(normal.mean()),
        "normal_std": float(normal.std()),
        "n_reflect": len(reflect_dists),
        "n_normal": len(normal_dists),
    }


# ---------------------------------------------------------------------------
# 9. Hard negative discrimination
# ---------------------------------------------------------------------------

@torch.no_grad()
def hard_negative_discrimination(
    model: QuadEmbedder,
    catalog: parse.StarCatalog,
    n_scenes: int = 50,
    offset_deg: float = 5.0,
    seed: int = 900,
) -> dict:
    """Test whether the model can distinguish quads from nearby but different
    sky regions.

    For each scene, generates quads from a pointing and from a second pointing
    offset by `offset_deg`. Quads that share NO stars should have large
    embedding distance (true negatives), while quads that share some stars
    but differ in one or more (confusable negatives) should still be
    distinguishable.

    This measures discrimination at the boundary where voting needs to work.
    """
    rng = np.random.default_rng(seed)
    model.eval()

    # Different sky regions: no shared stars → should be easy negatives
    diff_region_dists = []
    # Adjacent regions: potentially similar geometry → hard negatives
    adjacent_dists = []
    # True positives for reference
    pos_dists = []

    for _ in range(n_scenes):
        params_a = camera.random_params(
            rng=rng, fov_range=(15.0, 40.0), distortion=True,
        )
        result_a = camera.project_scene(
            catalog, params=params_a, jitter_px=1.0, rng=rng,
        )
        feats_a, _, hip_a = quads.extract_features_batch(
            result_a.stars, top_n=15,
        )
        if len(feats_a) < 4:
            continue

        emb_a = _embed_batch(model, feats_a)

        # Adjacent scene: offset by a few degrees
        offset_ra = math.radians(offset_deg) / max(math.cos(params_a.dec_rad), 0.1)
        params_adj = camera.CameraParams(
            ra_rad=params_a.ra_rad + offset_ra,
            dec_rad=params_a.dec_rad,
            roll_rad=rng.uniform(0, 2 * math.pi),
            fov_deg=params_a.fov_deg,
            width=params_a.width,
            height=params_a.height,
            k1=params_a.k1, k2=params_a.k2,
        )
        result_adj = camera.project_scene(
            catalog, params=params_adj, mag_limit=result_a.mag_limit,
            jitter_px=1.0, rng=rng,
        )
        feats_adj, _, hip_adj = quads.extract_features_batch(
            result_adj.stars, top_n=15,
        )

        # Distant scene: completely different part of sky
        params_far = camera.random_params(
            rng=rng, fov_range=(15.0, 40.0), distortion=True,
        )
        result_far = camera.project_scene(
            catalog, params=params_far, jitter_px=1.0, rng=rng,
        )
        feats_far, _, hip_far = quads.extract_features_batch(
            result_far.stars, top_n=15,
        )

        # Positive pair (same sky, different view)
        params_b = _make_second_view(params_a, result_a.mag_limit, rng)
        result_b = camera.project_scene(
            catalog, params=params_b, mag_limit=result_a.mag_limit,
            jitter_px=1.0, rng=rng,
        )
        feats_b, _, hip_b = quads.extract_features_batch(
            result_b.stars, top_n=15,
        )

        # Embed all
        if len(feats_adj) >= 2:
            emb_adj = _embed_batch(model, feats_adj)
            # Build HIP set for A quads to identify shared vs non-shared
            a_hip_sets = []
            for i in range(len(hip_a)):
                row = hip_a[i]
                if np.any(row < 0):
                    a_hip_sets.append(None)
                else:
                    a_hip_sets.append(frozenset(row.tolist()))

            for i in range(min(len(emb_a), 20)):
                for j in range(min(len(emb_adj), 20)):
                    d = float(np.linalg.norm(emb_a[i] - emb_adj[j]))
                    adjacent_dists.append(d)

        if len(feats_far) >= 2:
            emb_far = _embed_batch(model, feats_far)
            for i in range(min(len(emb_a), 20)):
                for j in range(min(len(emb_far), 20)):
                    d = float(np.linalg.norm(emb_a[i] - emb_far[j]))
                    diff_region_dists.append(d)

        if len(feats_b) >= 2:
            emb_b = _embed_batch(model, feats_b)
            b_lut: dict[tuple, int] = {}
            for i in range(len(hip_b)):
                row = hip_b[i]
                if np.any(row < 0):
                    continue
                b_lut[tuple(sorted(row.tolist()))] = i

            for i in range(len(hip_a)):
                row = hip_a[i]
                if np.any(row < 0):
                    continue
                key = tuple(sorted(row.tolist()))
                if key in b_lut:
                    j = b_lut[key]
                    pos_dists.append(
                        float(np.linalg.norm(emb_a[i] - emb_b[j]))
                    )

    pos = np.array(pos_dists) if pos_dists else np.array([0.0])
    adj = np.array(adjacent_dists) if adjacent_dists else np.array([1.0])
    far = np.array(diff_region_dists) if diff_region_dists else np.array([1.0])

    fig, ax = plt.subplots(figsize=(8, 4))
    bins = np.linspace(0, 2.0, 80)
    ax.hist(pos, bins=bins, alpha=0.6, label=f"Positive ({len(pos)})",
            color="#2ecc71", density=True)
    ax.hist(adj, bins=bins, alpha=0.6, label=f"Adjacent {offset_deg}° ({len(adj)})",
            color="#f39c12", density=True)
    ax.hist(far, bins=bins, alpha=0.6, label=f"Distant ({len(far)})",
            color="#e74c3c", density=True)
    ax.set_xlabel("L2 Distance")
    ax.set_ylabel("Density")
    ax.set_title("Hard Negative Discrimination: Positive vs Adjacent vs Distant")
    ax.legend()

    ax.text(
        0.98, 0.95,
        f"pos: {pos.mean():.4f}\n"
        f"adj {offset_deg}°: {adj.mean():.4f}\n"
        f"far: {far.mean():.4f}",
        transform=ax.transAxes, ha="right", va="top",
        fontsize=9, family="monospace",
        bbox=dict(boxstyle="round", facecolor="white", alpha=0.8),
    )

    path = os.path.join(EVAL_DIR, "hard_negative_discrimination.png")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"  {path}: pos={pos.mean():.4f} adj={adj.mean():.4f} far={far.mean():.4f}")

    return {
        "pos_mean": float(pos.mean()),
        "adjacent_mean": float(adj.mean()),
        "distant_mean": float(far.mean()),
        "pos_adj_gap": float(adj.mean() - pos.mean()),
        "adj_far_gap": float(far.mean() - adj.mean()),
        "n_pos": len(pos_dists),
        "n_adj": len(adjacent_dists),
        "n_far": len(diff_region_dists),
    }


# ---------------------------------------------------------------------------
# 10. Index-based end-to-end solve accuracy
# ---------------------------------------------------------------------------

@torch.no_grad()
def _find_vote_peak(
    vote_ra: np.ndarray,
    vote_dec: np.ndarray,
    bin_deg: float = 1.0,
    weights: np.ndarray | None = None,
) -> tuple[float, float, float]:
    """Find the densest cluster of votes using a coarse RA/DEC grid.

    Bins votes into a grid with neighbor smoothing, finds the peak bin,
    then refines by weighted-averaging all votes within 3° of the peak
    center. Returns (ra, dec, weighted_vote_count).
    Much faster than O(n²) all-pairs for large vote counts.
    """
    n = len(vote_ra)
    if weights is None:
        weights = np.ones(n, dtype=np.float64)

    # Quantize into grid bins
    bin_rad = math.radians(bin_deg)
    ra_bins = ((vote_ra % (2 * math.pi)) / bin_rad).astype(np.int32)
    dec_bins = ((vote_dec + math.pi / 2) / bin_rad).astype(np.int32)

    # Accumulate weighted votes with 3x3 neighbor smoothing (vectorized).
    # Center bin gets full weight, 8 neighbors get half weight.
    offsets = np.array(
        [(dra, ddec) for dra in (-1, 0, 1) for ddec in (-1, 0, 1)],
        dtype=np.int32,
    )  # (9, 2)
    kernel_w = np.where(
        (offsets[:, 0] == 0) & (offsets[:, 1] == 0), 1.0, 0.5
    )  # (9,)

    # Broadcast: (n, 9) keys and weights
    all_ra_bins = ra_bins[:, None] + offsets[None, :, 0]   # (n, 9)
    all_dec_bins = dec_bins[:, None] + offsets[None, :, 1]  # (n, 9)
    all_keys = (all_ra_bins * 10000 + all_dec_bins).ravel()  # (n*9,)
    all_w = (weights[:, None] * kernel_w[None, :]).ravel()   # (n*9,)

    # Sum weights per unique key using np.unique + np.bincount
    unique_keys, inverse = np.unique(all_keys, return_inverse=True)
    bin_totals = np.bincount(inverse, weights=all_w, minlength=len(unique_keys))
    best_idx = np.argmax(bin_totals)
    best_key = int(unique_keys[best_idx])
    best_weight = float(bin_totals[best_idx])

    # Unpack peak bin center
    peak_ra_bin = best_key // 10000
    peak_dec_bin = best_key % 10000
    center_ra = (peak_ra_bin + 0.5) * bin_rad
    center_dec = (peak_dec_bin + 0.5) * bin_rad - math.pi / 2

    # Refine: weighted average of all votes within 3° of center
    cos_center = math.cos(center_dec)
    center_xyz = np.array([
        cos_center * math.cos(center_ra),
        cos_center * math.sin(center_ra),
        math.sin(center_dec),
    ])

    cos_dec_v = np.cos(vote_dec)
    vote_xyz = np.column_stack([
        cos_dec_v * np.cos(vote_ra),
        cos_dec_v * np.sin(vote_ra),
        np.sin(vote_dec),
    ])

    dots = vote_xyz @ center_xyz
    radius = math.cos(math.radians(3.0))
    cluster_mask = dots > radius
    n_cluster = float(weights[cluster_mask].sum())

    if n_cluster < 1e-12:
        return float(center_ra), float(center_dec), best_weight

    cluster_w = weights[cluster_mask]
    peak_xyz = (vote_xyz[cluster_mask] * cluster_w[:, None]).sum(axis=0) / cluster_w.sum()
    norm = np.linalg.norm(peak_xyz)
    if norm > 1e-8:
        peak_xyz /= norm

    peak_dec = math.asin(np.clip(peak_xyz[2], -1, 1))
    peak_ra = math.atan2(peak_xyz[1], peak_xyz[0]) % (2 * math.pi)

    return float(peak_ra), float(peak_dec), n_cluster


def index_solve_accuracy(
    model: QuadEmbedder,
    catalog: parse.StarCatalog,
    index_path: str,
    n_scenes: int = 100,
    k_neighbors: int = 20,
    seed: int = 1000,
) -> dict:
    """End-to-end plate-solving accuracy using the FAISS index.

    For each synthetic scene with known ground-truth (RA, DEC):
    1. Project catalog stars through a random camera
    2. Extract quads and embed them
    3. Query the FAISS index for nearest neighbors
    4. Accumulate votes via grid binning, find peak cluster
    5. Measure angular error between peak and ground truth

    This measures the full pipeline: model + index + voting.
    """
    from collections import Counter

    from .build_index import load_index

    rng = np.random.default_rng(seed)
    model.eval()

    sky_index = load_index(index_path)
    print(f"  Index loaded: {sky_index.size:,} vectors")
    sky_index.ensure_fast_index()

    hip_to_idx = catalog.hip_lookup()

    angular_errors = []  # degrees
    vote_counts = []     # how many votes in the winning cluster
    n_quads_per_scene = []

    for si in range(n_scenes):
        params = camera.random_params(rng=rng, distortion=True)
        result = camera.project_scene(
            catalog, params=params, jitter_px=rng.uniform(0.5, 3.0), rng=rng,
        )
        feats, _, hip = quads.extract_features_batch(result.stars, top_n=15)

        if len(feats) < 4:
            continue

        n_quads_per_scene.append(len(feats))

        emb = _embed_batch(model, feats)
        # L2-normalize for cosine search
        norms = np.linalg.norm(emb, axis=1, keepdims=True)
        emb = emb / np.maximum(norms, 1e-8)
        emb = emb.astype(np.float32)

        scores, indices = sky_index.query(emb, k=k_neighbors)

        # --- Star-consistency filtering ---
        # For each query quad, take the top-1 match and build a
        # consensus star mapping: each query star (by index in the
        # top-15 list) should map to the same catalog HIP ID across
        # all quads that contain it.  Quads that disagree with the
        # consensus are likely false positives.
        n_q = len(feats)
        top1_idx = indices[:, 0]   # (n_q,) index entries
        top1_scores = scores[:, 0]
        top1_valid = top1_idx >= 0

        # hip has shape (n_q, 4) — query quad HIP IDs (brightest-first)
        # sky_index.hip_ids[top1_idx] — matched catalog HIP IDs
        query_hip = hip  # (n_q, 4)
        match_hip = np.zeros((n_q, 4), dtype=np.int32)
        match_hip[top1_valid] = sky_index.hip_ids[top1_idx[top1_valid]]

        # Build consensus: for each query HIP → most-voted catalog HIP
        star_votes: dict[int, Counter] = {}
        for qi in range(n_q):
            if not top1_valid[qi]:
                continue
            for si in range(4):
                qh = int(query_hip[qi, si])
                ch = int(match_hip[qi, si])
                if qh not in star_votes:
                    star_votes[qh] = Counter()
                star_votes[qh][ch] += 1

        # Consensus: most frequent catalog HIP for each query HIP
        consensus = {}
        for qh, ctr in star_votes.items():
            consensus[qh] = ctr.most_common(1)[0][0]

        # Filter: keep quads where all 4 star assignments match consensus
        consistent = np.zeros(n_q, dtype=bool)
        for qi in range(n_q):
            if not top1_valid[qi]:
                continue
            ok = True
            for si in range(4):
                qh = int(query_hip[qi, si])
                ch = int(match_hip[qi, si])
                if consensus.get(qh) != ch:
                    ok = False
                    break
            consistent[qi] = ok

        # Use ALL k neighbors for consistent quads, only for tile voting
        # Expand consistent mask to all k neighbors
        consistent_expanded = np.repeat(consistent, k_neighbors)
        flat_valid = indices.ravel() >= 0
        keep = consistent_expanded & flat_valid
        flat_idx = indices.ravel()[keep]
        flat_scores = scores.ravel()[keep]

        if len(flat_idx) < 3:
            # Fall back to unfiltered if too few consistent quads
            flat_idx = indices.ravel()[flat_valid]
            flat_scores = scores.ravel()[flat_valid]

        tile_ra = sky_index.ra[flat_idx]
        tile_dec = sky_index.dec[flat_idx]
        vote_tile_ids = sky_index.tile_id[flat_idx]

        if len(tile_ra) < 3:
            continue

        vote_weights = np.clip(flat_scores, 0.0, None).astype(np.float64)

        # Tile-ID voting for coarse localization — get top candidates.
        unique_tiles, inv = np.unique(vote_tile_ids, return_inverse=True)
        tile_scores_arr = np.bincount(inv, weights=vote_weights, minlength=len(unique_tiles))

        # Tile-boundary vote merging: for each tile, add scores from
        # neighboring tiles within ~tile_spacing (~5°) to avoid vote
        # splitting when the true pointing sits between tile centers.
        n_ut = len(unique_tiles)
        if n_ut > 1:
            # Get the center (RA, DEC) for each unique tile
            tile_center_ra = np.empty(n_ut, dtype=np.float64)
            tile_center_dec = np.empty(n_ut, dtype=np.float64)
            for ui in range(n_ut):
                mask_ui = vote_tile_ids == unique_tiles[ui]
                tile_center_ra[ui] = tile_ra[mask_ui][0]
                tile_center_dec[ui] = tile_dec[mask_ui][0]

            # Convert to unit vectors for fast angular distance
            cos_dec = np.cos(tile_center_dec)
            tile_xyz = np.column_stack([
                cos_dec * np.cos(tile_center_ra),
                cos_dec * np.sin(tile_center_ra),
                np.sin(tile_center_dec),
            ])
            # Pairwise dot products → angular distance
            dots = tile_xyz @ tile_xyz.T
            np.clip(dots, -1, 1, out=dots)
            merge_radius = math.radians(7.0)  # slightly larger than tile spacing
            neighbors = dots > math.cos(merge_radius)

            # Merged score = sum of own + neighbor scores
            merged_scores = np.array([
                tile_scores_arr[neighbors[i]].sum() for i in range(n_ut)
            ])
            tile_scores_arr = merged_scores

        n_candidates = min(15, len(unique_tiles))
        top_tile_indices = np.argsort(tile_scores_arr)[::-1][:n_candidates]
        n_cluster = tile_scores_arr[top_tile_indices[0]]

        # Collect consensus star correspondences (shared across candidates).
        star_px = {}  # query HIP → (x, y)
        for s in result.stars:
            if s.hip > 0:
                star_px[s.hip] = (s.x, s.y)

        px_list = []
        cat_ra_list = []
        cat_dec_list = []
        for qh, ch in consensus.items():
            if qh in star_px and ch in hip_to_idx:
                px_list.append(star_px[qh])
                cidx = hip_to_idx[ch]
                cat_ra_list.append(float(catalog.stars[cidx]["ra_rad"]))
                cat_dec_list.append(float(catalog.stars[cidx]["dec_rad"]))

        if len(px_list) >= 3:
            px_arr = np.array(px_list)          # (M, 2)
            c_ra = np.array(cat_ra_list)        # (M,)
            c_dec = np.array(cat_dec_list)       # (M,)
            img_cx = params.width / 2.0
            img_cy = params.height / 2.0
            A = np.column_stack([px_arr, np.ones(len(px_arr))])

            best_residual = float("inf")
            peak_xyz_raw = None

            for ti in top_tile_indices:
                tile = unique_tiles[ti]
                tmask = vote_tile_ids == tile
                ra0 = float(tile_ra[tmask][0])
                dec0 = float(tile_dec[tmask][0])
                cos_dec0 = math.cos(dec0)
                sin_dec0 = math.sin(dec0)

                # Gnomonic projection onto tangent plane at this tile center
                dra = c_ra - ra0
                cos_cd = np.cos(c_dec)
                sin_cd = np.sin(c_dec)
                cos_dra = np.cos(dra)
                D = sin_dec0 * sin_cd + cos_dec0 * cos_cd * cos_dra
                D = np.maximum(D, 1e-10)
                xi = cos_cd * np.sin(dra) / D
                eta = (sin_cd * cos_dec0 - cos_cd * sin_dec0 * cos_dra) / D

                # Fit affine: pixel (x, y, 1) → tangent plane (xi, eta)
                abc, _, _, _ = np.linalg.lstsq(A, xi, rcond=None)
                def_, _, _, _ = np.linalg.lstsq(A, eta, rcond=None)

                # Reprojection residual in tangent-plane coords
                xi_pred = A @ abc
                eta_pred = A @ def_
                residual = float(np.sqrt(
                    np.mean((xi_pred - xi) ** 2 + (eta_pred - eta) ** 2)
                ))

                if residual < best_residual:
                    best_residual = residual

                    # Map image center → tangent plane → boresight
                    xi_c = abc[0] * img_cx + abc[1] * img_cy + abc[2]
                    eta_c = def_[0] * img_cx + def_[1] * img_cy + def_[2]

                    # Inverse gnomonic: tangent plane → RA/DEC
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

                    cos_ref = math.cos(ref_dec)
                    peak_xyz_raw = np.array([
                        cos_ref * math.cos(ref_ra),
                        cos_ref * math.sin(ref_ra),
                        math.sin(ref_dec),
                    ])

            if peak_xyz_raw is None or best_residual > 1.0:
                continue
        else:
            # Fall back to top tile center if too few consensus matches
            top_tile = unique_tiles[top_tile_indices[0]]
            tmask = vote_tile_ids == top_tile
            tc_ra = float(tile_ra[tmask][0])
            tc_dec = float(tile_dec[tmask][0])
            cos_tc = math.cos(tc_dec)
            peak_xyz_raw = np.array([
                cos_tc * math.cos(tc_ra),
                cos_tc * math.sin(tc_ra),
                math.sin(tc_dec),
            ])

        vote_counts.append(n_cluster)

        # Angular error via dot product
        gt_cos_dec = math.cos(params.dec_rad)
        gt_xyz = np.array([
            gt_cos_dec * math.cos(params.ra_rad),
            gt_cos_dec * math.sin(params.ra_rad),
            math.sin(params.dec_rad),
        ])
        dot = float(np.clip(np.dot(peak_xyz_raw, gt_xyz), -1, 1))
        error_deg = math.degrees(math.acos(dot))
        angular_errors.append(error_deg)

        if (si + 1) % 25 == 0:
            print(f"    scene {si + 1}/{n_scenes}")

    errors = np.array(angular_errors)
    votes = np.array(vote_counts)
    n_quads = np.array(n_quads_per_scene)

    # Solve rate at different thresholds
    thresholds_deg = [1.0, 2.0, 5.0, 10.0, 20.0]
    solve_rates = {}
    for thr in thresholds_deg:
        solve_rates[f"<{thr}deg"] = float((errors < thr).mean()) if len(errors) > 0 else 0.0

    # Plot
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))

    ax = axes[0]
    ax.hist(errors, bins=50, color="#3498db", alpha=0.8)
    ax.set_xlabel("Angular Error (degrees)")
    ax.set_ylabel("Count")
    ax.set_title(f"Pointing Error Distribution (n={len(errors)})")
    for thr in [1, 5, 10]:
        rate = (errors < thr).mean() * 100 if len(errors) > 0 else 0
        ax.axvline(thr, color="red", linestyle="--", alpha=0.5)
        ax.text(thr + 0.5, ax.get_ylim()[1] * 0.9, f"<{thr}°: {rate:.0f}%", fontsize=8)

    ax = axes[1]
    ax.scatter(n_quads[:len(errors)], errors, s=8, alpha=0.5, color="#2ecc71")
    ax.set_xlabel("Quads per Scene")
    ax.set_ylabel("Angular Error (deg)")
    ax.set_title("Error vs Quad Count")
    ax.set_yscale("log")

    ax = axes[2]
    ax.scatter(votes[:len(errors)], errors, s=8, alpha=0.5, color="#e74c3c")
    ax.set_xlabel("Votes in Winning Cluster")
    ax.set_ylabel("Angular Error (deg)")
    ax.set_title("Error vs Vote Concentration")
    ax.set_yscale("log")

    path = os.path.join(EVAL_DIR, "index_solve_accuracy.png")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)

    results = {
        "n_scenes": len(errors),
        "median_error_deg": float(np.median(errors)) if len(errors) > 0 else float("inf"),
        "mean_error_deg": float(errors.mean()) if len(errors) > 0 else float("inf"),
        "p90_error_deg": float(np.percentile(errors, 90)) if len(errors) > 1 else float("inf"),
        "solve_rates": solve_rates,
        "median_votes": float(np.median(votes)) if len(votes) > 0 else 0,
        "median_quads": float(np.median(n_quads)) if len(n_quads) > 0 else 0,
        "index_size": sky_index.size,
    }

    print(f"  {path}")
    print(f"    Median error: {results['median_error_deg']:.2f}°")
    print(f"    Solve rates: " + " | ".join(
        f"{k}: {v*100:.1f}%" for k, v in solve_rates.items()
    ))

    return results


# ---------------------------------------------------------------------------
# Comparison utility
# ---------------------------------------------------------------------------

def compare_reports(*report_paths: str) -> str:
    """Load multiple metrics.json files and produce a comparison table.

    Returns the formatted table as a string (also prints it).
    """
    reports = []
    for p in report_paths:
        with open(p) as f:
            reports.append(json.load(f))

    if not reports:
        return "No reports to compare."

    # Header: short label for each run
    labels = []
    for r in reports:
        meta = r.get("metadata", {})
        ts = meta.get("timestamp", "?")[:10]
        ckpt = os.path.basename(meta.get("checkpoint", "?"))
        git = meta.get("git_hash", "?")[:7]
        labels.append(f"{ts} {ckpt} ({git})")

    # Collect all scalar metrics to compare
    key_metrics = [
        ("distance.separation",      lambda r: r.get("distance", {}).get("separation")),
        ("distance.eer",             lambda r: r.get("distance", {}).get("eer")),
        ("distance.pos_mean",        lambda r: r.get("distance", {}).get("pos_mean")),
        ("distance.neg_mean",        lambda r: r.get("distance", {}).get("neg_mean")),
        ("retrieval.R@1",            lambda r: r.get("retrieval", {}).get("recall", {}).get("R@1")),
        ("retrieval.R@5",            lambda r: r.get("retrieval", {}).get("recall", {}).get("R@5")),
        ("retrieval.R@10",           lambda r: r.get("retrieval", {}).get("recall", {}).get("R@10")),
        ("retrieval.mrr",            lambda r: r.get("retrieval", {}).get("mrr")),
        ("reflection.reflect_mean",  lambda r: r.get("reflection", {}).get("reflect_mean")),
        ("hard_neg.pos_adj_gap",     lambda r: r.get("hard_negatives", {}).get("pos_adj_gap")),
    ]

    # Add distortion levels
    for level in ["none", "mild", "moderate", "heavy", "extreme"]:
        key_metrics.append((
            f"distortion.{level}",
            lambda r, l=level: r.get("distortion", {}).get(l, {}).get("mean"),
        ))

    # Add FOV bands
    for band in ["5-15°", "15-35°", "35-60°", "60-90°"]:
        key_metrics.append((
            f"fov.{band}.sep",
            lambda r, b=band: r.get("per_fov", {}).get(b, {}).get("separation"),
        ))

    # Add index solve rates if present
    for thr in ["<1.0deg", "<5.0deg", "<10.0deg"]:
        key_metrics.append((
            f"solve.{thr}",
            lambda r, t=thr: r.get("index_solve", {}).get("solve_rates", {}).get(t),
        ))
    key_metrics.append((
        "solve.median_err",
        lambda r: r.get("index_solve", {}).get("median_error_deg"),
    ))

    # Build table
    col_width = max(len(l) for l in labels) + 2
    name_width = max(len(k) for k, _ in key_metrics) + 2
    header = f"{'Metric':<{name_width}}" + "".join(f"{l:>{col_width}}" for l in labels)

    lines = [header, "-" * len(header)]

    for name, extractor in key_metrics:
        values = [extractor(r) for r in reports]
        if all(v is None for v in values):
            continue
        row = f"{name:<{name_width}}"
        for v in values:
            if v is None:
                row += f"{'—':>{col_width}}"
            elif isinstance(v, float):
                if abs(v) < 0.001 or abs(v) >= 1000:
                    row += f"{v:>{col_width}.4e}"
                else:
                    row += f"{v:>{col_width}.4f}"
            else:
                row += f"{str(v):>{col_width}}"
        lines.append(row)

    # Delta column if exactly 2 reports
    if len(reports) == 2:
        lines.append("")
        lines.append("Deltas (run2 - run1):")
        for name, extractor in key_metrics:
            v1 = extractor(reports[0])
            v2 = extractor(reports[1])
            if v1 is None or v2 is None:
                continue
            if not isinstance(v1, (int, float)) or not isinstance(v2, (int, float)):
                continue
            delta = v2 - v1
            sign = "+" if delta >= 0 else ""
            lines.append(f"  {name:<{name_width}} {sign}{delta:.4f}")

    table = "\n".join(lines)
    print(table)
    return table


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def run_all(
    catalog: parse.StarCatalog,
    model: QuadEmbedder,
    checkpoint: str | None = None,
    index_path: str | None = None,
) -> dict:
    """Run the full evaluation suite and save metrics.json.

    Returns a dict containing all numeric metrics plus metadata.
    """
    os.makedirs(EVAL_DIR, exist_ok=True)
    report: dict = {}

    report["metadata"] = _collect_metadata(checkpoint, model, index_path)

    print("\n1. Scene pair visualizations...")
    scene_pair_images(model, catalog, n_scenes=6)

    print("\n2. Distance histogram...")
    report["distance"] = distance_histogram(model, catalog, n_scenes=100)

    print("\n3. Retrieval accuracy...")
    report["retrieval"] = retrieval_accuracy(model, catalog, n_scenes=100)

    print("\n4. Failure gallery...")
    failure_gallery(model, catalog, n_scenes=100)

    print("\n5. Embedding PCA...")
    embedding_pca(model, catalog, n_scenes=30)

    print("\n6. Per-FOV-band analysis...")
    report["per_fov"] = per_fov_analysis(model, catalog)

    print("\n7. Distortion stress test...")
    report["distortion"] = distortion_stress_test(model, catalog)

    print("\n8. Reflection invariance...")
    report["reflection"] = reflection_invariance(model, catalog)

    print("\n9. Hard negative discrimination...")
    report["hard_negatives"] = hard_negative_discrimination(model, catalog)

    if index_path:
        print("\n10. Index-based solve accuracy...")
        report["index_solve"] = index_solve_accuracy(
            model, catalog, index_path, n_scenes=200,
        )

    # Save metrics.json
    metrics_path = os.path.join(EVAL_DIR, "metrics.json")
    with open(metrics_path, "w") as f:
        json.dump(report, f, indent=2, default=str)
    print(f"\nMetrics saved to {metrics_path}")

    # Summary table
    print(f"\n{'='*60}")
    print("SUMMARY")
    print(f"{'='*60}")
    dist = report["distance"]
    print(f"  Separation: {dist['separation']:.2f}  |  EER: {dist['eer']:.4f} @ threshold {dist['eer_threshold']:.3f}")
    print(f"  Positive dist: {dist['pos_mean']:.4f} ± {dist['pos_std']:.4f}  (p90={dist['pos_p90']:.4f})")
    print(f"  Negative dist: {dist['neg_mean']:.4f} ± {dist['neg_std']:.4f}")

    ret = report["retrieval"]
    recall_str = " | ".join(f"{k}={v*100:.1f}%" for k, v in ret["recall"].items())
    print(f"  Retrieval: {recall_str}  MRR={ret['mrr']:.3f}")

    for band, br in report["per_fov"].items():
        print(f"  FOV {band}: sep={br['separation']:.2f}  pos={br['pos_mean']:.4f}")
    print(f"  Distortion robustness:")
    for level, dr in report["distortion"].items():
        print(f"    {level:10s}: {dr['mean']:.4f} ± {dr['std']:.4f}  (p90={dr['p90']:.4f})")
    refl = report["reflection"]
    print(f"  Reflection: {refl['reflect_mean']:.4f} (vs normal pos={refl['normal_mean']:.4f})")
    hn = report["hard_negatives"]
    print(f"  Hard negatives: pos={hn['pos_mean']:.4f} adj={hn['adjacent_mean']:.4f} far={hn['distant_mean']:.4f}")

    if "index_solve" in report:
        idx = report["index_solve"]
        print(f"  Index solve (n={idx['n_scenes']}, index={idx['index_size']:,} vectors):")
        print(f"    Median error: {idx['median_error_deg']:.2f}°  |  p90: {idx['p90_error_deg']:.2f}°")
        rates = idx["solve_rates"]
        print(f"    Solve rates: " + " | ".join(f"{k}: {v*100:.1f}%" for k, v in rates.items()))

    print(f"\nAll outputs in {EVAL_DIR}/")

    return report


if __name__ == "__main__":
    print("Loading catalog...")
    catalog = parse.load()
    print(f"  {catalog.count:,} stars")

    checkpoint = sys.argv[1] if len(sys.argv) > 1 else None
    model = _load_or_train(catalog, checkpoint)

    run_all(catalog, model, checkpoint=checkpoint)
