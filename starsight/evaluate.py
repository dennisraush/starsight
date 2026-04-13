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

Run:
    python -m starsight evaluate [model_checkpoint.pt]

If no checkpoint is given, trains a small model on the fly.
Outputs to eval_out/ directory.
"""

from __future__ import annotations

import math
import os
import sys
import time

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

    return {"pos": pos, "neg": neg, "separation": separation}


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

    fig, ax = plt.subplots(figsize=(6, 3.5))
    ax.bar([str(k) for k in ks], [recall[k] * 100 for k in ks], color="#3498db")
    ax.set_xlabel("k")
    ax.set_ylabel("Recall@k (%)")
    ax.set_title(f"Retrieval Accuracy (n={total} queries)")
    ax.set_ylim(0, 105)
    for i, k in enumerate(ks):
        ax.text(i, recall[k] * 100 + 1.5, f"{recall[k]*100:.1f}%", ha="center", fontsize=9)

    path = os.path.join(EVAL_DIR, "recall_at_k.png")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"  {path}: " + " | ".join(f"R@{k}={recall[k]*100:.1f}%" for k in ks))

    return {"total_queries": total, "recall": recall}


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
# Main
# ---------------------------------------------------------------------------

def run_all(catalog: parse.StarCatalog, model: QuadEmbedder) -> None:
    os.makedirs(EVAL_DIR, exist_ok=True)

    print("\n1. Scene pair visualizations...")
    scene_pair_images(model, catalog, n_scenes=6)

    print("\n2. Distance histogram...")
    stats = distance_histogram(model, catalog, n_scenes=100)

    print("\n3. Retrieval accuracy...")
    retrieval_accuracy(model, catalog, n_scenes=100)

    print("\n4. Failure gallery...")
    failure_gallery(model, catalog, n_scenes=100)

    print("\n5. Embedding PCA...")
    embedding_pca(model, catalog, n_scenes=30)

    print("\n6. Per-FOV-band analysis...")
    fov_results = per_fov_analysis(model, catalog)

    print("\n7. Distortion stress test...")
    dist_results = distortion_stress_test(model, catalog)

    print("\n8. Reflection invariance...")
    refl_results = reflection_invariance(model, catalog)

    print("\n9. Hard negative discrimination...")
    hn_results = hard_negative_discrimination(model, catalog)

    # Summary table
    print(f"\n{'='*60}")
    print("SUMMARY")
    print(f"{'='*60}")
    print(f"  Separation score: {stats['separation']:.2f}")
    for band, br in fov_results.items():
        print(f"  FOV {band}: separation={br['separation']:.2f}")
    print(f"  Distortion robustness:")
    for level, dr in dist_results.items():
        print(f"    {level:10s}: pos_dist={dr['mean']:.4f} ± {dr['std']:.4f}")
    print(f"  Reflection: dist={refl_results['reflect_mean']:.4f} "
          f"(vs normal pos={refl_results['normal_mean']:.4f})")
    print(f"  Hard negatives: pos={hn_results['pos_mean']:.4f} "
          f"adj={hn_results['adjacent_mean']:.4f} "
          f"far={hn_results['distant_mean']:.4f}")

    print(f"\nAll outputs in {EVAL_DIR}/")


if __name__ == "__main__":
    print("Loading catalog...")
    catalog = parse.load()
    print(f"  {catalog.count:,} stars")

    checkpoint = sys.argv[1] if len(sys.argv) > 1 else None
    model = _load_or_train(catalog, checkpoint)

    run_all(catalog, model)
