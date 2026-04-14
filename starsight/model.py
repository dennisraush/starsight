"""Quad embedding MLP and metric learning training for starsight.

Architecture: 24-dim input → MLP (128 → 128 → 64) → 32-dim L2-normalized embedding
Loss: NT-Xent (SimCLR-style) — treats each pair of augmented views of the
      same quad as a positive pair, all other quads in the batch as negatives.

The dataset generates training pairs on-the-fly:
  1. Sample a random camera pointing
  2. Project catalog stars, extract quads
  3. Sample a SECOND camera with different roll/jitter/distortion for the same sky
  4. Extract quads from the second view
  5. Match quads by HIP ID set → positive pairs
  6. Different quads (same or different sky) → negatives (handled by NT-Xent)
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader

from . import parse, camera, quads


# ---------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------

class QuadEmbedder(nn.Module):
    """Small MLP that maps a 24-dim quad feature vector to a 32-dim embedding.

    During training, applies input noise (Gaussian + dropout) for regularization.
    This teaches the model to be robust to centroid jitter and photometry errors.
    At eval/inference time, noise is disabled automatically.
    """

    def __init__(
        self,
        input_dim: int = 24,
        embed_dim: int = 32,
        hidden: int = 128,
        input_dropout: float = 0.1,
        input_noise_std: float = 0.05,
    ):
        super().__init__()
        self.input_dropout = nn.Dropout(p=input_dropout)
        self.input_noise_std = input_noise_std
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden),
            nn.BatchNorm1d(hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden),
            nn.BatchNorm1d(hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden // 2),
            nn.BatchNorm1d(hidden // 2),
            nn.ReLU(),
            nn.Linear(hidden // 2, embed_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass. Returns L2-normalized embeddings."""
        if self.training:
            # Gaussian noise on input features
            if self.input_noise_std > 0:
                x = x + torch.randn_like(x) * self.input_noise_std
            # Dropout on input features
            x = self.input_dropout(x)
        return F.normalize(self.net(x), dim=-1)


# ---------------------------------------------------------------------------
# Loss
# ---------------------------------------------------------------------------

def nt_xent_loss(
    z_a: torch.Tensor,
    z_b: torch.Tensor,
    temperature: float = 0.07,
    hard_negative_fraction: float = 0.0,
) -> torch.Tensor:
    """NT-Xent (Normalized Temperature-scaled Cross Entropy) loss.

    z_a, z_b: (N, D) L2-normalized embeddings.
    z_a[i] and z_b[i] are a positive pair (same quad, different augmentation).
    All other pairs are negatives.

    The loss symmetrically scores both (a→b) and (b→a) directions.

    When hard_negative_fraction > 0, uses hard negative mining: upweights
    the most confusable negatives (highest similarity) by masking out the
    easiest fraction of negatives. This forces the model to learn finer
    geometric distinctions once trivial negatives are solved.
    """
    N = z_a.size(0)
    if N == 0:
        return torch.tensor(0.0, device=z_a.device, requires_grad=True)

    # Concatenate: [z_a; z_b] gives 2N embeddings
    z = torch.cat([z_a, z_b], dim=0)  # (2N, D)

    # Full 2N x 2N similarity matrix
    sim = z @ z.T / temperature  # (2N, 2N)

    # Mask out self-similarity (diagonal)
    self_mask = torch.eye(2 * N, dtype=torch.bool, device=z.device)
    sim = sim.masked_fill(self_mask, -1e9)

    # Hard negative mining: suppress the easiest negatives so the loss
    # focuses on the hardest (most confusable) ones.
    if hard_negative_fraction > 0 and N > 4:
        # Build positive-pair mask: (i, N+i) and (N+i, i) are positive pairs
        pos_mask = torch.zeros(2 * N, 2 * N, dtype=torch.bool, device=z.device)
        idx = torch.arange(N, device=z.device)
        pos_mask[idx, idx + N] = True
        pos_mask[idx + N, idx] = True

        # For each row, among negatives (not self, not positive), find the
        # threshold to keep only the hardest fraction
        neg_mask = ~self_mask & ~pos_mask  # (2N, 2N) True where negative
        neg_sims = sim.detach().clone()
        neg_sims[~neg_mask] = -1e9  # ignore non-negatives

        # Number of negatives to keep per row (the hardest ones)
        n_neg = int(neg_mask[0].sum().item())
        n_keep = max(2, int(n_neg * (1 - hard_negative_fraction)))

        # Get the threshold: kth largest negative similarity per row
        # We want to suppress negatives BELOW this threshold
        topk_vals, _ = neg_sims.topk(n_keep, dim=1)
        threshold = topk_vals[:, -1:]  # (2N, 1) — the cutoff value

        # Suppress easy negatives (below threshold) by setting to -1e9
        easy = neg_mask & (sim < threshold)
        sim = sim.masked_fill(easy, -1e9)

    # For each anchor z_a[i] (row i), the positive is z_b[i] (row N+i)
    # For each anchor z_b[i] (row N+i), the positive is z_a[i] (row i)
    labels = torch.cat([
        torch.arange(N, 2 * N, device=z.device),
        torch.arange(0, N, device=z.device),
    ])

    return F.cross_entropy(sim, labels)


# ---------------------------------------------------------------------------
# Scene pair generation (standalone function for multiprocessing)
# ---------------------------------------------------------------------------

def _apply_magnitude_noise(
    stars: list[camera.ProjectedStar],
    mag_sigma: float,
    rng: np.random.Generator,
) -> list[camera.ProjectedStar]:
    """Add Gaussian noise to star magnitudes to simulate photometry errors."""
    if mag_sigma <= 0:
        return stars
    noisy = []
    for s in stars:
        noisy.append(camera.ProjectedStar(
            x=s.x, y=s.y,
            mag=s.mag + rng.normal(0, mag_sigma),
            hyg_id=s.hyg_id, hip=s.hip,
        ))
    return noisy


def _reflect_features(feats: np.ndarray) -> np.ndarray:
    """Reflect quad features: negate y-coordinates in canonical frame.

    This mirrors the quad across the x-axis. The canonicalization puts the
    brightest star on +x, so reflection flips y-coords of all 4 stars and
    reverses the sign of certain pairwise distances.

    Feature layout: [0:8] = 4×(x,y), [8:12] = mags, [12:18] = pw_dist, [18:24] = pw_mag_diff
    Only the y-coordinates (indices 1,3,5,7) need negation.
    """
    reflected = feats.copy()
    reflected[1] = -reflected[1]  # star 0 y
    reflected[3] = -reflected[3]  # star 1 y
    reflected[5] = -reflected[5]  # star 2 y
    reflected[7] = -reflected[7]  # star 3 y
    return reflected


def _generate_scene_pairs(
    catalog: parse.StarCatalog,
    top_n: int,
    fov_range: tuple[float, float],
    rng: np.random.Generator,
    mag_noise: float = 0.3,
    max_jitter_px: float = 5.0,
    distortion_scale: float = 1.0,
    reflect_prob: float = 0.3,
    perm_aug_prob: float = 0.5,
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Generate matched quad feature pairs from two views of the same sky.

    Uses project_scene() (no rendering) and extract_features_batch()
    (vectorized) for speed. Matches quads by sorted HIP-ID tuple across
    views, so every returned pair is a genuine positive.

    Augmentation improvements over baseline:
    - Full roll range (0°–360°) for View B
    - Stronger distortion (scaled by distortion_scale)
    - Larger positional jitter (up to max_jitter_px)
    - Magnitude noise (±mag_noise) to simulate photometry errors
    - Reflection augmentation (reflect_prob chance of mirroring View B)
    """
    params_a = camera.random_params(rng=rng, fov_range=fov_range, distortion=True)
    result_a = camera.project_scene(catalog, params=params_a, jitter_px=1.0, rng=rng)

    # Apply magnitude noise to View A
    stars_a = _apply_magnitude_noise(result_a.stars, mag_noise * 0.5, rng)

    feats_a, _, hips_a = quads.extract_features_batch(
        stars_a, top_n=top_n,
    )
    if len(feats_a) < 2:
        return []

    # View B: same pointing, fully random roll, wider augmentation
    roll_b = rng.uniform(0, 2 * math.pi)  # full roll range
    fov_scale = rng.uniform(0.8, 1.2)

    # Stronger distortion — scale with FOV for realism (wide FOV = more distortion)
    fov_strength = params_a.fov_deg / 90.0
    k1_sigma = 0.08 * fov_strength * distortion_scale
    k2_sigma = 0.015 * fov_strength * distortion_scale

    params_b = camera.CameraParams(
        ra_rad=params_a.ra_rad,
        dec_rad=params_a.dec_rad,
        roll_rad=roll_b,
        fov_deg=params_a.fov_deg * fov_scale,
        width=params_a.width,
        height=params_a.height,
        k1=rng.normal(0, k1_sigma),
        k2=rng.normal(0, k2_sigma),
    )
    jitter_b = rng.uniform(0.5, max_jitter_px)
    result_b = camera.project_scene(
        catalog, params=params_b, mag_limit=result_a.mag_limit,
        jitter_px=jitter_b, rng=rng,
    )

    # Apply magnitude noise to View B
    stars_b = _apply_magnitude_noise(result_b.stars, mag_noise, rng)

    # Randomly apply permutation augmentation to View B so the model learns
    # ordering invariance (important for saturated stars whose detected mag
    # order is unreliable).
    use_perm_aug = rng.random() < perm_aug_prob
    feats_b, _, hips_b = quads.extract_features_batch(
        stars_b, top_n=top_n, rng=rng, random_perm=use_perm_aug,
    )
    if len(feats_b) < 2:
        return []

    # Match by sorted HIP-ID tuple (skip quads with missing HIP IDs)
    b_lut: dict[tuple, int] = {}
    for i in range(len(hips_b)):
        row = hips_b[i]
        if np.any(row < 0):
            continue
        key = tuple(sorted(row.tolist()))
        b_lut[key] = i

    # Decide if this scene uses reflection augmentation
    do_reflect = rng.random() < reflect_prob

    pairs = []
    for i in range(len(hips_a)):
        row = hips_a[i]
        if np.any(row < 0):
            continue
        key = tuple(sorted(row.tolist()))
        if key in b_lut:
            feat_b = feats_b[b_lut[key]]
            if do_reflect:
                feat_b = _reflect_features(feat_b)
            pairs.append((feats_a[i], feat_b))

    return pairs


# ---------------------------------------------------------------------------
# Dataset
# ---------------------------------------------------------------------------

class QuadPairDataset(Dataset):
    """Pre-generated pairs of quad feature vectors from synthetic star fields.

    Each item is a pair (features_a, features_b) from the SAME quad observed
    through two different cameras. The DataLoader batches these into
    (batch_a, batch_b) tensors suitable for NT-Xent.

    Optimizations over the naive approach:
    - Uses project_scene() instead of generate() (skips rendering — 10x faster)
    - Uses extract_features_batch() (vectorized NumPy — ~3x faster)
    - Enumerates ALL quads from shared stars (no subsampling quads — ~50x more
      pairs per scene)
    - Uses multiprocessing for scene generation
    """

    def __init__(
        self,
        catalog: parse.StarCatalog,
        pairs_per_epoch: int = 10000,
        top_n: int = 15,
        fov_range: tuple[float, float] = (15.0, 90.0),
        seed: int | None = None,
        n_workers: int = 0,
        mag_noise: float = 0.3,
        max_jitter_px: float = 5.0,
        distortion_scale: float = 1.5,
        reflect_prob: float = 0.3,
    ):
        self.catalog = catalog
        self.pairs_per_epoch = pairs_per_epoch
        self.top_n = top_n
        self.fov_range = fov_range
        self.seed = seed
        self.mag_noise = mag_noise
        self.max_jitter_px = max_jitter_px
        self.distortion_scale = distortion_scale
        self.reflect_prob = reflect_prob
        self._prebuild(seed, n_workers)

    def _prebuild(self, seed: int | None, n_workers: int) -> None:
        """Pre-generate all pairs for this epoch."""
        rng = np.random.default_rng(seed)

        if n_workers > 0:
            self._prebuild_parallel(rng, n_workers)
        else:
            self._prebuild_serial(rng)

    def _prebuild_serial(self, rng: np.random.Generator) -> None:
        pairs: list[tuple[np.ndarray, np.ndarray]] = []
        scenes = 0
        max_scenes = self.pairs_per_epoch * 5  # safety valve

        while len(pairs) < self.pairs_per_epoch and scenes < max_scenes:
            scenes += 1
            scene_pairs = _generate_scene_pairs(
                self.catalog, self.top_n, self.fov_range, rng,
                mag_noise=self.mag_noise,
                max_jitter_px=self.max_jitter_px,
                distortion_scale=self.distortion_scale,
                reflect_prob=self.reflect_prob,
            )
            pairs.extend(scene_pairs)

        # Trim to target size and shuffle
        if len(pairs) > self.pairs_per_epoch:
            indices = rng.choice(len(pairs), size=self.pairs_per_epoch, replace=False)
            pairs = [pairs[i] for i in indices]

        self.pairs = pairs

    def _prebuild_parallel(self, rng: np.random.Generator, n_workers: int) -> None:
        from concurrent.futures import ProcessPoolExecutor, as_completed

        # Spawn child RNGs for each worker batch
        batch_size = max(1, self.pairs_per_epoch // 50)
        n_batches = 0
        pairs: list[tuple[np.ndarray, np.ndarray]] = []
        max_batches = self.pairs_per_epoch * 5

        aug_kwargs = dict(
            mag_noise=self.mag_noise,
            max_jitter_px=self.max_jitter_px,
            distortion_scale=self.distortion_scale,
            reflect_prob=self.reflect_prob,
        )

        with ProcessPoolExecutor(max_workers=n_workers) as pool:
            # Submit initial wave
            futures = {}
            for _ in range(min(n_workers * 2, max_batches)):
                child_seed = int(rng.integers(0, 2**31))
                f = pool.submit(
                    _worker_generate_pairs,
                    self.catalog, self.top_n, self.fov_range,
                    child_seed, batch_size, aug_kwargs,
                )
                futures[f] = True
                n_batches += 1

            for f in as_completed(futures):
                batch_pairs = f.result()
                pairs.extend(batch_pairs)

                if len(pairs) >= self.pairs_per_epoch:
                    break

                # Submit more work if needed
                if len(pairs) < self.pairs_per_epoch and n_batches < max_batches:
                    child_seed = int(rng.integers(0, 2**31))
                    new_f = pool.submit(
                        _worker_generate_pairs,
                        self.catalog, self.top_n, self.fov_range,
                        child_seed, batch_size, aug_kwargs,
                    )
                    futures[new_f] = True
                    n_batches += 1

        if len(pairs) > self.pairs_per_epoch:
            indices = rng.choice(len(pairs), size=self.pairs_per_epoch, replace=False)
            pairs = [pairs[i] for i in indices]

        self.pairs = pairs

    def __len__(self) -> int:
        return len(self.pairs)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        fa, fb = self.pairs[idx]
        return torch.from_numpy(fa), torch.from_numpy(fb)


def _worker_generate_pairs(
    catalog: parse.StarCatalog,
    top_n: int,
    fov_range: tuple[float, float],
    seed: int,
    n_scenes: int,
    aug_kwargs: dict | None = None,
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Worker function for parallel pair generation."""
    rng = np.random.default_rng(seed)
    aug_kwargs = aug_kwargs or {}
    all_pairs = []
    for _ in range(n_scenes):
        all_pairs.extend(
            _generate_scene_pairs(catalog, top_n, fov_range, rng, **aug_kwargs)
        )
    return all_pairs


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------

@dataclass
class TrainConfig:
    pairs_per_epoch: int = 50000
    batch_size: int = 2048
    epochs: int = 30
    lr: float = 1e-3
    # Temperature annealing: start at temp_start, linearly anneal to temp_end
    # over the full training run. Higher temp early = coarse structure,
    # lower temp late = sharp decision boundaries on hard cases.
    temperature: float = 0.07           # used only if temp_start is None
    temp_start: float | None = 0.15     # starting temperature (None = fixed)
    temp_end: float | None = 0.04       # ending temperature
    # Hard negative mining: fraction of easiest negatives to suppress.
    # 0.0 = standard NT-Xent, 0.5 = keep only hardest 50% of negatives.
    # Ramps from 0 to this value over training to avoid early instability.
    hard_negative_fraction: float = 0.5
    top_n: int = 15
    fov_range: tuple[float, float] = (15.0, 90.0)
    embed_dim: int = 32
    hidden_dim: int = 128
    # Input noise/dropout for regularization
    input_dropout: float = 0.1
    input_noise_std: float = 0.05
    # Augmentation params
    mag_noise: float = 0.3              # magnitude noise std (±0.3 mag)
    max_jitter_px: float = 5.0          # max positional jitter in View B
    distortion_scale: float = 1.5       # multiplier on distortion strength
    reflect_prob: float = 0.3           # probability of reflection augmentation
    seed: int = 0
    device: str = "auto"
    n_workers: int = 0


def _get_temperature(config: TrainConfig, epoch: int) -> float:
    """Compute temperature for this epoch with optional annealing."""
    if config.temp_start is not None and config.temp_end is not None:
        progress = epoch / max(config.epochs - 1, 1)
        return config.temp_start + (config.temp_end - config.temp_start) * progress
    return config.temperature


def _get_hard_neg_fraction(config: TrainConfig, epoch: int) -> float:
    """Ramp hard negative fraction from 0 to target over training.

    Starts at 0 for the first ~20% of training to let the model build
    coarse structure, then linearly ramps to the configured fraction.
    """
    if config.hard_negative_fraction <= 0:
        return 0.0
    warmup_end = 0.2  # start ramping after 20% of training
    progress = epoch / max(config.epochs - 1, 1)
    if progress < warmup_end:
        return 0.0
    ramp = (progress - warmup_end) / (1.0 - warmup_end)
    return config.hard_negative_fraction * ramp


def train(catalog: parse.StarCatalog, config: TrainConfig | None = None) -> QuadEmbedder:
    """Train the quad embedding model.

    Returns the trained model.
    """
    config = config or TrainConfig()

    if config.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(config.device)
    print(f"Device: {device}")

    model = QuadEmbedder(
        input_dim=24, embed_dim=config.embed_dim, hidden=config.hidden_dim,
        input_dropout=config.input_dropout,
        input_noise_std=config.input_noise_std,
    ).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=config.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=config.epochs)

    param_count = sum(p.numel() for p in model.parameters())
    print(f"Model parameters: {param_count:,}")
    if config.temp_start is not None:
        print(f"Temperature annealing: {config.temp_start:.3f} → {config.temp_end:.3f}")
    if config.hard_negative_fraction > 0:
        print(f"Hard negative mining: ramp to {config.hard_negative_fraction:.0%} suppression")

    for epoch in range(config.epochs):
        t0 = time.time()

        temp = _get_temperature(config, epoch)
        hn_frac = _get_hard_neg_fraction(config, epoch)

        # Rebuild dataset each epoch with a new seed for fresh pairs
        dataset = QuadPairDataset(
            catalog,
            pairs_per_epoch=config.pairs_per_epoch,
            top_n=config.top_n,
            fov_range=config.fov_range,
            seed=config.seed + epoch,
            n_workers=config.n_workers,
            mag_noise=config.mag_noise,
            max_jitter_px=config.max_jitter_px,
            distortion_scale=config.distortion_scale,
            reflect_prob=config.reflect_prob,
        )
        loader = DataLoader(
            dataset, batch_size=config.batch_size, shuffle=True,
            num_workers=0, pin_memory=(device.type == "cuda"),
        )

        data_time = time.time() - t0
        model.train()
        epoch_loss = 0.0
        n_batches = 0

        for batch_a, batch_b in loader:
            batch_a = batch_a.to(device)
            batch_b = batch_b.to(device)

            z_a = model(batch_a)
            z_b = model(batch_b)

            loss = nt_xent_loss(
                z_a, z_b,
                temperature=temp,
                hard_negative_fraction=hn_frac,
            )

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            epoch_loss += loss.item()
            n_batches += 1

        scheduler.step()
        avg_loss = epoch_loss / max(n_batches, 1)
        elapsed = time.time() - t0

        print(
            f"  Epoch {epoch + 1:3d}/{config.epochs} | "
            f"loss={avg_loss:.4f} | "
            f"pairs={len(dataset):,} | "
            f"τ={temp:.3f} hn={hn_frac:.2f} | "
            f"data={data_time:.1f}s train={elapsed - data_time:.1f}s | "
            f"lr={scheduler.get_last_lr()[0]:.2e}"
        )

    return model


# ---------------------------------------------------------------------------
# Debug: embedding quality check
# ---------------------------------------------------------------------------

@torch.no_grad()
def evaluate_embedding(
    model: QuadEmbedder,
    catalog: parse.StarCatalog,
    n_scenes: int = 50,
    top_n: int = 15,
    seed: int = 9999,
) -> dict:
    """Evaluate embedding quality by measuring positive vs negative distances.

    Generates pairs of views of the same sky region, embeds matched quads,
    and compares distances to random (negative) pairs.

    Returns dict with stats: pos_mean, pos_std, neg_mean, neg_std, separation.
    """
    device = next(model.parameters()).device
    model.eval()
    rng = np.random.default_rng(seed)

    pos_dists = []
    all_embeddings = []

    for _ in range(n_scenes):
        params_a = camera.random_params(rng=rng, distortion=True)
        result_a = camera.generate(catalog, params=params_a, jitter_px=1.0, rng=rng)
        quads_a = quads.extract_quads(result_a.stars, top_n=top_n, max_quads=50, rng=rng)

        roll_offset = rng.uniform(math.radians(30), math.radians(330))
        params_b = camera.CameraParams(
            ra_rad=params_a.ra_rad, dec_rad=params_a.dec_rad,
            roll_rad=params_a.roll_rad + roll_offset,
            fov_deg=params_a.fov_deg * rng.uniform(0.9, 1.1),
            width=params_a.width, height=params_a.height,
            k1=rng.normal(0, 0.03), k2=rng.normal(0, 0.005),
        )
        result_b = camera.generate(
            catalog, params=params_b, mag_limit=result_a.mag_limit,
            jitter_px=rng.uniform(0.5, 3.0), rng=rng,
        )
        quads_b = quads.extract_quads(result_b.stars, top_n=top_n, max_quads=50, rng=rng)

        b_by_ids = {}
        for q in quads_b:
            key = frozenset(q.hip_ids)
            if -1 not in q.hip_ids:
                b_by_ids[key] = q

        for qa in quads_a:
            key = frozenset(qa.hip_ids)
            if -1 in qa.hip_ids:
                continue

            feat_a = torch.from_numpy(qa.features).unsqueeze(0).to(device)
            emb_a = model(feat_a).squeeze(0)
            all_embeddings.append(emb_a)

            if key in b_by_ids:
                feat_b = torch.from_numpy(b_by_ids[key].features).unsqueeze(0).to(device)
                emb_b = model(feat_b).squeeze(0)
                pos_dists.append(torch.dist(emb_a, emb_b).item())

    # Compute negative distances from random pairs of all collected embeddings
    neg_dists = []
    if len(all_embeddings) > 1:
        all_emb = torch.stack(all_embeddings)
        n = min(len(all_emb), 500)
        idx = torch.randperm(len(all_emb))[:n]
        sample = all_emb[idx]
        # Pairwise distances of random embeddings
        dists = torch.cdist(sample, sample)
        # Upper triangle only (exclude diagonal)
        triu = dists[torch.triu(torch.ones(n, n, dtype=torch.bool), diagonal=1)]
        neg_dists = triu.cpu().numpy().tolist()

    pos = np.array(pos_dists) if pos_dists else np.array([0.0])
    neg = np.array(neg_dists) if neg_dists else np.array([1.0])

    results = {
        "pos_mean": float(pos.mean()),
        "pos_std": float(pos.std()),
        "neg_mean": float(neg.mean()),
        "neg_std": float(neg.std()),
        "n_positive_pairs": len(pos_dists),
        "n_negative_pairs": len(neg_dists),
        "separation": float((neg.mean() - pos.mean()) / (pos.std() + neg.std() + 1e-8)),
    }
    return results


if __name__ == "__main__":
    import sys

    print("Loading catalog...")
    catalog = parse.load()
    print(f"  {catalog.count:,} stars")

    # Small debug training run (reduced from full defaults for quick iteration)
    config = TrainConfig(
        pairs_per_epoch=10000,
        batch_size=512,
        epochs=10,
        seed=42,
    )
    if len(sys.argv) > 1:
        config.epochs = int(sys.argv[1])

    print(f"\nTraining ({config.epochs} epochs, {config.pairs_per_epoch} pairs/epoch)...")
    model = train(catalog, config)

    # Save checkpoint
    ckpt_path = "quad_embedder.pt"
    torch.save(model.state_dict(), ckpt_path)
    print(f"\nSaved checkpoint to {ckpt_path}")

    print("\nEvaluating embedding quality...")
    stats = evaluate_embedding(model, catalog, n_scenes=30)
    print(f"  Positive pairs: {stats['n_positive_pairs']}")
    print(f"    distance: {stats['pos_mean']:.4f} +/- {stats['pos_std']:.4f}")
    print(f"  Negative pairs: {stats['n_negative_pairs']}")
    print(f"    distance: {stats['neg_mean']:.4f} +/- {stats['neg_std']:.4f}")
    print(f"  Separation score: {stats['separation']:.2f}")
    print(f"    (higher = better; >2 is good, >4 is excellent)")
    print(f"\nTo run full eval:  python -m starsight evaluate {ckpt_path}")
