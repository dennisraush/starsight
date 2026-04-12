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
    """Small MLP that maps a 24-dim quad feature vector to a 32-dim embedding."""

    def __init__(self, input_dim: int = 24, embed_dim: int = 32, hidden: int = 128):
        super().__init__()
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
        return F.normalize(self.net(x), dim=-1)


# ---------------------------------------------------------------------------
# Loss
# ---------------------------------------------------------------------------

def nt_xent_loss(
    z_a: torch.Tensor,
    z_b: torch.Tensor,
    temperature: float = 0.07,
) -> torch.Tensor:
    """NT-Xent (Normalized Temperature-scaled Cross Entropy) loss.

    z_a, z_b: (N, D) L2-normalized embeddings.
    z_a[i] and z_b[i] are a positive pair (same quad, different augmentation).
    All other pairs are negatives.

    The loss symmetrically scores both (a→b) and (b→a) directions.
    """
    N = z_a.size(0)
    if N == 0:
        return torch.tensor(0.0, device=z_a.device, requires_grad=True)

    # Concatenate: [z_a; z_b] gives 2N embeddings
    z = torch.cat([z_a, z_b], dim=0)  # (2N, D)

    # Full 2N x 2N similarity matrix
    sim = z @ z.T / temperature  # (2N, 2N)

    # Mask out self-similarity (diagonal)
    mask = ~torch.eye(2 * N, dtype=torch.bool, device=z.device)
    sim = sim.masked_fill(~mask, -1e9)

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

def _generate_scene_pairs(
    catalog: parse.StarCatalog,
    top_n: int,
    fov_range: tuple[float, float],
    rng: np.random.Generator,
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Generate matched quad feature pairs from two views of the same sky.

    Uses project_scene() (no rendering) and extract_features_batch()
    (vectorized) for speed. Matches quads by sorted HIP-ID tuple across
    views, so every returned pair is a genuine positive.
    """
    params_a = camera.random_params(rng=rng, fov_range=fov_range, distortion=True)
    result_a = camera.project_scene(catalog, params=params_a, jitter_px=1.0, rng=rng)

    feats_a, _, hips_a = quads.extract_features_batch(
        result_a.stars, top_n=top_n,
    )
    if len(feats_a) < 2:
        return []

    # View B: same pointing, different roll / FOV / distortion / jitter
    roll_offset = rng.uniform(math.radians(10), math.radians(350))
    params_b = camera.CameraParams(
        ra_rad=params_a.ra_rad,
        dec_rad=params_a.dec_rad,
        roll_rad=params_a.roll_rad + roll_offset,
        fov_deg=params_a.fov_deg * rng.uniform(0.85, 1.15),
        width=params_a.width,
        height=params_a.height,
        k1=rng.normal(0, 0.03),
        k2=rng.normal(0, 0.005),
    )
    result_b = camera.project_scene(
        catalog, params=params_b, mag_limit=result_a.mag_limit,
        jitter_px=rng.uniform(0.5, 3.0), rng=rng,
    )
    feats_b, _, hips_b = quads.extract_features_batch(
        result_b.stars, top_n=top_n,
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

    pairs = []
    for i in range(len(hips_a)):
        row = hips_a[i]
        if np.any(row < 0):
            continue
        key = tuple(sorted(row.tolist()))
        if key in b_lut:
            pairs.append((feats_a[i], feats_b[b_lut[key]]))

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
        fov_range: tuple[float, float] = (5.0, 90.0),
        seed: int | None = None,
        n_workers: int = 0,
    ):
        self.catalog = catalog
        self.pairs_per_epoch = pairs_per_epoch
        self.top_n = top_n
        self.fov_range = fov_range
        self.seed = seed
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

        with ProcessPoolExecutor(max_workers=n_workers) as pool:
            # Submit initial wave
            futures = {}
            for _ in range(min(n_workers * 2, max_batches)):
                child_seed = int(rng.integers(0, 2**31))
                f = pool.submit(
                    _worker_generate_pairs,
                    self.catalog, self.top_n, self.fov_range,
                    child_seed, batch_size,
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
                        child_seed, batch_size,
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
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Worker function for parallel pair generation."""
    rng = np.random.default_rng(seed)
    all_pairs = []
    for _ in range(n_scenes):
        all_pairs.extend(
            _generate_scene_pairs(catalog, top_n, fov_range, rng)
        )
    return all_pairs


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------

@dataclass
class TrainConfig:
    pairs_per_epoch: int = 20000
    batch_size: int = 512
    epochs: int = 30
    lr: float = 1e-3
    temperature: float = 0.07
    top_n: int = 15
    fov_range: tuple[float, float] = (5.0, 90.0)
    embed_dim: int = 32
    hidden_dim: int = 128
    seed: int = 0
    device: str = "auto"
    n_workers: int = 0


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
    ).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=config.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=config.epochs)

    param_count = sum(p.numel() for p in model.parameters())
    print(f"Model parameters: {param_count:,}")

    for epoch in range(config.epochs):
        t0 = time.time()

        # Rebuild dataset each epoch with a new seed for fresh pairs
        dataset = QuadPairDataset(
            catalog,
            pairs_per_epoch=config.pairs_per_epoch,
            top_n=config.top_n,
            fov_range=config.fov_range,
            seed=config.seed + epoch,
            n_workers=config.n_workers,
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

            loss = nt_xent_loss(z_a, z_b, temperature=config.temperature)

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

    # Small debug training run
    config = TrainConfig(
        pairs_per_epoch=5000,
        batch_size=256,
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
    print(f"\nTo run full eval:  python -m training.evaluate {ckpt_path}")
