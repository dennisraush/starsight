"""Build the sky index for starsight plate solving.

Tiles the celestial sphere, enumerates quads from bright catalog stars in
each tile, embeds them with the trained QuadEmbedder, and stores everything
in a FAISS index for fast nearest-neighbor lookup at query time.

Offline pipeline (run once per model checkpoint):
  1. Generate tile centers — cos(dec)-weighted lat/lon grid for uniform coverage
  2. For each tile, project catalog stars onto a local tangent plane
  3. Extract quads from the brightest N stars per tile
  4. Compute 32-dim embeddings via the trained model
  5. Store in FAISS IndexFlatIP (exact cosine search on L2-normalized vectors)
  6. Save metadata sidecar: per-quad HIP IDs + centroid (RA, DEC) for voting

Output files:
  sky_index.faiss  — the FAISS index (32-dim, N vectors)
  sky_index.npz    — metadata arrays:
      hip_ids   (N, 4) int32  — HIP IDs of the 4 stars per quad (brightest-first)
      ra        (N,)   float32 — RA of tile center / camera boresight (radians)
      dec       (N,)   float32 — DEC of tile center / camera boresight (radians)
      tile_id   (N,)   int32  — which tile this quad came from
"""

from __future__ import annotations

import argparse
import math
import time
from dataclasses import dataclass
from pathlib import Path

import faiss
import numpy as np
import torch

from . import parse, camera, quads
from .model import QuadEmbedder


# ---------------------------------------------------------------------------
# Sky tiling
# ---------------------------------------------------------------------------

def generate_tile_centers(
    spacing_deg: float = 10.0,
    overlap_factor: float = 1.0,
) -> list[tuple[float, float]]:
    """Generate approximately uniform tile centers on the celestial sphere.

    Uses a latitude/longitude grid where the number of RA divisions at each
    declination band is proportional to cos(dec), giving roughly equal-area
    tiles.

    Parameters
    ----------
    spacing_deg : nominal angular spacing between tile centers (degrees)
    overlap_factor : multiplier on spacing (< 1.0 = more overlap)

    Returns
    -------
    List of (ra_rad, dec_rad) tuples.
    """
    spacing = math.radians(spacing_deg * overlap_factor)
    centers = []

    # Declination bands from -90 to +90
    dec = -math.pi / 2 + spacing / 2
    while dec < math.pi / 2:
        # Number of RA divisions at this declination
        cos_dec = math.cos(dec)
        if cos_dec < 1e-6:
            # Near the poles — single tile
            centers.append((0.0, dec))
        else:
            n_ra = max(1, int(round(2 * math.pi * cos_dec / spacing)))
            for i in range(n_ra):
                ra = 2 * math.pi * i / n_ra
                centers.append((ra, dec))
        dec += spacing

    return centers


# ---------------------------------------------------------------------------
# Quad centroid on the sky
# ---------------------------------------------------------------------------

def _quad_sky_centroid(
    hip_ids: np.ndarray,
    hip_to_idx: dict[int, int],
    catalog_stars: np.ndarray,
) -> tuple[float, float]:
    """Compute the mean (RA, DEC) of a quad's stars on the sky.

    Returns (ra_rad, dec_rad). If any HIP ID is missing, returns (0, 0).
    """
    ra_sum = 0.0
    dec_sum = 0.0
    n = 0
    for hip in hip_ids:
        idx = hip_to_idx.get(int(hip))
        if idx is None:
            continue
        ra_sum += catalog_stars[idx]["ra_rad"]
        dec_sum += catalog_stars[idx]["dec_rad"]
        n += 1

    if n == 0:
        return 0.0, 0.0

    # Simple mean — fine for small angular extents of a quad
    return ra_sum / n, dec_sum / n


# ---------------------------------------------------------------------------
# Index builder
# ---------------------------------------------------------------------------

@dataclass
class IndexConfig:
    """Configuration for the sky index builder."""

    tile_spacing_deg: float = 5.0       # spacing between tile centers
    tile_fov_scales: tuple[float, ...] = (5.0, 9.0, 16.0, 28.0, 50.0, 80.0)  # FOVs per tile center
    tile_width: int = 1280              # image dimensions for projection
    tile_height: int = 960
    mag_limit: float = 6.5             # limiting magnitude for catalog stars
    top_n: int = 15                    # brightest N stars per tile for quads
    max_quads_per_tile: int | None = None  # None = enumerate all C(top_n, 4)
    checkpoint_path: str = "quad_embedder.pt"
    output_prefix: str = "sky_index"   # output file prefix
    embed_dim: int = 32
    hidden_dim: int = 128
    batch_size: int = 4096             # embedding batch size
    device: str = "auto"


def build_index(catalog: parse.StarCatalog, config: IndexConfig | None = None) -> Path:
    """Build the sky index from catalog + trained model.

    Returns the path to the saved FAISS index file.
    """
    config = config or IndexConfig()

    if config.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(config.device)

    # Load trained model
    print(f"Loading model from {config.checkpoint_path}...")
    model = QuadEmbedder(
        input_dim=24, embed_dim=config.embed_dim, hidden=config.hidden_dim,
    )
    state = torch.load(config.checkpoint_path, map_location="cpu", weights_only=True)
    model.load_state_dict(state)
    model.to(device)
    model.eval()
    print(f"  Model loaded on {device}")

    hip_to_idx = catalog.hip_lookup()

    # Generate tile centers
    tiles = generate_tile_centers(spacing_deg=config.tile_spacing_deg)
    fov_scales = config.tile_fov_scales
    n_jobs = len(tiles) * len(fov_scales)
    print(f"  {len(tiles)} tile centers × {len(fov_scales)} FOV scales ({', '.join(f'{f}°' for f in fov_scales)}) = {n_jobs} projections")

    # Enumerate quads and embed inline (per tile) to avoid holding the
    # full (N, 24) feature array in memory alongside the (N, 32) embeddings.
    all_embeddings = []  # list of (Q, 32) arrays
    all_hip_ids = []     # list of (Q, 4) arrays
    all_tile_ids = []    # list of (Q,) arrays
    all_ra = []          # list of (Q,) arrays  — tile center RA
    all_dec = []         # list of (Q,) arrays  — tile center DEC
    all_quad_ra = []     # list of (Q,) arrays  — quad sky centroid RA
    all_quad_dec = []    # list of (Q,) arrays  — quad sky centroid DEC
    total_quads = 0
    tiles_with_quads = 0

    rng = np.random.default_rng(42)

    def embed(features: np.ndarray) -> np.ndarray:
        out = np.empty((len(features), config.embed_dim), dtype=np.float32)
        with torch.no_grad():
            for start in range(0, len(features), config.batch_size):
                end = min(start + config.batch_size, len(features))
                batch = torch.from_numpy(features[start:end]).to(device)
                out[start:end] = model(batch).cpu().numpy()
        return out

    t0 = time.time()
    t_embed = 0.0
    job = 0
    for tile_idx, (ra, dec) in enumerate(tiles):
        for fov_deg in fov_scales:
            job += 1
            params = camera.CameraParams(
                ra_rad=ra,
                dec_rad=dec,
                roll_rad=0.0,
                fov_deg=fov_deg,
                width=config.tile_width,
                height=config.tile_height,
                k1=0.0, k2=0.0,
            )
            stars = camera.project_stars(
                catalog, params, mag_limit=config.mag_limit, jitter_px=0.0,
            )

            if len(stars) < 4:
                continue

            features, _, hip_ids = quads.extract_features_batch(
                stars, top_n=config.top_n, max_quads=config.max_quads_per_tile, rng=rng,
            )

            if len(features) == 0:
                continue

            valid = np.all(hip_ids >= 0, axis=1)
            features = features[valid]
            hip_ids = hip_ids[valid]

            if len(features) == 0:
                continue

            # Embed immediately and discard features.
            te = time.time()
            emb = embed(features)
            t_embed += time.time() - te
            del features

            # Store tile center as the primary vote target.
            ra_arr = np.full(len(emb), ra, dtype=np.float32)
            dec_arr = np.full(len(emb), dec, dtype=np.float32)

            # Also store quad sky centroids for fine refinement.
            qra = np.empty(len(emb), dtype=np.float32)
            qdec = np.empty(len(emb), dtype=np.float32)
            for i in range(len(emb)):
                qra[i], qdec[i] = _quad_sky_centroid(
                    hip_ids[i], hip_to_idx, catalog.stars,
                )

            all_embeddings.append(emb)
            all_hip_ids.append(hip_ids)
            all_tile_ids.append(np.full(len(emb), tile_idx, dtype=np.int32))
            all_ra.append(ra_arr)
            all_dec.append(dec_arr)
            all_quad_ra.append(qra)
            all_quad_dec.append(qdec)

            total_quads += len(emb)
            tiles_with_quads += 1

        # Progress per tile (covers all FOV scales)
        if (tile_idx + 1) % 100 == 0 or tile_idx == len(tiles) - 1:
            elapsed = time.time() - t0
            print(
                f"  Tile {tile_idx + 1}/{len(tiles)} | "
                f"quads so far: {total_quads:,} | "
                f"embed={t_embed:.1f}s | "
                f"{elapsed:.1f}s"
            )

    enum_time = time.time() - t0
    print(f"\nEnumeration+embedding done: {total_quads:,} quads from {tiles_with_quads} tile/scale combos in {enum_time:.1f}s (embed={t_embed:.1f}s)")

    if total_quads == 0:
        raise RuntimeError("No quads generated — check mag_limit and tile_fov_deg")

    # Pre-allocate and concatenate into the final arrays, freeing the per-tile
    # lists piece by piece so we don't briefly double memory via np.concatenate.
    def _concat_and_free(parts: list[np.ndarray], dtype) -> np.ndarray:
        total = sum(len(p) for p in parts)
        shape = (total,) + parts[0].shape[1:]
        out = np.empty(shape, dtype=dtype)
        offset = 0
        while parts:
            p = parts.pop(0)
            out[offset:offset + len(p)] = p
            offset += len(p)
        return out

    embeddings = _concat_and_free(all_embeddings, np.float32)  # (N, 32)
    hip_ids_all = _concat_and_free(all_hip_ids, np.int32)      # (N, 4)
    tile_ids_all = _concat_and_free(all_tile_ids, np.int32)    # (N,)
    ra_all = _concat_and_free(all_ra, np.float32)              # (N,) tile center
    dec_all = _concat_and_free(all_dec, np.float32)            # (N,) tile center
    quad_ra_all = _concat_and_free(all_quad_ra, np.float32)    # (N,) quad centroid
    quad_dec_all = _concat_and_free(all_quad_dec, np.float32)  # (N,) quad centroid

    # No deduplication: keep all (quad, tile) pairs so that each quad
    # votes for the tile center it was actually observed from.
    print(f"  {len(embeddings):,} total quads (no dedup — each votes for its tile center)")

    # Verify embeddings are L2-normalized
    norms = np.linalg.norm(embeddings, axis=1)
    print(f"  Embedding norms: mean={norms.mean():.4f} std={norms.std():.6f}")

    # Build FAISS index
    # For small indexes (<500k), use flat (exact) search.
    # For larger ones, use IVF for speed with minimal accuracy loss.
    n_vectors = len(embeddings)
    print("\nBuilding FAISS index...")

    if n_vectors < 500_000:
        index = faiss.IndexFlatIP(config.embed_dim)
        index.add(embeddings)
        print(f"  IndexFlatIP: {index.ntotal:,} vectors, {config.embed_dim}-dim (exact search)")
    else:
        n_cells = min(int(math.sqrt(n_vectors)), 4096)
        quantizer = faiss.IndexFlatIP(config.embed_dim)
        index = faiss.IndexIVFFlat(quantizer, config.embed_dim, n_cells, faiss.METRIC_INNER_PRODUCT)
        # Train on a random subsample — faiss recommends ~30-256 points per cell.
        train_size = min(n_vectors, max(n_cells * 64, 200_000))
        if train_size < n_vectors:
            sample_idx = np.random.default_rng(0).choice(n_vectors, size=train_size, replace=False)
            train_vecs = np.ascontiguousarray(embeddings[sample_idx])
            index.train(train_vecs)
            del train_vecs, sample_idx
        else:
            index.train(embeddings)
        # Add in chunks to limit peak memory during copy into IVF inverted lists.
        add_chunk = 1_000_000
        for start in range(0, n_vectors, add_chunk):
            end = min(start + add_chunk, n_vectors)
            index.add(np.ascontiguousarray(embeddings[start:end]))
        index.nprobe = min(32, n_cells // 4)
        print(f"  IndexIVFFlat: {index.ntotal:,} vectors, {config.embed_dim}-dim, "
              f"{n_cells} cells, nprobe={index.nprobe}")

    # Save
    faiss_path = Path(f"{config.output_prefix}.faiss")
    meta_path = Path(f"{config.output_prefix}.npz")

    faiss.write_index(index, str(faiss_path))
    np.savez_compressed(
        meta_path,
        hip_ids=hip_ids_all,
        ra=ra_all,
        dec=dec_all,
        quad_ra=quad_ra_all,
        quad_dec=quad_dec_all,
        tile_id=tile_ids_all,
    )

    print(f"\nSaved:")
    print(f"  {faiss_path} ({faiss_path.stat().st_size / 1024:.0f} KB)")
    print(f"  {meta_path} ({meta_path.stat().st_size / 1024:.0f} KB)")

    total_time = time.time() - t0
    print(f"\nTotal build time: {total_time:.1f}s")

    return faiss_path


# ---------------------------------------------------------------------------
# Index loader (for query time)
# ---------------------------------------------------------------------------

@dataclass
class SkyIndex:
    """Loaded sky index ready for querying."""

    index: faiss.Index              # FAISS index (N, 32)
    hip_ids: np.ndarray             # (N, 4) int32
    ra: np.ndarray                  # (N,) float32 — tile center RA (radians)
    dec: np.ndarray                 # (N,) float32 — tile center DEC (radians)
    quad_ra: np.ndarray             # (N,) float32 — quad sky centroid RA (radians)
    quad_dec: np.ndarray            # (N,) float32 — quad sky centroid DEC (radians)
    tile_id: np.ndarray             # (N,) int32

    @property
    def size(self) -> int:
        return self.index.ntotal

    def ensure_fast_index(self) -> None:
        """Convert a flat index to IVF if it's large enough to benefit."""
        if isinstance(self.index, faiss.IndexFlat) and self.index.ntotal >= 500_000:
            n = self.index.ntotal
            d = self.index.d
            n_cells = min(int(math.sqrt(n)), 4096)
            quantizer = faiss.IndexFlatIP(d)
            ivf = faiss.IndexIVFFlat(
                quantizer, d, n_cells, faiss.METRIC_INNER_PRODUCT,
            )
            vectors = faiss.rev_swig_ptr(
                self.index.get_xb(), n * d,
            ).reshape(n, d).copy()
            ivf.train(vectors)
            ivf.add(vectors)
            ivf.nprobe = min(64, n_cells // 4)
            self.index = ivf
            print(f"  Converted to IVFFlat: {n_cells} cells, nprobe={ivf.nprobe}")

    def query(
        self,
        embeddings: np.ndarray,
        k: int = 10,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Search the index for nearest neighbors.

        Parameters
        ----------
        embeddings : (Q, 32) float32, L2-normalized query embeddings
        k : number of neighbors per query

        Returns
        -------
        scores : (Q, k) float32 — inner product similarities (higher = better)
        indices : (Q, k) int64 — indices into the metadata arrays
        """
        scores, indices = self.index.search(embeddings, k)
        return scores, indices


def load_index(prefix: str = "sky_index") -> SkyIndex:
    """Load a previously built sky index."""
    faiss_path = Path(f"{prefix}.faiss")
    meta_path = Path(f"{prefix}.npz")

    if not faiss_path.exists():
        raise FileNotFoundError(f"FAISS index not found: {faiss_path}")
    if not meta_path.exists():
        raise FileNotFoundError(f"Metadata not found: {meta_path}")

    index = faiss.read_index(str(faiss_path))
    meta = np.load(meta_path)

    return SkyIndex(
        index=index,
        hip_ids=meta["hip_ids"],
        ra=meta["ra"],
        dec=meta["dec"],
        quad_ra=meta.get("quad_ra", meta["ra"]),
        quad_dec=meta.get("quad_dec", meta["dec"]),
        tile_id=meta["tile_id"],
    )


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="Build the starsight sky index from catalog + trained embedding model.",
    )
    parser.add_argument(
        "--checkpoint", default="quad_embedder.pt",
        help="Path to trained QuadEmbedder checkpoint (default: quad_embedder.pt)",
    )
    parser.add_argument(
        "--output", default="sky_index",
        help="Output file prefix (default: sky_index → sky_index.faiss + sky_index.npz)",
    )
    parser.add_argument(
        "--spacing", type=float, default=5.0,
        help="Tile spacing in degrees (default: 5.0)",
    )
    parser.add_argument(
        "--fov-scales", type=float, nargs="+", default=[5.0, 9.0, 16.0, 28.0, 50.0, 80.0],
        help="FOV scales per tile center in degrees (default: 12 25 50 75)",
    )
    parser.add_argument(
        "--mag-limit", type=float, default=6.5,
        help="Limiting magnitude for catalog stars (default: 6.5)",
    )
    parser.add_argument(
        "--top-n", type=int, default=15,
        help="Use N brightest stars per tile for quad generation (default: 15)",
    )
    parser.add_argument(
        "--max-quads", type=int, default=None,
        help="Max quads per tile (default: None = all C(top_n, 4))",
    )
    parser.add_argument(
        "--device", default="auto",
        help="Device for embedding computation (default: auto)",
    )

    args = parser.parse_args()

    print("Loading catalog...")
    catalog = parse.load()
    print(f"  {catalog.count:,} stars")

    config = IndexConfig(
        tile_spacing_deg=args.spacing,
        tile_fov_scales=tuple(args.fov_scales),
        mag_limit=args.mag_limit,
        top_n=args.top_n,
        max_quads_per_tile=args.max_quads,
        checkpoint_path=args.checkpoint,
        output_prefix=args.output,
        device=args.device,
    )

    build_index(catalog, config)


if __name__ == "__main__":
    main()
