# starsight — Blind Plate Solver via Learned Quad Embeddings

# General rules
1. Use `pyenv activate starsight`. you are allowed to run any command with `python -m starsight ...`
2. always run evaluation before and after changes (`python -m starsight evaluate --checkpoint quad_embedder.pt --index sky_index`). 
3. always commit changes which improve the evaluation metrics. commit messages should be short (one or two sentences) and should not be signed with any author or co-author.

## Project Overview

starsight is an ML-based blind plate solver: given an image of the night sky with unknown FOV, orientation, pointing direction, etc., it identifies the sky region and annotates the image with star names, constellation lines, and other overlays.

The approach uses **learned quad embeddings + voting** rather than direct regression or classical geometric hashing (à la astrometry.net). The pipeline is:

1. **Star Detection** — preprocessing, background subtraction, source extraction
2. **Quad Encoding** — learned rotation/scale/translation-invariant embeddings of 4-star asterisms
3. **Coarse Matching** — retrieve candidate sky regions via nearest-neighbor lookup + vote accumulation
4. **Fine Refinement** — geometric least-squares alignment of detected stars to catalog
5. **Annotation** — project catalog positions into image coords, draw constellation lines/labels

## Architecture Decisions

### Embeddings are scale-invariant
FOV estimation is handled as a separate search dimension, not baked into the embedding. This means:
- The canonicalization step normalizes the largest pairwise distance to 1
- The FAISS/Annoy index does NOT need separate entries per FOV
- At query time, we search over FOV as part of the vote accumulation step
- Tradeoff: slightly larger search space, but more general and smaller index

### Retrieval + Refinement, not direct regression
We do NOT train a model to directly predict (RA, DEC, FOV, roll) from star patterns. Reasons:
- The search space is 4D continuous and highly non-smooth
- Small pointing changes can completely change which stars are near the edges
- Voting over many quads gives robustness to artifacts/noise for free
- Confidence metric falls out naturally (peakedness of vote distribution)

### Quad construction strategy
- Use only the brightest N stars (15-20) for quad generation, not all detected stars
- This keeps combinatorics manageable (~5k quads from 20 stars)
- Can also subsample randomly rather than exhaustive enumeration
- Quads from fainter/spurious detections produce random votes that don't cluster

### Canonicalization before encoding
Before feeding a quad to the network, transform to a canonical frame:
1. Translate so centroid is at origin
2. Scale so largest pairwise distance = 1 (scale invariance)
3. Rotate so brightest star is along +x axis
This makes the learning problem much easier — network only handles residual ambiguities (e.g., reflection).

### Quad feature vector
After canonicalization, each quad yields:
- 4 × (x_canon, y_canon, mag) = 12 dims (positions + brightness)
- 6 pairwise angular separations (inherently invariant)
- 6 pairwise magnitude differences (inherently invariant)
- Total: ~24-dim input → small MLP (few layers, 64-128 hidden) → 32-dim embedding

### Training objective: metric learning
- Contrastive/triplet loss (or NT-Xent / SimCLR-style)
- Anchor: quad from synthetic image of sky region X
- Positive: same 4 catalog stars, different simulated camera (noise, jitter, FOV)
- Negative: quad from a different sky region
- Goal: same geometric fingerprint maps to nearby embeddings regardless of observation conditions

### Coarse matching via voting
Offline (index build):
1. Tile the celestial sphere (overlapping grid, ~few degree spacing)
2. For each tile, enumerate quads from bright catalog stars, compute embeddings
3. Store in FAISS/Annoy index: embedding → (RA, DEC, tile_id, quad_star_IDs)

Online (per query image):
1. Detect stars → build quads → compute embeddings
2. For each quad, k-NN lookup in index → each neighbor votes for a sky region
3. Accumulate votes in (RA, DEC, FOV, roll) space — look for clusters
4. Top candidate(s) → pass to fine refinement

### Fine refinement
Once coarse match gives approximate (RA, DEC, FOV, roll):
- Project catalog stars into image coordinates using candidate parameters
- Match detected stars to catalog stars (nearest neighbor with magnitude consistency)
- Least-squares fit (or iterative closest point variant) to refine all parameters
- Can also fit lens distortion coefficients here
- This step is pure optimization, no ML needed

## Data Sources

### Star Catalog: HYG Database v4.2
- **Source**: https://codeberg.org/astronexus/hyg (also https://www.astronexus.com/hyg)
- **Contents**: ~120,000 stars from Hipparcos + Yale Bright Star + Gliese catalogs
- **Format**: CSV, ~14 MB, CC BY-SA-4.0
- **Key columns**: `hip` (Hipparcos ID), `ra`, `dec` (J2000), `mag` (apparent visual magnitude), `ci` (B-V color index), `proper` (common name), `bf` (Bayer/Flamsteed designation), `con` (constellation abbreviation)
- **Usage**: Filter by magnitude for different scenarios:
  - mag ≤ 6.5: ~9,000 stars (naked eye / phone camera / wide field)
  - mag ≤ 9.0: ~88,000 stars (binoculars / short exposure DSLR)
  - Full catalog: ~120,000 stars (tracked DSLR in dark skies)
- **Deeper catalog (if needed later)**: Tycho-2 (VizieR I/259), 2.5M stars to ~mag 11.5

### Constellation Lines: Stellarium Sky Cultures
- **Source**: https://github.com/Stellarium/stellarium-skycultures
- **Format**: JSON (new format) — constellation line figures defined as arrays of Hipparcos star numbers
- **Key data**: `constellations[].lines` — arrays of HIP IDs defining line segments
- **Links to HYG via**: Hipparcos ID (`hip` column in HYG)
- **Also useful**: https://github.com/doinab/constellation-lines — referenced dataset of constellation lines across cultures, also keyed by HIP ID, Stellarium-compatible JSON

### Additional reference
- Eleanor Lutz's constellation atlas: https://github.com/eleanorlutz/western_constellations_atlas_of_space
  - Complete Python pipeline using Stellarium + HYG data together
  - Good reference for combining these datasets

### Test Images (real photos with ground truth)
- **Astrometry.net gallery**: User-submitted, plate-solved images with WCS headers (ground truth)
  - Browse at nova.astrometry.net, or use `astroquery.astrometry_net` API
  - Can also submit any image to get a ground truth WCS solution
- **Astrometry.net Flickr group**: Solved images with annotations
- **Self-captured photos from Denver**: Phone camera in Bortle 7-8 skies — hardest/most consumer-relevant edge case

## Synthetic Data Generation

The synthetic data pipeline generates training pairs for the metric learning objective:

### Camera model
- Random pointing: uniform RA ∈ [0, 360), DEC ∈ [-90, 90] (weighted by cos(dec) for uniform sky coverage)
- Random roll: uniform ∈ [0, 360)
- Random FOV: log-uniform over target range (e.g., 5° to 120°)
- Lens distortion: barrel/pincushion (Brown-Conrady model), random k1/k2 coefficients
- Image dimensions: variable (e.g., 640x480 to 4000x3000)

### Star rendering
- Project catalog stars through camera model to get pixel positions
- Filter to stars within FOV and above limiting magnitude
- Limiting magnitude should correlate with FOV (wider FOV → brighter limit, typically)
- Add noise:
  - Poisson shot noise on star flux
  - Gaussian read noise on background
  - Positional jitter (centroid error, ~0.5-2 pixels)
  - Occasional dropouts (clouds, vignetting)
  - Spurious detections (hot pixels, satellites, planets not in catalog)

### Training pair generation
For each training example:
1. Sample a random camera model (pointing, FOV, roll, distortion)
2. Project catalog through camera → get "observed" star positions + magnitudes
3. Extract top-N brightest stars
4. Build quads from top-N stars
5. Each quad is labeled by its 4 catalog star HIP IDs (this IS the identity)
6. Positive pairs: same 4 HIP IDs observed through different camera models
7. Negative pairs: different 4 HIP IDs (different sky region)

## Project Structure

```
starsight/
├── CLAUDE.md
├── README.md
├── pyproject.toml
│
├── data/
│   ├── download.py              # Script to fetch HYG + constellation data
│   ├── catalogs/                # Downloaded star catalogs (gitignored)
│   └── constellations/          # Constellation line data (gitignored)
│
├── starsight/
│   ├── __init__.py
│   │
│   ├── detection/               # Stage 1: Star detection
│   │   ├── __init__.py
│   │   ├── background.py        # Background subtraction
│   │   ├── sources.py           # Source extraction (local maxima, centroid refinement)
│   │   ├── photometry.py        # Instrumental magnitude estimation
│   │   └── filters.py           # Hot pixel / artifact rejection (FWHM, roundness)
│   │
│   ├── catalog/                 # Star catalog and constellation data handling
│   │   ├── __init__.py
│   │   ├── hyg.py               # HYG catalog loader/querier
│   │   ├── constellations.py    # Constellation line loader (Stellarium format)
│   │   └── camera.py            # Camera model (projection, distortion, WCS)
│   │
│   ├── encoding/                # Stage 2: Quad embedding model
│   │   ├── __init__.py
│   │   ├── quads.py             # Quad construction + canonicalization
│   │   ├── model.py             # Embedding network (MLP)
│   │   ├── dataset.py           # Synthetic training data generator
│   │   ├── losses.py            # Triplet / contrastive / NT-Xent loss
│   │   └── train.py             # Training loop
│   │
│   ├── matching/                # Stage 3: Coarse matching
│   │   ├── __init__.py
│   │   ├── index.py             # FAISS/Annoy index build + query
│   │   └── voting.py            # Vote accumulation + candidate extraction
│   │
│   ├── refinement/              # Stage 4: Fine alignment
│   │   ├── __init__.py
│   │   ├── alignment.py         # Star-to-catalog matching + least-squares fit
│   │   └── distortion.py        # Lens distortion fitting (optional)
│   │
│   └── annotate/                # Stage 5: Image annotation
│       ├── __init__.py
│       ├── overlay.py           # Draw constellation lines, star names, labels
│       └── render.py            # Final annotated image output
│
├── scripts/
│   ├── solve.py                 # CLI entry point: image(s) → annotated image(s)
│   ├── build_index.py           # Build the sky index from catalog + trained model
│   ├── train.py                 # Train the quad embedding model
│   └── evaluate.py              # End-to-end evaluation on test images
│
└── tests/
    ├── test_detection.py
    ├── test_quads.py
    ├── test_catalog.py
    ├── test_matching.py
    └── test_refinement.py
```

## Tech Stack

- **Python 3.11+**
- **PyTorch** — embedding model training
- **OpenCV** — image processing, star detection
- **NumPy/SciPy** — geometric computations, optimization (least-squares refinement)
- **FAISS** (or Annoy) — approximate nearest neighbor index
- **Astropy** — WCS handling, coordinate transforms (for validation against astrometry.net solutions)
- **Matplotlib / Pillow** — annotation rendering

## Development Priorities

### Phase 1: Data + Detection
1. Download script for HYG + Stellarium constellation data
2. Catalog loader (HYG CSV → queryable Python objects)
3. Camera model (gnomonic projection + Brown-Conrady distortion)
4. Basic star detection pipeline (background sub → source extraction → instrumental mags)
5. Synthetic data generator (camera model + catalog → simulated star fields)

### Phase 2: Embedding Model
1. Quad construction + canonicalization
2. Synthetic training pair generator (anchor/positive/negative)
3. Embedding MLP + metric learning loss
4. Training loop + validation (embedding space quality metrics)

### Phase 3: Matching Pipeline
1. Sky index builder (tile sky → enumerate catalog quads → compute embeddings → build FAISS index)
2. Query pipeline (image quads → index lookup → vote accumulation → candidate extraction)
3. Fine refinement (candidate → star matching → least-squares → WCS solution)

### Phase 4: Annotation + CLI
1. WCS → constellation line projection
2. Star name / label placement
3. CLI tool: `python -m starsight.solve image.jpg → image_annotated.jpg`

### Phase 5: Evaluation + Hardening
1. Test against astrometry.net-solved images (compare WCS solutions)
2. Test on self-captured Denver photos
3. Robustness: light pollution, partial cloud cover, planets/satellites in frame
4. Performance tuning: solve time target < 5 seconds per image

## Key Risks and Open Questions

- **Magnitude range ambiguity**: Without knowing the camera, we don't know the limiting magnitude. The voting mechanism should handle this (quads from bright stars work at any depth), but may need explicit FOV-magnitude coupling in the search.
- **Lens distortion**: Wide-angle phone cameras have significant barrel distortion. If the detection stage doesn't account for this, quad geometries will be distorted relative to the catalog. May need iterative approach: solve with rectilinear assumption → fit distortion → re-solve.
- **Dense star fields**: Near the galactic plane, star density is very high and many quads look similar. May need to weight votes by how "distinctive" a quad's embedding is (inverse document frequency analogy).
- **Planets**: Bright "stars" not in the catalog (Jupiter, Venus, Mars, Saturn) will generate quads that don't match anything. The voting mechanism naturally handles this (non-matching quads produce diffuse votes), but very bright planets could dominate the top-N brightest list and waste quad budget.
