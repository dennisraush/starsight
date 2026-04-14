# Real-Image Failure — Follow-up investigation (2026-04-14)

This document captures what was tried after `real_image_failure_analysis.md`, what the
numbers actually showed, and what a future agent should look at next.

## TL;DR

- Implemented **S4** (query-time diagnostics + outlier-bright rejection). Shipped.
- Implemented **S1** (expanded FOV to 2°–90°, index at mag ≤ 9.0 across 2/3/5/9/16/28/50/80° scales)
  and **S2** (sim-to-real augmentations: spurious bright-source injection, saturation
  mag-clipping, boosted bright-star jitter). Retrained and rebuilt; **rolled back** because
  synthetic metrics regressed without fixing real images. See "What was tried" below.
- Real images **still fail** with the same signature as before: flat vote distribution,
  catastrophic tangent-plane residual. The hypotheses from `real_image_failure_analysis.md`
  did not pan out as stated.

## What landed (commit that adds this file)

Only `starsight/solve.py` + `starsight/cli.py` solve-command changes:

1. **`SolveResult.confidence`** — peak-tile votes ÷ median non-peak tile votes.
   Strong solves measure > 10; real-image failures sit around 2.0.
2. **`SolveResult.failure_reason`** — human-readable string distinguishing
   "flat vote distribution" (coverage / sim-to-real gap) from
   "sharp peak but bad residual" (consensus mismatch).
3. **`_filter_outlier_bright()`** — drops detections whose mag is > `sigma` stddev
   brighter than the rank-5-to-25 reference group. `solve()` now accepts
   `reject_outlier_bright=True, outlier_sigma=2.5`. Typical real images lose
   4–5 detections (plausibly planets, galaxies, satellites).
4. **CLI printout** in `_run_solve()` now shows confidence + failure reason.

No training-code changes landed.

## What was tried and rolled back

### S1 — Deeper, wider-FOV index

- Retrained with `--fov-min 2 --fov-max 90` (was 15–90).
- Rebuilt index with `--mag-limit 9.0 --fov-scales 2 3 5 9 16 28 50 80`.
- Checkpoint: `quad_embedder_v2.pt`; index: `sky_index_v2.{faiss,npz}` (left on disk for
  reference — not referenced by defaults).

### S2 — Sim-to-real augmentations

Added to `_generate_scene_pairs`:

- **Spurious bright-source injection** (`spurious_prob=0.3`): 1–3 synthetic "planets"
  with `hip=-1`, brighter than the scene's brightest star, at random pixel positions.
  Because the HIP-set matching step skips quads with missing HIPs, these never produce
  positive pairs — they only displace real stars from top-N, teaching robustness.
- **Saturation clipping** (`saturation_prob=0.3`): the top-K (2–4) brightest stars get
  their mags pulled toward a common floor with ±0.4 mag noise, scrambling brightness
  order (matches the canonicalization's anchor-selection failure mode).
- **Bright-jitter boost** (`bright_jitter_boost=2.5`): the top 5 stars in View B get
  an extra positional jitter sigma of `jitter_b × 1.5` on top of the global jitter,
  simulating noisier centroids on saturated PSFs.

### Results — not an improvement

|                          | Baseline (`quad_embedder.pt` + `sky_index`) | v2 (`_v2`) | Δ |
|---|---|---|---|
| Synth solve <1°          | 99.0%                                        | 97.9%      | **−1.1pp** |
| Synth solve <5°          | 99.5%                                        | 98.5%      | **−1.0pp** |
| Synth median error       | 0.05°                                        | 0.05°      | same |
| Embedding separation     | 3.45                                         | 3.84       | +0.39 |
| Hard-neg discrimination  | pos=0.008 adj=0.94 far=1.05                  | pos=0.008 adj=0.85 far=0.92 | slight |
| **Real `37360177.jpg`**  | fail (confidence 2.12, residual 2.7e9)       | **fail (conf 2.05, residual 2.2e9)** | no change |
| **Real `img_1.png`**     | fail (confidence 1.x)                        | **fail (conf 2.00, residual 2.0e9)** | no change |
| Index size               | 1.3 GB                                       | **2.0 GB** | +50% |
| Index vectors            | 9.7M                                         | 14.4M      | +48% |
| Solve wall-time (CPU nn) | ~5 s                                         | **~73 s**  | 15× |

Embedding separation went up, but the thing that was broken (cumulative vote bias on
real images) didn't move. And solve-time regressed hard because of the bigger index.

### Why the v2 retrain + deeper index didn't help

Re-reading `real_image_failure_analysis.md` with the v2 results in hand, the doc's own
"Finding 3" already noted: `img_1.png` is a wide-field (~30° FOV) image — *inside* the
original trained range — and still fails the same way as the narrow-field `37360*.jpg`
images. So expanding the trained FOV range can't explain the wide-field failure, and
indeed v2 didn't fix it.

The augmentations targeted the listed hypotheses (planets, saturation, distortion),
but the failing behavior is unchanged. Either the augmentations are too weak in the
right dimension, or the real gap is somewhere the doc didn't name.

## What's still unexplained

Concretely the question is: **on `img_1.png` (wide-field, presumably inside the training
domain), why does per-quad top-1 cosine similarity reach 0.998 for essentially every
quad while the votes stay uniformly distributed across the sky?**

The baseline diagnostic already confirmed:
- Input feature distributions are statistically indistinguishable between synth and real
  (per `real_image_failure_analysis.md` Finding 1).
- Matches are essentially random even though individual similarities look excellent.

Things we *didn't* verify that a future agent should check:

### 1. Project the ground-truth sky for `img_1.png` and compare
Take a plate-solved ground truth from astrometry.net (sibling gallery image, or submit
it) and project those catalog stars through the same distortion model. Overlay the
projected catalog on top of the detected stars in the image. **Are the detected stars
actually where they should be?** If the answer is no — centroids off by >5 px at corners,
say — the detection pipeline or distortion assumption is the culprit, not the embedding
at all.

### 2. Instrumental-magnitude zero-point alignment
`detection.py` produces instrumental magnitudes from log-flux of detected pixels with
an *arbitrary zero point*. The per-quad normalization (`(mags - mean) / range`) removes
the zero point, but saturation compresses the TOP of the distribution non-uniformly
while the catalog has a clean apparent-mag distribution. Dump the mag distribution of
detected stars vs. the expected catalog distribution for the same pointing. The range
might be dominated by faint-end extension (e.g. mag 10–15 instrumental) while catalog
data caps at mag 6.5 — pushing the normalized-mag features into a regime the model
never trained on.

### 3. Single-quad-in-index experiment
Pick one high-confidence quad from a real image, manually look up its 4 HIP IDs in the
catalog (if the image is already solved), and check whether the trained index actually
has that exact quad indexed (it should, assuming the stars are bright enough to be in
top-15 at the right FOV scale). If the catalog quad IS present, compare its embedding
to the detected-image quad's embedding. The distance will tell us if the learned
representation is actually mapping the right things together.

### 4. Test against a plate-solved "easy mode" image
Download a mid-FOV (30–60°), low-distortion, reasonable-exposure image that
astrometry.net has already solved. If our pipeline fails on that, the issue is in the
detection or embedding layer. If it works, the issue is the specific pathologies of
the existing test images (distortion, saturation, low star count).

### 5. Rendered synthetic at the exact same params as `img_1.png`
Once `img_1.png` is plate-solved, reproduce its camera params synthetically and run the
pipeline. That strictly isolates detection/feature-extraction effects from camera-model
effects. If the synthetic twin solves and the real one doesn't, the gap is entirely
in the detection/feature layer — and the S3 "render-then-detect training pathway" that
the original doc deferred becomes the correct fix.

### 6. Check whether `top_n=15` is stealing real signal
On dense images the top-15 brightest are probably all saturated. The code drops 4–5
outlier-bright stars now; try `top_n=30` so there's a fainter "middle band" that quads
can reach. The current cap was chosen for combinatorics (C(15,4)=1365); C(30,4) = 27405,
which is ~20× more quads and may be tolerable at query time (not index time).

## Files of interest

- `real_image_failure_analysis.md` — original investigation, still mostly correct on
  detection but its proposed fixes (S1, S2) didn't move real-image solve rate.
- `eval_out_baseline/metrics.json` — current production metrics (mag ≤ 6.5 index,
  trained FOV 15–90°).
- `eval_out_v2/metrics.json` — the rolled-back v2 run.
- `quad_embedder_v2.pt`, `sky_index_v2.*` — left on disk for anyone wanting to
  reproduce the v2 numbers or poke at them. Safe to delete to reclaim ~2 GB.

## What NOT to do

- Don't just retrain harder with more augmentation and hope. v2 already regressed the
  clean synthetic eval; pushing augmentation further without a diagnosis will make
  that worse, and the thing that's broken isn't in the synthetic eval.
- Don't grow the catalog to Tycho-2 (S5) yet. The wide-field failure (`img_1.png`) is
  already inside mag ≤ 6.5 depth; Tycho-2 only helps the narrow-field `37360*.jpg`
  case, which isn't the bottleneck understanding.
- Don't spend hours retraining on the CPU-bound augmentation pipeline; a full 30-epoch
  train on the RTX 5070 is ~90 s, so iteration cost is cheap — the scarce resource is
  understanding what's actually wrong, not compute.
