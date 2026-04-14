"""Star detection from real photographs.

Extracts star positions and instrumental magnitudes from a photograph of the
night sky, producing output compatible with the quads pipeline.

Pipeline:
1. Convert to grayscale (luminance-weighted)
2. Background subtraction via large-kernel median or morphological opening
3. Source extraction: find local maxima above a noise-adaptive threshold
4. Centroid refinement: intensity-weighted centroid in a small window
5. Instrumental photometry: aperture flux → instrumental magnitude
6. Artifact filtering: reject hot pixels, cosmic rays, elongated sources

The result is a list of DetectedStar objects with (x, y, mag) that can be
fed directly into quads.extract_features_batch() via the ProjectedStar
interface.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import cv2
import numpy as np
from scipy import ndimage

from .camera import ProjectedStar


@dataclass
class DetectionParams:
    """Parameters controlling star detection."""

    # Background estimation
    bg_block_size: int = 64          # Block size for local background estimation
    bg_filter_size: int = 3          # Median filter size for smoothing background map

    # Source detection
    detection_sigma: float = 5.0     # Detection threshold in units of local noise sigma
    min_peak_value: float = 10.0     # Minimum peak value above background
    min_separation_px: int = 5       # Minimum separation between sources (pixels)

    # Centroid refinement
    centroid_radius: int = 5         # Half-size of centroid refinement window

    # Aperture photometry
    aperture_radius: float = 5.0     # Aperture radius for flux measurement (pixels)
    annulus_inner: float = 8.0       # Inner radius of sky annulus
    annulus_outer: float = 12.0      # Outer radius of sky annulus

    # Matched filter PSF
    psf_sigma: float = 2.0          # Expected PSF sigma for matched filter (pixels)

    # Artifact filtering
    min_fwhm: float = 1.0           # Minimum FWHM (pixels) — rejects hot pixels
    max_fwhm: float = 20.0          # Maximum FWHM (pixels) — rejects extended sources
    max_ellipticity: float = 0.6    # Maximum ellipticity (0=round, 1=line)
    edge_margin: int = 10           # Reject sources within this many pixels of edge


def _to_grayscale(image: np.ndarray) -> np.ndarray:
    """Convert an image to float64 grayscale.

    Uses luminance weights for RGB; handles grayscale input as-is.
    """
    if image.ndim == 3:
        if image.shape[2] == 4:
            # BGRA → BGR
            image = image[:, :, :3]
        # BGR (OpenCV convention) → luminance
        gray = (
            0.114 * image[:, :, 0].astype(np.float64)
            + 0.587 * image[:, :, 1].astype(np.float64)
            + 0.299 * image[:, :, 2].astype(np.float64)
        )
    elif image.ndim == 2:
        gray = image.astype(np.float64)
    else:
        raise ValueError(f"Unexpected image shape: {image.shape}")
    return gray


def _estimate_background(
    gray: np.ndarray, block_size: int, filter_size: int
) -> tuple[np.ndarray, np.ndarray]:
    """Estimate local background and noise (RMS) using block statistics.

    Divides the image into blocks, computes median (background) and MAD
    (noise estimate) per block, then upsamples to full resolution.

    Returns (background, noise_rms) both at full image resolution.
    """
    h, w = gray.shape
    # Compute block statistics using a sliding window approach for better
    # results than simple block subdivision.
    # Use morphological opening with a large kernel as a robust background
    # estimator (removes point sources, keeps large-scale structure).
    kernel_size = block_size | 1  # ensure odd
    # Morphological opening: erode then dilate — removes bright point sources
    kernel = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE, (kernel_size, kernel_size)
    )
    bg = cv2.morphologyEx(
        gray.astype(np.float32), cv2.MORPH_OPEN, kernel
    ).astype(np.float64)

    # Smooth the background map
    if filter_size > 1:
        kf = filter_size | 1
        bg = cv2.GaussianBlur(bg.astype(np.float32), (kf, kf), 0).astype(
            np.float64
        )

    # Estimate noise from the background-subtracted image using MAD
    residual = gray - bg
    # Use block-wise MAD for spatially varying noise
    # MAD → sigma: sigma ≈ 1.4826 * MAD for Gaussian noise
    block_h = max(1, h // max(1, h // block_size))
    block_w = max(1, w // max(1, w // block_size))
    noise_map = np.zeros_like(gray)

    for by in range(0, h, block_h):
        for bx in range(0, w, block_w):
            patch = residual[by : by + block_h, bx : bx + block_w]
            mad = np.median(np.abs(patch - np.median(patch)))
            sigma = 1.4826 * mad
            noise_map[by : by + block_h, bx : bx + block_w] = max(sigma, 1.0)

    # Smooth noise map
    noise_map = cv2.GaussianBlur(
        noise_map.astype(np.float32), (kernel_size, kernel_size), 0
    ).astype(np.float64)
    noise_map = np.maximum(noise_map, 1.0)

    return bg, noise_map


def _find_peaks(
    subtracted: np.ndarray,
    noise_map: np.ndarray,
    sigma_threshold: float,
    min_peak: float,
    min_separation: int,
    psf_sigma: float = 2.0,
) -> np.ndarray:
    """Find local maxima above threshold in the background-subtracted image.

    Uses matched filtering (convolution with the expected PSF shape) before
    peak detection. This naturally suppresses uncorrelated noise while
    amplifying real PSF-shaped sources, dramatically improving the SNR for
    faint stars.

    Returns (N, 2) array of (y, x) integer peak positions.
    """
    # Matched filter: convolve with the expected PSF (Gaussian)
    # This boosts SNR by sqrt(N_psf_pixels) for real stars
    ksize = int(math.ceil(psf_sigma * 4)) * 2 + 1
    filtered = cv2.GaussianBlur(
        subtracted.astype(np.float32), (ksize, ksize), psf_sigma
    ).astype(np.float64)

    # The noise in the filtered image is reduced by the filter
    # For a Gaussian filter, noise_out = noise_in / sqrt(2 * pi * sigma^2)
    # but we also scale the signal, so the SNR improves by sqrt(2*pi)*sigma
    # Use the filtered image for detection with adjusted threshold
    noise_filtered = cv2.GaussianBlur(
        noise_map.astype(np.float32), (ksize, ksize), psf_sigma
    ).astype(np.float64)
    noise_filtered = np.maximum(noise_filtered, 0.1)

    # Threshold on the filtered image
    threshold = np.maximum(sigma_threshold * noise_filtered, min_peak)
    above = filtered > threshold

    # Local maximum filter on filtered image
    size = max(3, min_separation)
    local_max = ndimage.maximum_filter(filtered, size=size)
    is_peak = (filtered == local_max) & above

    # Get peak coordinates
    ys, xs = np.where(is_peak)
    if len(ys) == 0:
        return np.empty((0, 2), dtype=np.int32)

    # Sort by brightness (brightest first)
    peak_vals = subtracted[ys, xs]
    order = np.argsort(peak_vals)[::-1]
    ys, xs = ys[order], xs[order]

    # Non-maximum suppression: remove peaks too close to brighter ones
    keep = np.ones(len(ys), dtype=bool)
    for i in range(len(ys)):
        if not keep[i]:
            continue
        dy = ys[i + 1 :] - ys[i]
        dx = xs[i + 1 :] - xs[i]
        dist2 = dy * dy + dx * dx
        too_close = dist2 < min_separation * min_separation
        keep[i + 1 :][too_close] = False

    return np.column_stack([ys[keep], xs[keep]])


def _refine_centroid(
    gray: np.ndarray,
    bg: np.ndarray,
    y0: int,
    x0: int,
    radius: int,
) -> tuple[float, float]:
    """Compute intensity-weighted centroid in a small window.

    Returns (y_refined, x_refined) as sub-pixel positions.
    """
    h, w = gray.shape
    y_lo = max(0, y0 - radius)
    y_hi = min(h, y0 + radius + 1)
    x_lo = max(0, x0 - radius)
    x_hi = min(w, x0 + radius + 1)

    patch = gray[y_lo:y_hi, x_lo:x_hi] - bg[y_lo:y_hi, x_lo:x_hi]
    patch = np.maximum(patch, 0)

    total = patch.sum()
    if total < 1e-10:
        return float(y0), float(x0)

    yy, xx = np.mgrid[y_lo:y_hi, x_lo:x_hi]
    cy = float((yy * patch).sum() / total)
    cx = float((xx * patch).sum() / total)
    return cy, cx


def _aperture_photometry(
    gray: np.ndarray,
    bg: np.ndarray,
    cy: float,
    cx: float,
    ap_radius: float,
    ann_inner: float,
    ann_outer: float,
) -> float:
    """Measure flux in a circular aperture with local sky subtraction.

    Returns the background-subtracted aperture flux.
    """
    h, w = gray.shape
    # Create pixel coordinate grids for the bounding box
    y_lo = max(0, int(cy - ann_outer) - 1)
    y_hi = min(h, int(cy + ann_outer) + 2)
    x_lo = max(0, int(cx - ann_outer) - 1)
    x_hi = min(w, int(cx + ann_outer) + 2)

    yy, xx = np.mgrid[y_lo:y_hi, x_lo:x_hi]
    r2 = (yy - cy) ** 2 + (xx - cx) ** 2

    # Sky annulus: local background estimate (more precise than global bg)
    annulus_mask = (r2 >= ann_inner**2) & (r2 < ann_outer**2)
    if annulus_mask.sum() > 3:
        sky_per_px = np.median(gray[y_lo:y_hi, x_lo:x_hi][annulus_mask])
    else:
        sky_per_px = bg[int(round(cy)), int(round(cx))]

    # Aperture flux
    aperture_mask = r2 < ap_radius**2
    n_ap = aperture_mask.sum()
    if n_ap == 0:
        return 0.0

    raw_flux = gray[y_lo:y_hi, x_lo:x_hi][aperture_mask].sum()
    flux = raw_flux - sky_per_px * n_ap
    return max(flux, 0.0)


def _measure_shape(
    subtracted: np.ndarray,
    cy: float,
    cx: float,
    radius: int = 5,
) -> tuple[float, float]:
    """Measure FWHM and ellipticity of a source.

    Uses second moments of the intensity distribution.

    Returns (fwhm, ellipticity) where ellipticity ∈ [0, 1].
    """
    h, w = subtracted.shape
    y_lo = max(0, int(cy) - radius)
    y_hi = min(h, int(cy) + radius + 1)
    x_lo = max(0, int(cx) - radius)
    x_hi = min(w, int(cx) + radius + 1)

    patch = subtracted[y_lo:y_hi, x_lo:x_hi].copy()
    patch = np.maximum(patch, 0)
    total = patch.sum()
    if total < 1e-10:
        return 0.0, 0.0

    yy, xx = np.mgrid[y_lo:y_hi, x_lo:x_hi]
    dy = yy - cy
    dx = xx - cx

    # Second moments
    mxx = (dx * dx * patch).sum() / total
    myy = (dy * dy * patch).sum() / total
    mxy = (dx * dy * patch).sum() / total

    # Eigenvalues of the 2x2 moment matrix
    trace = mxx + myy
    det = mxx * myy - mxy * mxy
    disc = max(0, trace * trace / 4 - det)
    sqrt_disc = math.sqrt(disc)
    lam1 = trace / 2 + sqrt_disc
    lam2 = max(0, trace / 2 - sqrt_disc)

    # FWHM from geometric mean of semi-axes
    # sigma = sqrt(lambda), FWHM ≈ 2.355 * sigma
    sigma = (max(lam1, 0) * max(lam2, 0)) ** 0.25
    fwhm = 2.355 * sigma

    # Ellipticity
    if lam1 > 1e-10:
        ellipticity = 1.0 - math.sqrt(lam2 / lam1)
    else:
        ellipticity = 0.0

    return fwhm, ellipticity


def detect_stars(
    image: np.ndarray,
    params: DetectionParams | None = None,
    max_stars: int = 200,
) -> list[ProjectedStar]:
    """Detect stars in a photograph and return as ProjectedStar objects.

    Parameters
    ----------
    image : HxW uint8 grayscale or HxWx3 uint8 BGR color image
    params : detection parameters (uses defaults if None)
    max_stars : maximum number of stars to return (brightest first)

    Returns
    -------
    List of ProjectedStar sorted by instrumental magnitude (brightest first).
    hyg_id and hip are set to sequential indices (0, 1, 2, ...) since catalog
    identity is unknown at detection time.
    """
    if params is None:
        params = DetectionParams()

    gray = _to_grayscale(image)
    h, w = gray.shape

    # Step 1: Background subtraction
    bg, noise_map = _estimate_background(
        gray, params.bg_block_size, params.bg_filter_size
    )
    subtracted = gray - bg

    # Step 2: Find peaks
    peaks = _find_peaks(
        subtracted, noise_map,
        sigma_threshold=params.detection_sigma,
        min_peak=params.min_peak_value,
        min_separation=params.min_separation_px,
        psf_sigma=params.psf_sigma,
    )

    if len(peaks) == 0:
        return []

    # Step 3-5: Refine, measure, and filter each source
    stars: list[ProjectedStar] = []
    for i in range(len(peaks)):
        y0, x0 = int(peaks[i, 0]), int(peaks[i, 1])

        # Edge rejection
        if (
            x0 < params.edge_margin
            or x0 >= w - params.edge_margin
            or y0 < params.edge_margin
            or y0 >= h - params.edge_margin
        ):
            continue

        # Centroid refinement
        cy, cx = _refine_centroid(
            gray, bg, y0, x0, params.centroid_radius
        )

        # Shape measurement
        fwhm, ellipticity = _measure_shape(
            subtracted, cy, cx, radius=params.centroid_radius
        )

        # Artifact filtering
        if fwhm < params.min_fwhm or fwhm > params.max_fwhm:
            continue
        if ellipticity > params.max_ellipticity:
            continue

        # Aperture photometry
        flux = _aperture_photometry(
            gray, bg, cy, cx,
            params.aperture_radius,
            params.annulus_inner,
            params.annulus_outer,
        )

        if flux <= 0:
            continue

        # Instrumental magnitude: -2.5 * log10(flux)
        # Use an arbitrary zero point; relative ordering is what matters
        inst_mag = -2.5 * math.log10(flux)

        stars.append(ProjectedStar(
            x=cx,
            y=cy,
            mag=inst_mag,
            hyg_id=len(stars),  # sequential index
            hip=-1,             # unknown until matched
        ))

    # Sort by brightness (lowest instrumental mag = brightest)
    stars.sort(key=lambda s: s.mag)

    # Truncate to max_stars
    stars = stars[:max_stars]

    # Re-index hyg_id to 0..N-1 after filtering
    for i, s in enumerate(stars):
        s.hyg_id = i

    return stars


def detect_and_visualize(
    image: np.ndarray,
    params: DetectionParams | None = None,
    max_stars: int = 200,
) -> tuple[list[ProjectedStar], np.ndarray]:
    """Detect stars and return a debug visualization.

    Returns (stars, debug_image) where debug_image is a BGR image with
    detected stars marked.
    """
    stars = detect_stars(image, params=params, max_stars=max_stars)

    # Create debug overlay
    if image.ndim == 2:
        debug = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    elif image.shape[2] == 4:
        debug = cv2.cvtColor(image, cv2.COLOR_BGRA2BGR)
    else:
        debug = image.copy()

    for i, star in enumerate(stars):
        ix, iy = int(round(star.x)), int(round(star.y))

        # Color by relative brightness in the detected set
        if len(stars) > 1:
            t = i / (len(stars) - 1)  # 0=brightest, 1=faintest
        else:
            t = 0.0
        r = int(255 * (1 - t))
        g = int(255 * (1 - t * 0.5))
        b = int(100 * t)
        color = (b, g, r)  # BGR

        # Circle size scales with brightness
        radius = max(2, int(8 - i * 6 / max(len(stars), 1)))
        cv2.circle(debug, (ix, iy), radius, color, 1, cv2.LINE_AA)

        # Label the brightest stars with their index
        if i < 20:
            cv2.putText(
                debug, str(i), (ix + radius + 2, iy + 3),
                cv2.FONT_HERSHEY_SIMPLEX, 0.35, color, 1, cv2.LINE_AA,
            )

    # HUD
    cv2.putText(
        debug, f"Detected: {len(stars)} stars",
        (10, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 200, 0), 1, cv2.LINE_AA,
    )
    if stars:
        cv2.putText(
            debug,
            f"Mag range: [{stars[0].mag:.1f}, {stars[-1].mag:.1f}]",
            (10, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 200, 0), 1,
            cv2.LINE_AA,
        )

    return stars, debug
