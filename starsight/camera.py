"""Synthetic star field camera simulator.

Generates realistic synthetic images of the night sky by:
1. Sampling a random camera orientation (RA, DEC, roll, FOV)
2. Projecting catalog stars through a gnomonic (tangent-plane) projection
3. Applying optional Brown-Conrady lens distortion
4. Rendering stars as Gaussian PSFs with magnitude-scaled brightness
5. Adding noise (background, read noise, positional jitter)

The debug mode overlays star names and crosshairs for visual verification.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import cv2
import numpy as np

from . import parse


@dataclass
class CameraParams:
    """Full description of a synthetic camera's state."""

    ra_rad: float       # Boresight right ascension (radians)
    dec_rad: float      # Boresight declination (radians)
    roll_rad: float     # Camera roll around boresight (radians)
    fov_deg: float      # Horizontal field of view (degrees)
    width: int          # Image width in pixels
    height: int         # Image height in pixels
    k1: float = 0.0     # Brown-Conrady radial distortion coefficient
    k2: float = 0.0     # Brown-Conrady radial distortion coefficient

    @property
    def fov_rad(self) -> float:
        return math.radians(self.fov_deg)

    @property
    def focal_length(self) -> float:
        """Focal length in pixels (from horizontal FOV and image width)."""
        return (self.width / 2) / math.tan(self.fov_rad / 2)


@dataclass
class ProjectedStar:
    """A catalog star projected into image coordinates."""

    x: float            # Pixel x (column)
    y: float            # Pixel y (row)
    mag: float          # Apparent magnitude
    hyg_id: int         # HYG catalog ID
    hip: int            # Hipparcos ID (-1 if none)


@dataclass
class SyntheticImage:
    """Output of the camera simulator."""

    image: np.ndarray | None            # HxW uint8 or HxWx3 uint8, None if projection-only
    stars: list[ProjectedStar]          # Stars visible in the frame
    params: CameraParams                # Camera parameters used
    mag_limit: float                    # Limiting magnitude applied


def random_params(
    rng: np.random.Generator | None = None,
    fov_range: tuple[float, float] = (15.0, 90.0),
    width: int = 1280,
    height: int = 960,
    distortion: bool = True,
) -> CameraParams:
    """Sample random camera parameters.

    RA is uniform in [0, 2pi).
    DEC is drawn so pointings are uniform on the sphere (cos-weighted).
    Roll is uniform in [0, 2pi).
    FOV is log-uniform over fov_range (degrees).
    """
    rng = rng or np.random.default_rng()

    ra = rng.uniform(0, 2 * math.pi)
    dec = math.asin(rng.uniform(-1, 1))  # uniform on sphere
    roll = rng.uniform(0, 2 * math.pi)

    # Log-uniform FOV
    log_lo, log_hi = math.log(fov_range[0]), math.log(fov_range[1])
    fov_deg = math.exp(rng.uniform(log_lo, log_hi))

    # Distortion: mild for narrow FOV, stronger for wide
    if distortion:
        strength = fov_deg / 90.0  # scale with FOV
        k1 = rng.normal(0, 0.05 * strength)
        k2 = rng.normal(0, 0.01 * strength)
    else:
        k1, k2 = 0.0, 0.0

    return CameraParams(
        ra_rad=ra, dec_rad=dec, roll_rad=roll,
        fov_deg=fov_deg, width=width, height=height,
        k1=k1, k2=k2,
    )


def _rotation_matrix(ra: float, dec: float, roll: float) -> np.ndarray:
    """Build the world-to-camera rotation matrix.

    Transforms from equatorial unit vectors to camera frame where:
    - Z points along the boresight (toward RA, DEC)
    - X points right in the image
    - Y points down in the image

    The rotation is: R_roll @ R_dec @ R_ra
    """
    # Rotation about Z by -RA (align RA with X-Z plane)
    ca, sa = math.cos(ra), math.sin(ra)
    R_ra = np.array([
        [ ca, sa, 0],
        [-sa, ca, 0],
        [  0,  0, 1],
    ])

    # Rotation about Y by -(pi/2 - DEC) to tilt boresight to DEC
    # This brings the Z axis from the pole to the DEC circle
    tilt = math.pi / 2 - dec
    ct, st = math.cos(tilt), math.sin(tilt)
    R_dec = np.array([
        [ct, 0, -st],
        [ 0, 1,   0],
        [st, 0,  ct],
    ])

    # Roll about the boresight (Z axis)
    cr, sr = math.cos(roll), math.sin(roll)
    R_roll = np.array([
        [ cr, sr, 0],
        [-sr, cr, 0],
        [  0,  0, 1],
    ])

    return R_roll @ R_dec @ R_ra


def _equatorial_to_cartesian(ra_rad: np.ndarray, dec_rad: np.ndarray) -> np.ndarray:
    """Convert RA/DEC (radians) to unit vectors on the celestial sphere.

    Returns array of shape (N, 3).
    """
    cos_dec = np.cos(dec_rad)
    return np.column_stack([
        cos_dec * np.cos(ra_rad),
        cos_dec * np.sin(ra_rad),
        np.sin(dec_rad),
    ])


def _apply_distortion(x: np.ndarray, y: np.ndarray, k1: float, k2: float) -> tuple[np.ndarray, np.ndarray]:
    """Apply Brown-Conrady radial distortion.

    x, y are normalized coordinates (relative to optical center, divided by focal length).
    """
    r2 = x * x + y * y
    radial = 1 + k1 * r2 + k2 * r2 * r2
    return x * radial, y * radial


def project_stars(
    catalog: parse.StarCatalog,
    params: CameraParams,
    mag_limit: float,
    jitter_px: float = 0.0,
    rng: np.random.Generator | None = None,
) -> list[ProjectedStar]:
    """Project catalog stars through the camera model.

    Steps:
    1. Cone search to get candidate stars near the boresight
    2. Transform to camera frame via rotation matrix
    3. Gnomonic projection (tangent plane)
    4. Apply lens distortion
    5. Convert to pixel coordinates
    6. Filter to stars within image bounds
    """
    rng = rng or np.random.default_rng()

    # Cone search radius: half the diagonal FOV plus margin
    diag_fov = params.fov_deg * math.sqrt(
        1 + (params.height / params.width) ** 2
    )
    search_radius = math.radians(diag_fov / 2 * 1.2)  # 20% margin

    candidates = catalog.cone_search(
        params.ra_rad, params.dec_rad, search_radius, mag_limit=mag_limit,
    )
    if len(candidates) == 0:
        return []

    # Convert to Cartesian unit vectors
    xyz = _equatorial_to_cartesian(candidates["ra_rad"], candidates["dec_rad"])

    # Rotate to camera frame
    R = _rotation_matrix(params.ra_rad, params.dec_rad, params.roll_rad)
    cam = (R @ xyz.T).T  # (N, 3) in camera frame

    # Only keep stars in front of the camera (z > 0)
    in_front = cam[:, 2] > 0
    cam = cam[in_front]
    candidates = candidates[in_front]

    if len(cam) == 0:
        return []

    # Gnomonic projection: (x, y) = (X/Z, Y/Z) in focal-length units
    gx = cam[:, 0] / cam[:, 2]
    gy = cam[:, 1] / cam[:, 2]

    # Apply distortion
    if params.k1 != 0 or params.k2 != 0:
        gx, gy = _apply_distortion(gx, gy, params.k1, params.k2)

    # Convert to pixel coordinates
    f = params.focal_length
    cx, cy = params.width / 2, params.height / 2
    px = gx * f + cx
    py = gy * f + cy

    # Add positional jitter
    if jitter_px > 0:
        px += rng.normal(0, jitter_px, size=len(px))
        py += rng.normal(0, jitter_px, size=len(py))

    # Filter to image bounds (with small margin for PSF tails)
    margin = 5
    in_bounds = (
        (px >= -margin) & (px < params.width + margin)
        & (py >= -margin) & (py < params.height + margin)
    )

    result = []
    for i in np.where(in_bounds)[0]:
        result.append(ProjectedStar(
            x=float(px[i]),
            y=float(py[i]),
            mag=float(candidates[i]["mag"]),
            hyg_id=int(candidates[i]["id"]),
            hip=int(candidates[i]["hip"]),
        ))

    return result


def _mag_to_flux(mag: float, zero_point: float = 0.0) -> float:
    """Convert magnitude to relative flux. Brighter = larger flux."""
    return 10 ** (-0.4 * (mag - zero_point))


def render(
    stars: list[ProjectedStar],
    params: CameraParams,
    psf_sigma: float = 1.5,
    background: float = 20.0,
    noise_sigma: float = 5.0,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """Render projected stars into a synthetic grayscale image.

    Stars are drawn as Gaussian PSFs with magnitude-scaled peak intensity.
    Background and read noise are added.

    The flux scaling is calibrated so that a mag-0 star produces a peak
    intensity of ~220 (near but not at saturation), and stars ~5 magnitudes
    fainter are still visible above typical noise levels.
    """
    rng = rng or np.random.default_rng()

    image = np.full((params.height, params.width), background, dtype=np.float64)

    # Calibrate: we want mag=0 → peak ≈ 220, mag=5 → peak ≈ 2.2
    # flux = 10^(-0.4 * mag), so mag=0 → flux=1, mag=5 → flux=0.01
    # With gain=220: peak(mag=0) = 220, peak(mag=5) = 2.2
    gain = 220.0
    max_peak = 255 - background

    # Draw each star as a small Gaussian patch
    patch_radius = int(math.ceil(psf_sigma * 4))
    for star in stars:
        flux = _mag_to_flux(star.mag, zero_point=0.0)
        peak = min(flux * gain, max_peak)
        if peak < 0.5:
            continue

        ix, iy = int(round(star.x)), int(round(star.y))
        x0 = max(ix - patch_radius, 0)
        x1 = min(ix + patch_radius + 1, params.width)
        y0 = max(iy - patch_radius, 0)
        y1 = min(iy + patch_radius + 1, params.height)

        if x0 >= x1 or y0 >= y1:
            continue

        # Sub-pixel offset for the Gaussian center
        yy, xx = np.mgrid[y0:y1, x0:x1]
        dist2 = (xx - star.x) ** 2 + (yy - star.y) ** 2
        psf = peak * np.exp(-dist2 / (2 * psf_sigma ** 2))
        image[y0:y1, x0:x1] += psf

    # Add Gaussian read noise
    if noise_sigma > 0:
        image += rng.normal(0, noise_sigma, size=image.shape)

    return np.clip(image, 0, 255).astype(np.uint8)


def render_debug(
    stars: list[ProjectedStar],
    params: CameraParams,
    catalog: parse.StarCatalog,
    base_image: np.ndarray | None = None,
    psf_sigma: float = 1.5,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """Render a debug image with star labels and crosshairs.

    If base_image is None, renders a clean star field first.
    Returns a BGR color image.
    """
    if base_image is None:
        base_image = render(stars, params, psf_sigma=psf_sigma, rng=rng)

    # Convert grayscale to BGR for colored annotations
    if base_image.ndim == 2:
        debug = cv2.cvtColor(base_image, cv2.COLOR_GRAY2BGR)
    else:
        debug = base_image.copy()

    for star in stars:
        ix, iy = int(round(star.x)), int(round(star.y))
        if not (0 <= ix < params.width and 0 <= iy < params.height):
            continue

        # Color by magnitude: bright stars yellow, faint stars dim blue
        brightness = max(0, min(255, int(200 - star.mag * 30)))
        color = (brightness // 2, brightness, brightness)  # BGR: yellowish

        # Crosshair size scales with brightness
        size = max(3, int(8 - star.mag))
        cv2.drawMarker(debug, (ix, iy), color, cv2.MARKER_CROSS, size, 1)

        # Label: prefer proper name, then Bayer/Flamsteed, then HIP ID
        label = ""
        hyg_id = star.hyg_id
        if hyg_id in catalog.names:
            label = catalog.names[hyg_id]
        elif hyg_id in catalog.bayer_flamsteed:
            label = catalog.bayer_flamsteed[hyg_id]
        elif star.hip > 0 and star.mag < 5.0:
            label = f"HIP {star.hip}"

        if label:
            font_scale = max(0.3, 0.5 - star.mag * 0.03)
            cv2.putText(
                debug, label, (ix + size + 2, iy + 3),
                cv2.FONT_HERSHEY_SIMPLEX, font_scale, color, 1,
                cv2.LINE_AA,
            )

    # HUD: camera params in top-left corner
    ra_deg = math.degrees(params.ra_rad)
    dec_deg = math.degrees(params.dec_rad)
    roll_deg = math.degrees(params.roll_rad)
    lines = [
        f"RA={ra_deg:.2f}deg  DEC={dec_deg:+.2f}deg  Roll={roll_deg:.1f}deg",
        f"FOV={params.fov_deg:.1f}deg  {params.width}x{params.height}",
        f"Stars: {len(stars)}",
    ]
    for i, line in enumerate(lines):
        cv2.putText(
            debug, line, (10, 20 + i * 18),
            cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 200, 0), 1, cv2.LINE_AA,
        )

    return debug


def auto_mag_limit(fov_deg: float) -> float:
    """Choose a limiting magnitude based on FOV.

    Wider FOV → brighter limit (fewer, brighter stars).
    Narrow FOV → deeper limit (can see fainter stars).
    """
    if fov_deg > 60:
        return 5.5
    elif fov_deg > 20:
        return 6.5
    elif fov_deg > 5:
        return 8.0
    else:
        return 9.5


def project_scene(
    catalog: parse.StarCatalog,
    params: CameraParams | None = None,
    mag_limit: float | None = None,
    jitter_px: float = 1.0,
    rng: np.random.Generator | None = None,
) -> SyntheticImage:
    """Project catalog stars through a camera model (no rendering).

    This is the fast path for training data generation — it returns a
    SyntheticImage with image=None, containing only the projected star list
    and camera parameters.
    """
    rng = rng or np.random.default_rng()

    if params is None:
        params = random_params(rng=rng)
    if mag_limit is None:
        mag_limit = auto_mag_limit(params.fov_deg)

    stars = project_stars(catalog, params, mag_limit, jitter_px=jitter_px, rng=rng)

    return SyntheticImage(image=None, stars=stars, params=params, mag_limit=mag_limit)


def generate(
    catalog: parse.StarCatalog,
    params: CameraParams | None = None,
    mag_limit: float | None = None,
    jitter_px: float = 1.0,
    debug: bool = False,
    rng: np.random.Generator | None = None,
) -> SyntheticImage:
    """Generate a complete synthetic star field image.

    Parameters
    ----------
    catalog : loaded star catalog
    params : camera parameters (random if None)
    mag_limit : limiting magnitude (auto-calculated from FOV if None)
    jitter_px : positional jitter in pixels
    debug : if True, returns a labeled debug image instead of raw
    rng : random number generator

    Returns
    -------
    SyntheticImage with the rendered image and projected star list.
    """
    rng = rng or np.random.default_rng()

    if params is None:
        params = random_params(rng=rng)
    if mag_limit is None:
        mag_limit = auto_mag_limit(params.fov_deg)

    stars = project_stars(catalog, params, mag_limit, jitter_px=jitter_px, rng=rng)

    if debug:
        image = render_debug(stars, params, catalog, rng=rng)
    else:
        image = render(stars, params, rng=rng)

    return SyntheticImage(image=image, stars=stars, params=params, mag_limit=mag_limit)


if __name__ == "__main__":
    import sys
    import time

    print("Loading catalog...")
    t0 = time.time()
    catalog = parse.load()
    print(f"  Loaded {catalog.count:,} stars in {time.time() - t0:.1f}s")

    seed = int(sys.argv[1]) if len(sys.argv) > 1 else None
    rng = np.random.default_rng(seed)

    # Generate a few debug images with different FOVs
    fovs = [10.0, 30.0, 70.0]
    for fov in fovs:
        params = random_params(rng=rng, fov_range=(fov, fov), distortion=False)
        result = generate(catalog, params=params, debug=True, rng=rng)
        fname = f"debug_fov{int(fov)}.png"
        cv2.imwrite(fname, result.image)
        print(
            f"  {fname}: FOV={result.params.fov_deg:.1f}° "
            f"RA={math.degrees(result.params.ra_rad):.1f}° "
            f"DEC={math.degrees(result.params.dec_rad):+.1f}° "
            f"stars={len(result.stars)} mag_limit={result.mag_limit}"
        )

    # Also generate one fully random
    result = generate(catalog, debug=True, rng=rng)
    fname = "debug_random.png"
    cv2.imwrite(fname, result.image)
    print(
        f"  {fname}: FOV={result.params.fov_deg:.1f}° "
        f"RA={math.degrees(result.params.ra_rad):.1f}° "
        f"DEC={math.degrees(result.params.dec_rad):+.1f}° "
        f"stars={len(result.stars)} mag_limit={result.mag_limit}"
    )

    print("\nDone! Check the debug_*.png files.")
