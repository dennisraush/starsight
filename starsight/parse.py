"""HYG v4.2 catalog loader for starsight training pipeline.

Loads the HYG star catalog from its gzipped CSV, filters by magnitude,
and provides a structured NumPy array for fast lookups during synthetic
data generation.
"""

import csv
import gzip
from dataclasses import dataclass
from pathlib import Path

import numpy as np

# Default path relative to project root
_DEFAULT_CATALOG = (
    Path(__file__).resolve().parent.parent
    / "hyg"
    / "data"
    / "hyg"
    / "CURRENT"
    / "hyg_v42.csv.gz"
)

# Structured dtype for the star catalog.
# Using float64 for coordinates (precision matters for astrometry)
# and float32 for everything else.
STAR_DTYPE = np.dtype([
    ("id", np.int32),         # HYG internal ID
    ("hip", np.int32),        # Hipparcos ID (-1 if missing)
    ("ra", np.float64),       # Right ascension in hours [0, 24)
    ("dec", np.float64),      # Declination in degrees [-90, 90]
    ("ra_rad", np.float64),   # RA in radians
    ("dec_rad", np.float64),  # Dec in radians
    ("mag", np.float32),      # Apparent visual magnitude
    ("ci", np.float32),       # B-V color index (NaN if missing)
    ("con", "U3"),            # Constellation abbreviation
])


@dataclass
class StarCatalog:
    """Loaded star catalog with convenience accessors."""

    stars: np.ndarray  # structured array with STAR_DTYPE
    names: dict[int, str]  # HYG id -> proper name (only named stars)
    bayer_flamsteed: dict[int, str]  # HYG id -> Bayer/Flamsteed designation

    @property
    def count(self) -> int:
        return len(self.stars)

    def brighter_than(self, mag_limit: float) -> np.ndarray:
        """Return stars brighter than (<=) the given magnitude."""
        return self.stars[self.stars["mag"] <= mag_limit]

    def with_hip(self) -> np.ndarray:
        """Return only stars that have a Hipparcos ID."""
        return self.stars[self.stars["hip"] >= 0]

    def hip_lookup(self) -> dict[int, int]:
        """Return a mapping from Hipparcos ID to index in self.stars."""
        mask = self.stars["hip"] >= 0
        return {
            int(self.stars["hip"][i]): int(i)
            for i in np.where(mask)[0]
        }

    def cone_search(
        self, ra_rad: float, dec_rad: float, radius_rad: float,
        mag_limit: float | None = None,
    ) -> np.ndarray:
        """Return stars within a cone on the sky.

        Uses the spherical law of cosines for angular distance:
            cos(d) = sin(dec1)*sin(dec2) + cos(dec1)*cos(dec2)*cos(ra1-ra2)

        Parameters
        ----------
        ra_rad, dec_rad : center of cone in radians
        radius_rad : cone radius in radians
        mag_limit : optional magnitude cut (inclusive)
        """
        s = self.stars
        if mag_limit is not None:
            s = s[s["mag"] <= mag_limit]

        cos_dist = (
            np.sin(dec_rad) * np.sin(s["dec_rad"])
            + np.cos(dec_rad) * np.cos(s["dec_rad"])
            * np.cos(ra_rad - s["ra_rad"])
        )
        # Clamp for numerical safety before arccos
        np.clip(cos_dist, -1.0, 1.0, out=cos_dist)
        return s[cos_dist >= np.cos(radius_rad)]


def load(
    path: str | Path | None = None,
    mag_limit: float | None = None,
) -> StarCatalog:
    """Load the HYG v4.2 catalog.

    Parameters
    ----------
    path : path to hyg_v42.csv.gz. Defaults to the bundled copy.
    mag_limit : if set, discard stars fainter than this magnitude.

    Returns
    -------
    StarCatalog with structured numpy array and name dictionaries.
    """
    path = Path(path) if path else _DEFAULT_CATALOG
    if not path.exists():
        raise FileNotFoundError(
            f"HYG catalog not found at {path}. "
            "Clone https://codeberg.org/astronexus/hyg and run git lfs pull, "
            "or download hyg_v42.csv.gz manually."
        )

    rows = []
    names: dict[int, str] = {}
    bayer_flamsteed: dict[int, str] = {}

    with gzip.open(path, "rt") as f:
        reader = csv.DictReader(f)
        for row in reader:
            mag = float(row["mag"]) if row["mag"] else 99.0
            if mag_limit is not None and mag > mag_limit:
                continue

            hyg_id = int(row["id"])
            hip = int(row["hip"]) if row["hip"].strip() else -1
            ra = float(row["ra"]) if row["ra"] else 0.0
            dec = float(row["dec"]) if row["dec"] else 0.0
            ra_rad = float(row["rarad"]) if row["rarad"] else 0.0
            dec_rad = float(row["decrad"]) if row["decrad"] else 0.0
            ci = float(row["ci"]) if row["ci"].strip() else float("nan")
            con = row["con"].strip()

            rows.append((hyg_id, hip, ra, dec, ra_rad, dec_rad, mag, ci, con))

            proper = row["proper"].strip()
            if proper:
                names[hyg_id] = proper
            bf = row["bf"].strip()
            if bf:
                bayer_flamsteed[hyg_id] = bf

    stars = np.array(rows, dtype=STAR_DTYPE)
    # Sort by magnitude (brightest first) — useful for top-N queries
    stars.sort(order="mag")

    return StarCatalog(stars=stars, names=names, bayer_flamsteed=bayer_flamsteed)


if __name__ == "__main__":
    print("Loading HYG v4.2 catalog...")
    catalog = load()
    print(f"  Total stars: {catalog.count:,}")
    print(f"  With HIP ID: {np.sum(catalog.stars['hip'] >= 0):,}")
    print(f"  Named stars: {len(catalog.names):,}")
    print(f"  Bayer/Flamsteed: {len(catalog.bayer_flamsteed):,}")
    print()

    for limit in [6.5, 9.0]:
        subset = catalog.brighter_than(limit)
        print(f"  mag <= {limit}: {len(subset):,} stars")

    print()
    print("Brightest 10 stars:")
    for star in catalog.stars[:10]:
        hyg_id = int(star["id"])
        name = catalog.names.get(hyg_id, catalog.bayer_flamsteed.get(hyg_id, "—"))
        print(
            f"  {name:20s}  mag={star['mag']:+.2f}  "
            f"RA={star['ra']:.4f}h  DEC={star['dec']:+.4f}°  "
            f"HIP={star['hip']}"
        )

    # Quick cone search demo: 5° around Orion's belt (RA~5.6h, DEC~-1.2°)
    import math
    center_ra = 5.6 / 24 * 2 * math.pi   # hours -> radians
    center_dec = math.radians(-1.2)
    radius = math.radians(5.0)
    nearby = catalog.cone_search(center_ra, center_dec, radius, mag_limit=6.0)
    print(f"\nCone search: 5° around Orion's belt (mag<=6.0): {len(nearby)} stars")
    for star in nearby[:8]:
        hyg_id = int(star["id"])
        name = catalog.names.get(hyg_id, catalog.bayer_flamsteed.get(hyg_id, "—"))
        print(f"  {name:20s}  mag={star['mag']:+.2f}")
