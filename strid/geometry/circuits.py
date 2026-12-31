"""Circuit geometry from the open ``bacinger/f1-circuits`` GeoJSON (MIT licence).

Provenance: https://github.com/bacinger/f1-circuits (file ``f1-circuits.geojson``,
copied to ``assets/``).  Each circuit is a LineString of WGS84 coordinates tracing the
racing line outline, plus the published lap length in metres.

Limitations (shown in the UI):
* The outline is a mapping-quality trace, not an official FIA survey.
* The start/finish line is taken as the first coordinate of the LineString; it may not
  coincide exactly with the real timing line.
* Pit lanes are not part of the geometry, so pit stops are shown as a PIT badge on the
  car rather than a separate pit-lane path.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from functools import lru_cache

import numpy as np

from strid.config import CIRCUITS_GEOJSON

# dataset CircuitKey (canonical) -> GeoJSON feature id
CIRCUIT_TO_GEOJSON_ID = {
    "Yas Island": "ae-2009", "Melbourne": "au-1953", "Spielberg": "at-1969",
    "Baku": "az-2016", "Sakhir": "bh-2002", "Spa-Francorchamps": "be-1925",
    "Silverstone": "gb-1948", "Montréal": "ca-1978", "Zandvoort": "nl-1948",
    "Budapest": "hu-1986", "Monza": "it-1922", "Suzuka": "jp-1962",
    "Las Vegas": "us-2023", "Mexico City": "mx-1962", "Miami": "us-2022",
    "Monaco": "mc-1929", "Lusail": "qa-2004", "Jeddah": "sa-2021",
    "Marina Bay": "sg-2008", "Barcelona": "es-1991", "São Paulo": "br-1940",
    "Austin": "us-2012", "Shanghai": "cn-2004", "Imola": "it-1953",
    "Madrid": "es-2026",
}


@dataclass
class CircuitGeometry:
    key: str
    name: str
    source: str
    xs: np.ndarray          # metres, local tangent plane, resampled equidistant
    ys: np.ndarray
    cumdist: np.ndarray     # metres from start/finish, len == len(xs)
    length_m: float         # published lap length (or polyline length if unknown)
    approximate: bool       # True when no real outline is available

    def point_at(self, frac: float) -> tuple[float, float]:
        """Position at fraction ``frac`` (0..1) of the lap, linear interpolation."""
        f = float(frac) % 1.0
        d = f * self.cumdist[-1]
        i = int(np.searchsorted(self.cumdist, d, side="right") - 1)
        i = max(0, min(i, len(self.xs) - 2))
        seg = self.cumdist[i + 1] - self.cumdist[i]
        t = 0.0 if seg <= 0 else (d - self.cumdist[i]) / seg
        return (float(self.xs[i] + t * (self.xs[i + 1] - self.xs[i])),
                float(self.ys[i] + t * (self.ys[i + 1] - self.ys[i])))

    def points_at(self, fracs: np.ndarray) -> np.ndarray:
        f = np.mod(np.asarray(fracs, dtype=float), 1.0) * self.cumdist[-1]
        x = np.interp(f, self.cumdist, self.xs)
        y = np.interp(f, self.cumdist, self.ys)
        return np.stack([x, y], axis=-1)

    def heading_at(self, frac: float) -> float:
        a = self.point_at(frac)
        b = self.point_at(frac + 0.002)
        return float(np.arctan2(b[1] - a[1], b[0] - a[0]))

    @property
    def bounds(self):
        return float(self.xs.min()), float(self.xs.max()), float(self.ys.min()), float(self.ys.max())


def _resample(x: np.ndarray, y: np.ndarray, n: int = 1200):
    # close the loop
    if np.hypot(x[0] - x[-1], y[0] - y[-1]) > 1.0:
        x = np.append(x, x[0])
        y = np.append(y, y[0])
    seg = np.hypot(np.diff(x), np.diff(y))
    cum = np.concatenate([[0.0], np.cumsum(seg)])
    target = np.linspace(0.0, cum[-1], n)
    return np.interp(target, cum, x), np.interp(target, cum, y), target


@lru_cache(maxsize=1)
def _features() -> dict:
    if not CIRCUITS_GEOJSON.exists():
        return {}
    data = json.loads(CIRCUITS_GEOJSON.read_text(encoding="utf-8"))
    return {f["properties"]["id"]: f for f in data.get("features", [])}


def _fallback(key: str) -> CircuitGeometry:
    """Clearly-labelled schematic (rounded rectangle) when no outline is available."""
    t = np.linspace(0, 2 * np.pi, 400)
    a, b, p = 1500.0, 700.0, 6.0
    x = a * np.sign(np.cos(t)) * np.abs(np.cos(t)) ** (2 / p)
    y = b * np.sign(np.sin(t)) * np.abs(np.sin(t)) ** (2 / p)
    xs, ys, cum = _resample(x, y)
    return CircuitGeometry(key, f"{key} (schematic)", "SCHEMATIC - no outline available",
                           xs, ys, cum, float(cum[-1]), True)


@lru_cache(maxsize=64)
def get_circuit(circuit_key: str) -> CircuitGeometry:
    fid = CIRCUIT_TO_GEOJSON_ID.get(circuit_key)
    feat = _features().get(fid) if fid else None
    if feat is None:
        return _fallback(circuit_key)
    coords = np.asarray(feat["geometry"]["coordinates"], dtype=float)
    lon, lat = coords[:, 0], coords[:, 1]
    lat0 = np.deg2rad(lat.mean())
    r = 6_371_000.0
    x = np.deg2rad(lon - lon.mean()) * r * np.cos(lat0)
    y = np.deg2rad(lat - lat.mean()) * r
    xs, ys, cum = _resample(x, y)
    length = float(feat["properties"].get("length") or cum[-1])
    return CircuitGeometry(
        key=circuit_key,
        name=str(feat["properties"].get("Name", circuit_key)),
        source=f"bacinger/f1-circuits GeoJSON ({fid}), MIT licence",
        xs=xs, ys=ys, cumdist=cum, length_m=length, approximate=False,
    )
