"""NACA 6/6A geometry using the public PDAS NACA456 epsilon–psi mapping."""

from functools import lru_cache
from pathlib import Path
import re

import numpy as np

from src.geometry.naca import offset_surfaces


# PDAS nacax.f90, ScaleFactor. Coefficients ascend from t/c through (t/c)^4.
SCALE = {
    "63": (8.1827699, 1.3776209, -.092851684, 7.5942563),
    "64": (4.6535511, 1.038063, -1.5041794, 4.7882784),
    "65": (6.5718716, .49376292, .7319794, 1.9491474),
    "66": (6.7581414, .19253769, .81282621, .85202897),
    "67": (6.627289, .098965859, .96759774, .90537584),
    "63A": (8.1845925, 1.0492569, 1.31150930, 4.4515579),
    "64A": (8.2125018, .76855961, 1.4922345, 3.6130133),
    "65A": (8.2514822, .46569361, 1.50113018, 2.0908904),
}


@lru_cache(maxsize=1)
def _mapping_tables():
    return np.genfromtxt(Path(__file__).with_name("naca6_profiles.csv"), delimiter=",", names=True)


def _mean_line(x, cl, a, modified):
    """Abbott & von Doenhoff 4-26/4-27 and the 6A straight aft mean line."""
    camber, slope = np.zeros_like(x), np.zeros_like(x)
    interior = (x > 0) & (x < 1)
    s = x[interior]
    tail = 1 - s
    if 1 - a < 1e-7:
        factor = cl / (4 * np.pi)
        camber[interior] = -factor * (s * np.log(s) + tail * np.log(tail))
        slope[interior] = factor * (np.log(tail) - np.log(s))
        return camber, slope
    oma = 1 - a
    g = -(a*a * (.5 * np.log(a) - .25) + .25) / oma if a else -.25
    h = g + oma * (.5 * np.log(oma) - .25)
    delta = a - s
    # Both delta*log(abs(delta)) and its quadratic counterpart tend to zero at x=a.
    log_delta = np.log(np.where(delta == 0, 1., np.abs(delta)))
    term = delta**2 * (2 * log_delta - 1) + tail**2 * (1 - 2*np.log(tail))
    factor = cl / (2 * np.pi * (1+a)) * (.97948 if modified else 1.)
    camber[interior] = factor * (.25 * term / oma - s*np.log(s) + g - h*s)
    slope[interior] = factor * ((tail*np.log(tail) - delta*log_delta) / oma - 1 - np.log(s) - h)
    if modified:
        aft = x > .86
        slope[aft] = -.24521 * cl
        camber[aft] = slope[aft] * (x[aft] - 1)
    return camber, slope


def generate_naca6(code):
    match = re.fullmatch(r"(6[3-7]A?)(?:\([0-9]\)|[0-9])?-?([0-9])([0-9]{2})(?:\s+A\s*=\s*(\d*\.?\d+))?", code)
    if not match:
        raise ValueError("Use a standard designation such as 2412, 23012, 63-212, 63(2)-215 or 64A410.")
    family, lift_digit, thickness_digits, loading = match.groups()
    if family not in SCALE:
        raise ValueError("Available profiles are 63–67 and 63A–65A.")
    modified = family.endswith("A")
    a = float(loading) if loading is not None else (.8 if modified else 1.)
    if not 0 <= a <= 1 or (modified and a != .8):
        raise ValueError("Use 0 ≤ a ≤ 1 for classic 6-series. The 6A mean line uses a = 0.8.")
    tc = int(thickness_digits) / 100
    if tc == 0:
        raise ValueError("A section needs positive thickness.")
    table = _mapping_tables()
    scale = np.polynomial.polynomial.polyval(tc, (0., *SCALE[family]))
    phi = np.linspace(0, np.pi, len(table))
    circle = np.exp(scale * table["psi" + family] + 1j*(phi - scale*table["eps" + family]))
    mapped = circle + 1 / circle
    section = (mapped[0] - mapped) / abs(mapped[-1] - mapped[0])
    x, thickness = section.real.copy(), -section.imag.copy()
    x[[0, -1]], thickness[[0, -1]] = [0., 1.], 0.
    if (np.diff(x) <= 0).any() or abs(2*thickness.max() - tc) > .002:
        raise ValueError("The mapped thickness does not reproduce this nominal section. Supply its coordinates.")
    camber, slope = _mean_line(x, int(lift_digit)/10, a, modified)
    upper, lower = offset_surfaces(x, thickness, camber, slope)
    return upper, lower, f"NACA {'6A' if modified else '6'}-series (a={a:g})"
