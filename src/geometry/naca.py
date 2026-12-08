"""Standard NACA section geometry, including normal and reflexed five-digit sections."""

from __future__ import annotations

import re

import numpy as np


def parse_naca4(code: str) -> tuple[float, float, float]:
    code = str(code).upper().removeprefix("NACA").strip()
    if len(code) != 4 or not code.isdigit():
        raise ValueError("NACA code must contain exactly four digits, e.g. '2412'.")
    return int(code[0]) / 100, int(code[1]) / 10, int(code[2:]) / 100


def generate_naca4(code: str, n_points: int = 100) -> tuple[np.ndarray, np.ndarray]:
    """Return upper and lower surfaces ordered from leading to trailing edge."""
    if n_points < 2:
        raise ValueError("n_points must be at least 2.")
    camber, position, thickness = parse_naca4(code)
    beta = np.linspace(0, np.pi, n_points)
    x = (1 - np.cos(beta)) / 2
    yt = _four_digit_thickness(x, thickness)
    if camber == 0 or position == 0:
        yc = np.zeros_like(x)
        dyc = np.zeros_like(x)
    else:
        yc = np.where(x < position, camber / position**2 * (2 * position * x - x**2), camber / (1-position)**2 * ((1-2*position) + 2*position*x - x**2))
        dyc = np.where(x < position, 2*camber / position**2 * (position-x), 2*camber / (1-position)**2 * (position-x))
    return offset_surfaces(x, yt, yc, dyc)


def _four_digit_thickness(x, thickness):
    return 5 * thickness * (0.2969 * np.sqrt(x) - 0.1260 * x - 0.3516 * x**2 + 0.2843 * x**3 - 0.1015 * x**4)


def offset_surfaces(x, yt, yc, dyc):
    """Apply half-thickness normal to the mean line on both sides of the chord."""
    theta = np.arctan(dyc)
    upper = np.column_stack((x - yt*np.sin(theta), yc + yt*np.cos(theta)))
    lower = np.column_stack((x + yt*np.sin(theta), yc - yt*np.cos(theta)))
    return upper, lower


def generate_naca5(code, n_points=161):
    """Three-digit mean lines from NASA TM 4741, with the PDAS reflex correction."""
    if not re.fullmatch(r"[0-9][1-5][01][0-9]{2}", code) or n_points < 3 or int(code[-2:]) == 0:
        raise ValueError("Use a standard five-digit designation with positive thickness, e.g. 23012 or 23112.")
    position = int(code[1])
    reflex = code[2] == "1"
    if reflex and position == 1:
        raise ValueError("Standard five-digit reflex mean lines start at 10% chord (e.g. 22112).")
    normal_table = ((.0580, 361.4), (.1260, 51.64), (.2025, 15.957), (.2900, 6.643), (.3910, 3.230))
    reflex_table = ((.130, 51.99), (.217, 15.793), (.318, 6.52), (.441, 3.191))
    r, k1 = reflex_table[position - 2] if reflex else normal_table[position - 1]
    x = (1 - np.cos(np.linspace(0, np.pi, n_points))) / 2
    if reflex:
        k21 = (3 * (r - .05 * position)**2 - r**3) / (1 - r)**3
        factor = np.where(x < r, 1., k21)
        linear = k21 * (1 - r)**3 + r**3
        camber = factor * (x - r)**3 - linear * x + r**3
        slope = 3 * factor * (x - r)**2 - linear
    else:
        camber = np.where(x < r, x * (x * (x - 3*r) + r**2 * (3-r)), r**3 * (1-x))
        slope = np.where(x < r, 3*x * (x - 2*r) + r**2 * (3-r), -r**3)
    scale = k1 * (.15 * int(code[0])) / 1.8
    return offset_surfaces(x, _four_digit_thickness(x, int(code[-2:]) / 100), scale*camber, scale*slope)


def designated_section(value):
    """Resolve one nominal designation, preserving leading zeros and loading suffixes."""
    if not isinstance(value, str):
        raise ValueError("Enter a NACA designation as text to preserve leading zeros.")
    code = value.strip().upper().removeprefix("NACA").strip()
    code = code.translate(str.maketrans("−–‐₀₁₂₃₄₅₆₇₈₉", "---0123456789"))
    if re.fullmatch(r"[0-9]{4}", code):
        if int(code[-2:]) == 0 or (code[0] != "0" and code[1] == "0"):
            raise ValueError("Four-digit cambered sections need an interior camber position and positive thickness.")
        return (*generate_naca4(code, 81), "NACA 4-digit")
    # Bare five-digit mean-line codes keep the five-digit interpretation. A dash
    # explicitly selects the 6-series in ambiguous cases, e.g. 63-012.
    if re.fullmatch(r"[0-9][1-5][01][0-9]{2}", code):
        return (*generate_naca5(code), "NACA 5-digit")
    from src.geometry.naca6 import generate_naca6

    return generate_naca6(code)
