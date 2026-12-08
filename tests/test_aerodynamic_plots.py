"""Tests for aerodynamic surface-pressure, contour, and polar-overlay visualizations."""

from __future__ import annotations

import struct

import matplotlib
matplotlib.use("Agg")
import numpy as np
import pytest

from src.visualization.aerodynamic_plots import (
    airfoil_geometry,
    independent_polar_overlay,
    surface_pressure_distribution,
)


def _assert_valid_png(path) -> tuple[int, int]:
    assert path.is_file()
    header = path.read_bytes()[:24]
    assert header[:8] == b"\x89PNG\r\n\x1a\n"
    width, height = struct.unpack(">II", header[16:24])
    assert width > 200 and height > 100
    return width, height


def test_surface_pressure_distribution_writes_png_with_contour(tmp_path):
    x = np.linspace(0.0, 1.0, 30)
    cp_upper = -1.2 * np.sin(np.pi * np.sqrt(np.clip(x, 1e-4, 1.0))) + 0.1
    cp_lower = 0.5 * (1.0 - x) - 0.1
    upper = np.column_stack((x, 0.08 * np.sin(np.pi * x)))
    lower = np.column_stack((x, -0.04 * np.sin(np.pi * x)))
    out = tmp_path / "cp_with_contour.png"

    surface_pressure_distribution(
        x, cp_upper, x, cp_lower, out,
        upper_surface=upper, lower_surface=lower,
        title="Test Cp distribution",
    )
    _assert_valid_png(out)


def test_surface_pressure_distribution_rejects_mismatched_or_nonfinite_inputs(tmp_path):
    x = np.linspace(0.0, 1.0, 10)
    with pytest.raises(ValueError, match="matching lengths"):
        surface_pressure_distribution(x, np.zeros(10), x, np.zeros(9), tmp_path / "bad.png")
    with pytest.raises(ValueError, match="both upper_surface and lower_surface"):
        surface_pressure_distribution(
            x, np.zeros(10), x, np.zeros(10), tmp_path / "bad2.png",
            upper_surface=np.column_stack((x, x)),
        )
    bad = x.copy()
    bad[0] = np.nan
    with pytest.raises(ValueError, match="finite"):
        surface_pressure_distribution(bad, np.zeros(10), x, np.zeros(10), tmp_path / "bad3.png")


def test_independent_polar_overlay_writes_three_panel_png(tmp_path):
    alpha = np.linspace(-6.0, 12.0, 19)
    pred = np.column_stack((
        0.11 * alpha + 0.25,
        0.008 + 0.00015 * alpha**2,
        -0.06 - 0.001 * alpha,
    ))
    spread = np.column_stack((
        np.full_like(alpha, 0.015),
        np.full_like(alpha, 0.04),
        np.full_like(alpha, 0.003),
    ))
    exp_lm = {"alpha": np.array([-4.0, 0.0, 4.0, 8.0]), "Cl": np.array([-0.18, 0.26, 0.70, 1.10]),
              "Cm": np.array([-0.055, -0.060, -0.064, -0.068])}
    exp_drg = {"alpha": np.array([-4.0, 0.0, 4.0, 8.0]), "Cd": np.array([0.011, 0.0085, 0.0105, 0.018])}
    out = tmp_path / "polar_overlay.png"

    independent_polar_overlay(
        alpha, pred, out, predicted_spread=spread,
        exp_lift_moment=exp_lm, exp_drag=exp_drg,
    )
    width, height = _assert_valid_png(out)
    assert width > height


def test_independent_polar_overlay_rejects_nonpositive_cd(tmp_path):
    alpha = np.linspace(0.0, 5.0, 6)
    pred = np.column_stack((alpha * 0.1, np.zeros_like(alpha), np.zeros_like(alpha)))
    with pytest.raises(ValueError, match="positive Cd"):
        independent_polar_overlay(alpha, pred, tmp_path / "bad_cd.png")


def test_airfoil_geometry_writes_png(tmp_path):
    theta = np.linspace(0.0, 2.0 * np.pi, 40)
    coords = np.column_stack((0.5 * (1 + np.cos(theta)), 0.06 * np.sin(theta)))
    out = tmp_path / "geom.png"
    airfoil_geometry(coords, out)
    _assert_valid_png(out)
