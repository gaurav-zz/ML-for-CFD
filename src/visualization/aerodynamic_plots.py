"""Plots specific to aerodynamic coefficient, surface-pressure, and polar analysis."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from .plots import _save

# Validated colorblind-safe categorical slots (OKLab Delta E >= 8 on light surface).
SERIES_BLUE = "#2a78d6"
SERIES_ORANGE = "#eb6834"
SERIES_AQUA = "#1baf7a"
TEXT_PRIMARY = "#0b0b0b"
TEXT_SECONDARY = "#52514e"


def _finite_1d(values, name: str) -> np.ndarray:
    array = np.asarray(values, dtype=float)
    if array.ndim != 1 or array.size < 2 or not np.isfinite(array).all():
        raise ValueError(f"{name} must be a finite 1D array with at least two points.")
    return array


def coefficient_vs_alpha(frame, coefficient: str, path: str | Path, group_column: str | None = None) -> None:
    fig, ax = plt.subplots(figsize=(7, 5))
    if group_column and group_column in frame:
        for _, group in frame.groupby(group_column):
            ax.plot(group["Alpha"], group[coefficient], alpha=.35)
    else:
        ax.scatter(frame["Alpha"], frame[coefficient], s=8, alpha=.3)
    ax.set(title=f"{coefficient} vs angle of attack", xlabel="Angle of attack, Alpha (deg)", ylabel=coefficient)
    ax.grid(alpha=.25)
    _save(fig, path)


def airfoil_geometry(coordinates, path: str | Path) -> None:
    fig, ax = plt.subplots(figsize=(8, 3))
    ax.plot(coordinates[:, 0], coordinates[:, 1], color=SERIES_BLUE, linewidth=2.0)
    ax.set(title="Airfoil geometry", xlabel="x/c", ylabel="y/c", aspect="equal")
    ax.grid(alpha=.25)
    _save(fig, path)


def surface_pressure_distribution(
    x_upper,
    cp_upper,
    x_lower,
    cp_lower,
    path: str | Path,
    *,
    upper_surface=None,
    lower_surface=None,
    title: str = "Surface pressure distribution",
) -> None:
    """Plot upper/lower surface Cp vs x/c with aerodynamic inverted -Cp axis.

    When ``upper_surface`` and ``lower_surface`` (n, 2) coordinate arrays are
    supplied, a synchronized lower subplot renders the physical airfoil contour
    on the identical chordwise axis.
    """
    xu, cpu = _finite_1d(x_upper, "x_upper"), _finite_1d(cp_upper, "cp_upper")
    xl, cpl = _finite_1d(x_lower, "x_lower"), _finite_1d(cp_lower, "cp_lower")
    if xu.shape != cpu.shape or xl.shape != cpl.shape:
        raise ValueError("Chordwise stations and Cp arrays must have matching lengths per surface.")
    with_contour = upper_surface is not None and lower_surface is not None
    if (upper_surface is None) != (lower_surface is None):
        raise ValueError("Supply both upper_surface and lower_surface or neither.")

    if with_contour:
        up = np.asarray(upper_surface, dtype=float)
        lo = np.asarray(lower_surface, dtype=float)
        if up.ndim != 2 or up.shape[1] != 2 or lo.ndim != 2 or lo.shape[1] != 2:
            raise ValueError("Surface contours must be two-column (x/c, y/c) arrays.")
        if not (np.isfinite(up).all() and np.isfinite(lo).all()):
            raise ValueError("Surface contours must contain finite coordinates.")
        fig, (ax_cp, ax_geo) = plt.subplots(
            2, 1, figsize=(7.5, 5.8), sharex=True, gridspec_kw={"height_ratios": [3.0, 1.15]},
        )
    else:
        fig, ax_cp = plt.subplots(figsize=(7.5, 4.4))
        ax_geo = None

    ax_cp.plot(xu, cpu, color=SERIES_BLUE, linewidth=2.0, label="Upper (suction) surface")
    ax_cp.plot(xl, cpl, color=SERIES_ORANGE, linewidth=2.0, linestyle="--", label="Lower (pressure) surface")
    ax_cp.axhline(0.0, color=TEXT_SECONDARY, linewidth=0.8, alpha=0.5)
    ax_cp.invert_yaxis()
    ax_cp.set_ylabel("Pressure coefficient, $C_p$ (inverted)", color=TEXT_PRIMARY)
    ax_cp.set_title(title, color=TEXT_PRIMARY, fontsize=11, fontweight="bold")
    ax_cp.legend(frameon=False, loc="best")
    ax_cp.grid(alpha=0.22)

    if ax_geo is not None:
        ax_geo.plot(up[:, 0], up[:, 1], color=SERIES_BLUE, linewidth=1.8, label="Upper contour")
        ax_geo.plot(lo[:, 0], lo[:, 1], color=SERIES_ORANGE, linewidth=1.8, label="Lower contour")
        ax_geo.set_xlabel("Chordwise station, $x/c$", color=TEXT_PRIMARY)
        ax_geo.set_ylabel("$y/c$", color=TEXT_PRIMARY)
        ax_geo.set_aspect("equal", adjustable="datalim")
        ax_geo.grid(alpha=0.22)
    else:
        ax_cp.set_xlabel("Chordwise station, $x/c$", color=TEXT_PRIMARY)

    _save(fig, path)


def independent_polar_overlay(
    alpha_deg,
    predicted_mean,
    path: str | Path,
    *,
    predicted_spread=None,
    exp_lift_moment: dict[str, np.ndarray] | None = None,
    exp_drag: dict[str, np.ndarray] | None = None,
    title: str = "ML surrogate vs independent wind-tunnel polars",
) -> None:
    """Plot three-panel Cl, Cd, Cm polars comparing surrogate predictions with reference data."""
    alpha = _finite_1d(alpha_deg, "alpha_deg")
    pred = np.asarray(predicted_mean, dtype=float)
    if pred.shape != (alpha.size, 3) or not np.isfinite(pred).all() or (pred[:, 1] <= 0).any():
        raise ValueError("predicted_mean must be finite (n, 3) physical [Cl, Cd, Cm] with positive Cd.")
    spread = None
    if predicted_spread is not None:
        spread = np.asarray(predicted_spread, dtype=float)
        if spread.shape != pred.shape or not np.isfinite(spread).all() or (spread < 0).any():
            raise ValueError("predicted_spread must be nonnegative finite (n, 3) in [Cl, log(Cd), Cm].")

    fig, axes = plt.subplots(1, 3, figsize=(12.0, 4.0))
    labels = ("Lift coefficient, $C_L$", "Drag coefficient, $C_D$", "Pitching moment, $C_M$")
    for idx, (ax, ylabel) in enumerate(zip(axes, labels)):
        ax.plot(alpha, pred[:, idx], color=SERIES_BLUE, linewidth=2.0, label="ML surrogate (3-seed ensemble)")
        if spread is not None:
            if idx == 1:
                low = pred[:, 1] * np.exp(-spread[:, 1])
                high = pred[:, 1] * np.exp(spread[:, 1])
            else:
                low = pred[:, idx] - spread[:, idx]
                high = pred[:, idx] + spread[:, idx]
            ax.fill_between(alpha, low, high, color=SERIES_BLUE, alpha=0.18, label="Ensemble $\\pm 1\\sigma$ spread")
        ax.set_xlabel("Angle of attack, $\\alpha$ (deg)", color=TEXT_PRIMARY)
        ax.set_ylabel(ylabel, color=TEXT_PRIMARY)
        ax.grid(alpha=0.22)

    if exp_lift_moment is not None:
        a_lm = _finite_1d(exp_lift_moment["alpha"], "exp_lift_moment.alpha")
        cl_exp = _finite_1d(exp_lift_moment["Cl"], "exp_lift_moment.Cl")
        axes[0].scatter(
            a_lm, cl_exp, s=22, facecolor="white", edgecolor=SERIES_ORANGE,
            linewidth=1.4, zorder=4, label="Independent experiment",
        )
        if "Cm" in exp_lift_moment and exp_lift_moment["Cm"] is not None:
            cm_exp = _finite_1d(exp_lift_moment["Cm"], "exp_lift_moment.Cm")
            axes[2].scatter(
                a_lm, cm_exp, s=22, facecolor="white", edgecolor=SERIES_ORANGE,
                linewidth=1.4, zorder=4, label="Independent experiment",
            )

    if exp_drag is not None:
        a_d = _finite_1d(exp_drag["alpha"], "exp_drag.alpha")
        cd_exp = _finite_1d(exp_drag["Cd"], "exp_drag.Cd")
        axes[1].scatter(
            a_d, cd_exp, s=24, facecolor="white", edgecolor=SERIES_ORANGE,
            linewidth=1.4, zorder=4, label="Independent wake-rake $C_D$",
        )

    for ax in axes:
        ax.legend(frameon=False, fontsize=8, loc="best")
    fig.suptitle(title, color=TEXT_PRIMARY, fontsize=11.5, fontweight="bold", y=1.02)
    _save(fig, path)
