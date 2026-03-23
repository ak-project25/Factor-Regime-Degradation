"""
plotting.py — Visualisation utilities for tbre26_vdyn.

Functions:
    plot_gg_envelope(df)         GG scatter + convex hull per speed
    plot_tyre_curves(tyre)       Pure Fy0 vs alpha, Fx0 vs kappa
    plot_load_transfer(df, Vx)   Fz per wheel vs lateral acceleration
    plot_residual_history(...)   Newton residual convergence
"""
from __future__ import annotations

from typing import List, Optional, Sequence

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.cm as cm
from scipy.spatial import ConvexHull

from .tyre import Tyre
from .params import TyreParams


# ─────────────────────────────────────────────────────────────────────────────

def plot_gg_envelope(
    df: pd.DataFrame,
    vx_list: Optional[Sequence[float]] = None,
    ax: Optional[plt.Axes] = None,
    title: str = "TBRe26 GG Envelope",
    converged_only: bool = True,
) -> plt.Figure:
    """Plot GG scatter (Ay vs Ax) with convex hull envelope per speed.

    Parameters
    ----------
    df            : DataFrame from GGSweep.run()
    vx_list       : speeds to plot (default: all unique Vx in df)
    ax            : existing Axes; if None, a new figure is created
    title         : plot title
    converged_only: if True, only plot converged solutions

    Returns
    -------
    matplotlib Figure
    """
    if vx_list is None:
        vx_list = sorted(df["Vx"].unique())

    if ax is None:
        fig, ax = plt.subplots(figsize=(8, 8))
    else:
        fig = ax.get_figure()

    colours = cm.viridis(np.linspace(0.2, 0.9, len(vx_list)))

    for colour, Vx in zip(colours, vx_list):
        sub = df[df["Vx"] == Vx]
        if converged_only:
            sub = sub[sub["converged"]]
        if sub.empty:
            continue

        ax.scatter(sub["Ay"], sub["Ax"], s=6, color=colour, alpha=0.5, label=f"_")

        # Convex hull outline
        pts = sub[["Ay", "Ax"]].values
        if len(pts) >= 3:
            try:
                hull = ConvexHull(pts)
                hull_pts = pts[np.append(hull.vertices, hull.vertices[0])]
                ax.plot(hull_pts[:, 0], hull_pts[:, 1], color=colour,
                        linewidth=2, label=f"Vx={Vx:.0f} m/s")
            except Exception:
                ax.plot(pts[:, 0], pts[:, 1], color=colour,
                        linewidth=2, label=f"Vx={Vx:.0f} m/s")

    ax.axhline(0, color="k", linewidth=0.5)
    ax.axvline(0, color="k", linewidth=0.5)
    ax.set_xlabel("Ay  [m/s²]  (positive = left)")
    ax.set_ylabel("Ax  [m/s²]  (positive = forward)")
    ax.set_title(title)
    ax.legend(loc="upper right")
    ax.set_aspect("equal")
    ax.grid(True, linestyle="--", alpha=0.4)
    fig.tight_layout()
    return fig


def plot_tyre_curves(
    tyre: Tyre,
    Fz_list: Sequence[float] = (500.0, 1000.0, 1500.0),
    alpha_range: Optional[np.ndarray] = None,
    kappa_range: Optional[np.ndarray] = None,
) -> plt.Figure:
    """Plot pure Fy0 vs alpha and Fx0 vs kappa curves.

    Parameters
    ----------
    tyre        : Tyre instance
    Fz_list     : normal loads to plot [N]
    alpha_range : slip angle sweep [rad]
    kappa_range : longitudinal slip sweep [-]

    Returns
    -------
    matplotlib Figure
    """
    if alpha_range is None:
        alpha_range = np.linspace(-0.35, 0.35, 200)
    if kappa_range is None:
        kappa_range = np.linspace(-0.35, 0.35, 200)

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    colours = cm.plasma(np.linspace(0.2, 0.85, len(Fz_list)))

    # ── Left: Fy0 vs alpha ────────────────────────────────────────────────────
    ax = axes[0]
    for colour, Fz in zip(colours, Fz_list):
        Fy = tyre.Fy0(alpha_range, Fz)
        ax.plot(np.degrees(alpha_range), Fy, color=colour, label=f"Fz={Fz:.0f} N")
    ax.axhline(0, color="k", linewidth=0.5)
    ax.axvline(0, color="k", linewidth=0.5)
    ax.set_xlabel("Slip angle α  [deg]")
    ax.set_ylabel("Pure lateral force Fy0  [N]")
    ax.set_title("MF5.2 — Pure Lateral")
    ax.legend()
    ax.grid(True, linestyle="--", alpha=0.4)

    # ── Right: Fx0 vs kappa ───────────────────────────────────────────────────
    ax = axes[1]
    for colour, Fz in zip(colours, Fz_list):
        Fx = tyre.Fx0(kappa_range, Fz)
        ax.plot(kappa_range, Fx, color=colour, label=f"Fz={Fz:.0f} N")
    ax.axhline(0, color="k", linewidth=0.5)
    ax.axvline(0, color="k", linewidth=0.5)
    ax.set_xlabel("Longitudinal slip κ  [−]")
    ax.set_ylabel("Pure longitudinal force Fx0  [N]")
    ax.set_title("MF5.2 — Pure Longitudinal")
    ax.legend()
    ax.grid(True, linestyle="--", alpha=0.4)

    fig.suptitle("TBRe26 Tyre Model (Pacejka MF5.2)", fontsize=13)
    fig.tight_layout()
    return fig


def plot_combined_slip(
    tyre: Tyre,
    Fz: float = 1000.0,
    kappa_levels: Sequence[float] = (0.0, 0.05, 0.10, 0.20),
    alpha_range: Optional[np.ndarray] = None,
) -> plt.Figure:
    """Plot Fy vs alpha for different kappa levels (combined slip)."""
    if alpha_range is None:
        alpha_range = np.linspace(-0.35, 0.35, 200)

    fig, ax = plt.subplots(figsize=(8, 5))
    colours = cm.cool(np.linspace(0.0, 1.0, len(kappa_levels)))

    for colour, kappa in zip(colours, kappa_levels):
        Fy = tyre.Fy(kappa, alpha_range, Fz)
        ax.plot(np.degrees(alpha_range), Fy, color=colour, label=f"κ={kappa:.2f}")

    ax.axhline(0, color="k", linewidth=0.5)
    ax.set_xlabel("Slip angle α  [deg]")
    ax.set_ylabel("Combined lateral force Fy  [N]")
    ax.set_title(f"MF5.2 Combined Slip — Fz={Fz:.0f} N")
    ax.legend(title="Longitudinal slip κ")
    ax.grid(True, linestyle="--", alpha=0.4)
    fig.tight_layout()
    return fig


def plot_load_transfer(
    df: pd.DataFrame,
    Vx: float,
    ax: Optional[plt.Axes] = None,
) -> plt.Figure:
    """Plot per-wheel Fz versus lateral acceleration for a given speed.

    Requires the DataFrame to contain Fz_FL / FR / RL / RR columns
    (add them via a post-processing step if needed).
    """
    sub = df[(df["Vx"] == Vx) & df["converged"]].copy()
    if sub.empty:
        raise ValueError(f"No converged data at Vx={Vx} m/s")

    if ax is None:
        fig, ax = plt.subplots(figsize=(8, 5))
    else:
        fig = ax.get_figure()

    for col, label, colour in [
        ("Fz_FL", "Front-Left", "tab:blue"),
        ("Fz_FR", "Front-Right", "tab:orange"),
        ("Fz_RL", "Rear-Left", "tab:green"),
        ("Fz_RR", "Rear-Right", "tab:red"),
    ]:
        if col in sub.columns:
            ax.scatter(sub["Ay"], sub[col], s=4, color=colour, label=label, alpha=0.6)

    ax.set_xlabel("Ay  [m/s²]")
    ax.set_ylabel("Normal force Fz  [N]")
    ax.set_title(f"Load Transfer — Vx={Vx:.0f} m/s")
    ax.legend()
    ax.grid(True, linestyle="--", alpha=0.4)
    fig.tight_layout()
    return fig


def plot_gg_contours(
    df: pd.DataFrame,
    Vx: float,
    quantity: str = "Ay",
) -> plt.Figure:
    """Contour plot of a quantity over the (delta, AccCmd) grid."""
    sub = df[df["Vx"] == Vx].copy()
    if sub.empty:
        raise ValueError(f"No data at Vx={Vx} m/s")

    delta_vals = np.sort(sub["delta"].unique())
    acc_vals = np.sort(sub["AccCmd"].unique())
    Z = sub.pivot(index="AccCmd", columns="delta", values=quantity).values

    fig, ax = plt.subplots(figsize=(9, 6))
    cf = ax.contourf(
        np.degrees(delta_vals), acc_vals, Z, levels=20, cmap="RdBu_r"
    )
    fig.colorbar(cf, ax=ax, label=f"{quantity}  [m/s²]")
    ax.set_xlabel("Wheel steer angle δ  [deg]")
    ax.set_ylabel("AccCmd  [−100 … 100]")
    ax.set_title(f"{quantity} over (δ, AccCmd) grid — Vx={Vx:.0f} m/s")
    fig.tight_layout()
    return fig
