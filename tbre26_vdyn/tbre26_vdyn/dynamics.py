"""
dynamics.py — Vehicle dynamics: forces, moments, and accelerations.

Given (Vx, beta, r, delta_rack, AccCmd), computes all tyre forces and the
resulting Ax, Ay, Mz at the vehicle CoG.

Sign convention: x forward, y left, z up.
  Positive beta = nose-left (velocity vector points right of vehicle x-axis).
  Positive r    = yaw left.
  Positive delta_rack = steer left.

Wheel index order throughout: [FL, FR, RL, RR]  (0, 1, 2, 3)
"""
from __future__ import annotations

from typing import Dict

import numpy as np

from .params import VehicleParams, TyreParams
from .tyre import Tyre

# Wheel indices for readability
FL, FR, RL, RR = 0, 1, 2, 3

_EPS = 1e-6   # minimum wheel-centre forward speed to avoid alpha singularity


def compute_equilibrium_forces(
    Vx: float,
    beta: float,
    r: float,
    delta_rack: float,
    AccCmd: float,
    vp: VehicleParams,
    tyre: Tyre,
) -> Dict[str, float]:
    """Evaluate all forces and moments for a given quasi-static state.

    Parameters
    ----------
    Vx : float
        Longitudinal speed at CoG [m/s].
    beta : float
        Chassis slip angle [rad].  Positive = nose-left.
    r : float
        Yaw rate [rad/s].  Positive = left.
    delta_rack : float
        Average front wheel steer angle [rad] (= steering-wheel angle / steer_ratio).
    AccCmd : float
        Accelerator / brake command [−100 … 100].  0 = coast.
    vp : VehicleParams
        Vehicle parameters.
    tyre : Tyre
        MF5.2 tyre model instance.

    Returns
    -------
    dict
        Keys: Ax, Ay, Mz,
              Fz_FL/FR/RL/RR, Fx_FL/FR/RL/RR, Fy_FL/FR/RL/RR,
              kappa_FL/FR/RL/RR, alpha_FL/FR/RL/RR,
              Fdrag, Faero_total.
    """
    # ── Step 1: CoG velocity components ──────────────────────────────────────
    Vy = Vx * np.tan(beta)

    # ── Step 2: Wheel steer angles (Ackermann geometry) ───────────────────────
    # d_delta = steering differential between inner and outer wheel.
    # ackermann < 0 (anti-Ackermann): outer wheel steers *more* than inner.
    d_delta = delta_rack * (vp.TF / vp.L) * vp.ackermann
    delta = np.array([
        delta_rack + d_delta / 2.0,   # FL (inner on left turn)
        delta_rack - d_delta / 2.0,   # FR (outer on left turn)
        0.0,                           # RL
        0.0,                           # RR
    ])

    # ── Step 3: Wheel-centre velocities (body-fixed frame) ────────────────────
    # Wheel positions relative to CoG [x_w, y_w]:
    x_w = np.array([+vp.lf, +vp.lf, -vp.lr, -vp.lr])
    y_w = np.array([+vp.TF / 2, -vp.TF / 2, +vp.TR / 2, -vp.TR / 2])

    Vx_w = Vx - r * y_w        # longitudinal velocity at wheel centre
    Vy_w = Vy + r * x_w        # lateral velocity at wheel centre

    # ── Step 4: Tyre slip angles ───────────────────────────────────────────────
    # alpha = arctan(Vy_w / Vx_w) - delta_wheel
    # Guard against near-zero Vx_w (standstill)
    Vx_w_safe = np.where(np.abs(Vx_w) < _EPS, np.sign(Vx_w + _EPS) * _EPS, Vx_w)
    alpha = np.arctan(Vy_w / Vx_w_safe) - delta

    # ── Step 5: Aerodynamics ──────────────────────────────────────────────────
    q = 0.5 * vp.rho_air * Vx ** 2
    Faero_total = vp.CL * vp.A * q        # total aero downforce [N]
    Faero_front = vp.aero_balance * Faero_total
    Faero_rear = (1.0 - vp.aero_balance) * Faero_total
    Fdrag = vp.Cd * vp.A * q              # drag force [N]

    # ── Step 6: Throttle / brake torque → kappa ───────────────────────────────
    # Quasi-static linearised brush model: kappa = Fx_demand / (PKX1 * Fz)
    # Use nominal Fz for initial kappa estimate; lateral load transfer
    # corrections below are iterated once (single pass is sufficient for QS).
    T_scalar = vp.throttle_scalar(AccCmd)
    T_per_motor = vp.peak_torque_per_motor * T_scalar   # [Nm]
    Fx_demand_per_wheel = T_per_motor / vp.R_wheel      # [N]

    # ── Step 7: Normal loads ──────────────────────────────────────────────────
    # Use kinematic Ay = Vx * r for load-transfer computation (self-consistent
    # because Newton outer loop enforces Ay = Vx*r at convergence).
    Ay_kin = Vx * r   # kinematic lateral acceleration [m/s²]

    # Estimate Ax for longitudinal load transfer (no Ax known yet → use 0 first pass)
    # We do a single internal iteration: compute forces → estimate Ax → recompute Fz.
    Fz = _compute_fz(vp, Faero_front, Faero_rear, Ay_kin, Ax_est=0.0)

    # Kappa per wheel (linearised)
    kappa = _compute_kappa_with_params(vp, tyre, Fx_demand_per_wheel, Fz)

    # ── Step 8: Tyre forces in wheel frame ────────────────────────────────────
    Fx_w, Fy_w = tyre.forces(kappa, alpha, Fz)

    # ── Step 9: Transform to chassis frame (rotate by delta) ─────────────────
    cos_d = np.cos(delta)
    sin_d = np.sin(delta)
    Fx_c = Fx_w * cos_d - Fy_w * sin_d
    Fy_c = Fx_w * sin_d + Fy_w * cos_d

    # ── Step 10: Accelerations ────────────────────────────────────────────────
    Fx_total = Fx_c.sum()
    Fy_total = Fy_c.sum()
    Ax = (Fx_total - Fdrag) / vp.m
    Ay = Fy_total / vp.m

    # Internal refinement: recompute Fz with actual Ax
    Fz = _compute_fz(vp, Faero_front, Faero_rear, Ay_kin, Ax_est=Ax)
    kappa = _compute_kappa_with_params(vp, tyre, Fx_demand_per_wheel, Fz)
    Fx_w, Fy_w = tyre.forces(kappa, alpha, Fz)
    Fx_c = Fx_w * cos_d - Fy_w * sin_d
    Fy_c = Fx_w * sin_d + Fy_w * cos_d
    Fx_total = Fx_c.sum()
    Fy_total = Fy_c.sum()
    Ax = (Fx_total - Fdrag) / vp.m
    Ay = Fy_total / vp.m

    # ── Step 11: Yaw moment about CoG ─────────────────────────────────────────
    Fy_f = Fy_c[FL] + Fy_c[FR]   # total front lateral
    Fy_r = Fy_c[RL] + Fy_c[RR]   # total rear lateral

    # Pneumatic trail (approximate): 50 mm
    trail = 0.05   # [m]
    Mz_align = (-trail * Fy_c).sum()   # self-aligning moment contribution

    Mz = (
        Fy_f * vp.lf
        - Fy_r * vp.lr
        + Fx_c[FL] * (vp.TF / 2)
        - Fx_c[FR] * (vp.TF / 2)
        + Fx_c[RL] * (vp.TR / 2)
        - Fx_c[RR] * (vp.TR / 2)
        + Mz_align
    )

    return {
        "Ax": Ax,
        "Ay": Ay,
        "Mz": Mz,
        # Normal loads
        "Fz_FL": Fz[FL], "Fz_FR": Fz[FR], "Fz_RL": Fz[RL], "Fz_RR": Fz[RR],
        # Longitudinal forces (chassis frame)
        "Fx_FL": Fx_c[FL], "Fx_FR": Fx_c[FR], "Fx_RL": Fx_c[RL], "Fx_RR": Fx_c[RR],
        # Lateral forces (chassis frame)
        "Fy_FL": Fy_c[FL], "Fy_FR": Fy_c[FR], "Fy_RL": Fy_c[RL], "Fy_RR": Fy_c[RR],
        # Slip states
        "kappa_FL": kappa[FL], "kappa_FR": kappa[FR],
        "kappa_RL": kappa[RL], "kappa_RR": kappa[RR],
        "alpha_FL": alpha[FL], "alpha_FR": alpha[FR],
        "alpha_RL": alpha[RL], "alpha_RR": alpha[RR],
        # Aero
        "Fdrag": Fdrag,
        "Faero_total": Faero_total,
    }


# ─────────────────────────────────────────────────────────────────────────────
# Internal helpers
# ─────────────────────────────────────────────────────────────────────────────

def _compute_fz(
    vp: VehicleParams,
    Faero_front: float,
    Faero_rear: float,
    Ay: float,
    Ax_est: float,
) -> np.ndarray:
    """Compute normal loads at all four wheels [N].

    Parameters
    ----------
    vp          : VehicleParams
    Faero_front : aero downforce on front axle [N]
    Faero_rear  : aero downforce on rear axle [N]
    Ay          : lateral acceleration [m/s²]  (positive = left turn)
    Ax_est      : longitudinal acceleration estimate [m/s²]
    """
    # Static + aero per wheel
    Fz_f0 = vp.Wf / 2.0 + Faero_front / 2.0
    Fz_r0 = vp.Wr / 2.0 + Faero_rear / 2.0

    # Longitudinal load transfer (per wheel)
    dFz_long = vp.m * Ax_est * vp.hcog / vp.L
    # Positive Ax (acceleration) → rear gains, front loses
    dFz_long_f = -dFz_long / 2.0
    dFz_long_r = +dFz_long / 2.0

    # Lateral load transfer via roll stiffness distribution
    K_total = vp.K_roll_f + vp.K_roll_r
    dFz_lat_f = vp.m * Ay * (vp.K_roll_f / K_total) * vp.hcog / vp.TF
    dFz_lat_r = vp.m * Ay * (vp.K_roll_r / K_total) * vp.hcog / vp.TR
    # Positive Ay → right wheels gain, left wheels lose
    # FL: -lat_f,  FR: +lat_f,  RL: -lat_r,  RR: +lat_r

    Fz = np.array([
        Fz_f0 + dFz_long_f - dFz_lat_f,   # FL
        Fz_f0 + dFz_long_f + dFz_lat_f,   # FR
        Fz_r0 + dFz_long_r - dFz_lat_r,   # RL
        Fz_r0 + dFz_long_r + dFz_lat_r,   # RR
    ])
    return np.maximum(Fz, 0.0)   # tyre cannot pull on ground



def _compute_kappa_with_params(
    vp: VehicleParams,
    tyre: Tyre,
    Fx_demand_per_wheel: float,
    Fz: np.ndarray,
) -> np.ndarray:
    """Compute kappa using tyre's own PKX1 coefficient."""
    PKX1 = tyre.p.PKX1
    kappa = np.zeros(4)
    if abs(Fx_demand_per_wheel) < 1e-9:
        return kappa

    if vp.drive_axle == "rear":
        drive_idx = [RL, RR]
    elif vp.drive_axle == "front":
        drive_idx = [FL, FR]
    else:
        drive_idx = [FL, FR, RL, RR]

    for i in drive_idx:
        Fz_i = max(Fz[i], 1.0)
        kappa[i] = Fx_demand_per_wheel / (PKX1 * Fz_i)

    return np.clip(kappa, -0.5, 0.5)


# ─────────────────────────────────────────────────────────────────────────────
# Public API (used by solver.py)
# ─────────────────────────────────────────────────────────────────────────────

class VehicleDynamics:
    """Thin wrapper coupling VehicleParams + Tyre for repeated evaluations."""

    def __init__(self, vp: VehicleParams, tyre: Tyre) -> None:
        self.vp = vp
        self.tyre = tyre

    def eval_forces(
        self,
        Vx: float,
        beta: float,
        r: float,
        delta_rack: float,
        AccCmd: float,
    ) -> Dict[str, float]:
        """Evaluate forces; see compute_equilibrium_forces for details."""
        return compute_equilibrium_forces(
            Vx, beta, r, delta_rack, AccCmd, self.vp, self.tyre
        )

    def residual(
        self,
        beta: float,
        r: float,
        Vx: float,
        delta_rack: float,
        AccCmd: float,
    ) -> np.ndarray:
        """Newton residual: [Mz, Ay - Vx*r].  Target = [0, 0]."""
        out = self.eval_forces(Vx, beta, r, delta_rack, AccCmd)
        return np.array([out["Mz"], out["Ay"] - Vx * r])
