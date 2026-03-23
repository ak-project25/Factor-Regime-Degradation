"""
solver.py — Newton-Raphson steady-state solver.

Finds (beta, r) such that:
    Mz(beta, r)          = 0     (yaw moment balance)
    Ay(beta, r) − Vx * r = 0     (kinematic consistency)

Algorithm:
  - Finite-difference Jacobian (2×2), step h=1e-3
  - Residual weighting W = diag([1/800, 1])
  - Armijo line search: α ∈ {1.0, 0.5, 0.25, 0.1}
  - Clamping: beta ∈ [−0.15, 0.15], r ∈ [0.01, 3.0]
  - Convergence: ||W * res|| < tol (default 0.25)
  - Max iterations: 25
  - Warm starting supported via x0
"""
from __future__ import annotations

from typing import Optional, Tuple

import numpy as np

from .dynamics import VehicleDynamics
from .params import VehicleParams
from .tyre import Tyre

# State-space bounds
BETA_MIN, BETA_MAX = -0.15, 0.15
R_MIN, R_MAX = 0.01, 3.0

# Residual weighting: scales Mz (O(800 Nm)) and Ay error (O(10 m/s²)) to O(1)
_W = np.array([1.0 / 800.0, 1.0])


def newton_solve(
    Vx: float,
    delta_rack: float,
    AccCmd: float,
    vp: VehicleParams,
    tyre: Tyre,
    x0: Optional[np.ndarray] = None,
    tol: float = 0.25,
    max_iter: int = 25,
    fd_h: float = 1e-3,
) -> Tuple[np.ndarray, bool, int]:
    """Find equilibrium (beta, r) via Newton-Raphson.

    Parameters
    ----------
    Vx          : forward speed [m/s]
    delta_rack  : front wheel steer angle [rad]
    AccCmd      : accelerator / brake command [−100 … 100]
    vp          : VehicleParams
    tyre        : Tyre model instance
    x0          : initial guess [beta, r]; if None, auto-initialised
    tol         : convergence threshold on ||W*res||
    max_iter    : maximum Newton iterations
    fd_h        : finite-difference step for Jacobian

    Returns
    -------
    x           : solution [beta, r]
    converged   : True if ||W*res|| < tol at return
    n_iter      : number of iterations performed
    """
    dyn = VehicleDynamics(vp, tyre)

    # ── Initial guess ─────────────────────────────────────────────────────────
    if x0 is not None:
        x = np.array(x0, dtype=float).copy()
    else:
        # Linear bicycle model estimate: r ≈ Vx * delta / L (small angle)
        r_est = np.clip(Vx * delta_rack / vp.L, R_MIN, R_MAX)
        x = np.array([0.0, r_est])

    x = _clamp(x)

    def _res(x_):
        return dyn.residual(x_[0], x_[1], Vx, delta_rack, AccCmd)

    def _f(x_):
        r_w = _W * _res(x_)
        return 0.5 * float(np.dot(r_w, r_w))

    # ── Newton loop ───────────────────────────────────────────────────────────
    for k in range(max_iter):
        res = _res(x)
        r_w = _W * res
        norm_rw = float(np.linalg.norm(r_w))

        if norm_rw < tol:
            return x, True, k

        # Finite-difference Jacobian (2×2)
        J = _jacobian_fd(dyn, x, Vx, delta_rack, AccCmd, fd_h)
        J_w = _W[:, None] * J   # scale rows by W

        # Solve J_w * dx = -r_w
        try:
            dx = np.linalg.solve(J_w, -r_w)
        except np.linalg.LinAlgError:
            dx = -r_w   # gradient step as fallback

        # Ensure descent direction (dot(grad, dx) < 0)
        f0 = _f(x)
        grad = J_w.T @ r_w    # gradient of f = J_w^T * r_w
        if np.dot(grad, dx) >= 0.0:
            dx = -r_w   # revert to gradient descent

        # Armijo line search
        sigma = 1e-4
        x_new = x.copy()
        for alpha_ls in (1.0, 0.5, 0.25, 0.1):
            x_try = _clamp(x + alpha_ls * dx)
            f_try = _f(x_try)
            if f_try <= f0 + sigma * alpha_ls * np.dot(grad, dx):
                x_new = x_try
                break
        else:
            # No step satisfied Armijo; take smallest step anyway
            x_new = _clamp(x + 0.1 * dx)

        x = x_new

    # Final convergence check
    res = _res(x)
    converged = float(np.linalg.norm(_W * res)) < tol
    return x, converged, max_iter


# ─────────────────────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────────────────────

def _clamp(x: np.ndarray) -> np.ndarray:
    """Clamp state to physically reasonable bounds."""
    return np.array([
        np.clip(x[0], BETA_MIN, BETA_MAX),
        np.clip(x[1], R_MIN, R_MAX),
    ])


def _jacobian_fd(
    dyn: VehicleDynamics,
    x: np.ndarray,
    Vx: float,
    delta_rack: float,
    AccCmd: float,
    h: float,
) -> np.ndarray:
    """Forward-difference 2×2 Jacobian of [Mz, Ay−Vx*r] w.r.t. [beta, r]."""
    res0 = dyn.residual(x[0], x[1], Vx, delta_rack, AccCmd)
    J = np.zeros((2, 2))
    for i in range(2):
        xp = x.copy()
        xp[i] += h
        xp = _clamp(xp)
        res_p = dyn.residual(xp[0], xp[1], Vx, delta_rack, AccCmd)
        J[:, i] = (res_p - res0) / h
    return J


# ─────────────────────────────────────────────────────────────────────────────
# NewtonSolver class (OOP wrapper for repeated use)
# ─────────────────────────────────────────────────────────────────────────────

class NewtonSolver:
    """Stateful solver that retains the last converged solution for warm starting.

    Parameters
    ----------
    vp   : VehicleParams
    tyre : Tyre
    tol  : convergence tolerance (default 0.25)
    """

    def __init__(self, vp: VehicleParams, tyre: Tyre, tol: float = 0.25) -> None:
        self.vp = vp
        self.tyre = tyre
        self.tol = tol
        self._x_warm: Optional[np.ndarray] = None

    def solve(
        self,
        Vx: float,
        delta_rack: float,
        AccCmd: float,
        use_warm_start: bool = True,
    ) -> Tuple[np.ndarray, bool, int]:
        """Solve for equilibrium; updates internal warm-start state."""
        x0 = self._x_warm if use_warm_start else None
        x, converged, n = newton_solve(
            Vx, delta_rack, AccCmd, self.vp, self.tyre, x0=x0, tol=self.tol
        )
        if converged:
            self._x_warm = x.copy()
        return x, converged, n

    def reset_warm_start(self) -> None:
        """Clear warm-start cache (call between different Vx sweeps)."""
        self._x_warm = None
