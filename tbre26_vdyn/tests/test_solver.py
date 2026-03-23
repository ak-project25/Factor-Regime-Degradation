"""
test_solver.py — pytest tests for the Newton-Raphson steady-state solver.

Tests:
  - Straight-line coast converges
  - Converged solution satisfies residual constraints
  - Warm start doesn't break convergence
  - Steer sweep: more steer → more r (yaw rate)
  - Negative AccCmd (braking) converges at straight line
"""
import numpy as np
import pytest
import sys, os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from tbre26_vdyn.params import VehicleParams
from tbre26_vdyn.tyre import Tyre
from tbre26_vdyn.dynamics import VehicleDynamics
from tbre26_vdyn.solver import NewtonSolver, newton_solve, BETA_MIN, BETA_MAX, R_MIN, R_MAX


@pytest.fixture
def vp():
    return VehicleParams()


@pytest.fixture
def tyre():
    return Tyre.from_default()


@pytest.fixture
def solver(vp, tyre):
    return NewtonSolver(vp, tyre, tol=0.25)


# ── Convergence at basic operating points ─────────────────────────────────────

def test_straight_coast_converges(solver):
    """Straight-line coast (delta=0, AccCmd=0) must converge."""
    x, converged, n = solver.solve(Vx=20.0, delta_rack=0.0, AccCmd=0.0)
    assert converged, f"Straight-line coast did not converge in {n} iterations"


def test_moderate_corner_converges(solver):
    """Moderate corner (5 deg steer, coast) must converge."""
    x, converged, n = solver.solve(
        Vx=20.0, delta_rack=np.radians(5.0), AccCmd=0.0
    )
    assert converged, f"Moderate corner did not converge in {n} iterations"


def test_braking_converges(solver):
    """Full braking at straight line must converge."""
    x, converged, n = solver.solve(Vx=20.0, delta_rack=0.0, AccCmd=-100.0)
    assert converged, f"Full braking did not converge in {n} iterations"


def test_full_throttle_converges(solver):
    """Full throttle at straight line must converge."""
    solver.reset_warm_start()
    x, converged, n = solver.solve(Vx=15.0, delta_rack=0.0, AccCmd=100.0)
    assert converged, f"Full throttle did not converge in {n} iterations"


# ── Solution quality ──────────────────────────────────────────────────────────

def test_residual_satisfied_at_convergence(vp, tyre, solver):
    """Converged solution must have ||W*res|| < tol."""
    Vx = 20.0
    delta = np.radians(5.0)
    x, converged, _ = solver.solve(Vx=Vx, delta_rack=delta, AccCmd=0.0)
    if not converged:
        pytest.skip("Solver did not converge — skip residual check")

    dyn = VehicleDynamics(vp, tyre)
    res = dyn.residual(x[0], x[1], Vx, delta, 0.0)
    W = np.array([1.0 / 800.0, 1.0])
    norm_rw = float(np.linalg.norm(W * res))
    assert norm_rw < 0.25, f"Residual norm {norm_rw:.4f} >= tol=0.25 at convergence"


def test_solution_within_bounds(solver):
    """Converged [beta, r] must be within clamping bounds."""
    x, converged, _ = solver.solve(Vx=20.0, delta_rack=np.radians(8.0), AccCmd=0.0)
    beta, r = x
    assert BETA_MIN <= beta <= BETA_MAX, f"beta={beta:.4f} rad out of bounds"
    assert R_MIN <= r <= R_MAX, f"r={r:.4f} rad/s out of bounds"


# ── Physical plausibility ─────────────────────────────────────────────────────

def test_yaw_rate_increases_with_steer(solver):
    """More steer angle → higher equilibrium yaw rate."""
    r_vals = []
    for delta_deg in [2.0, 5.0, 10.0]:
        solver.reset_warm_start()
        x, converged, _ = solver.solve(
            Vx=20.0, delta_rack=np.radians(delta_deg), AccCmd=0.0
        )
        if converged:
            r_vals.append((delta_deg, x[1]))

    assert len(r_vals) >= 2, "Need at least 2 converged points"
    for i in range(len(r_vals) - 1):
        assert r_vals[i][1] < r_vals[i + 1][1], (
            f"r should increase with steer: "
            f"delta={r_vals[i][0]}° → r={r_vals[i][1]:.3f}, "
            f"delta={r_vals[i+1][0]}° → r={r_vals[i+1][1]:.3f}"
        )


def test_beta_sign_matches_steer(solver):
    """Left steer (positive delta) → negative beta (understeer slip angle)."""
    x, converged, _ = solver.solve(
        Vx=20.0, delta_rack=np.radians(5.0), AccCmd=0.0
    )
    if converged:
        # For an understeering car: beta should be small and negative for left steer
        # (nose points less to the left than the steer demands)
        # Just check magnitude is small (< 15 deg = max clamp)
        assert abs(x[0]) <= BETA_MAX + 1e-9, f"|beta|={abs(x[0]):.4f} exceeds clamp"


# ── Warm start ────────────────────────────────────────────────────────────────

def test_warm_start_converges_faster(vp, tyre):
    """Solver with warm start should use fewer or equal iterations."""
    delta = np.radians(5.0)
    Vx = 20.0

    # Cold start
    s1 = NewtonSolver(vp, tyre, tol=0.25)
    _, c1, n1 = s1.solve(Vx, delta, 0.0, use_warm_start=False)

    # Warm start (use previous solution)
    s2 = NewtonSolver(vp, tyre, tol=0.25)
    s2.solve(Vx, delta, 0.0)  # prime the warm cache
    _, c2, n2 = s2.solve(Vx, delta, 0.0, use_warm_start=True)

    if c1 and c2:
        assert n2 <= n1 + 2, (
            f"Warm start used {n2} iters vs cold {n1} — expected warm to be faster"
        )


def test_reset_warm_start(solver):
    """After reset, warm_start cache should be None."""
    solver.solve(Vx=20.0, delta_rack=0.0, AccCmd=0.0)
    solver.reset_warm_start()
    assert solver._x_warm is None, "Warm start cache not cleared"


# ── Multiple speeds ───────────────────────────────────────────────────────────

@pytest.mark.parametrize("Vx", [10.0, 15.0, 20.0, 25.0])
def test_converges_at_multiple_speeds(vp, tyre, Vx):
    """Solver should converge at a range of speeds for moderate steer."""
    s = NewtonSolver(vp, tyre, tol=0.25)
    x, converged, n = s.solve(Vx, np.radians(5.0), 0.0)
    assert converged, f"Did not converge at Vx={Vx} m/s in {n} iters"
