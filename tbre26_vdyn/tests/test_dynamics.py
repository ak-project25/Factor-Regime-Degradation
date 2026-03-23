"""
test_dynamics.py — pytest tests for VehicleDynamics / compute_equilibrium_forces.

Validation targets (from spec):
  At Vx=20 m/s, AccCmd=0, beta=0, r=0:
    Ax ≈ -1.37 m/s²  (drag only)
    Ay =  0.0  m/s²
    Mz =  0.0  Nm

Tests:
  - Straight-line coast: Ay=0, Mz≈0
  - Ax at coast matches drag-only formula
  - Symmetry: left/right steer gives mirrored Ay, same |Ax|
  - Zero steer + zero AccCmd → zero Mz (straight-line trim)
"""
import numpy as np
import pytest
import sys, os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from tbre26_vdyn.params import VehicleParams
from tbre26_vdyn.tyre import Tyre
from tbre26_vdyn.dynamics import compute_equilibrium_forces


@pytest.fixture
def vp():
    return VehicleParams()


@pytest.fixture
def tyre():
    return Tyre.from_default()


# ── Straight-line coast (beta=0, r=0, delta=0, AccCmd=0) ─────────────────────

def test_straight_coast_Ay_zero(vp, tyre):
    """Ay must be exactly 0 at straight-line coast (symmetry)."""
    out = compute_equilibrium_forces(
        Vx=20.0, beta=0.0, r=0.0, delta_rack=0.0, AccCmd=0.0,
        vp=vp, tyre=tyre
    )
    assert abs(out["Ay"]) < 1e-6, f"Ay={out['Ay']:.6f} should be 0 at straight coast"


def test_straight_coast_Mz_zero(vp, tyre):
    """Mz must be ~0 at straight-line coast (no asymmetric loads)."""
    out = compute_equilibrium_forces(
        Vx=20.0, beta=0.0, r=0.0, delta_rack=0.0, AccCmd=0.0,
        vp=vp, tyre=tyre
    )
    assert abs(out["Mz"]) < 1.0, f"Mz={out['Mz']:.3f} Nm should be ~0 at straight coast"


def test_straight_coast_Ax_drag_only(vp, tyre):
    """Ax at coast should match drag formula: Ax = -0.5*rho*Cd*A*Vx^2 / m."""
    Vx = 20.0
    out = compute_equilibrium_forces(
        Vx=Vx, beta=0.0, r=0.0, delta_rack=0.0, AccCmd=0.0,
        vp=vp, tyre=tyre
    )
    Fdrag_expected = 0.5 * vp.rho_air * vp.Cd * vp.A * Vx**2
    Ax_expected = -Fdrag_expected / vp.m
    assert abs(out["Ax"] - Ax_expected) < 0.05, (
        f"Ax={out['Ax']:.4f} m/s², expected ~{Ax_expected:.4f} m/s²"
    )


def test_straight_coast_Ax_validation_target(vp, tyre):
    """Validation target: Ax ≈ -1.37 m/s² at Vx=20 m/s coast."""
    out = compute_equilibrium_forces(
        Vx=20.0, beta=0.0, r=0.0, delta_rack=0.0, AccCmd=0.0,
        vp=vp, tyre=tyre
    )
    # Tolerance ±0.15 m/s² to allow for model details
    assert abs(out["Ax"] - (-1.37)) < 0.15, (
        f"Ax={out['Ax']:.3f} m/s², validation target is -1.37 m/s²"
    )


# ── Symmetry ──────────────────────────────────────────────────────────────────

def test_Ay_antisymmetric_steer(vp, tyre):
    """Ay(+delta) ≈ -Ay(-delta) at same beta, r (before equilibrium solve)."""
    delta = 0.05
    Vx, beta, r = 20.0, 0.02, 0.5
    out_pos = compute_equilibrium_forces(Vx, beta, r, delta, 0.0, vp, tyre)
    out_neg = compute_equilibrium_forces(Vx, -beta, -r, -delta, 0.0, vp, tyre)
    assert abs(out_pos["Ay"] + out_neg["Ay"]) < 0.5, (
        f"Ay antisymmetry broken: Ay(+)={out_pos['Ay']:.3f}, Ay(-)={out_neg['Ay']:.3f}"
    )


def test_Ax_symmetric_steer(vp, tyre):
    """Ax(+delta) ≈ Ax(-delta) — longitudinal should be symmetric in steer."""
    delta = 0.05
    Vx, beta, r = 20.0, 0.02, 0.5
    out_pos = compute_equilibrium_forces(Vx, beta, r, delta, 0.0, vp, tyre)
    out_neg = compute_equilibrium_forces(Vx, -beta, -r, -delta, 0.0, vp, tyre)
    assert abs(out_pos["Ax"] - out_neg["Ax"]) < 0.1, (
        f"Ax symmetry broken: Ax(+)={out_pos['Ax']:.3f}, Ax(-)={out_neg['Ax']:.3f}"
    )


def test_Mz_antisymmetric_steer(vp, tyre):
    """Mz(+delta, +r) ≈ -Mz(-delta, -r)."""
    delta = 0.05
    Vx, beta, r = 20.0, 0.02, 0.5
    out_pos = compute_equilibrium_forces(Vx, beta, r, delta, 0.0, vp, tyre)
    out_neg = compute_equilibrium_forces(Vx, -beta, -r, -delta, 0.0, vp, tyre)
    assert abs(out_pos["Mz"] + out_neg["Mz"]) < 5.0, (
        f"Mz antisymmetry broken: Mz(+)={out_pos['Mz']:.1f}, Mz(-)={out_neg['Mz']:.1f}"
    )


# ── Normal loads ──────────────────────────────────────────────────────────────

def test_normal_loads_sum_to_weight_plus_aero(vp, tyre):
    """Sum of Fz should equal static weight + aero downforce."""
    Vx = 20.0
    out = compute_equilibrium_forces(
        Vx=Vx, beta=0.0, r=0.0, delta_rack=0.0, AccCmd=0.0,
        vp=vp, tyre=tyre
    )
    Fz_total = out["Fz_FL"] + out["Fz_FR"] + out["Fz_RL"] + out["Fz_RR"]
    q = 0.5 * vp.rho_air * Vx**2
    expected = vp.m * vp.g + vp.CL * vp.A * q
    assert abs(Fz_total - expected) < 1.0, (
        f"Fz total={Fz_total:.1f} N, expected={expected:.1f} N"
    )


def test_normal_loads_nonnegative(vp, tyre):
    """Fz must never be negative (tyre can't pull ground)."""
    out = compute_equilibrium_forces(
        Vx=20.0, beta=0.0, r=2.0, delta_rack=0.20, AccCmd=0.0,
        vp=vp, tyre=tyre
    )
    for key in ["Fz_FL", "Fz_FR", "Fz_RL", "Fz_RR"]:
        assert out[key] >= 0.0, f"{key}={out[key]:.1f} N is negative"


# ── Drive force ───────────────────────────────────────────────────────────────

def test_full_throttle_gives_positive_Ax(vp, tyre):
    """Full throttle (AccCmd=100) should produce positive Ax."""
    out = compute_equilibrium_forces(
        Vx=10.0, beta=0.0, r=0.01, delta_rack=0.0, AccCmd=100.0,
        vp=vp, tyre=tyre
    )
    assert out["Ax"] > 0.0, f"Full throttle should give Ax>0, got {out['Ax']:.3f}"


def test_full_brake_gives_negative_Ax(vp, tyre):
    """Full brake (AccCmd=-100) should produce negative Ax."""
    out = compute_equilibrium_forces(
        Vx=20.0, beta=0.0, r=0.01, delta_rack=0.0, AccCmd=-100.0,
        vp=vp, tyre=tyre
    )
    assert out["Ax"] < 0.0, f"Full brake should give Ax<0, got {out['Ax']:.3f}"


# ── Return dict keys ──────────────────────────────────────────────────────────

def test_output_dict_has_all_keys(vp, tyre):
    """compute_equilibrium_forces must return all expected keys."""
    out = compute_equilibrium_forces(
        Vx=20.0, beta=0.0, r=0.0, delta_rack=0.0, AccCmd=0.0,
        vp=vp, tyre=tyre
    )
    required = {
        "Ax", "Ay", "Mz",
        "Fz_FL", "Fz_FR", "Fz_RL", "Fz_RR",
        "Fx_FL", "Fx_FR", "Fx_RL", "Fx_RR",
        "Fy_FL", "Fy_FR", "Fy_RL", "Fy_RR",
        "kappa_FL", "kappa_FR", "kappa_RL", "kappa_RR",
        "alpha_FL", "alpha_FR", "alpha_RL", "alpha_RR",
        "Fdrag", "Faero_total",
    }
    missing = required - set(out.keys())
    assert not missing, f"Missing keys in output: {missing}"
