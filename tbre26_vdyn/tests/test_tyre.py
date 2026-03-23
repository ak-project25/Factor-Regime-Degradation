"""
test_tyre.py — pytest tests for the MF5.2 tyre model.

Tests:
  - Zero slip → zero force
  - Symmetry: Fy(-alpha) = -Fy(alpha), Fx(-kappa) = -Fx(kappa)
  - Peak lateral force is positive for positive alpha
  - Combined slip reduction: |Fy(kappa>0)| <= |Fy0|
  - Load sensitivity: peak force increases with Fz
  - Cornering stiffness sign convention
"""
import numpy as np
import pytest

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from tbre26_vdyn.params import TyreParams, default_tyre_params
from tbre26_vdyn.tyre import Tyre


@pytest.fixture
def tyre():
    return Tyre.from_default()


# ── Zero slip ─────────────────────────────────────────────────────────────────

def test_Fy0_zero_at_zero_slip(tyre):
    """Fy0(alpha=0, Fz) = SVy ≈ 0 for our params (PVY1=0)."""
    Fz = 1000.0
    val = float(tyre.Fy0(0.0, Fz))
    assert abs(val) < 1.0, f"Fy0 at zero alpha should be ~0 N, got {val:.3f} N"


def test_Fx0_zero_at_zero_slip(tyre):
    """Fx0(kappa=0, Fz) = 0."""
    Fz = 1000.0
    val = float(tyre.Fx0(0.0, Fz))
    assert abs(val) < 1e-6, f"Fx0 at zero kappa should be 0, got {val:.6f}"


def test_combined_Fx_zero_at_zero_kappa(tyre):
    """Combined Fx(kappa=0) = 0 regardless of alpha."""
    for alpha in [-0.1, 0.0, 0.1]:
        val = float(tyre.Fx(0.0, alpha, 1000.0))
        assert abs(val) < 1e-6, f"Fx at kappa=0 should be 0, got {val:.6f}"


# ── Symmetry ──────────────────────────────────────────────────────────────────

def test_Fy0_antisymmetric_in_alpha(tyre):
    """Fy0(-alpha) = -Fy0(alpha)  (odd function in alpha, given PHY1=PVY1=0)."""
    alphas = np.array([0.05, 0.10, 0.20, 0.30])
    Fz = 1200.0
    Fy_pos = tyre.Fy0(alphas, Fz)
    Fy_neg = tyre.Fy0(-alphas, Fz)
    np.testing.assert_allclose(Fy_neg, -Fy_pos, rtol=1e-10,
                               err_msg="Fy0 must be antisymmetric in alpha")


def test_Fx0_antisymmetric_in_kappa(tyre):
    """Fx0(-kappa) = -Fx0(kappa)  (odd function)."""
    kappas = np.array([0.05, 0.10, 0.20])
    Fz = 1000.0
    Fx_pos = tyre.Fx0(kappas, Fz)
    Fx_neg = tyre.Fx0(-kappas, Fz)
    np.testing.assert_allclose(Fx_neg, -Fx_pos, rtol=1e-10,
                               err_msg="Fx0 must be antisymmetric in kappa")


# ── Sign convention ───────────────────────────────────────────────────────────

def test_Fy0_positive_for_positive_alpha(tyre):
    """Positive slip angle → positive lateral force (SAE: Fy in y+ = left)."""
    val = float(tyre.Fy0(0.10, 1000.0))
    assert val > 0, f"Fy0 should be positive for alpha>0, got {val:.1f}"


def test_Fx0_positive_for_positive_kappa(tyre):
    """Positive kappa (driven wheel) → positive Fx (forward thrust)."""
    val = float(tyre.Fx0(0.05, 1000.0))
    assert val > 0, f"Fx0 should be positive for kappa>0, got {val:.1f}"


# ── Load sensitivity ──────────────────────────────────────────────────────────

def test_Fy0_increases_with_Fz(tyre):
    """Peak lateral force increases with normal load."""
    alpha = 0.20  # well past peak for typical Fz
    Fz_vals = [500.0, 1000.0, 1500.0]
    Fy_vals = [float(tyre.Fy0(alpha, Fz)) for Fz in Fz_vals]
    for i in range(len(Fy_vals) - 1):
        assert Fy_vals[i] < Fy_vals[i + 1], (
            f"Fy0 should increase with Fz: Fy({Fz_vals[i]})={Fy_vals[i]:.1f} "
            f">= Fy({Fz_vals[i+1]})={Fy_vals[i+1]:.1f}"
        )


def test_Fx0_increases_with_Fz(tyre):
    """Peak longitudinal force increases with normal load."""
    kappa = 0.15
    Fz_vals = [500.0, 1000.0, 1500.0]
    Fx_vals = [float(tyre.Fx0(kappa, Fz)) for Fz in Fz_vals]
    for i in range(len(Fx_vals) - 1):
        assert Fx_vals[i] < Fx_vals[i + 1], "Fx0 should increase with Fz"


# ── Combined slip reduction ───────────────────────────────────────────────────

def test_combined_Fy_reduced_by_kappa(tyre):
    """Adding longitudinal slip reduces lateral capability."""
    alpha = 0.10
    Fz = 1000.0
    Fy_pure = float(tyre.Fy0(alpha, Fz))
    Fy_combined = float(tyre.Fy(0.20, alpha, Fz))
    assert abs(Fy_combined) < abs(Fy_pure), (
        f"Combined Fy={Fy_combined:.1f} should be < pure Fy={Fy_pure:.1f}"
    )


def test_combined_Fx_reduced_by_alpha(tyre):
    """Adding lateral slip reduces longitudinal capability."""
    kappa = 0.10
    Fz = 1000.0
    Fx_pure = float(tyre.Fx0(kappa, Fz))
    Fx_combined = float(tyre.Fx(kappa, 0.20, Fz))
    assert abs(Fx_combined) < abs(Fx_pure), (
        f"Combined Fx={Fx_combined:.1f} should be < pure Fx={Fx_pure:.1f}"
    )


# ── Cornering stiffness ───────────────────────────────────────────────────────

def test_cornering_stiffness_positive(tyre):
    """dFy/dalpha at alpha=0 should be positive (PKY1<0 → By<0 → correct sign)."""
    Cs = tyre.cornering_stiffness(1000.0)
    assert Cs > 0, f"Cornering stiffness should be positive, got {Cs:.1f}"


def test_cornering_stiffness_reasonable_magnitude(tyre):
    """Cornering stiffness at 1000 N load should be in plausible range [5000, 50000] N/rad."""
    Cs = tyre.cornering_stiffness(1000.0)
    assert 5_000 < Cs < 50_000, f"Cornering stiffness {Cs:.0f} N/rad out of expected range"


# ── Vectorised inputs ─────────────────────────────────────────────────────────

def test_vectorised_Fy0(tyre):
    """Fy0 accepts array inputs and returns matching array."""
    alpha = np.linspace(-0.3, 0.3, 50)
    Fz = np.full_like(alpha, 1000.0)
    Fy = tyre.Fy0(alpha, Fz)
    assert Fy.shape == (50,)


def test_vectorised_forces(tyre):
    """forces() returns two arrays of matching shape."""
    kappa = np.linspace(-0.2, 0.2, 30)
    alpha = np.linspace(-0.2, 0.2, 30)
    Fz = np.full(30, 1200.0)
    Fx, Fy = tyre.forces(kappa, alpha, Fz)
    assert Fx.shape == (30,) and Fy.shape == (30,)


# ── Realistic magnitude checks ────────────────────────────────────────────────

def test_peak_Fy0_magnitude(tyre):
    """Peak |Fy0| at Fz=1500 N should be in [1500, 5000] N."""
    alpha = np.linspace(-0.5, 0.5, 500)
    Fy = tyre.Fy0(alpha, 1500.0)
    peak = float(np.max(np.abs(Fy)))
    assert 1_500 < peak < 5_000, f"Peak |Fy0|={peak:.0f} N out of expected range"


def test_peak_Fx0_magnitude(tyre):
    """Peak |Fx0| at Fz=1500 N should be in [1000, 5000] N."""
    kappa = np.linspace(-0.5, 0.5, 500)
    Fx = tyre.Fx0(kappa, 1500.0)
    peak = float(np.max(np.abs(Fx)))
    assert 1_000 < peak < 5_000, f"Peak |Fx0|={peak:.0f} N out of expected range"
