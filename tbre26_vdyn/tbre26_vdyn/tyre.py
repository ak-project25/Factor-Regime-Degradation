"""
tyre.py — Pacejka MF5.2 combined-slip tyre model.

Implements pure-slip Fx0 / Fy0 and combined-slip Fx / Fy using multiplicative
weighting functions (Gxa, Gyk).  All functions are numpy-vectorised.

Sign convention (SAE):
  alpha  > 0  →  velocity vector points right of wheel heading  →  Fy > 0 (leftward)
  kappa  > 0  →  driven wheel (omega > Vx/R)                   →  Fx > 0 (forward)

Reference: Pacejka, H.B. "Tyre and Vehicle Dynamics", 3rd ed., Elsevier (2012).
"""
from __future__ import annotations

import math
from pathlib import Path
from typing import Dict, Union

import numpy as np

from .params import TyreParams

# Small epsilon to avoid division by zero
_EPS = 1e-12

# Numpy array or scalar
ArrayLike = Union[float, np.ndarray]


# ─────────────────────────────────────────────────────────────────────────────
# .tir file parser
# ─────────────────────────────────────────────────────────────────────────────

def parse_tir(filepath: Union[str, Path]) -> Dict[str, float]:
    """Parse a standard Pacejka .tir file and return a flat dict of coefficients.

    Rules:
    - Lines starting with ``!`` or ``[`` are ignored (comments / section headers).
    - Inline comments start with ``$``.
    - Only lines containing ``=`` are parsed.
    - Values must be numeric (non-numeric values are stored as strings).

    Parameters
    ----------
    filepath : str or Path
        Path to the .tir file.

    Returns
    -------
    dict
        Mapping of coefficient name (str) → value (float).
    """
    result: Dict[str, float] = {}
    with open(filepath, "r") as fh:
        for raw_line in fh:
            line = raw_line.strip()
            # Skip blank lines, comments, and section headers
            if not line or line.startswith("!") or line.startswith("["):
                continue
            # Strip inline $ comments
            if "$" in line:
                line = line[: line.index("$")]
            line = line.strip()
            if "=" not in line:
                continue
            key, _, val = line.partition("=")
            key = key.strip()
            val = val.strip()
            try:
                result[key] = float(val)
            except ValueError:
                result[key] = val  # type: ignore[assignment]
    return result


def tyre_params_from_tir(lat_path: Union[str, Path],
                          long_path: Union[str, Path]) -> TyreParams:
    """Build a TyreParams from a lateral and a longitudinal .tir file.

    The lateral file provides PCY1/PDY1/PEY1/PKY1/PHY1/PVY1 + FNOMIN.
    The longitudinal file provides PCX1/PDX1/PEX1/PKX1.
    Combined-slip params (RBX*, RBY*, etc.) are taken from either file
    if present, otherwise MF5.2 defaults are used.
    """
    lat = parse_tir(lat_path)
    lon = parse_tir(long_path)
    merged = {**lat, **lon}  # lon overrides where both present

    def _get(d: dict, key: str, default: float) -> float:
        return float(d.get(key, default))

    p = TyreParams(
        FNOMIN=_get(merged, "FNOMIN", 1500.0),
        PCX1=_get(merged, "PCX1", 1.467),
        PDX1=_get(merged, "PDX1", 1.68),
        PEX1=_get(merged, "PEX1", -1.0),
        PKX1=_get(merged, "PKX1", 27.7543),
        PCY1=_get(merged, "PCY1", 1.5394),
        PDY1=_get(merged, "PDY1", 2.1439),
        PEY1=_get(merged, "PEY1", -0.8057),
        PKY1=_get(merged, "PKY1", -25.0674),
        PHY1=_get(merged, "PHY1", 0.0),
        PVY1=_get(merged, "PVY1", 0.0),
        RBX1=_get(merged, "RBX1", 13.0),
        RBX2=_get(merged, "RBX2", 9.0),
        RCX1=_get(merged, "RCX1", 1.0),
        REX1=_get(merged, "REX1", 0.0),
        RHX1=_get(merged, "RHX1", 0.0),
        RBY1=_get(merged, "RBY1", 10.0),
        RBY2=_get(merged, "RBY2", 1.5),
        RCY1=_get(merged, "RCY1", 1.0),
        REY1=_get(merged, "REY1", 0.0),
        RHY1=_get(merged, "RHY1", 0.0),
        RVY1=_get(merged, "RVY1", 0.0),
        RVY3=_get(merged, "RVY3", 0.0),
        RVY4=_get(merged, "RVY4", 20.0),
        RVY5=_get(merged, "RVY5", 2.0),
        RVY6=_get(merged, "RVY6", 10.0),
    )
    return p


# ─────────────────────────────────────────────────────────────────────────────
# Tyre class
# ─────────────────────────────────────────────────────────────────────────────

class Tyre:
    """Pacejka MF5.2 combined-slip tyre model.

    Parameters
    ----------
    params : TyreParams
        Coefficient set for this tyre.

    Examples
    --------
    >>> from tbre26_vdyn.params import TyreParams
    >>> t = Tyre(TyreParams())
    >>> t.Fy0(0.1, 1000.0)   # lateral force at 0.1 rad slip angle, 1000 N load
    """

    def __init__(self, params: TyreParams) -> None:
        self.p = params

    # ── Pure longitudinal ─────────────────────────────────────────────────────

    def Fx0(self, kappa: ArrayLike, Fz: ArrayLike) -> ArrayLike:
        """Pure longitudinal force Fx0 [N].

        Parameters
        ----------
        kappa : float or array
            Longitudinal slip ratio (dimensionless).  Positive = drive.
        Fz : float or array
            Normal load [N].  Must be positive.

        Returns
        -------
        float or ndarray
            Longitudinal force [N].  Positive = forward (drive).
        """
        p = self.p
        kappa = np.asarray(kappa, dtype=float)
        Fz = np.asarray(Fz, dtype=float)

        Cx = p.PCX1
        Dx = p.PDX1 * Fz
        Ex = np.clip(p.PEX1, None, 1.0)         # curvature, capped at 1
        Kxk = p.PKX1 * Fz                        # longitudinal slip stiffness [N]
        Bx = Kxk / (Cx * Dx + _EPS)

        SHx = 0.0   # no horizontal shift (PHX not provided)
        kx = kappa + SHx
        Fx0 = Dx * np.sin(Cx * np.arctan(Bx * kx - Ex * (Bx * kx - np.arctan(Bx * kx))))
        return Fx0

    # ── Pure lateral ──────────────────────────────────────────────────────────

    def Fy0(self, alpha: ArrayLike, Fz: ArrayLike) -> ArrayLike:
        """Pure lateral force Fy0 [N].

        Parameters
        ----------
        alpha : float or array
            Slip angle [rad].  Positive = velocity rightward relative to wheel.
        Fz : float or array
            Normal load [N].  Must be positive.

        Returns
        -------
        float or ndarray
            Lateral force [N].  Positive = leftward (y+ direction).
        """
        p = self.p
        alpha = np.asarray(alpha, dtype=float)
        Fz = np.asarray(Fz, dtype=float)

        Cy = p.PCY1
        Dy = p.PDY1 * Fz
        Ey = np.clip(p.PEY1, None, 1.0)
        # PKY1 < 0 → Ky < 0 → By < 0 → sin(...) sign flips → Fy > 0 for alpha > 0
        Ky = p.PKY1 * Fz
        By = Ky / (Cy * Dy + _EPS)
        SVy = p.PVY1 * Fz
        ay = alpha + p.PHY1
        Fy0 = Dy * np.sin(Cy * np.arctan(By * ay - Ey * (By * ay - np.arctan(By * ay)))) + SVy
        return Fy0

    # ── Combined slip: Gxa (alpha-induced Fx reduction) ───────────────────────

    def _Gxa(self, kappa: ArrayLike, alpha: ArrayLike) -> ArrayLike:
        """Reduction factor on Fx due to lateral slip (0 < Gxa ≤ 1)."""
        p = self.p
        kappa = np.asarray(kappa, dtype=float)
        alpha = np.asarray(alpha, dtype=float)

        Bxa = p.RBX1 * np.cos(np.arctan(p.RBX2 * kappa))
        Cxa = p.RCX1
        Exa = p.REX1
        SHxa = p.RHX1

        # Evaluate at alpha + SHxa and at SHxa (normalisation)
        a_s = alpha + SHxa

        def _G(x):
            return np.cos(Cxa * np.arctan(Bxa * x - Exa * (Bxa * x - np.arctan(Bxa * x))))

        G0 = _G(np.zeros_like(alpha) + SHxa)
        G = _G(a_s) / (G0 + _EPS)
        return np.clip(G, 0.0, None)

    # ── Combined slip: Gyk (kappa-induced Fy reduction) ──────────────────────

    def _Gyk(self, kappa: ArrayLike, alpha: ArrayLike, Fz: ArrayLike) -> ArrayLike:
        """Reduction factor on Fy due to longitudinal slip (0 < Gyk ≤ 1)."""
        p = self.p
        kappa = np.asarray(kappa, dtype=float)
        alpha = np.asarray(alpha, dtype=float)
        Fz = np.asarray(Fz, dtype=float)

        Byk = p.RBY1 * np.cos(np.arctan(p.RBY2 * alpha))
        Cyk = p.RCY1
        Eyk = p.REY1
        SHyk = p.RHY1

        k_s = kappa + SHyk

        def _G(x):
            return np.cos(Cyk * np.arctan(Byk * x - Eyk * (Byk * x - np.arctan(Byk * x))))

        G0 = _G(np.zeros_like(kappa) + SHyk)
        G = _G(k_s) / (G0 + _EPS)
        return np.clip(G, 0.0, None)

    def _SVyk(self, kappa: ArrayLike, alpha: ArrayLike, Fz: ArrayLike) -> ArrayLike:
        """Kappa-induced lateral force shift SVyk [N]."""
        p = self.p
        kappa = np.asarray(kappa, dtype=float)
        alpha = np.asarray(alpha, dtype=float)
        Fz = np.asarray(Fz, dtype=float)

        muy = p.PDY1  # simplified: no Fz dependence without PDY2
        DVyk = muy * Fz * (p.RVY1 + p.RVY3) * np.cos(np.arctan(p.RVY4 * alpha))
        SVyk = DVyk * np.sin(p.RVY5 * np.arctan(p.RVY6 * kappa))
        return SVyk

    # ── Combined forces ───────────────────────────────────────────────────────

    def Fx(self, kappa: ArrayLike, alpha: ArrayLike, Fz: ArrayLike) -> ArrayLike:
        """Combined longitudinal force Fx [N].

        Parameters
        ----------
        kappa : float or array   longitudinal slip [-]
        alpha : float or array   slip angle [rad]
        Fz    : float or array   normal load [N]
        """
        return self._Gxa(kappa, alpha) * self.Fx0(kappa, Fz)

    def Fy(self, kappa: ArrayLike, alpha: ArrayLike, Fz: ArrayLike) -> ArrayLike:
        """Combined lateral force Fy [N]."""
        return self._Gyk(kappa, alpha, Fz) * self.Fy0(alpha, Fz) + self._SVyk(kappa, alpha, Fz)

    def forces(self, kappa: ArrayLike, alpha: ArrayLike, Fz: ArrayLike
               ) -> tuple[ArrayLike, ArrayLike]:
        """Return (Fx, Fy) combined forces [N]."""
        return self.Fx(kappa, alpha, Fz), self.Fy(kappa, alpha, Fz)

    # ── Convenience constructors ──────────────────────────────────────────────

    @classmethod
    def from_default(cls) -> "Tyre":
        """Return a Tyre instance with default TBRe26 (Updated16) coefficients."""
        from .params import default_tyre_params
        return cls(default_tyre_params())

    @classmethod
    def from_tir(cls, lat_path: Union[str, Path], long_path: Union[str, Path]) -> "Tyre":
        """Return a Tyre instance loaded from two .tir files."""
        return cls(tyre_params_from_tir(lat_path, long_path))

    # ── Convenience: cornering stiffness ─────────────────────────────────────

    def cornering_stiffness(self, Fz: float) -> float:
        """dFy/dalpha at alpha=0 [N/rad].  Negative for standard SAE convention."""
        h = 1e-5
        return float((self.Fy0(h, Fz) - self.Fy0(-h, Fz)) / (2 * h))

    def longitudinal_stiffness(self, Fz: float) -> float:
        """dFx/dkappa at kappa=0 [N].  Positive (drive stiffness)."""
        h = 1e-5
        return float((self.Fx0(h, Fz) - self.Fx0(-h, Fz)) / (2 * h))
