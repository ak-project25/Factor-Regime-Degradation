"""
params.py — TBRe26 vehicle and tyre parameter dataclasses.

All values in SI units (m, kg, N, Nm, rad).
Sign convention: x forward, y left, z up (SAE vehicle axes).
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import List, Tuple


@dataclass
class VehicleParams:
    """All TBRe26 vehicle parameters with derived quantities computed in __post_init__."""

    # ── Mass & geometry ───────────────────────────────────────────────────────
    m: float = 268.0          # total mass [kg]  (200 kg car + 68 kg driver)
    hcog: float = 0.28        # CoG height above ground [m]
    front_weight_dist: float = 0.48   # static front weight fraction [-]
    L: float = 1.530          # wheelbase [m]
    TF: float = 1.200         # front track width [m]
    TR: float = 1.190         # rear track width [m]

    # ── Aerodynamics ──────────────────────────────────────────────────────────
    CL: float = 4.3           # lift coefficient (downforce positive) [-]
    Cd: float = 1.5           # drag coefficient [-]
    A: float = 1.0            # frontal / reference area [m²]
    aero_balance: float = 0.50  # fraction of aero downforce on front axle [-]
    rho_air: float = 1.225    # air density [kg/m³]

    # ── Springs (linear spring rate at spring, not at wheel) ─────────────────
    k_spring_f: float = 52_530.0   # front spring rate [N/m]
    k_spring_r: float = 52_530.0   # rear spring rate [N/m]
    MR_f: float = 0.929            # front motion ratio (wheel / spring) [-]
    MR_r: float = 0.958            # rear motion ratio [-]

    # ── Anti-roll bars ────────────────────────────────────────────────────────
    k_arb_f: float = 33_857.0      # front ARB rate [N/m at wheel end]
    k_arb_r: float = 88_231.0      # rear ARB rate [N/m at wheel end]
    MR_arb_f: float = 0.500        # front ARB motion ratio [-]
    MR_arb_r: float = 0.359        # rear ARB motion ratio [-]

    # ── Tyre vertical stiffness ───────────────────────────────────────────────
    kz_tyre_f: float = 96_000.0   # front tyre vertical stiffness [N/m]
    kz_tyre_r: float = 96_000.0   # rear tyre vertical stiffness [N/m]

    # ── Chassis ───────────────────────────────────────────────────────────────
    k_chassis: float = 4_200.0    # torsional stiffness [Nm/deg]

    # ── Steering ──────────────────────────────────────────────────────────────
    steer_ratio: float = 10.0     # steering wheel angle / rack (wheel) angle [-]
    ackermann: float = -0.67      # Ackermann factor: -1 = full anti, 0 = parallel, +1 = full

    # ── Drivetrain ────────────────────────────────────────────────────────────
    R_wheel: float = 0.203                 # wheel rolling radius [m]
    n_motors: int = 4                      # number of motors
    drive_axle: str = "rear"               # "rear" = RWD, "front" = FWD, "all" = AWD
    peak_torque_per_motor: float = 21.83   # peak motor torque [Nm]

    # AccCmd [0..100] → torque scalar [0..1]; negative AccCmd = braking (torque<0)
    throttle_map: List[Tuple[float, float]] = field(default_factory=lambda: [
        (0.0,   0.00),
        (3.0,   0.00),
        (10.0,  0.25),
        (95.0,  1.00),
        (100.0, 1.00),
    ])

    # ── Physical constants ────────────────────────────────────────────────────
    g: float = 9.81   # gravitational acceleration [m/s²]

    # ── Derived (computed in __post_init__) ───────────────────────────────────
    # These are NOT constructor arguments; they are computed automatically.
    lf: float = field(init=False)   # CoG to front axle [m]
    lr: float = field(init=False)   # CoG to rear axle [m]
    Wf: float = field(init=False)   # static front axle load [N]
    Wr: float = field(init=False)   # static rear axle load [N]
    keff_f: float = field(init=False)  # effective wheel-rate, front [N/m]
    keff_r: float = field(init=False)  # effective wheel-rate, rear [N/m]
    K_roll_f: float = field(init=False)  # front axle roll stiffness [Nm/rad]
    K_roll_r: float = field(init=False)  # rear axle roll stiffness [Nm/rad]

    def __post_init__(self) -> None:
        self.lf = self.L * self.front_weight_dist    # 0.7344 m
        self.lr = self.L - self.lf                   # 0.7956 m
        self.Wf = self.m * self.g * self.lr / self.L
        self.Wr = self.m * self.g * self.lf / self.L
        # Effective wheel rate = spring_rate * MR² + arb_rate * MR_arb²
        self.keff_f = self.k_spring_f * self.MR_f**2 + self.k_arb_f * self.MR_arb_f**2
        self.keff_r = self.k_spring_r * self.MR_r**2 + self.k_arb_r * self.MR_arb_r**2
        # Roll stiffness per axle [Nm/rad]
        # K_roll = keff * (track/2)^2  (both wheels in parallel, factor of 2 already in track²)
        self.K_roll_f = self.keff_f * (self.TF / 2.0) ** 2
        self.K_roll_r = self.keff_r * (self.TR / 2.0) ** 2

    def throttle_scalar(self, AccCmd: float) -> float:
        """Interpolate throttle map: AccCmd [0..100] → torque scalar [0..1].

        Negative AccCmd uses a linear brake model (returns negative scalar).
        """
        import numpy as np
        if AccCmd >= 0.0:
            cmds, scalars = zip(*self.throttle_map)
            return float(np.interp(AccCmd, cmds, scalars))
        else:
            # Braking: linear 0 → -1 over AccCmd = 0 → -100
            return AccCmd / 100.0


@dataclass
class TyreParams:
    """Pacejka MF5.2 coefficients for one tyre.

    Lateral and longitudinal coefficients are combined into one set.
    Combined-slip weighting parameters use MF5.2 literature defaults
    when not specified in the .tir file.
    """

    FNOMIN: float = 1500.0    # nominal vertical load [N]

    # ── Pure longitudinal (Fx0) ───────────────────────────────────────────────
    PCX1: float = 1.467        # longitudinal shape factor [-]
    PDX1: float = 1.68         # longitudinal peak friction factor [-]
    PEX1: float = -1.0         # longitudinal curvature factor [-]
    PKX1: float = 27.7543      # longitudinal slip stiffness factor [1/unit slip]

    # ── Pure lateral (Fy0) ────────────────────────────────────────────────────
    PCY1: float = 1.5394       # lateral shape factor [-]
    PDY1: float = 2.1439       # lateral peak friction factor [-]
    PEY1: float = -0.8057      # lateral curvature factor [-]
    PKY1: float = -25.0674     # lateral stiffness factor (negative → correct SAE sign)
    PHY1: float = 0.0          # lateral horizontal shift [rad]
    PVY1: float = 0.0          # lateral vertical shift factor [-]

    # ── Combined slip — Gxa (kappa → Fx weighting) ───────────────────────────
    RBX1: float = 13.0         # stiffness factor for Gxa
    RBX2: float = 9.0          # shape factor for Gxa
    RCX1: float = 1.0          # curvature factor for Gxa
    REX1: float = 0.0          # curvature factor for Gxa
    RHX1: float = 0.0          # shift for Gxa

    # ── Combined slip — Gyk (alpha → Fy weighting) ───────────────────────────
    RBY1: float = 10.0         # stiffness factor for Gyk
    RBY2: float = 1.5          # shape factor for Gyk
    RCY1: float = 1.0          # curvature factor for Gyk
    REY1: float = 0.0          # curvature factor for Gyk
    RHY1: float = 0.0          # shift for Gyk

    # ── Combined slip — SVyk (kappa-induced Fy shift) ────────────────────────
    RVY1: float = 0.0
    RVY3: float = 0.0
    RVY4: float = 20.0
    RVY5: float = 2.0
    RVY6: float = 10.0


def default_tyre_params() -> TyreParams:
    """Return TBRe26 default combined tyre parameters (TBRe26 Updated16 set)."""
    return TyreParams()
