"""
tbre26_vdyn — TBRe26 Formula Student vehicle dynamics package.

Quasi-static 7-DoF steady-state evaluator using Pacejka MF5.2 tyre model.

Quick start
-----------
>>> from tbre26_vdyn.params import VehicleParams
>>> from tbre26_vdyn.tyre import Tyre
>>> from tbre26_vdyn.dynamics import VehicleDynamics
>>> from tbre26_vdyn.solver import NewtonSolver
>>>
>>> vp = VehicleParams()
>>> tyre = Tyre.from_default()
>>> solver = NewtonSolver(vp, tyre)
>>> x, converged, n = solver.solve(Vx=20.0, delta_rack=0.05, AccCmd=0.0)
>>> print(f"beta={x[0]:.4f} rad, r={x[1]:.4f} rad/s, converged={converged}")
"""
from .params import VehicleParams, TyreParams, default_tyre_params
from .tyre import Tyre, parse_tir, tyre_params_from_tir
from .dynamics import VehicleDynamics, compute_equilibrium_forces
from .solver import NewtonSolver, newton_solve
from .gg_sweep import GGSweep

__version__ = "0.1.0"
__all__ = [
    "VehicleParams",
    "TyreParams",
    "default_tyre_params",
    "Tyre",
    "parse_tir",
    "tyre_params_from_tir",
    "VehicleDynamics",
    "compute_equilibrium_forces",
    "NewtonSolver",
    "newton_solve",
    "GGSweep",
]
