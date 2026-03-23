# tbre26_vdyn — TBRe26 Vehicle Dynamics Package

A quasi-static steady-state vehicle dynamics model for the TBRe26 Formula Student car,
implemented in pure Python with NumPy. Produces GG (friction circle) performance envelopes
using a full Pacejka MF5.2 combined-slip tyre model and a Newton-Raphson equilibrium solver.

---

## What is a GG Envelope?

A **GG diagram** (also called a friction circle or g-g plot) shows the combined
longitudinal (`Ax`) and lateral (`Ay`) acceleration capability of a vehicle. Each point
represents a steady-state equilibrium — a cornering/braking/acceleration condition the
car can sustain indefinitely. The outer boundary of the scatter is the **GG envelope**:
the performance limit of the vehicle at a given speed.

The GG envelope is the key deliverable of quasi-static lap simulation and is used to:
- Size tyre performance requirements
- Evaluate suspension tuning (spring rates, ARB)
- Quantify aero sensitivity
- Construct `v-a` tables for lap time simulation

---

## Model Overview: Quasi-Static Steady-State Solver

This is **not** a time-domain lap simulator. It is a **steady-state equilibrium finder**.

### Problem Statement

Given vehicle speed `Vx`, front wheel steer angle `delta`, and acceleration command `AccCmd`,
find the chassis slip angle `beta` and yaw rate `r` such that:

```
Mz(beta, r)       = 0      (zero net yaw moment → equilibrium)
Ay(beta, r) - Vx*r = 0    (kinematic consistency: centripetal = tyre lateral)
```

The solver finds this equilibrium via **Newton-Raphson iteration**. Once converged,
the resulting `Ax` and `Ay` are one point on the GG envelope.

Sweeping over a grid of `(delta, AccCmd)` at multiple speeds produces the full envelope.

### Degrees of Freedom

The 7 DoF quasi-static model considers:
- Longitudinal dynamics (Ax, tyre Fx, drag)
- Lateral dynamics (Ay, tyre Fy)
- Yaw dynamics (Mz, moment balance)
- Per-wheel normal load (static + longitudinal + lateral load transfer + aero)
- Per-wheel slip state (alpha, kappa) and combined-slip tyre forces

---

## Sign Convention (SAE Vehicle Axes)

| Symbol  | Positive direction |
|---------|--------------------|
| `x`     | Forward (nose direction) |
| `y`     | Left |
| `z`     | Up |
| `beta`  | Nose-left (velocity vector points right of vehicle x-axis) |
| `r`     | Yaw-left (anticlockwise from above) |
| `delta` | Steer-left (positive rack angle turns front wheels left) |
| `Fx`    | Forward (drive force) |
| `Fy`    | Leftward (positive cornering force on left turn) |
| `Mz`    | Leftward yaw (anticlockwise from above) |
| `alpha` | Positive slip angle when velocity vector points right of wheel heading |
| `kappa` | Positive for driven wheel (omega * R > Vx) |

---

## Package Structure

```
tbre26_vdyn/
├── README.md
├── requirements.txt
├── tbre26_vdyn/
│   ├── __init__.py       — public API imports
│   ├── params.py         — VehicleParams + TyreParams dataclasses
│   ├── tyre.py           — MF5.2 Tyre class + .tir file parser
│   ├── dynamics.py       — force/moment evaluation per state
│   ├── solver.py         — Newton-Raphson steady-state solver
│   ├── gg_sweep.py       — GGSweep class + CLI entry point
│   └── plotting.py       — GG, tyre curve, load transfer plots
├── notebooks/
│   ├── 01_tyre_model.ipynb     — Tyre curve explorer
│   ├── 02_single_point.ipynb   — Single steady-state solve walkthrough
│   ├── 03_gg_envelope.ipynb    — Full GGV sweep at 3 speeds
│   └── 04_sensitivity.ipynb    — Spring/ARB/aero sensitivity
├── tests/
│   ├── test_tyre.py
│   ├── test_dynamics.py
│   └── test_solver.py
└── data/
    ├── Updated16Lat.tir
    └── Updated16Long.tir
```

---

## Quick Start

### Install dependencies

```bash
pip install -r requirements.txt
```

### Run from Python

```python
from tbre26_vdyn.params import VehicleParams
from tbre26_vdyn.tyre import Tyre
from tbre26_vdyn.solver import NewtonSolver
from tbre26_vdyn.gg_sweep import GGSweep
import numpy as np

vp = VehicleParams()
tyre = Tyre.from_default()

# Single solve: Vx=20 m/s, steer=5 deg, coast
solver = NewtonSolver(vp, tyre)
x, converged, n = solver.solve(
    Vx=20.0,
    delta_rack=np.radians(5.0),
    AccCmd=0.0,
)
print(f"beta={np.degrees(x[0]):.2f} deg, r={x[1]:.3f} rad/s")

# GG sweep
sweep = GGSweep(vp, tyre)
df = sweep.run(vx_list=[15.0, 20.0, 25.0])
print(df.head())
```

### CLI

```bash
python -m tbre26_vdyn.gg_sweep --vx 15 20 25 --output results.csv
```

Options:
```
--vx          Forward speeds in m/s (space-separated)
--output      Output CSV path (default: results.csv)
--delta-max   Maximum steer angle in rad (default: 0.30)
--n-delta     Steer grid points (default: 31)
--acccmd-max  Maximum AccCmd (default: 100)
--n-acccmd    AccCmd grid points (default: 41)
--tol         Newton convergence tolerance (default: 0.25)
--lat-tir     Path to lateral .tir file
--long-tir    Path to longitudinal .tir file
```

### Run notebooks

```bash
jupyter lab notebooks/
```

### Run tests

```bash
pytest tests/ -v
```

---

## Tyre Model: Pacejka MF5.2

The tyre model is implemented from scratch in `tyre.py` using NumPy. It follows the
MF5.2 formulation from Pacejka (2012), "Tyre and Vehicle Dynamics", 3rd ed., Elsevier.

### Pure slip

**Longitudinal (Fx0):**
```
Cx = PCX1
Dx = PDX1 * Fz
Kxk = PKX1 * Fz
Bx = Kxk / (Cx * Dx)
Fx0 = Dx * sin(Cx * arctan(Bx*kappa - Ex*(Bx*kappa - arctan(Bx*kappa))))
```

**Lateral (Fy0):**
```
Cy = PCY1
Dy = PDY1 * Fz
Ky = PKY1 * Fz
By = Ky / (Cy * Dy)
Fy0 = Dy * sin(Cy * arctan(By*alpha - Ey*(By*alpha - arctan(By*alpha)))) + SVy
```

### Combined slip (MF5.2 weighting functions)

```
Fx = Gxa(kappa, alpha) * Fx0(kappa, Fz)
Fy = Gyk(kappa, alpha) * Fy0(alpha, Fz) + SVyk(kappa, alpha, Fz)
```

Where `Gxa` and `Gyk` are cosine-based reduction factors for cross-coupling.

---

## Adding a New Tyre File

1. Place your `.tir` file in the `data/` directory (standard Pacejka ASCII format).
2. Load it:
   ```python
   from tbre26_vdyn.tyre import tyre_params_from_tir, Tyre
   tp = tyre_params_from_tir("data/MyLat.tir", "data/MyLong.tir")
   tyre = Tyre(tp)
   ```
3. The parser reads `KEY = VALUE` lines, ignores `!` comments and `[SECTION]` headers,
   and strips inline `$` comments. Unknown keys are ignored; missing MF5.2 keys fall
   back to package defaults.

The `.tir` format expected:
```
! Comment line (ignored)
[SECTION_NAME]         (ignored)
KEY = VALUE            $ inline comment (ignored)
```

---

## Newton-Raphson Solver

The solver (`solver.py`) finds equilibrium `x = [beta, r]` via:

```
residual(x) = W * [Mz(beta, r); Ay(beta, r) - Vx*r]
W = diag([1/800, 1])
```

**Algorithm:**
1. Initial guess: `r = Vx * delta / L` (linear bicycle model), `beta = 0`
2. Finite-difference Jacobian: `J[:, i] = (res(x + h*ei) - res(x)) / h`, `h = 1e-3`
3. Newton step: solve `(W*J) * dx = -(W*res)`
4. Armijo line search: try `alpha` in `{1.0, 0.5, 0.25, 0.1}`
5. Clamp: `beta ∈ [-0.15, 0.15]`, `r ∈ [0.01, 3.0]`
6. Convergence: `||W*res|| < 0.25`
7. Warm start: reuse previous converged solution as initial guess

---

## Validation Targets

At `Vx=20 m/s`, `AccCmd=0` (coast), `beta=0`, `r=0`:
- `Ax ≈ -1.37 m/s²` (drag only, no tyre longitudinal)
- `Ay = 0.0 m/s²`
- `Mz = 0.0 Nm`

Peak capability (tyre limited):
- `|Ay|_max ≈ 21 m/s²` (≈2.1g) at `Vx=20 m/s`
- `|Ax|_max ≈ 20 m/s²` (≈2.0g) braking

---

## TBRe26 Vehicle Parameters

| Parameter | Value | Unit |
|-----------|-------|------|
| Total mass | 268 | kg |
| CoG height | 0.28 | m |
| Front weight dist. | 48% | — |
| Wheelbase | 1.530 | m |
| Front track | 1.200 | m |
| Rear track | 1.190 | m |
| CL (downforce) | 4.3 | — |
| Cd (drag) | 1.5 | — |
| Aero balance | 50% front | — |
| Front spring rate | 52,530 | N/m |
| Rear spring rate | 52,530 | N/m |
| Front ARB rate | 33,857 | N/m |
| Rear ARB rate | 88,231 | N/m |
| Peak torque/motor | 21.83 | Nm |
| Wheel radius | 0.203 | m |
| Steering ratio | 10 | — |
| Ackermann | -67% | — |

---

## References

- Pacejka, H.B. (2012). *Tyre and Vehicle Dynamics*, 3rd ed. Elsevier.
- Milliken, W.F. & Milliken, D.L. (1995). *Race Car Vehicle Dynamics*. SAE International.
