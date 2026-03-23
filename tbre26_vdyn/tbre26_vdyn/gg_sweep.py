"""
gg_sweep.py — GG (friction circle) envelope sweep.

Runs the quasi-static solver over a grid of (delta, AccCmd) at one or more
speeds and returns results as a pandas DataFrame.

CLI usage:
    python -m tbre26_vdyn.gg_sweep --vx 15 20 25 --output results.csv

DataFrame columns: Vx, delta, AccCmd, Ax, Ay, beta, r, converged
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Optional, Sequence

import numpy as np
import pandas as pd

from .dynamics import compute_equilibrium_forces
from .params import VehicleParams, default_tyre_params
from .solver import NewtonSolver
from .tyre import Tyre, tyre_params_from_tir


class GGSweep:
    """Run a GG envelope sweep over a (delta, AccCmd) grid.

    Parameters
    ----------
    vp   : VehicleParams
    tyre : Tyre
    """

    def __init__(self, vp: VehicleParams, tyre: Tyre) -> None:
        self.vp = vp
        self.tyre = tyre

    def run(
        self,
        vx_list: Sequence[float],
        delta_range: Optional[np.ndarray] = None,
        AccCmd_range: Optional[np.ndarray] = None,
        tol: float = 0.25,
        verbose: bool = True,
    ) -> pd.DataFrame:
        """Execute the sweep.

        Parameters
        ----------
        vx_list      : list of forward speeds [m/s]
        delta_range  : front wheel steer angles [rad].
                       Default: linspace(−0.30, 0.30, 31)
        AccCmd_range : accelerator commands [−100 … 100].
                       Default: linspace(−100, 100, 41)
        tol          : Newton convergence tolerance
        verbose      : print progress

        Returns
        -------
        pd.DataFrame with columns:
            Vx, delta, AccCmd, Ax, Ay, beta, r, converged
        """
        if delta_range is None:
            delta_range = np.linspace(-0.30, 0.30, 31)
        if AccCmd_range is None:
            AccCmd_range = np.linspace(-100.0, 100.0, 41)

        records = []
        total = len(vx_list) * len(delta_range) * len(AccCmd_range)
        done = 0

        for Vx in vx_list:
            solver = NewtonSolver(self.vp, self.tyre, tol=tol)

            for delta in delta_range:
                solver.reset_warm_start()

                for AccCmd in AccCmd_range:
                    x, converged, n_iter = solver.solve(Vx, delta, AccCmd)
                    beta, r = x

                    out = compute_equilibrium_forces(
                        Vx, beta, r, delta, AccCmd, self.vp, self.tyre
                    )

                    records.append({
                        "Vx": Vx,
                        "delta": delta,
                        "AccCmd": AccCmd,
                        "Ax": out["Ax"],
                        "Ay": out["Ay"],
                        "beta": beta,
                        "r": r,
                        "converged": converged,
                        "n_iter": n_iter,
                    })

                    done += 1

            if verbose:
                n_conv = sum(rec["converged"] for rec in records
                             if rec["Vx"] == Vx)
                n_total_vx = len(delta_range) * len(AccCmd_range)
                pct = 100.0 * n_conv / n_total_vx
                print(f"  Vx={Vx:5.1f} m/s  converged: {n_conv}/{n_total_vx} ({pct:.0f}%)")

        df = pd.DataFrame(records)
        return df


# ─────────────────────────────────────────────────────────────────────────────
# CLI entry point
# ─────────────────────────────────────────────────────────────────────────────

def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="python -m tbre26_vdyn.gg_sweep",
        description="Run TBRe26 GG envelope sweep and save to CSV.",
    )
    p.add_argument(
        "--vx", nargs="+", type=float, default=[20.0],
        metavar="VX", help="Forward speed(s) in m/s (default: 20)"
    )
    p.add_argument(
        "--output", type=str, default="results.csv",
        metavar="FILE", help="Output CSV path (default: results.csv)"
    )
    p.add_argument(
        "--delta-max", type=float, default=0.30,
        metavar="RAD", help="Maximum wheel steer angle [rad] (default: 0.30)"
    )
    p.add_argument(
        "--n-delta", type=int, default=31,
        metavar="N", help="Number of steer angle grid points (default: 31)"
    )
    p.add_argument(
        "--acccmd-max", type=float, default=100.0,
        metavar="CMD", help="Maximum AccCmd (default: 100)"
    )
    p.add_argument(
        "--n-acccmd", type=int, default=41,
        metavar="N", help="Number of AccCmd grid points (default: 41)"
    )
    p.add_argument(
        "--tol", type=float, default=0.25,
        metavar="TOL", help="Newton convergence tolerance (default: 0.25)"
    )
    p.add_argument(
        "--lat-tir", type=str, default=None,
        metavar="FILE", help="Path to lateral .tir file (optional)"
    )
    p.add_argument(
        "--long-tir", type=str, default=None,
        metavar="FILE", help="Path to longitudinal .tir file (optional)"
    )
    return p


def main(argv: Optional[Sequence[str]] = None) -> None:
    parser = _build_parser()
    args = parser.parse_args(argv)

    vp = VehicleParams()

    # Load tyre params from .tir if provided, else use defaults
    if args.lat_tir and args.long_tir:
        tp = tyre_params_from_tir(args.lat_tir, args.long_tir)
    else:
        # Try to find data/ directory relative to this file
        data_dir = Path(__file__).parent.parent / "data"
        lat_path = data_dir / "Updated16Lat.tir"
        long_path = data_dir / "Updated16Long.tir"
        if lat_path.exists() and long_path.exists():
            tp = tyre_params_from_tir(lat_path, long_path)
        else:
            tp = default_tyre_params()

    tyre = Tyre(tp)
    sweep = GGSweep(vp, tyre)

    delta_range = np.linspace(-args.delta_max, args.delta_max, args.n_delta)
    AccCmd_range = np.linspace(-args.acccmd_max, args.acccmd_max, args.n_acccmd)

    print(f"TBRe26 GG sweep: Vx={args.vx} m/s, "
          f"{args.n_delta} steer pts × {args.n_acccmd} AccCmd pts")

    df = sweep.run(args.vx, delta_range, AccCmd_range, tol=args.tol)

    df.to_csv(args.output, index=False)
    n_conv = df["converged"].sum()
    print(f"\nSaved {len(df)} rows to '{args.output}'  "
          f"({n_conv}/{len(df)} converged, {100*n_conv/len(df):.1f}%)")


if __name__ == "__main__":
    main()
