"""Sweep a design over magnet thickness and turns, then report the best case.

Run from any folder: python examples/sweep_a_design.py
Needs the optional Gmsh package (pip install "polecraft[mesh]").

The 12-slot, 10-pole example motor is solved at every combination of magnet
thickness and turns per coil, in several processes at once. Each case gives
the torque at 10 A peak with the current in line with the rotor, the copper
loss at that current and the torque per root watt of copper loss. The sweep
prints how long it took, writes the comparison table and a picture of the
cases no other case beats, and writes a PDF report of the one of those with
the most torque per root watt that the design checks do not warn about.

The steel curve and the magnet are placeholders, not the grades the design
names, so the numbers show how a sweep works, not how this design performs;
the report's notice says so. A design the checks warn about (here, turns that
fill the slot too much) still runs, and its warning is printed after the
table. Give ``store=`` to ``run_sweep`` and a stopped sweep run again skips
the cases it has done. At this size the processes' start-up costs about as
much as they save: the speed-up is in larger sweeps, see docs/benchmarks.md.

Writes sweep_12s10p_table.md, sweep_12s10p_trade_off.png and
sweep_12s10p_report.pdf in the current folder.
"""

import math
import sys
from pathlib import Path

from polecraft import load_design, machine_for
from polecraft.core.materials import load_material
from polecraft.core.mesh import build_mesh, require_gmsh
from polecraft.core.post import torque
from polecraft.core.problem import build_problem
from polecraft.core.solver import solve
from polecraft.studies.copper_loss import copper_loss
from polecraft.studies.report import comparison_table, plot_trade_off, trade_off, write_design_report, write_table
from polecraft.studies.sweep import design_for, run_sweep, usable_cores

DESIGN = Path(__file__).resolve().parents[1] / "designs" / "qdd_outer_12s10p.yaml"
CURRENT = 10.0  # peak phase current in amperes
VALUES = {
    "geometry.magnet.thickness_mm": [1.5, 2.0, 2.5],
    "winding.turns_per_coil": [14, 20, 26],
}
OBJECTIVES = {"torque": "max", "copper_loss": "min"}
UNITS = {
    "torque": "N m",
    "copper_loss": "W",
    "torque_per_root_watt": "N m per sqrt(W)",
    "geometry.magnet.thickness_mm": "mm",
    "winding.turns_per_coil": "turns",
}


def materials_for(design):
    """The stand-in steel and magnet, under the names the design gives them."""
    return {
        design.steel.stator: load_material("generic_35A_placeholder"),
        design.magnet.material: load_material("generic_NdFeB_placeholder"),
    }


def evaluate(design):
    """One case: torque and copper loss at CURRENT. A top-level function, so each worker can import it."""
    machine = machine_for(design)
    mesh = build_mesh(machine.build_geometry())
    problem = build_problem(machine, mesh, materials_for(design), current=CURRENT)
    result = torque(problem, solve(problem))
    loss = copper_loss(machine, CURRENT).power
    return {"torque": result, "copper_loss": loss, "torque_per_root_watt": result / math.sqrt(loss)}


def main() -> None:
    try:
        require_gmsh()  # in the workers a missing Gmsh would only fail every case
    except ImportError as error:
        sys.exit(str(error))  # the message says how to install it
    base = load_design(DESIGN)
    # Each worker starts fresh and imports this script, which is why the sweep
    # runs under the guard at the bottom of the file.
    workers = min(4, usable_cores())
    sweep = run_sweep(base, VALUES, evaluate, workers=workers, progress=print)

    print()
    print(sweep.report())
    print()
    print(comparison_table(sweep, sort_by="torque_per_root_watt", descending=True, objectives=OBJECTIVES))
    for case in sweep.failed:
        print(f"failed: {case.values}: {case.error}")
    warned = [case for case in sweep.ok if case.warnings]
    for case in warned:
        print(f"warning for {case.values}: {'; '.join(case.warnings)}")

    table = write_table(sweep, "sweep_12s10p_table.md", sort_by="torque_per_root_watt",
                        descending=True, objectives=OBJECTIVES)
    picture = plot_trade_off(sweep, OBJECTIVES, "sweep_12s10p_trade_off.png",
                             title="12s10p sweep, placeholder steel and magnet")
    kept = trade_off(sweep, OBJECTIVES)
    print(f"{len(kept)} of {len(sweep.ok)} cases are not beaten on torque and copper loss together")

    # Among the cases nothing beats, one the design checks warn about is not a candidate.
    best = max(
        (case for case in kept if not case.warnings),
        key=lambda case: case.results["torque_per_root_watt"],
    )
    design = design_for(base, best.values)
    report = write_design_report(
        "sweep_12s10p_report.pdf", design, {**best.values, **best.results},
        title="Best case of the 12s10p sweep, by torque per root watt of copper loss",
        units=UNITS, materials=materials_for(design), figures=[picture.name],
        notes=(f"Torque at {CURRENT:g} A peak, current in line with the rotor, from one field solve.",),
    )
    print(f"best case: {best.values}, {best.results['torque_per_root_watt']:.4f} N m per sqrt(W)")
    print(f"table: {table}")
    print(f"picture: {picture}")
    print(f"report: {report}")


if __name__ == "__main__":
    main()
