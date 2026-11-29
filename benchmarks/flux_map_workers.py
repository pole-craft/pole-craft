"""Time one flux map with core loss, and the efficiency map from it, with 1, 2, 4, ... workers.

A manual tool, not part of the tests. Needs Gmsh. Run from the repository,
with nothing else running:

    python benchmarks/flux_map_workers.py
    python benchmarks/flux_map_workers.py --workers 1 4 8

The map is of the reference design (36 slots, 42 poles) on its repeating
slice at the default mesh, with the placeholder steel and magnet of the
FEMM checks and the M270-35A core-loss data: 7 d currents from -20 to 0 A
by 7 q currents from 0 to 20 A, 24 rotor angles each and one more for the
core loss. The efficiency map is then made from it over 12 speeds and 11
torques. The wall time of each worker count, the speed-up over one worker,
where the time of the looped map went, and a check that every count gives
the looped maps to the last digit are written to
benchmarks/flux_map_workers.json and printed.
"""

from __future__ import annotations

import argparse
import datetime
import json
import time
from pathlib import Path

import numpy as np

from polecraft import load_design, machine_for
from polecraft.benchmark import machine_info
from polecraft.core.materials import Magnet, load_core_loss, load_material
from polecraft.core.mesh import build_mesh
from polecraft.core.winding import end_winding_inductance, phase_winding
from polecraft.studies.efficiency import efficiency_map
from polecraft.studies.flux_map import flux_map
from polecraft.studies.sweep import usable_cores
from polecraft.studies.torque_speed import phase_limits

ROOT = Path(__file__).resolve().parents[1]
DESIGN = "designs/qdd_outer_36s42p.yaml"
STEEL = "generic_35A_placeholder"
REMANENCE, PERMEABILITY = 1.2, 1.05
D_AXIS = np.linspace(-20.0, 0.0, 7)  # A
Q_AXIS = np.linspace(0.0, 20.0, 7)  # A
POINTS = 24
# Drive limits for the efficiency map: supply volts and peak phase amperes.
SUPPLY, CURRENT = 24.0, 20.0
# Mechanical rad/s; with 21 pole pairs 67 to 969 Hz, inside the 50 to 1000 Hz
# the loss data was fitted over.
SPEEDS = np.linspace(20.0, 290.0, 12)
TORQUES = np.linspace(0.0, 4.0, 11)  # N m
GRIDS = ("d_linkage", "q_linkage", "torque", "hysteresis", "eddy", "excess")
RESULTS = ("torque", "d_current", "q_current", "copper_loss", "core_loss", "efficiency")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--workers", type=int, nargs="+", default=None, help="worker counts to time")
    parser.add_argument("--output", default=str(ROOT / "benchmarks" / "flux_map_workers.json"))
    arguments = parser.parse_args()
    cores = usable_cores()
    counts = arguments.workers or [n for n in (1, 2, 4, 8) if n <= cores]
    machine = machine_for(load_design(ROOT / DESIGN))
    mesh = build_mesh(machine.build_geometry())
    design = machine.design
    materials = {
        design.steel.stator: load_material(STEEL),
        design.magnet.material: Magnet(remanence=REMANENCE, relative_permeability=PERMEABILITY),
    }
    losses = {design.steel.stator: load_core_loss(design.steel.stator)}
    winding = phase_winding(machine)
    voltage, current = phase_limits(winding, SUPPLY, CURRENT)
    limits = (voltage, current, winding.resistance(), end_winding_inductance(machine).estimate)

    looped = None
    rows = []
    for workers in counts:
        began = time.perf_counter()
        fmap = flux_map(machine, mesh, materials, D_AXIS, Q_AXIS, points=POINTS, losses=losses, workers=workers)
        map_seconds = time.perf_counter() - began
        began = time.perf_counter()
        result = efficiency_map(fmap, SPEEDS, TORQUES, *limits)
        efficiency_seconds = time.perf_counter() - began
        if looped is None:
            looped = (fmap, result)
        same = all(np.array_equal(getattr(fmap, n), getattr(looped[0], n)) for n in GRIDS) and all(
            np.array_equal(getattr(result, n), getattr(looped[1], n), equal_nan=True) for n in RESULTS
        )
        rows.append({
            "workers": fmap.workers,
            "flux_map_seconds": map_seconds,
            "efficiency_map_seconds": efficiency_seconds,
            "same_as_looped": same,
        })
        print(rows[-1])
    one = next((row["flux_map_seconds"] for row in rows if row["workers"] == 1), None)
    for row in rows:
        row["speed_up"] = one / row["flux_map_seconds"] if one else None

    data = {
        "date": datetime.date.today().isoformat(),
        "machine": machine_info(),
        "usable_cores": cores,
        "design": DESIGN,
        "nodes": len(mesh.nodes),
        "grid_points": D_AXIS.size * Q_AXIS.size,
        "angles_per_point": POINTS + 1,
        "looped_sections": dict(looped[0].timings.stages) if looped[0].workers == 1 else None,
        "runs": rows,
    }
    Path(arguments.output).write_text(json.dumps(data, indent=1) + "\n", encoding="utf-8")
    print(table(data))


def table(data: dict) -> str:
    """The table that docs/benchmarks.md quotes."""
    lines = ["| Workers | Flux map (s) | Speed-up | Efficiency map (s) | Same as looped |",
             "|---:|---:|---:|---:|---|"]
    for row in data["runs"]:
        speed = f"{row['speed_up']:.2f}" if row["speed_up"] else "-"
        lines.append(f"| {row['workers']} | {row['flux_map_seconds']:.1f} | {speed} | "
                     f"{row['efficiency_map_seconds']:.1f} | {'yes' if row['same_as_looped'] else 'NO'} |")
    return "\n".join(lines)


if __name__ == "__main__":
    main()
