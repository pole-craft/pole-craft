"""A QDD motor from its design file to its torque-speed curve.

Run from any folder: python examples/qdd_motor_start_to_finish.py
Needs the optional Gmsh package (pip install "polecraft[mesh]").

The 36-slot, 42-pole outer-rotor example motor: its winding, mesh, torque
and back-EMF, inductance, motor constant, end-effect factor and stall time,
and the most torque at each speed on a 24 V drive. The steel is the
library's M270-35A; the magnet is a placeholder, not a datasheet grade, so
the numbers show how the steps fit together, not the performance of a
motor. docs/worked_example.md goes through the same steps and explains what
each result means.
"""

import math
import sys
from pathlib import Path

import numpy as np

from polecraft import load_design, machine_for
from polecraft.core.materials import load_material
from polecraft.core.mesh import build_mesh
from polecraft.core.winding import end_winding_inductance, phase_winding
from polecraft.studies.back_emf import back_emf
from polecraft.studies.end_effect import end_effect
from polecraft.studies.flux_map import flux_map
from polecraft.studies.inductance import inductance
from polecraft.studies.loaded_torque import loaded_torque
from polecraft.studies.mechanical import motor_constant
from polecraft.studies.stall_heating import stall_heating
from polecraft.studies.torque_speed import phase_limits, torque_speed

DESIGN = Path(__file__).resolve().parents[1] / "designs" / "qdd_outer_36s42p.yaml"
CURRENT = 10.0  # A, peak in each phase
BUS_VOLTAGE = 24.0  # V, DC


def main() -> None:
    design = load_design(DESIGN)
    machine = machine_for(design)
    winding = phase_winding(machine)
    print(f"{design.slots} slots, {design.poles} poles; repeating slice 1/{machine.symmetry().periods}")
    print(f"{winding.series_turns} turns in series per phase, {winding.connection}")
    print(f"Phase resistance {1e3 * winding.resistance():.1f} mOhm at {design.winding.temperature_C:.0f} C")

    try:
        mesh = build_mesh(machine.build_geometry())
    except ImportError as error:
        sys.exit(str(error))  # Gmsh is missing: the message says how to install it
    materials = {
        design.steel.stator: load_material("M270-35A"),
        design.magnet.material: load_material("generic_NdFeB_placeholder"),
    }
    print(f"{len(mesh.nodes)} nodes, {len(mesh.triangles)} triangles")

    load = loaded_torque(machine, mesh, materials, CURRENT, points=12)
    emf = back_emf(machine, mesh, materials, speed=100.0, points=24)  # rad/s
    print(f"Mean torque at {CURRENT:.0f} A: {load.mean:.3f} N m")
    print(f"Torque constant {load.constant:.4f} N m/A")
    print(f"Back-EMF constant {emf.constant:.4f} V s/rad")
    print(f"1.5 x back-EMF constant x current: {1.5 * emf.constant * CURRENT:.3f} N m")

    result = inductance(machine, mesh, materials, current=2.0)
    end = end_winding_inductance(machine).estimate
    print(f"d axis {1e6 * result.d:.1f} uH, q axis {1e6 * result.q:.1f} uH, "
          f"of which end turns {1e6 * end:.1f} uH")

    ends = end_effect(machine)
    stall = stall_heating(
        winding, CURRENT, start_temperature=25.0, limit_temperature=120.0,
        torque_constant=load.constant,
    )
    print(f"Motor constant {motor_constant(load.constant, winding):.3f} N m per root W")
    print(f"End-effect factor {ends.factor:.3f}")
    print(f"Holding {CURRENT:.0f} A at stall: {stall.time_to_limit:.1f} s from 25 C to 120 C")

    voltage, limit = phase_limits(winding, BUS_VOLTAGE, CURRENT)
    fmap = flux_map(
        machine, mesh, materials,
        np.linspace(-limit, 0.0, 4), np.linspace(0.0, limit, 4), points=12,
    )
    rpm = np.array([0.0, 200.0, 400.0, 600.0, 800.0])
    curve = torque_speed(fmap, rpm * math.pi / 30.0, voltage, limit, winding.resistance(), end)
    print(f"Flat up to {curve.base_speed * 30.0 / math.pi:.0f} rpm at {curve.base_torque:.2f} N m")
    for speed, torque, amperes in zip(rpm, curve.torque, curve.current):
        print(f"{speed:5.0f} rpm {torque:6.2f} N m {amperes:5.1f} A")


if __name__ == "__main__":
    main()
