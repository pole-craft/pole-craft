"""Sensitivity of the U8-class model to its estimated dimensions and steel.

A manual tool, not a test: it makes the bands in docs/u8_comparison.md
("Sensitivity to the estimates"). 160 cases took about 10 minutes with 6
workers. Run from the repository root:

    python tests/data/u8/sweep_estimates.py u8_sweep.jsonl

The store is resumed if the run is stopped; delete it after changing this
script or the design file. Each case keeps the rotor's 87 mm outside and the
gap, shares the space between magnet face and rotor outside between magnet
and rotor yoke, fits the turns to the measured low-current torque constant
and reports, at those turns, the fall of the torque constant from 5 to 40 A
and the d- and q-axis inductance at 10 A. Currents are line currents, as in
the thesis, and the inductance is that of the equivalent star phase, a third
of a delta phase's. Between two whole turn counts the results are
interpolated (inductance as turns squared).
"""

import math
import sys
import warnings
from pathlib import Path

import numpy as np
import yaml

HERE = Path(__file__).resolve().parent
ROTOR_RADIUS = 43.5  # mm, the maker's 87 mm rotor
MAGNET_FACE = 40.75  # mm, the 81 mm gap diameter plus half the 0.5 mm gap
VALUES = {
    "geometry.magnet.thickness_mm": [1.0, 1.25, 1.5, 1.75, 2.0],
    "geometry.stator.tooth_width_mm": [2.4, 2.8, 3.2, 3.6],
    "geometry.stator.slot_opening_mm": [1.0, 1.5, 2.0, 3.0],
    "steel.stator": ["generic_35A_placeholder", "M270-35A"],
}


def measured_constant() -> float:
    """Slope of the measured torque against current up to 10 A, N m/A."""
    data = yaml.safe_load((HERE / "measured.yaml").read_text(encoding="utf-8"))["torque_against_current"]
    current, torque = np.array(data["current_A"]), np.array(data["torque_Nm"])
    low = current <= 10.0
    return float(np.polyfit(current[low], torque[low], 1)[0])


def prepared(design, turns=None):
    """The case's design: rotor yoke filling the rest of the 87 mm, same steel in both parts."""
    from polecraft.design import design_from_dict, design_to_dict

    data = design_to_dict(design)
    geometry = data["geometry"]
    geometry["rotor"]["outer_diameter_mm"] = 2.0 * ROTOR_RADIUS
    geometry["rotor"]["yoke_thickness_mm"] = round(
        ROTOR_RADIUS - MAGNET_FACE - geometry["magnet"]["thickness_mm"], 6
    )
    data["steel"]["rotor"] = data["steel"]["stator"]
    if turns is not None:
        data["winding"]["turns_per_coil"] = int(turns)
    # A thin wire lets any turn count fit the slot; the field does not see the wire.
    data["winding"]["wire_diameter_mm"] = 0.2
    data["winding"]["parallel_strands"] = 1
    return design_from_dict(data)


def evaluate(design) -> dict:
    """Fall and inductance at the turns that give the measured constant."""
    from polecraft.core.materials import load_material
    from polecraft.core.mesh import build_mesh
    from polecraft.core.winding import phase_winding
    from polecraft.machines import machine_for
    from polecraft.studies.inductance import inductance
    from polecraft.studies.saturation import torque_against_current

    warnings.simplefilter("ignore")
    names = ("generic_35A_placeholder", "generic_NdFeB_placeholder", "M270-35A")
    materials = {name: load_material(name) for name in names}
    base = prepared(design)
    mesh = build_mesh(machine_for(base).build_geometry(), size=1.0)
    # Line current per ampere of phase current: sqrt 3 in delta, 1 in star.
    k = phase_winding(machine_for(base)).line_current(1.0)

    def at(turns):
        machine = machine_for(prepared(design, turns))
        saturation = torque_against_current(machine, mesh, materials, [5.0 / k, 40.0 / k])
        axes = inductance(machine, mesh, materials, 10.0 / k)
        return float(saturation.fall[-1]), float(axes.d) / k**2, float(axes.q) / k**2

    turns = base.winding.turns_per_coil
    phase = torque_against_current(machine_for(base), mesh, materials, [5.0 / k]).constant[0]
    fitted = turns * measured_constant() / (float(phase) / k)
    low = max(1, math.floor(fitted))
    (fall_a, d_a, q_a), (fall_b, d_b, q_b) = at(low), at(low + 1)
    w = fitted - low
    return {
        "fitted_turns": fitted,
        "fall": fall_a + w * (fall_b - fall_a),
        "ld": (d_a / low**2 + w * (d_b / (low + 1) ** 2 - d_a / low**2)) * fitted**2,
        "lq": (q_a / low**2 + w * (q_b / (low + 1) ** 2 - q_a / low**2)) * fitted**2,
    }


def bands(sweep) -> None:
    """Print the range of each result over all cases."""
    for name, scale, unit in (("fall", 100.0, "%"), ("ld", 1e6, "uH"), ("lq", 1e6, "uH"), ("fitted_turns", 1.0, "")):
        values = [case.results[name] for case in sweep.ok]
        print(f"{name:13s} {scale * min(values):7.2f} to {scale * max(values):7.2f} {unit}")


if __name__ == "__main__":
    from polecraft.design import load_design
    from polecraft.studies.sweep import run_sweep

    base = prepared(load_design(HERE / "u8_class_36s42p.yaml"))
    store = sys.argv[1] if len(sys.argv) > 1 else "u8_sweep.jsonl"
    sweep = run_sweep(base, VALUES, evaluate, store=store, progress=print, workers=6)
    print(sweep.report())
    bands(sweep)
