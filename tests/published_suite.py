"""Published motors: Pole-Craft's results against other people's models and measurements.

Each case names a motor, a quantity, whose figure it is compared with (the
authors' own 2D finite-element result, or their measurement on the
prototype) and a tolerance. ``tests/test_published_suite.py`` checks every
gap against its tolerance; ``benchmarks/published.py`` writes the table of
``docs/published_motors.md``.

The design files and the published numbers are in ``tests/data/published``.
What the sources do not give is assumed, and said so in each design file:
above all the steel, for which the library's M270-35A is used throughout.
The magnets have the remanence and permeability the sources state.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Callable

import numpy as np
import yaml

from polecraft.core.materials import Magnet, load_material
from polecraft.core.motion import solve_angles
from polecraft.core.post import torque
from polecraft.core.problem import build_problem
from polecraft.core.winding import phase_axis_angle
from polecraft.design import load_design
from polecraft.machines import machine_for

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "tests" / "data" / "published"
STEEL = "M270-35A"  # assumed: no source gives a usable steel curve
REMANENCE, PERMEABILITY = 1.2, 1.05  # stated by every source
MOTORS = (
    "sheffield_12s8p",
    "sheffield_12s8p_open",
    "sheffield_12s10p",
    "sheffield_12s14p",
    "ishak_12s10p",
    "vu_27s18p",
)
# Largest gap allowed, by quantity and by what it is compared with. A 2D
# model against another 2D model of the same drawing should agree closely;
# a measurement also carries the ends of the machine, the real steel and
# magnets, and the test itself.
TOLERANCE = {
    ("emf", "fe"): 0.03,
    ("emf", "measured"): 0.08,
    ("torque", "fe"): 0.04,
    ("torque", "measured"): 0.10,
    ("cogging", "fe"): 0.25,
    ("inductance", "fe"): 0.10,
    ("inductance", "measured"): 0.15,
}
BRANCHES = {"vu_27s18p": 3}  # parallel branches a phase; the design files hold the coils in series


@dataclass(frozen=True)
class Case:
    """One comparison: what is compared, with whose figure, and how closely."""

    key: str
    motor: str
    quantity: str  # for the table
    against: str  # "fe" or "measured"
    tolerance: float | None  # largest gap allowed, as a fraction; None: reported only
    compute: Callable[[], dict]  # returns ours, theirs and gap (a fraction)
    note: str = ""


@lru_cache(maxsize=None)
def published() -> dict:
    return yaml.safe_load((DATA / "published.yaml").read_text(encoding="utf-8"))


def figure(motor: str, name: str, against: str) -> float:
    return float(published()["motors"][motor][name][against])


def materials() -> dict:
    magnet = Magnet(remanence=REMANENCE, relative_permeability=PERMEABILITY)
    return {STEEL: load_material(STEEL), "NdFeB": magnet}


@lru_cache(maxsize=None)
def machine(motor: str):
    return machine_for(load_design(DATA / f"{motor}.yaml"))


@lru_cache(maxsize=None)
def mesh(motor: str, size: float):
    from polecraft.core.mesh import build_mesh

    return build_mesh(machine(motor).build_geometry(), size=size)


# Our side


@lru_cache(maxsize=None)
def ours_emf(motor: str) -> float:
    """Phase back-EMF fundamental in V peak per mechanical rad/s, all coils in series."""
    from polecraft.studies.back_emf import back_emf

    study = back_emf(machine(motor), mesh(motor, 0.5), materials(), 1.0, points=48)
    return float(np.mean(list(study.amplitude.values())))


@lru_cache(maxsize=None)
def ours_cogging(motor: str) -> float:
    from polecraft.studies.cogging import cogging_torque

    return cogging_torque(machine(motor), mesh(motor, 0.35), materials(), points=24).peak_to_peak


@lru_cache(maxsize=None)
def ours_mean_torque(motor: str, current: float) -> float:
    from polecraft.studies.loaded_torque import loaded_torque

    return loaded_torque(machine(motor), mesh(motor, 0.5), materials(), current, points=24).mean


@lru_cache(maxsize=None)
def ours_inductance(motor: str):
    from polecraft.studies.inductance import inductance

    return inductance(machine(motor), mesh(motor, 0.5), materials(), 1.0, points=12)


def held_torque(motor: str, current: float, vector_angle: Callable[[float], float], angles) -> np.ndarray:
    """Torque at each rotor angle with the current vector where ``vector_angle`` puts it.

    ``vector_angle`` takes the electrical angle the current would have on the
    q axis and returns the one it is held at; both are the phase of the
    cosine that gives phase A's current.
    """
    design = machine(motor).design
    pairs, axis = design.poles // 2, phase_axis_angle(design.slots, design.poles)
    found = []
    for angle in angles:
        on_q = pairs * angle - axis + math.pi / 2
        advance = vector_angle(on_q) - on_q
        run = solve_angles(
            mesh(motor, 0.5),
            [angle],
            lambda turned: build_problem(machine(motor), turned, materials(), current=current, advance=advance),
        )
        found.append(torque(run.steps[0].problem, run.steps[0].solution))
    return np.array(found)


@lru_cache(maxsize=None)
def ours_static_torque(motor: str, current: float) -> float:
    """Largest torque against rotor position with ``current`` in A returning through B and C.

    The torque with no current at the same rotor angle is taken off: the
    published curves, computed and measured, carry no cogging torque (they
    follow the back-EMF's shape, and the open-slot motor's cogging torque
    would be half their height).
    """
    pairs = machine(motor).design.poles // 2
    angles = np.linspace(0.0, 2.0 * math.pi / pairs, 36, endpoint=False)
    driven = held_torque(motor, current, lambda on_q: 0.0, angles)
    return float(np.abs(driven - held_torque(motor, 0.0, lambda on_q: 0.0, angles)).max())


@lru_cache(maxsize=None)
def ours_six_step_torque(motor: str, current: float) -> float:
    """Mean torque with ``current`` in two phases in series, the pair changed every 60 degrees."""
    pairs = machine(motor).design.poles // 2
    sixth = math.pi / 3
    angles = np.linspace(0.0, 2.0 * math.pi / pairs / 6, 12, endpoint=False)
    # Currents (I, -I, 0) are a vector of 2 I / sqrt 3 at 30 degrees from a phase axis.
    held = lambda on_q: sixth / 2 + sixth * round((on_q - sixth / 2) / sixth)  # noqa: E731
    return float(held_torque(motor, 2.0 * current / math.sqrt(3.0), held, angles).mean())


# Comparisons


def relative(ours: float, theirs: float) -> dict:
    return {"ours": ours, "theirs": theirs, "gap": abs(ours - theirs) / abs(theirs)}


def emf(motor: str, name: str, against: str, rpm: float, rms: bool = False) -> Callable[[], dict]:
    def compute() -> dict:
        ours = ours_emf(motor) * rpm * math.pi / 30 / BRANCHES.get(motor, 1)
        return relative(ours / math.sqrt(2.0) if rms else ours, figure(motor, name, against))

    return compute


def cogging(motor: str, name: str, against: str) -> Callable[[], dict]:
    return lambda: relative(ours_cogging(motor), figure(motor, name, against))


def static_torque(motor: str, name: str, against: str, current: float) -> Callable[[], dict]:
    return lambda: relative(ours_static_torque(motor, current), figure(motor, name, against))


def six_step_torque(motor: str, name: str, against: str, current: float) -> Callable[[], dict]:
    return lambda: relative(ours_six_step_torque(motor, current), figure(motor, name, against))


def mean_torque(motor: str, name: str, against: str, current: float) -> Callable[[], dict]:
    """``current`` is the peak current at the terminals; a coil carries its share of it."""
    return lambda: relative(ours_mean_torque(motor, current / BRANCHES.get(motor, 1)), figure(motor, name, against))


def d_inductance(motor: str, name: str, against: str) -> Callable[[], dict]:
    def compute() -> dict:
        study = ours_inductance(motor)
        # A 2D model has no end turns; a measurement has them.
        ours = study.d_2d if against == "fe" else study.d
        return relative(1e3 * ours, figure(motor, name, against))

    return compute


def phase_inductance(motor: str, name: str, against: str) -> Callable[[], dict]:
    """Self less mutual inductance of a phase, the rotor's position not given: the mean of d and q."""

    def compute() -> dict:
        study = ours_inductance(motor)
        ours = (study.d_2d + study.q_2d) / 2 if against == "fe" else (study.d + study.q) / 2
        return relative(1e3 * ours, figure(motor, name, against))

    return compute


def case(key, motor, quantity, kind, against, compute, tolerance="table", note="") -> Case:
    allowed = TOLERANCE[kind, against] if tolerance == "table" else tolerance
    return Case(key, motor, quantity, against, allowed, compute, note)


def both(key, motor, quantity, kind, make, reported: dict | None = None) -> list[Case]:
    """The case against the authors' model and against their measurement; ``reported`` gives reasons not to check."""
    reported = reported or {}
    return [
        case(f"{key}_{a}", motor, quantity, kind, a, make(a), *((None, reported[a]) if a in reported else ()))
        for a in ("fe", "measured")
    ]


S8, S8O, S10, S14, ISHAK, VU = MOTORS
LINEAR_STEEL = "Their figure is for steel of constant permeability; ours saturates."
TEST_COGGING = {
    "measured": "Not checked: the authors' own 2D models are 12 to 38 % above their cogging measurements, "
    "so the gap says more about the prototypes than about a 2D model."
}
ISHAK_COGGING = {
    **TEST_COGGING,
    "fe": "Not checked: small (2 % of the torque) and set by the magnet arc, which the paper gives only as "
    "17 mm. Read on the bore it is 0.95 of a pole (used here); on the magnet, 0.98; the drawings show 1. "
    "Those three give 0.13, 0.18 and 0.20 N m.",
}
ISHAK_INDUCTANCE = {
    a: "Not explained. No estimate in the design file moves ours by more than 12 %. The paper prints the "
    "predicted self-inductance as 3.03, 3.3 and 3.303 mH in three places."
    for a in ("fe", "measured")
}
VU_TORQUE = (
    "Not explained. The thesis's torque is 8 % below what its own back-EMF gives at this current "
    "(3 E I over the speed: 9.39 N m); ours is 1.5 % below what ours gives. With the thesis's own steel curve "
    "ours changes by 0.3 %."
)
HOT = (
    "Windings at 97 C and magnets warm in the test, the torque worked out from the electrical output "
    "and the losses; ours is at 20 C."
)
VU_AMPS = math.sqrt(2.0)  # RMS at the terminals to peak

CASES = [
    *both("s8_emf_liu", S8, "back-EMF fundamental, 100 rpm", "emf", lambda a: emf(S8, "emf_100rpm", a, 100.0)),
    *both("s8_emf_wu", S8, "back-EMF fundamental, 400 rpm", "emf", lambda a: emf(S8, "emf_400rpm", a, 400.0)),
    *both("s8_cogging_liu", S8, "cogging torque, peak to peak", "cogging", lambda a: cogging(S8, "cogging_peak_to_peak", a), TEST_COGGING),
    *both("s8_cogging_wu", S8, "cogging torque, peak to peak", "cogging", lambda a: cogging(S8, "cogging_peak_to_peak_wu", a), TEST_COGGING),
    *both("s8_static_5A", S8, "static torque, 5 A, largest", "torque", lambda a: static_torque(S8, "static_torque_5A", a, 5.0)),
    *both("s8_mean_10A", S8, "mean torque, 10 A on the q axis", "torque", lambda a: mean_torque(S8, "mean_torque_10A", a, 10.0)),
    *both("s8_ld", S8, "d-axis inductance", "inductance", lambda a: d_inductance(S8, "d_inductance_mH", a)),
    *both("s8o_emf", S8O, "back-EMF fundamental, 400 rpm", "emf", lambda a: emf(S8O, "emf_400rpm", a, 400.0)),
    *both("s8o_cogging", S8O, "cogging torque, peak to peak", "cogging", lambda a: cogging(S8O, "cogging_peak_to_peak", a), TEST_COGGING),
    *both("s8o_static_5A", S8O, "static torque, 5 A, largest", "torque", lambda a: static_torque(S8O, "static_torque_5A", a, 5.0)),
    *both("s10_emf", S10, "back-EMF fundamental, 100 rpm", "emf", lambda a: emf(S10, "emf_100rpm", a, 100.0)),
    *both("s10_static_5A", S10, "static torque, 5 A, largest", "torque", lambda a: static_torque(S10, "static_torque_5A", a, 5.0)),
    *both("s10_ld", S10, "d-axis inductance", "inductance", lambda a: d_inductance(S10, "d_inductance_mH", a)),
    *both("s14_emf", S14, "back-EMF fundamental, 100 rpm", "emf", lambda a: emf(S14, "emf_100rpm", a, 100.0)),
    *both("s14_static_1A", S14, "static torque, 1 A, largest", "torque", lambda a: static_torque(S14, "static_torque_1A", a, 1.0)),
    *both("s14_static_5A", S14, "static torque, 5 A, largest", "torque", lambda a: static_torque(S14, "static_torque_5A", a, 5.0)),
    *both("ishak_emf", ISHAK, "back-EMF fundamental, 400 rpm", "emf", lambda a: emf(ISHAK, "emf_400rpm", a, 400.0)),
    *both("ishak_six_step_10A", ISHAK, "mean torque, 10 A in two phases", "torque", lambda a: six_step_torque(ISHAK, "six_step_torque_10A", a, 10.0)),
    *both("ishak_cogging", ISHAK, "cogging torque, peak to peak", "cogging", lambda a: cogging(ISHAK, "cogging_peak_to_peak", a), ISHAK_COGGING),
    *both("ishak_inductance", ISHAK, "self less mutual inductance", "inductance", lambda a: phase_inductance(ISHAK, "self_minus_mutual_mH", a), ISHAK_INDUCTANCE),
    *both("vu_emf", VU, "back-EMF, RMS, 3150 rpm", "emf", lambda a: emf(VU, "emf_rms_3150rpm", a, 3150.0, rms=True)),
    case("vu_mean_10A_fe", VU, "mean torque, 10 A RMS on the q axis", "torque", "fe", mean_torque(VU, "mean_torque_10A_rms", "fe", 10.0 * VU_AMPS), None, VU_TORQUE),
    case("vu_cogging_fe", VU, "cogging torque, peak to peak", "cogging", "fe", cogging(VU, "cogging_peak_to_peak_linear_steel", "fe"), None, LINEAR_STEEL),
    case("vu_load_measured", VU, "torque in the load test, 9.13 A RMS", "torque", "measured",
         lambda: relative(ours_mean_torque(VU, 9.13 * VU_AMPS / 3), float(published()["motors"][VU]["load_test"]["measured_torque"])), None, HOT),
]
