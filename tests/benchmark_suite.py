"""The benchmark suite: Pole-Craft's results against stored FEMM results, case by case.

Each case names a design, the steel, a quantity and a tolerance, and works
out our value, FEMM's and the gap between them. ``tests/test_benchmark_suite.py``
checks every gap against its tolerance; ``benchmarks/accuracy.py`` writes the
table of ``docs/accuracy.md``. A case with no tolerance is reported only,
with the reason in its note.

FEMM's results are in ``tests/data/femm``: the reference files of the
earlier checks and ``benchmarks.json``, made by the scripts beside them. Both
programs solve the same 2D model with the same steel table and magnet, so the
end turns and end effects are left out of both. Our side solves the
repeating slice; FEMM solves the whole machine, on its fine mesh where one
was made. The magnet is a placeholder (Br 1.2 T, relative permeability 1.05).
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Callable

import numpy as np

from polecraft.core.materials import Magnet, load_material
from polecraft.core.post import flux_linkage, gap_flux_density, torque
from polecraft.core.problem import build_problem
from polecraft.core.solver import solve
from polecraft.design import load_design
from polecraft.machines import machine_for
from polecraft.studies._cycle import derivative

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "tests" / "data" / "femm"
REMANENCE, PERMEABILITY = 1.2, 1.05
SPEED = 100.0  # rad/s, for the back-EMF; it scales both sides alike
GAP_SAMPLES = 14400  # our gap field steps from triangle to triangle
REFERENCE, SMALL, INNER = "qdd_outer_36s42p", "qdd_outer_12s10p", "qdd_inner_12s10p"
PLACEHOLDER, LIBRARY = "generic_35A_placeholder", "M270-35A"


@dataclass(frozen=True)
class Case:
    """One comparison: what is compared, how closely, and how to work it out."""

    key: str
    design: str
    steel: str
    quantity: str  # what is compared, for the table
    gap_is: str  # how the gap is measured
    tolerance: float | None  # largest gap allowed, as a fraction; None: reported only
    compute: Callable[[], dict]  # returns ours, femm (numbers or text) and gap (a fraction)
    note: str = ""


# Stored FEMM results


@lru_cache(maxsize=None)
def stored(name: str) -> dict:
    return json.loads((DATA / f"{name}.json").read_text(encoding="utf-8"))


def femm_static(design: str, steel: str, current: float, fine: bool = True) -> dict:
    """FEMM's static case at rotor angle 0 on the q axis."""
    if design == REFERENCE and steel == PLACEHOLDER:
        cases = stored(REFERENCE)["runs"]["fine" if fine else "normal"]["cases"]
    elif design == INNER:
        cases = stored("benchmarks")["runs"]["inner_static_fine"]["cases"]  # FEMM's fine mesh only
    else:
        run = ("small" if design == SMALL else "reference") + ("_library" if steel == LIBRARY else "") + "_static"
        cases = stored("benchmarks")["runs"][run + ("_fine" if fine else "")]["cases"]
    return next(case for case in cases if case["current"] == current)


def femm_d_axis(design: str, label: str) -> dict:
    if design == REFERENCE:
        return stored("inductance")["runs"]["fine"]["cases"][label]
    return next(c for c in stored("benchmarks")["runs"]["small_d_axis_fine"]["cases"] if c["label"] == label)


def femm_cycle(run: str) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    """Torque and phase linkage of a stored run over a cycle."""
    if run == "reference_back_emf":
        found = stored("waveforms")["runs"][run]
        return np.array(found["torque"]), {p: np.array(v) for p, v in found["flux_linkage"].items()}
    cases = stored("benchmarks")["runs"][run]["cases"]
    phases = list(cases[0]["flux_linkage"])
    return (
        np.array([c["torque"] for c in cases]),
        {p: np.array([c["flux_linkage"][p] for c in cases]) for p in phases},
    )


# Our side


def materials(steel: str) -> dict:
    # Placeholder magnet; the steel is the placeholder or the library's M270-35A.
    return {"M270-35A": load_material(steel), "N42SH": Magnet(remanence=REMANENCE, relative_permeability=PERMEABILITY)}


@lru_cache(maxsize=None)
def machine(design: str):
    return machine_for(load_design(ROOT / "designs" / f"{design}.yaml"))


@lru_cache(maxsize=None)
def mesh(design: str, size: float):
    from polecraft.core.mesh import build_mesh

    return build_mesh(machine(design).build_geometry(), size=size)


@lru_cache(maxsize=None)
def ours_static(design: str, steel: str, current: float) -> dict:
    problem = build_problem(machine(design), mesh(design, 1.0), materials(steel), current=current)
    solution = solve(problem)
    angles = 2.0 * math.pi * np.arange(GAP_SAMPLES) / GAP_SAMPLES
    return {
        "torque": torque(problem, solution),
        "flux_linkage": flux_linkage(problem, solution),
        "radial": gap_flux_density(problem, solution, angles)[0],
    }


@lru_cache(maxsize=None)
def ours_inductance(design: str, current: float):
    from polecraft.studies.inductance import inductance

    return inductance(machine(design), mesh(design, 0.5), materials(PLACEHOLDER), current, points=1)


@lru_cache(maxsize=None)
def ours_back_emf(design: str):
    from polecraft.studies.back_emf import back_emf

    return back_emf(machine(design), mesh(design, 1.0), materials(PLACEHOLDER), SPEED, points=24)


@lru_cache(maxsize=None)
def ours_loaded(design: str, size: float, points: int):
    from polecraft.studies.loaded_torque import loaded_torque

    return loaded_torque(machine(design), mesh(design, size), materials(PLACEHOLDER), 10.0, points=points)


@lru_cache(maxsize=None)
def ours_cogging(design: str):
    from polecraft.studies.cogging import cogging_torque

    return cogging_torque(machine(design), mesh(design, 0.35), materials(PLACEHOLDER), points=12)


# Comparisons


def relative(ours: float, femm: float) -> dict:
    return {"ours": ours, "femm": femm, "gap": abs(ours - femm) / abs(femm)}


def harmonic(values, k: int = 1) -> complex:
    """Harmonic k of samples over one whole period, as a complex peak amplitude."""
    values = np.asarray(values, dtype=float)
    return np.fft.rfft(values)[k] / (len(values) / 2)


def static_torque(design: str, steel: str, current: float) -> Callable[[], dict]:
    return lambda: relative(ours_static(design, steel, current)["torque"], femm_static(design, steel, current)["torque"])


def linkage(design: str, current: float) -> Callable[[], dict]:
    def compute() -> dict:
        ours = ours_static(design, PLACEHOLDER, current)["flux_linkage"]
        theirs = femm_static(design, PLACEHOLDER, current)["flux_linkage"]
        largest = max(abs(v) for v in theirs.values())
        worst = max(theirs, key=lambda p: abs(ours[p] - theirs[p]))
        return {"ours": ours[worst], "femm": theirs[worst], "gap": abs(ours[worst] - theirs[worst]) / largest}

    return compute


def gap_field(current: float) -> Callable[[], dict]:
    def compute() -> dict:
        radial = ours_static(REFERENCE, PLACEHOLDER, current)["radial"]
        pairs = machine(REFERENCE).design.poles // 2
        ours = abs(2.0 * np.fft.fft(radial)[pairs] / len(radial))
        return relative(float(ours), femm_static(REFERENCE, PLACEHOLDER, current)["gap_fundamental"])

    return compute


def femm_emf(design: str, run: str) -> dict[str, np.ndarray]:
    cycle = 2.0 * math.pi / (machine(design).design.poles // 2)
    return {p: SPEED * derivative(v, cycle) for p, v in femm_cycle(run)[1].items()}


def emf_fundamental(design: str, run: str) -> Callable[[], dict]:
    def compute() -> dict:
        ours, theirs = ours_back_emf(design).emf, femm_emf(design, run)
        gaps = {p: relative(abs(harmonic(ours[p])), abs(harmonic(theirs[p]))) for p in theirs}
        return max(gaps.values(), key=lambda g: g["gap"])

    return compute


def emf_waveform(design: str, run: str) -> Callable[[], dict]:
    def compute() -> dict:
        ours, theirs = ours_back_emf(design).emf, femm_emf(design, run)
        peak = max(np.abs(v).max() for v in theirs.values())
        worst = max(float(np.abs(ours[p] - theirs[p]).max()) for p in theirs)
        return {"ours": f"{worst:.4g} V", "femm": f"peak {peak:.4g} V", "gap": worst / peak}

    return compute


def magnet_flux(design: str) -> Callable[[], dict]:
    from polecraft.studies.inductance import dq_components

    def compute() -> dict:
        none = femm_static(design, PLACEHOLDER, 0.0)
        return relative(ours_inductance(design, 10.0).magnet_flux, dq_components(machine(design), 0.0, none["flux_linkage"])[0])

    return compute


def q_inductance(design: str, current: float) -> Callable[[], dict]:
    from polecraft.studies.inductance import dq_components

    def compute() -> dict:
        q = lambda case: dq_components(machine(design), 0.0, case["flux_linkage"])[1]  # noqa: E731
        theirs = (q(femm_static(design, PLACEHOLDER, current)) - q(femm_static(design, PLACEHOLDER, 0.0))) / current
        return relative(ours_inductance(design, current).q_2d, theirs)

    return compute


def d_inductance(design: str, current: float) -> Callable[[], dict]:
    from polecraft.studies.inductance import dq_components

    def compute() -> dict:
        d = lambda case: dq_components(machine(design), 0.0, case["flux_linkage"])[0]  # noqa: E731
        theirs = (d(femm_d_axis(design, f"d_{current:g}")) - d(femm_static(design, PLACEHOLDER, 0.0))) / -current
        return relative(ours_inductance(design, current).d_2d, theirs)

    return compute


def loaded_mean(design: str, run: str, size: float, points: int) -> Callable[[], dict]:
    return lambda: relative(ours_loaded(design, size, points).mean, float(femm_cycle(run)[0].mean()))


def loaded_ripple(design: str, run: str, size: float, points: int) -> Callable[[], dict]:
    return lambda: relative(float(np.ptp(ours_loaded(design, size, points).torque)), float(np.ptp(femm_cycle(run)[0])))


def small_cogging() -> dict:
    fine = stored("waveforms")["runs"]["small_cogging_fine"]["torque"]
    return relative(abs(harmonic(ours_cogging(SMALL).torque)), abs(harmonic(fine)))


def femm_settled(design: str, steel: str) -> Callable[[], dict]:
    def compute() -> dict:
        normal, fine = (femm_static(design, steel, 40.0, fine=f)["torque"] for f in (False, True))
        # Both are FEMM's: the first column holds its normal mesh.
        return {"ours": f"FEMM normal {normal:.5g}", "femm": fine, "gap": abs(normal - fine) / abs(fine)}

    return compute


NOT_SETTLED = (
    "Reported only: FEMM has no finer run to show its own ripple has settled, and this "
    "motor's cogging, part of the ripple, is about a thousandth of its torque and mesh noise "
    "in both programs."
)

CASES = [
    # 36-slot 42-pole reference motor, placeholder steel
    Case("reference_torque_10A", REFERENCE, PLACEHOLDER, "static torque, 10 A", "of FEMM's value", 0.01, static_torque(REFERENCE, PLACEHOLDER, 10.0)),
    Case("reference_torque_40A", REFERENCE, PLACEHOLDER, "static torque, 40 A", "of FEMM's value", 0.01, static_torque(REFERENCE, PLACEHOLDER, 40.0)),
    Case("reference_linkage_10A", REFERENCE, PLACEHOLDER, "phase flux linkage, 10 A", "worst phase, of the largest", 0.01, linkage(REFERENCE, 10.0)),
    Case("reference_gap_field_10A", REFERENCE, PLACEHOLDER, "air-gap field, main wave, 10 A", "of FEMM's value", 0.01, gap_field(10.0)),
    Case("reference_emf_fundamental", REFERENCE, PLACEHOLDER, "back-EMF, fundamental", "worst phase, of FEMM's value", 0.005, emf_fundamental(REFERENCE, "reference_back_emf")),
    Case("reference_emf_waveform", REFERENCE, PLACEHOLDER, "back-EMF, waveform", "largest difference, of the peak", 0.01, emf_waveform(REFERENCE, "reference_back_emf")),
    Case("reference_magnet_flux", REFERENCE, PLACEHOLDER, "magnet flux linkage (d axis)", "of FEMM's value", 0.005, magnet_flux(REFERENCE)),
    Case("reference_lq_10A", REFERENCE, PLACEHOLDER, "q-axis inductance, 10 A", "of FEMM's value", 0.01, q_inductance(REFERENCE, 10.0)),
    Case("reference_lq_40A", REFERENCE, PLACEHOLDER, "q-axis inductance, 40 A", "of FEMM's value", 0.01, q_inductance(REFERENCE, 40.0)),
    Case("reference_ld_10A", REFERENCE, PLACEHOLDER, "d-axis inductance, 10 A", "of FEMM's value", 0.01, d_inductance(REFERENCE, 10.0)),
    Case("reference_ld_40A", REFERENCE, PLACEHOLDER, "d-axis inductance, 40 A", "of FEMM's value", 0.01, d_inductance(REFERENCE, 40.0)),
    Case("reference_loaded_mean", REFERENCE, PLACEHOLDER, "torque over a cycle at 10 A, mean", "of FEMM's value", 0.01, loaded_mean(REFERENCE, "reference_loaded", 1.0, 24)),
    Case("reference_loaded_ripple", REFERENCE, PLACEHOLDER, "torque over a cycle at 10 A, peak to peak", "of FEMM's value", None, loaded_ripple(REFERENCE, "reference_loaded", 1.0, 24), NOT_SETTLED),
    # 12-slot 10-pole example, placeholder steel
    Case("small_torque_10A", SMALL, PLACEHOLDER, "static torque, 10 A", "of FEMM's value", 0.01, static_torque(SMALL, PLACEHOLDER, 10.0)),
    Case("small_torque_40A", SMALL, PLACEHOLDER, "static torque, 40 A", "of FEMM's value", 0.01, static_torque(SMALL, PLACEHOLDER, 40.0)),
    Case("small_linkage_10A", SMALL, PLACEHOLDER, "phase flux linkage, 10 A", "worst phase, of the largest", 0.01, linkage(SMALL, 10.0)),
    Case("small_emf_fundamental", SMALL, PLACEHOLDER, "back-EMF, fundamental", "worst phase, of FEMM's value", 0.005, emf_fundamental(SMALL, "small_back_emf")),
    Case("small_emf_waveform", SMALL, PLACEHOLDER, "back-EMF, waveform", "largest difference, of the peak", 0.01, emf_waveform(SMALL, "small_back_emf")),
    Case("small_magnet_flux", SMALL, PLACEHOLDER, "magnet flux linkage (d axis)", "of FEMM's value", 0.005, magnet_flux(SMALL)),
    Case("small_lq_10A", SMALL, PLACEHOLDER, "q-axis inductance, 10 A", "of FEMM's value", 0.01, q_inductance(SMALL, 10.0)),
    Case("small_lq_40A", SMALL, PLACEHOLDER, "q-axis inductance, 40 A", "of FEMM's value", 0.01, q_inductance(SMALL, 40.0)),
    Case("small_ld_10A", SMALL, PLACEHOLDER, "d-axis inductance, 10 A", "of FEMM's value", 0.01, d_inductance(SMALL, 10.0)),
    Case("small_ld_40A", SMALL, PLACEHOLDER, "d-axis inductance, 40 A", "of FEMM's value", 0.01, d_inductance(SMALL, 40.0)),
    Case("small_cogging", SMALL, PLACEHOLDER, "cogging torque, fundamental", "of FEMM's value (its fine mesh)", 0.06, small_cogging, "Our mesh size 0.35; at size 1 the band is too coarse for cogging."),
    Case("small_loaded_mean", SMALL, PLACEHOLDER, "torque over a cycle at 10 A, mean", "of FEMM's value", 0.01, loaded_mean(SMALL, "small_loaded", 0.35, 48)),
    Case("small_loaded_ripple", SMALL, PLACEHOLDER, "torque over a cycle at 10 A, peak to peak", "of FEMM's value", 0.10, loaded_ripple(SMALL, "small_loaded", 0.35, 48), "Our mesh size 0.35, as for the cogging torque, which is part of the ripple."),
    # 12-slot 10-pole inner-rotor example, placeholder steel
    Case("inner_torque_10A", INNER, PLACEHOLDER, "static torque, 10 A", "of FEMM's value", 0.01, static_torque(INNER, PLACEHOLDER, 10.0)),
    Case("inner_torque_40A", INNER, PLACEHOLDER, "static torque, 40 A", "of FEMM's value", 0.01, static_torque(INNER, PLACEHOLDER, 40.0)),
    Case("inner_linkage_10A", INNER, PLACEHOLDER, "phase flux linkage, 10 A", "worst phase, of the largest", 0.01, linkage(INNER, 10.0)),
    Case("inner_emf_fundamental", INNER, PLACEHOLDER, "back-EMF, fundamental", "worst phase, of FEMM's value", 0.005, emf_fundamental(INNER, "inner_back_emf")),
    Case("inner_emf_waveform", INNER, PLACEHOLDER, "back-EMF, waveform", "largest difference, of the peak", 0.01, emf_waveform(INNER, "inner_back_emf")),
    Case("inner_loaded_mean", INNER, PLACEHOLDER, "torque over a cycle at 10 A, mean", "of FEMM's value", 0.01, loaded_mean(INNER, "inner_loaded", 1.0, 24)),
    # The library's M270-35A steel
    Case("reference_library_torque_10A", REFERENCE, LIBRARY, "static torque, 10 A", "of FEMM's value", 0.01, static_torque(REFERENCE, LIBRARY, 10.0)),
    Case("reference_library_torque_40A", REFERENCE, LIBRARY, "static torque, 40 A", "of FEMM's value", 0.01, static_torque(REFERENCE, LIBRARY, 40.0)),
    Case("small_library_torque_10A", SMALL, LIBRARY, "static torque, 10 A", "of FEMM's value", 0.01, static_torque(SMALL, LIBRARY, 10.0)),
    Case("small_library_torque_40A", SMALL, LIBRARY, "static torque, 40 A", "of FEMM's value", 0.01, static_torque(SMALL, LIBRARY, 40.0)),
    # FEMM against itself: its normal mesh against its fine one
    Case("reference_femm_settled", REFERENCE, PLACEHOLDER, "FEMM's own static torque at 40 A, normal against fine mesh", "of the fine mesh's value", 0.005, femm_settled(REFERENCE, PLACEHOLDER)),
    Case("small_femm_settled", SMALL, PLACEHOLDER, "FEMM's own static torque at 40 A, normal against fine mesh", "of the fine mesh's value", 0.005, femm_settled(SMALL, PLACEHOLDER)),
    Case("reference_library_femm_settled", REFERENCE, LIBRARY, "FEMM's own static torque at 40 A, normal against fine mesh", "of the fine mesh's value", 0.005, femm_settled(REFERENCE, LIBRARY)),
    Case("small_library_femm_settled", SMALL, LIBRARY, "FEMM's own static torque at 40 A, normal against fine mesh", "of the fine mesh's value", 0.005, femm_settled(SMALL, LIBRARY)),
]
