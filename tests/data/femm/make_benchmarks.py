"""Make the FEMM results of the benchmark suite that the earlier reference files lack.

Needs FEMM 4.2 (https://www.femm.info), which runs on Windows. Run from the
repository:

    python tests/data/femm/make_benchmarks.py
    python tests/data/femm/make_benchmarks.py --femm "C:\\femm42\\bin\\femm.exe"

FEMM solves the whole machine; results go to benchmarks.json beside this file:

- the 12-slot 10-pole example at rotor angle 0: torque and phase flux linkage
  at 0, 10 and 40 A on the q axis (normal and fine mesh), and with d-axis
  currents, for its inductance;
- its flux linkage with no current over one electrical cycle (back-EMF);
- the torque of both example designs over one electrical cycle at 10 A with
  the currents following the rotor (loaded torque and its ripple);
- the static cases of both designs again with the library's M270-35A steel
  curve instead of the placeholder (normal and fine mesh);
- the 12-slot 10-pole inner-rotor example: the static cases (fine mesh), its
  flux linkage with no current over a cycle, and its torque over a cycle at
  10 A.

The magnet is the placeholder of the other reference files. The angles and
cases are cut into short runs that go to several FEMM processes at once.
"""

from __future__ import annotations

import argparse
import datetime
import json
import math
import subprocess
import sys
import tempfile
import time
from pathlib import Path

from polecraft import design_to_dict, load_design, machine_for
from polecraft.core.materials import Magnet, load_material
from polecraft.femm import femm_script, read_results

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
STEELS = ("generic_35A_placeholder", "M270-35A")
REMANENCE, PERMEABILITY = 1.2, 1.05
CHUNK = 4  # cases a FEMM process solves
LOADED_CURRENT = 10.0  # A peak
# Samples a cycle: whole node spacings of each design's band, and enough for
# the 12-slot design's 12th torque harmonic.
CYCLE_POINTS = {"qdd_outer_36s42p": 24, "qdd_outer_12s10p": 48, "qdd_inner_12s10p": 24}
USUAL_PLACES = (r"C:\femm42\bin\femm.exe", r"C:\Program Files\femm42\bin\femm.exe")
HALF_TURN = math.pi / 2


def static_cases() -> list[dict]:
    return [{"label": f"q_{current:g}", "angle": 0.0, "current": current, "advance": 0.0} for current in (0.0, 10.0, 40.0)]


def d_axis_cases() -> list[dict]:
    return [
        {"label": "d_10", "angle": 0.0, "current": 10.0, "advance": HALF_TURN},
        {"label": "d_40", "angle": 0.0, "current": 40.0, "advance": HALF_TURN},
        {"label": "d_aiding_10", "angle": 0.0, "current": 10.0, "advance": -HALF_TURN},
    ]


def cycle_cases(design, current: float, points: int) -> list[dict]:
    cycle = 2.0 * math.pi / (design.poles // 2)
    return [
        {"label": f"angle_{k}", "angle": cycle * k / points, "current": current, "advance": 0.0}
        for k in range(points)
    ]


# name: design, steel, fineness of FEMM's mesh, cases (given the design)
RUNS = {
    "small_static": ("qdd_outer_12s10p", STEELS[0], 1.0, lambda d: static_cases()),
    "small_static_fine": ("qdd_outer_12s10p", STEELS[0], 2.0, lambda d: static_cases()),
    "small_d_axis_fine": ("qdd_outer_12s10p", STEELS[0], 2.0, lambda d: d_axis_cases()),
    "small_back_emf": ("qdd_outer_12s10p", STEELS[0], 1.0, lambda d: cycle_cases(d, 0.0, 24)),
    "small_loaded": (
        "qdd_outer_12s10p", STEELS[0], 1.0,
        lambda d: cycle_cases(d, LOADED_CURRENT, CYCLE_POINTS["qdd_outer_12s10p"]),
    ),
    "reference_loaded": (
        "qdd_outer_36s42p", STEELS[0], 1.0,
        lambda d: cycle_cases(d, LOADED_CURRENT, CYCLE_POINTS["qdd_outer_36s42p"]),
    ),
    "reference_library_static": ("qdd_outer_36s42p", STEELS[1], 1.0, lambda d: static_cases()),
    "reference_library_static_fine": ("qdd_outer_36s42p", STEELS[1], 2.0, lambda d: static_cases()),
    "small_library_static": ("qdd_outer_12s10p", STEELS[1], 1.0, lambda d: static_cases()),
    "small_library_static_fine": ("qdd_outer_12s10p", STEELS[1], 2.0, lambda d: static_cases()),
    "inner_static_fine": ("qdd_inner_12s10p", STEELS[0], 2.0, lambda d: static_cases()),
    "inner_back_emf": ("qdd_inner_12s10p", STEELS[0], 1.0, lambda d: cycle_cases(d, 0.0, 24)),
    "inner_loaded": (
        "qdd_inner_12s10p", STEELS[0], 1.0,
        lambda d: cycle_cases(d, LOADED_CURRENT, CYCLE_POINTS["qdd_inner_12s10p"]),
    ),
}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--femm", help="path of femm.exe")
    parser.add_argument("--keep", help="folder to keep FEMM's scripts and files in")
    parser.add_argument("--processes", type=int, default=12, help="FEMM processes at once")
    parser.add_argument("--output", default=str(HERE / "benchmarks.json"))
    parser.add_argument(
        "--only", nargs="+", choices=list(RUNS), metavar="RUN",
        help="make only these runs and keep the others of the output file",
    )
    arguments = parser.parse_args()
    femm = arguments.femm or next((p for p in USUAL_PLACES if Path(p).exists()), None)
    if femm is None or not Path(femm).exists():
        sys.exit("FEMM was not found; give its place with --femm <path of femm.exe>")

    steels = {name: load_material(name) for name in STEELS}
    magnet = Magnet(remanence=REMANENCE, relative_permeability=PERMEABILITY)
    reference = {
        "what": "FEMM results for the benchmark suite: the 12-slot 10-pole example at rotor "
        "angle 0 and over a cycle, the loaded torque of both examples over a cycle, the "
        "static cases with the library M270-35A steel, and the inner-rotor example. "
        "Placeholder magnet, not a real grade.",
        "made_by": "tests/data/femm/make_benchmarks.py",
        "made_on": datetime.date.today().isoformat(),
        "femm": "FEMM 4.2, file of " + _file_date(femm),
        # The tables as FEMM gets them: with the points beyond them that the solver's law gives.
        "steels": {
            name: [[float(b), float(h)] for b, h in zip(*steel.table_with_tail())]
            for name, steel in steels.items()
        },
        "magnet": {"remanence": REMANENCE, "relative_permeability": PERMEABILITY},
        "designs": {},
        "runs": {},
    }

    jobs = []  # (run name, chunk number, script, results, cases)
    with tempfile.TemporaryDirectory() as temporary:
        folder = Path(arguments.keep or temporary)
        folder.mkdir(parents=True, exist_ok=True)
        wanted = arguments.only or list(RUNS)
        if arguments.only:
            kept = json.loads(Path(arguments.output).read_text(encoding="utf-8"))
            reference["runs"] = {name: run for name, run in kept["runs"].items() if name not in wanted}
            reference["designs"] = kept["designs"]
        for name in wanted:
            design_name, steel_name, fineness, make_cases = RUNS[name]
            design = load_design(ROOT / "designs" / f"{design_name}.yaml")
            machine = machine_for(design)
            steel = steels[steel_name]
            materials = {design.steel.stator: steel, design.steel.rotor: steel, design.magnet.material: magnet}
            reference["designs"][design_name] = design_to_dict(design)
            geometry = machine.build_geometry(full=True)
            cases = make_cases(design)
            reference["runs"][name] = {
                "design": design_name,
                "steel": steel_name,
                "fineness": fineness,
                "cases": cases,
            }
            for number, start in enumerate(range(0, len(cases), CHUNK)):
                part = cases[start : start + CHUNK]
                results = folder / f"{name}_{number}.txt"
                results.unlink(missing_ok=True)
                script = folder / f"{name}_{number}.lua"
                script.write_text(
                    femm_script(
                        geometry,
                        materials,
                        [machine.excitation(c["angle"], c["current"], c["advance"]) for c in part],
                        results,
                        fineness=fineness,
                        gap_points=8,
                        rotor_angles=[c["angle"] for c in part],
                        design=design,
                    ),
                    encoding="utf-8",
                )
                jobs.append((name, number, script, results, part))

        print(f"{len(jobs)} FEMM runs, {arguments.processes} at a time ...", flush=True)
        began = time.perf_counter()
        waiting, running = list(jobs), []
        while waiting or running:
            while waiting and len(running) < arguments.processes:
                job = waiting.pop(0)
                process = subprocess.Popen([femm, f"-lua-script={job[2]}", "-windowhide"])
                running.append((job, process, time.perf_counter()))
            for item in list(running):
                job, process, started = item
                if process.poll() is not None:
                    running.remove(item)
                    print(f"  {job[0]} part {job[1]}: {time.perf_counter() - started:.0f} s", flush=True)
                elif time.perf_counter() - started > 3600:
                    process.kill()
                    sys.exit(f"{job[0]} part {job[1]}: FEMM did not finish in an hour; it may be showing a message")
            time.sleep(1.0)
        print(f"all done in {time.perf_counter() - began:.0f} s")

        for name, number, script, results, part in jobs:
            if not results.exists() or not results.read_text(encoding="utf-8").strip():
                sys.exit(f"{name} part {number}: FEMM wrote no results; run {script} from FEMM to see why")
            found = read_results(results)
            if [case["rotor_angle"] for case in found] != [c["angle"] for c in part]:
                sys.exit(f"{name} part {number}: FEMM's angles are not the ones asked for")
            run = reference["runs"][name]
            run.setdefault("nodes", found[0]["nodes"])
            for case, result in zip(part, found):
                case["phase_currents"] = result["current"]
                case["torque"] = result["torque"]
                case["flux_linkage"] = result["flux_linkage"]
    reference["runs"] = {name: reference["runs"][name] for name in RUNS if name in reference["runs"]}
    for name, run in reference["runs"].items():
        torques = [case["torque"] for case in run["cases"]]
        print(f"{name}: {run['nodes']} nodes, torque {min(torques):.5f} to {max(torques):.5f} N m")
    Path(arguments.output).write_text(json.dumps(reference, indent=1) + "\n", encoding="utf-8")
    print(f"written: {arguments.output}")


def _file_date(path: str) -> str:
    return datetime.date.fromtimestamp(Path(path).stat().st_mtime).isoformat()


if __name__ == "__main__":
    main()
