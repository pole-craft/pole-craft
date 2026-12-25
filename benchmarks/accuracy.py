"""Write docs/accuracy.md: every case of the benchmark suite, our value against FEMM's.

Run from the repository (needs Gmsh; FEMM is not needed, its results are stored):

    python benchmarks/accuracy.py

The cases, tolerances and FEMM results are those of tests/benchmark_suite.py,
which the tests check; this script only works them out and writes the table,
with the numbers also in benchmarks/accuracy.json.
"""

from __future__ import annotations

import datetime
import json
import platform
import sys
import time
import warnings
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tests"))

from benchmark_suite import CASES, LIBRARY, REFERENCE, stored  # noqa: E402

import polecraft  # noqa: E402

STEEL_NAMES = {"generic_35A_placeholder": "placeholder", LIBRARY: "M270-35A"}
DESIGN_NAMES = {REFERENCE: "36s42p", "qdd_outer_12s10p": "12s10p", "qdd_inner_12s10p": "12s10p inner"}

INTRO = """# Accuracy: Pole-Craft against FEMM 4.2

Every number Pole-Craft gives here is checked against FEMM 4.2, an
independent and widely used 2D finite-element program, on the same 2D
model: the same geometry, steel table, magnet and currents. The table lists
each comparison of the benchmark suite with the largest gap allowed; the
tests (`tests/test_benchmark_suite.py`) fail if any gap grows past it, so
anyone can rerun the check with `pytest`. FEMM's results are stored in
`tests/data/femm/` with the scripts that made them.

What this shows is that the 2D field solution and the quantities taken
from it are right for the model. It does not show that the model is right
for a real motor: both programs leave out the ends of the machine, and the
magnet is a placeholder (remanence 1.2 T, relative permeability 1.05), not a
real grade. How the model compares with a measured motor is in
[u8_comparison.md](u8_comparison.md).

- Designs: `designs/qdd_outer_36s42p.yaml` (36 slots, 42 poles, the
  reference motor), `designs/qdd_outer_12s10p.yaml` (12 slots, 10 poles)
  and, with the rotor inside the stator, `designs/qdd_inner_12s10p.yaml`.
- Steel: the placeholder curve `generic_35A_placeholder`, or the library's
  measured typical M270-35A curve, both stacked as the design files say.
- Pole-Craft solves the repeating slice on its default mesh (size 1), size
  0.5 for the inductances and 0.35 for the 12s10p cogging and loaded ripple.
  FEMM solves the whole machine, on a mesh twice as fine as its normal one
  for the static cases and the cogging, and on its normal mesh over a cycle.
- Currents are peak phase currents, on the q axis (the most torque per
  ampere) unless the case says d axis. Inductances are those of the 2D
  model, without end turns.

## Results

| Case | Design | Steel | Quantity | Pole-Craft | FEMM | Gap | Gap is | Tolerance |
|---|---|---|---|---:|---:|---:|---|---|
"""

OUTRO = """
Rows marked "reported only" are worked out but not checked; the notes say why.
The last rows compare FEMM with itself, its normal mesh against its fine one,
to show how far its own results are settled.

## Notes

{notes}

## Not compared

- The cogging torque of the 36s42p reference motor: about a thousandth of
  its torque, it does not settle as either program's mesh is refined, so
  only its timing (phase) is checked, in `tests/studies/test_femm_waveforms.py`.
- Core loss, efficiency, demagnetisation and the end-effect correction:
  FEMM's magnetostatic solve does not give them in a comparable form.

Made on {date} with Pole-Craft {version}, Python {python}, on {system}, in {seconds:.0f} s.
"""


def number(value) -> str:
    return value if isinstance(value, str) else f"{value:.5g}"


def main() -> None:
    began = time.perf_counter()
    rows, results, notes = [], {}, []
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # placeholder magnet without a temperature coefficient
        for case in CASES:
            found = case.compute()
            results[case.key] = {k: (v if isinstance(v, str) else float(v)) for k, v in found.items()}
            tolerance = "reported only" if case.tolerance is None else f"{100 * case.tolerance:g} %"
            rows.append(
                f"| `{case.key}` | {DESIGN_NAMES[case.design]} | {STEEL_NAMES[case.steel]} | {case.quantity} "
                f"| {number(found['ours'])} | {number(found['femm'])} | {100 * found['gap']:.2f} % "
                f"| {case.gap_is} | {tolerance} |"
            )
            if case.note:
                notes.append(f"- `{case.key}`: {case.note}")
            print(f"{case.key}: gap {100 * found['gap']:.3f} %", flush=True)
    text = INTRO + "\n".join(rows) + "\n" + OUTRO.format(
        notes="\n".join(notes),
        date=datetime.date.today().isoformat(),
        version=polecraft.__version__,
        python=platform.python_version(),
        system=f"{platform.system()} {platform.release()}",
        seconds=time.perf_counter() - began,
    )
    (ROOT / "docs" / "accuracy.md").write_text(text, encoding="utf-8", newline="\n")
    (ROOT / "benchmarks" / "accuracy.json").write_text(
        json.dumps({"femm_made_on": stored("benchmarks")["made_on"], "cases": results}, indent=1) + "\n",
        encoding="utf-8", newline="\n",
    )
    print("written: docs/accuracy.md, benchmarks/accuracy.json")


if __name__ == "__main__":
    main()
