"""Write docs/published_motors.md: every case of the published-motor suite.

Run from the repository (needs Gmsh):

    python benchmarks/published.py

The cases, tolerances and published figures are those of
tests/published_suite.py, which the tests check; this script only works them
out, one process a motor, and writes the table, with the numbers also in
benchmarks/published.json.
"""

from __future__ import annotations

import datetime
import json
import os
import platform
import sys
import time
import warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tests"))

from published_suite import CASES, MOTORS  # noqa: E402

import polecraft  # noqa: E402

MOTOR_NAMES = {
    "sheffield_12s8p": "12s8p",
    "sheffield_12s8p_open": "12s8p, open slots",
    "sheffield_12s10p": "12s10p",
    "sheffield_12s14p": "12s14p",
    "ishak_12s10p": "12s10p (Ishak)",
    "vu_27s18p": "27s18p, outer rotor",
}
AGAINST = {"fe": "their 2D model", "measured": "their measurement"}
PAGE = ROOT / "benchmarks" / "published_page.md"


def work_out(motor: str) -> dict:
    """Every case of one motor: {key: {ours, theirs, gap}}."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return {case.key: {k: float(v) for k, v in case.compute().items()} for case in CASES if case.motor == motor}


def number(value: float) -> str:
    return f"{value:.4g}"


def main() -> None:
    began = time.perf_counter()
    os.environ.setdefault("OMP_NUM_THREADS", "2")
    with ProcessPoolExecutor(max_workers=len(MOTORS)) as pool:
        results = {}
        for found in pool.map(work_out, MOTORS):
            results.update(found)
    rows, notes = [], []
    for case in CASES:
        found = results[case.key]
        tolerance = "reported only" if case.tolerance is None else f"{100 * case.tolerance:g} %"
        signed = 100 * (found["ours"] - found["theirs"]) / abs(found["theirs"])
        rows.append(
            f"| `{case.key}` | {MOTOR_NAMES[case.motor]} | {case.quantity} | {AGAINST[case.against]} "
            f"| {number(found['ours'])} | {number(found['theirs'])} | {signed:+.1f} % | {tolerance} |"
        )
        if case.note:
            notes.append(f"- `{case.key}`: {case.note}")
        print(f"{case.key}: ours {found['ours']:.4g} theirs {found['theirs']:.4g} {signed:+.2f} %", flush=True)
    text = PAGE.read_text(encoding="utf-8").format(
        rows="\n".join(rows),
        notes="\n".join(notes),
        date=datetime.date.today().isoformat(),
        version=polecraft.__version__,
        python=platform.python_version(),
        system=f"{platform.system()} {platform.release()}",
        seconds=time.perf_counter() - began,
    )
    (ROOT / "docs" / "published_motors.md").write_text(text, encoding="utf-8", newline="\n")
    (ROOT / "benchmarks" / "published.json").write_text(
        json.dumps({"cases": results}, indent=1) + "\n", encoding="utf-8", newline="\n"
    )
    print("written: docs/published_motors.md, benchmarks/published.json")


if __name__ == "__main__":
    main()
