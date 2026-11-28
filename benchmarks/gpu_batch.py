"""Time batches of field-solve linear systems on the processor and on the GPU.

A manual tool, not part of the tests. Needs Gmsh, an NVIDIA GPU and the
gpu extra (pip install "polecraft[gpu]"). Run from the repository, with
nothing else running:

    python benchmarks/gpu_batch.py

The systems are real ones: the reference design (36 slots, 42 poles, the
placeholder steel and magnet of the FEMM checks) is solved at a spread of
currents from 0 to 60 A peak, and the last linear system of each Newton
iteration is kept, so the steel is saturated differently in each. They are
made on the repeating slice at two mesh sizes and on the whole machine.
Batches of 1 to 512 of them are then solved by ``solve_batch`` on the
processor (SuperLU, one system after another, one core) and on the GPU
(conjugate gradients on all at once), and the largest difference between
the two answers is noted. Results go to benchmarks/gpu_batch.json and the
table that docs/benchmarks.md quotes is printed.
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
from polecraft.core import compute, solver
from polecraft.core.materials import Magnet, load_material
from polecraft.core.mesh import build_mesh
from polecraft.core.problem import build_problem

ROOT = Path(__file__).resolve().parents[1]
DESIGN = "designs/qdd_outer_36s42p.yaml"
STEEL = "generic_35A_placeholder"
REMANENCE, PERMEABILITY = 1.2, 1.05
MOST_CURRENT = 60.0  # A peak
BATCHES = (1, 8, 32, 128, 512)
# Name, mesh size, whole machine or slice, largest batch.
MODELS = (
    ("slice, default mesh", 1.0, False, 512),
    ("slice, mesh size 0.5", 0.5, False, 512),
    ("whole machine, default mesh", 1.0, True, 128),
)


def systems(machine, materials, size: float, full: bool, count: int) -> tuple[int, list, np.ndarray]:
    """``count`` linear systems of field solves at currents from 0 to the most; and the node count."""
    mesh = build_mesh(machine.build_geometry(full=full), size=size)
    kept: list = []
    last: list = []
    real = solver.solve_sparse

    def record(matrix, right, name=None):
        last[:] = [(matrix.tocsr(), np.array(right))]
        return real(matrix, right, name)

    solver.solve_sparse = record  # the systems a field solve hands to the sparse solver
    try:
        for current in np.linspace(0.0, MOST_CURRENT, count):
            solver.solve(build_problem(machine, mesh, materials, current=float(current)))
            kept += last
    finally:
        solver.solve_sparse = real
    return len(mesh.nodes), [matrix for matrix, _ in kept], np.stack([right for _, right in kept])


def timed(matrices, rights, device: str, repeats: int) -> tuple[float, np.ndarray]:
    best = float("inf")
    for _ in range(repeats):
        began = time.perf_counter()
        found = compute.solve_batch(matrices, rights, device=device)
        best = min(best, time.perf_counter() - began)
    return best, found


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--repeats", type=int, default=3, help="runs of each batch; the best is kept")
    parser.add_argument("--output", default=str(ROOT / "benchmarks" / "gpu_batch.json"))
    arguments = parser.parse_args()
    status = compute.gpu_status()
    if not status.available:
        raise SystemExit(f"no GPU can be used: {status.reason}")
    machine = machine_for(load_design(ROOT / DESIGN))
    materials = {
        machine.design.steel.stator: load_material(STEEL),
        machine.design.magnet.material: Magnet(remanence=REMANENCE, relative_permeability=PERMEABILITY),
    }
    compute._gpu_ready()  # the GPU's first-use set-up is not what is timed
    rows = []
    for name, size, full, most in MODELS:
        nodes, matrices, rights = systems(machine, materials, size, full, min(most, 64))
        for batch in (b for b in BATCHES if b <= most):
            # More systems than were made: the same ones again, which costs the same to solve.
            pick = np.arange(batch) % len(matrices)
            chosen, right = [matrices[k] for k in pick], rights[pick]
            cpu_seconds, cpu = timed(chosen, right, "cpu", arguments.repeats)
            gpu_seconds, gpu = timed(chosen, right, "gpu", arguments.repeats)
            compute.forget_device_choices()
            compute.solve_batch(chosen, right, device="auto")
            rows.append({
                "model": name,
                "nodes": nodes,
                "unknowns": rights.shape[1],
                "batch": batch,
                "cpu_seconds": cpu_seconds,
                "gpu_seconds": gpu_seconds,
                "gpu_speed_up": cpu_seconds / gpu_seconds,
                "largest_difference": float(
                    (np.abs(gpu - cpu).max(axis=1) / np.abs(cpu).max(axis=1)).max()
                ),
                "auto_chose": compute.chosen_device(rights.shape[1], batch) or "cpu (too small to test)",
            })
            print(rows[-1])
    data = {
        "date": datetime.date.today().isoformat(),
        "machine": machine_info(),
        "gpu": {"name": status.name, "memory_GB": round(status.memory / 2**30, 1)},
        "cupy": compute._LOADED["gpu"].__version__,
        "design": DESIGN,
        "repeats": arguments.repeats,
        "runs": rows,
    }
    Path(arguments.output).write_text(json.dumps(data, indent=1) + "\n", encoding="utf-8")
    print(table(data))


def table(data: dict) -> str:
    """The table that docs/benchmarks.md quotes."""
    lines = [
        "| Model | Unknowns | Systems | Processor (s) | GPU (s) | GPU against processor | \"auto\" chose |",
        "|---|---:|---:|---:|---:|---:|---|",
    ]
    for row in data["runs"]:
        ratio = row["gpu_speed_up"]
        verdict = f"{ratio:.1f} times faster" if ratio >= 1.0 else f"{1.0 / ratio:.1f} times slower"
        lines.append(
            f"| {row['model']} | {row['unknowns']:,} | {row['batch']} | {row['cpu_seconds']:.3f} | "
            f"{row['gpu_seconds']:.3f} | {verdict} | {row['auto_chose']} |"
        )
    return "\n".join(lines)


if __name__ == "__main__":
    main()
