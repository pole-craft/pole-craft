"""The processor and the GPU: finding a GPU, falling back, choosing by a timing test.

Most of these need no GPU: a stand-in takes its place. Those that compare
the real GPU with the processor are skipped where there is none.
"""

import sys
import types
import warnings
from pathlib import Path

import numpy as np
import pytest
from scipy import sparse

from polecraft.core import compute
from polecraft.core.compute import (
    DeviceUnavailableWarning,
    GpuStatus,
    chosen_device,
    device_choices,
    device_for,
    device_request,
    gpu_status,
    solve_batch,
    solve_sparse,
)
from polecraft.core.materials import Magnet, load_material
from polecraft.core.post import torque
from polecraft.core.problem import Problem, build_problem
from polecraft.core.solver import assemble_stiffness, solve

# Looked up when a test is set up, not when the file is read.
needs_gpu = pytest.mark.skipif(
    "not gpu_status().available", reason="needs an NVIDIA GPU and the optional cupy package"
)


def stiff_batch(batch: int, columns: int = 24, rows: int = 16, seed: int = 0) -> tuple:
    """Symmetric positive definite matrices of one pattern, like a solver's, and right-hand sides.

    Stiffness matrices of a rectangle, the reluctivity of each triangle
    spread over four decades and different in every system, with the
    boundary nodes taken out.
    """
    rng = np.random.default_rng(seed)
    x, y = np.meshgrid(np.linspace(0.0, 1.0, columns + 1), np.linspace(0.0, 1.0, rows + 1))
    nodes = np.column_stack([x.ravel(), y.ravel()])
    corner = (np.arange(rows)[:, None] * (columns + 1) + np.arange(columns)).ravel()
    triangles = np.concatenate(
        [
            np.column_stack([corner, corner + 1, corner + columns + 2]),
            np.column_stack([corner, corner + columns + 2, corner + columns + 1]),
        ]
    )
    inside = np.flatnonzero((x.ravel() > 0) & (x.ravel() < 1) & (y.ravel() > 0) & (y.ravel() < 1))
    matrices = []
    for _ in range(batch):
        nu = 10.0 ** rng.uniform(2.0, 6.0, len(triangles))
        matrices.append(assemble_stiffness(nodes, triangles, nu)[inside][:, inside].tocsr())
    return matrices, rng.normal(size=(batch, len(inside)))


@pytest.fixture(autouse=True)
def fresh_choices(monkeypatch: pytest.MonkeyPatch):
    """No timing test or device named outside a test reaches it."""
    monkeypatch.delenv(compute.DEVICE_VARIABLE, raising=False)
    compute.forget_device_choices()
    yield
    compute.forget_device_choices()


@pytest.fixture
def no_gpu(monkeypatch: pytest.MonkeyPatch) -> None:
    """A machine with no GPU package."""
    monkeypatch.setattr(compute, "_GPU_STATUS", GpuStatus(False, reason="the cupy package is not installed"))


class StandIn:
    """A GPU that is the processor in disguise, with a clock the test sets.

    Each system costs ``cpu`` seconds on the processor; a batch on the GPU
    costs ``gpu`` seconds whatever its size.
    """

    def __init__(self, monkeypatch: pytest.MonkeyPatch, cpu: float, gpu: float, solves=None):
        self.now = 0.0
        self.cpu_systems = 0
        self.gpu_batches = 0
        real = compute._cpu_solve

        def cpu_solve(name, matrix, right):
            self.now += cpu
            self.cpu_systems += 1
            return real(name, matrix, right)

        def gpu_solve(matrices, rights, start):
            self.now += gpu
            self.gpu_batches += 1
            found = np.stack([real("superlu", m.tocsc(), r) for m, r in zip(matrices, rights)])
            solved = np.ones(len(matrices), dtype=bool) if solves is None else solves(len(matrices))
            return np.where(solved[:, None], found, np.nan), solved

        monkeypatch.setattr(compute, "_GPU_STATUS", GpuStatus(True, name="stand-in", memory=2**32))
        monkeypatch.setattr(compute, "_cpu_solve", cpu_solve)
        monkeypatch.setattr(compute, "_gpu_solve_batch", gpu_solve)
        monkeypatch.setattr(compute, "_gpu_ready", lambda: None)
        monkeypatch.setattr(compute, "_clock", lambda: self.now)
        monkeypatch.setattr(compute, "GPU_LEAST_WORK", 0)


# Naming the device


def test_no_device_named_means_auto_and_auto_means_the_processor_for_one_system(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def looked():
        raise AssertionError("one system on 'auto' must not go looking for a GPU")

    monkeypatch.setattr(compute, "_detect_gpu", looked)
    monkeypatch.setattr(compute, "_GPU_STATUS", None)
    assert device_request(None) == "auto"
    assert device_for(None) == "cpu" and device_for("auto") == "cpu" and device_for("cpu") == "cpu"
    (matrix,), (right,) = stiff_batch(1)
    assert np.array_equal(solve_sparse(matrix, right), solve_sparse(matrix, right, device="cpu"))


def test_the_environment_variable_names_the_device_when_the_call_does_not(
    monkeypatch: pytest.MonkeyPatch, no_gpu: None
) -> None:
    monkeypatch.setenv(compute.DEVICE_VARIABLE, " CPU ")
    assert device_request(None) == "cpu"
    monkeypatch.setenv(compute.DEVICE_VARIABLE, "gpu")
    assert device_request(None) == "gpu" and device_request("cpu") == "cpu"  # the call wins
    monkeypatch.setenv(compute.DEVICE_VARIABLE, "graphics")
    with pytest.raises(ValueError, match="unknown device 'graphics' .*POLECRAFT_DEVICE.*auto, cpu, gpu"):
        device_request(None)


@pytest.mark.parametrize("device", ["GPU", "cuda", "", 0, True])
def test_an_unknown_device_is_an_error(device: object) -> None:
    with pytest.raises(ValueError, match="unknown device"):
        device_request(device)
    (matrix,), (right,) = stiff_batch(1)
    with pytest.raises(ValueError, match="unknown device"):
        solve_sparse(matrix, right, device=device)
    with pytest.raises(ValueError, match="unknown device"):
        solve_batch([matrix], [right], device=device)


# Finding the GPU


def test_no_cupy_package_means_no_gpu_and_says_so(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(sys.modules, "cupy", None)  # makes "import cupy" fail
    monkeypatch.setattr(compute, "_GPU_STATUS", None)
    status = gpu_status()
    assert not status.available and status.reason == "the cupy package is not installed"
    assert status.name is None and status.memory is None


def test_a_cupy_that_will_not_load_or_finds_no_card_means_no_gpu(monkeypatch: pytest.MonkeyPatch) -> None:
    class Broken(types.ModuleType):
        def __getattr__(self, name):
            raise OSError("cublas64_12.dll not found")

    monkeypatch.setitem(sys.modules, "cupy", Broken("cupy"))
    monkeypatch.setitem(sys.modules, "cupyx", types.ModuleType("cupyx"))
    monkeypatch.setitem(sys.modules, "cupyx.scipy", types.ModuleType("cupyx.scipy"))
    monkeypatch.setitem(sys.modules, "cupyx.scipy.sparse", types.ModuleType("cupyx.scipy.sparse"))
    monkeypatch.setattr(compute, "_GPU_STATUS", None)
    status = gpu_status()
    assert not status.available and "cublas64_12.dll not found" in status.reason

    cards = types.ModuleType("cupy")
    cards.cuda = types.SimpleNamespace(runtime=types.SimpleNamespace(getDeviceCount=lambda: 0))
    monkeypatch.setitem(sys.modules, "cupy", cards)
    assert gpu_status(refresh=True).reason == "no NVIDIA GPU was found"


def test_the_gpu_is_looked_for_once(monkeypatch: pytest.MonkeyPatch) -> None:
    looks = []
    monkeypatch.setattr(compute, "_detect_gpu", lambda: looks.append(1) or GpuStatus(False, reason="none"))
    monkeypatch.setattr(compute, "_GPU_STATUS", None)
    assert gpu_status() is gpu_status() and len(looks) == 1
    gpu_status(refresh=True)
    assert len(looks) == 2


# Falling back


def test_asking_for_a_gpu_that_is_not_there_warns_and_uses_the_processor(no_gpu: None) -> None:
    matrices, rights = stiff_batch(3)
    expected = np.stack([solve_sparse(m, r) for m, r in zip(matrices, rights)])
    with pytest.warns(DeviceUnavailableWarning, match=r"not installed.*pip install \"polecraft\[gpu\]\"") as caught:
        one = solve_sparse(matrices[0], rights[0], device="gpu")
    assert caught[0].filename == __file__  # points at the line that asked
    assert np.array_equal(one, expected[0])  # identical, not only close
    with pytest.warns(DeviceUnavailableWarning) as caught:
        many = solve_batch(matrices, rights, device="gpu")
    assert caught[0].filename == __file__
    assert np.array_equal(many, expected)


def test_auto_without_a_gpu_is_silent_and_identical_to_the_processor(no_gpu: None) -> None:
    matrices, rights = stiff_batch(4, columns=80, rows=80)
    assert rights.size >= compute.GPU_LEAST_WORK
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        found = solve_batch(matrices, rights)
    assert np.array_equal(found, solve_batch(matrices, rights, device="cpu"))
    assert device_choices() == []


def test_a_field_solve_falls_back_too_and_records_the_device(no_gpu: None) -> None:
    problem = small_problem()
    reference = solve(problem)
    assert reference.device == "cpu"
    with pytest.warns(DeviceUnavailableWarning):
        solution = solve(problem, device="gpu")
    assert solution.device == "cpu" and np.array_equal(solution.potential, reference.potential)
    assert solution.timing_report().startswith("Timing (solver: superlu)")


def test_a_device_named_in_the_call_wins_over_the_environment_variable(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    problem = small_problem()
    reference = solve(problem, device="cpu")
    gpu = StandIn(monkeypatch, cpu=0.0, gpu=0.0)
    monkeypatch.setenv(compute.DEVICE_VARIABLE, "gpu")
    solution = solve(problem, device="cpu")
    assert gpu.gpu_batches == 0  # solved where the solution says it was
    assert solution.device == "cpu" and np.array_equal(solution.potential, reference.potential)
    assert solution.timing_report().startswith("Timing (solver: superlu)")
    assert solve(problem).device == "gpu" and gpu.gpu_batches > 0  # the variable still names it


def test_an_unknown_device_in_the_variable_does_not_stop_a_call_that_names_one(
    monkeypatch: pytest.MonkeyPatch, no_gpu: None
) -> None:
    problem = small_problem()
    reference = solve(problem, device="cpu")
    (matrix,), (right,) = stiff_batch(1)
    monkeypatch.setenv(compute.DEVICE_VARIABLE, "graphics")
    assert np.array_equal(solve(problem, device="cpu").potential, reference.potential)
    assert np.array_equal(solve(problem, device="auto").potential, reference.potential)
    solve_sparse(matrix, right, device="cpu")
    solve_batch([matrix], [right], device="auto")
    with pytest.raises(ValueError, match="unknown device 'graphics'"):
        solve(problem)


@needs_gpu
def test_a_field_solve_named_cpu_stays_off_the_real_gpu(monkeypatch: pytest.MonkeyPatch) -> None:
    problem = small_problem()
    reference = solve(problem, device="cpu")
    monkeypatch.setenv(compute.DEVICE_VARIABLE, "gpu")
    solution = solve(problem, device="cpu")
    # Conjugate gradients would differ in the last digits.
    assert solution.device == "cpu" and np.array_equal(solution.potential, reference.potential)


def small_problem() -> Problem:
    """A square of saturating steel around a current, fixed at its edge."""
    n = 12
    x, y = np.meshgrid(np.linspace(0.0, 0.02, n + 1), np.linspace(0.0, 0.02, n + 1))
    nodes = np.column_stack([x.ravel(), y.ravel()])
    corner = (np.arange(n)[:, None] * (n + 1) + np.arange(n)).ravel()
    triangles = np.concatenate(
        [np.column_stack([corner, corner + 1, corner + n + 2]), np.column_stack([corner, corner + n + 2, corner + n + 1])]
    )
    middle = nodes[triangles].mean(axis=1)
    inner = np.all(np.abs(middle - 0.01) < 0.004, axis=1)
    edge = np.flatnonzero((x.ravel() == 0) | (x.ravel() == 0.02) | (y.ravel() == 0) | (y.ravel() == 0.02))
    return Problem(
        nodes=nodes,
        triangles=triangles,
        materials=(load_material("generic_35A_placeholder"), compute_air()),
        triangle_material=np.where(inner, 1, 0),
        current_density=np.where(inner, 4e6, 0.0),
        remanence=np.zeros((len(triangles), 2)),
        fixed_nodes=edge,
        fixed_values=0.0,
    )


def compute_air():
    from polecraft.core.materials import AIR

    return AIR


# Batches on the processor


def test_a_batch_on_the_processor_is_the_systems_solved_one_by_one() -> None:
    matrices, rights = stiff_batch(5)
    found = solve_batch(matrices, rights, device="cpu")
    assert found.shape == rights.shape
    for k in range(5):
        assert np.array_equal(found[k], solve_sparse(matrices[k], rights[k]))
    assert np.array_equal(solve_batch(matrices, rights, solver="banded", device="cpu")[2],
                          solve_sparse(matrices[2], rights[2], "banded"))


def test_a_batch_checks_what_it_is_given() -> None:
    matrices, rights = stiff_batch(3)
    with pytest.raises(ValueError, match="one row per matrix"):
        solve_batch(matrices, rights[:2])
    with pytest.raises(ValueError, match="system 1: the right-hand side must have one value per row"):
        solve_batch([matrices[0], matrices[1][:-1, :-1], matrices[2]], rights)
    bad = rights.copy()
    bad[2, 0] = np.nan
    with pytest.raises(ValueError, match="system 2: .*finite"):
        solve_batch(matrices, bad)
    with pytest.raises(ValueError, match="system 1: .*singular"):
        solve_batch([matrices[0], matrices[1] * 0.0, matrices[2]], rights, device="cpu")
    with pytest.raises(ValueError, match="start must be finite numbers of shape"):
        solve_batch(matrices, rights, start=rights[:, :-1])
    assert solve_batch([], np.zeros((0, 7))).shape == (0, 7)


# Choosing by the timing test


def test_the_faster_device_in_the_timing_test_does_the_batches_that_follow(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    matrices, rights = stiff_batch(8)
    expected = solve_batch(matrices, rights, device="cpu")
    size = rights.shape[1]

    gpu = StandIn(monkeypatch, cpu=0.010, gpu=0.030)  # 8 systems: 0.080 s against 0.030 s
    assert chosen_device(size, 8) is None
    assert np.array_equal(solve_batch(matrices, rights), expected)  # the test's answers are used
    (choice,) = device_choices()
    assert choice.device == "gpu" and (choice.size, choice.batch) == (size, 8)
    assert choice.cpu_seconds == pytest.approx(0.080) and choice.gpu_seconds == pytest.approx(0.030)
    assert (gpu.cpu_systems, gpu.gpu_batches) == (compute.TRIAL_SYSTEMS, 1)
    assert chosen_device(size, 8) == "gpu"
    for _ in range(3):
        assert np.array_equal(solve_batch(matrices, rights), expected)
    assert (gpu.cpu_systems, gpu.gpu_batches) == (compute.TRIAL_SYSTEMS, 4)  # no further test

    compute.forget_device_choices()
    slow = StandIn(monkeypatch, cpu=0.010, gpu=0.090)  # the GPU loses
    assert np.array_equal(solve_batch(matrices, rights), expected)
    assert device_choices()[0].device == "cpu" and chosen_device(size, 8) == "cpu"
    for _ in range(3):
        solve_batch(matrices, rights)
    assert (slow.cpu_systems, slow.gpu_batches) == (compute.TRIAL_SYSTEMS + 24, 1)


def test_each_size_of_batch_has_its_own_timing_test(monkeypatch: pytest.MonkeyPatch) -> None:
    matrices, rights = stiff_batch(32)
    size = rights.shape[1]
    # The GPU takes 0.050 s a batch: slower for 4 systems, faster for 32.
    StandIn(monkeypatch, cpu=0.010, gpu=0.050)
    solve_batch(matrices[:4], rights[:4])
    solve_batch(matrices, rights)
    assert chosen_device(size, 4) == "cpu" and chosen_device(size, 32) == "gpu"
    assert chosen_device(size, 30) == "gpu"  # about the same size: no new test
    assert len(device_choices()) == 2


def test_batches_with_and_without_a_start_or_with_another_solver_are_timed_apart(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    matrices, rights = stiff_batch(8)
    size = rights.shape[1]
    StandIn(monkeypatch, cpu=0.010, gpu=0.030)
    solve_batch(matrices, rights, start=np.zeros_like(rights))
    assert len(device_choices()) == 1
    solve_batch(matrices, rights)
    assert len(device_choices()) == 2
    solve_batch(matrices, rights, solver="banded")
    solve_batch(matrices, rights, solver="banded", start=np.zeros_like(rights))
    choices = device_choices()
    assert len(choices) == 4
    assert {(c.started, c.solver) for c in choices} == {
        (True, "superlu"), (False, "superlu"), (False, "banded"), (True, "banded")
    }
    solve_batch(matrices, rights, start=rights)  # same key as the first: no new test
    assert len(device_choices()) == 4
    assert chosen_device(size, 8) == "gpu"
    assert chosen_device(size, 8, started=True, solver="banded") == "gpu"
    compute.forget_device_choices()
    solve_batch(matrices, rights, start=np.zeros_like(rights))
    assert chosen_device(size, 8, started=True) == "gpu" and chosen_device(size, 8) is None


def test_a_named_device_overrides_the_timing_test(monkeypatch: pytest.MonkeyPatch) -> None:
    matrices, rights = stiff_batch(8)
    gpu = StandIn(monkeypatch, cpu=0.010, gpu=0.030)
    solve_batch(matrices, rights)  # the GPU wins
    before = (gpu.cpu_systems, gpu.gpu_batches)
    solve_batch(matrices, rights, device="cpu")
    assert (gpu.cpu_systems, gpu.gpu_batches) == (before[0] + 8, before[1])
    monkeypatch.setenv(compute.DEVICE_VARIABLE, "cpu")
    solve_batch(matrices, rights)
    assert (gpu.cpu_systems, gpu.gpu_batches) == (before[0] + 16, before[1])

    compute.forget_device_choices()
    monkeypatch.delenv(compute.DEVICE_VARIABLE)
    slow = StandIn(monkeypatch, cpu=0.010, gpu=0.090)
    solve_batch(matrices, rights)  # the GPU loses
    solve_batch(matrices, rights, device="gpu")
    monkeypatch.setenv(compute.DEVICE_VARIABLE, "gpu")
    solve_batch(matrices, rights)
    assert slow.gpu_batches == 3 and len(device_choices()) == 1  # named runs are not timing tests


def test_a_small_batch_goes_to_the_processor_without_a_timing_test(monkeypatch: pytest.MonkeyPatch) -> None:
    matrices, rights = stiff_batch(4)
    gpu = StandIn(monkeypatch, cpu=0.010, gpu=0.0)
    monkeypatch.setattr(compute, "GPU_LEAST_WORK", rights.size + 1)
    solve_batch(matrices, rights)
    assert (gpu.cpu_systems, gpu.gpu_batches) == (4, 0) and device_choices() == []
    monkeypatch.setattr(compute, "GPU_LEAST_WORK", rights.size)
    solve_batch(matrices, rights)
    assert gpu.gpu_batches == 1 and len(device_choices()) == 1


def test_systems_the_gpu_cannot_solve_are_solved_on_the_processor(monkeypatch: pytest.MonkeyPatch) -> None:
    matrices, rights = stiff_batch(6)
    expected = solve_batch(matrices, rights, device="cpu")
    refused = np.array([True, False, True, True, False, True])
    gpu = StandIn(monkeypatch, cpu=0.01, gpu=0.01, solves=lambda count: refused[:count])
    assert np.array_equal(solve_batch(matrices, rights, device="gpu"), expected)
    assert gpu.cpu_systems == 2
    StandIn(monkeypatch, cpu=0.01, gpu=0.01, solves=lambda count: np.zeros(count, dtype=bool))
    assert np.array_equal(solve_sparse(matrices[1], rights[1], device="gpu"), expected[1])


# The real GPU against the processor


@needs_gpu
def test_the_gpu_is_described() -> None:
    status = gpu_status()
    assert status.name and status.memory > 2**28 and status.reason is None


@needs_gpu
def test_the_gpu_solves_one_system_as_the_processor_does() -> None:
    (matrix,), (right,) = stiff_batch(1, columns=40, rows=30)
    expected = solve_sparse(matrix, right)
    found = solve_sparse(matrix, right, device="gpu")
    assert not np.array_equal(found, expected)  # it was not the processor's solver
    assert np.abs(found - expected).max() <= 1e-9 * np.abs(expected).max()


@needs_gpu
@pytest.mark.parametrize("batch", [1, 2, 17])
def test_the_gpu_solves_a_batch_as_the_processor_does(batch: int) -> None:
    matrices, rights = stiff_batch(batch)
    rights[batch // 2] *= 1e6  # sizes that differ between systems
    expected = solve_batch(matrices, rights, device="cpu")
    found = solve_batch(matrices, rights, device="gpu")
    scale = np.abs(expected).max(axis=1, keepdims=True)
    assert np.all(np.abs(found - expected) <= 1e-9 * scale)
    guessed = solve_batch(matrices, rights, device="gpu", start=expected * 1.001)
    assert np.all(np.abs(guessed - expected) <= 1e-9 * scale)


@needs_gpu
def test_the_gpu_does_not_change_its_inputs_and_takes_any_sparse_form() -> None:
    matrices, rights = stiff_batch(3)
    kept = [m.copy() for m in matrices], rights.copy()
    expected = solve_batch(matrices, rights, device="gpu")
    assert all((a != b).nnz == 0 for a, b in zip(matrices, kept[0])) and np.array_equal(rights, kept[1])
    mixed = [matrices[0].tocsc(), matrices[1].tocoo(), matrices[2].toarray()]
    assert np.allclose(solve_batch(mixed, rights, device="gpu"), expected, rtol=1e-9, atol=0.0)


@needs_gpu
@pytest.mark.parametrize("kind", [int, bool])
def test_the_gpu_takes_whole_number_and_true_or_false_right_hand_sides(kind: type) -> None:
    matrices, rights = stiff_batch(3)
    whole = (np.round(rights * 3) if kind is int else rights > 0).astype(kind)
    expected = solve_batch(matrices, whole.astype(float), device="cpu")
    found = solve_batch(matrices, whole, device="gpu")
    assert np.all(np.abs(found - expected) <= 1e-9 * np.abs(expected).max(axis=1, keepdims=True))


@needs_gpu
def test_gpu_batches_that_do_not_fit_its_memory_are_split(monkeypatch: pytest.MonkeyPatch) -> None:
    matrices, rights = stiff_batch(7)
    expected = solve_batch(matrices, rights, device="cpu")
    monkeypatch.setattr(compute, "GPU_MEMORY_SHARE", 0.0)  # one system at a time
    found = solve_batch(matrices, rights, device="gpu")
    assert np.all(np.abs(found - expected) <= 1e-9 * np.abs(expected).max(axis=1, keepdims=True))


@needs_gpu
def test_what_conjugate_gradients_cannot_solve_still_gets_the_right_answer() -> None:
    matrices, rights = stiff_batch(4)
    rng = np.random.default_rng(3)
    size = rights.shape[1]
    general = (sparse.random(size, size, 0.02, random_state=rng) + sparse.identity(size) * 5.0).tocsr()
    indefinite = (matrices[2] - sparse.identity(size) * matrices[2].diagonal().mean()).tocsr()
    rights[3] = 0.0  # and one with nothing to solve
    mixed = [matrices[0], general, indefinite, matrices[3]]
    expected = solve_batch(mixed, rights, device="cpu")
    found = solve_batch(mixed, rights, device="gpu")
    assert np.all(np.abs(found - expected) <= 1e-9 * np.abs(expected).max(axis=1, keepdims=True).clip(1e-300))
    assert np.array_equal(found[3], np.zeros(size))
    with pytest.raises(ValueError, match="system 1: .*singular"):
        solve_batch([matrices[0], matrices[1] * 0.0], rights[:2], device="gpu")


@needs_gpu
def test_auto_runs_a_real_timing_test_and_keeps_to_it() -> None:
    matrices, rights = stiff_batch(24, columns=40, rows=30)
    assert rights.size >= compute.GPU_LEAST_WORK
    expected = solve_batch(matrices, rights, device="cpu")
    found = solve_batch(matrices, rights)
    (choice,) = device_choices()
    assert choice.cpu_seconds > 0.0 and choice.gpu_seconds > 0.0
    assert choice.device == ("gpu" if choice.gpu_seconds < choice.cpu_seconds else "cpu")
    assert np.all(np.abs(found - expected) <= 1e-9 * np.abs(expected).max(axis=1, keepdims=True))
    again = solve_batch(matrices, rights)
    assert len(device_choices()) == 1
    assert np.all(np.abs(again - expected) <= 1e-9 * np.abs(expected).max(axis=1, keepdims=True))


@pytest.fixture(scope="module")
def motor() -> tuple:
    pytest.importorskip("gmsh", reason="meshing needs the optional Gmsh package")
    from polecraft.core.mesh import build_mesh
    from polecraft.design import load_design
    from polecraft.machines import machine_for

    root = Path(__file__).resolve().parents[2]
    machine = machine_for(load_design(root / "designs" / "qdd_outer_36s42p.yaml"))
    mesh = build_mesh(machine.build_geometry())
    # Placeholders: not the design's real steel or magnet grade.
    materials = {
        "M270-35A": load_material("generic_35A_placeholder"),
        "N42SH": Magnet(remanence=1.2, relative_permeability=1.05),
    }
    return machine, mesh, materials


@needs_gpu
@pytest.mark.parametrize("current", [0.0, 10.0, 40.0])
def test_the_gpu_gives_the_same_motor_field_and_torque(motor: tuple, current: float) -> None:
    problem = build_problem(*motor, current=current)
    reference = solve(problem)
    solution = solve(problem, device="gpu")
    assert solution.device == "gpu" and reference.device == "cpu"
    assert solution.timing_report().startswith("Timing (solver: conjugate gradients on the GPU)")
    assert solution.residuals[-1] <= 1e-10
    scale = np.abs(reference.potential).max()
    assert np.abs(solution.potential - reference.potential).max() <= 1e-7 * scale
    assert np.abs(solution.flux_density - reference.flux_density).max() <= 1e-6
    # Against the torque at 10 A (about 0.5 N m for this slice's share of the machine).
    assert torque(problem, solution) == pytest.approx(torque(problem, reference), rel=1e-7, abs=1e-8)
