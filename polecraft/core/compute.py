"""The heavy arithmetic of a solve: sparse linear systems and matrix assembly.

The field solver hands its linear systems to ``solve_sparse`` and names the
solver to use, so a faster one can be put in without touching the solver's
logic. All of them run on the processor; the graphics processor (GPU) has
its own section at the end. Three need nothing beyond SciPy.
PARDISO is somewhat quicker but comes in a package of its own, which is
optional. SciPy's SuperLU is used unless another solver is named; PARDISO is
used only when asked for by name, and if it is not installed then, SuperLU
does the work. It does not exist for Macs or ARM processors; there it is
never used and never suggested.
``available_solvers`` lists what can be chosen on this machine.

Two things to know about PARDISO. The first solve in a process takes about
a third of a second longer, while its library loads; the timing report of a
field solve lists that as its own line. And it uses several processor cores
by itself, so when many solves run side by side in separate processes, give
each one core (set the environment variable MKL_NUM_THREADS to 1).

The matrices of a field problem are symmetric and positive definite: the
stiffness matrix with its fixed nodes taken out.

The GPU (an NVIDIA card, through the optional cupy package) is for batches:
``solve_batch`` solves many systems together, and with device "auto" a
short timing test decides whether the GPU or the processor does batches of
each size. One system alone is quicker on the processor, so "auto" keeps it
there. With no GPU everything runs on the processor. The device can be
named in each call, or for a whole run in the environment variable
POLECRAFT_DEVICE ("auto", "cpu" or "gpu").
"""

from __future__ import annotations

import dataclasses
import math
import os
import platform
import sys
import threading
import time
import warnings
from typing import Callable, Sequence

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy import sparse
from scipy.linalg import LinAlgError, solveh_banded
from scipy.sparse.csgraph import reverse_cuthill_mckee
from scipy.sparse.linalg import splu

# Always there, and what is used when no solver is named.
DEFAULT_SOLVER = "superlu"

# Optional solvers, used only when named: the package extra that installs each.
_EXTRAS = {"pardiso": "pardiso"}

# Optional packages once tried: the module, or the error that loading it gave.
_LOADED: dict[str, object] = {}


class SolverUnavailableWarning(UserWarning):
    """A solver was asked for whose package is not installed; another was used."""

# A solution is refused if it leaves more than this fraction of the
# right-hand side unbalanced. Rounding alone leaves far less, even with steel
# beside air (about 1e-12 on motor models); a singular matrix usually leaves
# about all of it.
WORST_RESIDUAL = 1e-4

SINGULAR = (
    "the linear system is singular or too badly conditioned to solve: "
    "some unknown is not tied to a fixed value"
)


def _superlu(matrix: sparse.csc_matrix, right: NDArray[np.float64]) -> NDArray[np.float64]:
    return splu(matrix).solve(right)


def _superlu_symmetric(
    matrix: sparse.csc_matrix, right: NDArray[np.float64]
) -> NDArray[np.float64]:
    factors = splu(
        matrix,
        permc_spec="MMD_AT_PLUS_A",
        diag_pivot_thresh=0.0,
        options={"SymmetricMode": True},
    )
    return factors.solve(right)


def _banded(matrix: sparse.csc_matrix, right: NDArray[np.float64]) -> NDArray[np.float64]:
    size = matrix.shape[0]
    difference = abs(matrix - matrix.T)
    if difference.nnz and difference.max() > 1e-10 * abs(matrix).max():
        raise ValueError("the banded solver needs a symmetric matrix")
    # Renumber the unknowns so that tied ones are close together: the matrix
    # then has all its entries in a narrow band along the diagonal.
    order = reverse_cuthill_mckee(matrix.tocsr(), symmetric_mode=True)
    entries = matrix[order][:, order].tocoo()
    below = entries.row >= entries.col
    row, column, value = entries.row[below], entries.col[below], entries.data[below]
    offset = row - column
    width = int(offset.max()) + 1 if offset.size else 1
    # Lower band storage: entry (i, j) is kept at [i - j, j].
    band = np.bincount(offset * size + column, weights=value, minlength=width * size)
    try:
        x = solveh_banded(band.reshape(width, size), right[order], lower=True)
    except LinAlgError:
        raise ValueError(
            "the banded solver needs a symmetric positive definite matrix; "
            "this one is singular or indefinite"
        ) from None
    result = np.empty(size)
    result[order] = x
    return result


def _load(name: str) -> object:
    """Import the package of an optional solver."""
    if name == "pardiso":
        import pypardiso

        return pypardiso
    raise ImportError(name)


def _supported(name: str) -> bool:
    """Whether a solver's package exists for this kind of machine at all.

    PARDISO comes with Intel's MKL, which there is for Intel and AMD
    processors on Windows and Linux, not for Macs or ARM processors.
    """
    if name == "pardiso":
        system, processor = _machine()
        return system != "darwin" and processor in ("x86_64", "AMD64")
    return True


def _machine() -> tuple[str, str]:
    """The operating system and the processor type, as Python names them."""
    return sys.platform, platform.machine()


def _usable(name: str) -> bool:
    """Whether a solver can be used here: built in, or its package loads."""
    if name not in _EXTRAS:
        return True
    if not _supported(name):
        return False
    if name not in _LOADED:
        try:
            _LOADED[name] = _load(name)
        except (ImportError, OSError) as error:  # not installed, or its library will not load
            _LOADED[name] = error
    return not isinstance(_LOADED[name], Exception)


def _load_failure(name: str) -> str | None:
    """Why an installed optional solver could not be loaded; None if it is just not installed."""
    if not _supported(name) or _usable(name):
        return None
    error = _LOADED.get(name)
    if not isinstance(error, Exception) or isinstance(error, ModuleNotFoundError):
        return None
    return str(error)


# PARDISO solver objects by matrix type, kept so that each is set up once.
# One solve at a time: the objects hold the library's working memory, and two
# threads using them together crash the process.
_PARDISO: dict[int, object] = {}
_PARDISO_LOCK = threading.Lock()

# The answer of PARDISO's symmetric mode is taken only if it balances the
# equations to rounding. A matrix that is not quite symmetric gives a wrong
# answer there that a looser check would let through.
SYMMETRIC_RESIDUAL = 1e-10


def _pardiso_solver(matrix_type: int) -> object:
    if matrix_type not in _PARDISO:
        _PARDISO[matrix_type] = _LOADED["pardiso"].PyPardisoSolver(mtype=matrix_type)
    return _PARDISO[matrix_type]


def _pardiso(matrix: sparse.csc_matrix, right: NDArray[np.float64]) -> NDArray[np.float64]:
    # A field problem's matrix is symmetric and positive definite. PARDISO
    # then needs only the upper triangle and works about a third faster, so
    # that is tried first. If the answer does not balance the equations, the
    # matrix was not of that kind, and it is solved again as a general one.
    failure = _LOADED["pardiso"].pardiso_wrapper.PyPardisoError
    with _PARDISO_LOCK:
        symmetric = _pardiso_solver(2)
        try:
            x = symmetric.solve(sparse.triu(matrix, format="csr"), right)
            if np.abs(matrix @ x - right).max() <= SYMMETRIC_RESIDUAL * np.abs(right).max():
                return x
        except (failure, ValueError):  # not positive definite, or an empty row
            pass
        finally:
            symmetric.free_memory()  # the factors are not used again
        general = _pardiso_solver(11)
        try:
            return general.solve(matrix.tocsr(), right)
        except failure:
            raise ValueError(SINGULAR) from None
        finally:
            general.free_memory()


_READY: set[str] = set()


def prepare(solver: str) -> None:
    """Get a solver ready, so that its first real solve is not slowed by loading it.

    PARDISO loads its library on first use, which takes a fraction of a
    second, once in a process. The other solvers need nothing.
    """
    if solver == "pardiso" and solver not in _READY and _usable(solver):
        _pardiso(sparse.identity(2, format="csc"), np.ones(2))
        _READY.add(solver)


_SOLVERS: dict[str, tuple[Callable, str]] = {
    "superlu": (
        _superlu,
        "SciPy's SuperLU, a sparse direct solver; steady across model sizes",
    ),
    "superlu_symmetric": (
        _superlu_symmetric,
        "SuperLU set up for symmetric matrices; often a little quicker, much slower on some meshes",
    ),
    "banded": (
        _banded,
        "renumbering to a narrow band, then LAPACK's banded Cholesky; slower, a separate check "
        "that needs a symmetric positive definite matrix",
    ),
    "pardiso": (
        _pardiso,
        "PARDISO from Intel's MKL, through the optional pypardiso package; quickest on large "
        "models, about level with SuperLU on small ones",
    ),
}


def known_solvers() -> list[str]:
    """Names of all the solvers there are, installed here or not."""
    return list(_SOLVERS)


def available_solvers() -> list[str]:
    """Names of the solvers that can be used here; first the one used by default."""
    others = sorted(name for name in _SOLVERS if name != DEFAULT_SOLVER and _usable(name))
    return [DEFAULT_SOLVER] + others


def solver_descriptions() -> dict[str, str]:
    """One line about each available solver, by name."""
    return {name: _SOLVERS[name][1] for name in available_solvers()}


def install_hint(solver: str) -> str | None:
    """The command that installs an optional solver.

    None for a solver that is built in, and for one that does not exist for
    this kind of machine.
    """
    if solver not in _EXTRAS or not _supported(solver):
        return None
    return f'pip install "polecraft[{_EXTRAS[solver]}]"'


def faster_solver_hint() -> str | None:
    """The command that would install a faster solver than there is.

    None if the fastest is already here, cannot be had on this machine, or is
    installed but will not load. Once installed it is used when named.
    """
    for name in _EXTRAS:
        if not _usable(name) and not _load_failure(name):
            return install_hint(name)
    return None


def solver_name(solver: str | None) -> str:
    """The name of the solver to use: the one given, or the default.

    A solver whose package is not installed is not an error: a
    SolverUnavailableWarning says so, with the command that installs it, and
    the default solver is used. Raises ValueError for a name that is no
    solver at all.
    """
    if solver is None:
        return DEFAULT_SOLVER
    if not isinstance(solver, str) or solver not in _SOLVERS:
        missing = [name for name in _SOLVERS if not _usable(name)]
        note = f"; not installed: {', '.join(missing)}" if missing else ""
        raise ValueError(
            f"unknown solver '{solver}'; the solvers here are: "
            f"{', '.join(available_solvers())}{note}"
        )
    if not _usable(solver):
        instead = f"so '{DEFAULT_SOLVER}' is used instead"
        failure = _load_failure(solver)
        if not _supported(solver):
            reason = f"does not exist for this kind of machine, {instead}"
        elif failure:
            reason = f"is installed but could not be loaded ({failure}), {instead}"
        else:
            reason = f"is not installed, {instead}; to install it: {install_hint(solver)}"
        warnings.warn(f"solver '{solver}' {reason}", SolverUnavailableWarning, stacklevel=3)
        return DEFAULT_SOLVER
    return solver


def solve_sparse(
    matrix: sparse.spmatrix | ArrayLike,
    right: ArrayLike,
    solver: str | None = None,
    device: str | None = None,
) -> NDArray[np.float64]:
    """Solve ``matrix @ x = right`` for a sparse, square matrix.

    ``solver`` is one of ``known_solvers()``; None means the default,
    SuperLU. If the one named is not installed, a warning says so and the
    default is used. The inputs are not changed.

    ``device`` is as for ``device_for``: the processor unless "gpu" is
    named, here or in POLECRAFT_DEVICE. The GPU solves by conjugate
    gradients, to about 1e-9 of the processor's answer, and is slower for
    one system; a matrix it cannot solve goes to ``solver``.

    The answer is checked: it must balance the equations. Raises ValueError
    if it does not, or if the solver cannot factor the matrix, which is what
    a singular matrix normally leads to. A singular system whose right-hand
    side happens to allow a solution can still return one of its many
    solutions; the field solver rules that case out before it gets here.
    """
    name = solver_name(solver)
    matrix, right = _checked_system(matrix, right)
    if matrix.shape[0] == 0:
        return np.zeros(0)
    if device_for(device) == "gpu":
        x, solved = _gpu_solve_batch([matrix.tocsr()], right[None, :], None)
        if solved[0]:
            return x[0]
        # Not a matrix conjugate gradients can solve: the processor does it.
    return _cpu_solve(name, matrix, right)


def _checked_system(
    matrix: sparse.spmatrix | ArrayLike, right: ArrayLike
) -> tuple[sparse.csc_matrix, NDArray[np.float64]]:
    """A system as the solvers take it; raises ValueError for one that cannot be solved."""
    if np.iscomplexobj(matrix.data if sparse.issparse(matrix) else matrix) or np.iscomplexobj(
        right
    ):
        raise ValueError("the matrix and the right-hand side must be real numbers")
    matrix = sparse.csc_matrix(matrix, dtype=float)
    size = matrix.shape[0]
    if matrix.shape != (size, size):
        raise ValueError(f"the matrix must be square, not {matrix.shape}")
    right = np.asarray(right, dtype=float)
    if right.shape != (size,):
        raise ValueError(
            f"the right-hand side must have one value per row ({size}), not {right.shape}"
        )
    if not (np.all(np.isfinite(matrix.data)) and np.all(np.isfinite(right))):
        raise ValueError("the matrix and the right-hand side must be finite numbers")
    return matrix, right


def _cpu_solve(
    name: str, matrix: sparse.csc_matrix, right: NDArray[np.float64]
) -> NDArray[np.float64]:
    try:
        x = _SOLVERS[name][0](matrix, right)
    except RuntimeError:  # SuperLU: "Factor is exactly singular"
        raise ValueError(SINGULAR) from None
    unbalanced = np.abs(matrix @ x - right).max()
    if not np.all(np.isfinite(x)) or unbalanced > WORST_RESIDUAL * np.abs(right).max():
        raise ValueError(SINGULAR)
    return x


# The graphics processor (GPU).

DEVICES = ("auto", "cpu", "gpu")
# Environment variable that names the device when the caller does not.
DEVICE_VARIABLE = "POLECRAFT_DEVICE"
GPU_EXTRA = "gpu"

# Conjugate gradients on the GPU stop when the equations balance to this
# fraction of the right-hand side (2-norms). The potential is then good to
# about 1e-11 of its size on motor models.
GPU_TOLERANCE = 1e-12
# The residual is looked at every so many iterations: each look waits for
# the GPU, which costs more than an iteration.
GPU_CHECK_EVERY = 25
# Iterations allowed, as a multiple of the number of unknowns; exact
# arithmetic needs at most one per unknown.
GPU_MOST_ITERATIONS = 10
# A batch smaller than this many unknowns in all is not worth a timing
# test: the processor does it.
GPU_LEAST_WORK = 20_000
# How many systems of a batch the processor solves in a timing test.
TRIAL_SYSTEMS = 2
# Share of the GPU's free memory one block of systems may take.
GPU_MEMORY_SHARE = 0.5

_clock = time.perf_counter


class DeviceUnavailableWarning(UserWarning):
    """The GPU was asked for and there is none that can be used; the processor was used."""


@dataclasses.dataclass(frozen=True)
class GpuStatus:
    """Whether there is a GPU that can be used, and if not, why."""

    available: bool
    name: str | None = None  # the card's name
    memory: int | None = None  # its memory, bytes
    reason: str | None = None  # why it cannot be used


@dataclasses.dataclass(frozen=True)
class DeviceChoice:
    """The outcome of a timing test between the processor and the GPU."""

    device: str  # the faster one: "cpu" or "gpu"
    size: int  # unknowns per system in the test
    batch: int  # systems in the batch
    cpu_seconds: float  # for the whole batch, from the systems tried
    gpu_seconds: float  # for the whole batch, as measured
    started: bool = False  # whether the GPU was given a start
    solver: str = "superlu"  # the processor's solver


_GPU_STATUS: GpuStatus | None = None
_CHOICES: dict[tuple[int, int, bool, str], DeviceChoice] = {}


def _detect_gpu() -> GpuStatus:
    try:
        with warnings.catch_warnings():
            # cupy warns when no CUDA toolkit is installed system-wide, which
            # the gpu extra does not need: its libraries come as packages.
            warnings.simplefilter("ignore")
            import cupy
            import cupyx.scipy.sparse as gpu_sparse
    except ModuleNotFoundError:
        return GpuStatus(False, reason="the cupy package is not installed")
    except Exception as error:  # installed for another CUDA version, or a library is missing
        return GpuStatus(False, reason=f"cupy is installed but could not be loaded ({error})")
    try:
        if cupy.cuda.runtime.getDeviceCount() < 1:
            return GpuStatus(False, reason="no NVIDIA GPU was found")
        device = cupy.cuda.Device(0)
        memory = int(device.mem_info[1])
        # A small sparse product: shows that the driver and the CUDA libraries work.
        product = gpu_sparse.identity(3, dtype=float, format="csr") @ cupy.ones(3)
        if float(product.sum()) != 3.0:
            return GpuStatus(False, reason="the GPU gave a wrong answer to a small sum")
        name = _gpu_name(cupy, device.id)
    except Exception as error:  # no driver, no card, or a CUDA library that will not load
        return GpuStatus(False, reason=f"the GPU could not be used ({type(error).__name__}: {error})")
    _LOADED["gpu"] = cupy
    return GpuStatus(True, name=name, memory=memory)


def _gpu_name(cupy: object, number: int) -> str:
    try:
        name = cupy.cuda.runtime.getDeviceProperties(number)["name"]
        return name.decode() if isinstance(name, bytes) else str(name)
    except Exception:  # a cupy that does not tell
        return f"CUDA device {number}"


def gpu_status(refresh: bool = False) -> GpuStatus:
    """Whether a GPU can be used here, found out once in a process.

    Looking loads the cupy package and starts the GPU, which takes about a
    second, so it is done when a GPU is first asked about and not before.
    """
    global _GPU_STATUS
    if _GPU_STATUS is None or refresh:
        _GPU_STATUS = _detect_gpu()
    return _GPU_STATUS


def gpu_install_hint() -> str:
    """The command that installs GPU support (NVIDIA cards, Windows and Linux)."""
    return f'pip install "polecraft[{GPU_EXTRA}]"'


def device_request(device: str | None) -> str:
    """What was asked for: "auto", "cpu" or "gpu".

    None means the environment variable POLECRAFT_DEVICE, and "auto" if that
    is not set. Raises ValueError for any other name.
    """
    asked = device
    if device is None:
        device = os.environ.get(DEVICE_VARIABLE, "").strip().lower() or "auto"
    if not isinstance(device, str) or device not in DEVICES:
        where = f" (from the environment variable {DEVICE_VARIABLE})" if asked is None else ""
        raise ValueError(f"unknown device '{device}'{where}; the devices are: {', '.join(DEVICES)}")
    return device


def device_for(device: str | None = None) -> str:
    """The device one linear system is solved on: "cpu" or "gpu".

    "auto" gives the processor: one system is quicker there at every size
    measured (docs/benchmarks.md). The GPU is used when named, and if there
    is none a DeviceUnavailableWarning says why and the processor is used.
    """
    device = device_request(device)
    if device != "gpu":
        return "cpu"
    return "gpu" if _gpu_or_warning() else "cpu"


def _gpu_or_warning(stacklevel: int = 4) -> bool:
    status = gpu_status()
    if not status.available:
        warnings.warn(
            f"the GPU was asked for but cannot be used: {status.reason}; the processor is used "
            f"instead. GPU support is installed with: {gpu_install_hint()}",
            DeviceUnavailableWarning,
            stacklevel=stacklevel,
        )
    return status.available


def device_choices() -> list[DeviceChoice]:
    """The timing tests made so far in this process."""
    return list(_CHOICES.values())


def forget_device_choices() -> None:
    """Drop the timing tests made so far, so that the next batch is tested again."""
    _CHOICES.clear()


def _bucket(size: int, batch: int, started: bool, solver: str) -> tuple[int, int, bool, str]:
    """Sizes within a factor of about 1.4 share one timing test.

    A start shortens the GPU's work and the solver sets the processor's,
    so each has its own test.
    """
    return (
        round(2 * math.log2(max(size, 1))),
        round(2 * math.log2(max(batch, 1))),
        started,
        solver,
    )


def solve_batch(
    matrices: Sequence[sparse.spmatrix],
    rights: ArrayLike,
    solver: str | None = None,
    device: str | None = None,
    start: ArrayLike | None = None,
) -> NDArray[np.float64]:
    """Solve many sparse systems of one size, ``matrices[k] @ x[k] = rights[k]``.

    ``rights`` and the result are (batch, size) arrays. This is the job a
    GPU can be quicker at: it solves all the systems together by conjugate
    gradients, which needs symmetric positive definite matrices, as those
    of a field problem are. The processor solves them one after another
    with ``solver``, as ``solve_sparse`` does. The two agree to about 1e-9
    of the size of the answer.

    ``device`` is "cpu", "gpu" or "auto"; None means the environment
    variable POLECRAFT_DEVICE, and "auto" if that is not set. "auto" uses
    the processor if there is no GPU or the batch is small. Otherwise the
    first batch of each size is a timing test: the processor solves the
    first two systems, the GPU solves all of them, and the faster one does
    the batches of about that size from then on (``device_choices`` lists
    the outcomes). Batches with and without ``start``, and with different
    solvers, are tested apart. If "gpu" is named and there is none, a
    DeviceUnavailableWarning says why and the processor is used. A system
    the GPU cannot solve (not positive definite, or not converged) is
    solved on the processor, so the result does not depend on the device
    beyond the tolerance.

    ``start`` is a guess at the answer, (batch, size), which shortens the
    GPU's work; the processor does not use it.

    Raises ValueError as ``solve_sparse`` does, naming the system.
    """
    name = solver_name(solver)
    asked = device_request(device)
    rights = np.asarray(rights)
    if rights.ndim != 2 or len(rights) != len(matrices):
        raise ValueError(
            f"rights must have one row per matrix ({len(matrices)}), not shape {rights.shape}"
        )
    systems = []
    for number, (matrix, right) in enumerate(zip(matrices, rights)):
        try:
            systems.append(_checked_system(matrix, right))
        except ValueError as error:
            raise ValueError(f"system {number}: {error}") from None
    # Complex values were refused above; the GPU writes into arrays of this type.
    rights = rights.astype(float)
    batch = len(systems)
    size = rights.shape[1]
    result = np.zeros((batch, size))
    if batch == 0 or size == 0:
        return result
    if start is not None:
        start = np.asarray(start, dtype=float)
        if start.shape != result.shape or not np.all(np.isfinite(start)):
            raise ValueError(f"start must be finite numbers of shape {result.shape}")

    def on_cpu(numbers: Sequence[int]) -> None:
        for number in numbers:
            try:
                result[number] = _cpu_solve(name, *systems[number])
            except ValueError as error:
                raise ValueError(f"system {number}: {error}") from None

    def on_gpu() -> None:
        found, solved = _gpu_solve_batch([matrix.tocsr() for matrix, _ in systems], rights, start)
        result[solved] = found[solved]
        on_cpu(np.flatnonzero(~solved))

    everything = range(batch)
    if asked == "cpu":
        on_cpu(everything)
    elif asked == "gpu":
        on_gpu() if _gpu_or_warning(stacklevel=3) else on_cpu(everything)
    elif size * batch < GPU_LEAST_WORK or not gpu_status().available:
        on_cpu(everything)
    else:
        key = _bucket(size, batch, start is not None, name)
        if key not in _CHOICES:
            # The timing test. Its answers are used: nothing is solved twice
            # except the systems the processor tried.
            _gpu_ready()
            tried = min(TRIAL_SYSTEMS, batch)
            began = _clock()
            on_gpu()
            gpu_seconds = _clock() - began
            began = _clock()
            on_cpu(range(tried))
            cpu_seconds = (_clock() - began) * batch / tried
            _CHOICES[key] = DeviceChoice(
                "gpu" if gpu_seconds < cpu_seconds else "cpu",
                size,
                batch,
                cpu_seconds,
                gpu_seconds,
                start is not None,
                name,
            )
        elif _CHOICES[key].device == "gpu":
            on_gpu()
        else:
            on_cpu(everything)
    return result


def chosen_device(
    size: int, batch: int, started: bool = False, solver: str | None = None
) -> str | None:
    """The device "auto" uses for batches of about this size; None before the timing test.

    ``started`` says whether the batches come with a start, and ``solver``
    names the processor's solver (None for the default), as the timing test
    is kept apart for each.
    """
    choice = _CHOICES.get(_bucket(size, batch, started, solver_name(solver)))
    return choice.device if choice else None


def _gpu_ready() -> None:
    """Run a small batch, so that a timing test does not count the GPU's first-use set-up."""
    if "gpu" not in _READY:
        small = sparse.identity(4, format="csr") * 2.0
        _gpu_solve_batch([small, small], np.ones((2, 4)), None)
        _READY.add("gpu")


def _gpu_solve_batch(
    matrices: Sequence[sparse.csr_matrix],
    rights: NDArray[np.float64],
    start: NDArray[np.float64] | None,
) -> tuple[NDArray[np.float64], NDArray[np.bool_]]:
    """Solve systems together on the GPU; the answers and which of them are good.

    Blocks of as many systems as the GPU's memory takes at once.
    """
    cupy = _LOADED["gpu"]
    batch, size = rights.shape
    entries = max(matrix.nnz for matrix in matrices)
    # Per system: the matrix (value and column of each entry) and six vectors.
    needed = 12 * entries + 8 * 7 * size
    free = cupy.cuda.Device().mem_info[0]
    most = max(int(GPU_MEMORY_SHARE * free // needed), 1)
    most = min(most, (2**31 - 1) // size)  # row numbers are 32-bit
    result = np.zeros((batch, size))
    solved = np.zeros(batch, dtype=bool)
    for first in range(0, batch, most):
        block = slice(first, first + most)
        result[block], solved[block] = _gpu_conjugate_gradients(
            cupy, matrices[block], rights[block], None if start is None else start[block]
        )
    return result, solved


def _gpu_conjugate_gradients(
    cupy: object,
    matrices: Sequence[sparse.csr_matrix],
    rights: NDArray[np.float64],
    start: NDArray[np.float64] | None,
) -> tuple[NDArray[np.float64], NDArray[np.bool_]]:
    """Conjugate gradients on a block of systems at once, each scaled by its diagonal.

    The systems are put one after another in one large matrix, so one sparse
    product serves them all; the step lengths are worked out per system.
    """
    from cupyx.scipy.sparse import csr_matrix as gpu_matrix

    batch, size = rights.shape
    diagonal = np.stack([matrix.diagonal() for matrix in matrices])
    # A positive definite matrix has a positive diagonal; others go to the processor.
    possible = np.all(diagonal > 0.0, axis=1)
    diagonal[~possible] = 1.0
    counts = np.concatenate([[0], np.cumsum([matrix.nnz for matrix in matrices])])
    indptr = np.concatenate(
        [matrix.indptr[:-1] + counts[k] for k, matrix in enumerate(matrices)] + [counts[-1:]]
    )
    indices = np.concatenate([matrix.indices + k * size for k, matrix in enumerate(matrices)])
    data = np.concatenate([matrix.data for matrix in matrices])
    whole = gpu_matrix(
        (cupy.asarray(data), cupy.asarray(indices.astype(np.int32)), cupy.asarray(indptr.astype(np.int32))),
        shape=(batch * size, batch * size),
    )

    def product(vectors):
        return (whole @ vectors.ravel()).reshape(batch, size)

    def dot(one, other):
        return (one * other).sum(axis=1)

    b = cupy.asarray(rights)
    scale = 1.0 / cupy.asarray(diagonal)
    target = GPU_TOLERANCE * cupy.sqrt(dot(b, b))
    x = cupy.zeros_like(b) if start is None else cupy.asarray(start)
    r = b - product(x) if start is not None else b.copy()
    z = scale * r
    p = z.copy()
    rz = dot(r, z)
    active = cupy.asarray(possible)
    broken = cupy.zeros(batch, dtype=bool)
    for iteration in range(GPU_MOST_ITERATIONS * size + GPU_CHECK_EVERY):
        if iteration % GPU_CHECK_EVERY == 0:
            active &= cupy.sqrt(dot(r, r)) > target
            if not bool(active.any()):  # waits for the GPU
                break
        ap = product(p)
        curvature = dot(p, ap)
        uphill = curvature > 0.0
        # Not positive along a direction that is not zero: the matrix is
        # not positive definite.
        broken |= active & ~uphill & (rz > 0.0)
        active &= ~broken
        moving = active & uphill
        alpha = cupy.where(moving, rz / cupy.where(moving, curvature, 1.0), 0.0)
        x += alpha[:, None] * p
        r -= alpha[:, None] * ap
        z = scale * r
        new = dot(r, z)
        beta = cupy.where(active, new / cupy.where(rz > 0.0, rz, 1.0), 0.0)
        p = z + beta[:, None] * p
        rz = new
    # The residual carried along drifts from the true one; the true one decides.
    left = b - product(x)
    good = (cupy.sqrt(dot(left, left)) <= 10.0 * target) & ~broken & cupy.asarray(possible)
    good &= cupy.isfinite(x).all(axis=1)
    return cupy.asnumpy(x), cupy.asnumpy(good)


class Assembler:
    """Adds the 3 by 3 matrices of the triangles into one sparse matrix.

    Which entries the matrix has depends on the mesh only, so that is worked
    out once here. Each call to ``assemble`` then only adds up values, which
    is what the iteration for saturating steel does again and again. Every
    node pair that shares a triangle gets an entry, zero or not.
    """

    def __init__(self, triangles: ArrayLike, count: int) -> None:
        """``triangles`` is (m, 3) node numbers; ``count`` the number of nodes."""
        triangles = np.asarray(triangles)
        if triangles.size == 0:
            triangles = np.zeros((0, 3), dtype=np.intp)
        if not np.issubdtype(triangles.dtype, np.integer):
            raise ValueError("triangles must hold node numbers as whole numbers")
        if triangles.ndim != 2 or triangles.shape[1] != 3:
            raise ValueError(
                f"triangles must be an (m, 3) array of node numbers, not {triangles.shape}"
            )
        if triangles.size and (triangles.min() < 0 or triangles.max() >= count):
            bad = triangles[(triangles < 0) | (triangles >= count)][0]
            raise ValueError(f"a triangle names node {bad}, but there are nodes 0 to {count - 1}")
        self.count = count
        self.triangles = len(triangles)
        rows = np.repeat(triangles, 3, axis=1).ravel()  # node i of each of the 9 entries
        columns = np.tile(triangles, (1, 3)).ravel()  # node j
        # Entries in row order, then column order, each node pair once.
        pairs, self._place = np.unique(rows.astype(np.int64) * count + columns, return_inverse=True)
        self._indices = (pairs % count).astype(np.int32)
        self._indptr = np.searchsorted(pairs // count, np.arange(count + 1)).astype(np.int32)

    def assemble(self, local: NDArray[np.float64]) -> sparse.csr_matrix:
        """The matrix for element matrices ``local``, shape (m, 3, 3)."""
        local = np.asarray(local, dtype=float)
        if local.shape != (self.triangles, 3, 3):
            raise ValueError(
                f"there must be one 3 by 3 matrix per triangle ({self.triangles}), "
                f"not shape {local.shape}"
            )
        data = np.bincount(self._place, weights=local.ravel(), minlength=len(self._indices))
        # Each matrix gets its own copy of the pattern, so that changing one
        # in place cannot spoil the next.
        return sparse.csr_matrix(
            (data, self._indices.copy(), self._indptr.copy()), shape=(self.count, self.count)
        )
