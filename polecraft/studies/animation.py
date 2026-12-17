"""An animation of the field as the rotor turns, written as a GIF or an MP4.

The field is solved at a series of rotor angles with the phase currents
following the rotor (``solve_angles``), and each is drawn as ``draw_field``
draws a still picture: flux density as colour, field lines, and the region
outlines with the rotor's turned to its angle. Every frame has the same
colour scale, the top of the field over all frames, and the same view, so
the frames can be compared by eye.

With ``waveforms``, a strip under each frame shows the three phase
back-EMFs and the torque against rotor angle, with a marker at the frame's
angle. The curves come from the back-EMF and loaded-torque studies over one
electrical cycle, repeated over the frames' span (both repeat each cycle);
with no current the torque is the cogging torque of the back-EMF's no-load
solves. The marker's torque is the frame's own solve, its EMF read off the
curve. The curves are sampled at whole node spacings of the air-gap band,
where the band's mesh noise is least.

``animate_sweep`` holds the rotor still and steps the current or its
advance instead: a current ramp shows the steel saturating, an advance
sweep the magnets' field being weakened. Its strip shows the torque at
that rotor angle and the flux linked by each phase against the value
swept, from the frames' own solves.

A GIF is made with Pillow, which Matplotlib already needs. An MP4 needs the
ffmpeg program on the path; it is not installed with Pole-Craft's packages.
Drawing is the slow part on most machines, and ``workers`` draws the
frames in that many processes at once. The GPU is not used: a single solve
of a slice is faster on the processor, and drawing is processor work.
"""

from __future__ import annotations

import io
import math
import shutil
import subprocess
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, Mapping

import numpy as np
from numpy.typing import NDArray

from polecraft.core.motion import RotorRun, band_steps, rotate, solve_angles, step_angle
from polecraft.core.post import flux_linkage, torque
from polecraft.core.problem import build_problem
from polecraft.core.solver import solve
from polecraft.plot import draw_field
from polecraft.studies._parallel import process_pool, worker_count
from polecraft.studies.back_emf import BackEmf, back_emf
from polecraft.studies.cogging import FEW_SPACINGS, CoarseMeshWarning, cogging_period
from polecraft.studies.loaded_torque import LoadedTorque, loaded_torque
from polecraft.timing import Timings

if TYPE_CHECKING:
    from polecraft.core.geometry import Geometry
    from polecraft.core.materials import Material
    from polecraft.core.mesh import Mesh
    from polecraft.machines.base import Machine

__all__ = [
    "Animation", "SweepAnimation", "Waveforms", "animate", "animate_sweep", "check_animation",
    "find_ffmpeg", "waveform_points", "ANIMATION_TYPES", "WAVEFORM_POINTS",
]

ANIMATION_TYPES = (".gif", ".mp4")
# Room left round the parts, as a share of the view's size.
VIEW_MARGIN = 0.03
# Most samples a cycle for the waveform curves: enough to draw a 12th
# harmonic of the torque, at two solves a sample.
WAVEFORM_POINTS = 144
# Used when a cycle is not a whole number of band spacings (it always is
# for a mesh made by build_mesh): the studies' own default.
FALLBACK_POINTS = 48
STRIP_HEIGHT = 3.2  # inches, under the 10 by 8 inch field
PHASE_COLOURS = ("tab:blue", "tab:orange", "tab:green")


@dataclass(frozen=True, eq=False)
class Waveforms:
    """The curves of the waveform strip, and their values at each frame."""

    speed: float  # mechanical rad/s the back-EMF is for
    current: float  # peak phase current, A
    points: int  # samples in each electrical cycle
    angles: NDArray[np.float64]  # rotor angle along the strip, mechanical radians
    emf: dict[str, NDArray[np.float64]]  # V, each phase's back-EMF along the strip
    torque: NDArray[np.float64]  # N m, whole machine, along the strip
    frame_emf: dict[str, NDArray[np.float64]]  # V, each phase at each frame's angle
    frame_torque: NDArray[np.float64]  # N m, from each frame's own solve
    back_emf: BackEmf  # the no-load study over one cycle
    loaded: LoadedTorque | None  # the loaded study over one cycle; None with no current


@dataclass(frozen=True, eq=False)
class Animation:
    """An animation written to a file, and what it shows."""

    path: Path  # the file written
    angles: NDArray[np.float64]  # rotor angle of each frame, mechanical radians
    titles: tuple[str, ...]  # the title of each frame
    peaks: tuple[float, ...]  # largest flux density in each frame, T
    largest: float  # top of the colour scale in every frame, T
    extent: tuple[float, float, float, float]  # view of every frame: left, right, bottom, top, mm
    dpi: float  # pixels per inch of the 10 by 8 inch field (the strip adds 3.2 inches below)
    fps: float  # frames a second
    run: RotorRun  # the solves
    timings: Timings  # solving and drawing
    waveforms: Waveforms | None = None  # the strip, if drawn

    @property
    def frames(self) -> int:
        """Number of frames."""
        return len(self.angles)


def waveform_points(spacings: float) -> int:
    """Samples a cycle for the waveform curves, given the band's node spacings in a cycle.

    The most that divides the spacings, up to ``WAVEFORM_POINTS``, so every
    sample is at a whole number of spacings.
    """
    whole = round(spacings)
    if abs(spacings - whole) > 1e-6 or whole < 1:
        return FALLBACK_POINTS
    return max(n for n in range(1, min(whole, WAVEFORM_POINTS) + 1) if whole % n == 0)


def find_ffmpeg() -> str | None:
    """The ffmpeg program on the path, or None."""
    return shutil.which("ffmpeg")


def check_animation(
    path: str | Path,
    frames: int = 24,
    start: float = 0.0,
    span: float | None = None,
    fps: float = 12.0,
    workers: int = 1,
    waveforms: bool = False,
    speed: float | None = None,
    points: int | None = None,
) -> Path:
    """Check the options of ``animate`` that need no solve. Returns the path.

    Raises ValueError for a bad option, a path that is not a ``.gif`` or
    ``.mp4`` in a folder that exists, or an MP4 without ffmpeg.
    """
    if waveforms:
        if speed is None:
            raise ValueError("waveforms need a speed for the back-EMF, in rad/s")
        if isinstance(speed, bool) or not math.isfinite(speed) or speed == 0.0:
            raise ValueError(f"speed must be a finite number of rad/s other than 0, not {speed}")
        if points is not None and (
            isinstance(points, bool) or not isinstance(points, (int, np.integer)) or points < 4
        ):
            raise ValueError(f"waveform_points must be a whole number of at least 4, not {points!r}")
    elif speed is not None:
        raise ValueError("speed is only used with waveforms")
    if isinstance(frames, bool) or not isinstance(frames, (int, np.integer)) or frames < 1:
        raise ValueError(f"frames must be a whole number of at least 1, not {frames!r}")
    if span is not None and not (math.isfinite(span) and span > 0.0):
        raise ValueError(f"span must be an angle above zero, in radians, not {span}")
    if not math.isfinite(start):
        raise ValueError(f"start must be a finite angle in radians, not {start}")
    if isinstance(fps, bool) or not (math.isfinite(fps) and fps > 0.0):
        raise ValueError(f"fps must be a number of frames a second above zero, not {fps}")
    worker_count(workers)
    path = Path(path)
    if path.is_dir():
        raise ValueError(f"{path} is a folder; give the name of a file")
    if path.suffix.lower() not in ANIMATION_TYPES:
        raise ValueError(f"{path}: an animation must end in .gif or .mp4")
    if not path.parent.is_dir():
        raise ValueError(f"{path}: the folder {path.parent} does not exist")
    if path.suffix.lower() == ".mp4" and find_ffmpeg() is None:
        raise ValueError(
            "an MP4 needs ffmpeg, which was not found on the path; install it "
            "(https://ffmpeg.org) or write a .gif"
        )
    return path


def _frame(problem: Any, solution: Any, options: dict, dpi: float, strip: tuple | None = None) -> bytes:
    """One frame as PNG bytes; run here or in a worker process.

    ``strip`` is (drawing function, its options): a figure drawn under the field.
    """
    figure = draw_field(problem, solution, **options)
    buffer = io.BytesIO()
    figure.savefig(buffer, format="png", dpi=dpi)
    if strip is None:
        return buffer.getvalue()
    from PIL import Image

    draw, details = strip
    below = io.BytesIO()
    draw(**details).savefig(below, format="png", dpi=dpi)
    field = Image.open(buffer).convert("RGB")
    curves = Image.open(below).convert("RGB")
    both = Image.new("RGB", (field.width, field.height + curves.height), "white")
    both.paste(field, (0, 0))
    both.paste(curves, (0, field.height))
    out = io.BytesIO()
    both.save(out, format="png")
    return out.getvalue()


def _draw_strip(
    angles: NDArray[np.float64],
    emf: dict[str, NDArray[np.float64]],
    torque_curve: NDArray[np.float64],
    at: float,
    frame_emf: dict[str, float],
    frame_torque: float,
    rpm: float,
    current: float,
) -> Any:
    """The waveform strip at one frame: back-EMFs and torque, marked at angle ``at``."""
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    figure = Figure(figsize=(10, STRIP_HEIGHT))
    FigureCanvasAgg(figure)
    left, right = figure.subplots(1, 2)
    degrees = np.degrees(angles)
    marker = math.degrees(at)
    for (phase, values), colour in zip(emf.items(), PHASE_COLOURS):
        left.plot(degrees, values, color=colour, linewidth=1.2, label=f"phase {phase}")
        left.plot([marker], [frame_emf[phase]], "o", color=colour, markersize=6)
    left.set_title(f"phase back-EMF at {rpm:g} rpm", fontsize=10)
    left.set_ylabel("V")
    left.legend(loc="upper right", fontsize=8)
    right.plot(degrees, torque_curve, color="black", linewidth=1.2)
    right.plot([marker], [frame_torque], "o", color="tab:red", markersize=6)
    right.set_title(
        f"torque at {current:g} A peak" if current else "cogging torque (no current)", fontsize=10
    )
    right.set_ylabel("N m")
    for axes in (left, right):
        axes.axvline(marker, color="grey", linewidth=0.8)
        axes.set_xlim(degrees[0], degrees[-1])
        axes.set_xlabel("rotor angle (degrees)")
        axes.grid(alpha=0.3)
    figure.tight_layout()
    return figure


def _waveforms(
    machine: Machine,
    mesh: Mesh,
    materials: Mapping[str, Material],
    run: RotorRun,
    angles: NDArray[np.float64],
    span: float,
    current: float,
    advance: float,
    speed: float,
    points: int | None,
    solver: str | None,
) -> Waveforms:
    """Solve the studies over one cycle and lay their curves along the frames' span."""
    pole_pairs = machine.design.poles // 2
    cycle = 2.0 * math.pi / pole_pairs
    if points is None:
        points = waveform_points(cycle / step_angle(mesh))
    no_load = back_emf(machine, mesh, materials, speed, points=points, solver=solver)
    loaded = None
    if current:
        loaded = loaded_torque(machine, mesh, materials, current, advance, points=points, solver=solver)
        torque_cycle = loaded.torque
    else:
        torque_cycle = np.array([torque(step.problem, step.solution) for step in no_load.run.steps])
        design = machine.design
        spacings = cogging_period(design.slots, design.poles) / step_angle(mesh)
        if spacings < FEW_SPACINGS - 1e-9:
            warnings.warn(
                f"the mesh has only {spacings:.3g} node spacings around the air gap in a "
                f"cogging period; with fewer than {FEW_SPACINGS} the cogging torque in the "
                "strip is mostly mesh noise. Use a finer mesh (build_mesh size).",
                CoarseMeshWarning,
                stacklevel=3,
            )

    # The samples of every cycle the span touches, with its two ends.
    first, last = float(angles[0]), float(angles[0]) + span
    spacing = cycle / points
    near = 1e-9 * spacing
    along = np.arange(math.ceil(first / spacing - 1e-9), math.floor(last / spacing + 1e-9) + 1) * spacing
    if along.size == 0 or first < along[0] - near:
        along = np.concatenate([[first], along])
    if last > along[-1] + near:
        along = np.concatenate([along, [last]])

    def laid(values: NDArray[np.float64], at: NDArray[np.float64]) -> NDArray[np.float64]:
        return np.interp(at, no_load.angles, values, period=cycle)

    return Waveforms(
        speed=float(speed),
        current=float(current),
        points=points,
        angles=along,
        emf={phase: laid(values, along) for phase, values in no_load.emf.items()},
        torque=laid(torque_cycle, along),
        frame_emf={phase: laid(values, angles) for phase, values in no_load.emf.items()},
        frame_torque=np.array([torque(step.problem, step.solution) for step in run.steps]),
        back_emf=no_load,
        loaded=loaded,
    )


def animate(
    machine: Machine,
    mesh: Mesh,
    materials: Mapping[str, Material],
    path: str | Path,
    current: float = 0.0,
    advance: float = 0.0,
    frames: int = 24,
    start: float = 0.0,
    span: float | None = None,
    outlines: Geometry | None = None,
    title: str = "",
    lines: int = 25,
    fps: float = 12.0,
    dpi: float = 80.0,
    workers: int = 1,
    solver: str | None = None,
    waveforms: bool = False,
    speed: float | None = None,
    waveform_points: int | None = None,
) -> Animation:
    """Solve the field over a turn of the rotor and write it as an animation.

    ``current`` is the peak phase current in amperes and ``advance`` its
    angle ahead of the back-EMF in electrical radians, as in
    ``build_problem``; the currents follow the rotor. The ``frames`` rotor
    angles start at ``start`` and are spread evenly over ``span``
    (mechanical radians; one electrical cycle if left out), the last a
    step short of the end, so that a cycle played round and round runs on
    smoothly. ``outlines`` is the geometry ``mesh`` was made from, to draw
    the outlines of its regions. ``path`` ends in ``.gif`` or ``.mp4``;
    an MP4 needs ffmpeg. ``workers`` draws the frames in that many
    processes; the file is the same as with one.

    With ``waveforms``, each frame has a strip below it with the phase
    back-EMFs at ``speed`` (mechanical rad/s) and the torque, marked at the
    frame's angle. ``waveform_points`` samples a cycle are solved twice, once
    with no current and once with the current; left out, as many as the
    band has node spacings in a cycle, up to ``WAVEFORM_POINTS``.

    Raises ValueError for a bad option or path, before any solve.
    """
    path = check_animation(
        path, frames, start, span, fps, workers, waveforms, speed, waveform_points
    )
    workers = worker_count(workers)
    if span is None:
        span = 2.0 * math.pi / (machine.design.poles // 2)

    timings = Timings()
    angles = start + span * np.arange(frames) / frames
    run = solve_angles(
        mesh, angles,
        lambda turned: build_problem(machine, turned, materials, current, advance),
        solver=solver,
    )
    for name, seconds in run.timings.stages:
        timings.add(name, seconds)

    peaks = tuple(
        float(np.hypot(*step.solution.flux_density.T).max(initial=0.0)) for step in run.steps
    )
    largest = max(peaks) if max(peaks) > 0.0 else 1.0
    extent = _view([step.problem.nodes for step in run.steps])
    titles = tuple(
        f"{title}, rotor at {math.degrees(angle):.1f} degrees" if title
        else f"rotor at {math.degrees(angle):.1f} degrees"
        for angle in angles
    )
    shown = None
    strips: list[tuple | None] = [None] * frames
    if waveforms:
        assert speed is not None  # checked above
        with timings.stage("waveforms"):
            shown = _waveforms(
                machine, mesh, materials, run, angles, span, current, advance, speed,
                waveform_points, solver,
            )
        strips = [
            (_draw_strip, dict(
                angles=shown.angles, emf=shown.emf, torque_curve=shown.torque, at=float(angle),
                frame_emf={phase: float(values[k]) for phase, values in shown.frame_emf.items()},
                frame_torque=float(shown.frame_torque[k]), rpm=speed * 30.0 / math.pi,
                current=current,
            ))
            for k, angle in enumerate(angles)
        ]
    # The turn of each frame's rotor nodes, as rotate made the mesh.
    turns = [band_steps(mesh, float(angle))[1] for angle in angles]
    jobs = [
        (
            step.problem, step.solution,
            dict(title=name, lines=lines, largest=largest, outlines=outlines, rotor_turn=turn, extent=extent),
            dpi, strip,
        )
        for step, name, turn, strip in zip(run.steps, titles, turns, strips)
    ]
    with timings.stage("draw frames"):
        if workers == 1 or frames == 1:
            pictures = [_frame(*job) for job in jobs]
        else:
            with process_pool(min(workers, frames)) as pool:
                futures = [pool.submit(_frame, *job) for job in jobs]
                pictures = [future.result() for future in futures]
    with timings.stage("write file"):
        if path.suffix.lower() == ".gif":
            _write_gif(path, pictures, fps)
        else:
            _write_mp4(path, pictures, fps)
    return Animation(
        path=path, angles=angles, titles=titles, peaks=peaks, largest=largest, extent=extent,
        dpi=dpi, fps=fps, run=run, timings=timings, waveforms=shown,
    )


@dataclass(frozen=True, eq=False)
class SweepAnimation:
    """An animation of the field at a fixed rotor angle as the current or its advance is stepped."""

    path: Path  # the file written
    varied: str  # "current" or "advance": what the frames step through
    currents: NDArray[np.float64]  # peak phase current of each frame, A
    advances: NDArray[np.float64]  # advance of each frame, electrical radians
    rotor_angle: float  # mechanical radians, the same in every frame
    torque: NDArray[np.float64]  # N m, whole machine, at each frame
    linkage: dict[str, NDArray[np.float64]]  # Wb, each phase at each frame
    titles: tuple[str, ...]  # the title of each frame
    peaks: tuple[float, ...]  # largest flux density in each frame, T
    largest: float  # top of the colour scale in every frame, T
    extent: tuple[float, float, float, float]  # view of every frame: left, right, bottom, top, mm
    dpi: float  # pixels per inch of the 10 by 8 inch field (the strip adds 3.2 inches below)
    fps: float  # frames a second
    timings: Timings  # solving and drawing

    @property
    def frames(self) -> int:
        """Number of frames."""
        return len(self.currents)


def _values(name: str, values: Any) -> NDArray[np.float64]:
    """A number or a list of numbers as a 1D array of finite floats."""
    array = np.atleast_1d(np.asarray(values, dtype=float))
    if array.ndim != 1:
        raise ValueError(f"{name} must be a number or a list of numbers")
    if not np.all(np.isfinite(array)):
        raise ValueError(f"{name} must be finite, not {values!r}")
    return array


def animate_sweep(
    machine: Machine,
    mesh: Mesh,
    materials: Mapping[str, Material],
    path: str | Path,
    currents: Any,
    advances: Any = 0.0,
    rotor_angle: float = 0.0,
    outlines: Geometry | None = None,
    title: str = "",
    lines: int = 25,
    fps: float = 12.0,
    dpi: float = 80.0,
    workers: int = 1,
    solver: str | None = None,
) -> SweepAnimation:
    """Solve the field at one rotor angle for a series of currents or advances, and animate it.

    ``currents`` (peak phase amperes) and ``advances`` (electrical radians
    ahead of the back-EMF, as in ``build_problem``) give one frame each; one
    of them may be a single number, used in every frame. Only one may vary.
    The rotor is held at ``rotor_angle`` (mechanical radians). Each frame has
    the field above a strip with the torque and the flux linked by each phase
    against the value varied, marked at the frame's value; with the current
    varied, the torque per ampere is drawn too. Each solve starts from the one
    before. The other options are as for ``animate``.

    Raises ValueError for a bad option or path, before any solve.
    """
    currents = _values("currents", currents)
    advances = _values("advances", advances)
    if max(len(currents), len(advances)) == 0 or min(len(currents), len(advances)) == 0:
        raise ValueError("a sweep needs at least one current and one advance")
    count = max(len(currents), len(advances))
    if len(currents) not in (1, count) or len(advances) not in (1, count):
        raise ValueError(
            "currents and advances must have the same number of values, or one of them a single value"
        )
    currents = np.broadcast_to(currents, count).copy()
    advances = np.broadcast_to(advances, count).copy()
    vary_current = bool(np.ptp(currents) > 0.0)
    if vary_current and np.ptp(advances) > 0.0:
        raise ValueError("vary the current or the advance, not both")
    if isinstance(rotor_angle, bool) or not math.isfinite(rotor_angle):
        raise ValueError(f"rotor_angle must be a finite angle in radians, not {rotor_angle}")
    path = check_animation(path, count, 0.0, None, fps, workers)
    workers = worker_count(workers)
    varied = "current" if vary_current or np.ptp(advances) == 0.0 else "advance"

    timings = Timings()
    with timings.stage("turn rotor"):
        turned = rotate(mesh, rotor_angle)
    problems, solutions = [], []
    with timings.stage("solve"):
        for current, advance in zip(currents, advances):
            problem = build_problem(machine, turned, materials, float(current), float(advance))
            start = solutions[-1].potential if solutions else None
            problems.append(problem)
            solutions.append(solve(problem, start=start, solver=solver))
    torques = np.array([torque(p, s) for p, s in zip(problems, solutions)])
    linked = [flux_linkage(p, s) for p, s in zip(problems, solutions)]
    linkage = {phase: np.array([values[phase] for values in linked]) for phase in linked[0]}

    peaks = tuple(float(np.hypot(*s.flux_density.T).max(initial=0.0)) for s in solutions)
    largest = max(peaks) if max(peaks) > 0.0 else 1.0
    extent = _view([turned.nodes])
    degrees = math.degrees(rotor_angle)
    titles = tuple(
        (f"{title}, " if title else "")
        + f"{current:g} A peak, advance {math.degrees(advance):g} degrees, rotor at {degrees:.1f} degrees"
        for current, advance in zip(currents, advances)
    )
    along = currents if varied == "current" else np.degrees(advances)
    jobs = [
        (
            problem, solution,
            dict(title=name, lines=lines, largest=largest, outlines=outlines,
                 rotor_turn=turned.rotor_turn, extent=extent),
            dpi,
            (_draw_sweep_strip, dict(
                along=along, varied=varied, torque_values=torques, linkage=linkage, k=k,
                rotor_degrees=degrees,
            )),
        )
        for k, (problem, solution, name) in enumerate(zip(problems, solutions, titles))
    ]
    with timings.stage("draw frames"):
        if workers == 1 or count == 1:
            pictures = [_frame(*job) for job in jobs]
        else:
            with process_pool(min(workers, count)) as pool:
                futures = [pool.submit(_frame, *job) for job in jobs]
                pictures = [future.result() for future in futures]
    with timings.stage("write file"):
        if path.suffix.lower() == ".gif":
            _write_gif(path, pictures, fps)
        else:
            _write_mp4(path, pictures, fps)
    return SweepAnimation(
        path=path, varied=varied, currents=currents, advances=advances, rotor_angle=float(rotor_angle),
        torque=torques, linkage=linkage, titles=titles, peaks=peaks, largest=largest, extent=extent,
        dpi=dpi, fps=fps, timings=timings,
    )


def _draw_sweep_strip(
    along: NDArray[np.float64],
    varied: str,
    torque_values: NDArray[np.float64],
    linkage: dict[str, NDArray[np.float64]],
    k: int,
    rotor_degrees: float,
) -> Any:
    """The strip of a sweep at frame k: torque and phase flux linkage against the value swept."""
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    figure = Figure(figsize=(10, STRIP_HEIGHT))
    FigureCanvasAgg(figure)
    left, right = figure.subplots(1, 2)
    label = "peak phase current (A)" if varied == "current" else "current advance (electrical degrees)"
    left.plot(along, torque_values, color="black", linewidth=1.2)
    left.plot([along[k]], [torque_values[k]], "o", color="tab:red", markersize=6)
    left.set_title(f"torque, rotor at {rotor_degrees:.1f} degrees", fontsize=10)
    left.set_ylabel("N m")
    if varied == "current":
        # Torque per ampere, where there is current: it falls as the steel saturates.
        flowing = np.abs(along) > 0.0
        if flowing.any():
            per_ampere = left.twinx()
            per_ampere.plot(
                along[flowing], torque_values[flowing] / along[flowing],
                color="tab:purple", linestyle="--", linewidth=1.2,
            )
            per_ampere.set_ylabel("N m per A (dashed)", color="tab:purple")
    for (phase, values), colour in zip(linkage.items(), PHASE_COLOURS):
        right.plot(along, values * 1e3, color=colour, linewidth=1.2, label=f"phase {phase}")
        right.plot([along[k]], [values[k] * 1e3], "o", color=colour, markersize=6)
    right.set_title("flux linked by each phase", fontsize=10)
    right.set_ylabel("mWb")
    right.legend(loc="best", fontsize=8)
    for axes in (left, right):
        axes.axvline(along[k], color="grey", linewidth=0.8)
        axes.set_xlabel(label)
        axes.grid(alpha=0.3)
    figure.tight_layout()
    return figure


def _view(node_sets: list[NDArray[np.float64]]) -> tuple[float, float, float, float]:
    """A view in millimetres holding every frame's nodes, with a little room round them."""
    every = np.vstack(node_sets) * 1e3
    low, high = every.min(axis=0), every.max(axis=0)
    room = VIEW_MARGIN * float((high - low).max())
    return (
        float(low[0] - room), float(high[0] + room), float(low[1] - room), float(high[1] + room)
    )


def _write_gif(path: Path, pictures: list[bytes], fps: float) -> None:
    from PIL import Image

    # One palette for each frame, made without dithering, so flat colours stay flat.
    # Maximum coverage keeps the few pixels of each curve's colour, which the
    # default (median cut) merges into the field's colours.
    images = [
        Image.open(io.BytesIO(picture)).convert("RGB").quantize(
            256, method=Image.Quantize.MAXCOVERAGE, dither=Image.Dither.NONE
        )
        for picture in pictures
    ]
    images[0].save(
        path, save_all=True, append_images=images[1:], duration=round(1000.0 / fps), loop=0,
    )


def _write_mp4(path: Path, pictures: list[bytes], fps: float) -> None:
    command = [
        find_ffmpeg() or "ffmpeg", "-y", "-loglevel", "error",
        "-f", "image2pipe", "-framerate", f"{fps:g}", "-i", "-",
        # H.264 in the pixel format every player reads, which needs even sizes.
        "-c:v", "libx264", "-pix_fmt", "yuv420p", "-vf", "pad=ceil(iw/2)*2:ceil(ih/2)*2",
        str(path),
    ]
    try:
        subprocess.run(command, input=b"".join(pictures), check=True, capture_output=True)
    except subprocess.CalledProcessError as error:
        detail = (error.stderr or b"").decode(errors="replace").strip() or f"exit code {error.returncode}"
        raise RuntimeError(f"ffmpeg failed: {detail}") from None
