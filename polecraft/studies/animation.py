"""An animation of the field as the rotor turns, written as a GIF or an MP4.

The field is solved at a series of rotor angles with the phase currents
following the rotor (``solve_angles``), and each is drawn as ``draw_field``
draws a still picture: flux density as colour, field lines, and the region
outlines with the rotor's turned to its angle. Every frame has the same
colour scale, the top of the field over all frames, and the same view, so
the frames can be compared by eye.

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
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, Mapping

import numpy as np
from numpy.typing import NDArray

from polecraft.core.motion import RotorRun, band_steps, solve_angles
from polecraft.core.problem import build_problem
from polecraft.plot import draw_field
from polecraft.studies._parallel import process_pool, worker_count
from polecraft.timing import Timings

if TYPE_CHECKING:
    from polecraft.core.geometry import Geometry
    from polecraft.core.materials import Material
    from polecraft.core.mesh import Mesh
    from polecraft.machines.base import Machine

__all__ = ["Animation", "animate", "check_animation", "find_ffmpeg", "ANIMATION_TYPES"]

ANIMATION_TYPES = (".gif", ".mp4")
# Room left round the parts, as a share of the view's size.
VIEW_MARGIN = 0.03


@dataclass(frozen=True, eq=False)
class Animation:
    """An animation written to a file, and what it shows."""

    path: Path  # the file written
    angles: NDArray[np.float64]  # rotor angle of each frame, mechanical radians
    titles: tuple[str, ...]  # the title of each frame
    peaks: tuple[float, ...]  # largest flux density in each frame, T
    largest: float  # top of the colour scale in every frame, T
    extent: tuple[float, float, float, float]  # view of every frame: left, right, bottom, top, mm
    dpi: float  # pixels per inch of the 10 by 8 inch frames
    fps: float  # frames a second
    run: RotorRun  # the solves
    timings: Timings  # solving and drawing

    @property
    def frames(self) -> int:
        """Number of frames."""
        return len(self.angles)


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
) -> Path:
    """Check the options of ``animate`` that need no solve. Returns the path.

    Raises ValueError for a bad option, a path that is not a ``.gif`` or
    ``.mp4`` in a folder that exists, or an MP4 without ffmpeg.
    """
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


def _frame(problem: Any, solution: Any, options: dict, dpi: float) -> bytes:
    """One frame as PNG bytes; run here or in a worker process."""
    figure = draw_field(problem, solution, **options)
    buffer = io.BytesIO()
    figure.savefig(buffer, format="png", dpi=dpi)
    return buffer.getvalue()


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

    Raises ValueError for a bad option or path, before any solve.
    """
    path = check_animation(path, frames, start, span, fps, workers)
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
    # The turn of each frame's rotor nodes, as rotate made the mesh.
    turns = [band_steps(mesh, float(angle))[1] for angle in angles]
    jobs = [
        (
            step.problem, step.solution,
            dict(title=name, lines=lines, largest=largest, outlines=outlines, rotor_turn=turn, extent=extent),
        )
        for step, name, turn in zip(run.steps, titles, turns)
    ]
    with timings.stage("draw frames"):
        if workers == 1 or frames == 1:
            pictures = [_frame(problem, solution, options, dpi) for problem, solution, options in jobs]
        else:
            with process_pool(min(workers, frames)) as pool:
                futures = [pool.submit(_frame, *job, dpi) for job in jobs]
                pictures = [future.result() for future in futures]
    with timings.stage("write file"):
        if path.suffix.lower() == ".gif":
            _write_gif(path, pictures, fps)
        else:
            _write_mp4(path, pictures, fps)
    return Animation(
        path=path, angles=angles, titles=titles, peaks=peaks, largest=largest, extent=extent,
        dpi=dpi, fps=fps, run=run, timings=timings,
    )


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
    images = [
        Image.open(io.BytesIO(picture)).convert("RGB").quantize(256, dither=Image.Dither.NONE)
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
