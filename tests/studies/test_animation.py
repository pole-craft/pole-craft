"""Animation of the field as the rotor turns, as a GIF or an MP4."""

import io
import math
import subprocess
from pathlib import Path

import numpy as np
import pytest

from polecraft.core.materials import load_material
from polecraft.core.motion import rotate
from polecraft.core.problem import build_problem
from polecraft.core.solver import solve
from polecraft.plot import draw_field
from polecraft.studies import animation as animation_module
from polecraft.studies.animation import Animation, animate

Image = pytest.importorskip("PIL.Image")

MATERIALS = {
    # Library placeholders: not the design's real grades.
    "M270-35A": load_material("generic_35A_placeholder"),
    "N42SH": load_material("generic_NdFeB_placeholder"),
}
PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"


@pytest.fixture(scope="module")
def motor() -> dict:
    pytest.importorskip("gmsh", reason="meshing needs the optional Gmsh package")
    from polecraft.core.mesh import build_mesh
    from polecraft.design import load_design
    from polecraft.machines import machine_for

    root = Path(__file__).resolve().parents[2]
    machine = machine_for(load_design(root / "designs" / "qdd_outer_12s10p.yaml"))
    geometry = machine.build_geometry()
    return {"machine": machine, "geometry": geometry, "mesh": build_mesh(geometry)}


def run(motor: dict, path: Path, **options) -> Animation:
    options.setdefault("frames", 4)
    return animate(
        motor["machine"], motor["mesh"], MATERIALS, path, outlines=motor["geometry"], **options
    )


@pytest.fixture(scope="module")
def loaded(motor: dict, tmp_path_factory: pytest.TempPathFactory) -> Animation:
    return run(motor, tmp_path_factory.mktemp("gif") / "turning.gif", current=10.0)


def gif_frames(path: Path) -> list[np.ndarray]:
    from PIL import ImageSequence

    with Image.open(path) as image:
        return [np.asarray(frame.convert("RGB"), dtype=float) for frame in ImageSequence.Iterator(image)]


def still(motor: dict, result: Animation, k: int, current: float) -> np.ndarray:
    """The still picture at the angle of frame k, solved afresh and drawn as plot_field draws."""
    turned = rotate(motor["mesh"], float(result.angles[k]))
    problem = build_problem(motor["machine"], turned, MATERIALS, current)
    figure = draw_field(
        problem, solve(problem), title=result.titles[k], largest=result.largest,
        outlines=motor["geometry"], rotor_turn=turned.rotor_turn, extent=result.extent,
    )
    buffer = io.BytesIO()
    figure.savefig(buffer, format="png", dpi=result.dpi)
    return np.asarray(Image.open(buffer).convert("RGB"), dtype=float)


# The file


def test_a_gif_has_one_frame_for_each_angle(loaded: Animation) -> None:
    data = loaded.path.read_bytes()
    assert data.startswith(b"GIF89a")
    assert len(gif_frames(loaded.path)) == loaded.frames == 4
    with Image.open(loaded.path) as image:
        assert image.info.get("loop") == 0  # plays round and round


def test_the_angles_cover_one_electrical_cycle_unless_told(loaded: Animation, motor: dict) -> None:
    cycle = 2 * math.pi / (motor["machine"].design.poles // 2)
    # The last frame stops a step short of the first, so the loop runs on smoothly.
    assert np.allclose(loaded.angles, cycle * np.arange(4) / 4)
    assert loaded.titles[1] == f"rotor at {math.degrees(cycle / 4):.1f} degrees"


def test_start_and_span_set_the_angles(motor: dict, tmp_path: Path) -> None:
    result = run(motor, tmp_path / "a.gif", frames=3, start=math.radians(10), span=math.radians(30))
    assert np.allclose(np.degrees(result.angles), [10.0, 20.0, 30.0])


def test_frame_k_is_the_still_picture_at_that_angle(loaded: Animation, motor: dict) -> None:
    frames = gif_frames(loaded.path)
    pictures = [still(motor, loaded, k, current=10.0) for k in (1, 2)]
    assert frames[1].shape == pictures[0].shape
    near = np.abs(frames[1] - pictures[0]).mean()
    other = np.abs(frames[1] - pictures[1]).mean()
    # The GIF has 256 colours, so a frame is close to its still, not equal.
    assert near < 3.0
    assert near < other / 3


def test_every_frame_has_the_same_colour_scale_and_view(
    motor: dict, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    seen = []
    original = animation_module.draw_field

    def recording(*arguments, **options):
        seen.append((options["largest"], options["extent"]))
        return original(*arguments, **options)

    monkeypatch.setattr(animation_module, "draw_field", recording)
    result = run(motor, tmp_path / "a.gif", current=10.0)
    assert len(seen) == 4
    assert all(entry == (result.largest, result.extent) for entry in seen)
    # The scale is the top of the field over all frames, which differ.
    assert result.largest == max(result.peaks)
    assert len(set(result.peaks)) > 1


def test_the_view_holds_every_frame(loaded: Animation, motor: dict) -> None:
    left, right, bottom, top = loaded.extent
    for angle in loaded.angles:
        nodes = rotate(motor["mesh"], float(angle)).nodes * 1e3
        assert left <= nodes[:, 0].min() and nodes[:, 0].max() <= right
        assert bottom <= nodes[:, 1].min() and nodes[:, 1].max() <= top


def test_frames_drawn_in_worker_processes_are_the_same(loaded: Animation, motor: dict, tmp_path: Path) -> None:
    parallel = run(motor, tmp_path / "a.gif", current=10.0, workers=2)
    assert parallel.path.read_bytes() == loaded.path.read_bytes()


# MP4


def test_an_mp4_without_ffmpeg_is_refused_before_any_work(
    motor: dict, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(animation_module, "find_ffmpeg", lambda: None)
    monkeypatch.setattr(animation_module, "solve_angles", lambda *a, **k: pytest.fail("solved"))
    with pytest.raises(ValueError, match=r"an MP4 needs ffmpeg, which was not found.*\.gif"):
        run(motor, tmp_path / "a.mp4")
    assert list(tmp_path.iterdir()) == []


def test_an_mp4_is_made_by_ffmpeg_from_the_frames(
    motor: dict, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls = []

    def fake_run(command, input, **options):
        calls.append((command, input, options))
        Path(command[-1]).write_bytes(b"made")
        return subprocess.CompletedProcess(command, 0, b"", b"")

    monkeypatch.setattr(animation_module, "find_ffmpeg", lambda: "ffmpeg")
    monkeypatch.setattr(animation_module.subprocess, "run", fake_run)
    result = run(motor, tmp_path / "a.mp4", frames=3, fps=8)
    ((command, piped, options),) = calls
    assert command[0] == "ffmpeg" and command[-1] == str(tmp_path / "a.mp4")
    assert command[command.index("-framerate") + 1] == "8"
    assert piped.count(PNG_SIGNATURE) == 3 == result.frames
    assert options.get("check") is True
    assert result.path.read_bytes() == b"made"


def test_a_failing_ffmpeg_says_why(motor: dict, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    def failing(command, input, **options):
        raise subprocess.CalledProcessError(1, command, b"", b"Unknown encoder 'libx264'")

    monkeypatch.setattr(animation_module, "find_ffmpeg", lambda: "ffmpeg")
    monkeypatch.setattr(animation_module.subprocess, "run", failing)
    with pytest.raises(RuntimeError, match="ffmpeg failed: Unknown encoder 'libx264'"):
        run(motor, tmp_path / "a.mp4", frames=2)


# What is refused


@pytest.mark.parametrize(
    ("options", "message"),
    [
        ({"frames": 0}, "frames must be a whole number of at least 1"),
        ({"frames": 2.5}, "frames must be a whole number of at least 1"),
        ({"span": 0.0}, "span must be an angle above zero"),
        ({"span": math.nan}, "span must be an angle above zero"),
        ({"start": math.inf}, "start must be a finite angle"),
        ({"fps": 0}, "fps must be a number of frames a second above zero"),
        ({"workers": 0}, "workers must be a whole number"),
    ],
)
def test_bad_options_are_refused(motor: dict, tmp_path: Path, options: dict, message: str) -> None:
    with pytest.raises(ValueError, match=message):
        run(motor, tmp_path / "a.gif", **options)


@pytest.mark.parametrize(
    ("name", "message"),
    [("a.png", "must end in .gif or .mp4"), ("nowhere/a.gif", "does not exist")],
)
def test_bad_paths_are_refused(motor: dict, tmp_path: Path, name: str, message: str) -> None:
    with pytest.raises(ValueError, match=message):
        run(motor, tmp_path / name)
