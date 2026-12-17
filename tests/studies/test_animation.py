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
from polecraft.studies.animation import Animation, SweepAnimation, animate, animate_sweep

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


# Waveform strip

STRIP_POINTS = 48  # a third of the band's 144 node spacings a cycle: whole spacings, quick


@pytest.fixture(scope="module")
def strip(motor: dict, tmp_path_factory: pytest.TempPathFactory) -> Animation:
    return run(
        motor, tmp_path_factory.mktemp("strip") / "strip.gif",
        current=10.0, waveforms=True, speed=100.0, waveform_points=STRIP_POINTS,
    )


def at_grid(curve_angles: np.ndarray, curve: np.ndarray, angles: np.ndarray) -> np.ndarray:
    """The curve's values at angles it was sampled at."""
    index = [int(np.argmin(np.abs(curve_angles - angle))) for angle in angles]
    assert np.allclose(curve_angles[index], angles, atol=1e-12)
    return curve[index]


def test_without_waveforms_there_is_no_strip(loaded: Animation) -> None:
    assert loaded.waveforms is None


def test_a_frame_with_waveforms_is_the_still_picture_over_the_strip(strip: Animation, motor: dict) -> None:
    frame = gif_frames(strip.path)[1]
    picture = still(motor, strip, 1, current=10.0)
    height, width = picture.shape[:2]
    assert frame.shape[1] == width and frame.shape[0] > height * 1.2
    assert np.abs(frame[:height] - picture).mean() < 3.0  # 256 colours, as above
    assert frame[height:].std() > 10.0  # the strip is drawn, not left blank


def test_the_strip_keeps_its_colours_in_a_gif(strip: Animation, motor: dict) -> None:
    from matplotlib.colors import to_rgb

    frame = gif_frames(strip.path)[1]
    below = frame[still(motor, strip, 1, current=10.0).shape[0]:].reshape(-1, 3)
    for colour in (*animation_module.PHASE_COLOURS, "tab:red"):
        target = 255 * np.array(to_rgb(colour))
        assert np.abs(below - target).max(axis=1).min() < 15, colour


def test_the_curves_are_the_back_emf_and_torque_studies(strip: Animation, motor: dict) -> None:
    from polecraft.studies.back_emf import back_emf
    from polecraft.studies.loaded_torque import loaded_torque

    shown = strip.waveforms
    emf = back_emf(motor["machine"], motor["mesh"], MATERIALS, 100.0, points=STRIP_POINTS)
    loaded = loaded_torque(motor["machine"], motor["mesh"], MATERIALS, 10.0, points=STRIP_POINTS)
    assert shown.speed == 100.0 and shown.current == 10.0
    for phase, values in emf.emf.items():
        assert np.allclose(at_grid(shown.angles, shown.emf[phase], emf.angles), values, rtol=1e-9, atol=1e-12)
    assert np.allclose(at_grid(shown.angles, shown.torque, loaded.angles), loaded.torque, rtol=1e-9)
    # The four frames fall on every twelfth sample of the cycle.
    for phase, values in emf.emf.items():
        assert np.allclose(shown.frame_emf[phase], values[:: STRIP_POINTS // 4], rtol=1e-9, atol=1e-12)


def test_the_marker_torque_is_the_frames_own_solve(strip: Animation) -> None:
    from polecraft.core.post import torque

    shown = strip.waveforms
    assert np.array_equal(shown.frame_torque, [torque(step.problem, step.solution) for step in strip.run.steps])
    # The same field solved in the study, from another start: the marker sits on the curve.
    on_curve = at_grid(shown.angles, shown.torque, strip.angles)
    assert np.allclose(shown.frame_torque, on_curve, rtol=1e-3)


def test_the_strip_covers_the_span_and_the_emf_goes_with_speed(motor: dict, tmp_path: Path) -> None:
    cycle = 2 * math.pi / (motor["machine"].design.poles // 2)
    options = dict(frames=2, start=math.radians(10), span=2 * cycle, waveforms=True, waveform_points=8)
    slow = run(motor, tmp_path / "slow.gif", speed=100.0, **options).waveforms
    fast = run(motor, tmp_path / "fast.gif", speed=200.0, **options).waveforms
    assert slow.angles[0] == pytest.approx(math.radians(10)) and slow.angles[-1] == pytest.approx(math.radians(10) + 2 * cycle)
    # One cycle repeated: the curve a cycle on is the same.
    later = np.interp(slow.angles[:5] + cycle, slow.angles, slow.emf["A"])
    assert np.allclose(later, slow.emf["A"][:5], atol=1e-9)
    for phase in slow.emf:
        assert np.allclose(fast.emf[phase], 2 * slow.emf[phase])
        assert np.allclose(fast.frame_emf[phase], 2 * slow.frame_emf[phase])


def test_with_no_current_the_torque_is_the_cogging_of_the_no_load_solves(motor: dict, tmp_path: Path) -> None:
    from polecraft.studies.cogging import cogging_period, cogging_torque

    shown = run(
        motor, tmp_path / "a.gif", frames=2, waveforms=True, speed=100.0, waveform_points=STRIP_POINTS
    ).waveforms
    assert shown.current == 0.0
    design = motor["machine"].design
    period = cogging_period(design.slots, design.poles)
    step = shown.angles[1] - shown.angles[0]
    cogging = cogging_torque(motor["machine"], motor["mesh"], MATERIALS, points=round(period / step))
    # The same angles solved from another start: equal to the solver's tolerance.
    assert np.allclose(at_grid(shown.angles, shown.torque, cogging.angles), cogging.torque, rtol=1e-3, atol=1e-6)


def test_frames_with_waveforms_drawn_in_worker_processes_are_the_same(strip: Animation, motor: dict, tmp_path: Path) -> None:
    parallel = run(
        motor, tmp_path / "a.gif", current=10.0, waveforms=True, speed=100.0,
        waveform_points=STRIP_POINTS, workers=2,
    )
    assert parallel.path.read_bytes() == strip.path.read_bytes()


@pytest.mark.parametrize(
    ("spacings", "points"),
    [(144.0, 144), (288.0, 144), (48.0, 48), (150.0, 75), (147.0, 49), (7.0, 7), (100.5, 48)],
)
def test_the_strip_samples_whole_band_spacings_up_to_a_limit(spacings: float, points: int) -> None:
    assert animation_module.waveform_points(spacings) == points


@pytest.mark.parametrize(
    ("options", "message"),
    [
        ({"waveforms": True}, "waveforms need a speed"),
        ({"speed": 100.0}, "speed is only used with waveforms"),
        ({"waveforms": True, "speed": 0.0}, "speed must be a finite number of rad/s other than 0"),
        ({"waveforms": True, "speed": math.nan}, "speed must be a finite number of rad/s other than 0"),
        ({"waveforms": True, "speed": 100.0, "waveform_points": 3}, "waveform_points must be a whole number of at least 4"),
    ],
)
def test_bad_waveform_options_are_refused_before_any_work(
    motor: dict, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, options: dict, message: str
) -> None:
    monkeypatch.setattr(animation_module, "solve_angles", lambda *a, **k: pytest.fail("solved"))
    with pytest.raises(ValueError, match=message):
        run(motor, tmp_path / "a.gif", **options)


def test_a_coarse_band_warns_that_the_cogging_strip_is_mostly_noise(
    motor: dict, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import warnings

    from polecraft.studies.cogging import CoarseMeshWarning

    # The default mesh has 12 band spacings a cogging period; ask for more than that.
    monkeypatch.setattr(animation_module, "FEW_SPACINGS", 20)
    options = dict(frames=1, waveforms=True, speed=100.0, waveform_points=8)
    with pytest.warns(CoarseMeshWarning, match="cogging"):
        run(motor, tmp_path / "a.gif", **options)
    with warnings.catch_warnings():
        warnings.simplefilter("error", CoarseMeshWarning)
        run(motor, tmp_path / "b.gif", current=10.0, **options)  # loaded: not the cogging torque


# Current and advance sweeps at a fixed rotor angle


def sweep(motor: dict, path: Path, **options) -> SweepAnimation:
    return animate_sweep(
        motor["machine"], motor["mesh"], MATERIALS, path, outlines=motor["geometry"], **options
    )


@pytest.fixture(scope="module")
def ramp(motor: dict, tmp_path_factory: pytest.TempPathFactory) -> SweepAnimation:
    return sweep(motor, tmp_path_factory.mktemp("ramp") / "ramp.gif", currents=[0.0, 10.0, 20.0, 40.0])


def fresh(motor: dict, angle: float, current: float, advance: float):
    turned = rotate(motor["mesh"], angle)
    problem = build_problem(motor["machine"], turned, MATERIALS, current, advance)
    return turned, problem, solve(problem)


def test_a_current_ramp_has_a_frame_for_each_current(ramp: SweepAnimation) -> None:
    assert ramp.path.read_bytes().startswith(b"GIF89a")
    assert len(gif_frames(ramp.path)) == ramp.frames == 4
    assert ramp.varied == "current"
    assert np.array_equal(ramp.currents, [0.0, 10.0, 20.0, 40.0]) and np.array_equal(ramp.advances, np.zeros(4))
    assert ramp.titles[2] == "20 A peak, advance 0 degrees, rotor at 0.0 degrees"


def test_the_sweep_values_are_those_of_fresh_solves(ramp: SweepAnimation, motor: dict) -> None:
    from polecraft.core.post import flux_linkage, torque

    for k in (1, 3):
        _, problem, solution = fresh(motor, 0.0, float(ramp.currents[k]), 0.0)
        assert ramp.torque[k] == pytest.approx(torque(problem, solution), rel=1e-6)
        for phase, linked in flux_linkage(problem, solution).items():
            assert ramp.linkage[phase][k] == pytest.approx(linked, rel=1e-6, abs=1e-12)


def test_a_sweep_frame_is_the_still_picture_over_its_strip(ramp: SweepAnimation, motor: dict) -> None:
    turned, problem, solution = fresh(motor, 0.0, 20.0, 0.0)
    figure = draw_field(
        problem, solution, title=ramp.titles[2], largest=ramp.largest, outlines=motor["geometry"],
        rotor_turn=turned.rotor_turn, extent=ramp.extent,
    )
    buffer = io.BytesIO()
    figure.savefig(buffer, format="png", dpi=ramp.dpi)
    picture = np.asarray(Image.open(buffer).convert("RGB"), dtype=float)
    frame = gif_frames(ramp.path)[2]
    height = picture.shape[0]
    assert frame.shape[1] == picture.shape[1] and frame.shape[0] > height * 1.2
    assert np.abs(frame[:height] - picture).mean() < 3.0
    assert frame[height:].std() > 10.0


def test_the_ramp_shows_the_steel_saturating(ramp: SweepAnimation) -> None:
    # Placeholder steel, so a property only: torque per ampere falls as the current rises.
    per_ampere = ramp.torque[1:] / ramp.currents[1:]
    assert np.all(np.diff(per_ampere) < 0)
    assert abs(ramp.torque[0]) < 0.05 * ramp.torque[1]  # no current: only the cogging torque


def test_an_advance_sweep_falls_to_little_torque_at_90_degrees(motor: dict, tmp_path: Path) -> None:
    result = sweep(motor, tmp_path / "a.gif", currents=10.0, advances=np.radians([0.0, 45.0, 90.0]))
    assert result.varied == "advance" and np.array_equal(result.currents, [10.0] * 3)
    assert result.titles[1] == "10 A peak, advance 45 degrees, rotor at 0.0 degrees"
    # A surface-magnet motor makes its torque with current on the q axis; at 90 degrees it is on d.
    assert result.torque[0] > result.torque[1] > abs(result.torque[2])
    assert abs(result.torque[2]) < 0.05 * result.torque[0]


def test_the_rotor_is_held_at_the_angle_given(motor: dict, tmp_path: Path) -> None:
    from polecraft.core.post import torque

    angle = math.radians(6.0)
    result = sweep(motor, tmp_path / "a.gif", currents=[5.0, 15.0], rotor_angle=angle)
    _, problem, solution = fresh(motor, angle, 15.0, 0.0)
    assert result.rotor_angle == angle
    assert result.torque[1] == pytest.approx(torque(problem, solution), rel=1e-6)
    assert result.titles[0].endswith("rotor at 6.0 degrees")


def test_sweep_frames_drawn_in_worker_processes_are_the_same(ramp: SweepAnimation, motor: dict, tmp_path: Path) -> None:
    parallel = sweep(motor, tmp_path / "a.gif", currents=[0.0, 10.0, 20.0, 40.0], workers=2)
    assert parallel.path.read_bytes() == ramp.path.read_bytes()


@pytest.mark.parametrize(
    ("options", "message"),
    [
        ({"currents": [5.0, 10.0], "advances": [0.0, 0.5]}, "vary the current or the advance, not both"),
        ({"currents": [5.0, 10.0], "advances": [0.0, 0.1, 0.2]}, "the same number of values"),
        ({"currents": []}, "at least one"),
        ({"currents": [5.0, math.nan]}, "currents must be finite"),
        ({"currents": 10.0, "advances": [0.0, math.inf]}, "advances must be finite"),
        ({"currents": [5.0], "rotor_angle": math.nan}, "rotor_angle must be a finite angle"),
        ({"currents": [5.0], "fps": 0}, "fps must be a number of frames a second above zero"),
        ({"currents": [5.0], "workers": 0}, "workers must be a whole number"),
    ],
)
def test_bad_sweep_options_are_refused_before_any_work(
    motor: dict, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, options: dict, message: str
) -> None:
    monkeypatch.setattr(animation_module, "solve", lambda *a, **k: pytest.fail("solved"))
    with pytest.raises(ValueError, match=message):
        sweep(motor, tmp_path / "a.gif", **options)
    assert list(tmp_path.iterdir()) == []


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
