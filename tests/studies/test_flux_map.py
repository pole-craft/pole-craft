"""Flux and torque maps over d and q current, interpolated between solved points."""

import math
import os
import pickle
import warnings
from concurrent.futures.process import BrokenProcessPool
from pathlib import Path

import numpy as np
import pytest

from polecraft.core.materials import LossRangeWarning, Magnet, load_material
from polecraft.core.problem import MagnetTemperatureWarning
from polecraft.studies.flux_map import (
    FluxMap,
    current_and_advance,
    flux_map,
    operating_point,
)
from polecraft.studies.loaded_torque import loaded_torque
from polecraft.timing import Timings

MATERIALS = {
    # Placeholders: not the designs' real steel or magnet grade.
    "M270-35A": load_material("generic_35A_placeholder"),
    "N42SH": Magnet(remanence=1.2, relative_permeability=1.05),
}
D_AXIS = [-24.0, -16.0, -8.0, 0.0]
Q_AXIS = [-16.0, -8.0, 0.0, 8.0, 16.0, 24.0]
# Rotor angles at each grid point; the check solves use the same. With 6 the
# torque's 6th harmonic would show in the means and spoil the mirror check.
POINTS = 12


@pytest.fixture(scope="module")
def small() -> dict:
    pytest.importorskip("gmsh", reason="meshing needs the optional Gmsh package")
    from polecraft.core.mesh import build_mesh
    from polecraft.design import load_design
    from polecraft.machines import machine_for

    root = Path(__file__).resolve().parents[2]
    machine = machine_for(load_design(root / "designs" / "qdd_outer_12s10p.yaml"))
    return {"machine": machine, "mesh": build_mesh(machine.build_geometry(), size=1.0)}


@pytest.fixture(scope="module")
def solved(small: dict) -> FluxMap:
    return flux_map(small["machine"], small["mesh"], MATERIALS, D_AXIS, Q_AXIS, points=POINTS)


def direct(small: dict, i_d: float, i_q: float, points: int = POINTS):
    return operating_point(small["machine"], small["mesh"], MATERIALS, i_d, i_q, points)


def linear_map(d_axis, q_axis) -> FluxMap:
    """A map made by hand for a machine with no saturation, where the answer is known."""
    magnet, l_d, l_q, pole_pairs = 0.006, 2.0e-5, 2.4e-5, 5
    i_d, i_q = np.meshgrid(d_axis, q_axis, indexing="ij")
    psi_d, psi_q = magnet + l_d * i_d, l_q * i_q
    return FluxMap(
        d_currents=np.array(d_axis, dtype=float),
        q_currents=np.array(q_axis, dtype=float),
        pole_pairs=pole_pairs,
        points=1,
        d_linkage=psi_d,
        q_linkage=psi_q,
        torque=1.5 * pole_pairs * (psi_d * i_q - psi_q * i_d),
        timings=Timings(),
    )


# d and q currents


@pytest.mark.parametrize(
    "i_d, i_q, size, advance",
    [
        (0.0, 10.0, 10.0, 0.0),
        (-10.0, 0.0, 10.0, 0.5 * math.pi),
        (10.0, 0.0, 10.0, -0.5 * math.pi),
        (0.0, -10.0, 10.0, math.pi),
        (-3.0, 4.0, 5.0, math.atan2(3.0, 4.0)),
        (0.0, 0.0, 0.0, 0.0),
    ],
)
def test_current_and_advance(i_d, i_q, size, advance) -> None:
    found = current_and_advance(i_d, i_q)
    assert found == pytest.approx((size, advance))
    # The inverse, as in the inductance study: i_d = -I sin a, i_q = I cos a.
    assert -found[0] * math.sin(found[1]) == pytest.approx(i_d, abs=1e-12)
    assert found[0] * math.cos(found[1]) == pytest.approx(i_q, abs=1e-12)


# Interpolation, on a map made by hand


def test_linear_machine_is_reproduced_everywhere() -> None:
    known = linear_map([-30.0, -20.0, -10.0, 0.0], [-20.0, -10.0, 0.0, 10.0, 20.0])
    i_d = np.array([-27.3, -14.1, -0.2, -30.0, 0.0])
    i_q = np.array([-19.9, 3.7, 17.5, 20.0, -20.0])
    psi_d, psi_q, torque = known.at(i_d, i_q)
    assert psi_d == pytest.approx(0.006 + 2.0e-5 * i_d, rel=1e-12)
    assert psi_q == pytest.approx(2.4e-5 * i_q, rel=1e-12, abs=1e-15)
    # Torque is a product of two linear parts, which a bicubic spline holds exactly.
    assert torque == pytest.approx(7.5 * (psi_d * i_q - psi_q * i_d), rel=1e-10, abs=1e-12)
    assert np.allclose(known.torque_from_linkage, known.torque, rtol=1e-12, atol=1e-15)


def test_two_points_an_axis_give_straight_lines() -> None:
    known = linear_map([-10.0, 0.0], [0.0, 10.0])
    psi_d, psi_q, _ = known.at(-4.0, 6.0)
    assert float(psi_d) == pytest.approx(0.006 - 8.0e-5)
    assert float(psi_q) == pytest.approx(1.44e-4)


def test_shape_of_the_answer_follows_the_question() -> None:
    known = linear_map([-10.0, -5.0, 0.0], [0.0, 5.0, 10.0])
    psi_d, psi_q, torque = known.at(np.full((2, 3), -2.0), 4.0)
    assert psi_d.shape == psi_q.shape == torque.shape == (2, 3)
    assert np.ndim(known.at(-2.0, 4.0)[0]) == 0


def test_outside_the_map_is_refused() -> None:
    known = linear_map([-10.0, -5.0, 0.0], [0.0, 5.0, 10.0])
    assert known.covers([-10.0, 0.0, 0.1, -5.0], [5.0, 10.0, 5.0, -0.1]).tolist() == [
        True,
        True,
        False,
        False,
    ]
    with pytest.raises(ValueError, match="i_d = 0.1 A, i_q = 5 A is outside the map"):
        known.at([-5.0, 0.1], 5.0)
    # The edges themselves are in, also after rounding.
    known.at(-10.0 - 1e-12, 10.0 + 1e-12)


@pytest.mark.parametrize(
    "d_axis, q_axis, message",
    [
        ([0.0], [0.0, 1.0], "at least two"),
        ([[0.0, 1.0]], [0.0, 1.0], "at least two"),
        ([0.0, math.nan], [0.0, 1.0], "finite"),
        ([0.0, 1.0], [1.0, 0.0], "rise"),
        ([0.0, 1.0], [1.0, 1.0], "rise"),
    ],
)
def test_bad_axes_are_refused(d_axis, q_axis, message) -> None:
    # Checked before anything is solved, so no machine is needed.
    with pytest.raises(ValueError, match=message):
        flux_map(None, None, MATERIALS, d_axis, q_axis)


# Solved maps


def test_map_holds_the_solved_values_at_its_grid_points(small: dict, solved: FluxMap) -> None:
    assert solved.d_linkage.shape == solved.torque.shape == (4, 6)
    point = direct(small, -16.0, 8.0)
    row, column = D_AXIS.index(-16.0), Q_AXIS.index(8.0)
    assert solved.torque[row, column] == pytest.approx(point.torque, rel=1e-9)
    assert solved.d_linkage[row, column] == pytest.approx(point.d_linkage, rel=1e-9)
    i_d, i_q = np.meshgrid(D_AXIS, Q_AXIS, indexing="ij")
    grids = (solved.d_linkage, solved.q_linkage, solved.torque)
    for found, grid in zip(solved.at(i_d, i_q), grids):
        assert np.allclose(found, grid, rtol=1e-10, atol=1e-12)


@pytest.mark.parametrize(
    "i_d, i_q",
    [(-4.0, 4.0), (-12.0, 20.0), (-21.0, -11.0), (-5.5, 13.3), (-19.0, 2.5), (-2.0, -14.0)],
)
def test_interpolated_values_match_direct_solves(small: dict, solved: FluxMap, i_d, i_q) -> None:
    point = direct(small, i_d, i_q)
    psi_d, psi_q, torque = (float(value) for value in solved.at(i_d, i_q))
    # Against the largest value on the map: q linkage and torque pass through
    # zero. On this 8 A grid the worst seen is 0.3 %, q linkage near an edge.
    assert psi_d == pytest.approx(point.d_linkage, abs=5e-3 * np.abs(solved.d_linkage).max())
    assert psi_q == pytest.approx(point.q_linkage, abs=5e-3 * np.abs(solved.q_linkage).max())
    assert torque == pytest.approx(point.torque, abs=5e-3 * np.abs(solved.torque).max())


def test_map_shows_the_physics_of_a_surface_magnet_machine(solved: FluxMap) -> None:
    zero_d, zero_q = D_AXIS.index(0.0), Q_AXIS.index(0.0)
    magnet = solved.d_linkage[zero_d, zero_q]
    scale = np.abs(solved.torque).max()
    assert magnet > 0.0
    assert abs(solved.q_linkage[zero_d, zero_q]) < 0.01 * np.abs(solved.q_linkage).max()
    assert abs(solved.torque[zero_d, zero_q]) < 0.01 * scale
    # Negative d current weakens the magnet's flux; q current makes torque.
    assert np.all(np.diff(solved.d_linkage, axis=0) > 0.0)
    assert np.all(np.diff(solved.torque[zero_d]) > 0.0)
    # A rotor that looks the same either way: braking mirrors motoring.
    up, down = Q_AXIS.index(16.0), Q_AXIS.index(-16.0)
    assert solved.torque[:, down] == pytest.approx(-solved.torque[:, up], abs=0.01 * scale)
    assert solved.d_linkage[:, down] == pytest.approx(solved.d_linkage[:, up], rel=0.01)


def test_mean_torque_is_that_of_the_loaded_torque_study(small: dict) -> None:
    point = direct(small, -12.0, 9.0, points=12)
    size, advance = current_and_advance(-12.0, 9.0)
    study = loaded_torque(small["machine"], small["mesh"], MATERIALS, size, advance, points=12)
    assert point.torque == pytest.approx(study.mean, rel=1e-9)


def test_gap_torque_agrees_with_the_linkage_formula(small: dict) -> None:
    # At the default 24 angles; with fewer the torque's 12th harmonic spoils the mean.
    point = direct(small, -20.0, 20.0, points=24)
    formula = 1.5 * 5 * (point.d_linkage * 20.0 + point.q_linkage * 20.0)
    assert point.torque == pytest.approx(formula, rel=3e-3)


def test_timing_report(solved: FluxMap) -> None:
    report = solved.timing_report()
    assert report.startswith("Timing (24 operating points, 288 rotor angles)")
    assert "linear solve" in report and "total" in report


@pytest.mark.parametrize("workers", [0, -1, 2.5, True, "2"])
def test_bad_worker_counts_are_refused_before_any_solve(workers) -> None:
    with pytest.raises(ValueError, match="workers must be a whole number"):
        flux_map(None, None, MATERIALS, D_AXIS, Q_AXIS, workers=workers)


def test_a_batched_map_equals_the_looped_one(small: dict, solved: FluxMap) -> None:
    # More workers than grid points: one each.
    batched = flux_map(
        small["machine"], small["mesh"], MATERIALS, D_AXIS[:2], Q_AXIS[:2], points=POINTS, workers=8
    )
    assert batched.workers == 4
    for name in ("d_linkage", "q_linkage", "torque"):
        np.testing.assert_array_equal(getattr(batched, name), getattr(solved, name)[:2, :2])
    assert not batched.has_core_loss


def test_workers_are_not_sent_the_map_settings_when_they_start(small: dict, solved: FluxMap, monkeypatch) -> None:
    # A large start-up argument makes each spawned process wait for the one
    # before it; the settings go through a file the workers read instead.
    from polecraft.studies import flux_map as module

    started = []
    real_pool = module.process_pool

    def recording_pool(workers, initializer=None, initargs=()):
        started.append(initargs)
        return real_pool(workers, initializer, initargs)

    monkeypatch.setattr(module, "process_pool", recording_pool)
    batched = flux_map(small["machine"], small["mesh"], MATERIALS, D_AXIS[:2], Q_AXIS[:2], points=POINTS, workers=2)
    assert len(started) == 1 and len(pickle.dumps(started[0])) < 1024
    # Nothing is left behind.
    assert not any(isinstance(item, str) and os.path.exists(item) for item in started[0])
    for name in ("d_linkage", "q_linkage", "torque"):
        np.testing.assert_array_equal(getattr(batched, name), getattr(solved, name)[:2, :2])


def test_warnings_raised_in_workers_reach_the_caller(small: dict) -> None:
    # The design's magnet is at 80 C and this magnet has no temperature
    # coefficient, so every point warns; the points are solved in workers.
    def raised(workers: int) -> set:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            flux_map(small["machine"], small["mesh"], MATERIALS, D_AXIS[:2], Q_AXIS[:2], points=2, workers=workers)
        return {(w.category, str(w.message)) for w in caught}

    looped = raised(1)
    assert any(category is MagnetTemperatureWarning for category, _ in looped)
    assert raised(2) == looped


@pytest.mark.parametrize("workers_start", [True, False])
def test_a_pool_that_breaks_before_any_point_finishes(small: dict, monkeypatch, workers_start) -> None:
    from polecraft.studies import flux_map as module

    monkeypatch.syspath_prepend(str(Path(__file__).parent))
    import pool_crashes

    monkeypatch.setattr(module, "_point_in_worker", pool_crashes.crash_point)
    if workers_start:
        # A point crashed its process: the pool's own error comes through.
        with pytest.raises(BrokenProcessPool):
            flux_map(small["machine"], small["mesh"], MATERIALS, D_AXIS[:2], Q_AXIS[:2], points=POINTS, workers=2)
    else:
        # No worker can start at all, as in a script without the main guard.
        monkeypatch.setattr(module, "workers_start", lambda: False)
        with pytest.raises(RuntimeError, match='if __name__ == "__main__":'):
            flux_map(small["machine"], small["mesh"], MATERIALS, D_AXIS[:2], Q_AXIS[:2], points=POINTS, workers=2)


def test_operating_point_refuses_bad_input(small: dict) -> None:
    with pytest.raises(ValueError, match="d current"):
        direct(small, math.inf, 1.0)
    with pytest.raises(ValueError, match="q current"):
        direct(small, 0.0, math.nan)
    with pytest.raises(ValueError, match="points"):
        direct(small, 0.0, 1.0, points=0)


# Core loss on the map


def test_core_loss_scales_with_speed_and_is_never_negative() -> None:
    known = linear_map([-10.0, -5.0, 0.0], [0.0, 5.0, 10.0])
    assert not known.has_core_loss
    with pytest.raises(ValueError, match="without loss data"):
        known.core_loss(0.0, 0.0, 100.0)
    i_d, i_q = np.meshgrid(known.d_currents, known.q_currents, indexing="ij")
    # Small values that a spline would swing below zero between.
    hysteresis = np.where((i_d == -5.0) & (i_q == 5.0), 0.01, 1e-6)
    with_loss = FluxMap(
        known.d_currents,
        known.q_currents,
        known.pole_pairs,
        known.points,
        known.d_linkage,
        known.q_linkage,
        known.torque,
        Timings(),
        hysteresis=hysteresis,
        eddy=np.full(i_d.shape, 2e-5),
        excess=np.full(i_d.shape, 3e-4),
    )
    assert with_loss.has_core_loss
    h, e, x = with_loss.core_loss([-5.0, -5.0], [5.0, 5.0], [100.0, -200.0])
    assert h == pytest.approx([1.0, 2.0])
    assert e == pytest.approx([0.2, 0.8])
    assert x == pytest.approx([0.3, 3e-4 * 200.0**1.5])
    h, _, _ = with_loss.core_loss(np.linspace(-10, 0, 41), 9.5, 100.0)
    assert np.all(h >= 0.0)
    with pytest.raises(ValueError, match="outside the map"):
        with_loss.core_loss(1.0, 0.0, 100.0)
    # Made by hand, with no fitted range: nothing is known to be beyond it.
    assert with_loss.fit_range is None
    assert np.all(with_loss.share_beyond_fit([-5.0, 0.0], [5.0, 10.0], 100.0) == 0.0)
    with pytest.raises(ValueError, match="without loss data"):
        known.share_beyond_fit(0.0, 0.0, 100.0)


def test_map_carries_the_share_of_loss_beyond_the_fit(small: dict) -> None:
    from polecraft.core.materials import load_core_loss

    losses = {"M270-35A": load_core_loss("M270-35A")}
    d_axis, q_axis = [-10.0, 0.0], [0.0, 10.0]
    fmap = flux_map(small["machine"], small["mesh"], MATERIALS, d_axis, q_axis, points=8, losses=losses)
    point = operating_point(small["machine"], small["mesh"], MATERIALS, -10.0, 10.0, 8, losses=losses)
    ranged = fmap.fit_range
    assert ranged.peak.shape[:2] == (2, 2) and ranged.loss.shape[:3] == (2, 2, 3)
    np.testing.assert_array_equal(ranged.peak[0, 1], point.fit_range.peak)
    np.testing.assert_array_equal(ranged.loss[0, 1], point.fit_range.loss)
    # The parts add up to the map's loss at 1 rad/s.
    assert ranged.loss[..., 0, :].sum(axis=-1) == pytest.approx(fmap.hysteresis, rel=1e-12)
    for speed in (40.0, 150.0, 800.0):
        share = point.fit_range.share_beyond(speed)
        assert ranged.share_beyond(speed)[0, 1] == pytest.approx(share, rel=1e-12)
        # On the grid the interpolated share is the solved one.
        assert fmap.share_beyond_fit(-10.0, 10.0, speed) == pytest.approx(share, rel=1e-9)
    # 5 pole pairs: 150 rad/s is 119 Hz (limit 1.5 T), 40 rad/s 32 Hz (1.8 T).
    assert fmap.share_beyond_fit(-10.0, 10.0, 150.0) > fmap.share_beyond_fit(-10.0, 10.0, 40.0)
    shares = fmap.share_beyond_fit(np.linspace(-10, 0, 7), np.linspace(0, 10, 7)[:, None], 150.0)
    assert shares.shape == (7, 7) and np.all((shares >= 0.0) & (shares <= 1.0))


def test_operating_point_with_losses_matches_the_core_loss_study(small: dict) -> None:
    from polecraft.core.materials import load_core_loss
    from polecraft.studies.core_loss import core_loss

    losses = {"M270-35A": load_core_loss("M270-35A")}
    plain = direct(small, -6.0, 9.0)
    point = operating_point(
        small["machine"], small["mesh"], MATERIALS, -6.0, 9.0, POINTS, losses=losses
    )
    # The extra solve at the end of the cycle leaves the means alone.
    assert point.d_linkage == plain.d_linkage and point.torque == plain.torque
    size, advance = current_and_advance(-6.0, 9.0)
    speed = 150.0
    study = core_loss(
        small["machine"], small["mesh"], MATERIALS, losses, speed, size, advance, POINTS
    )
    assert point.hysteresis * speed == pytest.approx(study.hysteresis, rel=1e-12)
    assert point.eddy * speed**2 == pytest.approx(study.eddy, rel=1e-12)
    assert point.excess * speed**1.5 == pytest.approx(study.excess, rel=1e-12)
    assert point.fitted_frequencies == study.fitted_frequencies
    # The share beyond the fit, against the limit at each speed's frequency.
    for other in (speed, 2.0 * speed, 40.0):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", LossRangeWarning)
            at = study.at_speed(other)
        assert point.fit_range.share_beyond(other) == pytest.approx(at.share_beyond_fit, rel=1e-12)
        assert np.array_equal(point.fit_range.beyond(other), at.beyond_fit)
    with pytest.raises(ValueError, match="points must be at least 8"):
        operating_point(small["machine"], small["mesh"], MATERIALS, 0.0, 1.0, 6, losses=losses)


def test_a_warning_from_many_workers_is_shown_once(small: dict) -> None:
    # Under the default filter a looped map shows each distinct warning once;
    # the points of a batched map raise it in several processes.
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("default")
        flux_map(small["machine"], small["mesh"], MATERIALS, D_AXIS[:2], Q_AXIS[:2], points=2, workers=2)
    assert sum(w.category is MagnetTemperatureWarning for w in caught) == 1
