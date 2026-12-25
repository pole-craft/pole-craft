"""The inner-rotor machine through the mesher, the solver and every study.

Nothing below is special to the inner rotor in the code under test: the
mesher, the solver and the studies get the machine's regions and phase
currents and are the ones the outer-rotor machine uses.
"""

import math
from pathlib import Path

import numpy as np
import pytest

from polecraft.core.materials import Magnet, load_core_loss, load_material
from polecraft.core.motion import rotate
from polecraft.core.post import flux_linkage, gap_flux_density, torque
from polecraft.core.problem import build_problem
from polecraft.core.solver import solve
from polecraft.core.winding import phase_axis_angle, phase_winding
from polecraft.design import load_design
from polecraft.machines import machine_for

DESIGN = Path(__file__).resolve().parents[2] / "designs" / "qdd_inner_12s10p.yaml"
# A magnet made up for the tests, of the size of a sintered NdFeB grade's
# numbers, and a placeholder steel: not the design's real grades.
MAGNET = Magnet(
    remanence=1.2,
    relative_permeability=1.05,
    remanence_coefficient=-0.0012,
    intrinsic_coercivity=1.6e6,
    intrinsic_coercivity_coefficient=-0.005,
    knee_ratio=0.9,
)
MATERIALS = {"M270-35A": load_material("generic_35A_placeholder"), "N42SH": MAGNET}
POLE_PAIRS = 5
CYCLE = 2 * math.pi / POLE_PAIRS


@pytest.fixture(scope="module")
def machine():
    return machine_for(load_design(DESIGN))


@pytest.fixture(scope="module")
def mesh(machine):
    pytest.importorskip("gmsh", reason="meshing needs the optional Gmsh package")
    from polecraft.core.mesh import build_mesh

    return build_mesh(machine.build_geometry())


def solved(machine, mesh, current: float = 0.0, advance: float = 0.0) -> tuple:
    problem = build_problem(machine, mesh, MATERIALS, current=current, advance=advance)
    return problem, solve(problem)


@pytest.fixture(scope="module")
def loaded(machine, mesh):
    from polecraft.studies.loaded_torque import loaded_torque

    return loaded_torque(machine, mesh, MATERIALS, 10.0)


# The mesh and the problem


def test_the_turning_nodes_are_the_ones_inside_the_band(machine, mesh) -> None:
    geometry = machine.build_geometry()
    radius = np.hypot(mesh.nodes[:, 0], mesh.nodes[:, 1])
    middle = 0.5 * (geometry.band_inner_radius + geometry.band_outer_radius)
    assert np.all(radius[mesh.rotor_nodes] < middle)
    assert np.all(radius[~mesh.rotor_nodes] > middle)
    assert radius.min() == pytest.approx(geometry.inner_radius)
    assert radius.max() == pytest.approx(geometry.outer_radius)


def test_torque_is_taken_on_the_part_inside_the_band(machine, mesh) -> None:
    problem, _ = solved(machine, mesh)
    assert problem.gap.rotor_outside is False
    assert problem.repeats == 2 and problem.antiperiodic
    assert problem.depth == pytest.approx(0.020)


# Signs: the contract's conventions hold with the rotor inside


def test_flux_leaves_the_axis_over_magnet_0_and_returns_over_magnet_1(machine, mesh) -> None:
    problem, solution = solved(machine, mesh)
    radial, _ = gap_flux_density(problem, solution, np.array([0.0, 2 * math.pi / 10]))
    assert radial[0] > 0.5 and radial[1] < -0.5


def test_phase_a_links_the_most_flux_where_the_contract_says(machine, mesh) -> None:
    aligned = phase_axis_angle(12, 10) / POLE_PAIRS
    linked = [
        flux_linkage(*solved(machine, rotate(mesh, aligned + shift)))["A"]
        for shift in (0.0, CYCLE / 4, CYCLE / 2)
    ]
    assert linked[0] > 0
    assert linked[2] == pytest.approx(-linked[0], rel=1e-4)
    assert abs(linked[1]) < 1e-4 * linked[0]
    # A step either way links less.
    for step in (-CYCLE / 24, CYCLE / 24):
        beside = flux_linkage(*solved(machine, rotate(mesh, aligned + step)))["A"]
        assert beside < linked[0]


def test_current_in_phase_with_the_back_emf_turns_the_rotor_counter_clockwise(
    machine, mesh
) -> None:
    forward = torque(*solved(machine, mesh, current=10.0))
    backward = torque(*solved(machine, mesh, current=10.0, advance=math.pi))
    assert forward > 0.3
    assert backward == pytest.approx(-forward, rel=0.02)  # the steel is not quite linear


def test_no_current_and_a_symmetric_position_give_no_torque(machine, mesh) -> None:
    loaded_torque = torque(*solved(machine, mesh, current=10.0))
    assert abs(torque(*solved(machine, mesh))) < 1e-3 * loaded_torque


def test_slice_and_whole_machine_give_the_same_results(machine, mesh) -> None:
    from polecraft.core.mesh import build_mesh

    whole = build_mesh(machine.build_geometry(full=True))
    piece_problem, piece = solved(machine, mesh, current=10.0)
    whole_problem, full = solved(machine, whole, current=10.0)
    assert torque(piece_problem, piece) == pytest.approx(torque(whole_problem, full), rel=2e-3)
    ours, theirs = flux_linkage(piece_problem, piece), flux_linkage(whole_problem, full)
    for phase in "ABC":
        assert ours[phase] == pytest.approx(theirs[phase], rel=2e-3, abs=2e-6)


# The studies over a cycle


def test_torque_from_the_gap_agrees_with_torque_from_the_flux_linkage(loaded) -> None:
    # Two routes: the stress in the band, and current times the change of
    # linkage with rotor angle. They only agree if the rotor turns the way
    # the currents are told it does.
    assert loaded.mean > 0.3
    assert loaded.mean_from_linkage == pytest.approx(loaded.mean, rel=6e-3)
    assert len(loaded.torque) == 48 and loaded.pole_pairs == POLE_PAIRS


def test_torque_constant_is_one_and_a_half_times_the_back_emf_constant(machine, mesh) -> None:
    from polecraft.studies.back_emf import back_emf
    from polecraft.studies.loaded_torque import loaded_torque

    emf = back_emf(machine, mesh, MATERIALS, speed=100.0)
    low = loaded_torque(machine, mesh, MATERIALS, 1.0)
    assert emf.frequency == pytest.approx(POLE_PAIRS * 100.0 / (2 * math.pi))
    assert low.constant == pytest.approx(1.5 * emf.constant, rel=3e-3)
    amplitudes = list(emf.amplitude.values())
    assert max(amplitudes) == pytest.approx(min(amplitudes), rel=1e-3)


def test_cogging_torque_has_no_mean(machine) -> None:
    pytest.importorskip("gmsh", reason="meshing needs the optional Gmsh package")
    from polecraft.core.mesh import build_mesh
    from polecraft.studies.cogging import cogging_period, cogging_torque

    study = cogging_torque(machine, build_mesh(machine.build_geometry(), size=0.5), MATERIALS)
    assert cogging_period(12, 10) == pytest.approx(2 * math.pi / 60)
    assert study.peak_to_peak > 0
    assert abs(study.mean) < 0.02 * study.peak_to_peak


def test_torque_per_ampere_falls_as_the_steel_saturates(machine, mesh, loaded) -> None:
    from polecraft.studies.saturation import torque_against_current

    study = torque_against_current(machine, mesh, MATERIALS, [1.0, 10.0, 80.0], points=12)
    assert study.constant[1] == pytest.approx(loaded.constant, rel=5e-3)
    assert study.constant[0] > study.constant[1] > study.constant[2]
    assert 0.02 < study.fall[2] < 0.6


def test_inductance_is_positive_and_nearly_without_saliency(machine, mesh) -> None:
    from polecraft.studies.inductance import inductance

    study = inductance(machine, mesh, MATERIALS, 10.0, points=4)
    assert 0 < study.d_2d < study.d and 0 < study.q_2d < study.q
    assert study.saliency == pytest.approx(1.0, abs=0.15)  # surface magnets
    assert study.magnet_flux > 0


def test_demagnetising_current_brings_the_magnets_nearer_their_knee(machine, mesh) -> None:
    from polecraft.studies.demagnetisation import demagnetisation

    gentle = demagnetisation(machine, mesh, MATERIALS, 10.0, points=6)
    harsh = demagnetisation(machine, mesh, MATERIALS, 200.0, advance=0.5 * math.pi, points=6)
    assert not gentle.flagged
    assert harsh.worst > gentle.worst
    assert harsh.margin < gentle.margin


# The teeth of this placeholder design run above the flux density the loss data reach.
@pytest.mark.filterwarnings("ignore::polecraft.studies.core_loss.BeyondFitWarning")
def test_core_loss_is_mostly_in_the_stator(machine, mesh) -> None:
    from polecraft.studies.core_loss import core_loss

    study = core_loss(
        machine, mesh, MATERIALS, {"M270-35A": load_core_loss("M270-35A")}, speed=300.0, points=24
    )
    assert study.total == pytest.approx(study.stator + study.rotor)
    assert study.stator > 10 * study.rotor >= 0
    assert study.at_speed(600.0).total > 2 * study.total


def test_flux_map_feeds_the_torque_speed_curve_and_the_efficiency_map(machine, mesh, loaded) -> None:
    from polecraft.studies.efficiency import efficiency_map
    from polecraft.studies.flux_map import flux_map
    from polecraft.studies.torque_speed import torque_speed

    fmap = flux_map(machine, mesh, MATERIALS, [-10.0, 0.0], [0.0, 10.0])
    assert float(fmap.at(0.0, 10.0)[2]) == pytest.approx(loaded.mean, rel=5e-3)
    resistance = phase_winding(machine).resistance()
    speeds = [50.0, 450.0]  # the second is past the corner speed at 24 V
    curve = torque_speed(fmap, speeds, voltage=24.0, current=10.0, resistance=resistance)
    assert curve.torque[0] == pytest.approx(loaded.mean, rel=5e-3)
    assert 0 < curve.torque[1] < curve.torque[0]
    result = efficiency_map(
        fmap, [100.0, 300.0], [0.2, 0.4], voltage=24.0, current=10.0, resistance=resistance
    )
    reached = result.efficiency[np.isfinite(result.efficiency)]
    assert len(reached) and np.all((0 < reached) & (reached < 1))


# The studies that need no solve


def test_masses_and_rotor_inertia_from_hand_formulas(machine) -> None:
    from polecraft.studies.mechanical import mechanical

    steel, magnet = 7650.0, 7500.0  # made-up densities, kg/m3
    study = mechanical(machine, {"M270-35A": steel, "N42SH": magnet})
    length = 0.020
    # Rotor yoke: a ring from 8.1 to 12.1 mm. Magnets: 85 % of the ring from
    # 12.1 to 14.1 mm. A ring's polar moment of area is pi (R^4 - r^4) / 2.
    yoke = math.pi * (0.0121**2 - 0.0081**2) * length * 0.95 * steel
    magnets = 0.85 * math.pi * (0.0141**2 - 0.0121**2) * length * magnet
    assert study.rotor_steel == pytest.approx(yoke, rel=1e-9)
    assert study.magnets == pytest.approx(magnets, rel=1e-9)
    inertia = (
        0.5 * math.pi * (0.0121**4 - 0.0081**4) * length * 0.95 * steel
        + 0.85 * 0.5 * math.pi * (0.0141**4 - 0.0121**4) * length * magnet
    )
    assert study.rotor_inertia == pytest.approx(inertia, rel=1e-6)
    assert study.outer_radius == pytest.approx(0.025)
    assert study.stator_steel > study.rotor_steel > 0 and study.copper > 0


def test_end_effect_copper_loss_and_stall_heating_take_the_machine(machine, loaded) -> None:
    from polecraft.studies.copper_loss import copper_loss
    from polecraft.studies.end_effect import end_effect, end_factor
    from polecraft.studies.stall_heating import stall_heating

    ends = end_effect(machine)
    expected = end_factor(stack_length=0.020, gap=0.0005, magnet_thickness=0.002)
    assert ends.factor == pytest.approx(expected.factor) and 0.8 < ends.factor < 1.0

    winding = phase_winding(machine)
    loss = copper_loss(machine, 10.0)
    assert loss.power == pytest.approx(1.5 * loss.phase_resistance * 10.0**2, rel=1e-9)
    assert loss.phase_resistance == pytest.approx(winding.resistance(loss.temperature), rel=1e-9)
    stall = stall_heating(winding, 10.0, 25.0, 150.0, torque_constant=loaded.constant)
    assert stall.time_to_limit > 0


# Pictures and the FEMM model


def test_animation_and_field_picture_are_written(machine, mesh, tmp_path) -> None:
    from polecraft.studies.animation import animate

    result = animate(machine, mesh, MATERIALS, tmp_path / "inner.gif", current=10.0, frames=3, dpi=40)
    assert result.frames == 3
    assert (tmp_path / "inner.gif").read_bytes().startswith(b"GIF8")


def test_femm_model_turns_the_part_inside_the_gap(machine) -> None:
    from polecraft.femm import ROTOR_GROUP, STATOR_GROUP, femm_script

    geometry = machine.build_geometry(full=True)
    script = femm_script(
        geometry, MATERIALS, [machine.excitation(0.0, 10.0)], "results.txt", gap_points=8,
        rotor_angles=[0.1],
    )
    middle = 0.5e3 * (geometry.band_inner_radius + geometry.band_outer_radius)
    lines = script.splitlines()
    # Everything is put in the outer part's group, then what lies inside the
    # middle of the gap is moved to the inner part's.
    everything, inside = (i for i, line in enumerate(lines) if line.startswith("mi_selectcircle(0, 0,"))
    assert lines[everything + 1] == f"mi_setgroup({STATOR_GROUP})"
    assert float(lines[inside].split(",")[2]) == pytest.approx(middle, rel=1e-6)
    assert lines[inside + 1] == f"mi_setgroup({ROTOR_GROUP})"
