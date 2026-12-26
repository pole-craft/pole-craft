"""Published motors: every comparison within its tolerance, and the table in the docs."""

import re
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))  # the suite sits beside this file

from published_suite import CASES, DATA, MOTORS, PERMEABILITY, REMANENCE, STEEL, TOLERANCE, machine, published  # noqa: E402
from polecraft.design import load_design  # noqa: E402

CHECKED = [case for case in CASES if case.tolerance is not None]
REPORTED = [case for case in CASES if case.tolerance is None]


@pytest.fixture(scope="module")
def needs_gmsh() -> None:
    pytest.importorskip("gmsh", reason="meshing needs the optional Gmsh package")


# The design files


@pytest.mark.parametrize("motor", MOTORS)
def test_each_motor_is_a_design_that_loads(motor: str) -> None:
    design = load_design(DATA / f"{motor}.yaml")
    assert design.steel.stator == design.steel.rotor == STEEL
    assert design.magnet.material == "NdFeB"
    assert design.magnet.temperature_C == 20.0  # the stated remanence is used as it is
    assert design.winding.connection == "star"


def test_the_radial_stack_of_each_motor_is_the_published_one() -> None:
    sheffield = [machine(m).parameters() for m in MOTORS[:4]]
    for geometry in sheffield:
        assert geometry.stator.outer_diameter_mm == 100.0
        assert geometry.stator_inner_radius_mm == pytest.approx(28.5)
        assert geometry.slot_bottom_radius_mm == pytest.approx(45.8)
        assert geometry.magnet_outer_radius_mm == pytest.approx(27.5)
        assert geometry.magnet_inner_radius_mm == pytest.approx(24.5)
        assert geometry.rotor_inner_radius_mm == pytest.approx(10.0)
        assert geometry.stator.tooth_width_mm == 8.0
    ishak = machine("ishak_12s10p").parameters()
    assert ishak.stator_inner_radius_mm == pytest.approx(28.5)
    assert ishak.slot_bottom_radius_mm == pytest.approx(46.3)
    assert ishak.magnet_inner_radius_mm == pytest.approx(24.5)
    vu = machine("vu_27s18p").parameters()
    assert vu.rotor_outer_radius_mm == pytest.approx(85.0)
    assert vu.stator_outer_radius_mm == pytest.approx(78.0)
    assert vu.bore_radius_mm == pytest.approx(50.0)


def test_slot_and_pole_counts_and_turns() -> None:
    found = {m: (machine(m).design.slots, machine(m).design.poles, machine(m).design.winding.turns_per_coil) for m in MOTORS}
    assert found == {
        "sheffield_12s8p": (12, 8, 46),
        "sheffield_12s8p_open": (12, 8, 46),
        "sheffield_12s10p": (12, 10, 46),
        "sheffield_12s14p": (12, 14, 46),
        "ishak_12s10p": (12, 10, 33),
        "vu_27s18p": (27, 18, 57),
    }


def test_the_magnet_is_the_one_the_sources_state() -> None:
    assert (REMANENCE, PERMEABILITY) == (1.2, 1.05)


# The published numbers


def test_every_published_figure_names_its_source_and_how_it_was_read() -> None:
    data = published()
    assert set(data["motors"]) == set(MOTORS)
    for motor, figures in data["motors"].items():
        for name, entry in figures.items():
            assert entry["source"].split(",")[0] in data["sources"], (motor, name)
            assert entry["how"].split()[0] in ("stated", "bar", "curve"), (motor, name)


def test_measurements_do_not_exceed_the_authors_2d_results_by_much() -> None:
    # A 2D model leaves out the ends of the machine, so it should not fall well below a test.
    for motor, figures in published()["motors"].items():
        for name, entry in figures.items():
            if "emf" in name and "fe" in entry and "measured" in entry:
                assert entry["measured"] < 1.01 * entry["fe"], (motor, name)


# Every case


def test_the_cases_have_names_of_their_own_and_reasons_when_not_checked() -> None:
    assert len({case.key for case in CASES}) == len(CASES)
    assert all(case.note for case in REPORTED)
    assert {case.motor for case in CASES} == set(MOTORS)


def test_a_measurement_is_never_held_tighter_than_a_model() -> None:
    for kind in ("emf", "torque", "inductance"):
        assert TOLERANCE[kind, "fe"] < TOLERANCE[kind, "measured"]


@pytest.mark.parametrize("case", CHECKED, ids=[case.key for case in CHECKED])
def test_each_case_is_within_its_tolerance(needs_gmsh: None, case) -> None:
    found = case.compute()
    assert found["gap"] <= case.tolerance, f"{case.key}: gap {found['gap']:.2%} against {case.tolerance:.0%}"


@pytest.mark.parametrize("case", REPORTED, ids=[case.key for case in REPORTED])
def test_reported_cases_are_worked_out(needs_gmsh: None, case) -> None:
    assert np.isfinite(case.compute()["gap"])


# The table in the docs


def tolerance_text(tolerance: float | None) -> str:
    return "reported only" if tolerance is None else f"{100 * tolerance:g} %"


def test_the_page_lists_every_case_with_its_tolerance(repo_root: Path) -> None:
    rows = {}
    for line in (repo_root / "docs" / "published_motors.md").read_text(encoding="utf-8").splitlines():
        found = re.match(r"\| `([a-z0-9_A]+)` \|(.*)\|$", line)
        if found:
            rows[found.group(1)] = [cell.strip() for cell in found.group(2).split("|")]
    assert list(rows) == [case.key for case in CASES]
    for case in CASES:
        assert rows[case.key][-1] == tolerance_text(case.tolerance), case.key
