"""Inner-rotor parameters: derived radii and whether the parts fit."""

import math
from pathlib import Path
from typing import Any, Callable

import pytest

from polecraft.design import design_from_dict, load_design
from polecraft.machines import machine_for, machine_types, parameters_class
from polecraft.machines.qdd_inner import QddInner, QddInnerParameters

# 60 mm outer diameter, then 3 stator yoke, 8 slot, 0.25 taper, 0.75 tip,
# 0.5 gap, 2 magnet, 2 rotor yoke.
INNER_GEOMETRY: dict[str, Any] = {
    "air_gap_mm": 0.5,
    "stator": {
        "outer_diameter_mm": 60.0,
        "yoke_thickness_mm": 3.0,
        "slot_depth_mm": 8.0,
        "tooth_width_mm": 5.0,
        "tooth_tip_taper_mm": 0.25,
        "tooth_tip_height_mm": 0.75,
        "slot_opening_mm": 2.0,
    },
    "magnet": {"thickness_mm": 2.0, "arc_fraction": 0.8, "magnetisation": "radial"},
    "rotor": {"yoke_thickness_mm": 2.0},
}


@pytest.fixture
def valid_data(valid_data: dict) -> dict:
    """The shared valid design, turned into an inner-rotor one."""
    valid_data["type"] = "qdd_inner"
    valid_data["geometry"] = {
        key: dict(value) if isinstance(value, dict) else value
        for key, value in INNER_GEOMETRY.items()
    }
    return valid_data


def test_qdd_inner_is_registered() -> None:
    assert "qdd_inner" in machine_types()
    assert parameters_class("qdd_inner") is QddInnerParameters
    assert QddInner.Parameters is QddInnerParameters


def test_machine_is_created_from_an_inner_rotor_design(valid_data: dict) -> None:
    design = design_from_dict(valid_data)
    assert design.type == "qdd_inner"
    assert isinstance(design.geometry, QddInnerParameters)
    assert isinstance(machine_for(design), QddInner)


def test_radii_follow_the_stack_from_the_outside_in(valid_data: dict) -> None:
    geometry = design_from_dict(valid_data).geometry
    assert geometry.stator_outer_radius_mm == pytest.approx(30.0)
    assert geometry.slot_bottom_radius_mm == pytest.approx(27.0)
    assert geometry.slot_top_radius_mm == pytest.approx(19.0)
    assert geometry.stator_inner_radius_mm == pytest.approx(18.0)
    assert geometry.magnet_outer_radius_mm == pytest.approx(17.5)
    assert geometry.magnet_inner_radius_mm == pytest.approx(15.5)
    assert geometry.rotor_inner_radius_mm == pytest.approx(13.5)


def test_shipped_design_radii(repo_root: Path) -> None:
    geometry = load_design(repo_root / "designs" / "qdd_inner_12s10p.yaml").geometry
    assert geometry.stator_outer_radius_mm == pytest.approx(25.0)
    assert geometry.slot_bottom_radius_mm == pytest.approx(22.0)
    assert geometry.slot_top_radius_mm == pytest.approx(16.0)
    assert geometry.stator_inner_radius_mm == pytest.approx(14.6)
    assert geometry.magnet_outer_radius_mm == pytest.approx(14.1)
    assert geometry.magnet_inner_radius_mm == pytest.approx(12.1)
    assert geometry.rotor_inner_radius_mm == pytest.approx(8.1)


def test_the_magnet_fields_are_those_of_the_outer_rotor(valid_data: dict) -> None:
    # The end-effect study reads the gap and the magnet thickness by these names.
    geometry = design_from_dict(valid_data).geometry
    assert geometry.air_gap_mm == 0.5
    assert geometry.magnet.thickness_mm == 2.0
    assert geometry.magnet.arc_fraction == 0.8
    assert geometry.magnet.magnetisation == "radial"


def test_magnetisation_defaults_to_parallel_and_other_words_are_refused(
    valid_data: dict, problems_of
) -> None:
    del valid_data["geometry"]["magnet"]["magnetisation"]
    assert design_from_dict(valid_data).geometry.magnet.magnetisation == "parallel"
    valid_data["geometry"]["magnet"]["magnetisation"] = "sideways"
    assert list(problems_of(valid_data)) == ["geometry.magnet.magnetisation"]


@pytest.mark.parametrize(
    "path",
    [
        "air_gap_mm",
        "stator.outer_diameter_mm",
        "stator.yoke_thickness_mm",
        "stator.slot_depth_mm",
        "stator.tooth_width_mm",
        "stator.tooth_tip_height_mm",
        "stator.slot_opening_mm",
        "magnet.thickness_mm",
        "magnet.arc_fraction",
        "rotor.yoke_thickness_mm",
    ],
)
def test_every_length_must_be_given_and_positive(
    path: str, changed: Callable, without: Callable, problems_of
) -> None:
    assert list(problems_of(changed(f"geometry.{path}", 0))) == [f"geometry.{path}"]
    assert list(problems_of(without(f"geometry.{path}"))) == [f"geometry.{path}"]


def test_an_outer_rotor_field_is_not_accepted(changed, problems_of) -> None:
    problems = problems_of(changed("geometry.rotor.outer_diameter_mm", 60.0))
    assert list(problems) == ["geometry.rotor.outer_diameter_mm"]


# Parts that do not fit


def test_stator_yoke_thicker_than_the_outer_radius_is_rejected(changed, problems_of) -> None:
    problems = problems_of(changed("geometry.stator.yoke_thickness_mm", 30))
    assert list(problems) == ["geometry.stator.yoke_thickness_mm"]


def test_layers_thicker_than_the_outer_radius_are_rejected(changed, problems_of) -> None:
    # 3 + 8 + 0.25 + 0.75 + 0.5 + 2 + 15.5 = 30 mm: the rotor's hole closes exactly.
    problems = problems_of(changed("geometry.rotor.yoke_thickness_mm", 15.5))
    assert list(problems) == ["geometry"]
    message = problems["geometry"]
    assert "add up to 30 mm" in message
    assert "stator yoke 3 + slot 8 + tooth tip 1 + air gap 0.5 + magnet 2 + rotor yoke 15.5" in message


def test_layers_just_inside_the_outer_radius_are_accepted(changed) -> None:
    geometry = design_from_dict(changed("geometry.rotor.yoke_thickness_mm", 15.4)).geometry
    assert geometry.rotor_inner_radius_mm == pytest.approx(0.1)


def test_tooth_as_wide_as_the_slot_pitch_is_rejected(changed, problems_of) -> None:
    # The teeth point inwards, so the slot is narrowest at its top, next to
    # the tips: 2 * 19 * sin(pi/12) = 9.835 mm.
    limit = 2 * 19.0 * math.sin(math.pi / 12)
    assert limit == pytest.approx(9.835, abs=1e-3)

    # Narrow the opening so it is not the first thing to fail.
    design_from_dict(
        changed(
            "geometry.stator.tooth_width_mm", 9.8,
            "geometry.stator.slot_opening_mm", 0.01,
            "winding.turns_per_coil", 1,
            "winding.parallel_strands", 1,
        )
    )
    problems = problems_of(changed("geometry.stator.tooth_width_mm", 9.9))
    assert list(problems) == ["geometry.stator.tooth_width_mm"]
    assert "9.835" in problems["geometry.stator.tooth_width_mm"]


def test_slot_opening_wider_than_the_slot_is_rejected(changed, problems_of) -> None:
    # Tooth flank at the slot top sits asin(5 / (2 * 19)) from the tooth axis,
    # 7.561 deg, leaving 15 - 7.561 = 7.439 deg of half opening at the 18 mm
    # stator surface: 2 * 18 * sin(7.439 deg) = 4.661 mm.
    limit = 2 * 18.0 * math.sin(math.pi / 12 - math.asin(5.0 / (2 * 19.0)))
    assert limit == pytest.approx(4.661, abs=1e-3)

    design_from_dict(changed("geometry.stator.slot_opening_mm", 4.6))
    problems = problems_of(changed("geometry.stator.slot_opening_mm", 4.7))
    assert list(problems) == ["geometry.stator.slot_opening_mm"]
    assert "4.661" in problems["geometry.stator.slot_opening_mm"]


def test_fit_depends_on_the_slot_count(changed, problems_of) -> None:
    # The same 5 mm tooth fits 12 slots but not 24: 2 * 19 * sin(pi/24) = 4.96 mm.
    problems = problems_of(changed("slots", 24, "poles", 28))
    assert list(problems) == ["geometry.stator.tooth_width_mm"]


def underside_is_clear(taper: float) -> bool:
    """Whether the straight underside of the tip keeps away from the air gap.

    The underside runs from the tooth corner on the 19 mm slot-top circle in
    to the tip corner, which a deeper taper moves towards the axis along
    with the tooth-tip face 0.75 mm beyond it. The line comes nearer the
    axis than the tip corner when the foot of the perpendicular from the
    axis falls on it, that is when r_top cos(overhang) < r_tip.
    """
    top = 19.0
    tip = top - taper
    flank = math.asin(2.5 / top)
    edge = math.pi / 12 - math.asin(2.0 / (2 * (tip - 0.75)))
    return top * math.cos(edge - flank) >= tip


def test_shallow_taper_under_a_wide_tip_is_rejected(changed, problems_of) -> None:
    # The limit, by bisection on the condition above, is 0.0532 mm.
    low, high = 0.0, 0.25
    assert not underside_is_clear(1e-6) and underside_is_clear(high)
    for _ in range(60):
        middle = 0.5 * (low + high)
        low, high = (low, middle) if underside_is_clear(middle) else (middle, high)
    limit = high
    assert limit == pytest.approx(0.0532, abs=1e-4)

    problems = problems_of(changed("geometry.stator.tooth_tip_taper_mm", 0.01))
    assert list(problems) == ["geometry.stator.tooth_tip_taper_mm"]
    message = problems["geometry.stator.tooth_tip_taper_mm"]
    suggested = float(message.split("Use about ")[1].split(" mm")[0])
    assert limit <= suggested <= 1.01 * limit

    assert list(problems_of(changed("geometry.stator.tooth_tip_taper_mm", 0.99 * limit))) == [
        "geometry.stator.tooth_tip_taper_mm"
    ]
    design_from_dict(changed("geometry.stator.tooth_tip_taper_mm", 1.01 * limit))


def test_suggested_taper_is_itself_accepted(changed, problems_of) -> None:
    for opening in (0.3, 1.0, 2.0, 3.0):
        data = changed(
            "geometry.stator.slot_opening_mm", opening,
            "geometry.stator.tooth_tip_taper_mm", 0.001,
        )
        message = problems_of(data)["geometry.stator.tooth_tip_taper_mm"]
        suggested = float(message.split("Use about ")[1].split(" mm")[0])
        design_from_dict(changed("geometry.stator.tooth_tip_taper_mm", suggested))


def test_square_tip_is_always_accepted(changed) -> None:
    design_from_dict(changed("geometry.stator.tooth_tip_taper_mm", 0))


def test_coil_shape_is_the_coil_region_of_the_geometry(valid_data: dict) -> None:
    machine = machine_for(design_from_dict(valid_data))
    shape = machine.coil_shape()
    coils = [r for r in machine.build_geometry().regions if r.kind == "coil"]
    assert all(r.area() == pytest.approx(shape.side_area, rel=1e-12) for r in coils)
    assert shape.tooth_width == pytest.approx(5.0e-3)
    assert shape.thickness * 8.0e-3 == pytest.approx(shape.side_area, rel=1e-12)
    # Two coil sides and the tooth fill the slot pitch between the two circles.
    assert 0.0 < shape.thickness < 2 * math.pi * 27.0e-3 / 12
