"""The solver's problem: built by hand, and built from a machine and its mesh."""

import math
import subprocess
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from polecraft.core.materials import AIR, COPPER, MU0, FrohlichSteel, LinearMaterial, Magnet
from polecraft.core.problem import Gap, MeshMismatch, Problem, _rotor_is_outside, build_problem

SQUARE = np.array([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]])
TWO_TRIANGLES = np.array([[0, 1, 2], [0, 2, 3]])


# A problem built by hand


def test_smallest_problem_fills_in_the_rest() -> None:
    problem = Problem(
        nodes=SQUARE, triangles=TWO_TRIANGLES, materials=(AIR, LinearMaterial(1000.0)),
        fixed_nodes=[0],
    )
    assert np.array_equal(problem.triangle_material, [0, 0])
    assert np.array_equal(problem.current_density, [0.0, 0.0])
    assert np.array_equal(problem.remanence, np.zeros((2, 2)))
    assert np.array_equal(problem.fixed_nodes, [0])
    assert np.array_equal(problem.fixed_values, [0.0])
    assert problem.periodic.shape == (0, 2)
    assert not problem.antiperiodic
    # Nothing to scale results by, no windings and no air gap.
    assert problem.depth == 1.0
    assert problem.repeats == 1
    assert problem.windings == {}
    assert problem.gap is None


def test_problem_keeps_its_result_fields() -> None:
    gap = Gap(triangles=[1], inner_radius=0.2, outer_radius=0.3, rotor_outside=True)
    problem = Problem(
        nodes=SQUARE, triangles=TWO_TRIANGLES, materials=(AIR,), fixed_nodes=[0],
        depth=0.012, repeats=6, windings={"A": [100.0, -100.0], "B": 5.0}, gap=gap,
    )
    assert problem.depth == 0.012
    assert problem.repeats == 6
    assert list(problem.windings) == ["A", "B"]
    assert np.array_equal(problem.windings["A"], [100.0, -100.0])
    assert np.array_equal(problem.windings["B"], [5.0, 5.0])
    assert problem.gap is gap
    assert np.array_equal(gap.triangles, [1])
    assert gap.rotor_outside


def test_gap_turns_the_inner_part_unless_told_otherwise() -> None:
    assert not Gap(triangles=[0], inner_radius=0.2, outer_radius=0.3).rotor_outside


@pytest.mark.parametrize(
    ("fields", "message"),
    [
        ({"inner_radius": 0.3, "outer_radius": 0.2}, "gap radii"),
        ({"inner_radius": 0.0, "outer_radius": 0.2}, "gap radii"),
        ({"inner_radius": 0.2, "outer_radius": math.nan}, "gap radii"),
        ({"triangles": []}, "at least one triangle"),
        ({"triangles": [0.5]}, "whole numbers"),
        ({"triangles": [3, 4, 3]}, "listed twice"),
    ],
)
def test_bad_gap_is_rejected(fields: dict, message: str) -> None:
    values = dict(triangles=[0], inner_radius=0.2, outer_radius=0.3)
    values.update(fields)
    with pytest.raises(ValueError, match=message):
        Gap(**values)


def test_problem_keeps_what_it_is_given() -> None:
    iron = LinearMaterial(1000.0)
    problem = Problem(
        nodes=SQUARE,
        triangles=TWO_TRIANGLES,
        materials=(AIR, iron),
        triangle_material=[1, 0],
        current_density=[2e6, 0.0],
        remanence=[[0.0, 0.0], [0.0, 1.2]],
        fixed_nodes=[0, 1],
        fixed_values=[0.0, 0.5],
        periodic=[[3, 0]],
        antiperiodic=True,
    )
    assert problem.materials == (AIR, iron)
    assert np.array_equal(problem.triangle_material, [1, 0])
    assert np.array_equal(problem.current_density, [2e6, 0.0])
    assert np.array_equal(problem.remanence, [[0.0, 0.0], [0.0, 1.2]])
    assert np.array_equal(problem.fixed_values, [0.0, 0.5])
    assert np.array_equal(problem.periodic, [[3, 0]])
    assert problem.antiperiodic
    assert problem.nodes.dtype == np.float64
    assert problem.current_density.dtype == np.float64


def test_problem_copies_its_arrays() -> None:
    nodes, density = SQUARE.copy(), np.array([1.0, 2.0])
    problem = Problem(
        nodes=nodes, triangles=TWO_TRIANGLES, materials=(AIR,), current_density=density,
        fixed_nodes=[0], fixed_values=0.0,
    )
    nodes[0, 0], density[0] = 9.0, 9.0
    assert problem.nodes[0, 0] == 0.0
    assert problem.current_density[0] == 1.0


def test_one_value_can_stand_for_all_triangles() -> None:
    problem = Problem(
        nodes=SQUARE, triangles=TWO_TRIANGLES, materials=(AIR,), current_density=3.0,
        remanence=[0.0, 1.1], fixed_nodes=[0, 1], fixed_values=0.25,
    )
    assert np.array_equal(problem.current_density, [3.0, 3.0])
    assert np.array_equal(problem.remanence, [[0.0, 1.1], [0.0, 1.1]])
    assert np.array_equal(problem.fixed_values, [0.25, 0.25])


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"nodes": np.zeros((4, 3))}, "nodes"),
        ({"triangles": [[0, 1, 2, 3]]}, "triangles"),
        ({"triangles": [[0, 1, 7]]}, "node 7"),
        ({"triangles": [[0.0, 1.0, 2.0]]}, "whole numbers"),
        ({"fixed_nodes": [0.5]}, "whole numbers"),
        ({"periodic": [[9, 0]]}, "node 9"),
        ({"periodic": [[3.0, 0.0]]}, "whole numbers"),
        ({"materials": ()}, "at least one material"),
        ({"triangle_material": [0, 1]}, "material 1"),
        ({"triangle_material": [0, -1]}, "material -1"),
        ({"triangle_material": [0]}, "one material per triangle"),
        ({"current_density": [1.0, 2.0, 3.0]}, "current density"),
        ({"current_density": [1.0, math.nan]}, "current density"),
        ({"remanence": [1.0, 2.0, 3.0]}, "remanence"),
        ({"fixed_values": [0.0, 1.0]}, "fixed values"),
        ({"fixed_nodes": [9]}, "node 9"),
        ({"periodic": [[3, 0, 1]]}, "periodic"),
        ({"depth": 0.0}, "depth"),
        ({"depth": -0.012}, "depth"),
        ({"depth": math.inf}, "depth"),
        ({"repeats": 0}, "repeats"),
        ({"repeats": -3}, "repeats"),
        ({"repeats": 2.5}, "repeats"),
        ({"repeats": True}, "repeats"),
        ({"gap": Gap([-1], 0.2, 0.3)}, "triangle -1"),
        ({"windings": {"A": [1.0, 2.0, 3.0]}}, "winding 'A'"),
        ({"windings": {"A": [1.0, math.nan]}}, "winding 'A'"),
        ({"gap": Gap([5], 0.2, 0.3)}, "triangle 5"),
        ({"gap": ([0], 0.2, 0.3)}, "gap must be a Gap"),
    ],
)
def test_bad_problem_is_rejected(changes: dict, message: str) -> None:
    fields = dict(
        nodes=SQUARE, triangles=TWO_TRIANGLES, materials=(AIR,), fixed_nodes=[0], fixed_values=0.0
    )
    fields.update(changes)
    with pytest.raises(ValueError, match=message):
        Problem(**fields)


def test_problem_module_needs_neither_gmsh_nor_matplotlib() -> None:
    code = (
        "import sys, polecraft.core.problem, polecraft.core.solver;"
        "assert 'gmsh' not in sys.modules;"
        "assert 'matplotlib' not in sys.modules"
    )
    subprocess.run([sys.executable, "-c", code], check=True)


# A problem built from a machine


STEEL = FrohlichSteel(saturation=2.0, half_field=300.0)
MAGNET = Magnet(remanence=1.2, relative_permeability=1.05)
MATERIALS = {"M270-35A": STEEL, "N42SH": MAGNET, "copper": COPPER}


@pytest.fixture(scope="module")
def reference() -> dict:
    """The reference design, its slice geometry and its mesh."""
    pytest.importorskip("gmsh", reason="meshing needs the optional Gmsh package")
    from polecraft.core.mesh import build_mesh
    from polecraft.design import load_design
    from polecraft.machines import machine_for

    root = Path(__file__).resolve().parents[2]
    machine = machine_for(load_design(root / "designs" / "qdd_outer_36s42p.yaml"))
    geometry = machine.build_geometry()
    return {"machine": machine, "geometry": geometry, "mesh": build_mesh(geometry)}


@pytest.fixture(scope="module")
def loaded(reference: dict) -> Problem:
    return build_problem(reference["machine"], reference["mesh"], MATERIALS, current=8.0)


def in_region(reference: dict, name: str) -> np.ndarray:
    mesh = reference["mesh"]
    return mesh.triangle_region == mesh.region_names.index(name)


def test_problem_takes_the_mesh_as_it_is(reference: dict, loaded: Problem) -> None:
    mesh = reference["mesh"]
    assert np.array_equal(loaded.nodes, mesh.nodes)
    assert np.array_equal(loaded.triangles, mesh.triangles)
    assert np.array_equal(loaded.periodic, mesh.periodic)
    assert loaded.antiperiodic == mesh.antiperiodic
    assert loaded.antiperiodic  # 6 slots and 7 poles in the slice


def test_every_triangle_gets_the_material_of_its_region(reference: dict, loaded: Problem) -> None:
    mesh, geometry = reference["mesh"], reference["geometry"]
    # The design's stator and rotor are both laminated at 0.95.
    expected = {"steel": STEEL.stacked(0.95), "coil": COPPER, "magnet": MAGNET, "air": AIR}
    for region in geometry.regions:
        used = {loaded.materials[k] for k in loaded.triangle_material[in_region(reference, region.name)]}
        assert used == {expected[region.kind]}, region.name
    band = loaded.triangle_material[in_region(reference, "band")]
    assert {loaded.materials[k] for k in band} == {AIR}
    assert len(loaded.triangle_material) == len(mesh.triangles)


def test_each_material_is_listed_once(loaded: Problem) -> None:
    # Steel, magnet and air; copper is the same model as air.
    assert len(loaded.materials) == len(set(loaded.materials)) == 3


def test_each_coil_side_carries_its_ampere_turns(reference: dict, loaded: Problem) -> None:
    mesh, machine = reference["mesh"], reference["machine"]
    currents = machine.excitation(0.0, 8.0)
    area = mesh.triangle_areas()
    coils = [region for region in reference["geometry"].regions if region.kind == "coil"]
    assert len(coils) == 12
    for region in coils:
        inside = in_region(reference, region.name)
        side = region.coil_side
        total = (loaded.current_density[inside] * area[inside]).sum()
        assert total == pytest.approx(side.sign * side.turns * currents[side.phase], rel=1e-12)
        # Spread evenly over the coil side.
        assert np.ptp(loaded.current_density[inside]) == 0.0


def test_current_flows_only_in_coils(reference: dict, loaded: Problem) -> None:
    in_coil = np.zeros(len(reference["mesh"].triangles), dtype=bool)
    for region in reference["geometry"].regions:
        if region.kind == "coil":
            in_coil |= in_region(reference, region.name)
    assert np.all(loaded.current_density[~in_coil] == 0.0)
    assert np.all(loaded.current_density[in_coil] != 0.0)


def test_the_two_sides_of_a_coil_carry_opposite_currents(reference: dict, loaded: Problem) -> None:
    area = reference["mesh"].triangle_areas()
    for tooth in range(6):
        totals = [
            (loaded.current_density[inside] * area[inside]).sum()
            for inside in (
                in_region(reference, f"coil_{tooth}_cw"),
                in_region(reference, f"coil_{tooth}_ccw"),
            )
        ]
        assert totals[0] == pytest.approx(-totals[1], rel=1e-12)


def test_problem_carries_the_stack_length_and_the_number_of_slices(
    reference: dict, loaded: Problem
) -> None:
    assert loaded.depth == pytest.approx(0.012)  # 12 mm stack
    assert loaded.depth == reference["geometry"].stack_length
    assert loaded.repeats == 6
    assert loaded.repeats == reference["machine"].symmetry().periods


def test_each_phase_is_a_winding(reference: dict, loaded: Problem) -> None:
    mesh = reference["mesh"]
    area = mesh.triangle_areas()
    assert list(loaded.windings) == ["A", "B", "C"]
    for region in reference["geometry"].regions:
        inside = in_region(reference, region.name)
        side = region.coil_side
        for phase, turns in loaded.windings.items():
            if side is not None and side.phase == phase:
                # The turns of the coil side, spread evenly, with its direction.
                assert (turns[inside] * area[inside]).sum() == pytest.approx(side.sign * side.turns)
                assert np.ptp(turns[inside]) == 0.0
            else:
                assert np.all(turns[inside] == 0.0)
    for turns in loaded.windings.values():
        assert np.all(turns[in_region(reference, "band")] == 0.0)
        # As many turns going as returning: each phase has 2 coils of 20
        # turns in the slice of 6 teeth, with two sides each.
        assert (turns * area).sum() == pytest.approx(0.0, abs=1e-9)
        assert (np.abs(turns) * area).sum() == pytest.approx(2 * 2 * 20)


def test_current_density_is_the_windings_times_the_phase_currents(
    reference: dict, loaded: Problem
) -> None:
    currents = reference["machine"].excitation(0.0, 8.0)
    total = sum(loaded.windings[phase] * currents[phase] for phase in "ABC")
    assert np.array_equal(loaded.current_density, total)


def test_windings_do_not_depend_on_the_current(reference: dict, loaded: Problem) -> None:
    idle = build_problem(reference["machine"], reference["mesh"], MATERIALS)
    for phase in "ABC":
        assert np.array_equal(idle.windings[phase], loaded.windings[phase])


def test_the_band_is_the_ring_torque_is_taken_in(reference: dict, loaded: Problem) -> None:
    mesh, geometry = reference["mesh"], reference["geometry"]
    gap = loaded.gap
    assert np.array_equal(gap.triangles, np.flatnonzero(in_region(reference, "band")))
    assert gap.inner_radius == geometry.band_inner_radius
    assert gap.outer_radius == geometry.band_outer_radius
    radius = np.linalg.norm(mesh.nodes[mesh.triangles[gap.triangles]], axis=2)
    assert radius.min() == pytest.approx(gap.inner_radius)
    assert radius.max() == pytest.approx(gap.outer_radius)
    # The magnets of this design are outside the stator.
    assert gap.rotor_outside


def test_a_rotor_inside_the_band_is_recognised(reference: dict) -> None:
    import dataclasses

    geometry = reference["geometry"]
    assert _rotor_is_outside(geometry)
    # The same regions with the two parts changing places: the turning part
    # is then the one inside the band.
    swapped = dataclasses.replace(geometry, stator=geometry.rotor, rotor=geometry.stator)
    assert not _rotor_is_outside(swapped)


def test_no_current_means_no_current_density(reference: dict) -> None:
    problem = build_problem(reference["machine"], reference["mesh"], MATERIALS)
    assert np.all(problem.current_density == 0.0)


def test_current_advance_reaches_the_excitation(reference: dict) -> None:
    machine, mesh = reference["machine"], reference["mesh"]
    shifted = build_problem(machine, mesh, MATERIALS, current=8.0, advance=0.6)
    currents = machine.excitation(0.0, 8.0, 0.6)
    inside = in_region(reference, "coil_0_ccw")
    side = reference["geometry"].region("coil_0_ccw").coil_side
    total = (shifted.current_density[inside] * mesh.triangle_areas()[inside]).sum()
    assert total == pytest.approx(side.sign * side.turns * currents[side.phase], rel=1e-12)


def test_magnets_are_magnetised_along_their_own_direction(reference: dict, loaded: Problem) -> None:
    mesh = reference["mesh"]
    centre = mesh.nodes[mesh.triangles].mean(axis=1)
    magnets = [region for region in reference["geometry"].regions if region.kind == "magnet"]
    assert len(magnets) == 7
    for region in magnets:
        inside = in_region(reference, region.name)
        expected = np.array(
            [region.magnetisation.direction(x, y) for x, y in centre[inside]]
        ) * MAGNET.remanence
        assert loaded.remanence[inside] == pytest.approx(expected, abs=1e-12)
        assert np.linalg.norm(loaded.remanence[inside], axis=1) == pytest.approx(1.2)


def test_neighbouring_magnets_point_opposite_ways(reference: dict, loaded: Problem) -> None:
    mesh = reference["mesh"]
    centre = mesh.nodes[mesh.triangles].mean(axis=1)
    outward = centre / np.linalg.norm(centre, axis=1)[:, None]
    radial = (loaded.remanence * outward).sum(axis=1)
    for j in range(7):
        inside = in_region(reference, f"magnet_{j}")
        assert np.all(np.sign(radial[inside]) == (-1) ** j)


def test_only_magnets_are_magnetised(reference: dict, loaded: Problem) -> None:
    in_magnet = np.zeros(len(reference["mesh"].triangles), dtype=bool)
    for j in range(7):
        in_magnet |= in_region(reference, f"magnet_{j}")
    assert np.all(loaded.remanence[~in_magnet] == 0.0)


def test_radial_magnets_follow_the_radius(reference: dict) -> None:
    from polecraft.core.mesh import build_mesh
    from polecraft.design import design_from_dict, design_to_dict
    from polecraft.machines import machine_for

    data = design_to_dict(reference["machine"].design)
    data["geometry"]["magnet"]["magnetisation"] = "radial"
    machine = machine_for(design_from_dict(data))
    mesh = build_mesh(machine.build_geometry())
    problem = build_problem(machine, mesh, MATERIALS)
    centre = mesh.nodes[mesh.triangles].mean(axis=1)
    outward = centre / np.linalg.norm(centre, axis=1)[:, None]
    inside = mesh.triangle_region == mesh.region_names.index("magnet_1")
    assert problem.remanence[inside] == pytest.approx(-1.2 * outward[inside], abs=1e-12)


def test_the_inner_and_outer_surfaces_are_field_lines(reference: dict, loaded: Problem) -> None:
    mesh, geometry = reference["mesh"], reference["geometry"]
    radius = np.hypot(mesh.nodes[:, 0], mesh.nodes[:, 1])
    on_surface = np.isclose(radius, geometry.inner_radius) | np.isclose(
        radius, geometry.outer_radius
    )
    assert np.array_equal(np.sort(loaded.fixed_nodes), np.flatnonzero(on_surface))
    assert np.all(loaded.fixed_values == 0.0)
    assert radius.min() == pytest.approx(geometry.inner_radius)
    assert radius.max() == pytest.approx(geometry.outer_radius)
    assert 20 < len(loaded.fixed_nodes) < len(mesh.nodes) / 10


def test_air_and_copper_need_not_be_listed(reference: dict) -> None:
    problem = build_problem(
        reference["machine"], reference["mesh"], {"M270-35A": STEEL, "N42SH": MAGNET}
    )
    assert COPPER in problem.materials
    assert AIR in problem.materials


def test_the_callers_copper_replaces_the_usual_one(reference: dict) -> None:
    own = LinearMaterial(0.999991)
    problem = build_problem(
        reference["machine"], reference["mesh"], {**MATERIALS, "copper": own}
    )
    in_coil = in_region(reference, "coil_2_cw")
    assert {problem.materials[k] for k in problem.triangle_material[in_coil]} == {own}
    in_air = in_region(reference, "band")
    assert {problem.materials[k] for k in problem.triangle_material[in_air]} == {AIR}


def test_a_missing_material_is_named(reference: dict) -> None:
    with pytest.raises(ValueError, match="no material model for 'M270-35A'"):
        build_problem(reference["machine"], reference["mesh"], {"N42SH": MAGNET})
    with pytest.raises(ValueError, match="no material model for 'N42SH'"):
        build_problem(reference["machine"], reference["mesh"], {"M270-35A": STEEL})


def test_a_magnet_region_needs_a_magnet_material(reference: dict) -> None:
    with pytest.raises(ValueError, match="'N42SH' .* magnet"):
        build_problem(
            reference["machine"], reference["mesh"],
            {"M270-35A": STEEL, "N42SH": LinearMaterial(1.05)},
        )


def test_a_mesh_of_another_machine_is_rejected(reference: dict) -> None:
    from polecraft.design import load_design
    from polecraft.machines import machine_for

    root = Path(__file__).resolve().parents[2]
    other = machine_for(load_design(root / "designs" / "qdd_outer_12s10p.yaml"))
    with pytest.raises(ValueError, match="mesh does not belong to this machine"):
        build_problem(other, reference["mesh"], MATERIALS)


@pytest.mark.parametrize(
    ("field", "value"),
    [
        (("geometry", "rotor", "outer_diameter_mm"), 94.0),  # larger all over
        (("geometry", "magnet", "thickness_mm"), 3.0),  # same radii, thicker magnets
    ],
)
def test_a_mesh_of_a_machine_with_other_dimensions_is_rejected(
    reference: dict, field: tuple, value: float
) -> None:
    from polecraft.design import design_from_dict, design_to_dict
    from polecraft.machines import machine_for

    data = design_to_dict(reference["machine"].design)
    block = data
    for name in field[:-1]:
        block = block[name]
    assert block[field[-1]] != value
    block[field[-1]] = value
    other = machine_for(design_from_dict(data))
    with pytest.raises(ValueError, match="mesh does not belong to this machine"):
        build_problem(other, reference["mesh"], MATERIALS)


def test_a_mesh_of_the_whole_machine_has_no_coupling() -> None:
    pytest.importorskip("gmsh", reason="meshing needs the optional Gmsh package")
    from polecraft.core.mesh import build_mesh
    from polecraft.design import load_design
    from polecraft.machines import machine_for

    root = Path(__file__).resolve().parents[2]
    machine = machine_for(load_design(root / "designs" / "qdd_outer_12s10p.yaml"))
    mesh = build_mesh(machine.build_geometry(full=True))
    materials = {"M270-35A": STEEL, "N42SH": MAGNET}
    problem = build_problem(machine, mesh, materials, current=5.0)
    assert problem.periodic.shape == (0, 2)
    assert not problem.antiperiodic
    area = mesh.triangle_areas()
    # All twelve coils are there, and the phase currents add up to nothing.
    assert (problem.current_density * area).sum() == pytest.approx(0.0, abs=1e-9)
    assert np.count_nonzero(np.linalg.norm(problem.remanence, axis=1)) > 0


def test_the_problem_holds_the_material_models_themselves(loaded: Problem) -> None:
    # Not reluctivities: nothing is evaluated until the solver asks.
    steel = [m for m in loaded.materials if m == STEEL.stacked(0.95)]
    assert len(steel) == 1
    assert steel[0].solid is STEEL
    assert steel[0].reluctivity(0.0) == pytest.approx(1.0 / (MU0 + 0.95 * 2.0 / 300.0))


# The models the field is solved with: magnet temperature and stacking


@pytest.fixture(scope="module")
def small_design():
    from polecraft.design import load_design

    root = Path(__file__).resolve().parents[2]
    return load_design(root / "designs" / "qdd_outer_12s10p.yaml")  # magnet at 80 C, both 0.95


def with_steel(design, **fields):
    import dataclasses

    return dataclasses.replace(design, steel=dataclasses.replace(design.steel, **fields))


def with_magnet_temperature(design, temperature):
    import dataclasses

    return dataclasses.replace(design, magnet=dataclasses.replace(design.magnet, temperature_C=temperature))


GRADED = Magnet(remanence=1.2, relative_permeability=1.05, remanence_coefficient=-0.0012)


def test_a_magnet_with_a_coefficient_is_taken_to_the_design_temperature(small_design) -> None:
    from polecraft.core.problem import part_materials

    parts = part_materials(small_design, {"N42SH": GRADED})
    for table in (parts.stator, parts.rotor):
        assert table["N42SH"].temperature == 80.0
        assert table["N42SH"].remanence == pytest.approx(1.2 * (1.0 - 0.0012 * 60.0), rel=1e-12)


def test_a_given_magnet_temperature_replaces_the_design_one(small_design) -> None:
    from polecraft.core.problem import part_materials

    parts = part_materials(small_design, {"N42SH": GRADED}, magnet_temperature=120.0)
    assert parts.rotor["N42SH"].remanence == pytest.approx(1.2 * (1.0 - 0.0012 * 100.0), rel=1e-12)


def test_a_design_at_20_c_leaves_the_magnet_as_given(small_design) -> None:
    from polecraft.core.problem import part_materials

    parts = part_materials(with_magnet_temperature(small_design, 20.0), {"N42SH": GRADED})
    assert parts.rotor["N42SH"] is GRADED


def test_a_magnet_at_another_temperature_is_used_as_given(small_design) -> None:
    from polecraft.core.problem import part_materials

    warm = GRADED.at_temperature(60.0)
    assert part_materials(small_design, {"N42SH": warm}).rotor["N42SH"] is warm


def test_a_magnet_without_a_coefficient_warns_and_is_used_as_given(small_design) -> None:
    import warnings

    from polecraft.core.problem import MagnetTemperatureWarning, part_materials

    with pytest.warns(MagnetTemperatureWarning, match="80 C not applied"):
        parts = part_materials(small_design, {"N42SH": MAGNET})
    assert parts.rotor["N42SH"] is MAGNET
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        part_materials(with_magnet_temperature(small_design, 20.0), {"N42SH": MAGNET})


def test_too_hot_for_the_linear_law_is_refused(small_design) -> None:
    from polecraft.core.problem import part_materials

    hot = Magnet(remanence=1.2, remanence_coefficient=-0.01)
    with pytest.raises(ValueError, match="does not hold that far"):
        part_materials(with_magnet_temperature(small_design, 150.0), {"N42SH": hot})


def test_each_part_is_stacked_with_its_own_factor(small_design) -> None:
    from polecraft.core.problem import part_materials

    design = with_steel(small_design, stacking_factor=0.95, rotor_stacking_factor=0.9)
    parts = part_materials(design, {"M270-35A": STEEL})
    assert parts.stator["M270-35A"] == STEEL.stacked(0.95)
    assert parts.rotor["M270-35A"] == STEEL.stacked(0.9)
    assert parts.stator["M270-35A"].solid is STEEL and parts.rotor["M270-35A"].solid is STEEL


@pytest.mark.parametrize(
    ("fields", "stator", "rotor"),
    [
        ({"stator_laminated": False}, 1.0, 0.95),
        ({"rotor_laminated": False}, 0.95, 1.0),
        ({"stator_laminated": False, "rotor_laminated": False}, 1.0, 1.0),
    ],
)
def test_a_part_that_is_not_laminated_is_solid(small_design, fields, stator, rotor) -> None:
    from polecraft.core.problem import part_materials

    parts = part_materials(with_steel(small_design, **fields), {"M270-35A": STEEL})
    for table, factor in ((parts.stator, stator), (parts.rotor, rotor)):
        model = table["M270-35A"]
        assert model is STEEL if factor == 1.0 else model == STEEL.stacked(factor)


def test_a_steel_stacked_already_is_used_as_given(small_design) -> None:
    from polecraft.core.problem import part_materials

    stack = STEEL.stacked(0.9)
    parts = part_materials(small_design, {"M270-35A": stack})
    assert parts.stator["M270-35A"] is stack and parts.rotor["M270-35A"] is stack


def test_a_steel_without_a_stacked_form_is_refused(small_design) -> None:
    from polecraft.core.problem import part_materials

    with pytest.raises(ValueError, match="no stacked form"):
        part_materials(small_design, {"M270-35A": Magnet(remanence=0.0)})


def test_the_problem_uses_the_stacked_steel_and_the_warm_magnet(reference: dict) -> None:
    problem = build_problem(reference["machine"], reference["mesh"], {**MATERIALS, "N42SH": GRADED})
    magnets = [m for m in problem.materials if isinstance(m, Magnet)]
    assert len(magnets) == 1 and magnets[0].temperature == 80.0
    br = np.linalg.norm(problem.remanence, axis=1)
    assert br.max() == pytest.approx(GRADED.at_temperature(80.0).remanence, rel=1e-12)


def test_a_wholly_solid_cold_design_gives_the_old_problem(reference: dict) -> None:
    from polecraft.machines import machine_for

    design = with_magnet_temperature(
        with_steel(reference["machine"].design, stator_laminated=False, rotor_laminated=False), 20.0
    )
    problem = build_problem(machine_for(design), reference["mesh"], MATERIALS, current=8.0)
    assert {m for m in problem.materials} == {STEEL, MAGNET, AIR}
    assert any(m is STEEL for m in problem.materials)


def test_a_uniform_stacked_block_carries_the_mean_flux_density() -> None:
    # B of the stack = k B_steel(H) + (1 - k) mu0 H, at the same H.
    k = 0.93
    stack = STEEL.stacked(k)
    h = np.array([10.0, 300.0, 3000.0, 30000.0])
    b_steel = STEEL.flux_density(h)
    b_stack = k * b_steel + (1.0 - k) * MU0 * h
    assert stack.field_strength(b_stack) == pytest.approx(h, rel=1e-10)


@pytest.mark.parametrize(
    "invalid_label",
    [-1, "upper_bound"],
)
def test_build_problem_rejects_invalid_triangle_region(reference, invalid_label):
    mesh = reference["mesh"]

    if invalid_label == "upper_bound":
        invalid_label = len(mesh.region_names)

    corrupted_regions = mesh.triangle_region.copy()
    corrupted_regions[0] = invalid_label

    corrupted_mesh = replace(
        mesh,
        triangle_region=corrupted_regions,
    )

    with pytest.raises(MeshMismatch, match="invalid labels"):
        build_problem(
            reference["machine"],
            corrupted_mesh,
            MATERIALS,
        )


def test_build_problem_rejects_invalid_air_gap_triangle_region() -> None:
    pytest.importorskip("gmsh", reason="meshing needs the optional Gmsh package")
    from polecraft.core.mesh import build_mesh
    from polecraft.design import load_design
    from polecraft.machines import machine_for

    root = Path(__file__).resolve().parents[2]
    machine = machine_for(load_design(root / "designs" / "qdd_outer_36s42p.yaml"))
    geometry = machine.build_geometry(full=True)
    mesh = build_mesh(geometry)

    gap_label = len(geometry.regions)
    gap_triangles = np.flatnonzero(mesh.triangle_region == gap_label)
    assert len(gap_triangles) > 0

    corrupted_regions = mesh.triangle_region.copy()
    corrupted_regions[gap_triangles[0]] = gap_label + 1

    corrupted_mesh = replace(
        mesh,
        triangle_region=corrupted_regions,
    )

    with pytest.raises(MeshMismatch, match="invalid labels"):
        build_problem(machine, corrupted_mesh, MATERIALS)


def test_build_problem_rejects_wrong_number_of_triangle_region_labels(reference):
    mesh = reference["mesh"]
    corrupted_mesh = replace(
        mesh,
        triangle_region=mesh.triangle_region[:-1].copy(),
    )

    with pytest.raises(MeshMismatch, match="exactly one label per triangle"):
        build_problem(reference["machine"], corrupted_mesh, MATERIALS)


def test_build_problem_rejects_non_integer_triangle_region_labels(reference):
    mesh = reference["mesh"]
    corrupted_mesh = replace(
        mesh,
        triangle_region=mesh.triangle_region.astype(float),
    )

    with pytest.raises(MeshMismatch, match="integer dtype"):
        build_problem(reference["machine"], corrupted_mesh, MATERIALS)


def test_build_problem_accepts_unchanged_valid_mesh(reference):
    problem = build_problem(reference["machine"], reference["mesh"], MATERIALS)

    assert len(problem.triangle_material) == len(reference["mesh"].triangles)
