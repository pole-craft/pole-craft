"""The field problem the solver is given, and how one is built for a machine.

A ``Problem`` holds what the solver needs: a mesh, a material for every
triangle, the current density and magnetisation of every triangle, the nodes
held at a fixed potential and the node pairs that couple the cut edges of a
slice. It also holds what is needed to turn the solved field into results:
the depth of the model, how often it repeats, where the windings are and
where the air gap is. The solver does not look at those.

A problem can be put together by hand from arrays, which is how the solver
is tested, or by ``build_problem`` from a machine and its mesh.

Lengths are in metres. Current density is in A/m2, positive out of the plane,
and magnetisation is the remanence vector in tesla.
"""

from __future__ import annotations

import functools
import math
import warnings
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Mapping, Sequence

import numpy as np
from numpy.typing import ArrayLike, NDArray

from polecraft.core.materials import AIR, COPPER, REFERENCE_TEMPERATURE, Magnet, Material
from polecraft.core.mesh import validate_triangle_regions

if TYPE_CHECKING:
    from polecraft.design import Design
    from polecraft.core.geometry import Geometry
    from polecraft.core.mesh import Mesh
    from polecraft.machines.base import Machine

# Materials every machine has, unless the caller gives its own.
USUAL = {"air": AIR, "copper": COPPER}


class MeshMismatch(ValueError):
    """The regions of a mesh are not those of the machine it is used with."""


class MagnetTemperatureWarning(UserWarning):
    """The design's magnet temperature could not be applied to the magnet given."""


@dataclass(frozen=True)
class PartMaterials:
    """The models the field is solved with, by grade name, for each part.

    The steel of each part is a stack with that part's stacking factor and
    the magnet is at the design's temperature (see ``part_materials``).
    """

    stator: dict[str, Material]
    rotor: dict[str, Material]


@functools.lru_cache(maxsize=64)
def _stacked(model: Material, factor: float) -> Material:
    # One model for each steel and factor, so a run of solves shares it.
    return model.stacked(factor)  # type: ignore[attr-defined]


@functools.lru_cache(maxsize=64)
def _warmed(magnet: Magnet, temperature: float) -> Magnet:
    return magnet.at_temperature(temperature)


def part_materials(
    design: Design,
    materials: Mapping[str, Material],
    magnet_temperature: float | None = None,
) -> PartMaterials:
    """The models of a design's stator and rotor as the field solve uses them.

    ``materials`` maps grade names to models as a library gives them: steel
    solid, magnet at 20 C. The steel of the stator and of the rotor is
    stacked with the part's stacking factor from the design file (1 for a
    part that is not laminated, which leaves the model as given). A model
    that is a stack already is used as given.

    The magnet is taken to ``magnet_temperature`` in degrees Celsius, the
    design's ``magnet.temperature_C`` if not given, when it is at 20 C and
    has a temperature coefficient. A magnet at another temperature is used
    as given. A magnet at 20 C without a coefficient is used as given too,
    with a ``MagnetTemperatureWarning`` unless the temperature is 20 C.

    Raises ValueError for a steel model that has no stacked form.
    """
    known = {**USUAL, **materials}
    grade = design.magnet.material
    temperature = design.magnet.temperature_C if magnet_temperature is None else magnet_temperature
    magnet = known.get(grade)
    if isinstance(magnet, Magnet) and magnet.temperature == REFERENCE_TEMPERATURE:
        if temperature != REFERENCE_TEMPERATURE:
            if magnet.remanence_coefficient is not None:
                known[grade] = _warmed(magnet, float(temperature))
            else:
                warnings.warn(
                    f"magnet temperature {temperature:g} C not applied: the model of '{grade}' "
                    "has no temperature coefficient, so the field is that of the magnet as given",
                    MagnetTemperatureWarning,
                    stacklevel=3,
                )

    def stacked(name: str, factor: float) -> dict[str, Material]:
        part = dict(known)
        model = part.get(name)
        if model is None or factor == 1.0 or getattr(model, "stacking", 1.0) != 1.0:
            return part
        if not hasattr(model, "stacked"):
            raise ValueError(
                f"'{name}' is the steel of a laminated part, but its model "
                f"({type(model).__name__}) has no stacked form"
            )
        part[name] = _stacked(model, float(factor))
        return part

    steel = design.steel
    return PartMaterials(
        stator=stacked(steel.stator, steel.stator_factor),
        rotor=stacked(steel.rotor, steel.rotor_factor),
    )


@dataclass(frozen=True, eq=False)
class Gap:
    """A ring of air between the fixed and the turning part, to take torque in.

    The triangles fill the ring between the two radii, all the way round the
    model.
    """

    triangles: NDArray[np.intp]  # numbers of the triangles in the ring
    inner_radius: float  # metres
    outer_radius: float
    rotor_outside: bool = False  # the turning part is the one outside the ring

    def __post_init__(self) -> None:
        triangles = _whole_numbers(self.triangles, "gap triangles").ravel()
        if not (
            math.isfinite(self.inner_radius)
            and math.isfinite(self.outer_radius)
            and 0.0 < self.inner_radius < self.outer_radius
        ):
            raise ValueError(
                "gap radii must be positive, the inner one smaller: "
                f"got {self.inner_radius} and {self.outer_radius}"
            )
        if triangles.size == 0:
            raise ValueError("a gap needs at least one triangle")
        if np.unique(triangles).size != triangles.size:
            raise ValueError("a gap triangle is listed twice, which would count its torque twice")
        object.__setattr__(self, "triangles", triangles)
        object.__setattr__(self, "rotor_outside", bool(self.rotor_outside))


@dataclass(frozen=True, eq=False)
class Problem:
    """One magnetic field problem on a triangle mesh.

    Only ``nodes``, ``triangles``, ``materials`` and the fixed nodes have to
    be given. Left out, the triangles all take the first material, there is
    no current, no magnetisation and no coupling, and the fixed nodes are
    held at zero. A single current density, remanence vector or fixed value
    stands for all triangles or fixed nodes. A magnetised triangle needs a
    linear material; the solver refuses it otherwise.

    The last four fields are for results. ``depth`` is the length along the
    axis that the model stands for, and ``repeats`` how many times the
    meshed part occurs in the whole machine. ``windings`` gives, for each
    winding by name, the turns per square metre in every triangle, with the
    sign of the direction a positive current flows in; ``gap`` is the ring
    torque is taken in.
    """

    nodes: NDArray[np.float64]  # (n, 2) positions in metres
    triangles: NDArray[np.intp]  # (m, 3) node numbers
    materials: tuple[Material, ...]
    triangle_material: NDArray[np.intp] = None  # (m,) index into materials
    current_density: NDArray[np.float64] = None  # (m,) A/m2, positive out of the plane
    remanence: NDArray[np.float64] = None  # (m, 2) Br in tesla, zero outside magnets
    fixed_nodes: NDArray[np.intp] = ()  # (k,) nodes held at a potential
    fixed_values: NDArray[np.float64] = 0.0  # (k,) their potential in Wb/m
    periodic: NDArray[np.intp] = None  # (p, 2) node pairs: copy, original
    antiperiodic: bool = False  # a copy takes the opposite of its original
    depth: float = 1.0  # metres along the axis
    repeats: int = 1  # times the meshed part occurs in the whole machine
    windings: Mapping[str, NDArray[np.float64]] = field(default_factory=dict)  # turns/m2, (m,) each
    gap: Gap | None = None

    def __post_init__(self) -> None:
        nodes = np.array(self.nodes, dtype=float)
        if nodes.ndim != 2 or nodes.shape[1] != 2:
            raise ValueError(f"nodes must be an (n, 2) array of positions, not {nodes.shape}")
        triangles = _whole_numbers(self.triangles, "triangles")
        if triangles.ndim != 2 or triangles.shape[1] != 3:
            raise ValueError(
                f"triangles must be an (m, 3) array of node numbers, not {triangles.shape}"
            )
        _check_nodes(triangles, len(nodes), "a triangle")
        count = len(triangles)

        materials = tuple(self.materials)
        if not materials:
            raise ValueError("a problem needs at least one material")
        if self.triangle_material is None:
            material = np.zeros(count, dtype=np.intp)
        else:
            material = _whole_numbers(self.triangle_material, "triangle_material")
            if material.shape != (count,):
                raise ValueError(
                    f"there must be one material per triangle ({count}), not {material.shape}"
                )
            wrong = material[(material < 0) | (material >= len(materials))]
            if wrong.size:
                raise ValueError(
                    f"a triangle names material {wrong[0]}, but there are materials "
                    f"0 to {len(materials) - 1}"
                )

        density = _per_triangle(self.current_density, (count,), "current density")
        remanence = _per_triangle(self.remanence, (count, 2), "remanence")

        fixed = _whole_numbers(self.fixed_nodes, "fixed_nodes").ravel()
        _check_nodes(fixed, len(nodes), "fixed_nodes")
        values = np.array(self.fixed_values, dtype=float)
        if values.ndim == 0:
            values = np.full(fixed.size, float(values))
        elif values.shape != (fixed.size,):
            raise ValueError(
                f"fixed values must be one value, or one per fixed node ({fixed.size}), "
                f"not {values.shape}"
            )

        if self.periodic is None or np.size(self.periodic) == 0:
            pairs = np.zeros((0, 2), dtype=np.intp)
        else:
            pairs = _whole_numbers(self.periodic, "periodic")
            if pairs.ndim != 2 or pairs.shape[1] != 2:
                raise ValueError(
                    f"periodic must be pairs of node numbers, shape (p, 2), not {pairs.shape}"
                )
            _check_nodes(pairs, len(nodes), "periodic")

        if not (math.isfinite(self.depth) and self.depth > 0.0):
            raise ValueError(f"depth must be a positive length in metres, not {self.depth}")
        if isinstance(self.repeats, bool) or not isinstance(self.repeats, (int, np.integer)):
            raise ValueError(f"repeats must be a whole number, not {self.repeats!r}")
        if self.repeats < 1:
            raise ValueError(f"repeats must be at least 1, not {self.repeats}")
        windings = {
            str(name): _per_triangle(turns, (count,), f"winding '{name}'")
            for name, turns in dict(self.windings).items()
        }
        if self.gap is not None:
            if not isinstance(self.gap, Gap):
                raise ValueError("gap must be a Gap")
            wrong = self.gap.triangles[(self.gap.triangles < 0) | (self.gap.triangles >= count)]
            if wrong.size:
                raise ValueError(
                    f"the gap names triangle {wrong[0]}, but there are triangles 0 to {count - 1}"
                )

        for name, value in (
            ("depth", float(self.depth)),
            ("repeats", int(self.repeats)),
            ("windings", windings),
            ("nodes", nodes),
            ("triangles", triangles),
            ("materials", materials),
            ("triangle_material", material),
            ("current_density", density),
            ("remanence", remanence),
            ("fixed_nodes", fixed),
            ("fixed_values", values),
            ("periodic", pairs),
            ("antiperiodic", bool(self.antiperiodic)),
        ):
            object.__setattr__(self, name, value)


def _whole_numbers(values: ArrayLike, name: str) -> NDArray[np.intp]:
    array = np.asarray(values)
    if array.size and not np.issubdtype(array.dtype, np.integer):
        raise ValueError(f"{name} must hold whole numbers")
    return array.astype(np.intp)


def _check_nodes(numbers: NDArray[np.intp], count: int, name: str) -> None:
    wrong = numbers[(numbers < 0) | (numbers >= count)]
    if wrong.size:
        raise ValueError(f"{name} names node {wrong.flat[0]}, but there are nodes 0 to {count - 1}")


def _per_triangle(values: ArrayLike | None, shape: tuple[int, ...], name: str) -> NDArray:
    """One value for every triangle, from nothing, one value or a full array."""
    if values is None:
        return np.zeros(shape)
    array = np.array(values, dtype=float)
    if array.shape == shape[1:]:
        array = np.broadcast_to(array, shape).copy()
    if array.shape != shape:
        raise ValueError(f"{name} must have shape {shape} or {shape[1:]}, not {array.shape}")
    if not np.all(np.isfinite(array)):
        raise ValueError(f"{name} must be finite numbers")
    return array


def build_problem(
    machine: Machine,
    mesh: Mesh,
    materials: Mapping[str, Material],
    current: float = 0.0,
    advance: float = 0.0,
    magnet_temperature: float | None = None,
) -> Problem:
    """The field problem of a machine on its mesh, at the mesh's rotor angle.

    ``mesh`` is the mesh of the machine's repeating slice or of the whole
    machine, as made by ``build_mesh`` or turned to a rotor angle by
    ``polecraft.core.motion.rotate``. ``materials`` maps the grade names used in the design (steel,
    magnet) to their models; a magnet grade needs a ``Magnet``. Air and
    copper are known already. ``current`` is the peak phase current in
    amperes and ``advance`` its angle ahead of the back-EMF in electrical
    radians, both as in ``Machine.excitation``, which is asked for the
    currents at the mesh's rotor angle.

    The models are those of ``part_materials``: the steel of each part
    stacked with its stacking factor from the design file, and the magnet
    at the design's temperature (or at ``magnet_temperature`` in degrees
    Celsius), so ``materials`` holds models as a library gives them.

    Each coil side carries its turns times its phase current, spread evenly
    over its area. Each magnet is magnetised to its grade's remanence along
    its own direction, which turns with the rotor. The inner and outer surfaces of the machine are field
    lines (potential 0): no flux leaves the iron there. The cut edges of a
    slice are coupled as the mesh says.

    For results, the problem also carries the stack length, the number of
    slices in the machine, one winding per phase (all coils of a phase in
    series), and the band of air between stator and rotor as the ring to
    take torque in.

    Only what the machine contract offers is used: the regions from
    ``build_geometry`` and the phase currents from ``excitation``.
    """
    geometry = _geometry_of(machine, mesh)
    parts = part_materials(machine.design, materials, magnet_temperature)
    known = parts.stator
    models: list[Material] = []
    triangle_material = np.zeros(len(mesh.triangles), dtype=np.intp)
    density = np.zeros(len(mesh.triangles))
    remanence = np.zeros((len(mesh.triangles), 2))
    windings: dict[str, NDArray[np.float64]] = {}

    def index_of(name: str) -> int:
        if name not in known:
            raise ValueError(f"no material model for '{name}'")
        model = known[name]
        if model not in models:
            models.append(model)
        return models.index(model)

    air = index_of("air")
    triangle_material[:] = air  # the band, which is no region, is air
    phase_currents = machine.excitation(mesh.rotor_angle, current, advance)
    area = mesh.triangle_areas()
    centre = mesh.nodes[mesh.triangles].mean(axis=1)

    for number, region in enumerate(geometry.regions):
        inside = mesh.triangle_region == number
        known = parts.stator if number < len(geometry.stator) else parts.rotor
        triangle_material[inside] = index_of(region.material)
        if region.coil_side is not None:
            side = region.coil_side
            turns = windings.setdefault(side.phase, np.zeros(len(mesh.triangles)))
            turns[inside] = side.sign * side.turns / area[inside].sum()
            density[inside] = turns[inside] * phase_currents[side.phase]
        if region.magnetisation is not None:
            grade = known[region.material]
            if not isinstance(grade, Magnet):
                raise ValueError(
                    f"'{region.material}' is the grade of {region.name}, "
                    "so its model must be a magnet"
                )
            # Only the rotor's regions have been turned with the mesh.
            turn = mesh.rotor_turn if number >= len(geometry.stator) else 0.0
            remanence[inside] = grade.remanence * _directions(
                region.magnetisation, centre[inside], turn
            )

    radius = np.hypot(mesh.nodes[:, 0], mesh.nodes[:, 1])
    on_surface = np.isclose(radius, geometry.inner_radius) | np.isclose(
        radius, geometry.outer_radius
    )
    return Problem(
        nodes=mesh.nodes,
        triangles=mesh.triangles,
        materials=tuple(models),
        triangle_material=triangle_material,
        current_density=density,
        remanence=remanence,
        fixed_nodes=np.flatnonzero(on_surface),
        fixed_values=0.0,
        periodic=mesh.periodic,
        antiperiodic=mesh.antiperiodic,
        depth=geometry.stack_length,
        repeats=round(2.0 * math.pi / geometry.span_angle),
        windings={phase: windings[phase] for phase in sorted(windings)},
        gap=Gap(
            triangles=np.flatnonzero(mesh.triangle_region == len(geometry.regions)),
            inner_radius=geometry.band_inner_radius,
            outer_radius=geometry.band_outer_radius,
            rotor_outside=_rotor_is_outside(geometry),
        ),
    )


# Meshed and exact region areas differ by the chords that stand in for arcs,
# under 1 % on any usable mesh. More than this and the mesh is of another
# machine.
AREA_MISMATCH = 0.03


def _geometry_of(machine: Machine, mesh: Mesh) -> Geometry:
    """The machine's geometry that the mesh was made from: slice or whole.

    The regions must have the machine's names, radii and areas. That catches
    a mesh of another design; it cannot tell two designs apart that differ
    by less than a few percent in every region.
    """
    try:
        validate_triangle_regions(mesh)
    except ValueError as error:
        raise MeshMismatch(str(error)) from error

    names: Sequence[str] = mesh.region_names[:-1]  # the last name is the band
    radius = np.hypot(mesh.nodes[:, 0], mesh.nodes[:, 1])
    for full in (False, True):
        geometry = machine.build_geometry(full=full)
        if tuple(region.name for region in geometry.regions) != tuple(names):
            continue
        exact = np.array([region.area() for region in geometry.regions])
        meshed = np.bincount(
            mesh.triangle_region, weights=mesh.triangle_areas(), minlength=len(exact) + 1
        )[: len(exact)]
        if (
            np.isclose(radius.min(), geometry.inner_radius)
            and np.isclose(radius.max(), geometry.outer_radius)
            and np.all(np.abs(meshed - exact) <= AREA_MISMATCH * exact)
        ):
            return geometry
    raise MeshMismatch("the mesh does not belong to this machine: its regions are not the machine's")


def _rotor_is_outside(geometry: Geometry) -> bool:
    """Whether the rotor regions lie outside the band, not inside it."""
    x, y = geometry.rotor[0].boundary[0].start
    return math.hypot(x, y) > 0.5 * (geometry.band_inner_radius + geometry.band_outer_radius)


def _directions(
    magnetisation: object, points: NDArray[np.float64], turn: float = 0.0
) -> NDArray[np.float64]:
    """Unit vectors of a magnetisation at many points, shape (k, 2).

    ``points`` are where the triangles are now, and ``turn`` the angle in
    radians their region has been turned by since its geometry was built.
    """
    if magnetisation.pattern == "parallel":
        angle = np.full(len(points), magnetisation.axis_angle + turn)
    else:
        angle = np.arctan2(points[:, 1], points[:, 0])
    return magnetisation.polarity * np.column_stack([np.cos(angle), np.sin(angle)])
