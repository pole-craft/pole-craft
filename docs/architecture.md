# Architecture

How Pole-Craft fits together, for anyone who wants to read or change the
code. It can be ahead of the latest release.

A design file is loaded, turned into geometry, meshed and solved, with steel
that saturates, at any rotor angle. Studies over many solves give the figures
of a motor. What is not built yet: a real magnet grade, and built-in machines
other than the outer- and inner-rotor ones. See
[limitations.md](limitations.md).

## From design file to results

```
design file (YAML)
   |  polecraft/design.py        load and check
   v
Design
   |  polecraft/machines/        the machine for the design's type
   v
Machine
   |  build_geometry()           regions, in metres
   v
Geometry
   |  polecraft/core/mesh.py     triangles (needs Gmsh)
   v
Mesh
   |  polecraft/core/motion.py   turn the rotor
   v
Mesh
   |  polecraft/core/problem.py  materials, currents, magnets, boundaries
   v
Problem
   |  polecraft/core/solver.py   field solve
   v
Solution                         potential and flux density
   |  polecraft/core/post.py     torque, flux linkage
   v
results
```

1. `polecraft/design.py` reads a YAML file such as
   `designs/qdd_outer_36s42p.yaml` into a `Design`. Every mistake in the
   file is reported with the path of its field, through
   `polecraft/validation.py`. The part of the file that depends on the
   machine type, the `geometry` block, is read by that machine's own
   parameter class.
2. `machine_for` in `polecraft/machines/__init__.py` returns the machine for
   the design. Its `build_geometry` gives a `Geometry`
   (`polecraft/core/geometry.py`): closed regions of steel, air, coil and
   magnet, for the slice of the machine that repeats or for the whole
   machine. `polecraft/core/winding.py` works out that slice and which
   phase each coil belongs to.
3. `build_mesh` in `polecraft/core/mesh.py` meshes the regions with
   triangles and returns plain arrays. It also lists the node pairs on the
   two cut edges of a slice, and whether the field repeats there
   unchanged or with its sign reversed. `rotate` in
   `polecraft/core/motion.py` turns the rotor of a mesh.
4. `build_problem` in `polecraft/core/problem.py` puts a material (steel
   stacked, magnet at temperature, per the design file), a current
   density and a magnetisation on every triangle, and fixes the potential
   on the inner and outer surface.
5. `solve` in `polecraft/core/solver.py` solves for the vector potential by
   Newton iteration and returns the potential, the flux density in every
   triangle and a record of the iteration.
6. `torque` and `flux_linkage` in `polecraft/core/post.py` take the problem
   and its solution and give the torque on the rotor and the flux linked by
   each phase, for the whole machine.

The commands are in `polecraft/cli.py`: `polecraft mesh` runs steps 1 to 3,
`polecraft solve` all six with stand-in materials, `polecraft report` runs
studies and writes a report, and `polecraft animate` draws the field as the
rotor turns. Pictures are drawn by `polecraft/plot.py`.
`polecraft/timing.py` times the stages of a run, and
`polecraft/benchmark.py` times a machine section by section.

## What each package does

**`polecraft/core/`** is the part that knows nothing about motor types. It
works with regions, materials, coils and magnets only.

- `polecraft/core/geometry.py`: regions and their outlines.
- `polecraft/core/winding.py`: the repeating slice, the coil layout of a
  tooth-wound three-phase winding and its winding factor, and its slot
  fill, turn length, resistance and end-turn inductance.
- `polecraft/core/mesh.py`: the mesher, the only module that uses Gmsh. The
  thin band of air between stator and rotor is built here, not by Gmsh.
- `polecraft/core/motion.py`: turning the rotor, joining only the band
  again, and stepping through rotor angles with warm starts.
- `polecraft/core/materials.py`: reluctivity against flux density, from a
  BH table or a formula, and magnets. Material files are in
  `polecraft/data/materials/`, one per steel, magnet or conductor;
 
- `polecraft/core/problem.py`: the `Problem` the solver is given, built for
  a machine or by hand for solver tests. It also says where the
  windings and the air gap are.
- `polecraft/core/solver.py`: the field solve. It takes a `Problem` and
  nothing else.
- `polecraft/core/compute.py`: the heavy arithmetic. The solver hands its
  sparse linear systems to it by the name of a solver, so that a faster one
  can be added in one place. SciPy's solver is the default. PARDISO, when
  named, and a GPU, for batches it does faster, are optional.
- `polecraft/core/post.py`: results from a solved field. Torque comes from
  the Maxwell stress in the band of air between stator and rotor, and flux
  linkage from the potential over the coil sides. It also gives the gap,
  steel and magnet flux density and the core-loss density.

**`polecraft/femm.py`** writes the same model as a script for FEMM, a
separate field program. It is how the solver is checked: the package never
runs FEMM. The stored results are in `tests/data/femm/`, the comparisons in
`tests/benchmark_suite.py`, those with published motors in
`tests/published_suite.py`, and one with a measured motor in
`tests/studies/test_u8_comparison.py`. Scripts in `benchmarks/` write the
result pages.

**`polecraft/machines/`** holds one module per machine type, and the
contract they follow in `polecraft/machines/base.py`. The machines are
`qdd_outer` (`polecraft/machines/qdd_outer.py`) and `qdd_inner`
(`polecraft/machines/qdd_inner.py`). The table that
maps a design file's `type` to a machine is in
`polecraft/machines/__init__.py`, the only place where a machine type is
named. Other installed packages can add types (see below).

**`polecraft/studies/`** holds the calculations built on the field, one
module each: cogging, back-EMF, loaded torque, inductance, copper and core loss,
flux map, torque-speed, efficiency, saturation, demagnetisation,
mechanical, end effect, stall heating, sweeps, reports and animation.

Three rules keep these apart:

- `polecraft.core` never names a machine type. Where it needs a machine,
  it uses it only through the contract below.
- `polecraft.studies` never names a machine type.
- Designs and materials are data, not code: a new design is a file in
  `designs/`, and a new material is a file in `polecraft/data/materials/`.

## The machine contract

Every machine is a subclass of `Machine` in `polecraft/machines/base.py`. It
holds its `design`, whose slots, poles, winding and materials the core reads,
and offers five things:

- `parameters()`: the dimensions that define the machine, as read from the
  design file.
- `build_geometry()`: the regions of the repeating slice or of the whole
  machine, each with its material, and for coils and magnets their phase,
  direction and magnetisation.
- `excitation()`: the phase currents for a rotor angle, a peak current and
  a current advance.
- `symmetry()`: the smallest slice of the machine that repeats, and whether
  the next slice has the field reversed.
- `coil_shape()`: the size of a tooth coil, for slot fill and resistance.

The conventions that go with them (which tooth and which magnet sit on the
x axis, which way positive current flows, which way a magnet with positive
polarity points) are stated in the docstrings of that module and of
`polecraft/core/geometry.py`.

## Units

A design file is in the units an engineer types: millimetres, degrees and
degrees Celsius, with the unit in the field name, as in `air_gap_mm`.

Geometry and field quantities in `polecraft/core/` are in SI: metres,
radians, tesla, amperes. The few values kept in degrees for reporting say
so in their name, as in `angle_deg`; temperatures stay in degrees Celsius. Values from a design file are converted
only through `polecraft/units.py`, mostly where a machine builds its
geometry.

Fields are per metre of depth in the solver. The stack length goes into the
problem as its depth, and the results (flux linkage, torque) are scaled by
it and by the number of slices in the machine.

## Adding a machine

1. Write a parameter class for the machine's `geometry` block, as a frozen
   dataclass, so that designs can be compared and written back out. It
   needs a `from_section` class method that reads the fields, and a `check`
   method that reports dimensions that do not fit together. See
   `QddOuterParameters` in `polecraft/machines/qdd_outer.py`.
2. Write a subclass of `Machine`, set its `Parameters` to that class, and
   implement `build_geometry`. Convert to SI there. `excitation` and
   `symmetry` come from the base class and suit a three-phase winding with
   a coil on every tooth; override them for anything else. Implement
   `coil_shape` too: the report and the studies of the winding need it.
3. Add the machine to the table in `polecraft/machines/__init__.py`.
4. Add a design file to `designs/` and tests under `tests/machines/`. The
   tests for the outer-rotor machine show what to check: region areas
   against hand formulas, regions that tile the slice without overlap, and
   the sign conventions.
5. Name the new module and type in this document, and update the two tests
   that list the machine types and the example designs:
   `tests/machines/test_machine_contract.py` and `tests/test_cli.py`.

Nothing in `polecraft/core/` should need to change. If it does, the contract
is missing something: raise an issue first.

A machine can also live in a package of its own. Do steps 1 and 2 there and
name the class in that package's `pyproject.toml`:

```
[project.entry-points."polecraft.machines"]
my_motor = "my_package.my_module:MyMotor"
```

Then `type: my_motor` works in a design file. Built-in names cannot be
replaced, and a class that breaks the contract is refused.
The end-effect study also reads `air_gap_mm` and `magnet.thickness_mm` from
the parameters.

## Out of scope

- Thermal simulation.
- A graphical interface.
- Three-dimensional field solving inside this package. A check against an
  external 3D solver is planned for later.
- Gear tooth strength and gear life.
- Replacing a general-purpose finite-element package.
