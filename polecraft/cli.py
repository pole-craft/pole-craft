"""The ``polecraft`` command."""

from __future__ import annotations

import argparse
import math
import sys
import warnings
from pathlib import Path
from typing import Any, Sequence

from polecraft import __version__
from polecraft.design import REPORT_FORMATS, Design, Report, load_design
from polecraft.machines import machine_for
from polecraft.timing import Timings
from polecraft.validation import DesignError, warning_text

# Added to the help of every command that meshes. Such a command also calls
# require_gmsh() before anything else.
GMSH_NOTE = 'Needs Gmsh: pip install "polecraft[mesh]"'

# What the solve command uses until it takes a design's materials from the
# material library: a steel curve made from a formula, and a magnet given by
# two numbers.
STAND_IN_STEEL = "generic_35A_placeholder"
STAND_IN_REMANENCE = 1.2  # tesla
STAND_IN_PERMEABILITY = 1.05

# What the report command solves with when the material library has no entry
# for a grade the design names. They are marked as placeholders in the
# library, so the report says the results are not those of a real motor.
PLACEHOLDER_STEEL = "generic_35A_placeholder"
PLACEHOLDER_MAGNET = "generic_NdFeB_placeholder"
# Rotor angles in an electrical cycle for the report's torque and back-EMF:
# fewer than 24 lets the torque's 12th harmonic alias into the mean.
REPORT_POINTS = 24


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="polecraft", description="Design and simulation tool for QDD motors."
    )
    parser.add_argument("--version", action="version", version=f"polecraft {__version__}")
    commands = parser.add_subparsers(dest="command", required=True)

    mesh = commands.add_parser(
        "mesh", help="mesh a design and save a picture of it (needs Gmsh)",
        description="Build the geometry of a design, mesh it and save a coloured picture. "
        + GMSH_NOTE,
    )
    mesh.add_argument("design", type=Path, help="design file (YAML)")
    mesh.add_argument(
        "-o", "--output", type=Path,
        help="picture to write; .png, .svg or .pdf (default: <design name>_mesh.png)",
    )
    mesh.add_argument(
        "--full", action="store_true",
        help="mesh the whole machine, not only the slice that repeats",
    )
    mesh.add_argument(
        "--size", type=float, default=1.0,
        help="scale of the triangles; 0.5 halves their edges (default: 1)",
    )

    solve = commands.add_parser(
        "solve", help="solve the field of a design and save a picture of it (needs Gmsh)",
        description="Mesh a design, solve its magnetic field at rotor angle 0, print torque and "
        "flux linkage and save a picture of the field. It does not use the material library "
        "yet: the steel and the magnet are stand-ins, so the numbers show how the tool "
        "behaves, not how the motor performs. " + GMSH_NOTE,
    )
    solve.add_argument("design", type=Path, help="design file (YAML)")
    solve.add_argument(
        "-o", "--output", type=Path,
        help="picture to write; .png, .svg or .pdf (default: <design name>_field.png)",
    )
    solve.add_argument(
        "--current", type=float, default=0.0,
        help="peak phase current in amperes (default: 0, magnets only)",
    )
    solve.add_argument(
        "--advance", type=float, default=0.0,
        help="angle of the current ahead of the back-EMF, in electrical degrees (default: 0)",
    )
    solve.add_argument(
        "--full", action="store_true",
        help="solve the whole machine, not only the slice that repeats",
    )
    solve.add_argument(
        "--size", type=float, default=1.0,
        help="scale of the triangles; 0.5 halves their edges (default: 1)",
    )
    solve.add_argument(
        "--solver", help="sparse solver to use (default: superlu); see polecraft.core.compute",
    )
    solve.add_argument(
        "--remanence", type=float, default=STAND_IN_REMANENCE,
        help=f"remanence of the stand-in magnet in tesla (default: {STAND_IN_REMANENCE})",
    )

    report = commands.add_parser(
        "report", help="write a report of a design's performance, as Markdown or PDF (needs Gmsh)",
        description="Mesh a design, compute its torque, back-EMF constant, inductance, resistance "
        "and copper loss, check its magnets for demagnetisation, and write a one-page report "
        "with a picture of the field. Materials come from the material library; a grade it does "
        "not hold is replaced by a library placeholder, and the report says so. The format and "
        "folder can be set in the design file's report group; the options here win over it. "
        + GMSH_NOTE,
    )
    report.add_argument("design", type=Path, help="design file (YAML)")
    report.add_argument(
        "--current", type=float, required=True, help="peak phase current in amperes",
    )
    report.add_argument(
        "--advance", type=float, default=0.0,
        help="angle of the current ahead of the back-EMF, in electrical degrees (default: 0)",
    )
    report.add_argument(
        "--format", choices=REPORT_FORMATS,
        help="md or pdf (default: the design file's report.format, else md)",
    )
    report.add_argument(
        "-o", "--output", type=Path,
        help="report to write, .md or .pdf (default: <design name>_report.<format> in the design "
        "file's report.path folder, else in the current folder)",
    )
    report.add_argument(
        "--size", type=float, default=1.0,
        help="scale of the triangles; 0.5 halves their edges (default: 1)",
    )
    report.add_argument(
        "--solver", help="sparse solver to use (default: superlu); see polecraft.core.compute",
    )

    animate = commands.add_parser(
        "animate", help="save an animation of the field as the rotor turns, GIF or MP4 (needs Gmsh)",
        description="Mesh a design, solve its field at a series of rotor angles with the phase "
        "currents following the rotor, and join the pictures into a GIF, or an MP4 if ffmpeg is "
        "installed. Every frame has the same colour scale and view. Materials come from the "
        "material library; a grade it does not hold is replaced by a library placeholder. "
        + GMSH_NOTE,
    )
    animate.add_argument("design", type=Path, help="design file (YAML)")
    animate.add_argument(
        "-o", "--output", type=Path,
        help="animation to write, .gif or .mp4 (default: <design name>_animation.gif)",
    )
    animate.add_argument(
        "--current", type=float, default=0.0,
        help="peak phase current in amperes (default: 0, magnets only)",
    )
    animate.add_argument(
        "--advance", type=float, default=0.0,
        help="angle of the current ahead of the back-EMF, in electrical degrees (default: 0)",
    )
    animate.add_argument("--frames", type=int, default=24, help="number of frames (default: 24)")
    animate.add_argument(
        "--start", type=float, default=0.0, help="rotor angle of the first frame, degrees (default: 0)",
    )
    animate.add_argument(
        "--span", type=float,
        help="rotor angle the frames cover, mechanical degrees (default: one electrical cycle)",
    )
    animate.add_argument("--fps", type=float, default=12.0, help="frames a second (default: 12)")
    animate.add_argument(
        "--workers", type=int, default=1,
        help="processes drawing frames at once (default: 1)",
    )
    animate.add_argument(
        "--full", action="store_true",
        help="show the whole machine, not only the slice that repeats",
    )
    animate.add_argument(
        "--waveforms", action="store_true",
        help="draw the phase back-EMFs and the torque under each frame (needs --rpm)",
    )
    animate.add_argument(
        "--rpm", type=float, help="rotor speed for the back-EMF of --waveforms, in rpm",
    )
    animate.add_argument(
        "--sweep", choices=("current", "advance"),
        help="hold the rotor at --start and step the current (from --current) or the advance "
        "(from --advance) to --to, instead of turning the rotor",
    )
    animate.add_argument(
        "--to", type=float, help="last value of --sweep: amperes peak, or electrical degrees",
    )
    animate.add_argument(
        "--size", type=float, default=1.0,
        help="scale of the triangles; 0.5 halves their edges (default: 1)",
    )
    animate.add_argument(
        "--solver", help="sparse solver to use (default: superlu); see polecraft.core.compute",
    )
    return parser


def report_target(
    design_path: Path, report: Report | None, format: str | None, output: Path | None
) -> Path:
    """The file the report command writes.

    ``output`` wins, then ``format`` over the design file's ``report``
    group. Without an output the name is ``<design name>_report.<format>``,
    in the group's folder (relative to the design file's folder) or else in
    the current folder. Raises ValueError if the output's file type is not a
    report format or disagrees with ``format``.
    """
    if output is not None:
        suffix = output.suffix.lower()
        if suffix not in tuple(f".{name}" for name in REPORT_FORMATS):
            raise ValueError(f"{output}: the report must end in .md or .pdf")
        if format is not None and suffix != f".{format}":
            raise ValueError(f"--format {format}, but the output {output} ends in {output.suffix}")
        return output
    chosen = format or (report.format if report is not None else "md")
    name = Path(f"{design_path.stem}_report.{chosen}")
    if report is None or report.path is None:
        return name
    return design_path.parent / report.path / name  # an absolute path replaces the folder


def _mesh(arguments: argparse.Namespace) -> int:
    timings = Timings()
    # Imported here so that other commands start without loading Matplotlib.
    # Gmsh comes first: without it nothing below is of use, so say so at once.
    with timings.stage("load libraries"):
        from polecraft.core.mesh import build_mesh, require_gmsh

        require_gmsh()
        from polecraft.plot import picture_path, plot_mesh

    # Checked first, so that a mistyped file name does not cost a mesh.
    output = picture_path(arguments.output or Path(f"{arguments.design.stem}_mesh.png"))

    with timings.stage("load design"):
        design = load_design(arguments.design)
    _print_warnings(design, arguments.design)
    with timings.stage("geometry"):
        geometry = machine_for(design).build_geometry(full=arguments.full)
    with timings.stage("mesh"):
        mesh = build_mesh(geometry, size=arguments.size)

    shown = "whole machine" if arguments.full else "repeating slice"
    title = f"{arguments.design.name}: {design.slots} slots, {design.poles} poles, {shown}"
    with timings.stage("picture"):
        written = plot_mesh(mesh, geometry, output, title=title)

    print(f"{arguments.design.name}: {design.slots} slots, {design.poles} poles")
    print(f"  {shown}: {len(geometry.regions)} regions")
    print(f"  mesh: {len(mesh.nodes)} nodes, {len(mesh.triangles)} triangles")
    print(f"  smallest triangle angle: {mesh.smallest_angles().min():.1f} degrees")
    print(f"  picture: {written}")
    print(timings.report())
    return 0


def _lamination(factor: float) -> str:
    return "solid" if factor == 1.0 else f"stacking factor {factor:g}"


def _print_warnings(design: Design, path: Path) -> None:
    """Advice found in the design file; the command carries on."""
    for warning in design.warnings:
        print(warning_text(warning, str(path)), file=sys.stderr)


def _solve(arguments: argparse.Namespace) -> int:
    timings = Timings()
    with timings.stage("load libraries"):
        from polecraft.core.mesh import build_mesh, require_gmsh

        require_gmsh()
        import numpy as np

        from polecraft.core.compute import solver_name
        from polecraft.core.materials import Magnet, load_material
        from polecraft.core.post import flux_linkage, torque
        from polecraft.core.problem import MeshMismatch, build_problem
        from polecraft.core.solver import ConvergenceError, solve
        from polecraft.plot import picture_path, plot_field

    # Checked before any work, so that a mistyped option does not cost a solve.
    output = picture_path(arguments.output or Path(f"{arguments.design.stem}_field.png"))
    for name in ("current", "advance"):
        if not math.isfinite(getattr(arguments, name)):
            raise ValueError(f"{name} must be a finite number, not {getattr(arguments, name)}")
    Magnet(remanence=arguments.remanence, relative_permeability=STAND_IN_PERMEABILITY)  # checks it
    # A solver that is not installed is replaced, and that is said in one line.
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        solver = solver_name(arguments.solver)
    for warning in caught:
        print(f"polecraft: {warning.message}", file=sys.stderr)

    with timings.stage("load design"):
        design = load_design(arguments.design)
    _print_warnings(design, arguments.design)
    steels = sorted({design.steel.stator, design.steel.rotor})
    if design.magnet.material in steels:
        raise ValueError(
            f"{design.magnet.material} is named as the magnet and as a steel; "
            "give them different names"
        )
    with timings.stage("geometry"):
        machine = machine_for(design)
        geometry = machine.build_geometry(full=arguments.full)
    with timings.stage("mesh"):
        mesh = build_mesh(geometry, size=arguments.size)
    # The remanence given is the one the solve uses: the stand-in is at the design's temperature.
    magnet = Magnet(
        remanence=arguments.remanence,
        relative_permeability=STAND_IN_PERMEABILITY,
        temperature=design.magnet.temperature_C,
    )
    steel = load_material(STAND_IN_STEEL)
    materials = {**{grade: steel for grade in steels}, design.magnet.material: magnet}
    with timings.stage("solve"):
        try:
            problem = build_problem(
                machine, mesh, materials,
                current=arguments.current, advance=math.radians(arguments.advance),
            )
        except MeshMismatch:
            # The mesh was made from this machine, so only its coarseness is left.
            raise ValueError(
                f"the mesh is too coarse to solve at --size {arguments.size:g}: its regions "
                "no longer have the areas of the design; use a smaller --size"
            ) from None
        try:
            solution = solve(problem, solver=solver)
        except ConvergenceError as error:
            print(f"polecraft: {error}", file=sys.stderr)
            return 1
    with timings.stage("results"):
        newton_metres = torque(problem, solution)
        linked = flux_linkage(problem, solution)
        b = np.hypot(solution.flux_density[:, 0], solution.flux_density[:, 1])
        saturating = np.array([not material.linear for material in problem.materials])
        in_steel = b[saturating[problem.triangle_material]]

    shown = "whole machine" if arguments.full else "repeating slice"
    title = (
        f"{arguments.design.name}: flux density at {arguments.current:g} A, "
        "stand-in steel and magnet"
    )
    with timings.stage("picture"):
        written = plot_field(problem, solution, output, title=title, outlines=geometry)

    print(f"{arguments.design.name}: {design.slots} slots, {design.poles} poles")
    print("  materials: stand-ins, not the grades the design names")
    for grade in steels:
        print(f"    steel {grade}: {STAND_IN_STEEL}, a curve from a formula")
    print(
        f"    magnet {design.magnet.material}: remanence {magnet.remanence:g} T, "
        f"relative permeability {magnet.relative_permeability:g}, "
        f"taken as at the design's {magnet.temperature:g} C"
    )
    print(
        f"    lamination: stator {_lamination(design.steel.stator_factor)}, "
        f"rotor {_lamination(design.steel.rotor_factor)}, as the design file says"
    )
    print(f"  {shown}: {len(geometry.regions)} regions")
    print(f"  mesh: {len(mesh.nodes)} nodes, {len(mesh.triangles)} triangles")
    if arguments.current == 0.0:
        print("  current: 0 A peak (give --current for torque), rotor angle 0")
    else:
        print(
            f"  current: {arguments.current:g} A peak, advance {arguments.advance:g} electrical degrees, "
            "rotor angle 0"
        )
    print(solution.report())
    print("Results (whole machine, 2D, no end effects)")
    # Adding zero turns a rounded -0.000 into 0.000.
    print(f"  torque: {round(newton_metres, 3) + 0.0:.3f} N m")
    for phase, value in linked.items():
        print(f"  flux linkage of phase {phase}: {value * 1e3:+.3f} mWb")
    print(f"  flux density in the steel: {np.percentile(in_steel, 99):.2f} T at the 99th percentile")
    print(f"  picture: {written}")
    print("  With stand-in materials these show how the tool behaves, not how this motor performs.")
    print(f"  sparse solver: {solution.solver}")
    print(timings.report())
    return 0


def _library_model(name: str, placeholder: str, kind: type) -> Any:
    """The library's model of a grade, or the placeholder when the library has none."""
    from polecraft.core.materials import load_material, material_names

    if name not in material_names():
        return load_material(placeholder)
    model = load_material(name)
    if not isinstance(model, kind):
        raise ValueError(f"{name} in the material library is not a {kind.__name__}")
    return model


def _library_materials(design: Design) -> dict[str, Any]:
    """Grade name to model for the design's steels and magnet: library entries, else placeholders."""
    from polecraft.core.materials import BHCurve, Magnet

    steels = {
        name: _library_model(name, PLACEHOLDER_STEEL, BHCurve)
        for name in (design.steel.stator, design.steel.rotor)
    }
    if design.magnet.material in steels:
        raise ValueError(
            f"{design.magnet.material} is named as the magnet and as a steel; give them different names"
        )
    magnet = _library_model(design.magnet.material, PLACEHOLDER_MAGNET, Magnet)
    return {**steels, design.magnet.material: magnet}


def _print_materials(design: Design, materials: dict[str, Any]) -> None:
    """Where each part's model came from, one line each."""
    for part, name in (
        ("stator steel", design.steel.stator),
        ("rotor steel", design.steel.rotor),
        ("magnet", design.magnet.material),
    ):
        origin = materials[name].origin
        source = (
            "from the material library" if not origin.placeholder or origin.name == name
            else f"not in the material library: {origin.name} stands in"
        )
        print(f"  {part} {name}: {source}")


def _report(arguments: argparse.Namespace) -> int:
    timings = Timings()
    with timings.stage("load libraries"):
        from polecraft.core.mesh import build_mesh, require_gmsh

        require_gmsh()
        from polecraft.plot import picture_path, plot_field
        from polecraft.studies.back_emf import back_emf
        from polecraft.studies.copper_loss import copper_loss
        from polecraft.studies.inductance import inductance
        from polecraft.studies.loaded_torque import loaded_torque
        from polecraft.studies.report import collect_warnings, write_design_report

    # Checked before any work, so that a mistyped option does not cost a solve.
    current, advance = arguments.current, arguments.advance
    if not (math.isfinite(current) and current > 0.0):
        raise ValueError(f"current must be a finite number of amperes above 0, not {current}")
    if not math.isfinite(advance):
        raise ValueError(f"advance must be a finite number, not {advance}")
    report_target(arguments.design, None, arguments.format, arguments.output)
    if arguments.output is not None and not arguments.output.parent.is_dir():
        raise ValueError(f"{arguments.output}: the folder {arguments.output.parent} does not exist")

    with timings.stage("load design"):
        design = load_design(arguments.design)
    _print_warnings(design, arguments.design)
    output = report_target(arguments.design, design.report, arguments.format, arguments.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    picture = picture_path(output.with_name(f"{output.stem}_field.png"))
    with timings.stage("materials"):
        materials = _library_materials(design)
    with timings.stage("geometry"):
        machine = machine_for(design)
        geometry = machine.build_geometry()
    with timings.stage("mesh"):
        mesh = build_mesh(geometry, size=arguments.size)
    with collect_warnings() as raised:
        with timings.stage("loaded torque"):
            loaded = loaded_torque(
                machine, mesh, materials, current, math.radians(advance),
                points=REPORT_POINTS, solver=arguments.solver,
            )
        with timings.stage("back-EMF"):
            emf = back_emf(machine, mesh, materials, speed=1.0, points=REPORT_POINTS, solver=arguments.solver)
        with timings.stage("inductance"):
            inductances = inductance(machine, mesh, materials, current, solver=arguments.solver)
        copper = copper_loss(machine, current)
    first = loaded.run.steps[0]
    with timings.stage("picture"):
        plot_field(
            first.problem, first.solution, picture, outlines=geometry,
            title=f"{arguments.design.name}: flux density at {current:g} A peak",
        )
    results = {
        "current": current,
        "current advance": advance,
        "mean torque": loaded.mean,
        "torque ripple": 100.0 * loaded.ripple,
        "torque constant": loaded.constant,
        "back-EMF constant": emf.constant,
        "Ld": 1e3 * inductances.d,
        "Lq": 1e3 * inductances.q,
        "phase resistance": copper.phase_resistance,
        "copper loss": copper.power,
    }
    units = {
        "current": "A peak, each phase",
        "current advance": "electrical degrees",
        "mean torque": "N m",
        "torque ripple": "% of the mean, peak to peak",
        "torque constant": "N m per A peak",
        "back-EMF constant": "V s/rad, peak phase",
        "Ld": "mH",
        "Lq": "mH",
        "phase resistance": f"ohm at {copper.temperature:g} C",
        "copper loss": "W",
    }
    notes = (
        "2D field solution of the whole machine, from its repeating slice: the torque has no "
        "correction for end effects, which lower it in a short machine.",
        f"Torque and back-EMF at {REPORT_POINTS} rotor angles over one electrical cycle, "
        f"mesh size {arguments.size:g}. Ld and Lq are means over a cycle at the same current, "
        "with an estimate for the end turns where the design gives them.",
    )
    with timings.stage("report"):
        written = write_design_report(
            output, design, results, units=units, figures=[picture.name], notes=notes,
            materials=materials, raised=raised, machine=machine, mesh=mesh,
            demagnetisation_current=current,
        )

    print(f"{arguments.design.name}: {design.slots} slots, {design.poles} poles")
    _print_materials(design, materials)
    print(f"  mean torque: {loaded.mean:.3f} N m at {current:g} A peak")
    print(f"  torque constant: {loaded.constant:.4f} N m per A peak")
    print(f"  report: {written}")
    print(f"  picture: {picture}")
    print(timings.report())
    return 0


def _animate(arguments: argparse.Namespace) -> int:
    timings = Timings()
    with timings.stage("load libraries"):
        from polecraft.core.mesh import build_mesh, require_gmsh

        require_gmsh()
        from polecraft.studies.animation import animate, animate_sweep, check_animation

    # Checked before any work, so that a mistyped option does not cost a solve.
    for name in ("current", "advance"):
        if not math.isfinite(getattr(arguments, name)):
            raise ValueError(f"{name} must be a finite number, not {getattr(arguments, name)}")
    if arguments.waveforms and arguments.rpm is None:
        raise ValueError("--waveforms needs --rpm, the speed for the back-EMF")
    if arguments.rpm is not None and not arguments.waveforms:
        raise ValueError("--rpm is only used with --waveforms")
    if arguments.sweep is not None:
        if arguments.to is None:
            raise ValueError("--sweep needs --to, the last current or advance")
        if not math.isfinite(arguments.to):
            raise ValueError(f"--to must be a finite number, not {arguments.to}")
        if arguments.waveforms:
            raise ValueError("--waveforms is for a turning rotor; --sweep holds the rotor still")
        if arguments.span is not None:
            raise ValueError("--span is for a turning rotor; --sweep holds the rotor at --start")
        if arguments.sweep == "advance" and arguments.current == 0.0:
            raise ValueError("an advance sweep needs a current (--current)")
    elif arguments.to is not None:
        raise ValueError("--to is only used with --sweep")
    speed = None if arguments.rpm is None else arguments.rpm * math.pi / 30.0
    span = None if arguments.span is None else math.radians(arguments.span)
    output = check_animation(
        arguments.output or Path(f"{arguments.design.stem}_animation.gif"),
        arguments.frames, math.radians(arguments.start), span, arguments.fps, arguments.workers,
        arguments.waveforms, speed,
    )

    with timings.stage("load design"):
        design = load_design(arguments.design)
    _print_warnings(design, arguments.design)
    with timings.stage("materials"):
        materials = _library_materials(design)
    with timings.stage("geometry"):
        machine = machine_for(design)
        geometry = machine.build_geometry(full=arguments.full)
    with timings.stage("mesh"):
        mesh = build_mesh(geometry, size=arguments.size)
    shown = "whole machine" if arguments.full else "repeating slice"
    if arguments.sweep is not None:
        return _animate_sweep(
            arguments, design, machine, geometry, mesh, materials, output, timings, shown, animate_sweep
        )
    result = animate(
        machine, mesh, materials, output,
        current=arguments.current, advance=math.radians(arguments.advance),
        frames=arguments.frames, start=math.radians(arguments.start), span=span,
        outlines=geometry, title=f"{arguments.design.name}, {arguments.current:g} A peak",
        fps=arguments.fps, workers=arguments.workers, solver=arguments.solver,
        waveforms=arguments.waveforms, speed=speed,
    )
    for name, seconds in result.timings.stages:
        timings.add(name, seconds)

    first, last = (math.degrees(angle) for angle in (result.angles[0], result.angles[-1]))
    print(f"{arguments.design.name}: {design.slots} slots, {design.poles} poles, {shown}")
    _print_materials(design, materials)
    print(
        f"  frames: {result.frames}, rotor from {first:g} to {last:g} degrees, "
        f"{arguments.current:g} A peak"
    )
    print(f"  colour scale: 0 to {result.largest:.2f} T in every frame")
    if result.waveforms is not None:
        print(
            f"  waveforms: phase back-EMF at {arguments.rpm:g} rpm and torque, "
            f"{result.waveforms.points} points a cycle"
        )
    print(f"  animation: {result.path}")
    print(timings.report())
    return 0


def _animate_sweep(
    arguments: argparse.Namespace, design: Design, machine: Any, geometry: Any, mesh: Any,
    materials: dict[str, Any], output: Path, timings: Timings, shown: str, animate_sweep: Any,
) -> int:
    """The rotor held still while the current or the advance is stepped."""
    import numpy as np

    if arguments.sweep == "current":
        currents = np.linspace(arguments.current, arguments.to, arguments.frames)
        advances = math.radians(arguments.advance)
        swept = (
            f"current from {arguments.current:g} to {arguments.to:g} A peak in {arguments.frames} frames, "
            f"advance {arguments.advance:g} degrees"
        )
    else:
        currents = arguments.current
        advances = np.radians(np.linspace(arguments.advance, arguments.to, arguments.frames))
        swept = (
            f"advance from {arguments.advance:g} to {arguments.to:g} degrees in {arguments.frames} frames, "
            f"{arguments.current:g} A peak"
        )
    result = animate_sweep(
        machine, mesh, materials, output, currents, advances,
        rotor_angle=math.radians(arguments.start), outlines=geometry, title=arguments.design.name,
        fps=arguments.fps, workers=arguments.workers, solver=arguments.solver,
    )
    for name, seconds in result.timings.stages:
        timings.add(name, seconds)
    print(f"{arguments.design.name}: {design.slots} slots, {design.poles} poles, {shown}")
    _print_materials(design, materials)
    print(f"  {swept}, rotor held at {arguments.start:g} degrees")
    print(f"  colour scale: 0 to {result.largest:.2f} T in every frame")
    print(f"  animation: {result.path}")
    print(timings.report())
    return 0


COMMANDS = {"mesh": _mesh, "solve": _solve, "report": _report, "animate": _animate}


def main(argv: Sequence[str] | None = None) -> int:
    """Run the command line. Returns the exit code: 0 for success, 1 for failure.

    Stopping it with Ctrl-C returns 130.
    """
    arguments = _parser().parse_args(argv)
    try:
        return COMMANDS[arguments.command](arguments)
    except DesignError as error:
        print(error, file=sys.stderr)
    except (ImportError, ValueError, OSError) as error:
        print(f"polecraft: {error}", file=sys.stderr)
    except KeyboardInterrupt:
        print("polecraft: interrupted", file=sys.stderr)
        return 130
    return 1


if __name__ == "__main__":
    sys.exit(main())
