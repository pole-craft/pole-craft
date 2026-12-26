# Pole-Craft

[![PyPI version](https://img.shields.io/pypi/v/polecraft)](https://pypi.org/project/polecraft/)

Open-source design and simulation tool for quasi-direct-drive (QDD) motors.

> **Status: early development (version 0.1.0).** What 0.1.0 can do: load a motor design file and check it, work out the winding layout and the slice of the motor that repeats, build the cross-section of an outer-rotor or inner-rotor surface-magnet motor, mesh it, turn its rotor without meshing again, solve its 2D magnetic field at any rotor position with saturating steel and permanent magnets, and draw the field. From the solved fields it reports the torque and the flux linked by each phase, and, over a cycle of rotor angle, the cogging torque, the back-EMF, and the torque with the currents following the rotor, with its ripple and torque constant. It has a material library (M270-35A steel with its core-loss data, copper, a placeholder magnet whose remanence follows temperature), a phase winding model (resistance with temperature, star or delta, slot fill, design warnings) and d- and q-axis inductance with an end-turn estimate. On top of these come the motor-level answers: copper and core loss, flux and torque maps over d and q current, the torque-speed curve and the efficiency map under a drive's voltage and current limits, torque against current with saturation, a demagnetisation check, mass, rotor inertia and motor constant, an end-effect correction for short stacks and a stall-heating estimate. Design sweeps (`run_sweep`) evaluate every combination of values from the design file, in several processes at once if asked, record the cases that fail, resume a stopped run from a store file, and feed a trade-off set, comparison tables and a trade-off plot ([examples/sweep_a_design.py](https://github.com/pole-craft/pole-craft/blob/main/examples/sweep_a_design.py)); the flux map can use several processes too, about 4.5 times faster on eight cores of one laptop. Design reports (Markdown or PDF) carry their own caveats: placeholder materials, the warnings raised, the demagnetisation margin. An optional GPU path solves batches of linear systems on an NVIDIA card; it measured up to 2.5 times one processor core for large batches of slice-sized systems and slower for single solves, so no study uses it yet. The `polecraft mesh` and `polecraft solve` commands do the first steps (`polecraft solve` at one rotor position), `polecraft report` runs the main studies at one current and writes a Markdown or PDF report, and `polecraft animate` saves the field as the rotor turns, as a GIF or MP4 ([examples/animate_the_rotor.py](https://github.com/pole-craft/pole-craft/blob/main/examples/animate_the_rotor.py) does it from Python); the other studies are run from Python, as in [examples/motor_over_a_cycle.py](https://github.com/pole-craft/pole-craft/blob/main/examples/motor_over_a_cycle.py) and [examples/torque_speed_and_efficiency.py](https://github.com/pole-craft/pole-craft/blob/main/examples/torque_speed_and_efficiency.py). Checked against FEMM on the example motors, in a benchmark suite of 40 cases that runs with the tests ([docs/accuracy.md](https://github.com/pole-craft/pole-craft/blob/main/docs/accuracy.md)): static torque, flux linkage, back-EMF, d- and q-axis inductance and the mean torque over a cycle agree within 0.5 % with the placeholder steel, and static torque also with the library's M270-35A; the cogging torque of the 12-slot, 10-pole example within 3.3 % and its torque ripple within 3 %. Compared with a published U8-class motor ([docs/u8_comparison.md](https://github.com/pole-craft/pole-craft/blob/main/docs/u8_comparison.md)), whose turns are fitted to its torque constant, the model understates how far the torque constant falls at peak current (3 % against 13 %) and gives about twice the measured inductance; neither gap is explained. Over a sweep of the estimated dimensions and the steel, the fall reaches the measured value only at one corner of the ranges, and the inductance never comes down to the measurements. What it cannot do yet: **there is no real magnet grade**, so every result shown here uses a placeholder magnet, and its numbers show how the tool behaves, not how a motor performs. The studies solve with whatever materials they are given; a design's material names are not looked up in the library for them, `polecraft solve` uses a formula steel and a stand-in magnet, and `polecraft report` takes the grades it finds in the library and a library placeholder for the others. The material library has measured typical data for M270-35A steel (BH curve and core-loss tables, from the maker's brochure). The design file's magnet temperature and the lamination of stator and rotor (each with its stacking factor) are applied in every solve; a stand-in magnet without a temperature coefficient is used as given, with a warning. The cogging torque of the 36-slot, 42-pole reference motor is about a thousandth of its torque and does not settle as the mesh is refined, so take it as an order of magnitude. The efficiency map counts copper and core loss only, the end-effect correction is a rough 2D estimate, there is no thermal simulation, and it is otherwise 2D. For an inner rotor use `type: qdd_inner` (example [qdd_inner_12s10p.yaml](https://github.com/pole-craft/pole-craft/blob/main/designs/qdd_inner_12s10p.yaml)); other installed packages can add machine types. Set beside six motors that others built and published, the back-EMF is within 2.9 % of the authors' own 2D models and 7 % of their measurements, and some differences are not explained ([docs/published_motors.md](https://github.com/pole-craft/pole-craft/blob/main/docs/published_motors.md)). The full list of what the tool does not do is in [docs/limitations.md](https://github.com/pole-craft/pole-craft/blob/main/docs/limitations.md). The roadmap below shows what comes next.

![Mesh of the repeating slice of a 36-slot, 42-pole outer-rotor motor](https://raw.githubusercontent.com/pole-craft/pole-craft/main/docs/images/mesh_36s42p.png)

## What it does

Pole-Craft takes a motor described in a simple design file and tells you how it performs:

- Builds the motor geometry from parameters (slots, poles, diameters, magnet shape)
- Runs 2D electromagnetic finite-element analysis
- Reports torque, cogging, back-EMF, torque constant, losses and efficiency
- Lets you change magnet grade, steel grade, wire size and turns, and compare the results
- Sweeps many design variants to find the best one for a target

The first focus is surface-magnet outer-rotor and inner-rotor motors of the kind used in QDD robot actuators.

## Why

Commercial motor design tools are expensive, and their free student versions cannot be used for commercial work. Existing open-source tools are general-purpose. Pole-Craft aims to make exploring QDD motor designs fast, scriptable and free for anyone to use.

## Install

Needs Python 3.11 or newer.

```
pip install "polecraft[mesh]"
```

A plain `pip install polecraft` has no mesher, because the mesher is [Gmsh](https://gmsh.info), which is GPL-licensed and so is kept as an optional extra that Pole-Craft calls but does not include. Without it, design files can still be loaded and checked and their geometry built from Python, and any command that needs a mesh stops with one line giving the install command above.

From version 0.0.2, which has the field solver, a faster solver is optional. To install it as well:

```
pip install "polecraft[mesh,pardiso]"
```

This adds [pypardiso](https://github.com/haasad/PyPardiso) and with it PARDISO from Intel's MKL, which makes a field solve quicker than the solver that is always there (SciPy's SuperLU): by about a tenth on a small model such as the slice of an example motor, and by a quarter or more on larger ones. MKL is free to use but not open source, which is why it is not installed by default. It exists for Intel and AMD processors on Windows and Linux only: on a Mac, or on an ARM processor, the command above installs everything else and leaves the faster solver out. Installing it does not switch it on: SuperLU stays the default, and PARDISO is used when you ask for it by name, `solve(problem, solver="pardiso")`. The first solve of a run takes about a third of a second longer while MKL loads, so the gain shows over many solves or on large models. Without it nothing is lost but speed: the timing report of a solve made from Python (`Solution.timing_report()`) gives the command above; `polecraft solve` does not print it. If you ask for `pardiso` by name where it is not installed, a warning says so and the work goes on with SuperLU. To add it to an existing install: `pip install "polecraft[pardiso]"`.

From version 0.0.6 there is also a `gpu` extra for NVIDIA cards on Windows and Linux: `pip install "polecraft[gpu]"` adds CuPy and NVIDIA's CUDA 12 libraries, about 2 GB. It is not needed and does not yet speed up any study: it lets batches of linear systems be solved on the card, which measured up to 2.5 times faster than one processor core on a laptop card and slower for single solves ([docs/benchmarks.md](https://github.com/pole-craft/pole-craft/blob/main/docs/benchmarks.md)). Without a card, or without the extra, everything runs on the processor.

On Linux, Gmsh needs a few system libraries that servers, containers and WSL often lack. If `polecraft mesh` reports `libGLU.so.1: cannot open shared object file` (or a similar library name), install them. On Debian or Ubuntu:

```
sudo apt-get install libglu1-mesa libxcursor1 libxft2 libxinerama1 libxrender1 libgomp1
```

## Try it

The short way through the commands is the [quick start](https://github.com/pole-craft/pole-craft/blob/main/docs/quick_start.md); the [worked example](https://github.com/pole-craft/pole-craft/blob/main/docs/worked_example.md) takes a QDD motor from its design file to a torque-speed curve. What the tool does not do, and where its results differ from FEMM and from measured motors, is under [limitations](https://github.com/pole-craft/pole-craft/blob/main/docs/limitations.md).

Save an example design, for instance [qdd_outer_36s42p.yaml](https://raw.githubusercontent.com/pole-craft/pole-craft/main/designs/qdd_outer_36s42p.yaml), into the folder you are working in. The others are in the [designs folder](https://github.com/pole-craft/pole-craft/tree/main/designs), and a clone of the repository contains them all. Then mesh it and save a picture:

```
polecraft mesh qdd_outer_36s42p.yaml
```

This writes `qdd_outer_36s42p_mesh.png` in the current folder and prints the mesh size and how long each stage took. Only the slice of the motor that repeats is meshed; add `--full` for the whole machine, `-o` to choose the output file (`.png`, `.svg` or `.pdf`), and `--size 0.5` for a finer mesh.

From version 0.0.2 the field can be solved and drawn as well:

```
polecraft solve qdd_outer_36s42p.yaml --current 10
```

This solves the magnetic field at one rotor position with 10 A peak in the phases, prints the torque, the flux linked by each phase and how the solve converged, and writes `qdd_outer_36s42p_field.png`: flux density as colour, with field lines and the outline of every part over it. The options of `polecraft mesh` work here too (a mesh too coarse to keep the areas of the design is refused, but a coarser mesh that is accepted can change the torque by several per cent), and `--advance` shifts the current, in electrical degrees.

![Flux density and field lines in the repeating slice of the 36-slot, 42-pole motor at 10 A](https://raw.githubusercontent.com/pole-craft/pole-craft/main/docs/images/field_36s42p.png)

`polecraft solve` does not use the material library yet: it uses a stand-in steel curve made from a formula and a stand-in magnet (1.2 T unless `--remanence` says otherwise), and says so in what it prints, so its numbers show how the tool behaves, not how a motor performs. It solves a 2D model with no end effects, at rotor angle 0 only.

To compute the main figures of a design at one current and write them up:

```
polecraft report qdd_outer_36s42p.yaml --current 10
```

This runs the torque over an electrical cycle (mean, ripple, torque constant), the back-EMF constant, the d- and q-axis inductance, the phase resistance and copper loss, and the demagnetisation check, and writes `qdd_outer_36s42p_report.md` with a picture of the field beside it. Materials come from the material library by the names in the design file; a grade the library does not hold (every magnet grade, for now) is replaced by a library placeholder, and the report says so at the top. `--format pdf` writes the same report as a PDF on A4 pages, and `-o` names the file. The design file can set both in an optional group, which the options override:

```yaml
report:
  format: pdf       # md (the default) or pdf
  path: reports/    # folder, relative to the design file
```

To watch the field as the rotor turns:

```
polecraft animate qdd_outer_36s42p.yaml --current 10
```

This solves the field at 24 rotor angles over one electrical cycle, with the phase currents following the rotor, and writes `qdd_outer_36s42p_animation.gif`. Every frame has the same colour scale and view, and the outlines of the rotor's parts turn with it. `--frames`, `--start` and `--span` (degrees) choose the angles, `--full` shows the whole machine, and `--workers 4` draws four frames at a time. Materials are found as for `polecraft report`. From Python, `polecraft.studies.animation.animate` does the same.

To see what the field does at the motor's terminals, add `--waveforms` with a speed:

```
polecraft animate qdd_outer_12s10p.yaml --current 10 --full --frames 18 --waveforms --rpm 1000 --workers 4
```

Each frame then has a strip below it with the back-EMF of the three phases at that speed and the torque, against rotor angle, with a marker at the frame's angle. The curves come from the back-EMF and torque studies over one electrical cycle, solved on top of the frames (here about 290 more solves, under a minute on a laptop); with no current the torque shown is the cogging torque. The strip is drawn only when `--waveforms` is given.

![The field of the 12-slot, 10-pole example motor over one electrical cycle at 10 A, with its three phase back-EMFs at 1000 rpm and its torque below](https://raw.githubusercontent.com/pole-craft/pole-craft/main/docs/images/animation_12s10p.gif)

The picture above was made by that command with the library's M270-35A steel and a placeholder magnet, and drawn smaller. With `--current 0` the torque in the strip is the cogging torque.

To hold the rotor still and step the current or its advance instead:

```
polecraft animate qdd_outer_12s10p.yaml --full --sweep current --to 60 --frames 16
polecraft animate qdd_outer_12s10p.yaml --full --current 10 --sweep advance --to 90 --frames 16
```

The first steps the current from `--current` (0) to 60 A peak and shows the steel saturating: the strip has the torque, the torque per ampere falling as the current rises, and the flux linked by each phase. The second steps the advance from `--advance` (0) to 90 electrical degrees at 10 A, where the current weakens the magnets' field and the torque falls to nearly nothing. The rotor is held at `--start` (0 degrees). Each frame is one solve, so these take seconds.

To get a video instead of a GIF, name the file with `.mp4`:

```
polecraft animate qdd_outer_36s42p.yaml --current 10 -o rotor.mp4
```

An MP4 (H.264) plays in any video player. It needs the [ffmpeg](https://ffmpeg.org) program on the path, which is not installed with Pole-Craft: get it from ffmpeg.org or from your system's package manager (`brew install ffmpeg`, `sudo apt-get install ffmpeg`). Without it, `-o name.mp4` is refused before any solving, with a message that says so; a GIF needs nothing extra. The MP4 writer has so far been tested only with a stand-in for ffmpeg, so if ffmpeg reports an error it is passed on in the message: please report it.

The design files are plain YAML, with lengths in millimetres. The dimensions in the examples are placeholders typical of each motor size, not measured or optimised designs. The design-file format may change between 0.x versions.

## Use from Python

The same steps can be run from a script:

```python
from polecraft import load_design, machine_for
from polecraft.core.mesh import build_mesh
from polecraft.plot import plot_mesh

design = load_design("qdd_outer_36s42p.yaml")
machine = machine_for(design)
print(machine.symmetry())                # the slice that repeats

geometry = machine.build_geometry()      # full=True for the whole machine
mesh = build_mesh(geometry, size=1.0)    # needs Gmsh; smaller size, finer mesh
print(len(mesh.nodes), len(mesh.triangles))

plot_mesh(mesh, geometry, "motor.png")
```

A longer example that also prints the winding layout is in [examples/mesh_a_design.py](https://github.com/pole-craft/pole-craft/blob/main/examples/mesh_a_design.py). The studies (cogging torque, back-EMF, loaded torque) are run from Python too: see [examples/motor_over_a_cycle.py](https://github.com/pole-craft/pole-craft/blob/main/examples/motor_over_a_cycle.py). The Python interface may change between 0.x versions.

Sweeps (`run_sweep`) and flux maps (`flux_map`) can run in several processes with `workers=N`. Those processes are started fresh and import your script, so make the call inside an `if __name__ == "__main__":` block; without it no worker can start, and Pole-Craft stops with an error that says so:

```python
if __name__ == "__main__":
    sweep = run_sweep(base, values, evaluate, store="sweep.jsonl", workers=4)
```

A sweep store is matched by its swept paths and base design only: delete or rename it after changing the evaluation, the materials or the Pole-Craft version.

Core-loss results warn with `BeyondFitWarning` when part of the loss is in steel driven above the flux density the loss data reach at that frequency (for M270-35A, 1.5 T from 100 to 400 Hz); that part comes from the loss formula, not the measured tables. With M270-35A this is so for most runs in that range, and the maps carry the share.

A one-page design report (`write_design_report`, as `.md` or `.pdf`) carries its own caveats: give it the materials the studies were given and it puts a notice at the top when any is a placeholder or was made by hand; run the studies inside `collect_warnings()` and give it the log, and it lists the warnings they raised; and it states the magnets' margin to demagnetisation, or why that could not be checked (the placeholder magnet has no coercivity data).

## Examples

Scripts in the [examples folder](https://github.com/pole-craft/pole-craft/tree/main/examples) of the repository, each run with `python examples/<name>`. They need version 0.0.2 or newer, which has the field solver; motor_over_a_cycle.py needs 0.0.3 or newer, magnet_temperature.py 0.0.4 or newer, torque_speed_and_efficiency.py 0.0.5 or newer, and sweep_a_design.py, animate_the_rotor.py and qdd_motor_start_to_finish.py 0.0.6 or newer.

| Example | What it shows | Needs Gmsh |
|---|---|---|
| [mesh_a_design.py](https://github.com/pole-craft/pole-craft/blob/main/examples/mesh_a_design.py) | Load a design, print its winding, mesh it, save a picture | yes |
| [winding_layouts.py](https://github.com/pole-craft/pole-craft/blob/main/examples/winding_layouts.py) | Layout, repeating slice and winding factor for several slot and pole counts | no |
| [material_models.py](https://github.com/pole-craft/pole-craft/blob/main/examples/material_models.py) | Air, a magnet and saturating steel as the solver sees them; the placeholder steel beside its formula | no |
| [solve_a_motor.py](https://github.com/pole-craft/pole-craft/blob/main/examples/solve_a_motor.py) | Solve the field of a motor; torque, flux linkage, convergence and timing reports | yes |
| [torque_against_current.py](https://github.com/pole-craft/pole-craft/blob/main/examples/torque_against_current.py) | Torque at several currents, showing the steel saturate | yes |
| [motor_over_a_cycle.py](https://github.com/pole-craft/pole-craft/blob/main/examples/motor_over_a_cycle.py) | Cogging torque, back-EMF and loaded torque over a cycle of rotor angle, with the torque constant checked against the back-EMF constant | yes |
| [slice_against_whole_machine.py](https://github.com/pole-craft/pole-craft/blob/main/examples/slice_against_whole_machine.py) | The repeating slice gives the whole machine's torque and flux linkage for a fraction of the work | yes |
| [picture_of_the_field.py](https://github.com/pole-craft/pole-craft/blob/main/examples/picture_of_the_field.py) | Save a picture of flux density, field lines and region outlines | yes |
| [choose_a_solver.py](https://github.com/pole-craft/pole-craft/blob/main/examples/choose_a_solver.py) | List the sparse solvers on your machine and time each | yes |
| [core_with_an_air_gap.py](https://github.com/pole-craft/pole-craft/blob/main/examples/core_with_an_air_gap.py) | A hand-built saturating core, checked against the magnetic circuit formula | no |
| [inductance_of_a_coil.py](https://github.com/pole-craft/pole-craft/blob/main/examples/inductance_of_a_coil.py) | Inductance of a hand-built coil from its flux linkage, checked against a formula | no |
| [magnet_temperature.py](https://github.com/pole-craft/pole-craft/blob/main/examples/magnet_temperature.py) | Torque and back-EMF of a motor with M270-35A steel and a magnet at three temperatures | yes |
| [torque_speed_and_efficiency.py](https://github.com/pole-craft/pole-craft/blob/main/examples/torque_speed_and_efficiency.py) | Flux map of a motor, then its torque-speed curve and efficiency map on a 24 V drive | yes |
| [sweep_a_design.py](https://github.com/pole-craft/pole-craft/blob/main/examples/sweep_a_design.py) | A sweep of magnet thickness and turns in several processes, with timing, a comparison table, a trade-off picture and a PDF report | yes |
| [animate_the_rotor.py](https://github.com/pole-craft/pole-craft/blob/main/examples/animate_the_rotor.py) | The field as the rotor turns over an electrical cycle, saved as a GIF | yes |
| [qdd_motor_start_to_finish.py](https://github.com/pole-craft/pole-craft/blob/main/examples/qdd_motor_start_to_finish.py) | A QDD motor from its design file to its torque-speed curve on 24 V, as in the worked example | yes |

All motor examples use a placeholder magnet, not the grade the design names, and most use the placeholder steel curve; `magnet_temperature.py`, `torque_speed_and_efficiency.py` and `qdd_motor_start_to_finish.py` use the library's M270-35A. Their numbers show how the tool behaves, not how the motor performs.

## How the solver is checked

The field solver is checked in two ways. Each part is first tested on a case with a known answer (the field round a wire, a magnetic circuit with an air gap, the inductance of a coil). The whole is then compared with [FEMM](https://www.femm.info), an independent 2D field program, on the 36-slot, 42-pole example motor; the 12-slot, 10-pole outer-rotor and inner-rotor examples are in the [benchmark suite](https://github.com/pole-craft/pole-craft/blob/main/docs/accuracy.md) too. Pole-Craft writes the FEMM model from the same regions, steel table (stacked as the design file says), magnet and currents that its own solver is given (`polecraft.femm`), and FEMM's results are stored in [tests/data/femm](https://github.com/pole-craft/pole-craft/tree/main/tests/data/femm) with the script that makes them, so the comparison runs with the tests and needs no FEMM.

Results at one rotor position, Pole-Craft on its default mesh of the repeating slice against FEMM on a fine mesh of the whole machine:

| Quantity | Pole-Craft | FEMM | Difference |
|---|---|---|---|
| Torque at 10 A | 3.165 N m | 3.170 N m | 0.1 % |
| Torque at 40 A (steel saturating) | 9.209 N m | 9.187 N m | 0.2 % |
| Torque with no current | 0.000 N m | 0.000 N m | none, as the symmetry of that position requires |
| Flux linked by phase A, no current | 9.992 mWb | 9.982 mWb | 0.1 % |
| Largest phase flux linkage at 40 A | 15.847 mWb | 15.894 mWb | 0.3 % |
| Main wave of the air-gap flux density, no current | 1.029 T | 1.027 T | 0.1 % |
| Main wave of the air-gap flux density, 40 A | 0.973 T | 0.971 T | 0.2 % |

Over all three currents the two agree within 0.3 % on torque, on the flux linked by each phase within 0.6 % of the largest phase's, and within 0.3 % on the main wave of the flux density in the air gap. A phase whose linkage is near zero at that position differs by about 3 % of its own small value (3.1 % at 40 A). Making Pole-Craft's mesh twice as fine changes its torque by under 0.2 %, and FEMM's own answer moves by under 0.1 % between its normal and its fine mesh.

Rotation is checked the same way. FEMM solved the whole machine with no current at 12 to 24 rotor angles, turning the rotor and meshing again at each (the results are in [tests/data/femm/waveforms.json](https://github.com/pole-craft/pole-craft/blob/main/tests/data/femm/waveforms.json)), and the studies were run at the same angles on the repeating slice:

| Quantity | Pole-Craft | FEMM | Difference |
|---|---|---|---|
| Back-EMF of the 36-slot, 42-pole motor, fundamental at 100 rad/s | 21.392 V | 21.361 V | 0.15 % |
| Same, waveform over the cycle, largest difference | | | 0.2 % of the peak |
| Cogging torque of the 12-slot, 10-pole motor, fundamental | 4.222 mN m | 4.086 mN m | 3.3 %, timing within 0.2 degrees |
| Cogging torque of the 36-slot, 42-pole motor, fundamental | 1.42 to 2.30 mN m over four mesh sizes | 1.537 mN m | -8 % to +50 %, not converging; timing within 1.3 degrees |

Pole-Craft's cogging torque of the 12-slot, 10-pole motor is on a mesh of `size` 0.35, against FEMM's fine mesh. For the 36-slot, 42-pole motor, mesh sizes 0.5, 0.35, 0.25 and 0.2 give 2.30, 2.17, 2.00 and 1.42 mN m, which is 50 %, 41 % and 30 % above and 8 % below FEMM's fine-mesh 1.537 mN m: the result does not settle as the mesh is refined. That motor's cogging torque is about a two-thousandth of its 3.165 N m at 10 A and is hard to resolve in either program: FEMM's normal mesh puts it 68 % above its fine one, and stacking the steel at 0.95 moved FEMM's fine value by 16 %. Take it as an order of magnitude; the tests compare only its timing. The back-EMF, which is much larger, agrees closely, including the third harmonic that all three phases carry. The mean torque over a cycle with the currents following the rotor, and its ripple, are compared with FEMM in the benchmark suite.

Time for the same job (mesh the motor and solve the three currents), measured once on one laptop:

| Run | Nodes | Time |
|---|---|---|
| Pole-Craft, repeating slice, default mesh | 2,480 | 0.5 s |
| Pole-Craft, whole machine, mesh four times finer | 159,043 | 43 s |
| FEMM, whole machine, normal mesh | 70,246 | 112 s |
| FEMM, whole machine, fine mesh | 229,310 | 943 s |

Most of the gain comes from solving only the slice that repeats, on a mesh no finer than the answer needs; on the whole machine with a mesh of similar size Pole-Craft is still several times quicker. FEMM's times include starting the program and drawing the model.

This is a check of the 2D solver and the studies only. Both programs are given the same steel curve and stand-in magnet and solve the same 2D model, so it says nothing about how close either is to a real motor; for that see the comparisons with published motors above. FEMM does far more than this comparison uses, and it remains the reference Pole-Craft is checked against.

## Roadmap

- [x] Parametric geometry and meshing for QDD motors (outer rotor and inner rotor)
- [x] 2D field solver with saturated steel and permanent magnets (any rotor position)
- [x] Rotation: cogging torque, back-EMF, torque ripple
- [x] Material and winding library
- [x] Losses, torque-speed curve and efficiency map
- [x] Parallel design sweeps (the GPU path is built but no study uses it yet)
- [x] Validation against FEMM and measured motors
- [ ] Gear module for actuator-level results
- [ ] 3D verification
- [ ] Design optimisation guided by learned models, with every result checked by a full finite-element solve

Changes in each release are listed in the [changelog](https://github.com/pole-craft/pole-craft/blob/main/CHANGELOG.md).

## Built with

Python, [Gmsh](https://gmsh.info) for meshing, and [FEMM](https://www.femm.info) as an independent reference for validation.

## Development setup and running the tests

Clone the repository, then install it in a virtual environment together with the test tools:

```
git clone https://github.com/pole-craft/pole-craft.git
cd pole-craft
python -m venv .venv
.venv\Scripts\activate          # Linux/macOS: source .venv/bin/activate
pip install -e ".[dev,mesh]"
pytest
```

Without the `mesh` extra no design can be meshed or solved, and the tests that need a mesh are skipped.

## Contributing

The project is just starting. Ideas, questions, bug reports and motor data for validation are welcome: please [open an issue](https://github.com/pole-craft/pole-craft/issues).

How the package fits together, and how to add a machine type, is described in [docs/architecture.md](https://github.com/pole-craft/pole-craft/blob/main/docs/architecture.md). How its results compare with a published, measured motor of this class, and where they disagree, is in [docs/u8_comparison.md](https://github.com/pole-craft/pole-craft/blob/main/docs/u8_comparison.md). How its results compare with six motors that others built, tested and published is in [docs/published_motors.md](https://github.com/pole-craft/pole-craft/blob/main/docs/published_motors.md). How fast it is, against FEMM, is in [docs/benchmarks.md](https://github.com/pole-craft/pole-craft/blob/main/docs/benchmarks.md).

## License

Apache License 2.0. See [LICENSE](https://github.com/pole-craft/pole-craft/blob/main/LICENSE).
