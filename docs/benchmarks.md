# Benchmarks: Pole-Craft against FEMM 4.2

This is the baseline for the speed work that follows (parallel sweeps, the GPU path and
batched maps): how long Pole-Craft 0.0.5
takes on one problem, section by section, and how that compares with FEMM 4.2
on the same problem. The raw numbers are in
[benchmarks/baseline.json](../benchmarks/baseline.json), made by
[benchmarks/femm_comparison.py](../benchmarks/femm_comparison.py). The script
is a manual tool: it needs FEMM, which runs on Windows, and it is not part of
the test suite. `polecraft.benchmark.time_machine` is the part that times a
Pole-Craft run, and it is tested.

Later speed-ups should be measured against these figures, on the same machine.
Times from another machine are not comparable.

## The problem

- Design: `designs/qdd_outer_36s42p.yaml` (36 slots, 42 poles, 90 mm outer diameter).
- Placeholder steel (`generic_35A_placeholder`) and a magnet with remanence 1.2 T and
  relative permeability 1.05: the ones of the FEMM checks, not real grades. The steel is stacked
  at the design file's factor of 0.95 in both programs.
- 10 A peak, phase currents following the rotor.
- **Static:** one solve at rotor angle 0.
- **Sweep:** 12 rotor angles evenly across one cogging period, which for this
  design is 1/252 of a turn.

## What it ran on

| | |
|---|---|
| Processor | AMD Ryzen 9 5900HX, 16 logical cores |
| Memory | 31.4 GB |
| System | Windows 11 (10.0.26300) |
| Software | Python 3.11.5, NumPy 2.4.6, SciPy 1.17.1, Gmsh 4.15.2, Pole-Craft 0.0.5 |
| FEMM | 4.2 (executable dated 2019-04-21), run as `femm.exe -lua-script=... -windowhide` |
| Date | 2026-11-30 (run again after the steel was stacked; the first run was on 2026-11-26) |

Pole-Craft used its default solver (SuperLU). How many threads FEMM's solver uses was not checked.

## Results

Seconds, best of the repeats (static: 3, sweep: 2). Node counts are of the mesh as made. FEMM's coarse
mesh was chosen to have about the node count of Pole-Craft's default whole-machine mesh, and
Pole-Craft's fine mesh to have about the node count of FEMM's normal mesh. FEMM's normal mesh is
the one of the FEMM checks (`tests/data/femm/make_reference.py`).

| Program and mesh | Problem | Nodes | geometry | mesh | setup | solve | post | other | total |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Pole-Craft, slice, default mesh | static | 2,480 | 0.00 | 0.15 | 0.00 | 0.07 | 0.00 | 0.00 | 0.23 |
| Pole-Craft, slice, default mesh | sweep | 2,480 | 0.00 | 0.15 | 0.04 | 0.43 | 0.02 | 0.00 | 0.65 |
| Pole-Craft, whole machine, default mesh | static | 14,706 | 0.02 | 0.89 | 0.02 | 0.38 | 0.01 | 0.00 | 1.32 |
| Pole-Craft, whole machine, default mesh | sweep | 14,706 | 0.01 | 0.93 | 0.31 | 2.26 | 0.10 | 0.01 | 3.62 |
| FEMM, coarse mesh | static | 15,031 | 3.21 | 0.16 | 0.00 | 2.13 | 0.13 | 0.18 | 5.81 |
| FEMM, coarse mesh | sweep | 15,031 | 3.22 | 0.00 | 2.72 | 28.75 | 1.48 | 0.30 | 36.48 |
| Pole-Craft, whole machine, fine mesh | static | 68,108 | 0.01 | 2.39 | 0.07 | 2.67 | 0.06 | 0.00 | 5.21 |
| Pole-Craft, whole machine, fine mesh | sweep | 68,108 | 0.01 | 2.42 | 0.92 | 16.08 | 0.69 | 0.03 | 20.15 |
| FEMM, normal mesh | static | 70,246 | 3.29 | 0.57 | 0.00 | 23.43 | 0.52 | 0.19 | 27.99 |
| FEMM, normal mesh | sweep | 70,246 | 3.24 | 0.00 | 2.71 | 276.05 | 6.04 | 0.33 | 288.36 |

The columns are the stages of both programs mapped onto the same names:

- **geometry**: Pole-Craft builds the regions; FEMM's script draws every point, line and
  arc through Lua commands.
- **mesh**: meshing the model (Gmsh for Pole-Craft, FEMM's mesher for FEMM). In a FEMM
  sweep the mesh is made inside the solve call, so its time is part of the solve column and
  this column reads 0. (A separate mesh call on a model that has been turned stopped FEMM 4.2
  with no error, so it is timed apart only for the first angle.)
- **setup**: turning the rotor and building the problem (Pole-Craft); turning the rotor and
  setting the currents (FEMM).
- **solve**: assembling and solving the nonlinear field.
- **post**: torque and flux linkage. For FEMM this includes reading its solution file back,
  because Pole-Craft's solution is already in memory.
- **other**: what the program's own clock does not see. For Pole-Craft it is the stepping code
  between sections, inside a Python that is already running with the package imported; for
  FEMM it is starting and quitting the program and its files. The
  sections add up to the total by construction, so a large *other* would show an untimed part.

## How much faster

| Comparison (same node count) | Static | Sweep |
|---|---:|---:|
| About 15,000 nodes: FEMM coarse against Pole-Craft whole machine, default mesh | 4.4 times | 10.1 times |
| About 70,000 nodes: FEMM normal against Pole-Craft whole machine, fine mesh | 5.4 times | 14.3 times |
| About 15,000 nodes: FEMM coarse against Pole-Craft slice (2,480 nodes) | 25 times | 57 times |

Read these with the caveats below. The figures are ratios of total time. For FEMM that includes
about 3.4 s of drawing and start-up that a person using FEMM's window would pay once; without it,
one static mesh, solve and post is 1.8 times faster at about 15,000 nodes and 4.7 times at about
70,000, and the sweeps 9.1 and 14.1 times. Pole-Craft's totals, on the other hand, leave out
starting Python and importing the package, 1.0 s on this machine; counted as whole processes like
FEMM's, the static ratios are 2.5, 4.5 and 4.7 and the sweep ratios 7.9, 13.6 and 22.

## How steady the times are

Pole-Craft's repeats agree to within 3.4 %, most within 2 %. FEMM's repeats in this run agreed
too: within 3.1 % for the normal-mesh static solve (28.0 to 28.9 s), 4.8 % for the normal-mesh
sweep (288 and 302 s) and under 2 % at the coarse mesh. Between runs on different days they did
not. The first run of this comparison, on 2026-11-26, gave 42 to 74 s for the normal-mesh static
solve and 730 s for the normal-mesh sweep, against 28 s and 288 s now; an earlier discarded run had
given 322 s for that sweep. The cause was not found (a power setting, background load or file
scanning are possible). So the FEMM times at the largest mesh, and the ratios made from them, are
good to a factor of about two to three, and the best of the repeats favours FEMM. At the coarse
mesh the two runs agreed within 6 %.

## Same answer, or not

Both programs solve the same machine, but a faster answer only counts if it is as good. The
largest difference in torque, over the angles solved and in percent of the mean torque (about
3.17 N m), against FEMM's normal mesh:

| | Static | Sweep |
|---|---:|---:|
| Pole-Craft, slice, default mesh | 0.08 % | 0.17 % |
| Pole-Craft, whole machine, default mesh | 0.07 % | 0.17 % |
| Pole-Craft, whole machine, fine mesh | 0.04 % | 0.12 % |
| FEMM, coarse mesh | 0.33 % | 0.46 % |

This is the difference from FEMM's normal mesh, not the error against the true answer, which
neither program knows. It shows that at about 15,000 nodes Pole-Craft is not faster by being less
accurate: its default mesh is closer to FEMM's finest than FEMM's own mesh of the same size.

## Which side each choice favours

Favours Pole-Craft:

- **The slice.** The repeating slice is 1/6 of the machine (36 and 42 have 6 as their greatest common divisor); FEMM was given the whole machine.
  The whole-machine rows are the like-for-like ones; the slice rows show what the symmetry buys.
- **No remeshing between angles.** Pole-Craft turns the rotor by moving nodes in the air-gap
  layer; FEMM meshes again at every angle. This is the main reason the sweep ratios are larger
  than the static ones, and it is by design (see `docs/architecture.md`).
- **Warm start.** Each angle starts from the field at the one before.
- **In-memory results.** FEMM writes a solution file and reads it back.
- **Scripting overhead.** FEMM is driven through Lua here, and drawing the model through script
  commands costs about 3.3 s. Its mesh and solve times are not affected by this.

Favours FEMM:

- **Process start.** FEMM's totals are whole processes; Pole-Craft's start inside a running
  Python with the package imported, which leaves out 1.0 s (see "How much faster").
- **Mesh time.** Gmsh takes 0.89 s of Pole-Craft's 1.32 s for one static solve on the whole
  machine. FEMM's mesher takes 0.16 s at the same node count. With one solve, meshing is
  Pole-Craft's largest cost; the speed comes from solving many angles on one mesh.
- **One job at a time.** Both programs ran one job at a time. FEMM can be run in parallel as separate processes, as the waveform
  reference does with 12; Pole-Craft's parallel sweeps (below) came after this comparison.
- **Node count is not accuracy.** Equal node counts were used as the simplest like-for-like setting, but
  the two meshes place their nodes differently. The torque table above is the check.

Neither side was tuned for the comparison. FEMM's mesh sizes are those of the FEMM checks
(`polecraft.femm`); Pole-Craft's are its defaults, and its fine mesh is a smaller `size`
(0.397) found only to match the node count.

## Parallel sweeps

`run_sweep(..., workers=N)` runs the cases of a sweep in N processes at once. Measured with
[benchmarks/parallel_sweep.py](../benchmarks/parallel_sweep.py) on the machine above, results in
[benchmarks/parallel_sweep.json](../benchmarks/parallel_sweep.json). The sweep is the reference design with 2
placeholder magnets (remanence 1.2 and 1.4 T) by 8 wire sizes, 16 cases. Each case meshes the
repeating slice and solves the torque at 48 rotor angles over one electrical cycle at 10 A peak.
The times are the best of 2 runs, from the call to the returned results, including starting the processes.

| Workers | Wall time (s) | Speed-up | Per worker | Same results as serial |
|---:|---:|---:|---:|---|
| 1 | 37.0 | 1.00 | 100% | yes |
| 2 | 20.2 | 1.84 | 92% | yes |
| 4 | 11.2 | 3.29 | 82% | yes |
| 8 | 8.0 | 4.60 | 58% | yes |
| 12 | 8.8 | 4.22 | 35% | yes |
| 16 | 8.2 | 4.50 | 28% | yes |

"Same results" means equal to the last digit, not just close: each case is solved by the same
code in the same order wherever it runs.

The speed-up stops at about 4.6, at 8 workers, the number of physical cores (the 16 logical cores are
8 cores with two threads each). Each case also gets slower as workers are added: about 2.3 s with
one worker and 3.3 s with 8, because the cores share memory bandwidth and run at a lower clock when all are busy.
Beyond 8, each worker gets
half a core. Setting the maths libraries to one thread a process (`OPENBLAS_NUM_THREADS=1`, `OMP_NUM_THREADS=1`)
did not help: 9.8 s at 8 workers. Starting 8 processes and importing Pole-Craft
took 0.5 s (a sweep of 8 cases that need no field solve), so short sweeps gain less. On this machine, use
as many workers as physical cores; `workers=None` takes every logical core, which here is no faster.

## The GPU

With the optional `gpu` extra and an NVIDIA card, `polecraft.core.compute.solve_batch` can solve many
linear systems together on the GPU. Measured with [benchmarks/gpu_batch.py](../benchmarks/gpu_batch.py)
on the machine above, whose card is an NVIDIA GeForce RTX 3050 Laptop GPU with 4 GB (CuPy 14.2.0, CUDA 12.9
libraries, driver 566.07); results in [benchmarks/gpu_batch.json](../benchmarks/gpu_batch.json). The systems
are real ones, taken from field solves of the reference design at currents from 0 to 60 A peak, so the
steel is saturated differently in each. The processor solves them one after another on one core with
SuperLU; the GPU solves all of a batch at once by conjugate gradients. Best of 3 runs, in seconds, the
GPU's first-use set-up not counted.

| Model | Unknowns | Systems | Processor (s) | GPU (s) | GPU against processor | "auto" chose |
|---|---:|---:|---:|---:|---:|---|
| slice, default mesh | 2,386 | 1 | 0.006 | 0.217 | 39.2 times slower | cpu (too small to test) |
| slice, default mesh | 2,386 | 8 | 0.053 | 0.221 | 4.2 times slower | cpu (too small to test) |
| slice, default mesh | 2,386 | 32 | 0.208 | 0.255 | 1.2 times slower | cpu |
| slice, default mesh | 2,386 | 128 | 0.847 | 0.383 | 2.2 times faster | gpu |
| slice, default mesh | 2,386 | 512 | 3.443 | 1.379 | 2.5 times faster | gpu |
| slice, mesh size 0.5 | 7,418 | 1 | 0.026 | 0.385 | 15.0 times slower | cpu (too small to test) |
| slice, mesh size 0.5 | 7,418 | 8 | 0.214 | 0.418 | 2.0 times slower | cpu |
| slice, mesh size 0.5 | 7,418 | 32 | 0.889 | 0.483 | 1.8 times faster | gpu |
| slice, mesh size 0.5 | 7,418 | 128 | 3.571 | 1.663 | 2.1 times faster | gpu |
| slice, mesh size 0.5 | 7,418 | 512 | 13.682 | 6.158 | 2.2 times faster | gpu |
| whole machine, default mesh | 14,310 | 1 | 0.036 | 0.789 | 21.8 times slower | cpu (too small to test) |
| whole machine, default mesh | 14,310 | 8 | 0.291 | 0.816 | 2.8 times slower | cpu |
| whole machine, default mesh | 14,310 | 32 | 1.165 | 1.609 | 1.4 times slower | cpu |
| whole machine, default mesh | 14,310 | 128 | 4.724 | 6.142 | 1.3 times slower | cpu |

What this shows:

- **One system is far quicker on the processor**, at every size: a direct solve takes milliseconds, and
  conjugate gradients need some hundreds of steps (about 400 on the default slice), each a round trip to the
  GPU. So `solve(problem)` and every study stay on the processor unless the GPU is named.
- **Large batches of slice-sized systems are about twice as fast on this GPU** as on one processor core,
  2.5 times at best. On the whole machine the GPU lost at every batch size tried: the number of steps grows
  with the size of the model.
- **This is less than the parallel sweep above gives.** Eight processor cores gave 4.6 times; this card
  gives 2.5 times at best over one core. On this laptop the processor cores are the faster way to run a
  sweep. A card with more memory bandwidth and faster double-precision arithmetic may do better; that has
  not been measured.
- **The two give the same answers**: the largest difference in any system was 8 parts in a million million
  of the answer's size.
- **"auto" followed the measurements.** The last column is what a timing test on the first batch of each
  size chose; batches under 20,000 unknowns in all are not tested and go to the processor.

Nothing in Pole-Craft's studies uses `solve_batch` yet, so installing the `gpu` extra does not speed up
any study today.

## Batched maps

`flux_map(..., workers=N)` solves N grid points of a flux map at once, each in its own process. The
efficiency map, and the copper and core loss in it, are worked out from the flux map in well under a
second, so the flux map is the part worth speeding up. Measured with
[benchmarks/flux_map_workers.py](../benchmarks/flux_map_workers.py) on the machine above, results in
[benchmarks/flux_map_workers.json](../benchmarks/flux_map_workers.json). The map is of the reference design's
repeating slice at the default mesh (2,480 nodes), placeholder steel and magnet with the M270-35A loss data:
7 by 7 d and q currents up to 20 A, 24 rotor angles each and one more for the core loss, 1,225 field solves.
One run of each.

| Workers | Flux map (s) | Speed-up | Efficiency map (s) | Same as looped |
|---:|---:|---:|---:|---|
| 1 | 69.8 | 1.00 | 0.2 | yes |
| 2 | 40.6 | 1.72 | 0.2 | yes |
| 4 | 23.3 | 3.00 | 0.3 | yes |
| 8 | 15.4 | 4.54 | 0.2 | yes |

"Same as looped" means every value of the flux map (linkages, torque, the three parts of the core loss)
and of the efficiency map from it equal to the last digit, with the default SuperLU solver. The map's
settings (machine, mesh, materials) reach the workers through a temporary file. An earlier version passed
them as each process's start-up arguments; on Windows each start then waited about 1.2 s for the one
before it, and 8 workers gave 3.15 times (20.1 s, with the same model before the steel was stacked). Now
the gain at 8 workers, 4.5, is about the sweep's 4.6. What is left is arithmetic (49 points on 8 workers
take 7 rounds, the last with one point, where an even share would be 6.1) and the slowing of each solve
when every core is busy, seen in the sweep above.

Why processes and not the GPU: in the looped map, 58 % of the time is in the sparse linear solves, and the
rest is assembly, the materials, building the problems and the results, which stay on the processor. The
GPU measured at most 2.5 times one core on the linear solves of slice-sized batches, so on this machine it
could make a map at most about 1.5 times faster (1 / (0.42 + 0.58 / 2.5)), against 4.5 from 8 processes.
That figure is worked out from the measurements, not measured, and on the whole machine the GPU was slower
than one core.

## Repeating it

```
pip install -e ".[dev,mesh]"
python benchmarks/femm_comparison.py
python benchmarks/parallel_sweep.py
python benchmarks/gpu_batch.py
python benchmarks/flux_map_workers.py
```

The FEMM comparison took 15 and 40 minutes on two runs, nearly all of it FEMM. Do not use the
computer for anything else meanwhile. It overwrites `benchmarks/baseline.json`.

The parallel sweep timing takes about 3 minutes and overwrites `benchmarks/parallel_sweep.json`. The GPU
timing needs `pip install -e ".[gpu]"` as well, takes a few minutes and overwrites `benchmarks/gpu_batch.json`. The map timing takes about 3 minutes
and overwrites `benchmarks/flux_map_workers.json`. To time Pole-Craft alone, from Python:

```python
from polecraft.benchmark import time_machine
run = time_machine(machine, materials, angles, current=10.0, full=True)
print(run.report())
```
