# Worked example: a QDD motor from its design file

The 36-slot, 42-pole outer-rotor motor of
[qdd_outer_36s42p.yaml](../designs/qdd_outer_36s42p.yaml), about 90 mm across,
taken from the file to its torque-speed curve on a 24 V drive.

**Read this first.** The dimensions are placeholders typical of a motor of this
class, and there is no real magnet grade: the magnet below is a placeholder.
The numbers show how the steps fit together and how to read them. They are not
the performance of any motor. What else the model leaves out is in
[limitations.md](limitations.md).

Run the blocks in order, in one Python session or one script, in a folder that
holds the design file. It needs the mesher (`pip install "polecraft[mesh]"`) and
version 0.0.6 or newer. It takes under a minute on a laptop. Numbers can differ
slightly from those shown, because the mesher does on different systems.

The same steps as one script:
[qdd_motor_start_to_finish.py](../examples/qdd_motor_start_to_finish.py).

## 1. The design and its winding

```python
from polecraft import load_design, machine_for
from polecraft.core.winding import end_winding_inductance, phase_winding

design = load_design("qdd_outer_36s42p.yaml")
machine = machine_for(design)
winding = phase_winding(machine)

print(f"{design.slots} slots, {design.poles} poles; repeating slice 1/{machine.symmetry().periods}")
print(f"{winding.series_turns} turns in series per phase, {winding.connection}")
print(f"Phase resistance {1e3 * winding.resistance():.1f} mOhm at {design.winding.temperature_C:.0f} C")
```

```text
36 slots, 42 poles; repeating slice 1/6
240 turns in series per phase, star
Phase resistance 956.3 mOhm at 100 C
```

The field repeats every sixth of the machine, so only that sixth is solved. The
resistance is the DC value at the winding temperature in the file.

## 2. Mesh and materials

```python
from polecraft.core.materials import load_material
from polecraft.core.mesh import build_mesh

mesh = build_mesh(machine.build_geometry())
materials = {
    "M270-35A": load_material("M270-35A"),
    "N42SH": load_material("generic_NdFeB_placeholder"),
}
print(f"{len(mesh.nodes)} nodes, {len(mesh.triangles)} triangles")
```

```text
2480 nodes, 4838 triangles
```

The design file names the steel and the magnet; the studies solve with what you
give them under those names. M270-35A is measured data from its maker's
brochure. The library has no N42SH, so a placeholder stands in for it, at the
file's 80 C.

## 3. Torque and back-EMF

```python
from polecraft.studies.back_emf import back_emf
from polecraft.studies.loaded_torque import loaded_torque

current = 10.0  # A, peak in each phase
load = loaded_torque(machine, mesh, materials, current, points=12)
emf = back_emf(machine, mesh, materials, speed=100.0, points=24)  # rad/s

print(f"Mean torque at {current:.0f} A: {load.mean:.3f} N m")
print(f"Torque constant {load.constant:.4f} N m/A")
print(f"Back-EMF constant {emf.constant:.4f} V s/rad")
print(f"1.5 x back-EMF constant x current: {1.5 * emf.constant * current:.3f} N m")
```

```text
Mean torque at 10 A: 2.953 N m
Torque constant 0.2953 N m/A
Back-EMF constant 0.2005 V s/rad
1.5 x back-EMF constant x current: 3.007 N m
```

The last line is a check you can make on any design: the torque from the solved
field and the torque expected from the back-EMF are two separate routes to the
same number. Here they should agree closely. A larger gap means saturation at
that current, or currents at the wrong angle to the magnets.

## 4. Inductance

```python
from polecraft.studies.inductance import inductance

result = inductance(machine, mesh, materials, current=2.0)
end = end_winding_inductance(machine).estimate
print(f"d axis {1e6 * result.d:.1f} uH, q axis {1e6 * result.q:.1f} uH, of which end turns {1e6 * end:.1f} uH")
```

```text
d axis 633.9 uH, q axis 628.8 uH, of which end turns 6.9 uH
```

The end turns lie outside the 2D field. Their inductance is an estimate from a
formula, already included in the two figures. Against the one published motor of
this class compared so far, the model's inductance is about twice the measured
value ([u8_comparison.md](u8_comparison.md)), so treat it with caution.

## 5. Motor constant, end effect and stall

```python
from polecraft.studies.end_effect import end_effect
from polecraft.studies.mechanical import motor_constant
from polecraft.studies.stall_heating import stall_heating

ends = end_effect(machine)
km = motor_constant(load.constant, winding)
stall = stall_heating(
    winding, current, start_temperature=25.0, limit_temperature=120.0,
    torque_constant=load.constant,
)
print(f"Motor constant {km:.3f} N m per root W")
print(f"End-effect factor {ends.factor:.3f}")
print(f"Holding {current:.0f} A at stall: {stall.time_to_limit:.1f} s from 25 C to 120 C")
```

```text
Motor constant 0.247 N m per root W
End-effect factor 0.996
Holding 10 A at stall: 6.1 s from 25 C to 120 C
```

The end-effect factor is for multiplying 2D torque and back-EMF. Nothing above
has it applied, and nothing applies it for you. It is a rough estimate and is
likely to be optimistic for a motor this short. The stall time
takes the copper alone, with no heat leaving it, so it answers how long a hold
of a few seconds can last. It is not a continuous rating.

## 6. Torque against speed on a 24 V drive

```python
import math

import numpy as np

from polecraft.studies.flux_map import flux_map
from polecraft.studies.torque_speed import phase_limits, torque_speed

voltage, limit = phase_limits(winding, 24.0, 10.0)  # DC bus volts, peak terminal amperes
fmap = flux_map(
    machine, mesh, materials,
    np.linspace(-limit, 0.0, 4), np.linspace(0.0, limit, 4), points=12,
)
rpm = np.array([0.0, 200.0, 400.0, 600.0, 800.0])
curve = torque_speed(
    fmap, rpm * math.pi / 30.0, voltage, limit, winding.resistance(), end
)
print(f"Flat up to {curve.base_speed * 30.0 / math.pi:.0f} rpm at {curve.base_torque:.2f} N m")
for speed, torque, amperes in zip(rpm, curve.torque, curve.current):
    print(f"{speed:5.0f} rpm {torque:6.2f} N m {amperes:5.1f} A")
```

```text
Flat up to 197 rpm at 2.95 N m
    0 rpm   2.95 N m  10.0 A
  200 rpm   2.94 N m  10.0 A
  400 rpm   1.79 N m   7.1 A
  600 rpm   1.04 N m   7.4 A
  800 rpm   0.61 N m   8.9 A
```

Up to the base speed the current limit sets the torque. Above it the bus
voltage does, current is spent weakening the field, and the torque falls. This
winding has a high resistance, which takes most of the voltage at 10 A and so
sets the low base speed; above it the motor may take less than 10 A. The flux
map is solved once and the curve is read from it, so trying another bus voltage,
or a lower current limit, costs almost nothing. A higher limit needs a larger
map.

## Where to go next

Change a value in the design file, such as `geometry.magnet.thickness_mm` or
`winding.turns_per_coil`, and run the blocks again. To try many values at once,
see [sweep_a_design.py](../examples/sweep_a_design.py). Efficiency maps with core
loss are in
[torque_speed_and_efficiency.py](../examples/torque_speed_and_efficiency.py).
