# Limitations

What Pole-Craft does not do, and where its results are known to differ from
other programs and from measured motors. Read it before you rely on a number.

## Materials

- **There is no real magnet grade.** The library's magnet is a placeholder
  (remanence 1.2 T, with a temperature coefficient) and has no coercivity or
  demagnetisation data. No result made with it describes a real motor.
- One measured steel, M270-35A, from its maker's brochure, as typical values.
  Above the 1.8 T where its table ends, the curve is extended by a stated rule.
- A design file names its materials, but the studies solve with the models you
  give them under those names. `polecraft report` and `polecraft animate` take
  the grades the library holds and put a placeholder in place of the rest.
  `polecraft solve` always uses a formula steel and a stand-in magnet.

## Machines

- Surface-magnet motors only, outer rotor (`qdd_outer`) or inner rotor
  (`qdd_inner`). Other types can be added by a
  [plug-in](architecture.md). The inner-rotor type and plug-ins are in the
  development version and not yet in a release.
- A three-phase winding with a coil on every tooth, in star or delta. The coils
  of a phase are all in series: parallel branches cannot be described.
- Teeth with parallel sides and slots with an opening. A closed slot cannot be
  described.
- A delta winding is solved with sinusoidal phase currents: the third-harmonic
  current that circulates in a closed delta is left out.

## The 2D model

- The field is solved in the cross-section. Flux lost at the ends of the stack
  is not in it, so torque and back-EMF are on the high side, most for short,
  wide motors.
- The end-effect factor is a rough correction, and no result has it applied:
  multiply torque or back-EMF by it yourself. Without magnet overhang it comes
  out near 1 (0.996 to 0.999), likely too optimistic for a short stack. With
  overhang it can be far above 1: 1.18 for the outer-rotor published motor
  (5 mm on a 35 mm stack), which its measurements do not bear out.
- End-turn inductance is an estimate from a formula.
- `skew_deg` is read from the design file but no calculation uses it.
- The design file's magnet overhang enters only the end-effect factor and the
  mass.

## Losses and heat

- Losses counted: DC copper loss and core loss. Not counted: skin and proximity
  effect, eddy currents in magnets, windings and solid steel, friction,
  windage and the drive's own loss. A solid rotor yoke is given the sheet's
  loss data, so its loss is too low. A design that does not say whether its
  rotor is laminated gets a solid one.
- Core loss is that of the sheet as measured in a sine-wave field, with no
  allowance for cutting or stress. Part of it may come from the loss formula
  beyond the measured flux density; a `BeyondFitWarning` says so. The rotor's
  hysteresis loss is a lower bound.
- There is no thermal simulation. The stall-heating estimate takes the copper
  alone with no heat leaving it, so it covers a hold of a few seconds, not a
  continuous rating.
- No mechanical stress, vibration or noise.

## Numerical

- Results depend on the mesh. Torque and back-EMF change very little with a
  finer one; cogging torque is far more sensitive and needs `size` 0.5 or finer.
- The cogging torque of the 36-slot, 42-pole motor is about a thousandth of its
  torque and does not settle as the mesh is refined, in Pole-Craft or in FEMM.
  Take it as an order of magnitude.

## Using it

- There is no graphical interface. Four commands (`mesh`, `solve`, `report`,
  `animate`) cover the first steps; most studies are run from Python.
- Anything that solves a field needs the optional Gmsh package.
- A sweep store is matched by its swept paths and base design only. Delete or
  rename it after changing the evaluation, the materials or the Pole-Craft
  version, or old results are returned.

## What has not been checked

Core loss, efficiency, demagnetisation and the end-effect correction have not
been compared with FEMM or with measurements.

## Differences from other results

### Against FEMM

On the same 2D model, Pole-Craft and FEMM 4.2 agree closely: the gaps and the
tolerances of every case are listed in [accuracy.md](accuracy.md). This shows
that the field is solved correctly for the model. It does not show that the
model is a real motor.

### Against published motors

Six motors that others built and tested are modelled from their published
dimensions in [published_motors.md](published_motors.md). The steel is assumed,
as no source gives its grade with a curve.

- Back-EMF and the torque of the inner-rotor motors are close to the authors'
  2D models and somewhat above most measurements, as expected of a model that
  leaves out the ends.
- Cogging torque is the loosest, and was compared for four of the six. On two
  it is 2 to 22 % above the authors' models and further above their
  measurements. On the other two it is well below their figures (44 % and
  72 % below their models; the second assumes steel that does not saturate).
- **Not explained:** the inductance of one 12-slot, 10-pole motor is well
  below its authors' figure, and the torque of the outer-rotor motor is about a
  tenth above its author's model although its back-EMF agrees.

### Against a measured U8-class motor

In [u8_comparison.md](u8_comparison.md) most of the motor's dimensions are
estimates and its turns are fitted to the measured torque constant.

- **Not explained:** the measured torque constant falls 13 % at peak current;
  the model's falls about 3 %. Torque at high current is therefore likely to be
  optimistic.
- **Not explained:** the model's inductance is about twice the measured value.
- Neither gap was tuned away.
