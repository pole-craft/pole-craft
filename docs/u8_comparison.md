# Comparison with a measured motor: the U8 class

The motor in the MIT Mini Cheetah actuator is a U8-class outer-rotor motor
with 42 poles. Its published figures are compared here with what Pole-Craft
computes for it. The tests in `tests/studies/test_u8_comparison.py` hold
the calibration and the verdicts of the checks table, within stated
tolerances, so those stay true as the code changes. The sensitivity sweeps
and tables, the cogging figures and the reference-design column were
computed once (last on 2026-12-16) and are not re-checked by the tests.

## Sources

- **Katz 2018**: B. G. Katz, *A low cost modular actuator for dynamic
  robots*, SM thesis, MIT, 2018. The motor itself (section 2.2.1), torque
  against current (figure 2-3), cogging (section 2.5.2, figure 2-22), current
  control (section 2.4) and heating (section 2.5.3).
- **Urs 2022**: K. Urs, C. Enninful Adu, E. J. Rouse and T. Y. Moore,
  *Alternative metrics to select motors for quasi-direct drive actuators*,
  arXiv:2202.12365, 2022. Table 1 (page 8) and figure 1 (page 2), for the
  T-Motor U8 itself.
- **T-Motor**: the maker's published specification for the U8, for the
  rotor's outer diameter, 87 mm.

Only numbers are kept, in `tests/data/u8/measured.yaml`. The plotted curves
were read from the thesis's vector paths, not by eye. As a check, the
digitised cogging curve has an RMS of 0.0226 N m, and the thesis states
0.0228 N m.

## The design file

`tests/data/u8/u8_class_36s42p.yaml`. Each dimension in it carries a
comment saying where it comes from.

**From sources:**

- the air-gap diameter, 81 mm, the stack length, 8.2 mm, and 21 pole pairs
  (Katz 2018, section 2.2.1);
- the rotor's outer diameter, 87 mm (T-Motor's published figure);
- 36 slots, as in the U8. That agrees with the thesis's cogging, which is
  mostly at 12 times the electrical frequency: LCM(36, 42) / 21 = 12;
- the delta connection (Urs 2022, table 1).

Urs 2022 (table 1) gives a gap radius of 40.8 mm and a length of 8.0 mm.
The radius lies on the design's gap, between the tooth tips at 40.25 mm and
the magnet face at 40.75 mm, to within its stated 0.1 mm. The design keeps
the thesis's 8.2 mm length. Figure 1 of Urs 2022 marks the rotor and stator
thicknesses on a photograph but gives no figure for either, so neither
source fixes them.

**Everything else is an estimate.** That covers the gap (0.5 mm), how the
2.75 mm between the magnet face and the rotor's outside is shared by magnet
(1.5 mm) and rotor yoke (1.25 mm), the magnet arc, the teeth, the slots, the
stator yoke and the wire. The steel and the magnet are the library's
placeholders. Stator and rotor are taken as laminated at a stacking factor
of 0.95, also an estimate, and the magnet is solved at the 25 °C of the
bench test. How far the main estimates and the steel move the results is
shown under "Sensitivity to the estimates" below.

The design is wound in delta, as the U8 is. The thesis's currents are line
currents, √3 times the current in one delta phase, and the model is solved
at the phase currents that give them. The studies take the phase currents
as sinusoidal and leave out the third-harmonic current that the phase
back-EMFs drive round a closed delta; the design loads with a warning that
says so. A delta of N turns per coil acts at the terminals as a star of
N / √3 turns, and the tables below give inductance and resistance for that
equivalent star phase, a third of a delta phase's, so that they compare
directly with Katz's figures.

The wire is an estimate: one strand of 0.52 mm, the diameter that keeps
the copper per slot of the star description used before (14 wires of
0.5 mm).

## Calibration

The turns per coil are fitted, not predicted. The measured torque from 0 to
10 A has a slope of 0.0791 N m/A. The drawn line starts at 0.02 N m, so the
slope is used rather than torque divided by current. The model matches this
slope with 12.74 turns per coil in delta. The design uses 13, which gives
0.0808 N m/A, 2.1 % high; 12 turns would be 5.8 % low. In delta one turn
is a step of about 8 %, against 14 % in the star description used before,
whose nearest whole number was 4.8 % off.

The fit absorbs everything that sets the magnet's flux per turn: the
placeholder magnet, the estimated gap, magnet thickness and arc, and the
real loss of flux at the ends of a stack only 8.2 mm long. The model's end
factor (below) is close to 1 and optimistic, so most of that end loss is
carried by the fitted turns, by an amount not known. The turns are
therefore not a check of the model.

The two sources' torque constants differ by √3, which confirms the
convention. Urs 2022 gives 0.14 N m/A for the U8, divided by the current in
one delta phase. That current is the line current / √3. The ratio is 1.77
against √3 = 1.73.

## Checks

| Figure | Measured | Model | Verdict |
|---|---|---|---|
| Torque constant fall, low current to 40 A | 13 % (stated 12 %) | 3.2 % | **disagrees** |
| Inductance, star phase | about 30 µH (Katz); 23 µH (U8, 69 µH per delta phase) | 57 µH (56 in 2D, 1 from the end turns) | **disagrees, model 1.9 to 2.5 times higher** |
| Cogging, 12th electrical harmonic | 0.019 N m | 0.0007 to 0.0014 N m | not a check, see below |
| Turns per coil, delta | about 16, counted by eye | 13 | model 19 % lower |
| Phase resistance at 25 °C, star | 0.093 Ω (U8, 0.279 Ω per delta phase); 0.130 Ω (Katz, from the thermal figures) | 0.118 Ω (0.354 Ω per delta phase) | between them; the wire is estimated |
| Heat capacity | 32 J/K (winding, lumped) | 9.3 J/K (copper alone) | as intended, see below |

### Sensitivity to the estimates

The design as given is one choice among plausible ones. To see how far the
estimates could move the two figures that disagree, the design was swept
with `polecraft.studies.sweep.run_sweep` over every combination of:

| Input | Values swept | Design |
|---|---|---|
| Magnet thickness, with the rotor yoke taking the rest of the 2.75 mm | 1.0, 1.25, 1.5, 1.75, 2.0 mm (yoke 1.75 to 0.75 mm) | 1.5 mm |
| Tooth width | 2.4, 2.8, 3.2, 3.6 mm | 3.2 mm |
| Slot opening | 1.0, 1.5, 2.0, 3.0 mm | 1.5 mm |
| Steel, stator and rotor | the placeholder, M270-35A from the library | placeholder |

That is 160 cases, all of which solved. Each case is compared at the
measured torque constant, as the design is: its turns are fitted to the
measured 0.0791 N m/A (between 12.6 and 16.0 delta turns over the cases), and the
fall and the inductance are solved at the whole numbers on either side and
taken between them in proportion. The fall is from 5 A to 40 A; Ld and Lq are at 10 A,
with the end-turn part, as in the checks table. The gap, magnet arc, tooth
tips, slot depth, stator yoke and the magnet grade were not swept. The
sweep is `tests/data/u8/sweep_estimates.py`, a manual script that is not
part of the tests (about 10 minutes with 6 workers).

| Figure | Measured | Design as given, at the measured constant | Band over the sweep | Measured inside the band? |
|---|---|---|---|---|
| Torque constant fall, to 40 A | 13 % | 3.1 % (3.2 % at its 13 turns) | 0.4 to 14.3 % | **yes, at its edge only** |
| Ld, star phase | 30 µH (Katz); 23 µH (U8) | 55 µH (57 at its 13 turns) | 45 to 88 µH | **no**, both below it |
| Lq, star phase | 30 µH (Katz); 23 µH (U8) | 56 µH (58 at its 13 turns) | 47 to 87 µH | **no**, both below it |

The measured fall lies inside its band, but only at the edge. One case of
160 passes 12 % (14.3 %): the one with the thinnest magnet (1.0 mm), the
narrowest teeth (2.4 mm), the narrowest slot opening (1.0 mm) and M270-35A,
all at once. Six more pass 10 %, all with 2.4 mm teeth or a 1.0 mm opening.
That one case has an Ld of 81 µH, 2.7 to 3.5 times the measurements. The
measured inductances lie below their bands: the lowest Ld of any case is
45 µH (2.4 mm teeth, 3.0 mm opening, fall 3.1 %), 1.5 times Katz's 30 µH
and twice the U8's 23 µH.
The choices that raise the fall, narrow openings and thin magnets that need
more turns, also raise the inductance, so no case comes near both
measurements at once.

Nothing was tuned: the bands show what the estimates allow, not a better
design file.

### Saturation

The motor's torque constant falls 13 % by 40 A, but the model's falls only
3.2 %. Several unknown inputs were changed one at a time, at 13 turns, to
see how far each could move the fall:

| Change | Torque constant at 5 A | Fall at 40 A |
|---|---|---|
| None (the design as given) | 0.0808 N m/A | 3.2 % |
| Real M270-35A steel in place of the placeholder, stator and rotor | 0.0795 N m/A | 3.5 % |
| Teeth 2.4 mm wide instead of 3.2 | 0.0789 N m/A | 5.6 % |
| Teeth 2.0 mm wide instead of 3.2 | 0.0757 N m/A | 8.8 % |
| Stator yoke 1.5 mm instead of 2.5 | 0.0806 N m/A | 3.4 % |
| Magnet 1.0 mm, rotor yoke 1.75 mm | 0.0748 N m/A | 2.6 % |
| Magnet 2.0 mm, rotor yoke 0.75 mm | 0.0705 N m/A | 1.6 % |
| Slot opening 3.0 mm instead of 1.5 | 0.0759 N m/A | 1.4 % |
| 16 turns, as counted on the U8, with the magnet's remanence scaled by 0.80 to keep about the same torque constant | 0.0812 N m/A | 3.4 % |

Narrower teeth move the fall most. A wider slot opening removes most of it:
much of the model's own fall is leakage flux saturating the tooth tips, not
the teeth themselves. Within the fixed 87 mm rotor, a thicker magnet leaves
a thinner yoke that the magnet's own flux saturates: at 2.0 mm the torque
constant per turn is lower than at 1.5 mm, and the fall is smaller.

Combined, in the sweep above, the estimates reach the measured fall only at
one corner of their ranges, and there with an inductance still further from
the measurements. That leaves the design as given at about a quarter of the
measured fall.

**This gap is not explained.** Some causes lie outside the 2D model:

- the motor's real steel, which may saturate sooner than M270-35A;
- the magnets warming during the test;
- the current measurement at high current;
- saturation in the end regions.

The design file was not changed to close the gap: nothing physical yet says
which of these it is.

### Inductance

The model's inductance is 1.9 times Katz's value and 2.5 times the U8's.
It was 1.7 and 2.2 times in the star description used before: the 13 delta
turns act as 7.5 star turns, not 7, and inductance goes as the square of
the turns.
Both measurements come from fast transients: Katz used a current step
response, and Urs 2022 an LCR meter. At those frequencies eddy currents in
the magnets and the rotor iron keep some armature flux out of the rotor, and
a static 2D solution does not include this. The model itself bounds how much
that can matter. With the rotor yoke and the magnets made perfect flux
barriers, so that no armature flux enters the rotor at all, Ld falls only
from 57 to 34 µH, still above both measurements. A rotor yoke of fixed
permeability 50 or 5, a rough stand-in for a skin layer, gives 60.5 and
56.2 µH, about what the design gives: the thin yoke is already partly
saturated by the magnets. Rotor eddy currents cannot explain the gap.

Most of the inductance is on the stator side: slot, tooth-tip and gap
leakage, set by estimated dimensions. The slot opening matters most:

| Slot opening | Ld |
|---|---|
| 1.5 mm (the design) | 57 µH |
| 2.0 mm | 52 µH |
| 3.0 mm | 45 µH |

A wider opening also brings the cogging towards the measured value (below),
but it removes most of the model's saturation (above), so it narrows one gap
while widening the other. Even at 3.0 mm the model is 1.5 to 1.9 times the
measurements. Inductance also goes as the square of the turns, and the
turns were fitted through the placeholder magnet. Taking the U8's counted
16 turns would make the gap larger: 16 turns at a 3.0 mm opening give
68 µH.

### Cogging

The model's cogging does not settle as the mesh is refined. Its peak is
0.0014, 0.0012 and 0.0007 N m at mesh sizes 0.5, 0.35 and 0.25, as found
for the reference motor. It also depends strongly on two estimated
dimensions:

| Slot opening | Magnet arc | Cogging peak |
|---|---|---|
| 1.5 mm | 0.85 | 0.0007 to 0.0014 N m |
| 3.0 mm | 0.85 | 0.010 N m |
| 1.5 mm | 0.75 | 0.006 N m |
| 1.5 mm | 0.95 | 0.0035 N m |
| 3.0 mm | 0.95 | 0.015 N m |

The changed designs were solved at mesh size 0.5.

The measured slot harmonic, 0.019 N m, is within the reach of these
unknowns, so the order of magnitude is plausible but not checked.

Half of the measured cogging is a first harmonic of the electrical cycle
(0.018 N m), which comes from build tolerances. An ideal model cannot have
it.

### Heating

Katz measured a thermal resistance of 1.23 K/W and a thermal mass of 32 J/K
for the windings. These figures are self-consistent: 60 W gives
25 + 1.23 × 60 = 99 °C.

The stall-heating estimate (`polecraft.studies.stall_heating`) takes the
copper alone, with no heat leaving it. Its copper holds 9.3 J/K, 29 % of
Katz's lumped figure; the rest is the stator iron and insulation that the
lumped figure includes.

At 15.4 A of line current from 25 °C:

- the worst phase reaches 100 °C in 7.3 s;
- the lumped 32 J/K, with no heat leaving it either and the resistance
  rising the same way, would take 50 s.

The estimate is on the safe side, as intended. It answers how long a hold
of a few seconds can last, not a continuous rating.

## Beside the reference design

Both are 36-slot, 42-pole outer-rotor motors with placeholder materials,
solved the same way.

| | Reference design | U8 model |
|---|---|---|
| Rotor outer diameter | 90 mm | 87 mm |
| Stack length | 12 mm | 8.2 mm |
| Turns per coil | 20, star | 13, delta (7.5 as a star) |
| Torque constant at 5 A of line current | 0.320 N m/A | 0.0808 N m/A |
| Torque constant per turn and metre of stack, as a star | 1.33 | 1.31 |
| Torque constant fall at 40 A | 28 % | 3.2 % |
| d-axis inductance, star phase | 631 µH | 57 µH |
| Phase resistance, star phase | 0.956 Ω at 100 °C | 0.118 Ω at 25 °C |
| End factor (end-effect correction) | 0.996 | 0.996 |

The end factor comes out at about 0.995 to 0.996 for every design tried. It
leaves out the leakage between poles at the stack ends and the slotting,
and takes the steel as ideal, so it is optimistic: it is not an estimate of
the real end loss of a short stack, which is likely larger and is not
known.

Per turn and per metre of stack, the two give torque within 2 % of each
other, so the reference design is of the U8's class. Its larger fall at
40 A comes from 20 turns against 7.5 star turns: the same current drives
almost three times the ampere-turns.

## What this means

The model reproduces the torque constant only through a fitted turn count.
The design as given understates saturation by a large and unexplained
margin; the swept estimates reach the measured fall only at one corner of
their ranges, and then with a higher inductance. It overstates
inductance by about twice, and no combination of the swept estimates brings
it down to the measurements; rotor eddy currents in the measurements cannot
account for that either, and the estimated slot opening can account for
part.

Until real steel and magnet data and measured dimensions of one motor are
available, treat the model's figures as follows:

- **At low current:** a design comparison, not a prediction.
- **Torque at peak current:** optimistic.
- **Inductance:** pessimistic for current-control bandwidth.
