# Comparison with published motors

Pole-Craft's results for five motors that other people designed, built and
tested, set beside the numbers they published. For each motor the sources
give two things to compare with: the authors' own 2D finite-element results
and their measurements on the prototype. The tests
(`tests/test_published_suite.py`) fail if a checked difference grows past its
tolerance, so anyone can rerun the comparison with `pytest`.

[accuracy.md](accuracy.md) shows that the field solution is right for a given
2D model, against FEMM. This page asks the next question: with a model built
from a published description, by someone who has never seen the motor, how
close are the results to the authors' models and to their tests?
[u8_comparison.md](u8_comparison.md) does the same for one motor whose
dimensions are mostly estimated.

## The motors

| Motor | Source | What it is |
|---|---|---|
| 12s8p | Liu 2019; Wu 2015 | Inner rotor, 12 slots, 8 poles, semi-closed slots, 100 mm stator, 50 mm stack. The two theses hold the same drawings: one design, built and measured twice. |
| 12s8p, open slots | Liu 2019 | The same rotor in a stator whose teeth have no tips. |
| 12s10p | Liu 2019 | The semi-closed stator with a 10-pole rotor. |
| 12s14p | Liu 2019 | The semi-closed stator with a 14-pole rotor. |
| 12s10p (Ishak) | Ishak, Zhu and Howe 2005 | Inner rotor, 12 slots, 10 poles, 100 mm stator, 50 mm stack: Machine A of the paper. |
| 27s18p, outer rotor | Vu Xuan 2012 | Outer rotor, 27 slots, 18 poles, 170 mm rotor, 35 mm stack: Machine B of the thesis. |

Sources:

- **Liu 2019**: Y. Liu, *Investigation of Magnetic Gearing Effect in
  Fractional Slot and Vernier Permanent Magnet Synchronous Machines*, PhD
  thesis, University of Sheffield, 2019.
- **Wu 2015**: D. Wu, *Effect of Magnetic Saturation in Fractional Slot PM
  Machines with Particular Reference to Terminal Voltage Distortion*, PhD
  thesis, University of Sheffield, 2015.
- **Ishak, Zhu and Howe 2005**: D. Ishak, Z. Q. Zhu and D. Howe,
  *Permanent-magnet brushless machines with unequal tooth widths and similar
  slot and pole numbers*, IEEE Transactions on Industry Applications 41(2),
  584-590, 2005; with their *Eddy-current loss in the rotor magnets of
  permanent-magnet brushless machines having a fractional number of slots per
  pole*, IEEE Transactions on Magnetics 41(9), 2462-2469, 2005.
- **Vu Xuan 2012**: H. Vu Xuan, *Modeling of Exterior Rotor Permanent Magnet
  Machines with Concentrated Windings*, PhD thesis, Delft University of
  Technology, 2012.

Only numbers are taken from them, into `tests/data/published/published.yaml`.
Tabulated values are used as printed. The others come from the plots: read
from the PDF's own lines where the plot is a drawing, with the axes scaled
from the tick marks, and traced from the picture for the 2005 paper, whose
figures are scans. Every value was read twice, independently.

## How the models were built

One design file a motor, in `tests/data/published/`. Each dimension in it
carries a comment saying whether the source states it, prints it on a
drawing, or leaves it to be derived or estimated.

- **The four Sheffield motors** are fully drawn: every dimension of the
  cross-section is from the theses' dimensioned drawings, except the corner
  radii, which are left out.
- **Ishak's motor**: the papers do not give the height of the tooth tip
  (scaled from a figure, about 2.9 mm) or the shaft diameter.
- **Vu Xuan's motor**: the tooth tip is scaled from the thesis's drawing of
  its own model. Each phase has three parallel branches; the design file
  holds the coils in series, and the comparison divides the back-EMF by
  three and gives each coil a third of the terminal current.
- **Magnets**: remanence 1.2 T and relative permeability 1.05, as every
  source states. Magnetised parallel for the Sheffield motors (not given)
  and Ishak's (stated), radially for Vu Xuan's (stated).
- **Steel**: assumed. No source gives a grade with a curve, so the library's
  M270-35A is used for all, at a stacking factor of 0.97.
- Pole-Craft solves the repeating slice at mesh size 0.5, and 0.35 for the
  cogging torque.

## Results

"Difference" is Pole-Craft's value less the published one, as a share of the
published one. Voltages are phase values in volts (peak, or RMS where the
row says so), torques in newton metres, inductances in millihenries.

| Case | Motor | Quantity | Against | Pole-Craft | Published | Difference | Tolerance |
|---|---|---|---|---:|---:|---:|---|
| `s8_emf_liu_fe` | 12s8p | back-EMF fundamental, 100 rpm | their 2D model | 4.683 | 4.711 | -0.6 % | 3 % |
| `s8_emf_liu_measured` | 12s8p | back-EMF fundamental, 100 rpm | their measurement | 4.683 | 4.508 | +3.9 % | 8 % |
| `s8_emf_wu_fe` | 12s8p | back-EMF fundamental, 400 rpm | their 2D model | 18.73 | 18.86 | -0.7 % | 3 % |
| `s8_emf_wu_measured` | 12s8p | back-EMF fundamental, 400 rpm | their measurement | 18.73 | 17.99 | +4.1 % | 8 % |
| `s8_cogging_liu_fe` | 12s8p | cogging torque, peak to peak | their 2D model | 0.7552 | 0.668 | +13.1 % | 25 % |
| `s8_cogging_liu_measured` | 12s8p | cogging torque, peak to peak | their measurement | 0.7552 | 0.552 | +36.8 % | reported only |
| `s8_cogging_wu_fe` | 12s8p | cogging torque, peak to peak | their 2D model | 0.7552 | 0.743 | +1.6 % | 25 % |
| `s8_cogging_wu_measured` | 12s8p | cogging torque, peak to peak | their measurement | 0.7552 | 0.538 | +40.4 % | reported only |
| `s8_static_5A_fe` | 12s8p | static torque, 5 A, largest | their 2D model | 3.155 | 3.203 | -1.5 % | 4 % |
| `s8_static_5A_measured` | 12s8p | static torque, 5 A, largest | their measurement | 3.155 | 3.119 | +1.2 % | 10 % |
| `s8_mean_10A_fe` | 12s8p | mean torque, 10 A on the q axis | their 2D model | 6.542 | 6.623 | -1.2 % | 4 % |
| `s8_mean_10A_measured` | 12s8p | mean torque, 10 A on the q axis | their measurement | 6.542 | 6.247 | +4.7 % | 10 % |
| `s8_ld_fe` | 12s8p | d-axis inductance | their 2D model | 3.782 | 3.61 | +4.8 % | 10 % |
| `s8_ld_measured` | 12s8p | d-axis inductance | their measurement | 3.838 | 3.81 | +0.7 % | 15 % |
| `s8o_emf_fe` | 12s8p, open slots | back-EMF fundamental, 400 rpm | their 2D model | 16.96 | 16.67 | +1.7 % | 3 % |
| `s8o_emf_measured` | 12s8p, open slots | back-EMF fundamental, 400 rpm | their measurement | 16.96 | 16.02 | +5.9 % | 8 % |
| `s8o_cogging_fe` | 12s8p, open slots | cogging torque, peak to peak | their 2D model | 1.969 | 1.613 | +22.1 % | 25 % |
| `s8o_cogging_measured` | 12s8p, open slots | cogging torque, peak to peak | their measurement | 1.969 | 1.441 | +36.6 % | reported only |
| `s8o_static_5A_fe` | 12s8p, open slots | static torque, 5 A, largest | their 2D model | 2.996 | 2.962 | +1.2 % | 4 % |
| `s8o_static_5A_measured` | 12s8p, open slots | static torque, 5 A, largest | their measurement | 2.996 | 2.817 | +6.4 % | 10 % |
| `s10_emf_fe` | 12s10p | back-EMF fundamental, 100 rpm | their 2D model | 5.228 | 5.236 | -0.2 % | 3 % |
| `s10_emf_measured` | 12s10p | back-EMF fundamental, 100 rpm | their measurement | 5.228 | 5.106 | +2.4 % | 8 % |
| `s10_static_5A_fe` | 12s10p | static torque, 5 A, largest | their 2D model | 3.666 | 3.73 | -1.7 % | 4 % |
| `s10_static_5A_measured` | 12s10p | static torque, 5 A, largest | their measurement | 3.666 | 3.591 | +2.1 % | 10 % |
| `s10_ld_fe` | 12s10p | d-axis inductance | their 2D model | 4.384 | 4.36 | +0.6 % | 10 % |
| `s10_ld_measured` | 12s10p | d-axis inductance | their measurement | 4.44 | 4.33 | +2.5 % | 15 % |
| `s14_emf_fe` | 12s14p | back-EMF fundamental, 100 rpm | their 2D model | 5.166 | 5.247 | -1.5 % | 3 % |
| `s14_emf_measured` | 12s14p | back-EMF fundamental, 100 rpm | their measurement | 5.166 | 5.219 | -1.0 % | 8 % |
| `s14_static_1A_fe` | 12s14p | static torque, 1 A, largest | their 2D model | 0.7405 | 0.736 | +0.6 % | 4 % |
| `s14_static_1A_measured` | 12s14p | static torque, 1 A, largest | their measurement | 0.7405 | 0.709 | +4.4 % | 10 % |
| `s14_static_5A_fe` | 12s14p | static torque, 5 A, largest | their 2D model | 3.687 | 3.659 | +0.8 % | 4 % |
| `s14_static_5A_measured` | 12s14p | static torque, 5 A, largest | their measurement | 3.687 | 3.597 | +2.5 % | 10 % |
| `ishak_emf_fe` | 12s10p (Ishak) | back-EMF fundamental, 400 rpm | their 2D model | 14.5 | 14.63 | -0.9 % | 3 % |
| `ishak_emf_measured` | 12s10p (Ishak) | back-EMF fundamental, 400 rpm | their measurement | 14.5 | 14.54 | -0.3 % | 8 % |
| `ishak_six_step_10A_fe` | 12s10p (Ishak) | mean torque, 10 A in two phases | their 2D model | 5.57 | 5.784 | -3.7 % | 4 % |
| `ishak_six_step_10A_measured` | 12s10p (Ishak) | mean torque, 10 A in two phases | their measurement | 5.57 | 5.859 | -4.9 % | 10 % |
| `ishak_cogging_fe` | 12s10p (Ishak) | cogging torque, peak to peak | their 2D model | 0.1295 | 0.231 | -43.9 % | reported only |
| `ishak_cogging_measured` | 12s10p (Ishak) | cogging torque, peak to peak | their measurement | 0.1295 | 0.181 | -28.5 % | reported only |
| `ishak_inductance_fe` | 12s10p (Ishak) | self less mutual inductance | their 2D model | 2.308 | 3.63 | -36.4 % | reported only |
| `ishak_inductance_measured` | 12s10p (Ishak) | self less mutual inductance | their measurement | 2.336 | 3.23 | -27.7 % | reported only |
| `vu_emf_fe` | 27s18p, outer rotor | back-EMF, RMS, 3150 rpm | their 2D model | 106.2 | 103.2 | +2.9 % | 3 % |
| `vu_emf_measured` | 27s18p, outer rotor | back-EMF, RMS, 3150 rpm | their measurement | 106.2 | 99.34 | +6.9 % | 8 % |
| `vu_mean_10A_fe` | 27s18p, outer rotor | mean torque, 10 A RMS on the q axis | their 2D model | 9.53 | 8.61 | +10.7 % | reported only |
| `vu_cogging_fe` | 27s18p, outer rotor | cogging torque, peak to peak | their 2D model | 0.3378 | 1.2 | -71.8 % | reported only |
| `vu_load_measured` | 27s18p, outer rotor | torque in the load test, 9.13 A RMS | their measurement | 8.72 | 7.868 | +10.8 % | reported only |

Rows marked "reported only" are worked out but not checked; the notes say why.

## What the differences show

**Back-EMF.** Against the authors' 2D models it is within 1.8 % for the five
inner-rotor motors and 2.9 % for the outer-rotor one. Against the
measurements it is 1.0 % low to 6.9 % high, and the authors' own models sit
the same way round: 0.5 to 4.8 % above their tests. A 2D model leaves out
the ends of the machine, where some of the magnets' flux is lost.

**Torque.** The torque for a given current follows the back-EMF, and so does
the comparison: within 3.7 % of the authors' models and 6.4 % of the
measurements for the inner-rotor motors. The static-torque curves of Liu
2019 carry no cogging torque (they follow the back-EMF's shape), so the
torque with no current at the same rotor angle is taken off ours.

**Cogging torque.** Against the authors' models it is 2 to 22 % high on the
Sheffield motors. It is the most sensitive quantity here: the two theses'
own models of the same motor differ by 11 %, and one of them prints 0.27 and
0.74 N m in two figures. The authors' models are 12 to 38 % above their own
measurements, so the comparison with the tests is reported, not checked.

**Inductance.** The d-axis inductance is within 4.8 % of Liu's models and
2.6 % of the measurements, with the end turns added for the latter.

## What is not explained

- **Ishak's inductance.** Ours is 28 to 36 % below the paper's. The motor is
  close to the Sheffield 12s10p one, for which ours agrees with Liu's within
  0.6 %; scaling that by the turns squared gives 2.3 mH, as ours does here,
  against the paper's 3.2 to 3.6 mH. We cannot say which is right.
- **Vu Xuan's torque.** Ours is 10.7 % above the thesis's model at the same
  current, though the back-EMF is only 2.9 % above. The thesis's own torque
  is 8 % below what its own back-EMF gives. The steel is not the cause:
  with the curve the thesis plots for its laminations, ours moves by 0.3 %.
  The load test, 10.8 % below ours, was run hot, with the torque worked out
  from the electrical output and the losses.
- **Vu Xuan's cogging torque** is compared with a figure for steel of
  constant permeability, and is not a like-for-like case.

## How far the assumptions move the results

Worked out once for the 12s8p motor, and not re-checked by the tests:

| Change | Back-EMF | Mean torque, 10 A | Cogging torque |
|---|---:|---:|---:|
| Magnets magnetised radially, not parallel | -1.9 % | -1.7 % | +5.6 % |
| Stacking factor 1 in place of 0.97 | +0.8 % | +1.0 % | -6.4 % |
| The placeholder steel in place of M270-35A | +0.7 % | +1.9 % | -17.0 % |

None of them is larger than the gap between the authors' models and their
tests. For Ishak's motor, taking the tooth tip's edge as 0.5 or 2.0 mm in
place of 1.0 mm moves the back-EMF by 0.3 % and the inductance by up to 11 %.

## Notes

- `s8_cogging_liu_measured`: Not checked: the authors' own 2D models are 12 to 38 % above their cogging measurements, so the gap says more about the prototypes than about a 2D model.
- `s8_cogging_wu_measured`: Not checked: the authors' own 2D models are 12 to 38 % above their cogging measurements, so the gap says more about the prototypes than about a 2D model.
- `s8o_cogging_measured`: Not checked: the authors' own 2D models are 12 to 38 % above their cogging measurements, so the gap says more about the prototypes than about a 2D model.
- `ishak_cogging_fe`: Not checked: small (2 % of the torque) and set by the magnet arc, which the paper gives only as 17 mm. Read on the bore it is 0.95 of a pole (used here); on the magnet, 0.98; the drawings show 1. Those three give 0.13, 0.18 and 0.20 N m.
- `ishak_cogging_measured`: Not checked: the authors' own 2D models are 12 to 38 % above their cogging measurements, so the gap says more about the prototypes than about a 2D model.
- `ishak_inductance_fe`: Not explained. No estimate in the design file moves ours by more than 12 %. The paper prints the predicted self-inductance as 3.03, 3.3 and 3.303 mH in three places.
- `ishak_inductance_measured`: Not explained. No estimate in the design file moves ours by more than 12 %. The paper prints the predicted self-inductance as 3.03, 3.3 and 3.303 mH in three places.
- `vu_mean_10A_fe`: Not explained. The thesis's torque is 8 % below what its own back-EMF gives at this current (3 E I over the speed: 9.39 N m); ours is 1.5 % below what ours gives. With the thesis's own steel curve ours changes by 0.3 %.
- `vu_cogging_fe`: Their figure is for steel of constant permeability; ours saturates.
- `vu_load_measured`: Windings at 97 C and magnets warm in the test, the torque worked out from the electrical output and the losses; ours is at 20 C.

## Not compared

- The closed-slot stator of Liu 2019 and Wu 2015: its slots have no
  opening, which the machine model here cannot describe.
- The dual three-phase winding of Liu 2019, and the ferrite machine of Vu
  Xuan 2012, whose stator dimensions disagree between the thesis's table
  and its drawing.
- Losses, efficiency and temperatures.

Made on 2026-12-26 with Pole-Craft 0.0.6, Python 3.11.5, on Windows 10, in 102 s.
