# Accuracy: Pole-Craft against FEMM 4.2

Every number Pole-Craft gives here is checked against FEMM 4.2, an
independent and widely used 2D finite-element program, on the same 2D
model: the same geometry, steel table, magnet and currents. The table lists
each comparison of the benchmark suite with the largest gap allowed; the
tests (`tests/test_benchmark_suite.py`) fail if any gap grows past it, so
anyone can rerun the check with `pytest`. FEMM's results are stored in
`tests/data/femm/` with the scripts that made them.

What this shows is that the 2D field solution and the quantities taken
from it are right for the model. It does not show that the model is right
for a real motor: both programs leave out the ends of the machine, and the
magnet is a placeholder (remanence 1.2 T, relative permeability 1.05), not a
real grade. How the model compares with a measured motor is in
[u8_comparison.md](u8_comparison.md).

- Designs: `designs/qdd_outer_36s42p.yaml` (36 slots, 42 poles, the
  reference motor), `designs/qdd_outer_12s10p.yaml` (12 slots, 10 poles)
  and, with the rotor inside the stator, `designs/qdd_inner_12s10p.yaml`.
- Steel: the placeholder curve `generic_35A_placeholder`, or the library's
  measured typical M270-35A curve, both stacked as the design files say.
- Pole-Craft solves the repeating slice on its default mesh (size 1), size
  0.5 for the inductances and 0.35 for the 12s10p cogging and loaded ripple.
  FEMM solves the whole machine, on a mesh twice as fine as its normal one
  for the static cases and the cogging, and on its normal mesh over a cycle.
- Currents are peak phase currents, on the q axis (the most torque per
  ampere) unless the case says d axis. Inductances are those of the 2D
  model, without end turns.

## Results

| Case | Design | Steel | Quantity | Pole-Craft | FEMM | Gap | Gap is | Tolerance |
|---|---|---|---|---:|---:|---:|---|---|
| `reference_torque_10A` | 36s42p | placeholder | static torque, 10 A | 3.1651 | 3.1696 | 0.14 % | of FEMM's value | 1 % |
| `reference_torque_40A` | 36s42p | placeholder | static torque, 40 A | 9.2091 | 9.1873 | 0.24 % | of FEMM's value | 1 % |
| `reference_linkage_10A` | 36s42p | placeholder | phase flux linkage, 10 A | 0.0033835 | 0.0034357 | 0.46 % | worst phase, of the largest | 1 % |
| `reference_gap_field_10A` | 36s42p | placeholder | air-gap field, main wave, 10 A | 1.0257 | 1.0241 | 0.15 % | of FEMM's value | 1 % |
| `reference_emf_fundamental` | 36s42p | placeholder | back-EMF, fundamental | 21.392 | 21.361 | 0.15 % | worst phase, of FEMM's value | 0.5 % |
| `reference_emf_waveform` | 36s42p | placeholder | back-EMF, waveform | 0.0419 V | peak 20.01 V | 0.21 % | largest difference, of the peak | 1 % |
| `reference_magnet_flux` | 36s42p | placeholder | magnet flux linkage (d axis) | 0.010176 | 0.010173 | 0.03 % | of FEMM's value | 0.5 % |
| `reference_lq_10A` | 36s42p | placeholder | q-axis inductance, 10 A | 0.00060539 | 0.00060694 | 0.26 % | of FEMM's value | 1 % |
| `reference_lq_40A` | 36s42p | placeholder | q-axis inductance, 40 A | 0.00039892 | 0.00039954 | 0.16 % | of FEMM's value | 1 % |
| `reference_ld_10A` | 36s42p | placeholder | d-axis inductance, 10 A | 0.00063023 | 0.00063278 | 0.40 % | of FEMM's value | 1 % |
| `reference_ld_40A` | 36s42p | placeholder | d-axis inductance, 40 A | 0.00057957 | 0.00058051 | 0.16 % | of FEMM's value | 1 % |
| `reference_loaded_mean` | 36s42p | placeholder | torque over a cycle at 10 A, mean | 3.1662 | 3.1665 | 0.01 % | of FEMM's value | 1 % |
| `reference_loaded_ripple` | 36s42p | placeholder | torque over a cycle at 10 A, peak to peak | 0.011956 | 0.012845 | 6.91 % | of FEMM's value | reported only |
| `small_torque_10A` | 12s10p | placeholder | static torque, 10 A | 0.47219 | 0.47377 | 0.33 % | of FEMM's value | 1 % |
| `small_torque_40A` | 12s10p | placeholder | static torque, 40 A | 1.6966 | 1.7019 | 0.31 % | of FEMM's value | 1 % |
| `small_linkage_10A` | 12s10p | placeholder | phase flux linkage, 10 A | -0.0053961 | -0.0054082 | 0.21 % | worst phase, of the largest | 1 % |
| `small_emf_fundamental` | 12s10p | placeholder | back-EMF, fundamental | 3.1805 | 3.1816 | 0.04 % | worst phase, of FEMM's value | 0.5 % |
| `small_emf_waveform` | 12s10p | placeholder | back-EMF, waveform | 0.007586 V | peak 2.883 V | 0.26 % | largest difference, of the peak | 1 % |
| `small_magnet_flux` | 12s10p | placeholder | magnet flux linkage (d axis) | 0.0063617 | 0.0063626 | 0.01 % | of FEMM's value | 0.5 % |
| `small_lq_10A` | 12s10p | placeholder | q-axis inductance, 10 A | 0.00015096 | 0.00015128 | 0.21 % | of FEMM's value | 1 % |
| `small_lq_40A` | 12s10p | placeholder | q-axis inductance, 40 A | 0.00012521 | 0.00012541 | 0.16 % | of FEMM's value | 1 % |
| `small_ld_10A` | 12s10p | placeholder | d-axis inductance, 10 A | 0.00016108 | 0.00016143 | 0.22 % | of FEMM's value | 1 % |
| `small_ld_40A` | 12s10p | placeholder | d-axis inductance, 40 A | 0.00015901 | 0.00015927 | 0.16 % | of FEMM's value | 1 % |
| `small_cogging` | 12s10p | placeholder | cogging torque, fundamental | 0.0042217 | 0.0040865 | 3.31 % | of FEMM's value (its fine mesh) | 6 % |
| `small_loaded_mean` | 12s10p | placeholder | torque over a cycle at 10 A, mean | 0.47483 | 0.47473 | 0.02 % | of FEMM's value | 1 % |
| `small_loaded_ripple` | 12s10p | placeholder | torque over a cycle at 10 A, peak to peak | 0.011745 | 0.012105 | 2.98 % | of FEMM's value | 10 % |
| `inner_torque_10A` | 12s10p inner | placeholder | static torque, 10 A | 0.66746 | 0.66729 | 0.03 % | of FEMM's value | 1 % |
| `inner_torque_40A` | 12s10p inner | placeholder | static torque, 40 A | 2.5175 | 2.5183 | 0.03 % | of FEMM's value | 1 % |
| `inner_linkage_10A` | 12s10p inner | placeholder | phase flux linkage, 10 A | 0.00062641 | 0.00064605 | 0.24 % | worst phase, of the largest | 1 % |
| `inner_emf_fundamental` | 12s10p inner | placeholder | back-EMF, fundamental | 4.4473 | 4.4471 | 0.00 % | worst phase, of FEMM's value | 0.5 % |
| `inner_emf_waveform` | 12s10p inner | placeholder | back-EMF, waveform | 0.01227 V | peak 4.165 V | 0.29 % | largest difference, of the peak | 1 % |
| `inner_loaded_mean` | 12s10p inner | placeholder | torque over a cycle at 10 A, mean | 0.66574 | 0.6663 | 0.08 % | of FEMM's value | 1 % |
| `reference_library_torque_10A` | 36s42p | M270-35A | static torque, 10 A | 3.1274 | 3.1326 | 0.16 % | of FEMM's value | 1 % |
| `reference_library_torque_40A` | 36s42p | M270-35A | static torque, 40 A | 8.7396 | 8.7202 | 0.22 % | of FEMM's value | 1 % |
| `small_library_torque_10A` | 12s10p | M270-35A | static torque, 10 A | 0.45679 | 0.45838 | 0.35 % | of FEMM's value | 1 % |
| `small_library_torque_40A` | 12s10p | M270-35A | static torque, 40 A | 1.6374 | 1.6433 | 0.36 % | of FEMM's value | 1 % |
| `reference_femm_settled` | 36s42p | placeholder | FEMM's own static torque at 40 A, normal against fine mesh | FEMM normal 9.1857 | 9.1873 | 0.02 % | of the fine mesh's value | 0.5 % |
| `small_femm_settled` | 12s10p | placeholder | FEMM's own static torque at 40 A, normal against fine mesh | FEMM normal 1.6994 | 1.7019 | 0.14 % | of the fine mesh's value | 0.5 % |
| `reference_library_femm_settled` | 36s42p | M270-35A | FEMM's own static torque at 40 A, normal against fine mesh | FEMM normal 8.719 | 8.7202 | 0.01 % | of the fine mesh's value | 0.5 % |
| `small_library_femm_settled` | 12s10p | M270-35A | FEMM's own static torque at 40 A, normal against fine mesh | FEMM normal 1.6405 | 1.6433 | 0.17 % | of the fine mesh's value | 0.5 % |

Rows marked "reported only" are worked out but not checked; the notes say why.
The last rows compare FEMM with itself, its normal mesh against its fine one,
to show how far its own results are settled.

## Notes

- `reference_loaded_ripple`: Reported only: FEMM has no finer run to show its own ripple has settled, and this motor's cogging, part of the ripple, is about a thousandth of its torque and mesh noise in both programs.
- `small_cogging`: Our mesh size 0.35; at size 1 the band is too coarse for cogging.
- `small_loaded_ripple`: Our mesh size 0.35, as for the cogging torque, which is part of the ripple.

## Not compared

- The cogging torque of the 36s42p reference motor: about a thousandth of
  its torque, it does not settle as either program's mesh is refined, so
  only its timing (phase) is checked, in `tests/studies/test_femm_waveforms.py`.
- Core loss, efficiency, demagnetisation and the end-effect correction:
  FEMM's magnetostatic solve does not give them in a comparable form.

Made on 2026-12-25 with Pole-Craft 0.0.6, Python 3.11.5, on Windows 10, in 60 s.
