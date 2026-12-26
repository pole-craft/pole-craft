# Quick start

From an install to a picture of the field and a report, in a few commands.

## Install

Needs Python 3.11 or newer.

```sh
pip install "polecraft[mesh]"
```

The `mesh` extra adds [Gmsh](https://gmsh.info), which every command below needs
except `polecraft --version`. On Linux, Gmsh may also need a few system
libraries; the [README](../README.md) lists them.

## Get a design file

A motor is described in a YAML file, with lengths in millimetres. Save
[qdd_outer_36s42p.yaml](https://raw.githubusercontent.com/pole-craft/pole-craft/main/designs/qdd_outer_36s42p.yaml),
a 36-slot, 42-pole outer-rotor motor about 90 mm across, into an empty folder
and run the commands there. Its dimensions are placeholders typical of the
size, not an optimised design.

## Run it

```sh
polecraft --version
polecraft mesh qdd_outer_36s42p.yaml
polecraft solve qdd_outer_36s42p.yaml --current 10
polecraft report qdd_outer_36s42p.yaml --current 10
polecraft animate qdd_outer_36s42p.yaml --current 10
```

Currents are peak phase currents in amperes.

| Command | What you get |
|---|---|
| `polecraft mesh` | `qdd_outer_36s42p_mesh.png`: the slice of the motor that repeats, meshed |
| `polecraft solve` | `qdd_outer_36s42p_field.png`: the field at one rotor position; torque and flux linkage are printed |
| `polecraft report` | `qdd_outer_36s42p_report.md`: torque, ripple, back-EMF constant, inductance, copper loss and a demagnetisation line (not checked here: the placeholder magnet lacks the data), with a picture |
| `polecraft animate` | `qdd_outer_36s42p_animation.gif`: the field as the rotor turns over one electrical cycle |

`polecraft <command> --help` lists the options of each.

**The numbers are not those of a real motor.** There is no real magnet grade
yet, and `polecraft solve` uses a stand-in steel as well. Each command says
what it used. See [limitations.md](limitations.md).

## Change the design

Edit a value in the file, for instance `geometry.magnet.thickness_mm` or
`winding.turns_per_coil`, and run a command again. A value that does not fit is
refused with the name of its field.

## Next

[worked_example.md](worked_example.md) takes this motor from its file to a
torque-speed curve from Python.
