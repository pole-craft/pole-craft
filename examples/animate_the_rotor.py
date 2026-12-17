"""Animate the field of a motor as its rotor turns, and save it as a GIF.

Run from any folder: python examples/animate_the_rotor.py
Needs the optional Gmsh package (pip install "polecraft[mesh]").

The 12-slot, 10-pole example motor is solved at 12 rotor angles over one
electrical cycle, 72 degrees of rotor turn, with 10 A peak in the phases
following the rotor. Each solve is drawn as flux density with field lines and
the outlines of the parts, the rotor's outline turned with it. Every frame has
the same colour scale and view, so the frames can be compared by eye.

The steel curve and the magnet are placeholders, not the grades the design
names. The frames are drawn in several processes at once and the file is the
same as with one. The command ``polecraft animate`` does the same in one line;
a name ending in .mp4 writes an MP4 instead, if the ffmpeg program is
installed.

Writes qdd_outer_12s10p_rotor.gif in the current folder.
"""

import math
import sys
from pathlib import Path

from polecraft import load_design, machine_for
from polecraft.core.materials import load_material
from polecraft.core.mesh import build_mesh
from polecraft.studies.animation import animate
from polecraft.studies.sweep import usable_cores

DESIGN = Path(__file__).resolve().parents[1] / "designs" / "qdd_outer_12s10p.yaml"
CURRENT = 10.0  # peak phase current in amperes
FRAMES = 12


def main() -> None:
    design = load_design(DESIGN)
    machine = machine_for(design)
    geometry = machine.build_geometry()
    try:
        mesh = build_mesh(geometry)
    except ImportError as error:
        sys.exit(str(error))  # Gmsh is missing: the message says how to install it
    materials = {
        design.steel.stator: load_material("generic_35A_placeholder"),
        design.magnet.material: load_material("generic_NdFeB_placeholder"),
    }
    result = animate(
        machine, mesh, materials, f"{DESIGN.stem}_rotor.gif",
        current=CURRENT, frames=FRAMES, outlines=geometry,
        title=f"{DESIGN.name}, {CURRENT:g} A, placeholder steel and magnet",
        workers=min(4, usable_cores()),
    )
    first, last = (math.degrees(angle) for angle in (result.angles[0], result.angles[-1]))
    print(f"{result.frames} frames, rotor from {first:.1f} to {last:.1f} degrees, with placeholder steel and magnet")
    print(f"colour scale: 0 to {result.largest:.2f} T in every frame")
    print(f"animation: {result.path}")
    print(result.timings.report())


if __name__ == "__main__":
    main()
