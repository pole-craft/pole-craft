"""Unit conversion at the design-file boundary: one place, checked against known values."""

import math
import re
from pathlib import Path

import numpy as np
import pytest

from polecraft import units
from polecraft.machines import machine_for


def test_millimetres_become_metres() -> None:
    assert units.mm(1.0) == pytest.approx(0.001, rel=1e-15)
    assert units.mm(90.0) == pytest.approx(0.09, rel=1e-15)
    assert units.mm(0.0) == 0.0
    assert units.mm(-2.5) == pytest.approx(-0.0025, rel=1e-15)


def test_degrees_become_radians() -> None:
    assert units.deg(180.0) == pytest.approx(math.pi, rel=1e-15)
    assert units.deg(90.0) == pytest.approx(math.pi / 2, rel=1e-15)
    assert units.deg(-30.0) == pytest.approx(-math.pi / 6, rel=1e-15)


def test_the_constants_are_the_conversion_factors() -> None:
    assert units.MM == 1e-3
    assert units.DEG == pytest.approx(math.pi / 180, rel=1e-15)
    assert units.mm(7.0) == 7.0 * units.MM and units.deg(7.0) == 7.0 * units.DEG


def test_arrays_convert_elementwise() -> None:
    values = np.array([0.0, 12.0, 90.0])
    assert np.allclose(units.mm(values), [0.0, 0.012, 0.09], rtol=1e-15, atol=0.0)
    assert np.allclose(units.deg(values), np.radians(values), rtol=1e-15, atol=0.0)


def test_metres_and_radians_convert_back() -> None:
    for value in (0.0, 0.3, 12.5, 250.0):
        assert units.to_mm(units.mm(value)) == pytest.approx(value, rel=1e-14, abs=1e-15)
        assert units.to_deg(units.deg(value)) == pytest.approx(value, rel=1e-14, abs=1e-15)
    assert units.to_mm(0.09) == pytest.approx(90.0, rel=1e-14)


def test_geometry_of_a_machine_is_the_design_in_metres(repo_root: Path) -> None:
    from polecraft.design import load_design

    design = load_design(repo_root / "designs" / "qdd_outer_36s42p.yaml")
    geometry = machine_for(design).build_geometry()
    assert geometry.outer_radius == units.mm(design.geometry.rotor.outer_diameter_mm / 2)
    assert geometry.stack_length == units.mm(design.axial.stack_length_mm)


# Nothing but the units module may carry its own conversion factor

# Factors of 1e-3 that are not file-to-SI length conversions.
NOT_CONVERSIONS = {
    "core/mesh.py": "shortest=1e-3 * band_thickness",  # a tolerance: a fraction of a length
}


def test_no_module_carries_its_own_millimetre_factor(package_dir: Path) -> None:
    own = re.compile(r"\b(?:mm|MM)\s*=\s*1e-3\b|\*\s*1e-3\b|\b1e-3\s*\*")
    found = []
    for path in sorted(package_dir.rglob("*.py")):
        relative = path.relative_to(package_dir).as_posix()
        if relative == "units.py":
            continue
        for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
            code = line.split("#", 1)[0]
            if own.search(code) and NOT_CONVERSIONS.get(relative, "\0") not in code:
                found.append(f"{relative}:{number}: {line.strip()}")
    assert found == [], "convert with polecraft.units:\n" + "\n".join(found)
