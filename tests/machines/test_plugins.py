"""Machine types from other packages, found through entry points.

Each test writes a small package with real metadata to a temporary folder and
puts the folder on the import path, which is what installing a package does.
"""

import json
import subprocess
import sys
import warnings
from pathlib import Path
from typing import Any, Callable

import pytest

from polecraft import machines
from polecraft.core.winding import symmetry
from polecraft.design import design_from_dict, design_to_dict
from polecraft.machines import (
    MachinePluginError,
    MachinePluginWarning,
    machine_for,
    machine_types,
    parameters_class,
)
from polecraft.machines.qdd_outer import QddOuter, QddOuterParameters

# A machine with one dimension of its own: an outer-rotor motor of fixed
# proportions, scaled to the outer diameter the design gives.
TOY = '''
import dataclasses
from dataclasses import dataclass

from polecraft.machines.base import Machine
from polecraft.machines.qdd_outer import MagnetShape, QddOuter, QddOuterParameters, Rotor, Stator
from polecraft.validation import Problem


@dataclass(frozen=True)
class ToyParameters:
    diameter_mm: float

    @classmethod
    def from_section(cls, section):
        diameter = section.number("diameter_mm", gt=0)
        return None if diameter is None else cls(diameter)

    def check(self, slots, poles):
        if self.diameter_mm < 10:
            return [Problem("diameter_mm", "too small for a toy")]
        return []


class Toy(Machine):
    Parameters = ToyParameters

    def _outer(self):
        k = self.design.geometry.diameter_mm / 60
        geometry = QddOuterParameters(
            0.5 * k, Rotor(60 * k, 2 * k), MagnetShape(2 * k, 0.8, "radial"),
            Stator(5 * k, 2 * k, 0.75 * k, 0.25 * k, 8 * k, 3 * k),
        )
        return QddOuter(dataclasses.replace(self.design, geometry=geometry))

    def build_geometry(self, full=False):
        return self._outer().build_geometry(full=full)

    def coil_shape(self):
        return self._outer().coil_shape()
'''


@pytest.fixture
def install(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Callable[..., Path]:
    """Install a package: its name, its source and its entry points {type: object}."""
    machines._entry_points.cache_clear()

    def _install(package: str, source: str, entries: dict[str, str]) -> Path:
        folder = tmp_path / package
        info = folder / f"{package}-1.0.dist-info"
        info.mkdir(parents=True)
        (folder / f"{package}.py").write_text(source, encoding="utf-8")
        (info / "METADATA").write_text(
            f"Metadata-Version: 2.1\nName: {package}\nVersion: 1.0\n", encoding="utf-8"
        )
        lines = [f"{name} = {package}:{target}" for name, target in entries.items()]
        (info / "entry_points.txt").write_text(
            "\n".join(["[polecraft.machines]", *lines, ""]), encoding="utf-8"
        )
        monkeypatch.syspath_prepend(str(folder))
        machines._entry_points.cache_clear()
        return folder

    yield _install
    machines._entry_points.cache_clear()
    for name in [n for n in sys.modules if n.startswith("toy_")]:
        del sys.modules[name]


@pytest.fixture
def toy_data(valid_data: dict[str, Any]) -> dict[str, Any]:
    valid_data.update(type="toy", geometry={"diameter_mm": 60.0})
    return valid_data


# A plug-in that follows the contract


def test_a_plugin_machine_is_listed_and_found(install) -> None:
    before = machine_types()
    install("toy_motor", TOY, {"toy": "Toy"})
    assert machine_types() == sorted([*before, "toy"])
    assert parameters_class("toy").__name__ == "ToyParameters"


def test_a_plugin_machine_builds_from_a_design(install, toy_data) -> None:
    install("toy_motor", TOY, {"toy": "Toy"})
    design = design_from_dict(toy_data)
    machine = machine_for(design)
    assert type(machine).__name__ == "Toy"
    assert machine.symmetry() == symmetry(12, 14)
    assert len(machine.build_geometry(full=True).regions) > len(machine.build_geometry().regions)
    assert design_from_dict(design_to_dict(design)) == design


def test_a_plugin_machine_goes_through_the_command_line(install, toy_data, tmp_path) -> None:
    pytest.importorskip("gmsh", reason="meshing needs the optional Gmsh package")
    folder = install("toy_motor", TOY, {"toy": "Toy"})
    # A new interpreter finds the package from its metadata alone. JSON is YAML.
    path = tmp_path / "toy.yaml"
    path.write_text(json.dumps(toy_data), encoding="utf-8")
    code = (
        f"import sys; sys.path.insert(0, {str(folder)!r}); "
        "from polecraft.cli import main; sys.exit(main(sys.argv[1:]))"
    )
    picture = tmp_path / "toy.png"
    done = subprocess.run(
        [sys.executable, "-c", code, "mesh", str(path), "-o", str(picture)],
        capture_output=True, text=True,
    )
    assert done.returncode == 0, done.stderr
    assert picture.exists()


def test_a_plugin_machine_reports_its_own_fields(install, toy_data, problems_of) -> None:
    install("toy_motor", TOY, {"toy": "Toy"})
    toy_data["geometry"] = {"diameter_mm": 5.0}
    assert problems_of(toy_data) == {"geometry.diameter_mm": "too small for a toy"}
    toy_data["geometry"] = {"diameter_mm": -1.0}
    assert list(problems_of(toy_data)) == ["geometry.diameter_mm"]


def test_an_unknown_type_lists_the_plugin_types(install, toy_data, problems_of) -> None:
    install("toy_motor", TOY, {"toy": "Toy"})
    toy_data["type"] = "toyy"
    message = problems_of(toy_data)["type"]
    assert "did you mean 'toy'?" in message
    assert "qdd_outer, toy" in message


# Built-in types


def test_a_builtin_type_cannot_be_replaced(install, valid_data) -> None:
    before = machine_types()
    install("toy_motor", TOY, {"qdd_outer": "Toy"})
    with pytest.warns(MachinePluginWarning, match="'qdd_outer'.*toy_motor.*built in"):
        assert parameters_class("qdd_outer") is QddOuterParameters
    assert machine_types() == before
    assert type(machine_for(design_from_dict(valid_data))) is QddOuter


def test_a_broken_plugin_does_not_disturb_the_builtin_types(install, valid_data) -> None:
    install("toy_broken", "raise RuntimeError('boom')", {"toy": "Toy"})
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert type(machine_for(design_from_dict(valid_data))) is QddOuter
        assert "toy" in machine_types()
    assert "toy_broken" not in sys.modules  # a plug-in is imported only when a design names it


# Plug-ins that do not follow the contract

METHODS = """
    def build_geometry(self, full=False): ...
"""
PARAMETERS = """
from dataclasses import dataclass
from polecraft.machines.base import Machine

@dataclass(frozen=True)
class P:
    @classmethod
    def from_section(cls, section): return cls()
    def check(self, slots, poles): return []
"""

BROKEN = {
    "import fails": ("import toy_missing_module", "toy_missing_module"),
    "import raises": ("raise RuntimeError('boom')", "RuntimeError: boom"),
    "name missing": ("", "Toy"),
    "not a class": ("Toy = 3", "not a subclass of polecraft.machines.base.Machine"),
    "not a machine": ("class Toy: pass", "not a subclass of polecraft.machines.base.Machine"),
    "no geometry": (
        PARAMETERS + "class Toy(Machine):\n    Parameters = P\n",
        "does not implement build_geometry",
    ),
    "no parameters": (PARAMETERS + "class Toy(Machine):" + METHODS, "Parameters"),
    "parameters not a dataclass": (
        PARAMETERS.replace("@dataclass(frozen=True)", "")
        + "class Toy(Machine):\n    Parameters = P" + METHODS,
        "Parameters must be a dataclass",
    ),
    "no from_section": (
        PARAMETERS.replace("from_section", "read") + "class Toy(Machine):\n    Parameters = P"
        + METHODS,
        "Parameters has no from_section",
    ),
    "from_section not a class method": (
        PARAMETERS.replace("@classmethod", "") + "class Toy(Machine):\n    Parameters = P"
        + METHODS,
        "Parameters.from_section must accept (section)",
    ),
    "check takes too little": (
        PARAMETERS.replace("slots, poles", "slots") + "class Toy(Machine):\n    Parameters = P"
        + METHODS,
        "Parameters.check must accept (slots, poles)",
    ),
    "build_geometry without full": (
        PARAMETERS + "class Toy(Machine):\n    Parameters = P"
        + METHODS.replace(", full=False", ""),
        "build_geometry must accept (full=False)",
    ),
    "excitation without advance": (
        PARAMETERS + "class Toy(Machine):\n    Parameters = P" + METHODS
        + "    def excitation(self, angle, current): ...\n",
        "excitation must accept (angle, current, advance)",
    ),
}


@pytest.mark.parametrize("source, expected", BROKEN.values(), ids=BROKEN)
def test_a_broken_plugin_is_refused_with_a_reason(
    install, toy_data, problems_of, source: str, expected: str
) -> None:
    install("toy_broken", source, {"toy": "Toy"})
    with pytest.raises(MachinePluginError) as caught:
        parameters_class("toy")
    message = str(caught.value)
    assert expected in message
    assert "'toy'" in message and "toy_broken" in message  # the type and who provides it
    # A design file that names it gets the same message, against its type field.
    assert problems_of(toy_data) == {"type": message}


def test_no_dimensions_and_no_reason_is_reported(install, toy_data, problems_of) -> None:
    source = TOY.replace("return None if diameter is None else cls(diameter)", "return None")
    install("toy_broken", source, {"toy": "Toy"})
    assert "gave no dimensions" in problems_of(toy_data)["geometry"]


def test_two_packages_with_the_same_type_are_refused(install, toy_data, problems_of) -> None:
    install("toy_motor", TOY, {"toy": "Toy"})
    install("toy_other", TOY, {"toy": "Toy"})
    assert machine_types().count("toy") == 1
    message = problems_of(toy_data)["type"]
    assert "toy_motor" in message and "toy_other" in message


def test_an_unknown_type_is_still_a_key_error() -> None:
    with pytest.raises(KeyError):
        parameters_class("no_such_machine")
