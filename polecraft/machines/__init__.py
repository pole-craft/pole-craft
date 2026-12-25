"""Machine plug-ins. Each one turns a design into regions, excitation and symmetry.

The table below maps a design file's ``type`` to code for the built-in
machines. Another installed package can add a type with an entry point in its
``pyproject.toml``::

    [project.entry-points."polecraft.machines"]
    my_motor = "my_package.my_module:MyMotor"

Everything outside this package looks machines up here and never names one.
"""

from __future__ import annotations

import dataclasses
import inspect
import warnings
from collections.abc import Callable
from functools import lru_cache
from importlib.metadata import EntryPoint, entry_points
from typing import TYPE_CHECKING

from polecraft.machines.base import Machine, MachineParameters
from polecraft.machines.qdd_inner import QddInner
from polecraft.machines.qdd_outer import QddOuter

if TYPE_CHECKING:
    from polecraft.design import Design

ENTRY_POINT_GROUP = "polecraft.machines"

_MACHINES: dict[str, type[Machine]] = {
    "qdd_inner": QddInner,
    "qdd_outer": QddOuter,
}


class MachinePluginError(ValueError):
    """A machine type from another package cannot be used."""


class MachinePluginWarning(UserWarning):
    """Another package offers a machine type under a built-in name; it is ignored."""


def machine_types() -> list[str]:
    """Names accepted as ``type`` in a design file, those of other packages included."""
    return sorted({*_MACHINES, *_entry_points()})


def parameters_class(machine_type: str) -> type[MachineParameters]:
    """The parameter class for a machine type.

    Raises KeyError if the type is unknown, and MachinePluginError if it comes
    from another package and does not follow the machine contract.
    """
    return _machine_class(machine_type).Parameters


def machine_for(design: Design) -> Machine:
    """The machine a design describes, ready to build its geometry."""
    return _machine_class(design.type)(design)


def _machine_class(machine_type: str) -> type[Machine]:
    found = _entry_points()  # also for a built-in type, to warn about a clash
    if machine_type in _MACHINES:
        return _MACHINES[machine_type]
    return _load(machine_type, found[machine_type])


@lru_cache(maxsize=1)
def _entry_points() -> dict[str, tuple[EntryPoint, ...]]:
    """Entry points of other packages by machine type, without importing them.

    Read once per process: a sweep looks its machine up for every case.
    """
    found: dict[str, tuple[EntryPoint, ...]] = {}
    for entry in entry_points(group=ENTRY_POINT_GROUP):
        if entry.name in _MACHINES:
            warnings.warn(
                f"machine type {entry.name!r} from package {_package(entry)} is ignored: "
                "that name is built in",
                MachinePluginWarning,
                stacklevel=2,
            )
        else:
            found[entry.name] = (*found.get(entry.name, ()), entry)
    return found


def _package(entry: EntryPoint) -> str:
    return entry.dist.name if entry.dist else entry.value


def _load(machine_type: str, entries: tuple[EntryPoint, ...]) -> type[Machine]:
    """Import a plug-in's machine and check it against the contract."""
    if len(entries) > 1:
        packages = ", ".join(sorted(_package(entry) for entry in entries))
        raise MachinePluginError(
            f"machine type {machine_type!r} is offered by several packages ({packages}); "
            "uninstall all but one"
        )
    entry = entries[0]
    where = f"machine type {machine_type!r} from package {_package(entry)} ({entry.value})"
    try:
        machine = entry.load()
    except Exception as error:  # whatever the other package's code raises
        raise MachinePluginError(
            f"{where} cannot be loaded: {type(error).__name__}: {error}"
        ) from error
    problem = _contract_problem(machine)
    if problem:
        raise MachinePluginError(f"{where} does not follow the machine contract: {problem}")
    return machine


def _contract_problem(machine: object) -> str | None:
    """What stops a class from being used as a machine, or None."""
    if not (inspect.isclass(machine) and issubclass(machine, Machine)):
        return "it is not a subclass of polecraft.machines.base.Machine"
    if machine.__abstractmethods__:
        return f"it does not implement {', '.join(sorted(machine.__abstractmethods__))}"
    parameters = getattr(machine, "Parameters", None)
    if parameters is None:
        return "it does not set Parameters, the class that reads the geometry block"
    if not (inspect.isclass(parameters) and dataclasses.is_dataclass(parameters)):
        return "Parameters must be a dataclass"
    for name in ("from_section", "check"):
        if not callable(getattr(parameters, name, None)):
            return f"Parameters has no {name} method"

    # The calls the rest of the program makes. Methods looked up on the class
    # take the instance first; from_section is a class method and does not.
    calls = [
        ("Parameters.from_section", parameters.from_section, "(section)", (None,), {}),
        ("Parameters.check", parameters.check, "(slots, poles)", (None, 12, 10), {}),
        ("build_geometry", machine.build_geometry, "(full=False)", (None,), {}),
        ("build_geometry", machine.build_geometry, "(full=False)", (None,), {"full": True}),
        ("excitation", machine.excitation, "(angle, current, advance)", (None, 0.0, 1.0, 0.0), {}),
        ("symmetry", machine.symmetry, "()", (None,), {}),
        ("coil_shape", machine.coil_shape, "()", (None,), {}),
    ]
    for name, method, expected, positional, named in calls:
        if not _accepts(method, positional, named):
            return f"{name} must accept {expected}"
    return None


def _accepts(method: Callable, positional: tuple, named: dict) -> bool:
    try:
        inspect.signature(method).bind(*positional, **named)
    except TypeError:
        return False
    return True
