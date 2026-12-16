"""Core loss: the loss in the steel from how the field in it changes over a cycle.

The field is solved at evenly spaced rotor angles over one electrical cycle,
with the phase currents following the rotor. Every steel triangle then has a
waveform of flux density, and its loss per kilogram is worked out from that
waveform with the steel's loss coefficients (see
``polecraft.core.post.core_loss_density``): hysteresis from the swing of the
field, eddy-current and excess loss from its rate of change. Each triangle's
loss is weighted by the mass of steel it stands for.

The stator's steel sees a field that repeats every electrical cycle. Steel
that turns with the rotor is followed in its own frame, where a steady
magnet field is constant and only the slots and the stator currents passing
by make loss. Its field does not, in general, repeat after one electrical
cycle (in a machine with a fractional number of slots per pole it repeats
after a different time), so its rates of change are taken as differences
between neighbouring angles. Summed over the rotor that still gives the
right eddy-current and excess loss, because the steel one pole pair further
on sees the same waveform one electrical cycle later, and together the
poles cover the whole of it. The rotor's hysteresis loss is taken as one
loop per electrical cycle, from the swing seen within the cycle solved. It
is a lower bound: without current the rotor's field ripples with the slots
passing, slots / pole pairs times per electrical cycle (2.4 on a 12-slot,
10-pole machine, 1.71 on a 36-slot, 42-pole one), so the term is low by
about that factor; with current, by about 1.2. The rotor's hysteresis is a
small part of the total in these machines.

The field does not depend on speed in this model, so the loss at any other
speed follows from one run: hysteresis in proportion to the speed, eddy
current to its square, excess to its power 1.5 (``CoreLoss.at_speed``).

What the numbers are, and are not:

- The coefficients are fitted to losses measured on sheet in a sine-wave,
  alternating field. Stamping, stress from a press fit and turning fields
  raise the loss of a built machine above that, commonly by a few tens of
  percent, and no factor for it is applied.
- Each part's steel is a stack with the stacking factor the design file
  gives it. The field is solved with the stack's curve, so it gives the
  flux density averaged over the stack; the sheets carry that divided by
  the factor, and the loss per kilogram is taken at the sheets' flux
  density. The mass is the section times the stack length times the
  factor times the density.
- A part the design file marks as not laminated is solid steel (factor 1),
  but it is still given the sheet's loss coefficients. A solid yoke carries
  eddy currents this model does not have, and would lose more.
- Eddy currents in the magnets and in the winding are not included.
- No reaction of the eddy currents on the field: right while the sheet is
  thin against the skin depth, which the fitted frequency range reflects.
- Measured tables stop at a lower flux density at higher frequency (for
  M270-35A 1.8 T at 50 Hz, 1.5 T from 100 to 400 Hz, 1.1 T at 1000 Hz).
  Steel whose peak is above the limit at the run's frequency has its loss
  from the formula beyond the data; ``CoreLoss.share_beyond_fit`` gives how
  much of the loss that is, and the studies warn with ``BeyondFitWarning``.
  The loss values are the same either way.
"""

from __future__ import annotations

import dataclasses
import math
import time
import warnings
from dataclasses import dataclass
from typing import TYPE_CHECKING, Mapping

import numpy as np
from numpy.typing import NDArray

from polecraft.core.materials import CoreLossCoefficients, CoreLossData, LossRangeWarning
from polecraft.core.motion import RotorRun, solve_angles
from polecraft.core.post import core_loss_density, material_flux_density
from polecraft.core.problem import build_problem
from polecraft.core.solver import shape_gradients

if TYPE_CHECKING:
    from polecraft.core.materials import Material
    from polecraft.core.mesh import Mesh
    from polecraft.machines.base import Machine

# A triangle that has turned by more than this, in radians, is on the rotor.
TURNED = 1e-9
# Relative margin that keeps a peak equal to a table's last value inside it,
# as ``CoreLossCoefficients.loss`` does.
MARGIN = 1e-9


class BeyondFitWarning(LossRangeWarning):
    """Part of a core loss is in steel driven above the flux density its loss data reach."""


@dataclass(frozen=True, eq=False)
class FitLimits:
    """Highest flux density in T each steel triangle's loss coefficients were fitted to.

    ``limits`` has one row per triangle and one column per frequency in
    ``frequencies`` (Hz, rising). Between those frequencies a limit is on
    the straight line between its values, and outside them it is the
    nearest one's, as ``CoreLossCoefficients.loss`` takes it. A row is
    infinite for coefficients that carry no fitted range.
    """

    frequencies: NDArray[np.float64]
    limits: NDArray[np.float64]

    def at(self, frequency: float) -> NDArray[np.float64]:
        """Each triangle's limit in T at an electrical frequency in Hz (sign ignored)."""
        f, table = self.frequencies, self.limits
        if f.size == 0:
            return np.full(table.shape[0], math.inf)
        if f.size == 1:
            return table[:, 0].copy()
        at = min(max(abs(float(frequency)), f[0]), f[-1])
        k = min(int(np.searchsorted(f, at, side="right")) - 1, f.size - 2)
        part = (at - f[k]) / (f[k + 1] - f[k])
        low, high = table[:, k], table[:, k + 1]
        # Equal ends kept as they are, so that an infinite limit stays one.
        return np.where(low == high, low, low + part * (high - low))


def _limit_row(fit: CoreLossCoefficients, frequencies: NDArray[np.float64]) -> NDArray[np.float64]:
    """One grade's limit at each of ``frequencies``; exact at the points between."""
    if fit.max_polarisation is None:
        return np.full(frequencies.size, math.inf)
    if not fit.polarisation_limits:
        return np.full(frequencies.size, fit.max_polarisation)
    fitted, highest = np.array(fit.polarisation_limits).T
    return np.interp(frequencies, fitted, highest)


def _limits_of(fits: list[CoreLossCoefficients], grade: NDArray[np.intp]) -> FitLimits:
    """Limits for triangles whose coefficients are ``fits[grade[n]]``."""
    known = sorted(
        {float(f) for fit in fits if fit.max_polarisation is not None for f, _ in fit.polarisation_limits or ()}
    )
    frequencies = np.array(known, dtype=float)
    if frequencies.size == 0 and any(fit.max_polarisation is not None for fit in fits):
        frequencies = np.zeros(1)  # a limit that does not depend on frequency
    rows = np.array([_limit_row(fit, frequencies) for fit in fits]).reshape(len(fits), frequencies.size)
    return FitLimits(frequencies=frequencies, limits=rows[grade])


@dataclass(frozen=True, eq=False)
class FitRange:
    """Each steel triangle's peak flux density and loss, to tell how much is beyond the fit.

    The last axis of the arrays runs over the steel triangles; any axes
    before it are those of a map (none for one operating point). ``loss``
    has, before that, an axis of three: hysteresis, eddy-current and excess
    loss in W at 1 mechanical rad/s, which at speed w scale as w, w^2 and
    w^1.5. ``peak`` is in T, in the sheets.
    """

    peak: NDArray[np.float64]
    loss: NDArray[np.float64]
    limits: FitLimits
    pole_pairs: int

    def frequency(self, speed: float) -> float:
        """Electrical frequency in Hz at a mechanical speed in rad/s."""
        return self.pole_pairs * abs(speed) / (2.0 * math.pi)

    def beyond(self, speed: float) -> NDArray[np.bool_]:
        """Whether each triangle's peak is above its limit at the speed's frequency."""
        return self.peak > self.limits.at(self.frequency(speed)) * (1.0 + MARGIN)

    def loss_beyond(self, speed: float) -> NDArray[np.float64]:
        """Core loss in W, at mechanical speed ``speed`` in rad/s, of the steel beyond the fit."""
        w = abs(speed)
        scaled = self.loss * np.array([w, w**2, w**1.5])[:, None]
        return np.where(self.beyond(speed)[..., None, :], scaled, 0.0).sum(axis=(-2, -1))

    def share_beyond(self, speed: float) -> NDArray[np.float64] | float:
        """Part of the core loss, at speed ``speed`` in rad/s, from steel beyond the fit."""
        w = abs(speed)
        total = (self.loss * np.array([w, w**2, w**1.5])[:, None]).sum(axis=(-2, -1))
        beyond = self.loss_beyond(speed)
        with np.errstate(invalid="ignore", divide="ignore"):
            share = np.where(total > 0.0, beyond / total, 0.0)
        return float(share) if share.ndim == 0 else share


def warn_beyond_fit(share: float, frequency: str, limits: NDArray[np.float64], stacklevel: int) -> None:
    """Warn with ``BeyondFitWarning`` if ``share`` of a core loss is beyond the fit."""
    if not share > 0.0:
        return
    finite = limits[np.isfinite(limits)]
    if finite.size == 0:
        return
    low, high = float(finite.min()), float(finite.max())
    limit = f"{low:.3g} T" if math.isclose(low, high) else f"{low:.3g} to {high:.3g} T"
    warnings.warn(
        f"{100.0 * share:.3g} % of the core loss at {frequency} is in steel above the {limit} "
        "the loss data reach at that frequency; that part is an extrapolation of the formula",
        BeyondFitWarning,
        stacklevel=stacklevel + 1,
    )


@dataclass(frozen=True, eq=False)
class CoreLoss:
    """Core loss of a machine at one speed and current, triangle by triangle.

    The arrays have one entry per steel triangle, in the order of
    ``triangles``. Losses are in watts for the whole machine.
    """

    speed: float  # mechanical rad/s
    pole_pairs: int
    current: float  # peak phase current, A
    advance: float  # electrical radians ahead of the back-EMF
    triangles: NDArray[np.intp]  # numbers of the steel triangles in the mesh
    mass: NDArray[np.float64]  # kg of steel each stands for in the whole machine
    turning: NDArray[np.bool_]  # whether the triangle turns with the rotor
    peak: NDArray[np.float64]  # T, largest flux density over the cycle, in the sheets
    fit_limits: FitLimits  # flux density each triangle's loss data reach, by frequency
    hysteresis_density: NDArray[np.float64]  # W/kg
    eddy_density: NDArray[np.float64]  # W/kg
    excess_density: NDArray[np.float64]  # W/kg
    fitted_frequencies: tuple[float, float] | None  # Hz, range common to the coefficients
    run: RotorRun  # the solves, with the problem and field at each angle

    @property
    def frequency(self) -> float:
        """Electrical frequency in Hz: pole pairs times turns per second."""
        return self.pole_pairs * abs(self.speed) / (2.0 * math.pi)

    @property
    def density(self) -> NDArray[np.float64]:
        """Loss in each steel triangle, in W/kg."""
        return self.hysteresis_density + self.eddy_density + self.excess_density

    @property
    def hysteresis(self) -> float:
        """Hysteresis loss in watts."""
        return float(self.mass @ self.hysteresis_density)

    @property
    def eddy(self) -> float:
        """Eddy-current loss in the laminations, in watts."""
        return float(self.mass @ self.eddy_density)

    @property
    def excess(self) -> float:
        """Excess loss in watts."""
        return float(self.mass @ self.excess_density)

    @property
    def total(self) -> float:
        """Core loss of the whole machine in watts."""
        return self.hysteresis + self.eddy + self.excess

    @property
    def stator(self) -> float:
        """Loss in the steel that stands still, in watts."""
        return float(self.mass[~self.turning] @ self.density[~self.turning])

    @property
    def rotor(self) -> float:
        """Loss in the steel that turns with the rotor, in watts."""
        return float(self.mass[self.turning] @ self.density[self.turning])

    @property
    def fit_limit(self) -> NDArray[np.float64]:
        """Each triangle's limit in T: the highest flux density its loss data reach at this frequency.

        Measured tables stop lower at higher frequency, so the limit is the
        one at the run's frequency, not the highest of all the tables;
        infinite for coefficients given without a fitted range.
        """
        return self.fit_limits.at(self.frequency)

    @property
    def beyond_fit(self) -> NDArray[np.bool_]:
        """Whether each triangle's peak is above its limit at this frequency."""
        return self.peak > self.fit_limit * (1.0 + MARGIN)

    @property
    def share_beyond_fit(self) -> float:
        """Part of the loss from steel driven above the flux density its data reach at this frequency.

        That part comes from the formula beyond the measured tables. It
        changes with the speed, since the limit does; the loss itself does
        not depend on it.
        """
        total = self.total
        if total == 0.0:
            return 0.0
        beyond = self.beyond_fit
        return float(self.mass[beyond] @ self.density[beyond]) / total

    def at_speed(self, speed: float) -> CoreLoss:
        """The loss at another speed in mechanical rad/s, from the same fields.

        Hysteresis loss goes with the speed, eddy-current loss with its
        square and excess loss with its power 1.5. The share beyond the fit
        is that at the new frequency. Warns, like the study, where the
        frequency leaves the range the coefficients were fitted over, and
        where part of the loss is beyond the fitted flux density.
        """
        _check_speed(speed)
        ratio = abs(speed / self.speed)
        scaled = dataclasses.replace(
            self,
            speed=float(speed),
            hysteresis_density=self.hysteresis_density * ratio,
            eddy_density=self.eddy_density * ratio**2,
            excess_density=self.excess_density * ratio**1.5,
        )
        scaled._warn_outside_fit()
        return scaled

    def _warn_outside_fit(self) -> None:
        if self.fitted_frequencies is not None:
            low, high = self.fitted_frequencies
            margin = 1e-9
            if not low * (1.0 - margin) <= self.frequency <= high * (1.0 + margin):
                warnings.warn(
                    f"core loss at {self.frequency:g} Hz, outside the {low:g} to {high:g} Hz the "
                    "loss coefficients were fitted over; the value is an extrapolation",
                    LossRangeWarning,
                    stacklevel=3,
                )
        beyond = self.beyond_fit
        warn_beyond_fit(self.share_beyond_fit, f"{self.frequency:g} Hz", self.fit_limit[beyond], 3)

    def fit_range(self) -> FitRange:
        """The peaks and the loss at 1 mechanical rad/s of each triangle, for maps."""
        speed = abs(self.speed)
        loss = np.stack(
            [
                self.mass * self.hysteresis_density / speed,
                self.mass * self.eddy_density / speed**2,
                self.mass * self.excess_density / speed**1.5,
            ]
        )
        return FitRange(peak=self.peak, loss=loss, limits=self.fit_limits, pole_pairs=self.pole_pairs)

    def timing_report(self) -> str:
        """Time spent over all the solves, as text."""
        return self.run.timing_report()


def _check_speed(speed: float) -> None:
    if not math.isfinite(speed) or speed == 0.0:
        raise ValueError(f"speed must be a finite number of rad/s other than 0, not {speed}")


def core_loss(
    machine: Machine,
    mesh: Mesh,
    materials: Mapping[str, Material],
    losses: Mapping[str, CoreLossData],
    speed: float,
    current: float = 0.0,
    advance: float = 0.0,
    points: int = 48,
    coefficients: Mapping[str, CoreLossCoefficients] | None = None,
    solver: str | None = None,
) -> CoreLoss:
    """Core loss of a machine over one electrical cycle.

    ``speed`` is the rotor's mechanical speed in rad/s (rpm times pi / 30).
    ``current`` is the peak phase current in amperes and ``advance`` its
    angle ahead of the back-EMF in electrical radians, as in
    ``Machine.excitation``; with no current the result is the no-load loss.
    ``materials`` are as for ``build_problem``. ``losses`` gives the loss
    data of each steel by the same grade names (``load_core_loss``); a
    grade left out is taken to have no loss. The coefficients are fitted to
    the data with ``CoreLossData.fit`` unless ``coefficients`` gives them
    for a grade.

    The field is solved at ``points`` rotor angles in the cycle and once
    more at its end, each solve starting from the one before. The stacking
    factor of each part is the design file's. ``solver`` is as for ``solve``.

    Warns with ``LossRangeWarning`` where the electrical frequency is
    outside the range the coefficients were fitted over, and with
    ``BeyondFitWarning`` where part of the loss is in steel above the flux
    density the loss data reach at that frequency.

    Raises ValueError if ``speed`` is zero or not finite, ``points`` is
    under 8, a grade in ``losses`` has no model in ``materials`` or is not
    in the machine, or two grades share one model but not their loss data.
    """
    _check_speed(speed)
    if not (math.isfinite(current) and math.isfinite(advance)):
        raise ValueError("current and advance must be finite numbers")
    if points < 8:
        raise ValueError(f"points must be at least 8 a cycle, not {points}")
    layout = machine.symmetry()
    pole_pairs = layout.poles * layout.periods // 2
    cycle = 2.0 * math.pi / pole_pairs  # mechanical radians
    angles = cycle * np.arange(points + 1) / points
    run = solve_angles(
        mesh,
        angles,
        lambda turned: build_problem(machine, turned, materials, current=current, advance=advance),
        solver=solver,
    )
    started = time.perf_counter()
    result = core_loss_of_run(
        run, materials, losses, speed, pole_pairs, coefficients, current, advance
    )
    run.timings.add("core loss", time.perf_counter() - started)
    result._warn_outside_fit()
    return result


def _same(model: object, given: object) -> bool:
    return model is not None and (model is given or model == given)


def core_loss_of_run(
    run: RotorRun,
    materials: Mapping[str, Material],
    losses: Mapping[str, CoreLossData],
    speed: float,
    pole_pairs: int,
    coefficients: Mapping[str, CoreLossCoefficients] | None = None,
    current: float = 0.0,
    advance: float = 0.0,
) -> CoreLoss:
    """Core loss from solves already made over one electrical cycle and its end.

    ``run`` holds the solves at evenly spaced rotor angles of one electrical
    cycle, the last one at its end (the first angle plus a cycle), as
    ``core_loss`` makes them. ``speed`` in mechanical rad/s sets the time
    the cycle takes; ``current`` and ``advance`` are only recorded. The
    other arguments are as for ``core_loss``. Does not warn about the
    frequency: the caller does that for the speeds it uses.
    """
    _check_speed(speed)
    if len(run.steps) < 9:
        raise ValueError(f"the run must hold at least 9 solves, not {len(run.steps)}")
    duration = 2.0 * math.pi / pole_pairs / abs(speed)  # seconds
    first = run.steps[0].problem
    steps = [(step.problem, step.solution) for step in run.steps]
    _, area = shape_gradients(first.nodes, first.triangles)

    parts = []
    used: dict[int, CoreLossData] = {}
    fitted: list[tuple[float, float]] = []
    fits: list[CoreLossCoefficients] = []
    for name, data in losses.items():
        if name not in materials:
            raise ValueError(f"no material model for '{name}', which has loss data")
        given = materials[name]
        # The solve may use the grade as a stack, made from the model given.
        found = [
            n
            for n, model in enumerate(first.materials)
            if _same(model, given) or _same(getattr(model, "solid", None), given)
        ]
        if not found:
            raise ValueError(f"'{name}' has loss data but is not a material of this machine")
        fit = None
        for number in found:
            if number in used:
                if used[number] is not data:
                    raise ValueError(
                        f"'{name}' shares its material model with another grade but not its loss data"
                    )
                continue
            used[number] = data
            if fit is None:
                fit = (coefficients or {}).get(name) or data.fit()
                if fit.frequency_range is not None:
                    fitted.append(fit.frequency_range)
                fits.append(fit)
            factor = float(getattr(first.materials[number], "stacking", 1.0))
            triangles = np.flatnonzero(first.triangle_material == number)
            field, turn = material_flux_density(steps, triangles)
            field = field / factor  # in the sheets, not averaged over the stack
            turning = np.abs(turn).max(axis=0) > TURNED
            terms = np.zeros((3, triangles.size))
            # Steel that stands still closes its cycle: the last angle repeats the first.
            terms[:, ~turning] = core_loss_density(field[:-1, ~turning], duration, fit)
            terms[:, turning] = core_loss_density(field[:, turning], duration, fit, periodic=False)
            peak = np.hypot(field[..., 0], field[..., 1]).max(axis=0)
            mass = area[triangles] * first.depth * first.repeats * factor * data.density
            grade = np.full(triangles.size, len(fits) - 1)
            parts.append((triangles, mass, turning, peak, grade, *terms))
    if not parts:
        raise ValueError("give the loss data of at least one steel")
    joined = [np.concatenate(column) for column in zip(*parts)]
    order = np.argsort(joined[0])
    triangles, mass, turning, peak, grade, hysteresis, eddy, excess = (
        column[order] for column in joined
    )
    return CoreLoss(
        speed=float(speed),
        pole_pairs=pole_pairs,
        current=float(current),
        advance=float(advance),
        triangles=triangles,
        mass=mass,
        turning=turning,
        peak=peak,
        fit_limits=_limits_of(fits, grade.astype(np.intp)),
        hysteresis_density=hysteresis,
        eddy_density=eddy,
        excess_density=excess,
        fitted_frequencies=(
            (max(low for low, _ in fitted), min(high for _, high in fitted)) if fitted else None
        ),
        run=run,
    )
