"""Reports: comparison tables, trade-off plots and a one-page design report.

These work on the results of a sweep (``polecraft.studies.sweep``) or on the
results of one design. They do no field solves, except the demagnetisation
check that ``design_report`` runs when it is given what it needs.

The trade-off set (also called the Pareto front) holds the cases that no
other case beats: a case is dropped when another is at least as good in
every objective and better in one. Each objective is named with the
direction that is better, ``"max"`` or ``"min"``.

A one-page report is often read on its own, so it carries its own caveats:
a notice at the top when the results come from placeholder or hand-made
materials, the warnings raised while computing them (collected with
``collect_warnings``), and the margin of the magnets to demagnetisation.
It is written as Markdown or as a PDF on A4 pages; the PDF is drawn with
Matplotlib from the same text, so the two always say the same.
"""

from __future__ import annotations

import math
import textwrap
import warnings
from contextlib import contextmanager
from pathlib import Path
from typing import TYPE_CHECKING, Any, Iterator, Mapping, Sequence

from polecraft.design import Design, design_to_dict
from polecraft.studies.sweep import FIXED_COLUMNS, CaseResult, Sweep

if TYPE_CHECKING:
    from matplotlib.figure import Figure

    from polecraft.core.materials import Material
    from polecraft.core.mesh import Mesh
    from polecraft.machines.base import Machine
    from polecraft.studies.demagnetisation import Demagnetisation

__all__ = [
    "trade_off_set", "trade_off", "comparison_table", "write_table",
    "draw_trade_off", "plot_trade_off", "WarningLog", "collect_warnings",
    "design_report", "write_design_report",
]

SENSES = ("max", "min")
TABLE_FORMATS = (".md", ".csv")
REPORT_FORMATS = (".md", ".pdf")
MATERIALS_NOT_GIVEN = (
    "The materials the results were computed with were not given; the grade names in the "
    "design above may not be the ones that were solved."
)
NOTICE = "Not the figures of a real motor"
WARNINGS_NOT_COLLECTED = (
    "Warnings raised while computing were not collected: run the studies inside "
    "collect_warnings() and give its log to the report as raised."
)
DEMAGNETISATION_NOT_CHECKED = (
    "Not checked: give the check's result as demagnetisation, or the materials, the machine, "
    "a mesh and the peak phase current to check at (demagnetisation_current)."
)


class WarningLog:
    """Warnings raised while computing, one entry for each kind and message, with a count."""

    def __init__(self) -> None:
        self._counts: dict[tuple[str, str], int] = {}

    def add(self, category: type[Warning], message: str) -> None:
        """Count one warning."""
        key = (category.__name__, message)
        self._counts[key] = self._counts.get(key, 0) + 1

    @property
    def entries(self) -> tuple[tuple[str, str, int], ...]:
        """(kind, message, times raised), in the order first raised."""
        return tuple((name, message, count) for (name, message), count in self._counts.items())


@contextmanager
def collect_warnings() -> Iterator[WarningLog]:
    """Collect the warnings raised inside the block, for ``design_report``.

    Every warning is counted, even one the filters would show only once.
    When the block ends they are shown again as the caller's filters say,
    so collecting hides nothing. Warnings raised in the worker processes of
    ``flux_map`` reach the block; those of a sweep's worker processes do
    not.
    """
    log = WarningLog()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        try:
            yield log
        finally:
            records = list(caught)
    registry: dict = {}
    for record in records:
        log.add(record.category, str(record.message))
        warnings.warn_explicit(record.message, record.category, record.filename, record.lineno, registry=registry)


def _check_objectives(objectives: Mapping[str, str], at_least: int = 1) -> None:
    if len(objectives) < at_least:
        raise ValueError(f"give at least {at_least} objective{'s' if at_least > 1 else ''}, each 'max' or 'min'")
    for name, sense in objectives.items():
        if sense not in SENSES:
            raise ValueError(f"objective '{name}': the better direction is 'max' or 'min', not {sense!r}")


def _number(value: Any) -> float | None:
    """The value as a float, or None if it is not a finite number (True/False is not one)."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    return float(value) if math.isfinite(value) else None


def trade_off_set(points: Sequence[Sequence[float]], senses: Sequence[str]) -> list[int]:
    """Indices of the points that no other point beats, in their given order.

    ``points`` holds one row of objective values per candidate; ``senses``
    gives for each column ``"max"`` or ``"min"``, the better direction. A
    point beats another if it is at least as good in every column and better
    in one, so points with equal values are all kept.
    """
    for sense in senses:
        if sense not in SENSES:
            raise ValueError(f"the better direction is 'max' or 'min', not {sense!r}")
    rows = []
    for row in points:
        if len(row) != len(senses):
            raise ValueError(f"each point needs {len(senses)} values, one for each objective; got {len(row)}")
        if any(_number(value) is None for value in row):
            raise ValueError(f"point {tuple(row)!r} has a value that is not a finite number")
        # Turn every objective into "bigger is better".
        rows.append([value if sense == "max" else -value for value, sense in zip(row, senses)])
    keep = []
    for i, a in enumerate(rows):
        beaten = any(
            all(b[k] >= a[k] for k in range(len(a))) and any(b[k] > a[k] for k in range(len(a)))
            for j, b in enumerate(rows)
            if j != i
        )
        if not beaten:
            keep.append(i)
    return keep


def _candidates(sweep: Sweep, objectives: Mapping[str, str]) -> list[CaseResult]:
    """Cases that were evaluated and gave a finite number for every objective."""
    return [
        case
        for case in sweep.ok
        if all(_number(case.results.get(name)) is not None for name in objectives)
    ]


def trade_off(sweep: Sweep, objectives: Mapping[str, str]) -> tuple[CaseResult, ...]:
    """The cases of a sweep that no other case beats on the named objectives.

    ``objectives`` maps a result name to ``"max"`` or ``"min"``. Failed cases
    and cases without a finite number for every objective are left out. The
    cases come in the order of the sweep.

    Raises ValueError for a name that is not a result, a swept value or a
    status column such as ``seconds`` among them.
    """
    _check_objectives(objectives)
    names = list(objectives)
    columns = sweep.columns()
    unknown = [name for name in names if name not in columns]
    if unknown:
        raise ValueError(f"the sweep has no result named {', '.join(map(repr, unknown))}")
    results = [name for name in columns if name not in sweep.parameters and name not in FIXED_COLUMNS]
    for name in names:
        if name not in results:
            raise ValueError(
                f"'{name}' is not a result of the evaluation, so it cannot be an objective; "
                f"the results are {', '.join(results) or '(none)'}"
            )
    found = _candidates(sweep, objectives)
    rows = [[float(case.results[name]) for name in names] for case in found]
    keep = trade_off_set(rows, [objectives[name] for name in names])
    return tuple(found[i] for i in keep)


def _format(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, bool):
        return "yes" if value else "no"
    if isinstance(value, float):
        return f"{value:.4g}"
    return str(value)


def _cell(text: Any) -> str:
    """Text for a Markdown table cell: a bar would end the cell, so it is escaped."""
    return str(text).replace("|", "\\|")


def comparison_table(
    sweep: Sweep,
    columns: Sequence[str] | None = None,
    sort_by: str | None = None,
    descending: bool = False,
    objectives: Mapping[str, str] | None = None,
) -> str:
    """The evaluated cases of a sweep as a Markdown table.

    ``columns`` picks and orders the columns (swept values and results); the
    default is every swept value, then every result. ``sort_by`` sorts the rows
    by a column, a missing value last. With ``objectives`` (as for
    ``trade_off``) a column marks the cases in the trade-off set. Numbers show
    four significant digits. Failed cases are not listed, only counted in a
    line below the table.
    """
    available = [name for name in sweep.columns() if name not in FIXED_COLUMNS]
    columns = list(columns) if columns is not None else available
    for name in columns:
        if name not in available:
            raise ValueError(f"the sweep has no column '{name}'; it has {', '.join(available)}")
    if sort_by is not None and sort_by not in available:
        raise ValueError(f"cannot sort by '{sort_by}'; the sweep has {', '.join(available)}")
    best: set[int] = set()
    if objectives is not None:
        best = {id(case) for case in trade_off(sweep, objectives)}
    cases = list(sweep.ok)
    if sort_by is not None:
        def key(case: CaseResult) -> tuple[bool, Any]:
            value = {**case.values, **case.results}.get(sort_by)
            number = _number(value)
            ordered = number if number is not None else value
            return (value is None or (isinstance(value, float) and math.isnan(value)), ordered)

        present = [case for case in cases if not key(case)[0]]
        missing = [case for case in cases if key(case)[0]]
        try:
            present.sort(key=lambda case: key(case)[1], reverse=descending)
        except TypeError:
            raise ValueError(f"cannot sort by '{sort_by}': its values cannot be compared") from None
        cases = present + missing
    header = [*columns, *(["trade-off"] if objectives is not None else [])]
    lines = ["| " + " | ".join(header) + " |", "|" + "|".join("---" for _ in header) + "|"]
    for case in cases:
        row = {**case.values, **case.results}
        cells = [_format(row.get(name)) for name in columns]
        if objectives is not None:
            cells.append("yes" if id(case) in best else "")
        lines.append("| " + " | ".join(_cell(cell) for cell in cells) + " |")
    if sweep.failed:
        lines.append("")
        lines.append(f"{len(sweep.failed)} failed case{'s' if len(sweep.failed) > 1 else ''} not shown.")
    return "\n".join(lines) + "\n"


def write_table(sweep: Sweep, path: str | Path, **options: Any) -> Path:
    """Write the comparison table to a ``.md`` or ``.csv`` file. Returns the file.

    The options are those of ``comparison_table``. A CSV file holds the whole
    result table of the sweep (``Sweep.write_csv``), failed cases included.
    """
    path = _report_path(path, TABLE_FORMATS)
    if path.suffix.lower() == ".csv":
        sweep.write_csv(path)
    else:
        path.write_text(comparison_table(sweep, **options), encoding="utf-8")
    return path


def _report_path(path: str | Path, suffixes: Sequence[str]) -> Path:
    path = Path(path)
    if path.is_dir():
        raise ValueError(f"{path} is a folder; give the name of a file")
    if path.suffix.lower() not in suffixes:
        raise ValueError(f"{path}: the file must end in {' or '.join(suffixes)}")
    if not path.parent.is_dir():
        raise ValueError(f"{path}: the folder {path.parent} does not exist")
    return path


def draw_trade_off(sweep: Sweep, objectives: Mapping[str, str], title: str = "") -> Figure:
    """A picture of two objectives for every evaluated case, the trade-off set joined.

    ``objectives`` holds exactly two results, each ``"max"`` or ``"min"``; the
    first goes along the horizontal axis. Grey dots are cases another case
    beats; the coloured dots are the trade-off set, joined by a line in the
    order of the first objective.
    """
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    _check_objectives(objectives, at_least=2)
    if len(objectives) != 2:
        raise ValueError("a trade-off plot shows two objectives; for more, use trade_off or comparison_table")
    x_name, y_name = objectives
    front = trade_off(sweep, objectives)
    everything = _candidates(sweep, objectives)
    figure = Figure(figsize=(6.0, 4.2))
    FigureCanvasAgg(figure)
    axes = figure.add_subplot()
    others = [case for case in everything if case not in front]
    axes.scatter(
        [case.results[x_name] for case in others], [case.results[y_name] for case in others],
        color="0.65", s=22, label="beaten by another case", zorder=2,
    )
    ordered = sorted(front, key=lambda case: case.results[x_name])
    xs = [case.results[x_name] for case in ordered]
    ys = [case.results[y_name] for case in ordered]
    axes.plot(xs, ys, color="#1f77b4", linewidth=1.2, zorder=3)
    axes.scatter(xs, ys, color="#1f77b4", s=34, label="trade-off set", zorder=4)
    arrow = {"max": "higher is better", "min": "lower is better"}
    axes.set_xlabel(f"{x_name} ({arrow[objectives[x_name]]})")
    axes.set_ylabel(f"{y_name} ({arrow[objectives[y_name]]})")
    axes.grid(True, color="0.9")
    axes.legend(frameon=False)
    if title:
        axes.set_title(title)
    figure.tight_layout()
    return figure


def plot_trade_off(sweep: Sweep, objectives: Mapping[str, str], path: str | Path, title: str = "") -> Path:
    """Save the trade-off picture as ``.png``, ``.svg`` or ``.pdf``. Returns the file written."""
    from polecraft.plot import picture_path

    path = picture_path(path)
    figure = draw_trade_off(sweep, objectives, title=title)
    figure.savefig(path, dpi=200, bbox_inches="tight")
    return path


def design_report(
    design: Design,
    results: Mapping[str, Any],
    title: str = "",
    units: Mapping[str, str] | None = None,
    figures: Sequence[str | Path] = (),
    notes: Sequence[str] = (),
    materials: Mapping[str, Material] | None = None,
    raised: WarningLog | None = None,
    demagnetisation: Demagnetisation | None = None,
    machine: Machine | None = None,
    mesh: Mesh | None = None,
    demagnetisation_current: float | None = None,
) -> str:
    """A one-page Markdown report of a design and its results.

    It lists the design by group, the materials the results were computed
    with, the results with their ``units`` (a name to unit text map, for
    example ``{"torque_Nm": "N m"}``), the margin of the magnets to
    demagnetisation, the warnings raised while computing and those of the
    design file, then ``notes`` and the pictures ``figures`` (file names,
    linked as they are given). ``results`` can be the results of a sweep
    case, a number or text for each name.

    ``materials`` is the grade-name to model map the studies were given.
    The grade names in the design file are not always the models solved, so
    the report describes each part from its model, and puts a notice at the
    top when any of them is a library placeholder or was made by hand, or
    when ``materials`` is not given. ``raised`` is the log of
    ``collect_warnings`` around the studies.

    The demagnetisation line is from ``demagnetisation``, the result of
    ``polecraft.studies.demagnetisation``, or else from that check run here
    at the design's magnet temperature, at ``demagnetisation_current`` (peak
    phase current, A) all along -d, for ``machine`` (the design's) on
    ``mesh`` with ``materials``. Where
    the magnet's model lacks the data the check needs, the line says so.

    Raises ValueError when ``materials`` lacks a model for a grade the
    design names, or gives a name in place of a model.
    """
    units = units or {}
    parts = None if materials is None else _solved_parts(design, materials)
    data = design_to_dict(design)
    lines = [f"# {title or f'{design.slots}-slot, {design.poles}-pole {design.type} design'}", ""]
    lines += _notice(parts)
    lines += ["## Design", "", "| group | values |", "|---|---|"]
    top = {key: value for key, value in data.items() if not isinstance(value, dict)}
    lines.append("| machine | " + _cell(_pairs(top)) + " |")
    for group, value in data.items():
        if isinstance(value, dict):
            lines.append(f"| {_cell(group)} | " + _cell(_pairs(value)) + " |")
    lines += ["", "## Materials used", ""]
    if parts is not None:
        lines += ["| part | material |", "|---|---|"]
        lines += [f"| {_cell(part)} | {_cell(_described(model))} |" for part, _, model in parts]
    else:
        lines.append(MATERIALS_NOT_GIVEN)
    lines += ["", "## Results", "", "| result | value | unit |", "|---|---|---|"]
    for name, value in results.items():
        lines.append(f"| {_cell(name)} | {_cell(_format(value))} | {_cell(units.get(name, ''))} |")
    if not results:
        lines.append("| (none) | | |")
    line = _demagnetisation_line(design, materials, demagnetisation, machine, mesh, demagnetisation_current)
    lines += ["", "## Demagnetisation", "", line]
    lines += ["", "## Warnings while computing", ""]
    if raised is None:
        lines.append(WARNINGS_NOT_COLLECTED)
    elif not raised.entries:
        lines.append("None were raised.")
    for name, message, count in raised.entries if raised is not None else ():
        lines.append(f"- {name}, {count} times: {message}" if count > 1 else f"- {name}: {message}")
    if design.warnings:
        lines += ["", "## Design file warnings", ""]
        lines += [f"- {warning}" for warning in design.warnings]
    if notes:
        lines += ["", "## Notes", ""]
        lines += [f"- {note}" for note in notes]
    for figure in figures:
        lines += ["", f"![{Path(figure).stem}]({Path(figure).as_posix()})"]
    return "\n".join(lines) + "\n"


def _solved_parts(design: Design, materials: Mapping[str, Material]) -> list[tuple[str, str, Material]]:
    """(part, grade name, model) for the steel of each part and the magnet."""
    named = (
        ("stator steel", "stator steel", design.steel.stator),
        ("rotor steel", "rotor steel", design.steel.rotor),
        ("magnet", "magnet grade", design.magnet.material),
    )
    parts = []
    for part, kind, name in named:
        if name not in materials:
            raise ValueError(f"materials has no model for the {kind} '{name}' the design names")
        model = materials[name]
        if isinstance(model, str):
            raise ValueError(
                f"materials['{name}']: give the model the results were computed with, not {model!r}"
            )
        parts.append((part, name, model))
    return parts


def _described(model: Material) -> str:
    """Where a model came from, in words."""
    origin = getattr(model, "origin", None)
    if origin is None:
        return f"a {type(model).__name__} model given by hand, not from the material library"
    if origin.placeholder:
        return f"{origin.name}, a placeholder in the material library, not real data"
    return f"{origin.name}, from the material library"


def _notice(parts: list[tuple[str, str, Material]] | None) -> list[str]:
    """The notice at the top of a report whose materials are not known to be real data."""
    if parts is None:
        return [
            f"> **{NOTICE} until checked.** The materials the results were computed with were "
            "not given, so this report cannot say whether they are real data.",
            "",
        ]
    stand_ins = [
        (part, model) for part, _, model in parts
        if getattr(model, "origin", None) is None or model.origin.placeholder
    ]
    if not stand_ins:
        return []
    lines = [f"> **{NOTICE}.** Some materials the results were computed with are stand-ins:", ">"]
    lines += [f"> - {part}: {_described(model)}" for part, model in stand_ins]
    lines += [">", "> Use the results to compare designs, not to judge a motor.", ""]
    return lines


def _demagnetisation_line(
    design: Design,
    materials: Mapping[str, Material] | None,
    result: Demagnetisation | None,
    machine: Machine | None,
    mesh: Mesh | None,
    current: float | None,
) -> str:
    """One line on the magnets' margin to the knee, checked here if need be and possible."""
    from polecraft.core.materials import Magnet

    temperature = design.magnet.temperature_C
    if result is None:
        if materials is None or machine is None or mesh is None or current is None:
            return DEMAGNETISATION_NOT_CHECKED
        magnet = materials[design.magnet.material]
        if not isinstance(magnet, Magnet):
            return f"Not checked: the magnet's model is a {type(magnet).__name__}, not a Magnet."
        try:
            # The data the check needs, before any solve.
            magnet.knee_field(temperature)
        except ValueError as error:
            return f"Not checked: {error}."
        if machine.design != design:
            raise ValueError("the machine given for the demagnetisation check is not that of the design")
        from polecraft.studies.demagnetisation import demagnetisation

        try:
            result = demagnetisation(machine, mesh, materials, current, advance=math.pi / 2)
        except ValueError as error:
            return f"Not checked: {error}."
    share = result.worst / result.knee
    line = (
        f"Checked at {result.temperature:g} C, {result.current:g} A peak, current advance "
        f"{math.degrees(result.advance):g} degrees: the worst demagnetising field is "
        f"{100.0 * share:.0f} % of the knee field Hk"
    )
    if result.flagged:
        line += f"; {100.0 * result.share_beyond:.0f} % of the magnet area passes the knee."
    else:
        line += f", a margin of {100.0 * result.margin:.0f} %; no part of the magnets passes the knee."
    if result.temperature != temperature:
        line += f" (the design's magnet temperature is {temperature:g} C)"
    return line


def _pairs(group: Mapping[str, Any], prefix: str = "") -> str:
    """Name = value pairs of a group, a nested group's names joined with a dot."""
    parts = []
    for name, value in group.items():
        if isinstance(value, dict):
            parts.append(_pairs(value, f"{prefix}{name}."))
        else:
            parts.append(f"{prefix}{name} = {'not set' if value is None else value}")
    return ", ".join(parts)


def write_design_report(path: str | Path, design: Design, results: Mapping[str, Any], **options: Any) -> Path:
    """Write ``design_report`` to a ``.md`` or ``.pdf`` file. Returns the file written.

    The options are those of ``design_report``. A PDF holds the same text on
    A4 pages, then each of the ``figures`` on a page of its own. A figure
    given as a relative path is looked for in the report's folder, where a
    Markdown viewer looks for it; it must be a picture Matplotlib can read,
    such as ``.png``.
    """
    path = _report_path(path, REPORT_FORMATS)
    text = design_report(design, results, **options)
    if path.suffix.lower() == ".pdf":
        pictures = [_figure_file(path, figure) for figure in options.get("figures", ())]
        _write_pdf(path, text, pictures)
    else:
        path.write_text(text, encoding="utf-8")
    return path


# A4 in points, and the type sizes and line heights of the PDF report.
PAGE_WIDTH, PAGE_HEIGHT = 595.28, 841.89
MARGIN = 54.0
BODY_SIZE, BODY_LINE = 9.0, 12.5
TABLE_SIZE, TABLE_LINE = 7.5, 10.0
# Characters that fit across the text width: DejaVu Sans averages a little over
# half its size per character, DejaVu Sans Mono is 0.6 of its size.
BODY_CHARACTERS = 92
TABLE_CHARACTERS = 104
NOTICE_COLOUR = "#9b1c1c"


def _figure_file(report: Path, figure: str | Path) -> Path:
    """Where a figure of the report is: as given if absolute, else in the report's folder."""
    figure = Path(figure)
    found = figure if figure.is_absolute() else report.parent / figure
    if not found.is_file():
        raise ValueError(f"figure {figure} not found (looked for {found})")
    if found.suffix.lower() == ".svg":
        raise ValueError(f"figure {figure}: a PDF report takes pixel pictures such as .png, not .svg")
    return found


def _wrapped(text: str, width: int, indent: str = "") -> list[str]:
    """Lines of at most ``width`` characters; a hyphenated name stays whole."""
    return textwrap.wrap(
        text, width, subsequent_indent=indent, break_on_hyphens=False
    ) or [""]


def _column_widths(rows: list[list[str]], total: int) -> list[int]:
    """Character widths of the columns: each its widest cell, the widest cut to fit ``total``."""
    natural = [max(len(row[i]) if i < len(row) else 0 for row in rows) for i in range(len(rows[0]))]
    widths = [0] * len(natural)
    room = total - 2 * (len(natural) - 1)
    left = sorted(range(len(natural)), key=lambda i: natural[i])
    while left:
        share = room // len(left)
        column = left.pop(0)
        widths[column] = max(4, min(natural[column], share))
        room -= widths[column]
    return widths


class _Pages:
    """Lines of text set down an A4 page, a new page begun when one is full."""

    def __init__(self, pdf: Any) -> None:
        self.pdf = pdf
        self.number = 0
        self.figure = None
        self.y = 0.0

    def _new(self) -> None:
        from matplotlib.backends.backend_agg import FigureCanvasAgg
        from matplotlib.figure import Figure

        self.close()
        self.number += 1
        self.figure = Figure(figsize=(PAGE_WIDTH / 72.0, PAGE_HEIGHT / 72.0))
        FigureCanvasAgg(self.figure)
        self.figure.text(
            0.5, 0.5 * MARGIN / PAGE_HEIGHT, f"page {self.number}",
            ha="center", va="center", size=7.5, color="0.4",
        )
        self.y = PAGE_HEIGHT - MARGIN

    def room(self, height: float) -> None:
        """Begin a new page unless ``height`` points fit on this one."""
        if self.figure is None or self.y - height < MARGIN:
            self._new()

    def text(self, x: float, line: str, height: float, advance: bool = True, **style: Any) -> None:
        """Put one line of text at ``x`` points from the left margin."""
        from matplotlib.text import Text

        self.room(height)
        if hasattr(Text, "set_fontfeatures"):
            # Matplotlib 3.11 joins fi, fl and ffi into one glyph, which a reader
            # of the PDF can then neither search for nor copy.
            style["fontfeatures"] = ["-liga"]
        self.figure.text(
            (MARGIN + x) / PAGE_WIDTH, (self.y - 0.8 * height) / PAGE_HEIGHT, line,
            va="baseline", **style,
        )
        if advance:
            self.y -= height

    def rule(self, colour: str = "0.6", top: float | None = None, x: float = 0.0, width: float | None = None) -> None:
        """A thin line across the text width, or down from ``top`` beside a notice."""
        from matplotlib.lines import Line2D

        if top is None:
            xs = [(MARGIN + x) / PAGE_WIDTH, (MARGIN + x + (width or PAGE_WIDTH - 2 * MARGIN)) / PAGE_WIDTH]
            ys = [self.y / PAGE_HEIGHT] * 2
        else:
            xs = [(MARGIN + x) / PAGE_WIDTH] * 2
            ys = [top / PAGE_HEIGHT, self.y / PAGE_HEIGHT]
        self.figure.add_artist(Line2D(xs, ys, color=colour, linewidth=0.6))

    def gap(self, points: float) -> None:
        if self.figure is not None:
            self.y -= points

    def picture(self, path: Path, caption: str) -> None:
        """A page holding one picture, scaled to fit, under its caption."""
        from matplotlib.image import imread

        self._new()
        self.text(0.0, caption, 16.0, size=11.5, weight="bold")
        image = imread(path)
        bottom, top = MARGIN / PAGE_HEIGHT, (self.y - 8.0) / PAGE_HEIGHT
        axes = self.figure.add_axes(
            (MARGIN / PAGE_WIDTH, bottom, 1.0 - 2.0 * MARGIN / PAGE_WIDTH, top - bottom)
        )
        axes.imshow(image, interpolation="lanczos")
        axes.set_axis_off()

    def close(self) -> None:
        if self.figure is not None:
            self.pdf.savefig(self.figure)
            self.figure = None


def _write_pdf(path: Path, markdown: str, pictures: Sequence[Path]) -> None:
    """Set the Markdown of ``design_report`` on A4 pages, then a page for each picture."""
    from matplotlib.backends.backend_pdf import PdfPages

    from polecraft import __version__

    lines = markdown.splitlines()
    title = lines[0].removeprefix("# ") if lines else ""
    captions = []
    with PdfPages(path, metadata={"Title": title, "Creator": f"polecraft {__version__}"}) as pdf:
        pages = _Pages(pdf)
        index = 0
        while index < len(lines):
            line = lines[index]
            if line.startswith("# "):
                pages.text(0.0, line[2:], 22.0, size=15.0, weight="bold")
                pages.gap(4.0)
            elif line.startswith("## "):
                pages.room(18.0 + 2 * BODY_LINE)  # a heading is not left alone at a page foot
                pages.gap(6.0)
                pages.text(0.0, line[3:], 18.0, size=11.5, weight="bold")
            elif line.startswith(">"):
                block = []
                while index < len(lines) and lines[index].startswith(">"):
                    block.append(lines[index][1:].strip().replace("**", ""))
                    index += 1
                _notice_block(pages, block)
                continue
            elif line.startswith("|"):
                rows = []
                while index < len(lines) and lines[index].startswith("|"):
                    if not lines[index].startswith("|---"):
                        rows.append(_cells(lines[index]))
                    index += 1
                _table(pages, rows)
                continue
            elif line.startswith("!["):
                captions.append(line[2 : line.index("]")])
            elif line.startswith("- "):
                for number, part in enumerate(_wrapped(line[2:], BODY_CHARACTERS - 2)):
                    pages.text(0.0 if number == 0 else 10.0, ("-  " if number == 0 else "") + part, BODY_LINE, size=BODY_SIZE)
            elif line.strip():
                for part in _wrapped(line, BODY_CHARACTERS):
                    pages.text(0.0, part, BODY_LINE, size=BODY_SIZE)
            else:
                pages.gap(0.5 * BODY_LINE)
            index += 1
        for picture, caption in zip(pictures, captions):
            pages.picture(picture, caption)
        pages.close()


def _cells(row: str) -> list[str]:
    """The cells of a Markdown table row, escaped bars put back."""
    inner = row.strip()[1:-1].replace("\\|", "\0")
    return [cell.strip().replace("\0", "|") for cell in inner.split("|")]


def _table(pages: _Pages, rows: list[list[str]]) -> None:
    """A table in a fixed-width type: a bold heading row, each cell wrapped in its column."""
    widths = _column_widths(rows, TABLE_CHARACTERS)
    step = TABLE_SIZE * 0.6  # points per character of DejaVu Sans Mono
    for number, row in enumerate(rows):
        cells = [_wrapped(cell, width) for cell, width in zip(row, widths)]
        height = max(len(cell) for cell in cells) * TABLE_LINE
        pages.room(height)
        top = pages.y
        x = 0.0
        for cell, width in zip(cells, widths):
            pages.y = top
            for part in cell:
                pages.text(
                    x, part, TABLE_LINE, family="monospace", size=TABLE_SIZE,
                    weight="bold" if number == 0 else "normal",
                )
            x += (width + 2) * step
        pages.y = top - height - 2.0
        if number == 0:
            pages.rule(width=x - 2 * step)
            pages.gap(2.0)


def _notice_block(pages: _Pages, block: list[str]) -> None:
    """A notice in a dark red, a bar down its left side."""
    parts = []
    for line in block:
        if not line:
            parts.append("")
        elif line.startswith("- "):
            parts += ["-  " + part.lstrip() if n == 0 else "   " + part for n, part in enumerate(_wrapped(line[2:], BODY_CHARACTERS - 6))]
        else:
            parts += _wrapped(line, BODY_CHARACTERS - 3)
    pages.room(BODY_LINE * min(len(parts), 4))
    top = pages.y
    for part in parts:
        if pages.y - BODY_LINE < MARGIN:
            pages.rule(NOTICE_COLOUR, top=top)
            pages.room(BODY_LINE)
            top = pages.y
        if part:
            pages.text(10.0, part, BODY_LINE, size=BODY_SIZE, color=NOTICE_COLOUR)
        else:
            pages.gap(0.5 * BODY_LINE)
    pages.rule(NOTICE_COLOUR, top=top)
