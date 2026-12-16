"""Reports: comparison tables, trade-off plots and a one-page design report.

These work on the results of a sweep (``polecraft.studies.sweep``) or on the
results of one design. They do no field solves.

The trade-off set (also called the Pareto front) holds the cases that no
other case beats: a case is dropped when another is at least as good in
every objective and better in one. Each objective is named with the
direction that is better, ``"max"`` or ``"min"``.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import TYPE_CHECKING, Any, Mapping, Sequence

from polecraft.design import Design, design_to_dict
from polecraft.studies.sweep import FIXED_COLUMNS, CaseResult, Sweep

if TYPE_CHECKING:
    from matplotlib.figure import Figure

__all__ = [
    "trade_off_set", "trade_off", "comparison_table", "write_table",
    "draw_trade_off", "plot_trade_off", "design_report", "write_design_report",
]

SENSES = ("max", "min")
TABLE_FORMATS = (".md", ".csv")
MATERIALS_NOT_GIVEN = (
    "The materials the results were computed with were not given; the grade names in the "
    "design above may not be the ones that were solved."
)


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
    materials: Mapping[str, str] | None = None,
) -> str:
    """A one-page Markdown report of a design and its results.

    It lists the design by group, the materials the results were computed
    with, the results with their ``units`` (a name to unit text map, for
    example ``{"torque_Nm": "N m"}``), any warnings the design file raised,
    then ``notes`` and the pictures ``figures`` (file names, linked as they
    are given). ``results`` can be the results of a sweep case, a number or
    text for each name.

    The grade names in the design file are not always the models that were
    solved (a study takes its materials as an argument), so ``materials``
    maps each part to a text naming what was used, for example
    ``{"steel": "M270-35A", "magnet": "N42 at 80 C"}``. Without it the
    report says that the materials were not given.
    """
    units = units or {}
    if materials is not None:
        for part, used in materials.items():
            if not isinstance(used, str):
                raise ValueError(f"material '{part}': name what was used with text, not {used!r}")
    data = design_to_dict(design)
    lines = [f"# {title or f'{design.slots}-slot, {design.poles}-pole {design.type} design'}", ""]
    lines += ["## Design", "", "| group | values |", "|---|---|"]
    top = {key: value for key, value in data.items() if not isinstance(value, dict)}
    lines.append("| machine | " + _cell(_pairs(top)) + " |")
    for group, value in data.items():
        if isinstance(value, dict):
            lines.append(f"| {_cell(group)} | " + _cell(_pairs(value)) + " |")
    lines += ["", "## Materials used", ""]
    if materials:
        lines += ["| part | material |", "|---|---|"]
        lines += [f"| {_cell(part)} | {_cell(used)} |" for part, used in materials.items()]
    else:
        lines.append(MATERIALS_NOT_GIVEN)
    lines += ["", "## Results", "", "| result | value | unit |", "|---|---|---|"]
    for name, value in results.items():
        lines.append(f"| {_cell(name)} | {_cell(_format(value))} | {_cell(units.get(name, ''))} |")
    if not results:
        lines.append("| (none) | | |")
    if design.warnings:
        lines += ["", "## Warnings", ""]
        lines += [f"- {warning}" for warning in design.warnings]
    if notes:
        lines += ["", "## Notes", ""]
        lines += [f"- {note}" for note in notes]
    for figure in figures:
        lines += ["", f"![{Path(figure).stem}]({Path(figure).as_posix()})"]
    return "\n".join(lines) + "\n"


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
    """Write ``design_report`` to a ``.md`` file. Returns the file written."""
    path = _report_path(path, (".md",))
    path.write_text(design_report(design, results, **options), encoding="utf-8")
    return path
