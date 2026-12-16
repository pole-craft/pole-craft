"""Reports: the trade-off set, comparison tables, the trade-off picture and the design report."""

import csv
import dataclasses
import math
import warnings
from pathlib import Path

import numpy as np
import pytest

from polecraft.core.materials import LossRangeWarning, Magnet, Origin, load_material
from polecraft.design import load_design
from polecraft.studies.demagnetisation import Demagnetisation
from polecraft.studies.flux_map import FluxMap
from polecraft.studies.report import (
    collect_warnings,
    comparison_table,
    design_report,
    draw_trade_off,
    plot_trade_off,
    trade_off,
    trade_off_set,
    write_design_report,
    write_table,
)
from polecraft.studies.sweep import CaseResult, Sweep
from polecraft.studies.torque_speed import torque_speed
from polecraft.timing import Timings

ROOT = Path(__file__).resolve().parents[2]
OBJECTIVES = {"torque": "max", "loss": "min"}


def case(index, torque, loss, ok=True, **extra):
    results = {"torque": torque, "loss": loss, **extra} if ok else {}
    return CaseResult(
        values={"winding.turns_per_coil": index},
        status="ok" if ok else "failed",
        results=results,
        error=None if ok else "RuntimeError: no solve",
        warnings=(),
        seconds=0.1,
    )


def sweep_of(*cases):
    return Sweep(parameters=("winding.turns_per_coil",), cases=tuple(cases))


@pytest.fixture(scope="module")
def design():
    return load_design(ROOT / "designs" / "qdd_outer_12s10p.yaml")


# The trade-off set on synthetic data


def test_a_known_front_is_found():
    # More torque for more loss: (1,1), (2,2), (3,3) all stay; (1,3) and (2,3) are beaten.
    points = [(1, 1), (2, 2), (3, 3), (1, 3), (2, 3)]
    assert trade_off_set(points, ["max", "min"]) == [0, 1, 2]


def test_both_directions_are_used():
    points = [(1, 1), (2, 2), (3, 3)]
    assert trade_off_set(points, ["max", "max"]) == [2]
    assert trade_off_set(points, ["min", "min"]) == [0]
    assert trade_off_set(points, ["max", "min"]) == [0, 1, 2]
    assert trade_off_set(points, ["min", "max"]) == [0, 1, 2]  # along the diagonal none beats another


def test_equal_points_are_all_kept_and_a_worse_one_is_dropped():
    points = [(2, 2), (2, 2), (1, 2)]
    assert trade_off_set(points, ["max", "max"]) == [0, 1]


def test_one_objective_keeps_the_best_and_its_ties():
    assert trade_off_set([(3,), (5,), (5,), (1,)], ["max"]) == [1, 2]
    assert trade_off_set([(3,), (5,), (1,)], ["min"]) == [2]


def test_no_points_give_an_empty_set():
    assert trade_off_set([], ["max", "min"]) == []


def test_a_single_point_is_its_own_front():
    assert trade_off_set([(4, 9)], ["max", "min"]) == [0]


@pytest.mark.parametrize("seed", range(5))
def test_the_set_matches_a_check_over_random_points(seed):
    rng = np.random.default_rng(seed)
    points = rng.integers(0, 6, size=(40, 3)).tolist()  # small integers make ties likely
    senses = ["max", "min", "max"]
    sign = [1 if sense == "max" else -1 for sense in senses]

    def beats(a, b):
        better = [x * s - y * s for x, y, s in zip(a, b, sign)]
        return all(d >= 0 for d in better) and any(d > 0 for d in better)

    expected = [i for i, p in enumerate(points) if not any(beats(q, p) for q in points)]
    assert trade_off_set(points, senses) == expected
    # No kept point is beaten by any point, and every dropped point is beaten by a kept one.
    kept = set(expected)
    for i, p in enumerate(points):
        if i not in kept:
            assert any(beats(points[j], p) for j in kept)


@pytest.mark.parametrize(
    "points, senses",
    [
        ([(1, 2)], ["max"]),
        ([(1, 2), (3,)], ["max", "min"]),
        ([(1, math.nan)], ["max", "min"]),
        ([(1, math.inf)], ["max", "min"]),
        ([(1, 2)], ["max", "best"]),
    ],
)
def test_bad_input_to_the_set_is_refused(points, senses):
    with pytest.raises(ValueError):
        trade_off_set(points, senses)


# The trade-off set of a sweep


def test_a_sweep_gives_its_front_in_the_order_of_the_sweep():
    sweep = sweep_of(case(1, 1.0, 1.0), case(2, 3.0, 3.0), case(3, 2.0, 3.0), case(4, 2.0, 2.0))
    found = trade_off(sweep, OBJECTIVES)
    assert [c.values["winding.turns_per_coil"] for c in found] == [1, 2, 4]


def test_failed_cases_and_missing_or_bad_numbers_are_left_out():
    sweep = sweep_of(
        case(1, 5.0, 1.0, ok=False),  # would win, but failed
        case(2, 2.0, 2.0),
        case(3, math.nan, 0.1),
        case(4, None, 0.1),
        case(5, True, 0.1),  # True/False is not a number
        case(6, 1.0, 1.0),
    )
    found = trade_off(sweep, OBJECTIVES)
    assert [c.values["winding.turns_per_coil"] for c in found] == [2, 6]


def test_a_sweep_with_nothing_to_compare_gives_an_empty_front():
    assert trade_off(sweep_of(case(1, None, None), case(2, 1.0, 1.0, ok=False)), OBJECTIVES) == ()


def test_an_unknown_objective_or_direction_is_refused():
    sweep = sweep_of(case(1, 1.0, 1.0))
    with pytest.raises(ValueError, match="no result named 'power'"):
        trade_off(sweep, {"power": "max"})
    with pytest.raises(ValueError, match="'max' or 'min'"):
        trade_off(sweep, {"torque": "biggest"})
    with pytest.raises(ValueError, match="at least 1"):
        trade_off(sweep, {})


# The comparison table


def test_the_table_lists_the_evaluated_cases():
    sweep = sweep_of(case(1, 1.0, 1.0), case(2, 2.0, 2.0), case(3, 0, 0, ok=False))
    lines = comparison_table(sweep).splitlines()
    assert lines[0] == "| winding.turns_per_coil | torque | loss |"
    assert lines[1] == "|---|---|---|"
    assert lines[2:4] == ["| 1 | 1 | 1 |", "| 2 | 2 | 2 |"]
    assert lines[-1] == "1 failed case not shown."
    assert len(lines) == 6  # header, rule, two cases, blank, failed line


def test_the_table_shows_four_significant_digits_and_yes_no():
    sweep = sweep_of(case(1, 1.23456789, 2.0, saturated=True, note="a|b"))
    row = comparison_table(sweep).splitlines()[2]
    assert row == "| 1 | 1.235 | 2 | yes | a\\|b |"


def test_columns_pick_and_order_and_sorting_works():
    sweep = sweep_of(case(1, 3.0, 1.0), case(2, 1.0, 2.0), case(3, 2.0, 3.0), case(4, None, 4.0))
    text = comparison_table(sweep, columns=["loss", "torque"], sort_by="torque", descending=True)
    lines = text.splitlines()
    assert lines[0] == "| loss | torque |"
    assert [line.split(" | ")[0].strip("| ") for line in lines[2:]] == ["1", "3", "2", "4"]  # None last
    ascending = comparison_table(sweep, sort_by="torque").splitlines()[2:]
    assert [line.split(" | ")[0].strip("| ") for line in ascending] == ["2", "3", "1", "4"]


def test_the_objectives_mark_the_trade_off_set():
    sweep = sweep_of(case(1, 1.0, 1.0), case(2, 3.0, 3.0), case(3, 2.0, 3.0))
    lines = comparison_table(sweep, columns=["torque", "loss"], objectives=OBJECTIVES).splitlines()
    assert lines[0] == "| torque | loss | trade-off |"
    assert [line.endswith("| yes |") for line in lines[2:]] == [True, True, False]


def test_a_bad_column_or_sort_is_refused():
    sweep = sweep_of(case(1, 1.0, 1.0))
    with pytest.raises(ValueError, match="no column 'power'"):
        comparison_table(sweep, columns=["power"])
    with pytest.raises(ValueError, match="cannot sort by 'power'"):
        comparison_table(sweep, sort_by="power")
    with pytest.raises(ValueError, match="cannot sort by 'status'"):
        comparison_table(sweep, sort_by="status")


def test_a_table_file_is_written_as_markdown_or_csv(tmp_path):
    sweep = sweep_of(case(1, 1.0, 1.0), case(2, 0, 0, ok=False))
    md = write_table(sweep, tmp_path / "table.md", sort_by="torque")
    assert md.read_text(encoding="utf-8") == comparison_table(sweep, sort_by="torque")
    out = write_table(sweep, tmp_path / "table.csv")
    with open(out, newline="", encoding="utf-8") as file:
        rows = list(csv.DictReader(file))
    assert [row["status"] for row in rows] == ["ok", "failed"]  # the CSV keeps failed cases


@pytest.mark.parametrize("name", ["table.txt", "missing/table.md", "."])
def test_a_bad_table_path_is_refused(tmp_path, name):
    with pytest.raises(ValueError):
        write_table(sweep_of(case(1, 1.0, 1.0)), tmp_path / name)


# The picture


def test_the_picture_marks_the_trade_off_set():
    sweep = sweep_of(case(1, 1.0, 1.0), case(2, 3.0, 3.0), case(3, 2.0, 3.0), case(4, 0, 0, ok=False))
    figure = draw_trade_off(sweep, OBJECTIVES, title="turns")
    axes = figure.axes[0]
    beaten, front = axes.collections
    assert beaten.get_offsets().tolist() == [[2.0, 3.0]]
    assert front.get_offsets().tolist() == [[1.0, 1.0], [3.0, 3.0]]
    assert axes.get_xlabel() == "torque (higher is better)"
    assert axes.get_ylabel() == "loss (lower is better)"
    assert axes.get_title() == "turns"


def test_the_picture_needs_exactly_two_objectives():
    sweep = sweep_of(case(1, 1.0, 1.0, extra=1.0))
    with pytest.raises(ValueError, match="at least 2"):
        draw_trade_off(sweep, {"torque": "max"})
    with pytest.raises(ValueError, match="two objectives"):
        draw_trade_off(sweep, {"torque": "max", "loss": "min", "extra": "max"})


def test_the_picture_is_written(tmp_path):
    sweep = sweep_of(case(1, 1.0, 1.0), case(2, 3.0, 3.0))
    out = plot_trade_off(sweep, OBJECTIVES, tmp_path / "front.png")
    assert out.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"
    with pytest.raises(ValueError, match="must end in"):
        plot_trade_off(sweep, OBJECTIVES, tmp_path / "front.txt")


# The design report


def test_the_report_holds_the_design_the_results_and_the_units(design):
    text = design_report(
        design,
        {"torque_Nm": 1.23456, "ok": True, "cogging": None},
        units={"torque_Nm": "N m"},
        notes=["checked at 80 C"],
        figures=["figures/front.png"],
    )
    assert text.startswith("# 12-slot, 10-pole qdd_outer design\n")
    assert "air_gap_mm = 0.5" in text
    assert "| magnet | material = N42SH, temperature_C = 80.0 |" in text
    assert "end_winding_overhang_mm = not set" in text
    assert "| torque_Nm | 1.235 | N m |" in text
    assert "| ok | yes |  |" in text
    assert "- checked at 80 C" in text
    assert "![front](figures/front.png)" in text
    assert "## Design file warnings" not in text  # the design has none


def test_the_title_and_no_results_are_handled(design):
    text = design_report(design, {}, title="Reference")
    assert text.startswith("# Reference\n")
    assert "| (none) | | |" in text


def test_the_report_is_short_enough_for_a_page(design):
    text = design_report(design, {f"result_{i}": float(i) for i in range(12)})
    assert len(text.splitlines()) < 60


def test_the_report_file_is_written(tmp_path, design):
    out = write_design_report(tmp_path / "report.md", design, {"torque_Nm": 2.0})
    assert out.read_text(encoding="utf-8") == design_report(design, {"torque_Nm": 2.0})
    with pytest.raises(ValueError, match="must end in .md or .pdf"):
        write_design_report(tmp_path / "report.txt", design, {})
    with pytest.raises(ValueError, match="does not exist"):
        write_design_report(tmp_path / "nowhere" / "report.md", design, {})


def test_a_sweep_case_can_be_reported(design):
    sweep = sweep_of(case(1, 2.5, 1.0))
    text = design_report(design, sweep.ok[0].results)
    assert "| torque | 2.5 |  |" in text
    assert "| loss | 1 |  |" in text


def test_an_objective_that_is_not_a_result_is_refused():
    # A swept value or a column of the table is in the sweep's columns but is
    # not a result, so it cannot rank the cases.
    sweep = sweep_of(case(1, 1.0, 1.0), case(2, 2.0, 2.0))
    for name in ("winding.turns_per_coil", "seconds", "status"):
        with pytest.raises(ValueError, match=f"'{name}' is not a result.*torque, loss"):
            trade_off(sweep, {name: "min"})
        with pytest.raises(ValueError, match="is not a result"):
            comparison_table(sweep, objectives={"torque": "max", name: "min"})


# Materials, and the notice when they are stand-ins

PLACEHOLDERS = {
    "M270-35A": load_material("generic_35A_placeholder"),
    "N42SH": load_material("generic_NdFeB_placeholder"),
}
# The library has no real magnet grade yet: a model that says it came from one.
REAL_MAGNET = Magnet(1.2, remanence_coefficient=-0.0012, origin=Origin("N42SH", placeholder=False))
REAL = {"M270-35A": load_material("M270-35A"), "N42SH": REAL_MAGNET}


def notice(text):
    """The notice above the design, or None."""
    top = text[: text.index("## Design")]
    return top if "Not the figures of a real motor" in top else None


def test_the_materials_used_are_listed(design):
    text = design_report(design, {"torque_Nm": 1.0}, materials=REAL)
    assert "## Materials used" in text
    assert "| stator steel | M270-35A, from the material library |" in text
    assert "| rotor steel | M270-35A, from the material library |" in text
    assert "| magnet | N42SH, from the material library |" in text
    # The section comes before the results it describes.
    assert text.index("## Materials used") < text.index("## Results")


def test_real_materials_give_no_notice(design):
    assert notice(design_report(design, {"torque_Nm": 1.0}, materials=REAL)) is None


def test_placeholders_give_a_notice_at_the_top(design):
    text = design_report(design, {"torque_Nm": 1.0}, materials=PLACEHOLDERS)
    top = notice(text)
    assert top is not None
    assert "generic_35A_placeholder" in top and "generic_NdFeB_placeholder" in top
    assert "| magnet | generic_NdFeB_placeholder, a placeholder in the material library, not real data |" in text


def test_the_notice_follows_the_solved_materials_not_the_grade_names(design):
    # The design names M270-35A and N42SH. Real steel was solved, with a magnet made by hand.
    solved = {"M270-35A": load_material("M270-35A"), "N42SH": Magnet(1.2)}
    top = notice(design_report(design, {}, materials=solved))
    assert top is not None
    assert "magnet" in top and "by hand" in top
    assert "steel" not in top
    # A placeholder model given under the real grade's name is still found.
    solved = {"M270-35A": load_material("generic_35A_placeholder"), "N42SH": REAL_MAGNET}
    top = notice(design_report(design, {}, materials=solved))
    assert "generic_35A_placeholder" in top and "magnet" not in top


def test_a_report_without_materials_says_so(design):
    text = design_report(design, {"torque_Nm": 1.0})
    assert "## Materials used" in text
    assert (
        "The materials the results were computed with were not given; the grade names in the "
        "design above may not be the ones that were solved." in text
    )
    top = notice(text)
    assert top is not None and "not given" in top


def test_materials_must_be_the_models_solved(design):
    with pytest.raises(ValueError, match="'N42SH'.*model.*not 'N42 at 80 C'"):
        design_report(design, {}, materials={**REAL, "N42SH": "N42 at 80 C"})
    with pytest.raises(ValueError, match="no model for the magnet grade 'N42SH'"):
        design_report(design, {}, materials={"M270-35A": load_material("M270-35A")})


def test_a_bar_in_a_report_cell_is_escaped(design):
    text = design_report(design, {"ratio|x": "a|b"}, units={"ratio|x": "N m|A"})
    assert "| ratio\\|x | a\\|b | N m\\|A |" in text


# Warnings raised while computing


def test_warnings_are_collected_merged_and_counted():
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # for what collect_warnings shows again afterwards
        with collect_warnings() as raised:
            for _ in range(3):
                warnings.warn("beyond the fit", LossRangeWarning)
            warnings.warn("a different one", UserWarning)
    assert raised.entries == (
        ("LossRangeWarning", "beyond the fit", 3),
        ("UserWarning", "a different one", 1),
    )


def test_collected_warnings_are_still_shown():
    with pytest.warns(UserWarning, match="still shown"):
        with collect_warnings():
            warnings.warn("still shown", UserWarning)


def test_the_report_lists_the_warnings_raised(design):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        with collect_warnings() as raised:
            for _ in range(2):
                warnings.warn("beyond the fit", LossRangeWarning)
    text = design_report(design, {}, raised=raised)
    assert "## Warnings while computing" in text
    assert "- LossRangeWarning, 2 times: beyond the fit" in text


def test_a_report_says_when_warnings_were_not_collected_or_none_were_raised(design):
    assert "were not collected" in design_report(design, {})
    with collect_warnings() as raised:
        pass
    text = design_report(design, {}, raised=raised)
    assert "were not collected" not in text
    assert "None were raised." in text


def test_a_warning_raised_inside_a_study_reaches_the_report(design):
    # R I = 10 V against a 6 V limit: the study lowers the current and warns.
    d_axis, q_axis = np.linspace(-20.0, 0.0, 5), np.linspace(0.0, 20.0, 5)
    i_d, i_q = np.meshgrid(d_axis, q_axis, indexing="ij")
    psi_d, psi_q = 0.02 + 1e-4 * i_d, 1e-4 * i_q
    fmap = FluxMap(
        d_currents=d_axis, q_currents=q_axis, pole_pairs=5, points=1,
        d_linkage=psi_d, q_linkage=psi_q, torque=7.5 * (psi_d * i_q - psi_q * i_d), timings=Timings(),
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        with collect_warnings() as raised:
            torque_speed(fmap, [0.0, 50.0], 6.0, 20.0, 0.5)
    text = design_report(design, {}, raised=raised)
    assert "- CurrentLimitWarning: " in text and "cannot drive 20 A" in text


# Demagnetisation


def checked(field, temperature=80.0, knee=1.0e6):
    """A demagnetisation result made by hand: two magnet triangles of equal area."""
    return Demagnetisation(
        current=40.0, advance=math.pi / 2, temperature=temperature, remanence=1.1, knee=knee,
        triangles=np.array([0, 1]), area=np.array([1.0, 1.0]), field=np.array(field),
        flux_density=np.array([0.3, 0.2]), run=None,
    )


def demagnetisation_line(text):
    section = text[text.index("## Demagnetisation") :].split("\n\n")[1]
    return section


def test_a_demagnetisation_result_is_reported(design):
    line = demagnetisation_line(design_report(design, {}, demagnetisation=checked([5e5, 6e5])))
    assert "at 80 C" in line and "40 A peak" in line and "advance 90 degrees" in line
    assert "60 % of the knee field" in line and "margin of 40 %" in line
    assert "no part of the magnets passes the knee" in line


def test_a_magnet_past_the_knee_is_reported(design):
    line = demagnetisation_line(design_report(design, {}, demagnetisation=checked([5e5, 1.2e6])))
    assert "120 % of the knee field" in line
    assert "50 % of the magnet area passes the knee" in line


def test_a_check_at_another_temperature_says_so(design):
    line = demagnetisation_line(design_report(design, {}, demagnetisation=checked([5e5, 6e5], 20.0)))
    assert "at 20 C" in line and "the design's magnet temperature is 80 C" in line


def test_without_a_check_the_report_says_how_to_get_one(design):
    line = demagnetisation_line(design_report(design, {}))
    assert line.startswith("Not checked")
    assert "mesh" in line and "current" in line


def test_a_magnet_without_coercivity_data_cannot_be_checked(design):
    # The placeholder magnet has no intrinsic coercivity, so the check cannot run.
    line = demagnetisation_line(
        design_report(
            design, {}, materials=PLACEHOLDERS, machine=object(), mesh=object(), demagnetisation_current=20.0
        )
    )
    assert line.startswith("Not checked")
    assert "intrinsic coercivity" in line


def test_the_report_runs_the_check_when_it_can(design):
    pytest.importorskip("gmsh", reason="meshing needs the optional Gmsh package")
    from polecraft.core.mesh import build_mesh
    from polecraft.machines import machine_for
    from polecraft.studies.demagnetisation import demagnetisation

    magnet = dataclasses.replace(
        REAL_MAGNET, intrinsic_coercivity=1.6e6, intrinsic_coercivity_coefficient=-0.006, knee_ratio=0.9
    )
    materials = {"M270-35A": load_material("M270-35A"), "N42SH": magnet}
    machine = machine_for(design)
    mesh = build_mesh(machine.build_geometry(), size=1.0)
    line = demagnetisation_line(
        design_report(
            design, {}, materials=materials, machine=machine, mesh=mesh, demagnetisation_current=20.0
        )
    )
    direct = demagnetisation(machine, mesh, materials, 20.0, advance=math.pi / 2)
    assert "at 80 C" in line and "20 A peak" in line
    assert f"{100 * direct.worst / direct.knee:.0f} % of the knee field" in line


def test_the_machine_for_the_check_must_be_that_of_the_design(design):
    from polecraft.machines import machine_for

    other = load_design(ROOT / "designs" / "qdd_outer_24s28p.yaml")
    magnet = dataclasses.replace(
        REAL_MAGNET, intrinsic_coercivity=1.6e6, intrinsic_coercivity_coefficient=-0.006, knee_ratio=0.9
    )
    with pytest.raises(ValueError, match="not that of the design"):
        design_report(
            design, {}, materials={**REAL, "N42SH": magnet}, machine=machine_for(other), mesh=object(),
            demagnetisation_current=20.0,
        )


# The report as a PDF


def one_warning():
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        with collect_warnings() as raised:
            warnings.warn("beyond the fit", LossRangeWarning)
    return raised


def picture(path):
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    figure = Figure(figsize=(4, 3))
    FigureCanvasAgg(figure)
    figure.add_subplot().plot([0, 1], [0, 1])
    figure.savefig(path)
    return path


def test_a_pdf_report_is_a_valid_pdf_of_one_page(tmp_path, design, pdf_reader):
    out = write_design_report(tmp_path / "report.pdf", design, {"torque_Nm": 2.0})
    data = out.read_bytes()
    assert data.startswith(b"%PDF-") and data.rstrip().endswith(b"%%EOF")
    pages, _ = pdf_reader(out)
    assert pages == 1


def test_the_pdf_carries_the_notices_and_the_warnings(tmp_path, design, pdf_reader):
    out = write_design_report(
        tmp_path / "report.pdf", design, {"torque_Nm": 2.0},
        title="A PDF report", materials=PLACEHOLDERS, raised=one_warning(),
        notes=("a note of the author",),
    )
    _, text = pdf_reader(out)
    for expected in (
        "A PDF report",
        "Not the figures of a real motor",
        "generic_NdFeB_placeholder, a placeholder in the material library, not real data",
        "Warnings while computing",
        "LossRangeWarning: beyond the fit",
        "Demagnetisation",
        "Not checked:",
        "torque_Nm",
        "a note of the author",
    ):
        assert expected in text, expected
    assert "**" not in text and "|---" not in text  # Markdown marks are not printed


def test_the_pdf_has_the_design_file_warnings(tmp_path, valid_data, pdf_reader):
    from polecraft.design import design_from_dict

    valid_data["steel"]["stacking_factor"] = 0.85
    warned = design_from_dict(valid_data)
    assert warned.warnings
    out = write_design_report(tmp_path / "report.pdf", warned, {})
    words = set(pdf_reader(out)[1].split())
    assert "Design file warnings" in pdf_reader(out)[1]
    for warning in warned.warnings:
        assert set(str(warning).split()) <= words


def test_a_long_report_runs_onto_more_pages_and_loses_nothing(tmp_path, design, pdf_reader):
    notes = [f"note number {i} of a long list" for i in range(150)]
    out = write_design_report(tmp_path / "report.pdf", design, {}, notes=notes)
    pages, text = pdf_reader(out)
    assert pages >= 3
    assert all(note in text for note in notes)


def test_a_long_line_is_wrapped_and_kept_whole(tmp_path, design, pdf_reader):
    words = " ".join(f"word{i}" for i in range(120))
    out = write_design_report(tmp_path / "report.pdf", design, {}, notes=(words,))
    pages, text = pdf_reader(out)
    assert pages == 1
    assert set(words.split()) <= set(text.split())
    assert words not in text.splitlines()  # too long for one line of the page


def test_each_figure_is_put_on_a_page_of_its_own(tmp_path, design, pdf_reader):
    picture(tmp_path / "field.png")
    out = write_design_report(tmp_path / "report.pdf", design, {}, figures=["field.png"])
    pages, text = pdf_reader(out)
    assert pages == 2
    assert "field" in text  # the caption


def test_a_figure_is_found_beside_the_report_as_markdown_would_link_it(tmp_path, design, monkeypatch, pdf_reader):
    (tmp_path / "out").mkdir()
    picture(tmp_path / "out" / "field.png")
    monkeypatch.chdir(tmp_path)  # the figure is not in the working folder
    out = write_design_report(tmp_path / "out" / "report.pdf", design, {}, figures=["field.png"])
    assert pdf_reader(out)[0] == 2
    with pytest.raises(ValueError, match="figure .*missing.png.* not found"):
        write_design_report(tmp_path / "out" / "other.pdf", design, {}, figures=["missing.png"])
    assert not (tmp_path / "out" / "other.pdf").exists()


def test_the_pdf_says_what_the_markdown_says(tmp_path, design, pdf_reader):
    options = dict(materials=PLACEHOLDERS, raised=one_warning(), notes=("n1",))
    markdown = design_report(design, {"torque_Nm": 2.0, "loss_W": 3.5}, **options)
    out = write_design_report(tmp_path / "report.pdf", design, {"torque_Nm": 2.0, "loss_W": 3.5}, **options)
    pdf_words = set(pdf_reader(out)[1].split())
    for line in markdown.splitlines():
        if line.startswith("|---") or line.startswith("!["):
            continue
        for word in line.split():
            word = word.strip("*")
            if word in ("", "|", ">", "-", "#", "##"):
                continue
            assert word in pdf_words, (word, line)
