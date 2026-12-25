"""The benchmark suite against FEMM: every case within its tolerance, and the table in the docs."""

import re
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))  # the suite sits beside this file

from benchmark_suite import CASES, LIBRARY, PLACEHOLDER, PERMEABILITY, REMANENCE, ROOT, machine, stored  # noqa: E402
from polecraft.core.materials import load_material  # noqa: E402
from polecraft.design import design_to_dict, load_design  # noqa: E402

CHECKED = [case for case in CASES if case.tolerance is not None]
REPORTED = [case for case in CASES if case.tolerance is None]


@pytest.fixture(scope="module")
def needs_gmsh() -> None:
    pytest.importorskip("gmsh", reason="meshing needs the optional Gmsh package")


# The stored FEMM results are for the model as it is now


def test_femm_was_run_on_the_designs_as_they_are_now() -> None:
    for name, values in stored("benchmarks")["designs"].items():
        assert values == design_to_dict(load_design(ROOT / "designs" / f"{name}.yaml")), name


def test_femm_was_given_the_steel_tables_and_magnet_the_suite_uses() -> None:
    data = stored("benchmarks")
    assert set(data["steels"]) == {PLACEHOLDER, LIBRARY}
    for name, table in data["steels"].items():
        # With the points beyond the table that the solver's law gives (see BHCurve.table_with_tail).
        expected = np.column_stack(load_material(name).table_with_tail())
        assert np.array(table).shape == expected.shape and np.allclose(table, expected, rtol=1e-12, atol=0.0), name
    assert data["magnet"] == {"remanence": REMANENCE, "relative_permeability": PERMEABILITY}


def test_femm_was_given_the_currents_the_machine_asks_for() -> None:
    for name, run in stored("benchmarks")["runs"].items():
        for case in run["cases"]:
            wanted = machine(run["design"]).excitation(case["angle"], case["current"], case["advance"])
            assert case["phase_currents"] == pytest.approx(wanted, abs=1e-9), (name, case["label"])


# Every case


def test_the_cases_have_names_of_their_own_and_reasons_when_not_checked() -> None:
    assert len({case.key for case in CASES}) == len(CASES)
    assert all(case.note for case in REPORTED)


@pytest.mark.parametrize("case", CHECKED, ids=[case.key for case in CHECKED])
def test_each_case_is_within_its_tolerance(needs_gmsh: None, case) -> None:
    found = case.compute()
    assert found["gap"] <= case.tolerance, f"{case.key}: gap {found['gap']:.3%} against {case.tolerance:.1%}"


@pytest.mark.parametrize("case", REPORTED, ids=[case.key for case in REPORTED])
def test_reported_cases_are_worked_out(needs_gmsh: None, case) -> None:
    assert np.isfinite(case.compute()["gap"])


# The table in the docs


def tolerance_text(tolerance: float | None) -> str:
    return "reported only" if tolerance is None else f"{100 * tolerance:g} %"


def test_the_accuracy_page_lists_every_case_with_its_tolerance(repo_root: Path) -> None:
    rows = {}
    for line in (repo_root / "docs" / "accuracy.md").read_text(encoding="utf-8").splitlines():
        found = re.match(r"\| `([a-z0-9_A]+)` \|(.*)\|$", line)
        if found:
            cells = [cell.strip() for cell in found.group(2).split("|")]
            rows[found.group(1)] = cells
    assert list(rows) == [case.key for case in CASES]
    for case in CASES:
        assert rows[case.key][-1] == tolerance_text(case.tolerance), case.key
