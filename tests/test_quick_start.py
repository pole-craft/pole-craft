"""The quick start and the worked example run as written."""

import contextlib
import io
import re
import shlex
import shutil
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

from polecraft import cli

ROOT = Path(__file__).resolve().parents[1]
DOCS = ROOT / "docs"
PAGES = ("quick_start.md", "worked_example.md", "limitations.md")
REPOSITORY = "https://github.com/pole-craft/pole-craft/blob/main/"
NUMBER = re.compile(r"-?\d+(?:\.\d+)?")


def page(name: str) -> str:
    return (DOCS / name).read_text(encoding="utf-8")


def blocks(text: str, language: str) -> list[str]:
    return re.findall(rf"^```{language}\n(.*?)^```", text, flags=re.MULTILINE | re.DOTALL)


def commands() -> list[str]:
    return [line for block in blocks(page("quick_start.md"), "sh") for line in block.splitlines()]


def designs_named(text: str) -> list[str]:
    return sorted(set(re.findall(r"qdd_\w+?p\.yaml", text)))


def copy_designs(text: str, folder: Path) -> None:
    for name in designs_named(text):
        shutil.copy(ROOT / "designs" / name, folder / name)


def test_every_command_line_is_one_this_test_knows() -> None:
    lines = commands()
    assert all(line.startswith(("pip install ", "polecraft ")) for line in lines), lines
    used = {shlex.split(line, comments=True)[1] for line in lines if line.startswith("polecraft ")}
    assert used >= set(cli.COMMANDS)


def test_quick_start_commands_run_as_written(tmp_path, monkeypatch, capsys) -> None:
    pytest.importorskip("gmsh", exc_type=ImportError)
    text = page("quick_start.md")
    copy_designs(text, tmp_path)
    monkeypatch.chdir(tmp_path)
    ran = 0
    for line in commands():
        if not line.startswith("polecraft "):
            continue
        arguments = shlex.split(line, comments=True)[1:]
        try:
            status = cli.main(arguments)
        except SystemExit as stop:  # --version
            status = stop.code
        assert status == 0, f"{line}\n{capsys.readouterr().err}"
        ran += 1
    assert ran >= 5
    # Every file the page says is written.
    written = re.findall(r"`(\w+\.(?:png|md|gif|pdf))`", text)
    assert len(written) >= 4
    for name in written:
        assert (tmp_path / name).is_file(), name


def assert_same_output(shown: str, printed: str) -> None:
    """Same words and layout; numbers within 2 %, as meshes differ a little between systems."""
    shown_lines = [line.rstrip() for line in shown.strip("\n").splitlines()]
    printed_lines = [line.rstrip() for line in printed.strip("\n").splitlines()]
    assert len(shown_lines) == len(printed_lines), printed
    for wanted, got in zip(shown_lines, printed_lines):
        assert NUMBER.sub("#", " ".join(wanted.split())) == NUMBER.sub("#", " ".join(got.split()))
        for a, b in zip(NUMBER.findall(wanted), NUMBER.findall(got)):
            last_digit = 10.0 ** -len(a.partition(".")[2])
            assert float(b) == pytest.approx(float(a), rel=0.02, abs=last_digit), f"{wanted}\n{got}"


def test_worked_example_prints_what_the_page_shows(tmp_path, monkeypatch) -> None:
    pytest.importorskip("gmsh", exc_type=ImportError)
    text = page("worked_example.md")
    steps = re.findall(
        r"^```python\n(.*?)^```\n(?:\s*^```text\n(.*?)^```)?", text, flags=re.MULTILINE | re.DOTALL
    )
    assert len(steps) >= 5
    copy_designs(text, tmp_path)
    monkeypatch.chdir(tmp_path)
    names: dict = {"__name__": "worked_example"}
    for code, shown in steps:
        printed = io.StringIO()
        with contextlib.redirect_stdout(printed):
            exec(compile(code, "worked_example.md", "exec"), names)
        if shown:
            assert_same_output(shown, printed.getvalue())
        else:
            assert printed.getvalue() == ""


def test_example_script_prints_what_the_page_shows(tmp_path) -> None:
    pytest.importorskip("gmsh", exc_type=ImportError)
    shown = "".join(blocks(page("worked_example.md"), "text"))
    done = subprocess.run(
        [sys.executable, str(ROOT / "examples" / "qdd_motor_start_to_finish.py")],
        cwd=tmp_path, capture_output=True, text=True,
    )
    assert done.returncode == 0, done.stderr
    assert_same_output(shown, done.stdout)


def test_new_pages_are_linked_and_link_to_files_that_exist() -> None:
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    for name in PAGES:
        assert f"{REPOSITORY}docs/{name}" in readme
        for target in re.findall(r"\]\(([^)#]+)\)", page(name)):
            if not target.startswith("http"):
                assert (DOCS / target).is_file(), f"{name}: {target}"


def test_design_fields_the_pages_name_exist() -> None:
    design = yaml.safe_load((ROOT / "designs" / "qdd_outer_36s42p.yaml").read_text(encoding="utf-8"))
    named = 0
    for name in ("quick_start.md", "worked_example.md"):
        for path in re.findall(r"`((?:geometry|magnet|winding|axial|steel)(?:\.[a-z_]+)+)`", page(name)):
            block = design
            for key in path.split("."):
                assert key in block, f"{name}: {path}"
                block = block[key]
            named += 1
    assert named >= 2
