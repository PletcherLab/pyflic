"""``pyflic --help`` lists every subcommand and every installed entry point."""

from __future__ import annotations

import sys
import tomllib
from pathlib import Path

import pyflic.__main__ as cli

ROOT = Path(__file__).resolve().parents[1]


def _entry_points() -> list[str]:
    with open(ROOT / "pyproject.toml", "rb") as handle:
        return list(tomllib.load(handle)["project"]["scripts"])


def test_help_lists_every_entry_point_in_pyproject(capsys, monkeypatch):
    monkeypatch.setattr(sys, "argv", ["pyflic", "--help"])
    cli.main()
    printed = capsys.readouterr().out
    for name in _entry_points():
        assert f"    {name} " in printed, name
    assert "pyflic-types" in printed


def test_help_lists_every_subcommand(capsys, monkeypatch):
    monkeypatch.setattr(sys, "argv", ["pyflic", "-h"])
    cli.main()
    printed = capsys.readouterr().out
    for command in cli._COMMANDS:
        assert f"    pyflic {command}" in printed, command


def test_output_sent_to_a_file_on_windows_is_written_as_utf8(monkeypatch):
    """On Windows a stream sent to a file or a pipe takes cp1252, which has
    no "→": a progress line holding one stopped the run.  pyflic writes such a
    stream as UTF-8, as the Lab Hub reads the log it keeps of a window.  Its
    lines end as the system ends them: only the encoding is pyflic's."""
    import io
    import os

    raw_out, raw_err = io.BytesIO(), io.BytesIO()
    out = io.TextIOWrapper(raw_out, encoding="cp1252")
    err = io.TextIOWrapper(raw_err, encoding="cp1252", errors="backslashreplace")
    monkeypatch.setattr(sys, "stdout", out)
    monkeypatch.setattr(sys, "stderr", err)
    monkeypatch.setattr(sys, "argv", ["pyflic", "--help"])
    cli.main()
    print("  Done → qc", flush=True)
    print("µM — Łódź", file=sys.stderr, flush=True)
    assert raw_out.getvalue().endswith(f"  Done → qc{os.linesep}".encode("utf-8"))
    assert raw_err.getvalue() == f"µM — Łódź{os.linesep}".encode("utf-8")


def test_a_utf8_stream_is_left_as_it_is(monkeypatch):
    import io

    stream = io.TextIOWrapper(io.BytesIO(), encoding="utf-8", errors="strict")
    monkeypatch.setattr(sys, "stdout", stream)
    cli._utf8_output()
    assert (sys.stdout.encoding, sys.stdout.errors) == ("utf-8", "strict")


# ---------------------------------------------------------------------------
# pyflic batch (the Lab Hub's batch plan: pyFLIC's D3 and D19)
# ---------------------------------------------------------------------------

def _batch_exit(monkeypatch, *args) -> int:
    monkeypatch.setattr(sys, "argv", ["pyflic", "batch", *args])
    try:
        cli.main()
    except SystemExit as stop:
        return int(stop.code or 0)
    return 0


def _a_project(root: Path, **extra) -> Path:
    import yaml

    root.mkdir(parents=True)
    (root / "project.yaml").write_text(yaml.safe_dump(
        {"name": root.name, "design": {"global": {"chamber_layout": "two_well"}}, **extra}),
        encoding="utf-8")
    for name in ("rep1", "rep2"):
        (root / name / "data").mkdir(parents=True)
        (root / name / "data" / "DFM1_0.csv").write_text("Sample,Seconds\n", encoding="utf-8")
        (root / name / "flic_config.yaml").write_text(
            yaml.safe_dump({"dfms": [{"id": 1, "chambers": {1: "Ctrl"}}]}), encoding="utf-8")
    return root


def test_batch_help_answers_and_is_not_taken_for_a_folder(capsys, monkeypatch):
    for flag in ("--help", "-h"):
        assert _batch_exit(monkeypatch, flag) == 0
        out = capsys.readouterr()
        assert "pyflic batch <dir> [script]" in out.out
        assert "exit" in out.out.lower() and "no Project found" not in out.err


def test_batch_on_a_projects_own_folder_says_to_give_the_folder_that_holds_it(
        tmp_path, capsys, monkeypatch):
    project = _a_project(tmp_path / "ProjB")
    assert _batch_exit(monkeypatch, str(project)) == 1
    err = capsys.readouterr().err
    assert "is a Project" in err and str(tmp_path) in err
    assert "no Project found" not in err


def test_batch_exits_1_when_every_member_failed(tmp_path, capsys, monkeypatch):
    from pyflic.base.script_editor import project_runner

    def fail(_project, member, _recipe, _log):
        raise RuntimeError(f"{member} broke")

    monkeypatch.setattr(project_runner, "_run_experiment_script", fail)
    _a_project(tmp_path / "batch" / "ProjA",
               experiment_scripts=[{"name": "std", "steps": [{"action": "feeding_csv"}]}],
               scripts=[{"name": "batch", "steps": [
                   {"action": "run_in_experiments", "script": "std"}]}])
    assert _batch_exit(monkeypatch, str(tmp_path / "batch")) == 1
    assert "0/1 Project(s) succeeded" in capsys.readouterr().out
