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
    stream as UTF-8, as the Lab Hub reads the log it keeps of a window."""
    import io

    raw_out, raw_err = io.BytesIO(), io.BytesIO()
    out = io.TextIOWrapper(raw_out, encoding="cp1252")
    err = io.TextIOWrapper(raw_err, encoding="cp1252", errors="backslashreplace")
    monkeypatch.setattr(sys, "stdout", out)
    monkeypatch.setattr(sys, "stderr", err)
    monkeypatch.setattr(sys, "argv", ["pyflic", "--help"])
    cli.main()
    print("  Done → qc", flush=True)
    print("µM — Łódź", file=sys.stderr, flush=True)
    assert raw_out.getvalue().endswith("  Done → qc\n".encode("utf-8"))
    assert raw_err.getvalue() == "µM — Łódź\n".encode("utf-8")


def test_a_utf8_stream_is_left_as_it_is(monkeypatch):
    import io

    stream = io.TextIOWrapper(io.BytesIO(), encoding="utf-8", errors="strict")
    monkeypatch.setattr(sys, "stdout", stream)
    cli._utf8_output()
    assert (sys.stdout.encoding, sys.stdout.errors) == ("utf-8", "strict")
