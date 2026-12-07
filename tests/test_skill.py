"""pyFLIC's own Skill, its plugin, and the Lookup ``pyflic skill``.

The Skill (``agent/pyflic-plugin/skills/pyflic/SKILL.md``) tells Claude how
to use pyFLIC's commands.  These tests hold the request's F4 acceptance:

* every command and option the Skill names is in pyFLIC's command line, and
  each option is in that command's own ``--help``, which must stand without
  the Skill (``tests/test_help_refs.py`` does the same for the help topics);
* ``pyflic skill`` gives exactly the text of SKILL.md, and the manifest
  publishes it;
* the plugin is laid out as Claude Code loads one, and the Skill names no
  other Lab App.

Qt-free and quick: nothing here reads a recording.
"""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import tomllib
from pathlib import Path

import pytest

import pyflic.__main__ as cli
from pyflic.base import jobs, lookups

_REPO = Path(__file__).resolve().parent.parent
_PLUGIN = _REPO / "agent" / "pyflic-plugin"
_SKILL = _PLUGIN / "skills" / "pyflic" / "SKILL.md"

_CODE_SPAN = re.compile(r"`([^`\n]+)`")
_OPTION = re.compile(r"--[a-z][a-z-]*")


def _skill_text() -> str:
    return _SKILL.read_bytes().decode("utf-8")


def _code_pieces(text: str) -> list[str]:
    """Every code span, and every line of every fenced block, in *text*."""
    pieces: list[str] = []
    in_block = False
    for line in text.splitlines():
        if line.strip().startswith("```"):
            in_block = not in_block
            continue
        if in_block:
            pieces.append(line.strip())
        else:
            pieces.extend(span.strip() for span in _CODE_SPAN.findall(line))
    return pieces


def _scripts() -> set[str]:
    project = tomllib.loads((_REPO / "pyproject.toml").read_text(encoding="utf-8"))
    return set(project["project"]["scripts"])


def _usage_in_main_help(command: str) -> str:
    """The lines ``pyflic --help`` gives *command*: its usage line and those
    that follow it, up to the next command."""
    lines = (cli.__doc__ or "").splitlines()
    taken: list[str] = []
    for line in lines:
        if line.startswith(f"    pyflic {command} ") or line == f"    pyflic {command}":
            taken.append(line)
        elif taken and line.startswith("    pyflic"):
            break
        elif taken:
            taken.append(line)
    return "\n".join(taken)


def _help_of(command: str) -> str:
    """What ``pyflic <command> --help`` prints, or for a window, what
    ``pyflic --help`` says of it."""
    if command in jobs.HELP:
        return jobs.HELP[command]
    if command in lookups.HELP:
        return lookups.HELP[command]
    return _usage_in_main_help(command)


def _parsed_options(command: str) -> set[str]:
    """The options *command*'s own parser takes."""
    if command in jobs._OPTIONS:
        values, flags = jobs._OPTIONS[command]
        return {*values, *flags, "--person", "--help"}
    if command in lookups._SHAPE:
        return {*lookups._SHAPE[command][2], "--person", "--help"}
    ## Windows, version and the older commands parse their own lines; what
    ## they take is what pyflic --help says they take.
    return set(_OPTION.findall(_usage_in_main_help(command)))


def _named_commands() -> list[tuple[str, str, list[str]]]:
    """Each command the Skill names: (the code it was named in, the command,
    the options named with it).  A command is named as ``pyflic <command>``,
    as ``pyflic-<tool>``, or bare at the start of a code span
    (``describe set``, ``run-qc``)."""
    named = []
    for piece in _code_pieces(_skill_text()):
        words = piece.split()
        if not words:
            continue
        if words[0].startswith("pyflic-"):
            named.append((piece, words[0], []))
            continue
        if words[0] == "pyflic":
            words = words[1:]
            if not words or words[0].startswith("<"):
                continue                      # `pyflic` or `pyflic <command>`
        elif words[0] not in cli._COMMANDS:
            continue
        command, rest = words[0], words[1:]
        if command in ("describe", "project") and rest and rest[0][0].isalpha():
            command, rest = f"{command} {rest[0]}", rest[1:]
        options = [_OPTION.match(word).group(0) for word in rest if _OPTION.match(word)]
        named.append((piece, command, options))
    return named


# --------------------------------------------------------------------------- the commands


def test_the_skill_names_commands():
    named = {command for _, command, _ in _named_commands()}
    assert {"inspect", "describe show", "describe set", "run-qc", "project init",
            "project create", "pyflic-types"} <= named, named


def test_every_command_the_skill_names_is_pyflics():
    problems = []
    for piece, command, _ in _named_commands():
        if command.startswith("pyflic-"):
            if command not in _scripts():
                problems.append(f"{piece!r}: {command} is not one of pyFLIC's commands")
        elif " " in command:
            if command not in jobs.HELP and command not in lookups.HELP:
                problems.append(f"{piece!r}: pyflic {command} is not a command")
        elif command not in cli._COMMANDS:
            problems.append(f"{piece!r}: pyflic {command} is not a command")
    assert not problems, "\n".join(problems)


def test_every_option_the_skill_names_is_its_commands_and_in_its_help():
    problems = []
    seen = 0
    for piece, command, options in _named_commands():
        for option in options:
            seen += 1
            if option not in _parsed_options(command):
                problems.append(f"{piece!r}: pyflic {command} takes no {option}")
            elif option != "--help" and option not in _help_of(command):
                problems.append(f"{piece!r}: pyflic {command} --help does not say {option}")
    assert not problems, "\n".join(problems)
    assert seen >= 8, "found few options in the Skill: has the pattern drifted?"


def test_every_lookup_and_job_the_skill_names_answers_its_help(capsys, monkeypatch):
    """Through pyFLIC's own command line, as Claude runs it."""
    commands = sorted({command for _, command, _ in _named_commands()
                       if command in jobs.HELP or command in lookups.HELP})
    assert len(commands) >= 10, commands
    for command in commands:
        if command == "lint":
            continue                          # pyflic lint --help is the linter's own
        monkeypatch.setattr(sys, "argv", ["pyflic", *command.split(), "--help"])
        with pytest.raises(SystemExit) as stop:
            cli.main()
        assert stop.value.code == 0, command
        assert capsys.readouterr().out.startswith(f"usage: pyflic {command}"), command


def test_every_option_named_on_its_own_belongs_to_a_command():
    every = set()
    for command in (*jobs._OPTIONS, *lookups._SHAPE):
        every |= _parsed_options(command)
    for command in cli._COMMANDS:
        every |= _parsed_options(command)
    alone = [piece for piece in _code_pieces(_skill_text()) if piece.startswith("--")]
    assert alone, "the Skill names no option on its own: has the pattern drifted?"
    problems = [f"{piece!r}: {option} is no command's option"
                for piece in alone for option in _OPTION.findall(piece)
                if option not in every]
    assert not problems, "\n".join(problems)


def test_the_skill_names_every_lookup_and_job_pyflic_publishes():
    manifest = tomllib.loads((_REPO / "labapp.toml").read_text(encoding="utf-8"))
    text = _skill_text()
    commands = [entry.get("ask") or entry.get("run")
                for kind in ("lookups", "jobs") for entry in manifest[kind].values()]
    missing = []
    for argv in commands:
        words = [word for word in argv[1:] if not word.startswith(("{", "--"))]
        if f"pyflic {' '.join(words)}" not in text:
            missing.append(" ".join(words))
    assert not missing, f"the Skill does not name: {missing}"


def test_no_command_help_leans_on_the_skill():
    """Each command's --help stands without the Skill: a client may load none."""
    for command, text in [*jobs.HELP.items(), *lookups.HELP.items()]:
        if command == "skill":
            continue
        assert "Skill" not in text and "SKILL.md" not in text, command


# --------------------------------------------------------------------------- the Lookup


def _run(*args: str, env=None) -> subprocess.CompletedProcess:
    return subprocess.run([sys.executable, "-m", "pyflic", *args], cwd=_REPO,
                          capture_output=True, timeout=60, env=env)


def test_the_lookup_gives_the_skill_exactly(capsys):
    assert lookups.main("skill", []) == 0
    answer = json.loads(capsys.readouterr().out)
    assert answer["app"] == "pyFLIC" and answer["lookup"] == "skill"
    assert answer["text"] == _skill_text()
    assert answer["path"] == str(_SKILL)
    assert answer["plugin"] == str(_PLUGIN)
    assert answer["name"] == "pyflic"
    assert answer["description"].startswith("Describe, check, analyse and report")
    guide = _REPO / "docs" / "ai-agent-interpretation-guide.md"
    assert answer["interpretation_guide"] == str(guide) and guide.is_file()


def test_the_command_line_gives_the_same_text_as_ascii_json_alone():
    env = {**os.environ, "LABHUB_PERSON": "ada"}
    done = _run("skill", env=env)
    assert done.returncode == 0, done.stderr.decode(errors="replace")
    assert done.stdout.isascii()
    answer = json.loads(done.stdout)
    assert answer["text"] == _skill_text()
    assert answer["person"] == "ada"
    assert all(os.path.isabs(answer[key]) for key in ("path", "plugin"))


def test_a_folder_or_an_unknown_option_is_a_usage_error():
    for args in (("skill", str(_REPO)), ("skill", "--json")):
        done = _run(*args)
        assert done.returncode == 2
        last = done.stderr.decode().strip().splitlines()[-1]
        assert last.startswith("pyflic skill ") and "pyflic skill --help" in last


def test_a_pyflic_without_its_skill_says_so(capsys, monkeypatch, tmp_path):
    monkeypatch.setattr(lookups, "SKILL_FILE", tmp_path / "SKILL.md")
    assert lookups.main("skill", []) == 1
    captured = capsys.readouterr()
    assert captured.out == ""
    last = captured.err.strip().splitlines()[-1]
    assert last.startswith("pyFLIC's Skill is not here") and "clone" in last


def test_the_lookup_loads_no_qt():
    env = {k: v for k, v in os.environ.items()
           if k not in ("DISPLAY", "WAYLAND_DISPLAY", "QT_QPA_PLATFORM")}
    script = (
        "import sys, io, contextlib\n"
        "from pyflic.base import lookups\n"
        "with contextlib.redirect_stdout(io.StringIO()):\n"
        "    code = lookups.main('skill', [])\n"
        "qt = sorted(m for m in sys.modules if m.split('.')[0] in ('PyQt6', 'qtawesome'))\n"
        "sys.stderr.write(f'RESULT {code} {qt}\\n')\n")
    done = subprocess.run([sys.executable, "-c", script], cwd=_REPO, env=env,
                          capture_output=True, timeout=60)
    last = done.stderr.decode(errors="replace").strip().splitlines()[-1]
    assert last == "RESULT 0 []", done.stderr.decode(errors="replace")


def test_its_help_stands_on_its_own(capsys):
    assert lookups.main("skill", ["--help"]) == 0
    text = capsys.readouterr().out
    assert text.startswith("usage: pyflic skill")
    for part in ("What it is for:", "What it needs:", "What it keeps to",
                 "It writes nothing", "--person", "LABHUB_PERSON", "text"):
        assert part in text, part


def test_the_manifest_publishes_the_skill_lookup():
    manifest = tomllib.loads((_REPO / "labapp.toml").read_text(encoding="utf-8"))
    skill = manifest["lookups"]["skill"]
    assert skill["ask"] == ["pyflic", "skill"]
    assert "Writes nothing" in skill["help"]
    assert "values" not in skill


# --------------------------------------------------------------------------- the plugin


def test_the_plugin_is_laid_out_as_claude_code_loads_one():
    manifest = json.loads((_PLUGIN / ".claude-plugin" / "plugin.json").read_text("utf-8"))
    assert manifest["name"] == "pyflic"
    assert manifest["description"] and manifest["author"]["name"]
    ## Only plugin.json goes in .claude-plugin/; everything else at the root.
    assert sorted(p.name for p in (_PLUGIN / ".claude-plugin").iterdir()) == ["plugin.json"]
    ## No tool server: the commands are the way in.
    assert not (_PLUGIN / ".mcp.json").exists() and "mcpServers" not in manifest
    assert [p.name for p in (_PLUGIN / "skills").iterdir()] == ["pyflic"]

    market = json.loads((_REPO / "agent" / ".claude-plugin" / "marketplace.json")
                        .read_text("utf-8"))
    assert market["owner"]["name"]
    [entry] = market["plugins"]
    assert entry["name"] == manifest["name"]
    assert (_REPO / "agent" / entry["source"]).resolve() == _PLUGIN.resolve()


def test_the_skill_head_is_what_claude_code_reads():
    text = _skill_text()
    ## Claude Code finds the head with /^---\s*\n([\s\S]*?)---\s*\n?/, so a
    ## checkout with Windows line ends (core.autocrlf) reads the same.
    assert re.match(r"---\r?\n", text)
    head = lookups._skill_head(text)
    assert head["name"] == _SKILL.parent.name == "pyflic"
    ## Claude Code cuts description and when_to_use at 1,536 characters.
    assert 0 < len(head["description"]) + len(head.get("when_to_use", "")) <= 1536
    assert len(text.splitlines()) < 500


@pytest.mark.parametrize("word", ["LabData", "labdata", "Lab Hub", "labhub", "LABHUB"])
def test_the_skill_names_no_other_lab_app(word):
    """The lab's own Skills, added on top of this one, speak of the others."""
    assert word.lower() not in _skill_text().lower()


def _paragraph(text: str, holding: str) -> str:
    """The paragraph (or list item) of *text* that holds *holding*, on one line."""
    for part in re.split(r"\n\s*\n|\n(?=\s*- )", text):
        if holding in part:
            return " ".join(part.split())
    raise AssertionError(f"the Skill does not say {holding!r}")


def test_what_the_skill_says_the_jobs_do_is_what_they_do():
    """Each a claim the Jobs' own help makes, which the Skill once said
    otherwise."""
    text = _skill_text()
    ## Only project create takes a name: project init refuses name:.
    design = _paragraph(text, "--design -")
    assert "states the name" not in design
    assert "only `project create`" in design and "name" in design
    ## Into a new folder, the old folder is removed when nothing is left in it.
    moves = _paragraph(text, "--new-folder NAME")
    assert "nothing is copied or deleted" not in moves
    assert "removed" in moves and "empty" in moves
    ## A member's report is written with its Project's design, as run-analysis
    ## writes it; the report is worked out again, not read off the analysis.
    report = _paragraph(text, "pyflic report <folder> --json")
    assert "Project" in report and "run-analysis" in report
