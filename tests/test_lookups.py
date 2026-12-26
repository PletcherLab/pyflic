"""The Lookups ``inspect``, ``lint --json`` and ``experiment-types``.

A Lookup prints one JSON answer and writes nothing (``pyflic.base.lookups``).
These tests hold the request's F1 acceptance: a right answer on every kind of
folder, one with a hostile name among them; nothing written, no
``.pyflic_cache`` made; the same answer on a read-only folder; stdout only
JSON with absolute paths; a sentence last on stderr on failure; an answer in
seconds; and no Qt and no display.

Qt-free.  Every recording is a few bytes, made in pytest's temporary folder.
The one check on the repository's ``test_experiment_small`` copies its config
and the first lines of its DFM files, and is skipped where it is absent.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import stat
import subprocess
import sys
import time
import tomllib
from pathlib import Path

import pytest
import yaml
from labkit.testing import chmod_refuses

from pyflic.base import lookups
from pyflic.base.experiment_types import library
from pyflic.base.experiment_types.definition import TypeDefinition

_REPO = Path(__file__).resolve().parent.parent
_COMMANDS = ("inspect", "lint", "experiment-types")

CONFIG = {"dfms": [{"id": 1, "chambers": {1: "Ctrl", 2: "Exp"}},
                   {"id": 2, "chambers": {1: "Ctrl", 2: "Exp"}}]}
DFM_TEXT = "Date,Time,MSec,Sample,W1\n1/1/2026,10:00:00,0,1,0\n"

#: A folder name and a file name that break careless quoting: a leading dash,
#: quotes, a shell variable, a semicolon, a line break and a letter outside ASCII.
#: Windows allows neither a double quote nor a line break in a name: there they are
#: what breaks careless quoting in its own shells, ``%``, ``&`` and ``^``.
if os.name == "nt":
    HOSTILE_FOLDER = "-rec 'x' $HOME; %PATH% & ^ ü"
    HOSTILE_FILE = "notes $(id); %x% & ^.txt"
else:
    HOSTILE_FOLDER = "-rec \"q\" 'x' $HOME; ü\nnext"
    HOSTILE_FILE = "notes $(id); \"x\"\n.txt"


# --------------------------------------------------------------------------- folders


def _write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8", newline="")   # the same size on every system


def _recording(folder: Path, *, filed: bool, config: bool, ids=(1, 2)) -> Path:
    where = folder / "data" if filed else folder
    for dfm in ids:
        _write(where / f"DFM{dfm}_0.csv", DFM_TEXT)
    _write(where / "Program.txt", "program\n")
    if config:
        _write(folder / "flic_config.yaml", yaml.safe_dump(CONFIG))
    folder.mkdir(parents=True, exist_ok=True)
    return folder


def _project(folder: Path, elsewhere: Path) -> Path:
    """A Project with a member of its own and a member named from *elsewhere*
    (a ``flic_member.yaml``, pyFLIC's ADR-0031)."""
    _write(folder / "project.yaml", yaml.safe_dump({"name": folder.name}))
    _recording(folder / "own", filed=True, config=True)
    _recording(elsewhere, filed=True, config=True, ids=(3,))
    _write(folder / "named" / "flic_member.yaml",
           yaml.safe_dump({"config": str(elsewhere / "flic_config.yaml")}))
    return folder


def _kinds(root: Path) -> dict[str, tuple[Path, dict]]:
    """Every kind of folder, with what ``inspect`` must say of it."""
    project = _project(root / "Project", root / "run-elsewhere")
    batch = root / "Batch"
    _project(batch / "Sept" / "P1", root / "run-elsewhere-2")
    none = root / "nothing"
    _write(none / "notes.txt", "notes\n")
    return {
        "loose recording": (_recording(root / "loose", filed=False, config=False), {
            "kind": "recording", "where": "loose", "status": "unfiled recording",
            "dfms": [1, 2], "offered": True}),
        "loose with config": (_recording(root / "loose-config", filed=False, config=True), {
            "kind": "experiment", "where": "loose", "status": "unfiled recording",
            "dfms": [1, 2], "offered": True}),
        "recording with data": (_recording(root / "data-only", filed=True, config=False), {
            "kind": "recording", "where": "data", "status": "no config",
            "dfms": [1, 2], "offered": False}),
        "experiment": (_recording(root / "filed", filed=True, config=True), {
            "kind": "experiment", "where": "data", "status": "ok",
            "dfms": [1, 2], "offered": False}),
        "project": (project, {
            "kind": "project", "where": "none", "status": None, "dfms": [],
            "offered": False}),
        "member": (project / "own", {
            "kind": "member", "where": "data", "status": "ok", "dfms": [1, 2],
            "offered": False}),
        "member named from elsewhere": (project / "named", {
            "kind": "member", "where": "named", "status": "ok", "dfms": [3],
            "offered": False}),
        "batch": (batch, {
            "kind": "batch", "where": "none", "status": None, "dfms": [],
            "offered": False}),
        "none": (none, {
            "kind": "none", "where": "none", "status": None, "dfms": [],
            "offered": False}),
    }


def _ask(capsys, command: str, *args: str) -> dict:
    """Run a Lookup in this process; return its answer."""
    argv = list(args) + (["--json"] if command == "lint" else [])
    code = lookups.main(command, argv)
    out, err = capsys.readouterr()
    assert code == 0, err
    return json.loads(out)


def _run(*args: str, env: dict | None = None, timeout: float = 60):
    """``python -m pyflic …`` as a client runs it, from the repository."""
    return subprocess.run([sys.executable, "-m", "pyflic", *args], cwd=_REPO,
                          capture_output=True, timeout=timeout,
                          env=env if env is not None else dict(os.environ))


def _snapshot(root: Path) -> dict:
    """Every file and folder under *root*, with its kind, size, time and mode."""
    found = {}
    for dirpath, dirnames, filenames in os.walk(root):
        for name in dirnames + filenames:
            path = os.path.join(dirpath, name)
            info = os.lstat(path)
            found[os.path.relpath(path, root)] = (
                stat.S_IFMT(info.st_mode), info.st_size, info.st_mtime_ns,
                stat.S_IMODE(info.st_mode))
    return found


def _set_read_only(root: Path, read_only: bool) -> None:
    for dirpath, dirnames, filenames in os.walk(root, topdown=not read_only):
        for name in filenames:
            path = os.path.join(dirpath, name)
            if not os.path.islink(path):
                os.chmod(path, 0o444 if read_only else 0o644)
        os.chmod(dirpath, 0o555 if read_only else 0o755)
    os.chmod(root, 0o555 if read_only else 0o755)


def _all_paths(answer) -> list[str]:
    """Every value the answer gives as a path."""
    keys = {"folder", "path", "file", "target", "member_file", "points_to"}
    found: list[str] = []

    def walk(node):
        if isinstance(node, dict):
            for key, value in node.items():
                if key in keys and isinstance(value, str):
                    found.append(value)
                walk(value)
        elif isinstance(node, list):
            for value in node:
                walk(value)

    walk(answer)
    return found


root_only = pytest.mark.skipif(hasattr(os, "geteuid") and os.geteuid() == 0,
                               reason="root may write a read-only folder")


# --------------------------------------------------------------------------- inspect


@pytest.mark.parametrize("which", [
    "loose recording", "loose with config", "recording with data", "experiment",
    "project", "member", "member named from elsewhere", "batch", "none"])
def test_inspect_tells_every_kind_of_folder(tmp_path, capsys, which):
    folder, want = _kinds(tmp_path)[which]
    answer = _ask(capsys, "inspect", str(folder))
    assert answer["folder"] == str(folder)
    assert answer["kind"] == want["kind"], answer["says"]
    assert answer["recording"]["where"] == want["where"]
    assert answer["recording"]["dfms"] == want["dfms"]
    assert answer["status"] == want["status"]
    assert answer["move_into_data"]["offered"] is want["offered"]
    assert answer["says"].endswith(".")
    if not want["offered"] and want["kind"] in ("recording", "experiment", "member"):
        assert answer["move_into_data"]["reason"]


def test_inspect_lists_files_with_sizes_and_dates(tmp_path, capsys):
    folder = _recording(tmp_path / "loose", filed=False, config=False)
    answer = _ask(capsys, "inspect", str(folder))
    files = {f["name"]: f for f in answer["files"]}
    assert set(files) == {"DFM1_0.csv", "DFM2_0.csv", "Program.txt"}
    assert files["DFM1_0.csv"]["size"] == len(DFM_TEXT.encode())
    assert files["DFM1_0.csv"]["type"] == "file"
    assert re.match(r"\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d[+-]\d\d:\d\d$",
                    files["DFM1_0.csv"]["modified"])
    assert answer["recording"]["loose_files"] == ["DFM1_0.csv", "DFM2_0.csv", "Program.txt"]
    assert answer["config"] == {"path": str(folder / "flic_config.yaml"), "exists": False,
                                "member_file": None, "named": None, "problem": None}


def test_inspect_of_a_project_lists_its_members(tmp_path, capsys):
    folder, _ = _kinds(tmp_path)["project"]
    answer = _ask(capsys, "inspect", str(folder))
    members = {m["name"]: m for m in answer["project"]["members"]}
    assert set(members) == {"own", "named"}
    assert members["own"]["usable"] and members["named"]["usable"]
    assert members["named"]["dfms"] == [3]
    assert answer["project"]["file"] == str(folder / "project.yaml")
    assert answer["says"].startswith("A Project: it has a project.yaml and 2 member(s)")


def test_inspect_of_a_member_named_from_elsewhere_says_where(tmp_path, capsys):
    folder, _ = _kinds(tmp_path)["member named from elsewhere"]
    elsewhere = tmp_path / "run-elsewhere"
    answer = _ask(capsys, "inspect", str(folder))
    assert answer["config"]["path"] == str(elsewhere / "flic_config.yaml")
    assert answer["config"]["member_file"] == str(folder / "flic_member.yaml")
    assert answer["config"]["named"] == str(elsewhere / "flic_config.yaml")
    assert answer["recording"]["folder"] == str(elsewhere / "data")
    assert answer["project"]["folder"] == str(tmp_path / "Project")
    assert "flic_member.yaml names its recording's config" in answer["says"]


def test_inspect_of_a_batch_lists_its_projects(tmp_path, capsys):
    folder, _ = _kinds(tmp_path)["batch"]
    answer = _ask(capsys, "inspect", str(folder))
    assert answer["batch"]["projects"] == [{
        "key": "Sept/P1", "folder": str(folder / "Sept" / "P1"),
        "members": 2, "usable": 2, "blocked": 0}]
    assert answer["batch"]["truncated"] is False


def test_the_move_is_not_offered_for_a_shortcut_recording_file(needs_symlinks, tmp_path,
                                                               capsys):
    """As the windows refuse it (``recording_folder.plan``), and before asking
    whether the folder can be written."""
    folder = _recording(tmp_path / "loose", filed=False, config=False)
    os.symlink(tmp_path / "loose" / "DFM1_0.csv", folder / "DFM3_0.csv")
    answer = _ask(capsys, "inspect", str(folder))
    assert answer["move_into_data"] == {
        "offered": False,
        "reason": "DFM3_0.csv is a shortcut (symlink) to a file somewhere else.  "
                  "Move this recording's files yourself"}
    shortcut = next(f for f in answer["files"] if f["name"] == "DFM3_0.csv")
    assert shortcut["type"] == "shortcut"
    assert shortcut["points_to"] == str(folder / "DFM1_0.csv")


# --------------------------------------------------------------------------- lint --json


def _lint_text(monkeypatch, capsys, target: Path) -> tuple[int, str]:
    from pyflic.base.yaml_lint import main_cli

    monkeypatch.setattr(sys, "argv", ["pyflic-lint", str(target)])
    with pytest.raises(SystemExit) as stop:
        main_cli()
    return stop.value.code, capsys.readouterr().out


def _text_from(answer: dict) -> str:
    """What ``pyflic lint`` prints, rebuilt from ``--json``'s answer."""
    lines = [issue["text"] for config in answer["configs"] for issue in config["issues"]]
    lines += [f"note: {note}" for note in answer["notes"]]
    if answer["migration"]:
        lines.append("\n--- migration (ADR-0005..0008) ---")
        lines += [issue["text"] for issue in answer["migration"]]
    lines.append(f"\n{answer['errors']} error(s), {answer['warnings']} warning(s)")
    return "\n".join(lines) + "\n"


@pytest.mark.parametrize("which", ["loose with config", "experiment", "project",
                                   "batch", "none", "broken", "a file"])
def test_lint_json_says_what_the_text_says(tmp_path, monkeypatch, capsys, which):
    if which == "broken":
        target = _recording(tmp_path / "broken", filed=True, config=False)
        _write(target / "flic_config.yaml", "global:\n  params:\n    nonsense: 1\nextra: 1\n")
        _write(target / "old_config.yaml", "dfms: []\n")
    elif which == "a file":
        target = _recording(tmp_path / "filed", filed=True, config=True) / "flic_config.yaml"
    else:
        target = _kinds(tmp_path)[which][0]
    code, text = _lint_text(monkeypatch, capsys, target)
    answer = _ask(capsys, "lint", str(target))
    assert _text_from(answer) == text
    assert answer["ok"] is (code == 0)
    assert answer["kind"] == ("file" if which == "a file" else "folder")
    if which == "broken":
        assert answer["errors"] >= 2 and code == 1
        assert any(i["key"] == "extra" for c in answer["configs"] for i in c["issues"])
        assert any(m["fix"] for m in answer["migration"])


def test_lint_json_exits_0_with_errors_and_the_text_still_exits_1(tmp_path):
    target = tmp_path / "broken"
    _write(target / "flic_config.yaml", "extra: 1\n")
    done = _run("lint", str(target), "--json")
    assert done.returncode == 0, done.stderr
    assert json.loads(done.stdout)["errors"] >= 1
    assert _run("lint", str(target)).returncode == 1


def test_lint_json_on_a_list_global_finishes_the_migration_checks(tmp_path, capsys):
    """A ``global:`` that is a list once stopped the migration checks
    (``migration_lint.check_config``).  Now they read what they can: the
    linter's error is said once, and the checks finish."""
    target = tmp_path / "broken"
    _write(target / "flic_config.yaml", "global: [not, a, mapping]\n")
    (target / "old_results").mkdir()
    answer = _ask(capsys, "lint", str(target))
    messages = [i["message"] for c in answer["configs"] for i in c["issues"]]
    assert "global: must be a mapping" in messages
    migration = [m["message"] for m in answer["migration"]]
    assert not [m for m in migration if "stopped" in m]
    assert any(m.startswith("old_results/ is an orphaned output directory") for m in migration)
    assert answer["ok"] is False
    assert _run("lint", str(target)).returncode == 1       # the text finishes too


def test_lint_json_answers_where_the_migration_checks_stop(tmp_path, capsys, monkeypatch):
    """Should a migration check stop on a fault, the answer keeps the
    linter's findings and says the checks stopped."""
    from pyflic.base import migration_lint

    def stops(_root):
        raise AttributeError("'list' object has no attribute 'get'")

    monkeypatch.setattr(migration_lint, "check_tree", stops)
    target = tmp_path / "broken"
    _write(target / "flic_config.yaml", "global: [not, a, mapping]\n")
    answer = _ask(capsys, "lint", str(target))
    messages = [i["message"] for c in answer["configs"] for i in c["issues"]]
    assert "global: must be a mapping" in messages
    assert answer["migration"][-1]["message"].startswith(
        "the migration checks stopped on a fault in pyFLIC (AttributeError")
    assert answer["migration"][-1]["path"] == str(target)
    assert answer["ok"] is False


# --------------------------------------------------------------------------- experiment-types


def test_experiment_types_lists_the_shipped_types_and_the_layouts(capsys):
    answer = _ask(capsys, "experiment-types")
    assert answer["folder"] is None
    assert answer["chamber_layouts"] == [
        {"name": "single_well", "wells_per_chamber": 1, "chambers_per_dfm": 12},
        {"name": "two_well", "wells_per_chamber": 2, "chambers_per_dfm": 6}]
    types = {t["name"]: t for t in answer["experiment_types"]}
    assert list(types)[0] == "Custom" and types["Custom"]["custom"]
    assert {"Hedonic", "ProgressiveRatio"} <= set(types)
    hedonic = types["Hedonic"]
    assert hedonic["from"] == "shipped" and hedonic["chamber_layout"] == "two_well"
    assert hedonic["required_wells"] == ["A", "B"]
    assert [m["id"] for m in hedonic["modules"]] == ["hedonic"]
    assert all(m["title"] for t in types.values() for m in t["modules"])
    assert types["Custom"]["layout_free"] is True
    assert answer["copy"] == {"path": None, "exists": False, "problem": None, "drift": None}


def test_experiment_types_lists_the_library_and_the_copy_beside_a_folder(tmp_path, capsys):
    library.save_to_library(TypeDefinition(name="LabType", description="the library's"))
    folder = _recording(tmp_path / "filed", filed=True, config=True)
    library.write_copy(TypeDefinition(name="LabType", description="an older copy"), folder)

    bare = {t["name"]: t for t in _ask(capsys, "experiment-types")["experiment_types"]}
    assert bare["LabType"]["from"] == "library"
    assert bare["LabType"]["description"] == "the library's"

    answer = _ask(capsys, "experiment-types", str(folder))
    here = {t["name"]: t for t in answer["experiment_types"]}
    assert here["LabType"]["from"] == "copy"
    assert here["LabType"]["description"] == "an older copy"
    assert here["LabType"]["file"] == str(folder / "experiment_type.yaml")
    assert [t["name"] for t in answer["experiment_types"]].count("LabType") == 1
    assert answer["copy"]["exists"] and answer["copy"]["drift"]
    assert answer["library"]["exists"] and answer["library"]["problems"] == []


# --------------------------------------------------------------------------- writes nothing


@pytest.mark.parametrize("command", _COMMANDS)
def test_no_lookup_writes_anything(tmp_path, capsys, command):
    kinds = _kinds(tmp_path)
    before = _snapshot(tmp_path)
    for folder, _ in kinds.values():
        _ask(capsys, command, str(folder))
    after = _snapshot(tmp_path)
    assert after == before
    assert not any(".pyflic_cache" in name for name in after)


@root_only
@pytest.mark.parametrize("command", _COMMANDS)
def test_a_read_only_folder_gets_the_same_answer(tmp_path, capsys, command):
    kinds = _kinds(tmp_path)
    writable = {which: _ask(capsys, command, str(folder))
                for which, (folder, _) in kinds.items()}
    _set_read_only(tmp_path, True)
    try:
        read_only = {which: _ask(capsys, command, str(folder))
                     for which, (folder, _) in kinds.items()}
    finally:
        _set_read_only(tmp_path, False)
    for which in kinds:
        a, b = writable[which], read_only[which]
        ## Windows keeps no mode on a folder, only that a file is read-only: there
        ## the folder can be changed still, and the two answers are the same.
        if command == "inspect" and chmod_refuses():
            assert a.pop("writable") is True and b.pop("writable") is False
            assert a.pop("writable_reason") is None
            assert b.pop("writable_reason") == f"pyFLIC cannot change {kinds[which][0]}"
        assert a == b, which


# --------------------------------------------------------------------------- as a client runs them


def test_hostile_names_are_answered_and_quoted_safely(tmp_path):
    folder = _recording(tmp_path / HOSTILE_FOLDER, filed=False, config=True)
    _write(folder / HOSTILE_FILE, "x\n")
    before = _snapshot(tmp_path)
    for command in _COMMANDS:
        args = [command, str(folder)] + (["--json"] if command == "lint" else [])
        done = _run(*args)
        assert done.returncode == 0, done.stderr.decode(errors="replace")
        assert done.stdout.isascii()
        answer = json.loads(done.stdout)
        assert answer["lookup"] == command
        if command == "inspect":
            assert answer["folder"] == str(folder)
            assert answer["name"] == HOSTILE_FOLDER
            assert HOSTILE_FILE in [f["name"] for f in answer["files"]]
            assert answer["kind"] == "experiment"
        elif command == "lint":
            assert answer["target"] == str(folder)
            assert [c["file"] for c in answer["configs"]] == [str(folder / "flic_config.yaml")]
        else:
            assert answer["folder"] == str(folder)
    assert _snapshot(tmp_path) == before


def test_stdout_is_json_alone_with_absolute_paths_and_quick(tmp_path):
    kinds = _kinds(tmp_path)
    for which in ("loose recording", "project", "member named from elsewhere", "batch"):
        folder = kinds[which][0]
        for command in _COMMANDS:
            args = [command, str(folder)] + (["--json"] if command == "lint" else [])
            started = time.monotonic()
            done = _run(*args)
            took = time.monotonic() - started
            assert done.returncode == 0, done.stderr.decode(errors="replace")
            assert took < 10, f"{command} on {which} took {took:.1f} s"
            answer = json.loads(done.stdout)          # all of stdout, and only JSON
            paths = _all_paths(answer)
            assert paths, (command, which)
            assert all(os.path.isabs(p) for p in paths), (command, which, paths)


def _last_line(done) -> str:
    return done.stderr.decode("utf-8", errors="replace").strip().splitlines()[-1]


@pytest.mark.parametrize("args, code, starts", [
    (["inspect", "{missing}"], 1, "There is no folder at "),
    (["inspect", "{file}"], 1, ""),
    (["inspect"], 2, "pyflic inspect takes one folder"),
    (["inspect", "--colour", "{folder}"], 2, "pyflic inspect has no option --colour"),
    (["inspect", "{folder}", "{folder}"], 2, "pyflic inspect takes one folder"),
    (["lint", "{missing}", "--json"], 1, "There is nothing at "),
    (["experiment-types", "{missing}"], 1, "There is no folder at "),
    (["experiment-types", "{file}"], 1, ""),
])
def test_a_failure_ends_with_a_sentence(tmp_path, args, code, starts):
    folder = _recording(tmp_path / "rec", filed=False, config=False)
    names = {"{missing}": str(tmp_path / "no\nsuch"), "{file}": str(folder / "DFM1_0.csv"),
             "{folder}": str(folder)}
    done = _run(*[names.get(a, a) for a in args])
    assert done.returncode == code
    assert done.stdout == b""
    last = _last_line(done)
    assert last.startswith(starts) and last.endswith("."), last
    if "{missing}" in args:
        assert "no\\nsuch" in last          # the name's line break stays in the sentence


@root_only
def test_a_folder_that_cannot_be_listed_is_a_failure(needs_chmod, tmp_path):
    folder = tmp_path / "locked"
    folder.mkdir()
    folder.chmod(0)
    try:
        done = _run("inspect", str(folder))
    finally:
        folder.chmod(0o755)
    assert done.returncode == 1
    assert _last_line(done).startswith(f"pyFLIC cannot list the folder {folder}")


@root_only
def test_a_member_whose_recordings_data_cannot_be_listed_is_still_answered(needs_chmod, tmp_path,
                                                                           capsys):
    """The member's own folder can be read; the recording's data it names
    cannot.  That is said in recording.problem, as inspect says it of the
    recording's own folder, and the answer stands."""
    folder, _ = _kinds(tmp_path)["member named from elsewhere"]
    data = tmp_path / "run-elsewhere" / "data"
    data.chmod(0)
    try:
        answer = _ask(capsys, "inspect", str(folder))
        done = _run("inspect", str(folder))
    finally:
        data.chmod(0o755)
    assert answer["kind"] == "member" and done.returncode == 0
    recording = answer["recording"]
    assert recording["where"] == "named" and recording["folder"] == str(data)
    assert recording["files"] == [] and recording["dfms"] == []
    assert recording["problem"].startswith(f"pyFLIC cannot list the folder {data}")


def test_no_lookup_loads_qt_or_needs_a_display(tmp_path):
    folder = _recording(tmp_path / "filed", filed=True, config=True)
    env = {k: v for k, v in os.environ.items()
           if k not in ("DISPLAY", "WAYLAND_DISPLAY", "QT_QPA_PLATFORM")}
    script = (
        "import sys\n"
        "from pyflic.__main__ import main\n"
        "codes = []\n"
        f"for argv in ({['inspect', str(folder)]!r}, {['lint', str(folder), '--json']!r},\n"
        f"             {['experiment-types', str(folder)]!r}):\n"
        "    sys.argv = ['pyflic', *argv]\n"
        "    try:\n"
        "        main()\n"
        "    except SystemExit as stop:\n"
        "        codes.append(stop.code)\n"
        "qt = sorted(m for m in sys.modules if m.split('.')[0] in ('PyQt6', 'qtawesome'))\n"
        "sys.stderr.write(f'RESULT {codes} {qt}\\n')\n")
    done = subprocess.run([sys.executable, "-c", script], cwd=_REPO, env=env,
                          capture_output=True, timeout=120)
    assert _last_line(done) == "RESULT [0, 0, 0] []", done.stderr.decode(errors="replace")


# --------------------------------------------------------------------------- person, help, manifest


def test_the_person_is_taken_as_the_windows_take_it(tmp_path, capsys, monkeypatch):
    folder = str(_recording(tmp_path / "rec", filed=True, config=True))
    monkeypatch.delenv("LABHUB_PERSON", raising=False)
    assert _ask(capsys, "inspect", folder)["person"] is None
    assert _ask(capsys, "inspect", folder, "--person", "ada")["person"] == "ada"
    monkeypatch.setenv("LABHUB_PERSON", "bo")
    assert _ask(capsys, "lint", folder)["person"] == "bo"
    assert _ask(capsys, "experiment-types", "--person=cy")["person"] == "cy"


@pytest.mark.parametrize("command", _COMMANDS)
def test_each_help_stands_on_its_own(capsys, monkeypatch, command):
    if command == "lint":
        from pyflic.base.yaml_lint import main_cli

        monkeypatch.setattr(sys, "argv", ["pyflic-lint", "--help"])
        with pytest.raises(SystemExit) as stop:
            main_cli()
        assert stop.value.code == 0
    else:
        assert lookups.main(command, ["--help"]) == 0
    text = capsys.readouterr().out
    assert text.startswith(f"usage: pyflic {command}")
    for part in ("What it is for:", "What it needs:", "What it keeps to",
                 "It writes nothing", "--person", "LABHUB_PERSON"):
        assert part in text, part


def test_the_manifest_publishes_the_lookups_with_only_a_folder():
    manifest = tomllib.loads((_REPO / "labapp.toml").read_text(encoding="utf-8"))
    assert manifest["format"] == 2
    lookups_ = manifest["lookups"]
    assert lookups_["inspect"]["ask"] == ["pyflic", "inspect", "{folder}"]
    assert lookups_["lint"]["ask"] == ["pyflic", "lint", "{folder}", "--json"]
    ## In format 2 a Lookup naming {folder} is not run without one, and
    ## experiment-types answers without one: its folder is a value of its own,
    ## not required (folder is the Handover's name).
    assert lookups_["experiment-types"]["ask"] == ["pyflic", "experiment-types",
                                                   "{in_folder}"]
    in_folder = lookups_["experiment-types"]["values"]["in_folder"]
    assert in_folder["kind"] == "folder" and not in_folder.get("required", False)
    for lookup in lookups_.values():
        assert not any("{person}" in arg for arg in lookup["ask"])
        assert lookup["help"].strip()


# --------------------------------------------------------------------------- the repository's fixture


def _small_fixture() -> Path | None:
    for base in (_REPO, _REPO.parent.parent):
        found = base / "test_experiment_small"
        if (found / "flic_config.yaml").is_file():
            return found
    return None


def test_the_small_fixture_reads_as_an_experiment(tmp_path, capsys, monkeypatch):
    source = _small_fixture()
    if source is None:
        pytest.skip("test_experiment_small is not in this clone")
    folder = tmp_path / "test_experiment_small"
    folder.mkdir()
    shutil.copy2(source / "flic_config.yaml", folder / "flic_config.yaml")
    ## The DFM files' names and first lines only: the Lookups read no signal.
    for csv in sorted((source / "data").glob("*.csv")):
        with open(csv, encoding="utf-8", errors="replace") as handle:
            head = "".join(next(handle, "") for _ in range(3))
        _write(folder / "data" / csv.name, head)
    before = _snapshot(tmp_path)

    answer = _ask(capsys, "inspect", str(folder))
    assert answer["kind"] == "experiment" and answer["status"] == "ok"
    assert answer["recording"]["dfms"] == sorted(
        {int(p.name[3:].split("_")[0]) for p in (source / "data").glob("DFM*_*.csv")})
    code, text = _lint_text(monkeypatch, capsys, folder)
    assert _text_from(_ask(capsys, "lint", str(folder))) == text
    assert _ask(capsys, "experiment-types", str(folder))["folder"] == str(folder)
    assert _snapshot(tmp_path) == before


def test_lint_names_a_mistyped_step_without_qt_or_a_display(tmp_path):
    """The batch plan's decision 3 (D14): lint says what a run would refuse."""
    folder = _recording(tmp_path / "rec", filed=True, config=False)
    _write(folder / "flic_config.yaml", yaml.safe_dump({**CONFIG, "scripts": [
        {"name": "std", "steps": [{"action": "load"}, {"action": "feeding_cvs"}]}]}))
    env = {k: v for k, v in os.environ.items()
           if k not in ("DISPLAY", "WAYLAND_DISPLAY", "QT_QPA_PLATFORM")}
    script = (
        "import json, sys\n"
        "from pyflic.base.lookups import lint_answer\n"
        f"answer = lint_answer({str(folder)!r})\n"
        "qt = sorted(m for m in sys.modules if m.split('.')[0] in ('PyQt6', 'qtawesome'))\n"
        "sys.stdout.write(json.dumps({'answer': answer, 'qt': qt}))\n")
    done = subprocess.run([sys.executable, "-c", script], cwd=_REPO, env=env,
                          capture_output=True, timeout=120)
    assert done.returncode == 0, done.stderr.decode(errors="replace")
    result = json.loads(done.stdout)
    assert result["qt"] == []
    answer = result["answer"]
    found = [m for m in answer["migration"] if "feeding_cvs" in m["message"]]
    assert len(found) == 1 and found[0]["severity"] == "error"
    assert "'std'" in found[0]["message"] and "step 2" in found[0]["message"]
    assert found[0]["path"] == str(folder / "flic_config.yaml")
    assert answer["ok"] is False and answer["errors"] >= 1
