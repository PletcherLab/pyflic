"""The person a launcher hands pyflic, and the version pyflic states (``labkit.handover``,
with pyFLIC's windows and commands)."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

import pyflic
import pyflic.__main__ as cli
from labkit.handover import clone_commit, take_person, titled, version_answer


# --------------------------------------------------------------------------- the person


@pytest.mark.parametrize(
    ("argv", "person", "rest"),
    [
        (["--person", "scott"], "scott", []),
        (["--person=scott"], "scott", []),
        (["/data/A-1", "--person=scott"], "scott", ["/data/A-1"]),
        (["--person", "scott", "/data/A-1"], "scott", ["/data/A-1"]),
        (["/data/A-1"], None, ["/data/A-1"]),
        ([], None, []),
    ],
)
def test_the_option_names_the_person_wherever_it_stands(argv, person, rest):
    assert take_person(argv, environ={}) == (person, rest)


def test_without_the_option_the_person_is_the_environment_variable():
    assert take_person(["/data/A-1"], environ={"LABHUB_PERSON": "ada"}) == ("ada", ["/data/A-1"])


def test_the_option_beats_the_environment_variable():
    assert take_person(["--person=scott"], environ={"LABHUB_PERSON": "ada"})[0] == "scott"


@pytest.mark.parametrize("argv", [["--person="], ["--person", ""], ["--person"]])
def test_an_empty_handle_is_no_person_whatever_the_environment_says(argv):
    assert take_person(argv, environ={"LABHUB_PERSON": "ada"}) == (None, [])


def test_a_title_names_the_person_only_when_there_is_one():
    assert titled("pyFLIC Analysis Hub", "scott") == "pyFLIC Analysis Hub · scott"
    assert titled("pyFLIC Analysis Hub", None) == "pyFLIC Analysis Hub"


def test_the_hub_says_whose_it_is_and_keeps_the_person():
    from pyflic.base.hub import AnalysisHubWindow

    opened = AnalysisHubWindow(person="scott")
    try:
        assert opened.windowTitle() == "pyFLIC Analysis Hub · scott"
        assert opened.person == "scott"
    finally:
        opened.close()


def test_the_hub_opened_for_nobody_is_titled_as_it_always_was():
    from pyflic.base.hub import AnalysisHubWindow

    opened = AnalysisHubWindow()
    try:
        assert opened.windowTitle() == "pyFLIC Analysis Hub"
        assert opened.person is None
    finally:
        opened.close()


# --------------------------------------------------------------------------- the Experiment Editor
#
# The Lab Hub's wizards open the Experiment Editor on a recording's folder for
# the Current Person (2026-11-28).  ``pyflic experiment`` and ``pyflic-experiment``
# take the person as the Hub does; the window's title names them, and a
# recording that names no experimenter starts with their handle (the starting
# value itself is tested in ``test_experiment_editor_ui.py``).


@pytest.fixture
def recording(tmp_path):
    """A recording's folder holding a config whose about: names no experimenter."""
    folder = tmp_path / "R-1"
    folder.mkdir()
    (folder / "flic_config.yaml").write_text(
        "about:\n  title: Replicate 1\nglobal:\n  chamber_layout: two_well\ndfms: []\n",
        encoding="utf-8")
    return folder


@pytest.fixture
def started(monkeypatch):
    """Start ``pyflic`` or ``pyflic-experiment`` with an argv and an environment, as a
    launcher would, and return the Experiment Editor it opened, never shown."""
    pytest.importorskip("PyQt6")
    from PyQt6.QtWidgets import QApplication

    from pyflic.base import experiment_editor as module

    app = QApplication.instance() or QApplication([])
    opened: list = []

    class Recorded(module.ExperimentEditor):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            opened.append(self)

        def show(self):  # the test looks at the window; nobody else has to
            pass

    monkeypatch.setattr(module, "ExperimentEditor", Recorded)
    monkeypatch.setattr(module, "sanitize_input_method_environment", lambda: None)
    monkeypatch.setattr(module, "apply_saved_theme", lambda *args, **kwargs: None)
    monkeypatch.setattr(QApplication, "exec", lambda *args: 0)
    # The window is looked at after the loop, so it is not deleted as it ends.
    monkeypatch.setattr(module, "run_event_loop", lambda app: app.exec())
    name_before, icon_before = app.applicationName(), app.windowIcon()

    def start(argv: list[str], environ: dict[str, str] | None = None):
        monkeypatch.delenv("LABHUB_PERSON", raising=False)
        for key, value in (environ or {}).items():
            monkeypatch.setenv(key, value)
        monkeypatch.setattr(sys, "argv", list(argv))
        with pytest.raises(SystemExit) as stopped:
            if argv[0] == "pyflic":
                cli.main()
            else:
                module.launch()
        assert stopped.value.code == 0
        return opened.pop()

    yield start
    for window in opened:
        window.close()
    app.setApplicationName(name_before)
    app.setWindowIcon(icon_before)


@pytest.mark.parametrize(
    "argv",
    [
        ["pyflic-experiment", "{folder}", "--person=scott"],
        ["pyflic-experiment", "--person=scott", "{folder}"],
        ["pyflic-experiment", "{folder}", "--person", "scott"],
        ["pyflic-experiment", "--person", "scott", "{config}"],
        ["pyflic", "experiment", "{folder}", "--person=scott"],
        ["pyflic", "experiment", "--person", "scott", "{config}"],
    ],
)
def test_the_experiment_editor_takes_the_person_wherever_the_folder_or_file_stands(
        started, recording, argv):
    argv = [arg.format(folder=recording, config=recording / "flic_config.yaml") for arg in argv]
    window = started(argv)
    config = recording / "flic_config.yaml"
    try:
        assert window.person == "scott"
        assert window._current_path == config
        assert window.windowTitle() == f"FLIC Experiment Editor · scott — {config}"
        assert window.experimenter_edit.text() == "scott"
    finally:
        window.close()


def test_the_experiment_editors_option_beats_the_environment_variable(started, recording):
    window = started(["pyflic", "experiment", str(recording), "--person=scott"],
                     {"LABHUB_PERSON": "ada"})
    try:
        assert window.person == "scott"
    finally:
        window.close()


def test_without_the_option_the_experiment_editor_takes_the_environment_variable(
        started, recording):
    window = started(["pyflic-experiment", str(recording)], {"LABHUB_PERSON": "ada"})
    try:
        assert window.person == "ada"
        assert window.windowTitle().startswith("FLIC Experiment Editor · ada — ")
        assert window.experimenter_edit.text() == "ada"
    finally:
        window.close()


def test_the_experiment_editor_opened_for_nobody_is_as_it_always_was(
        started, recording, monkeypatch):
    import yaml

    config = recording / "flic_config.yaml"
    window = started(["pyflic", "experiment", str(recording)])
    try:
        assert window.person is None
        assert window.windowTitle() == f"FLIC Experiment Editor — {config}"
        assert window.experimenter_edit.text() == ""
        assert window.write(config, confirm=False)
    finally:
        window.close()
    ## No experimenter; the organism's default, as before.
    assert yaml.safe_load(config.read_text(encoding="utf-8"))["about"] == {
        "title": "Replicate 1", "organism": "Drosophila melanogaster"}

    ## With no folder either, the current folder, as before.
    monkeypatch.chdir(recording)
    window = started(["pyflic-experiment"])
    try:
        assert window._current_path == config
        assert window.person is None
    finally:
        window.close()


def test_the_experiment_editors_title_names_the_person_and_keeps_them(tmp_path, recording):
    pytest.importorskip("PyQt6")
    from PyQt6.QtWidgets import QApplication

    from pyflic.base.experiment_editor import WINDOW_TITLE, ExperimentEditor

    QApplication.instance() or QApplication([])
    assert WINDOW_TITLE == "FLIC Experiment Editor"
    editor = ExperimentEditor(person="scott")
    try:
        assert editor.windowTitle() == "FLIC Experiment Editor · scott"
        editor.open_path(recording)
        config = recording / "flic_config.yaml"
        assert editor.windowTitle() == f"FLIC Experiment Editor · scott — {config}"
        ## Another recording opened in the same window is still opened for scott.
        other = tmp_path / "R-2"
        other.mkdir()
        editor.open_path(other)
        assert editor.person == "scott"
        assert editor.experimenter_edit.text() == "scott"
        assert editor.windowTitle() == \
            f"FLIC Experiment Editor · scott — {other / 'flic_config.yaml'}"
        assert editor.write(other / "flic_config.yaml", confirm=False)
        assert editor.windowTitle() == \
            f"FLIC Experiment Editor · scott — {other / 'flic_config.yaml'}"
    finally:
        editor.close()
    nobody = ExperimentEditor()
    try:
        assert nobody.windowTitle() == "FLIC Experiment Editor"
        assert nobody.person is None
    finally:
        nobody.close()


# --------------------------------------------------------------------------- the App Manifest


def _manifest() -> dict:
    import tomllib

    return tomllib.loads(
        (Path(__file__).resolve().parent.parent / "labapp.toml").read_text(encoding="utf-8"))


def _filled(start: list[str], **values: str | None) -> list[str]:
    """*start* as the Lab Hub fills it in: each ``{name}`` replaced by its value, and
    an argument whose placeholder has no value left out whole."""
    out = []
    for arg in start:
        names = [name for name in values if "{" + name + "}" in arg]
        if any(values[name] is None for name in names):
            continue
        out.append(arg.format(**{name: values[name] for name in names}))
    return out


def test_the_manifest_has_the_experiment_editor_titled_as_its_window_is():
    from pyflic.base.experiment_editor import WINDOW_TITLE

    window = _manifest()["windows"]["experiment"]
    assert window["title"] == WINDOW_TITLE == "FLIC Experiment Editor"
    assert window["start"] == ["pyflic", "experiment", "{folder}", "--person={person}"]
    ## Opened only on a folder: started bare it would open on pyFLIC's own folder.
    assert window["needs_folder"] is True
    ## Format 2 adds help to every Window (the Standard's "Format 2").
    assert set(window) == {"title", "start", "needs_folder", "help"}


def test_the_manifests_experiment_window_opens_the_folder_for_the_person(started, recording):
    start = _manifest()["windows"]["experiment"]["start"]
    window = started(_filled(start, folder=str(recording), person="scott"))
    try:
        assert window.person == "scott"
        assert window._current_path == recording / "flic_config.yaml"
    finally:
        window.close()
    ## With no Current Person the Lab Hub leaves the option out: for nobody.
    assert _filled(start, folder=str(recording), person=None) == [
        "pyflic", "experiment", str(recording)]
    window = started(_filled(start, folder=str(recording), person=None))
    try:
        assert window.person is None
        assert window.windowTitle() == f"FLIC Experiment Editor — {recording / 'flic_config.yaml'}"
    finally:
        window.close()


# --------------------------------------------------------------------------- the version


def _git(folder: Path, *args: str) -> str:
    done = subprocess.run(
        ["git", "-C", str(folder), "-c", "user.name=t", "-c", "user.email=t@example.org", *args],
        capture_output=True, text=True, check=True,
    )
    return done.stdout.strip()


@pytest.fixture
def clone(tmp_path):
    """A clone with a package folder at its top and one commit."""
    root = tmp_path / "clone"
    (root / "package").mkdir(parents=True)
    (root / "package" / "__init__.py").write_text("")
    try:
        _git(root, "init", "-q")
    except (OSError, subprocess.CalledProcessError):
        pytest.skip("git is not available")
    _git(root, "add", "-A")
    _git(root, "commit", "-q", "-m", "one")
    return root


def test_the_commit_is_the_one_checked_out_in_the_clone(clone):
    assert clone_commit(clone / "package") == _git(clone, "rev-parse", "--short", "HEAD")


def test_a_copy_installed_inside_another_repository_reports_no_commit(clone):
    installed = clone / ".venv" / "site-packages" / "package"
    installed.mkdir(parents=True)
    assert clone_commit(installed) is None


def test_outside_a_clone_there_is_no_commit(tmp_path):
    (tmp_path / "package").mkdir()
    assert clone_commit(tmp_path / "package") is None


def test_the_version_answer_carries_the_name_the_version_and_the_commit(clone):
    answer = version_answer("package", "1.2.3", clone / "package")
    assert answer == {
        "name": "package",
        "version": "1.2.3",
        "commit": _git(clone, "rev-parse", "--short", "HEAD"),
    }


def test_version_json_prints_one_json_object(capsys, monkeypatch):
    monkeypatch.setattr(sys, "argv", ["pyflic", "version", "--json"])
    cli.main()
    answer = json.loads(capsys.readouterr().out)
    assert set(answer) == {"name", "version", "commit"}
    assert answer["name"] == "pyFLIC"
    assert answer["version"] == pyflic.__version__


def test_version_alone_prints_the_version_as_it_always_did(capsys, monkeypatch):
    monkeypatch.setattr(sys, "argv", ["pyflic", "version"])
    cli.main()
    assert capsys.readouterr().out.strip() == pyflic.__version__
