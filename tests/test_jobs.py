"""The Jobs ``describe set`` and ``move-into-data``, and the Lookup ``describe show``.

What a client relies on, held without Qt: the answer's shape (the Lab App
Standard's "A Job's answer"); a dry run that writes nothing and answers the
same on a read-only folder, but for ``cannot_write``; ``--if-unchanged``;
what the description may and may not say; stdout only JSON, a sentence last
on stderr on failure, and the exit codes; no Qt and no display; help that
stands on its own; and the manifest.

The Experiment Editor's own words and files are compared in
``tests/test_describe.py``.  Every recording is a few bytes in pytest's
temporary folder.
"""

from __future__ import annotations

import errno
import json
import os
import stat
import subprocess
import sys
import tomllib
from pathlib import Path

import pytest
import yaml

from pyflic.base import describe, jobs, lookups, recording_folder

_REPO = Path(__file__).resolve().parent.parent
DFM_TEXT = "Date,Time,MSec,Sample,W1\n1/1/2026,10:00:00,0,1,0\n"
ANSWER_KEYS = ["ok", "dry_run", "cannot_write", "problems", "would_write", "would_remove",
               "would_move", "wrote", "removed", "moved", "result", "app"]

root_only = pytest.mark.skipif(hasattr(os, "geteuid") and os.geteuid() == 0,
                               reason="root may write a read-only folder")
#: chmod cannot make a folder read-only on Windows, and os.access there cannot
#: see a folder's permissions at all.
posix_folders = pytest.mark.skipif(os.name == "nt",
                                   reason="chmod cannot make a folder read-only on Windows")


def _write(path: Path, text: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return path


def _recording(folder: Path, *, filed: bool = True, config=None, ids=(1, 2)) -> Path:
    where = folder / "data" if filed else folder
    for dfm in ids:
        _write(where / f"DFM{dfm}_0.csv", DFM_TEXT)
    _write(where / "Program.txt", "program\n")
    if config is not None:
        _write(folder / "flic_config.yaml", yaml.safe_dump(config, sort_keys=False))
    return folder


def _snapshot(root: Path) -> dict:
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
    for dirpath, _dirnames, filenames in os.walk(root, topdown=not read_only):
        for name in filenames:
            os.chmod(os.path.join(dirpath, name), 0o444 if read_only else 0o644)
        os.chmod(dirpath, 0o555 if read_only else 0o755)


def _job(capsys, command: str, *args: str, stdin: str | None = None,
         monkeypatch=None) -> tuple[int, dict]:
    if stdin is not None:
        import io

        monkeypatch.setattr(sys, "stdin", io.TextIOWrapper(io.BytesIO(stdin.encode())))
    code = jobs.main(command, list(args))
    out, _err = capsys.readouterr()
    return code, json.loads(out)


def _run(*args: str, stdin: bytes | None = None, env: dict | None = None):
    return subprocess.run([sys.executable, "-m", "pyflic", *args], cwd=_REPO,
                          input=stdin, capture_output=True, timeout=120,
                          env=env if env is not None else dict(os.environ))


def _last_line(done) -> str:
    return done.stderr.decode("utf-8", errors="replace").strip().splitlines()[-1]


DESCRIPTION = {
    "about": {"title": "Replicate 1", "sex": "female",
              "factors": {"G": {"kind": "genotype", "levels": {"a": "the a"}}}},
    "global": {"experimental_design_factors": {"G": ["a", "b"]},
               "well_names": {"A": "sucrose", "B": "yeast"}},
    "dfms": [{"id": 1, "chambers": {1: "a", 2: "b"}},
             {"id": 2, "params": {"pi_direction": "right"}, "chambers": {3: "a"}}],
}


def _description_file(tmp_path: Path, description=DESCRIPTION) -> Path:
    return _write(tmp_path / "description.yaml", yaml.safe_dump(description, sort_keys=False))


# --------------------------------------------------------------------------- the answer


def test_a_dry_run_answers_as_the_standard_says_and_writes_nothing(tmp_path, capsys):
    folder = _recording(tmp_path / "rec")
    source = str(_description_file(tmp_path))
    before = _snapshot(tmp_path)
    code, answer = _job(capsys, "describe set", str(folder), "--from", source,
                        "--person", "ada")
    assert code == 0
    assert list(answer) == ANSWER_KEYS[:3] + ["basis"] + ANSWER_KEYS[3:]
    assert answer["ok"] and answer["dry_run"] and answer["cannot_write"] is None
    assert answer["basis"].startswith("v1:")
    assert answer["would_write"] == [str(folder / "flic_config.yaml")]
    assert answer["wrote"] == answer["removed"] == answer["moved"] == []
    assert answer["app"]["name"] == "pyFLIC" and set(answer["app"]) == {
        "name", "version", "commit", "release"}
    result = answer["result"]
    assert result["created"] and result["person"] == "ada"
    assert "+  title: Replicate 1\n" in result["diff"]
    assert result["description"]["about"]["experimenter"] == "ada"
    assert {d["where"] for d in result["defaults"]} == {"about.organism", "about.experimenter"}
    assert _snapshot(tmp_path) == before


def test_commit_writes_whole_and_leaves_nothing_beside_it(tmp_path, capsys):
    folder = _recording(tmp_path / "rec")
    source = str(_description_file(tmp_path))
    _code, dry = _job(capsys, "describe set", str(folder), "--from", source)
    code, answer = _job(capsys, "describe set", str(folder), "--from", source, "--commit",
                        "--if-unchanged", dry["basis"])
    assert code == 0 and answer["ok"] and not answer["dry_run"]
    assert "basis" not in answer
    assert answer["wrote"] == dry["would_write"]
    assert sorted(p.name for p in folder.iterdir()) == ["data", "flic_config.yaml"]
    mode = stat.S_IMODE(os.stat(folder / "flic_config.yaml").st_mode)
    mask = os.umask(0)
    os.umask(mask)
    assert mode == 0o666 & ~mask
    ## Said again, it changes nothing.
    code, again = _job(capsys, "describe set", str(folder), "--from", source)
    assert again["ok"] and again["would_write"] == [] and again["result"]["changed"] == []


def test_a_stale_basis_writes_nothing(tmp_path, capsys):
    folder = _recording(tmp_path / "rec", config={"about": {"title": "x"}})
    source = str(_description_file(tmp_path))
    _code, dry = _job(capsys, "describe set", str(folder), "--from", source)
    _write(folder / "flic_config.yaml", "about:\n  title: changed by someone\n")
    before = _snapshot(tmp_path)
    code, answer = _job(capsys, "describe set", str(folder), "--from", source, "--commit",
                        "--if-unchanged", dry["basis"])
    assert code == 1 and not answer["ok"] and answer["wrote"] == []
    assert "changed since the dry run" in answer["problems"][0]["message"]
    assert _snapshot(tmp_path) == before


@root_only
@posix_folders
def test_a_read_only_folder_gets_the_same_dry_run_and_show(tmp_path, capsys):
    folder = _recording(tmp_path / "rec", config={"about": {"title": "x"},
                                                  "dfms": [{"id": 1}]})
    source = str(_description_file(tmp_path))
    _code, writable = _job(capsys, "describe set", str(folder), "--from", source)
    shown = describe.show(folder)
    _set_read_only(folder, True)
    try:
        before = _snapshot(tmp_path)
        code, read_only = _job(capsys, "describe set", str(folder), "--from", source)
        assert describe.show(folder) == shown
        assert code == 0
        assert writable.pop("cannot_write") is None
        assert read_only.pop("cannot_write") == \
            f"pyFLIC cannot change {folder}, so it cannot write flic_config.yaml there."
        writable["app"] = read_only["app"]
        assert read_only == writable
        ## And the commit is refused, writing nothing.
        code, committed = _job(capsys, "describe set", str(folder), "--from", source,
                               "--commit")
        assert code == 1 and committed["cannot_write"] and committed["wrote"] == []
        assert _snapshot(tmp_path) == before
    finally:
        _set_read_only(folder, False)


# A folder the system will not let pyFLIC write in, though os.access says it
# may: so it is on Windows, where os.access cannot see a folder's permissions.
# tempfile.mkstemp then tried new names for ever, and describe set hung.


def _new_files_refused(monkeypatch, err: OSError, *, times: int | None = None) -> list[str]:
    """Each new file write_atomically makes beside a file fails with *err*
    (the first *times* only, if given): the names it tried."""
    tried: list[str] = []
    real = os.open

    def refuse(path, flags, *args, **kwargs):
        if str(path).endswith(".tmp") and (times is None or len(tried) < times):
            tried.append(str(path))
            raise err
        return real(path, flags, *args, **kwargs)

    monkeypatch.setattr(describe.os, "open", refuse)
    return tried


def test_a_folder_the_system_will_not_write_in_fails_the_commit_at_once(tmp_path, capsys,
                                                                       monkeypatch):
    folder = _recording(tmp_path / "rec", config={"about": {"title": "x"},
                                                  "dfms": [{"id": 1}]})
    source = str(_description_file(tmp_path))
    tried = _new_files_refused(monkeypatch, PermissionError(errno.EACCES, "Permission denied"))
    before = _snapshot(tmp_path)
    code, answer = _job(capsys, "describe set", str(folder), "--from", source, "--commit")
    assert code == 1 and not answer["ok"] and answer["wrote"] == []
    assert len(tried) == 1
    config = os.path.realpath(folder / "flic_config.yaml")
    (error,) = [p for p in answer["problems"] if p["level"] == "error"]
    assert error["where"] == config
    assert error["message"].startswith(f"pyFLIC could not read or write {config} "
                                       "(Permission denied).")
    assert _snapshot(tmp_path) == before


def test_write_atomically_tries_names_already_taken_only_so_many_times(tmp_path, monkeypatch):
    path = _write(tmp_path / "a.yaml", "old\n")
    tried = _new_files_refused(monkeypatch, FileExistsError(errno.EEXIST, "File exists"))
    with pytest.raises(FileExistsError) as raised:
        describe.write_atomically(path, "new\n")
    assert len(tried) == describe.NEW_FILE_TRIES and len(set(tried)) > 1
    assert raised.value.filename == os.path.realpath(path)
    assert path.read_text(encoding="utf-8") == "old\n"


def test_write_atomically_takes_another_name_when_one_is_taken(tmp_path, monkeypatch):
    path = _write(tmp_path / "a.yaml", "old\n")
    tried = _new_files_refused(monkeypatch, FileExistsError(errno.EEXIST, "File exists"),
                               times=1)
    describe.write_atomically(path, "new\n")
    assert len(tried) == 1 and path.read_text(encoding="utf-8") == "new\n"
    assert os.listdir(tmp_path) == ["a.yaml"]


@root_only
@posix_folders
def test_write_atomically_in_a_folder_it_may_not_write_in(tmp_path):
    path = _write(tmp_path / "rec" / "a.yaml", "old\n")
    os.chmod(path.parent, 0o555)
    try:
        with pytest.raises(PermissionError) as raised:
            describe.write_atomically(path, "new\n")
    finally:
        os.chmod(path.parent, 0o755)
    assert raised.value.filename == os.path.realpath(path)
    assert os.listdir(path.parent) == ["a.yaml"]


@pytest.mark.skipif(os.name != "nt", reason="a folder's access list is Windows' own")
def test_on_windows_a_folder_denied_to_this_user_fails_and_does_not_hang(tmp_path):
    """The hang itself, on a folder whose access list denies this user
    writing.  In a child process, so that were it to hang again, the test
    would fail rather than hang."""
    folder = tmp_path / "rec"
    path = _write(folder / "flic_config.yaml", "old\n")
    who = subprocess.run(["whoami", "/user", "/fo", "csv", "/nh"], capture_output=True,
                         text=True, timeout=60)
    sid = who.stdout.strip().split(",")[-1].strip('"')
    if who.returncode != 0 or not sid.startswith("S-1-"):
        pytest.skip("whoami did not give this user's SID")
    deny = subprocess.run(["icacls", str(folder), "/deny", f"*{sid}:(W)"],
                          capture_output=True, timeout=60)
    if deny.returncode != 0:
        pytest.skip("icacls could not deny this user writing in a folder")
    try:
        done = subprocess.run(
            [sys.executable, "-c",
             "import sys\n"
             "from pyflic.base.describe import write_atomically\n"
             "try:\n"
             "    write_atomically(sys.argv[1], 'new\\n')\n"
             "except OSError as err:\n"
             "    print(type(err).__name__, err.filename, sep='\\n')\n",
             str(path)],
            cwd=_REPO, capture_output=True, text=True, timeout=60)
    finally:
        subprocess.run(["icacls", str(folder), "/remove:d", f"*{sid}"], capture_output=True,
                       timeout=60)
    assert done.returncode == 0, done.stderr[-2000:]
    assert done.stdout.splitlines() == ["PermissionError", os.path.realpath(path)]
    assert path.read_text(encoding="utf-8") == "old\n"
    assert os.listdir(folder) == ["flic_config.yaml"]


# --------------------------------------------------------------------------- what a description says


def _dry(folder: Path, description, **kwargs) -> dict:
    return describe.set_description(folder, yaml.safe_dump(description, sort_keys=False),
                                    **kwargs)


def _errors(answer: dict) -> list[tuple[str, str]]:
    return [(p["where"], p["message"]) for p in answer["problems"] if p["level"] == "error"]


FILED = {"about": {"run": "R-1", "title": "t", "x_lab": 1,
                   "factors": {"G": {"levels": {"a": {"definition": "the a",
                                                      "term": "T-1"}}}}},
         "global": {"experimental_design_factors": {"G": ["a", "b"]},
                    "params": {"feeding_threshold": 30}},
         "dfms": [{"id": 1, "optogenetics": False, "params": {"feeding_minimum": 9},
                   "chambers": {1: "a"}}],
         "scripts": []}


@pytest.mark.parametrize("description, where", [
    ({"about": {"run": "R-2"}}, "about.run"),
    ({"about": {"factors": {"G": {"levels": {"a": {"definition": "x", "term": "T-2"}}}}}},
     "about.factors.G.levels.a.term"),
    ({"about": {"x_lab": 2}}, "about.x_lab"),
    ({"about": {"title": ["a"]}}, "about.title"),
    ({"about": {"factors": {"Nope": {"kind": "diet"}}}}, "about.factors.Nope"),
    ({"about": {"factors": {"G": {"kind": "colour"}}}}, "about.factors.G.kind"),
    ({"about": {"factors": {"G": {"levels": {"q": "x"}}}}}, "about.factors.G.levels.q"),
    ({"global": {"params": {"feeding_threshold": 31}}}, "global.params"),
    ({"global": {"experiment_type": "NoSuchType"}}, "global.experiment_type"),
    ({"global": {"chamber_layout": "three_well"}}, "global.chamber_layout"),
    ({"global": {"experiment_type": "Hedonic", "chamber_layout": "single_well"}},
     "global.chamber_layout"),
    ({"global": {"well_names": {"C": "x"}}}, "global.well_names.C"),
    ({"scripts": [1]}, "scripts"),
    ({"dfms": [{"id": 1, "optogenetics": True}]}, "dfms[0].optogenetics"),
    ({"dfms": [{"id": 1, "params": {"feeding_minimum": 10}}]}, "dfms[0].params.feeding_minimum"),
    ({"dfms": [{"id": 1}, {"id": 1}]}, "dfms[1]"),
    ({"dfms": [{"id": 100}]}, "dfms[0]"),
    ({"dfms": [{"chambers": {1: "a"}}]}, "dfms[0]"),
    ({"dfms": [{"id": 1, "chambers": {7: "a"}}]}, "dfms[0].chambers.7"),
    ({"dfms": [{"id": 1, "chambers": {1: "a, b"}}]}, "dfms[0].chambers.1"),
    ({"dfms": [{"id": 1, "paired_chambers": [1, 3, 5]}]}, "dfms[0].paired_chambers"),
    ({"dfms": [{"id": 1, "params": {"pi_direction": "up"}}]}, "dfms[0].params.pi_direction"),
])
def test_what_the_editor_cannot_type_is_refused(tmp_path, description, where):
    folder = _recording(tmp_path / "rec", ids=(1,), config=FILED)
    answer = _dry(folder, description)
    assert not answer["ok"]
    assert [w for w, _m in _errors(answer)] == [where], answer["problems"]


def test_the_two_factor_case_names_both_levels(tmp_path):
    folder = _recording(tmp_path / "rec", ids=(1,), config={
        "global": {"experimental_design_factors": {"G": ["a"], "D": ["x"]}},
        "dfms": [{"id": 1}]})
    answer = _dry(folder, {"dfms": [{"id": 1, "chambers": {1: "a, x, z"}}]})
    assert _errors(answer) == [("dfms[0].chambers.1", "DFM 1 chamber 1 names 3 levels, and "
                                                      "the design has 2 factors: one level "
                                                      "of each.")]


def test_what_it_leaves_out_stays_and_null_clears(tmp_path):
    folder = _recording(tmp_path / "rec", ids=(1, 2), config={
        "about": {"title": "t", "purpose": "p", "notes": "n"},
        "dfms": [{"id": 1, "chambers": {1: "x"}}, {"id": 2, "chambers": {2: "y"}}]})
    answer = _dry(folder, {"about": {"purpose": None, "notes": ""},
                           "dfms": [{"id": 1, "chambers": {3: "z"}}, {"id": 5}]})
    assert answer["ok"], answer["problems"]
    written = answer["result"]["description"]
    assert written["about"]["title"] == "t"
    assert "purpose" not in written["about"] and "notes" not in written["about"]
    assert [d["id"] for d in written["dfms"]] == [1, 2, 5]
    assert written["dfms"][0]["chambers"] == {3: "z"}           # a DFM's map is whole
    assert written["dfms"][1]["chambers"] == {2: "y"}           # a DFM not listed stays
    assert answer["result"]["added_dfms"] == [5]


def test_a_new_dfm_is_added_in_number_order(tmp_path):
    folder = _recording(tmp_path / "rec", ids=(1,), config={"dfms": [{"id": 1}, {"id": 4}]})
    answer = _dry(folder, {"dfms": [{"id": 2}]})
    assert [d["id"] for d in answer["result"]["description"]["dfms"]] == [1, 2, 4]


def test_a_text_the_editor_writes_otherwise_is_said(tmp_path):
    folder = _recording(tmp_path / "rec", ids=(1,))
    answer = _dry(folder, {"dfms": [{"id": 1, "chambers": {1: "Ctrl food"}}],
                           "global": {"chamber_layout": "single_well",
                                      "well_names": {"A": "x"}}})
    assert answer["ok"]
    said = {p["where"]: p["message"] for p in answer["problems"]}
    assert said["dfms[0].chambers.1"] == ("dfms[0].chambers.1: 'Ctrl food' is written "
                                          "'Ctrl_food', as the Experiment Editor writes it.")
    assert said["global.well_names.A"] == ("global.well_names.A: 'x' is not written: the "
                                           "Experiment Editor has no place for it here.")


def test_a_cleared_organism_is_said_to_come_back_in_the_editor(tmp_path):
    folder = _recording(tmp_path / "rec", ids=(1,))
    answer = _dry(folder, {"about": {"organism": None}}, person="ada")
    assert answer["ok"]
    (said,) = [p["message"] for p in answer["problems"]]
    assert said.startswith("Opened again in the Experiment Editor, this config would not "
                           "save as written: about.organism would change.")
    assert "organism" not in answer["result"]["description"]["about"]


def test_a_description_that_does_not_read_is_refused(tmp_path, capsys, monkeypatch):
    folder = _recording(tmp_path / "rec", ids=(1,))
    for text in ("about: [\n", "- a\n"):
        code, answer = _job(capsys, "describe set", str(folder), "--from", "-",
                            stdin=text, monkeypatch=monkeypatch)
        assert code == 1 and not answer["ok"]
        assert answer["problems"][0]["message"].startswith("The description ")


def test_a_project_folder_is_not_described(tmp_path):
    _write(tmp_path / "Proj" / "project.yaml", "name: Proj\n")
    answer = _dry(tmp_path / "Proj", DESCRIPTION)
    assert not answer["ok"]
    assert "is a Project (it holds project.yaml)" in answer["problems"][0]["message"]
    with pytest.raises(lookups.LookupFailure):
        lookups.describe_answer(tmp_path / "Proj")
    assert not (tmp_path / "Proj" / "flic_config.yaml").exists()


def test_the_person_is_the_experimenter_only_when_none_is_named(tmp_path, capsys, monkeypatch):
    folder = _recording(tmp_path / "rec", ids=(1,))
    monkeypatch.setenv("LABHUB_PERSON", "bo")
    _code, answer = _job(capsys, "describe set", str(folder))
    assert answer["result"]["description"]["about"]["experimenter"] == "bo"
    _code, answer = _job(capsys, "describe set", str(folder), "--person", "cy")
    assert answer["result"]["description"]["about"]["experimenter"] == "cy"
    _write(folder / "flic_config.yaml", "about:\n  experimenter: scott\n")
    _code, answer = _job(capsys, "describe set", str(folder), "--person", "cy")
    assert answer["result"]["description"]["about"]["experimenter"] == "scott"
    assert answer["result"]["defaults"] == [{
        "where": "about.organism", "value": "Drosophila melanogaster",
        "from": "pyFLIC's default, since the recording names no organism"}]


def test_defaults_stay_pyflics_after_starting_from_another_recording(tmp_path, capsys):
    """A value neither recording's file states is still pyFLIC's default when
    the description starts from another recording; one the other recording
    states came from its file."""
    design = {"global": {"experimental_design_factors": {"Diet": ["Ctrl", "Exp"]}},
              "dfms": [{"id": 1, "chambers": {1: "Ctrl", 2: "Exp"}}]}
    earlier = _recording(tmp_path / "earlier", config=design, ids=(1,))
    folder = _recording(tmp_path / "rec", ids=(1,))
    _code, answer = _job(capsys, "describe set", str(folder), "--start-from", str(earlier),
                         "--person", "cy")
    assert answer["ok"] and answer["result"]["took"]
    assert answer["result"]["defaults"] == [
        {"where": "about.organism", "value": "Drosophila melanogaster",
         "from": "pyFLIC's default, since the recording names no organism"},
        {"where": "about.experimenter", "value": "cy",
         "from": "the person pyFLIC was run for, since the recording names no experimenter"}]

    _write(earlier / "flic_config.yaml", yaml.safe_dump(
        {"about": {"organism": "Drosophila simulans", "experimenter": "ada"}, **design},
        sort_keys=False))
    _code, answer = _job(capsys, "describe set", str(folder), "--start-from", str(earlier),
                         "--person", "cy")
    assert answer["result"]["defaults"] == []
    about = answer["result"]["description"]["about"]
    assert about["organism"] == "Drosophila simulans" and about["experimenter"] == "ada"


def test_starting_from_a_recording_with_fewer_dfms_keeps_the_others_chambers(tmp_path, capsys):
    """The other recording maps DFMs 1 and 2; DFM 3 is this one's alone, and
    keeps both levels of every chamber."""
    design = {"experimental_design_factors": {"Diet": ["Ctrl", "HS"], "Sex": ["M", "F"]}}
    chambers = {1: "Ctrl, M", 2: "Ctrl, F", 3: "HS, M", 4: "HS, F", 5: "Ctrl, M", 6: "HS, F"}
    earlier = _recording(tmp_path / "earlier", ids=(1, 2), config={
        "global": design, "dfms": [{"id": i, "chambers": chambers} for i in (1, 2)]})
    folder = _recording(tmp_path / "rec", ids=(1, 2, 3), config={
        "global": design, "dfms": [{"id": i, "chambers": chambers} for i in (1, 2, 3)]})
    code, answer = _job(capsys, "describe set", str(folder), "--start-from", str(earlier))
    assert code == 0 and answer["ok"], answer["problems"]
    assert answer["problems"] == []
    [dfm3] = [d for d in answer["result"]["description"]["dfms"] if d["id"] == 3]
    assert dfm3["chambers"] == {str(k): v for k, v in chambers.items()}     # JSON's keys


NO_DATA_FOR_4 = ("DFM 4 is described, but the data holds no DFM 4 (it holds DFM 1, 2): "
                 "QC and the analysis skip it.")
NO_DATA_FIX = ("Put DFM 4's files in the data or, if it was not run, remove it in the "
               "Experiment Editor.")


def test_describe_set_warns_of_a_dfm_with_no_data_and_still_saves(tmp_path, capsys):
    folder = _recording(tmp_path / "rec", ids=(1, 2))
    description = _description_file(tmp_path, {**DESCRIPTION, "dfms": [
        *DESCRIPTION["dfms"], {"id": 4, "chambers": {1: "a"}}]})
    code, answer = _job(capsys, "describe set", str(folder), "--from", str(description))
    assert code == 0 and answer["ok"]
    said = [p for p in answer["problems"] if p["where"] == "dfms[2]"]
    assert said == [{"level": "warning", "where": "dfms[2]", "message": NO_DATA_FOR_4,
                     "fix": NO_DATA_FIX}]
    code, answer = _job(capsys, "describe set", str(folder), "--from", str(description),
                        "--commit", "--if-unchanged", answer["basis"])
    assert code == 0 and answer["ok"] and answer["wrote"] == [str(folder / "flic_config.yaml")]
    assert NO_DATA_FOR_4 in [p["message"] for p in answer["problems"]]
    assert [d["id"] for d in describe.show(folder)["description"]["dfms"]] == [1, 2, 4]


def test_no_dfm_is_said_to_have_no_data_before_the_data_is_there(tmp_path):
    """A recording described before its files are in: the Editor says only
    that no DFM files were found yet, and so does describe set."""
    folder = tmp_path / "rec"
    folder.mkdir()
    answer = _dry(folder, DESCRIPTION)
    assert answer["ok"]
    assert not [p for p in answer["problems"] if "data holds" in p["message"]]


def test_the_release_is_handed_on(tmp_path, capsys, monkeypatch):
    folder = _recording(tmp_path / "rec", ids=(1,))
    monkeypatch.setenv("LABHUB_RELEASE", "2026-12")
    _code, answer = _job(capsys, "describe set", str(folder))
    assert answer["app"]["release"] == "2026-12"


# --------------------------------------------------------------------------- describe show


def test_show_says_what_is_missing_as_questions(tmp_path, capsys):
    folder = _recording(tmp_path / "rec", ids=(1, 2), config={
        "about": {"title": "t", "experimenter": "bo", "sex": "female"},
        "global": {"experimental_design_factors": {"G": ["a", "b"]}},
        "dfms": [{"id": 1, "chambers": {1: "a"}}]})
    (folder / "data" / "Program.txt").write_bytes(
        (_REPO / "tests" / "fixtures" / "Program_simple.txt").read_bytes())
    assert lookups.main("describe show", [str(folder)]) == 0
    answer = json.loads(capsys.readouterr().out)
    assert answer["lookup"] == "describe show"
    missing = {m["where"]: m["question"] for m in answer["missing"]}
    assert set(missing) == {"about.purpose", "about.age_at_start", "about.protocol.name",
                            "about.factors.G.kind", "about.factors.G.levels.a",
                            "about.factors.G.levels.b", "global.well_names.A",
                            "global.well_names.B", "dfms"}
    assert missing["dfms"] == ("DFM 2 is in the data but not described: what did each of its "
                               "chambers hold?")
    assert all(q.endswith("?") or q.endswith(".") for q in missing.values())
    assert answer["dfms_in_data"] == [1, 2] and answer["dfms_described"] == [1]
    assert answer["program"]["path"] == str(folder / "data" / "Program.txt")
    assert answer["program"]["summary"]
    assert missing["about.protocol.name"] == (
        f"Which protocol was run?  Program.txt says it ran {answer['program']['summary']!r}.")
    assert answer["saved_as_is"] is False                     # pi_direction is filled in


def test_show_warns_of_a_dfm_with_no_data(tmp_path):
    folder = _recording(tmp_path / "rec", ids=(1, 2), config={
        "dfms": [{"id": 1}, {"id": 2}, {"id": 4, "chambers": {1: "a"}}]})
    answer = describe.show(folder)
    assert answer["dfms_in_data"] == [1, 2] and answer["dfms_described"] == [1, 2, 4]
    assert [p for p in answer["problems"] if p["where"] == "dfms[2]"] == [
        {"level": "warning", "where": "dfms[2]", "message": NO_DATA_FOR_4,
         "fix": NO_DATA_FIX}]


def test_show_names_the_filed_run_and_what_is_kept(tmp_path):
    folder = _recording(tmp_path / "rec", ids=(1,), config=FILED)
    answer = describe.show(folder)
    assert answer["filed_as"] == "R-1"
    assert "run" not in answer["description"]["about"]
    assert answer["description"]["about"]["factors"] == {"G": {"levels": {"a": "the a"}}}
    assert answer["kept"] == ["about.run", "about.factors.G.levels.a.term", "about.x_lab",
                              "global.params", "dfms[0].optogenetics",
                              "dfms[0].params.feeding_minimum", "scripts"]


# --------------------------------------------------------------------------- move-into-data


def test_move_into_data_is_a_dry_run_until_committed(tmp_path, capsys):
    folder = _recording(tmp_path / "rec", filed=False, config={"dfms": [{"id": 1}]})
    _write(folder / "notes.txt", "n\n")
    twin = _recording(tmp_path / "twin", filed=False, config={"dfms": [{"id": 1}]})
    _write(twin / "notes.txt", "n\n")
    before = _snapshot(tmp_path)
    code, dry = _job(capsys, "move-into-data", str(folder))
    assert code == 0 and dry["ok"] and dry["cannot_write"] is None
    assert _snapshot(tmp_path) == before
    assert dry["would_move"] == [
        {"from": str(folder / name), "to": str(folder / where / name)}
        for name, where in (("DFM1_0.csv", "data"), ("DFM2_0.csv", "data"),
                            ("Program.txt", "data"), ("notes.txt", "extra_files"))]
    assert dry["would_remove"] == []
    assert dry["result"]["into_data"] == ["DFM1_0.csv", "DFM2_0.csv", "Program.txt"]
    code, done = _job(capsys, "move-into-data", str(folder), "--commit",
                      "--if-unchanged", dry["basis"])
    assert code == 0 and done["moved"] == dry["would_move"]
    assert (folder / "data" / "DFM1_0.csv").is_file()
    ## What the window's Move them into data says, it says.
    assert done["result"]["says"] == \
        recording_folder.file_here(twin).describe().replace(str(twin), str(folder))


def test_move_into_a_new_folder_removes_the_old_one_left_empty(tmp_path, capsys):
    folder = _recording(tmp_path / "rec", filed=False, config={"dfms": [{"id": 1}]})
    code, dry = _job(capsys, "move-into-data", str(folder), "--new-folder", "rec-2026")
    new = tmp_path / "rec-2026"
    assert dry["would_remove"] == [str(folder)]
    assert {"from": str(folder / "flic_config.yaml"), "to": str(new / "flic_config.yaml")} \
        in dry["would_move"]
    code, done = _job(capsys, "move-into-data", str(folder), "--new-folder=rec-2026",
                      "--commit")
    assert code == 0 and done["removed"] == [str(folder)] and not folder.exists()
    assert (new / "data" / "DFM2_0.csv").is_file() and (new / "flic_config.yaml").is_file()


@pytest.mark.parametrize("case", ["filed already", "a name taken", "not a folder"])
def test_move_into_data_refuses_what_the_window_does_not_offer(tmp_path, capsys, case):
    folder = _recording(tmp_path / "rec", filed=case == "filed already")
    args = [str(folder)]
    if case == "a name taken":
        (tmp_path / "taken").mkdir()
        args += ["--new-folder", "taken"]
    if case == "not a folder":
        args = [str(tmp_path / "nowhere")]
    before = _snapshot(tmp_path)
    code, answer = _job(capsys, "move-into-data", *args, "--commit")
    assert code == 1 and not answer["ok"] and answer["moved"] == []
    assert _snapshot(tmp_path) == before


def test_move_into_data_with_a_stale_basis_moves_nothing(tmp_path, capsys):
    folder = _recording(tmp_path / "rec", filed=False)
    _code, dry = _job(capsys, "move-into-data", str(folder))
    _write(folder / "DFM3_0.csv", DFM_TEXT)
    before = _snapshot(tmp_path)
    code, answer = _job(capsys, "move-into-data", str(folder), "--commit",
                        "--if-unchanged", dry["basis"])
    assert code == 1 and answer["moved"] == [] and _snapshot(tmp_path) == before


@root_only
@posix_folders
def test_move_into_data_on_a_read_only_folder(tmp_path, capsys):
    folder = _recording(tmp_path / "rec", filed=False)
    _code, writable = _job(capsys, "move-into-data", str(folder))
    _set_read_only(folder, True)
    try:
        before = _snapshot(tmp_path)
        code, read_only = _job(capsys, "move-into-data", str(folder))
        assert code == 0
        assert read_only.pop("cannot_write") == \
            f"pyFLIC cannot change {folder}, so nothing can be moved."
        assert writable.pop("cannot_write") is None
        assert read_only == writable
        code, committed = _job(capsys, "move-into-data", str(folder), "--commit")
        assert code == 1 and committed["moved"] == [] and _snapshot(tmp_path) == before
    finally:
        _set_read_only(folder, False)


@root_only
@posix_folders
@pytest.mark.parametrize("locked", ["extra_files", "data"])
def test_move_into_data_says_first_when_a_folder_it_moves_into_cannot_change(
        tmp_path, capsys, locked):
    folder = _recording(tmp_path / "rec", filed=False)
    _write(folder / "notes.txt", "n\n")
    (folder / locked).mkdir()
    (folder / locked).chmod(0o555)
    try:
        before = _snapshot(tmp_path)
        code, dry = _job(capsys, "move-into-data", str(folder))
        assert code == 0 and dry["ok"]
        assert dry["cannot_write"] == \
            f"pyFLIC cannot change {folder / locked}, so nothing can be moved."
        code, done = _job(capsys, "move-into-data", str(folder), "--commit",
                          "--if-unchanged", dry["basis"])
        assert code == 1 and not done["ok"] and done["moved"] == []
        assert _snapshot(tmp_path) == before
        ## The window's own plan says the same, and moves nothing.
        assert "cannot change" in recording_folder.plan(str(folder)).refused
    finally:
        (folder / locked).chmod(0o755)


@root_only
def test_a_locked_extra_files_nothing_goes_into_is_no_obstacle(tmp_path, capsys):
    folder = _recording(tmp_path / "rec", filed=False)
    (folder / "extra_files").mkdir()
    (folder / "extra_files").chmod(0o555)
    try:
        code, dry = _job(capsys, "move-into-data", str(folder))
        assert code == 0 and dry["ok"] and dry["cannot_write"] is None
    finally:
        (folder / "extra_files").chmod(0o755)


def test_a_move_stopped_by_a_file_open_elsewhere_is_finished_by_running_it_again(
        tmp_path, capsys, monkeypatch):
    """Windows cannot move a file another program holds open, so the move
    stopped part-way, and the folder was then refused.  The answer names the
    file, and the same Job, run again, moves the rest."""
    folder = _recording(tmp_path / "rec", filed=False, config={"dfms": [{"id": 1}]})
    real = os.rename

    def rename(source, destination):
        if os.path.basename(source) == "DFM2_0.csv":
            err = PermissionError(errno.EACCES, "The process cannot access the file because "
                                                "it is being used by another process")
            err.winerror = 32
            raise err
        real(source, destination)

    monkeypatch.setattr(recording_folder.os, "rename", rename)
    monkeypatch.setattr(recording_folder, "_WINDOWS", True)
    code, stopped = _job(capsys, "move-into-data", str(folder), "--commit")
    assert code == 1 and not stopped["ok"]
    assert stopped["moved"] == [{"from": str(folder / "DFM1_0.csv"),
                                 "to": str(folder / "data" / "DFM1_0.csv")}]
    (error,) = [p for p in stopped["problems"] if p["level"] == "error"]
    assert "DFM2_0.csv is open in another program, and Windows cannot move a file that is " \
           "open." in error["message"]
    assert error["message"].endswith("Close it there, then run the move again: that moves "
                                     "the rest into data and finishes the move.")
    monkeypatch.undo()                                   # closed in the other program
    code, dry = _job(capsys, "move-into-data", str(folder))
    assert code == 0 and dry["ok"] and dry["cannot_write"] is None
    assert [m["from"] for m in dry["would_move"]] == [str(folder / "DFM2_0.csv"),
                                                      str(folder / "Program.txt")]
    code, done = _job(capsys, "move-into-data", str(folder), "--commit",
                      "--if-unchanged", dry["basis"])
    assert code == 0 and done["ok"] and done["moved"] == dry["would_move"]
    assert sorted(os.listdir(folder / "data")) == ["DFM1_0.csv", "DFM2_0.csv", "Program.txt"]
    assert "DFM1_0.csv was in it already, from the move that stopped part-way." in \
        done["result"]["says"]


# --------------------------------------------------------------------------- as a client runs them


def test_stdout_is_json_alone_in_ascii_with_absolute_paths(tmp_path):
    folder = _recording(tmp_path / "réc", filed=False)
    for args, stdin in ((["describe", "show", str(folder)], None),
                        (["describe", "set", str(folder), "--from", "-"],
                         json.dumps(DESCRIPTION).encode()),
                        (["move-into-data", str(folder)], None)):
        done = _run(*args, stdin=stdin)
        assert done.returncode == 0, done.stderr.decode(errors="replace")
        assert done.stdout.isascii()
        answer = json.loads(done.stdout)
        paths = [answer.get("config")] if "config" in answer else \
            (answer.get("would_write") or [m["to"] for m in answer.get("would_move", [])])
        assert paths and all(os.path.isabs(p) for p in paths), args


@pytest.mark.parametrize("args, code, starts", [
    (["describe"], 2, "pyflic describe is followed by show or set."),
    (["describe", "show"], 2, "pyflic describe show takes one folder"),
    (["describe", "set"], 2, "pyflic describe set takes one folder"),
    (["describe", "set", "{folder}", "--colour"], 2, "pyflic describe set has no option"),
    (["describe", "set", "{folder}", "--from"], 2, "--from needs a value."),
    (["describe", "set", "{folder}", "--if-unchanged", "v1:x"], 2,
     "--if-unchanged goes with --commit"),
    (["describe", "set", "{missing}"], 1, "There is no folder or file at "),
    (["describe", "set", "{folder}", "--from", "{missing}"], 1,
     "pyFLIC could not read the description from "),
    (["describe", "show", "{missing}"], 1, "There is no folder or file at "),
    (["move-into-data", "{missing}"], 1, "There is no folder at "),
    (["move-into-data", "{folder}"], 1, "Nothing can be moved: "),
])
def test_a_failure_ends_with_a_sentence(tmp_path, args, code, starts):
    folder = _recording(tmp_path / "rec")
    names = {"{folder}": str(folder), "{missing}": str(tmp_path / "nowhere")}
    done = _run(*[names.get(a, a) for a in args])
    assert done.returncode == code, done.stderr.decode(errors="replace")
    last = _last_line(done)
    assert last.startswith(starts) and last.endswith("."), last
    if code == 2 or args[:2] == ["describe", "show"]:
        assert done.stdout == b""
    else:
        assert json.loads(done.stdout)["ok"] is False


def test_no_job_loads_qt_or_needs_a_display(tmp_path):
    folder = _recording(tmp_path / "rec", filed=False, config={"dfms": [{"id": 1}]})
    env = {k: v for k, v in os.environ.items()
           if k not in ("DISPLAY", "WAYLAND_DISPLAY", "QT_QPA_PLATFORM")}
    script = (
        "import sys\n"
        "from pyflic.__main__ import main\n"
        "codes = []\n"
        f"for argv in ({['describe', 'show', str(folder)]!r},\n"
        f"             {['describe', 'set', str(folder)]!r},\n"
        f"             {['move-into-data', str(folder)]!r}):\n"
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


@pytest.mark.parametrize("command", ["describe set", "move-into-data"])
def test_each_job_help_stands_on_its_own(capsys, command):
    assert jobs.main(command, ["--help"]) == 0
    text = capsys.readouterr().out
    assert text.startswith(f"usage: pyflic {command}")
    for part in ("What it is for:", "What it needs:", "--commit", "--if-unchanged",
                 "dry run", "cannot_write", "basis", "--person", "LABHUB_PERSON"):
        assert part in text, part


def test_describe_set_help_says_what_the_review_of_2026_12_05_changed(capsys):
    assert jobs.main("describe set", ["--help"]) == 0
    text = " ".join(capsys.readouterr().out.split())
    for part in (
            ## --if-unchanged binds what the command states, not only the files.
            "or if the description, the person or --start-from is not that dry run's",
            ## The Environmental Monitor is no DFM.
            "id (1 to 98: 99 is the Environmental Monitor)",
            ## A PR DFM left to a Program.txt that gives no groups.
            "One whose groups are left to Program.txt is refused when Program.txt gives none",
            ## A chamber the description does not state, written otherwise.
            "a chamber the description does not state that would be written otherwise is "
            "warned of"):
        assert part in text, part


def test_every_job_with_a_dry_run_says_the_basis_binds_what_it_is_given(capsys):
    for command in ("describe set", "move-into-data", "project init", "project create"):
        assert jobs.main(command, ["--help"]) == 0
        text = " ".join(capsys.readouterr().out.split())
        assert "or if what it is given is not that dry run's" in text, command


def test_describe_show_help_and_describe_help(capsys):
    assert lookups.main("describe show", ["--help"]) == 0
    text = capsys.readouterr().out
    assert text.startswith("usage: pyflic describe show")
    for part in ("What it is for:", "What it needs:", "It writes nothing", "missing"):
        assert part in text
    done = _run("describe", "--help")
    assert done.returncode == 0 and b"describe show" in done.stdout \
        and b"describe set" in done.stdout


def test_the_manifest_publishes_describe_show_and_the_jobs_at_format_2():
    manifest = tomllib.loads((_REPO / "labapp.toml").read_text(encoding="utf-8"))
    assert manifest["format"] == 2
    assert manifest["lookups"]["describe-show"]["ask"] == ["pyflic", "describe", "show",
                                                           "{folder}"]
    jobs_ = manifest["jobs"]
    assert set(jobs_) == {"describe-set", "move-into-data", "run-qc", "run-analysis",
                          "project-init", "project-create", "report"}
    ## Only the Jobs with a dry run name --commit; the others write each time.
    assert {name for name, job in jobs_.items() if job.get("commit") == "--commit"} == {
        "describe-set", "move-into-data", "project-init", "project-create"}
    assert jobs_["describe-set"]["run"][:5] == ["pyflic", "describe", "set", "{folder}",
                                                "--from=-"]
    assert jobs_["describe-set"]["stdin"] == "description"
    assert jobs_["describe-set"]["values"]["start_from"]["writes"] is False
    recording = jobs_["project-create"]["values"]["recording"]
    assert (recording["kind"], recording["required"], recording["many"],
            recording["writes"]) == ("folder", True, True, False)
    assert jobs_["report"]["run"] == ["pyflic", "report", "{folder}", "--json"]
