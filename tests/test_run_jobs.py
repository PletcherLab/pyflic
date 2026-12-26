"""``pyflic run-qc``, ``pyflic run-analysis`` and ``pyflic report --json``.

Jobs with no dry run: each writes its results inside the folder it is given,
each time it runs, and says what it wrote.  Headless, on small synthetic
recordings; ``tests/test_run_jobs_ui.py`` holds them to the Hub's own
buttons.  The acceptance of the chat route's F3 on a copy of
``test_experiment_small`` is at the end, marked slow.
"""

from __future__ import annotations

import contextlib
import io
import json
import os
import stat
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml
from labkit.testing import chmod_refuses

from pyflic.base import jobs
from pyflic.base.project_jobs import project_create
from pyflic.base.run_jobs import (
    binsize_value,
    report_job,
    run_analysis_job,
    run_qc_job,
    snapshot,
)

_REPO = Path(__file__).resolve().parents[1]
PARAMS = {"feeding_threshold": 5, "feeding_minimum": 5, "tasting_minimum": 1,
          "tasting_maximum": 4, "feeding_event_link_gap": 2, "samples_per_second": 5,
          "correct_for_dual_feeding": False}
CHAMBERS = {1: "Ctrl", 2: "Ctrl", 3: "Exp", 4: "Exp", 5: "Ctrl", 6: "Exp"}
SLICES = {"early": {"start": 0, "end": 10}, "late": {"start": 10, "end": "end"}}


def write_csv(directory: Path, *, minutes: float = 20.0, seed: int = 1) -> None:
    """Five samples a second with a feeding bout on every well every minute."""
    n = int(minutes * 60 * 5)
    rng = np.random.default_rng(seed)
    cols: dict[str, object] = {"Sample": np.arange(1, n + 1), "Seconds": np.arange(n) / 5.0}
    for w in range(1, 13):
        sig = rng.normal(0.0, 0.3, size=n)
        for k in range(int(minutes)):
            start = 300 * k + 40 + (w * 7) % 30
            sig[start:start + 8] += 10.0 + rng.normal(0, 0.5, size=8)
        cols[f"W{w}"] = np.round(sig, 3)
    directory.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(cols).to_csv(directory / "DFM1_0.csv", index=False)


def design(**extra) -> dict:
    return {"transform_licks": False, "params": dict(PARAMS), "exclusion_group": "general",
            "well_names": {"A": "sucrose", "B": "yeast"},
            "experimental_design_factors": {"Treatment": ["Ctrl", "Exp"]},
            "slices": SLICES, **extra}


def standalone(root: Path, *, minutes: float = 20.0, **extra) -> Path:
    write_csv(root / "data", minutes=minutes)
    config = {"global": design(**extra), "dfms": [{"id": 1, "chambers": dict(CHAMBERS)}]}
    (root / "flic_config.yaml").write_text(yaml.safe_dump(config, sort_keys=False))
    return root


def project(root: Path, *, members=("long", "short"), **extra) -> Path:
    root.mkdir(parents=True)
    (root / "project.yaml").write_text(yaml.safe_dump(
        {"name": root.name, "design": {"global": design(**extra)}}, sort_keys=False))
    for n, name in enumerate(members):
        write_csv(root / name / "data", minutes=20.0 + 5 * n, seed=n + 1)
        (root / name / "flic_config.yaml").write_text(yaml.safe_dump(
            {"dfms": [{"id": 1, "chambers": dict(CHAMBERS)}]}, sort_keys=False))
    return root


def quiet(fn, *args, **kwargs):
    with contextlib.redirect_stdout(io.StringIO()):
        return fn(*args, **kwargs)


def outputs(folder: Path) -> dict[str, bytes | None]:
    """What a run left in *folder*: each file by its path inside it, and the
    bytes of each table (figures and PDFs carry their own time stamps)."""
    out: dict[str, bytes | None] = {}
    for path in sorted(folder.rglob("*")):
        rel = path.relative_to(folder).as_posix()
        if not path.is_file() or rel.startswith(".pyflic_cache") or "/.pyflic_cache/" in rel:
            continue
        out[rel] = path.read_bytes() if path.suffix == ".csv" else None
    return out


def assert_same_outputs(got: dict[str, bytes | None],
                        wanted: dict[str, bytes | None]) -> None:
    """The same files, and tables with the same numbers.  A recording read
    back from pyFLIC's ``.pyflic_cache`` (a CSV) can differ from one read
    fresh in a float's last digit, as the Hub's second load of it does: a
    table that is not byte for byte the same must be within 1e-12."""
    assert sorted(got) == sorted(wanted)
    for name, data in got.items():
        if data == wanted[name]:
            continue
        pd.testing.assert_frame_equal(pd.read_csv(io.BytesIO(data)),
                                      pd.read_csv(io.BytesIO(wanted[name])),
                                      check_exact=False, rtol=1e-12, atol=0, obj=name)


def errors(answer: dict) -> list[str]:
    return [p["message"] for p in answer["problems"] if p["level"] == "error"]


def longest_number_list(value) -> int:
    """The longest list of numbers anywhere in *value*: a signal would be one."""
    if isinstance(value, dict):
        return max((longest_number_list(v) for v in value.values()), default=0)
    if isinstance(value, list):
        here = len(value) if value and all(isinstance(v, (int, float)) for v in value) else 0
        return max([here, *(longest_number_list(v) for v in value)])
    return 0


@pytest.fixture
def read_only():
    made: list[Path] = []

    def make(folder: Path) -> Path:
        for path in [folder, *folder.rglob("*")]:
            path.chmod(path.stat().st_mode & ~(stat.S_IWUSR | stat.S_IWGRP | stat.S_IWOTH))
        made.append(folder)
        return folder

    yield make
    for folder in made:
        for path in [folder, *folder.rglob("*")]:
            path.chmod(path.stat().st_mode | stat.S_IWUSR)


# --------------------------------------------------------------------------- run-qc


def test_run_qc_says_what_qc_found_and_what_it_wrote(tmp_path):
    rec = standalone(tmp_path / "rec")
    (rec / "remove_chambers.csv").write_text("group,dfm,chambers\n")
    exclusions = (rec / "remove_chambers.csv").stat()
    outside = snapshot(tmp_path)
    answer = quiet(run_qc_job, rec)
    assert answer["ok"] and answer["dry_run"] is False and answer["cannot_write"] is None
    assert answer["problems"] == []
    result = answer["result"]
    assert result["kind"] == "experiment"
    assert [run["slice"] for run in result["runs"]] == [None, "early", "late"]
    assert result["runs"][0]["output_folder"] == str(rec / "qc")
    ran = [item["id"] for item in result["runs"][0]["ran"]]
    assert "integrity" in ran and "raw_signal" in ran
    assert all(item["why"] for item in result["runs"][0]["not_applicable"])
    [dfm] = result["dfms"]
    assert dfm["dfm_id"] == 1 and dfm["n_rawdata"] == 6000
    assert set(dfm) >= {"elapsed_minutes", "lost_records", "repeated_records",
                        "data_breaks_count", "restarts", "ceiling_wells"}
    ## wrote is every file that changed, and only those.
    after = snapshot(tmp_path)
    changed = sorted(p for p, seen in after.items() if outside.get(p) != seen)
    assert answer["wrote"] == changed
    assert all(p.startswith(str(rec) + os.sep) for p in changed)
    assert result["tables"] and result["figures"]
    ## It never writes exclusions.
    assert (rec / "remove_chambers.csv").stat().st_mtime_ns == exclusions.st_mtime_ns
    assert longest_number_list(answer) < 20


def test_run_qc_leaves_out_what_the_selection_leaves_out(tmp_path):
    rec = standalone(tmp_path / "rec", omit={"qc": ["raw_signal"], "slices": ["late"]})
    result = quiet(run_qc_job, rec)["result"]
    assert [run["slice"] for run in result["runs"]] == [None, "early"]
    assert [i["id"] for i in result["runs"][0]["left_out"]] == ["raw_signal"]
    assert not (rec / "qc" / "raw_signal").exists()


def test_run_qc_twice_gives_the_same_result(tmp_path):
    rec = standalone(tmp_path / "rec")
    first = quiet(run_qc_job, rec)
    tables = outputs(rec)
    second = quiet(run_qc_job, rec)
    assert second["result"] == first["result"]
    assert_same_outputs(outputs(rec), tables)


def test_on_a_project_run_qc_runs_each_member_as_a_project_script_does(tmp_path):
    from pyflic.base.project import Project
    from pyflic.base.script_editor.runner import run_experiment_script

    by_runner = project(tmp_path / "a" / "proj")
    by_job = project(tmp_path / "b" / "proj")
    runner = Project(by_runner)
    for name in runner.member_names:
        quiet(run_experiment_script, runner.load_member(name),
              {"name": "hub", "steps": [{"action": "run_qc"}]})
    answer = quiet(run_qc_job, by_job)
    assert answer["ok"], answer["problems"]
    assert [m["name"] for m in answer["result"]["members"]] == ["long", "short"]
    assert all(m["failed"] == [] and m["dfms"] for m in answer["result"]["members"])
    assert_same_outputs(outputs(by_job), outputs(by_runner))


# --------------------------------------------------------------------------- run-analysis


def test_run_analysis_lists_tables_figures_and_reports(tmp_path):
    rec = standalone(tmp_path / "rec")
    answer = quiet(run_analysis_job, rec, 10.0, binsize_given=True)
    assert answer["ok"], answer["problems"]
    result = answer["result"]
    assert result["binsize"] == 10.0
    assert str(rec / "analysis" / "feeding_summary.csv") in result["tables"]
    assert str(rec / "analysis" / "experiment_report.pdf") in result["reports"]
    assert result["figures"]
    binned = pd.read_csv(rec / "analysis" / "binned_feeding_summary.csv")
    assert binned.shape[0] > 0
    assert longest_number_list(answer) < 20
    ## Tables for people carry the byte-order mark, which Excel needs to read
    ## a µ or an é as written, and \n line ends on every system (2026-12-12).
    ## removed_chambers.csv, which other programs read as an exclusion file,
    ## has none.
    for table in result["tables"]:
        if table.endswith(".csv"):
            data = Path(table).read_bytes()
            marked = not table.endswith("removed_chambers.csv")
            assert data.startswith(b"\xef\xbb\xbf") is marked, table
            assert b"\r\n" not in data, table


def test_a_results_table_is_read_with_its_byte_order_mark_or_without(tmp_path):
    from pyflic.base.utils import read_result_csv, write_result_csv

    frame = pd.DataFrame({"Treatment": ["NA", "µM"], "Licks": [1, 2]})
    write_result_csv(frame, tmp_path / "with.csv", index=False)
    frame.to_csv(tmp_path / "without.csv", index=False)
    for name in ("with.csv", "without.csv"):
        back = read_result_csv(tmp_path / name, ("Treatment",))
        assert list(back.columns) == ["Treatment", "Licks"]
        assert list(back["Treatment"]) == ["NA", "µM"]


def test_on_a_project_run_analysis_analyzes_all_then_combines(tmp_path):
    proj = project(tmp_path / "proj")
    answer = quiet(run_analysis_job, proj, 30.0, binsize_given=True)
    assert answer["ok"], answer["problems"]
    result = answer["result"]
    assert [m["failed"] for m in result["members"]] == [[], []]
    assert [c["slice"] for c in result["combined"]] == [None, "early", "late"]
    assert str(proj / "analysis" / "proj_Summary.csv") in result["combined"][0]["written"]
    assert (proj / "analysis" / "proj_Summary.csv").read_bytes().startswith(b"\xef\xbb\xbf")
    assert any(p["where"] == "binsize" for p in answer["problems"])
    ## The Experiment as a factor, read from project.yaml (on, unstated),
    ## and what each Combined Analysis's tests found.
    assert result["experiment_factor"] is True
    found = result["combined"][0]["experiment"]
    assert set(found) == {"factor", "corrected", "effect_differs", "not_a_factor"}
    assert found["factor"] is True


def test_when_a_member_fails_the_combined_analysis_is_not_built(tmp_path):
    proj = project(tmp_path / "proj")
    (proj / "short" / "data" / "DFM1_0.csv").write_text("not,a\nrecording\n")
    answer = quiet(run_analysis_job, proj)
    assert not answer["ok"]
    assert "Combined Analysis was not built" in " ".join(errors(answer))
    assert any(p["where"] == "short" for p in answer["problems"])
    assert not (proj / "analysis" / "proj_Summary.csv").exists()


# --------------------------------------------------------------------------- report --json


def test_report_names_the_pdf_the_markdown_and_the_figures(tmp_path):
    rec = standalone(tmp_path / "rec")
    quiet(run_analysis_job, rec)
    answer = quiet(report_job, rec)
    assert answer["ok"], answer["problems"]
    result = answer["result"]
    assert result["pdf"] == str(rec / "analysis" / "experiment_report.pdf")
    assert result["markdown"] == str(rec / "analysis" / "experiment_report.md")
    assert result["figures_folder"] == str(rec / "analysis" / "experiment_report_figures")
    assert result["figures"] and all(Path(p).is_file() for p in result["figures"])
    assert result["pdf"] in answer["wrote"] and result["markdown"] in answer["wrote"]


def test_a_members_report_is_written_with_its_projects_design(tmp_path):
    """As run-analysis runs a member: through its Project, whose design is
    the authority, so the report agrees with the analysis already written."""
    filed = tmp_path / "filed"
    write_csv(filed / "runA" / "data")
    (filed / "runA" / "flic_config.yaml").write_text(yaml.safe_dump(
        {"global": design(), "dfms": [{"id": 1, "chambers": dict(CHAMBERS)}]},
        sort_keys=False))
    mine = tmp_path / "mine"
    made = project_create(mine, [str(filed / "runA")], yaml.safe_dump(
        {"design": {"global": {"constants": {"max_events_cutoff": 98765}}}}), commit=True)
    assert made["ok"], made["problems"]
    member = mine / "runA"
    assert quiet(run_analysis_job, member)["ok"]
    removed = (member / "analysis" / "removed_chambers.csv").read_bytes()
    report = member / "analysis" / "experiment_report.md"
    assert "98765" in report.read_text(encoding="utf-8")
    answer = quiet(report_job, member)
    assert answer["ok"], errors(answer)
    assert answer["result"]["kind"] == "member"
    assert answer["result"]["markdown"] == str(report)
    ## The Project's cutoff, as run-analysis's report has it.
    assert "98765" in report.read_text(encoding="utf-8")
    assert (member / "analysis" / "removed_chambers.csv").read_bytes() == removed
    ## pyflic report without --json writes the same.
    report.unlink()
    done = _run("report", str(member))
    assert done.returncode == 0, done.stderr[-2000:]
    assert "98765" in report.read_text(encoding="utf-8")


# --------------------------------------------------------------------------- refusals


def test_each_refuses_a_folder_it_cannot_run_on_in_words(tmp_path, read_only):
    loose = tmp_path / "loose"
    write_csv(loose)  # at the folder's top, as PyMCU leaves it
    plain = tmp_path / "plain"
    plain.mkdir()
    locked = read_only(standalone(tmp_path / "locked"))
    for job in (run_qc_job, run_analysis_job):
        assert "move-into-data" in errors(quiet(job, loose))[0]
        assert "describe set" in errors(quiet(job, plain))[0]
        assert "There is no folder" in errors(quiet(job, tmp_path / "none"))[0]
        if chmod_refuses():                    # Windows keeps no mode on a folder
            assert "cannot change" in errors(quiet(job, locked))[0]
    assert "neither a Project" in errors(quiet(report_job, plain))[0]
    assert not any(locked.rglob("qc"))


@pytest.mark.parametrize("value, ok", [("30", 30.0), ("0.5", 0.5), ("12.345", 12.35),
                                       ("600", 600.0), ("0.4", None), ("601", None),
                                       ("ten", None)])
def test_binsize_is_the_bin_size_box(value, ok):
    if ok is None:
        with pytest.raises(ValueError, match="--binsize"):
            binsize_value(value)
    else:
        assert binsize_value(value) == ok


def test_a_wrong_binsize_is_a_command_typed_wrongly(tmp_path, capsys):
    rec = standalone(tmp_path / "rec")
    assert jobs.main("run-analysis", [str(rec), "--binsize", "0"]) == 2
    err = capsys.readouterr().err
    assert "0.5 to 600" in err.splitlines()[-1]
    assert not (rec / "analysis").exists()


# --------------------------------------------------------------------------- recordings elsewhere


def test_on_a_project_of_recordings_elsewhere_every_job_works_and_they_stay(tmp_path,
                                                                           read_only):
    filed = tmp_path / "filed"
    for n, name in enumerate(("runA", "runB")):
        write_csv(filed / name / "data", seed=n + 1)
        (filed / name / "flic_config.yaml").write_text(yaml.safe_dump(
            {"global": design(), "dfms": [{"id": 1, "chambers": dict(CHAMBERS)}]},
            sort_keys=False))
    read_only(filed)
    before = snapshot(filed)
    mine = tmp_path / "mine"
    made = project_create(mine, [str(filed / "runA"), str(filed / "runB")], commit=True)
    assert made["ok"], made["problems"]
    for job in (run_qc_job, run_analysis_job, report_job):
        answer = quiet(job, mine)
        assert answer["ok"], (job.__name__, errors(answer))
        assert all(p.startswith(str(mine) + os.sep) for p in answer["wrote"])
        if job is not run_qc_job:
            ## project create wrote the option, on, as the dialog does.
            assert answer["result"]["experiment_factor"] is True
    for job in (run_qc_job, run_analysis_job):
        answer = quiet(job, mine / "runA")
        assert answer["ok"] and answer["result"]["kind"] == "member", errors(answer)
    assert (mine / "runA" / "qc" / "integrity").is_dir()
    assert (mine / "runA" / "analysis" / "feeding_summary.csv").is_file()
    assert snapshot(filed) == before


# --------------------------------------------------------------------------- shortcuts (symlinks)


def _linked_project(root: Path) -> tuple[Path, Path]:
    """A Project whose members are shortcuts to recordings in another folder."""
    store = root / "store"
    for n, name in enumerate(("runA", "runB")):
        write_csv(store / name / "data", seed=n + 1)
        (store / name / "flic_config.yaml").write_text(yaml.safe_dump(
            {"dfms": [{"id": 1, "chambers": dict(CHAMBERS)}]}, sort_keys=False))
    proj = root / "PS"
    proj.mkdir()
    (proj / "project.yaml").write_text(yaml.safe_dump(
        {"name": "PS", "design": {"global": design()}}, sort_keys=False))
    (proj / "rep1").symlink_to(store / "runA", target_is_directory=True)
    (proj / "rep2").symlink_to(store / "runB", target_is_directory=True)
    return proj, store


def test_a_member_linked_from_outside_the_project_is_refused_and_nothing_written(needs_symlinks,
                                                                                 tmp_path):
    proj, store = _linked_project(tmp_path)
    before = snapshot(store)
    for job in (run_qc_job, run_analysis_job, report_job):
        for target in (proj, proj / "rep1"):
            answer = quiet(job, target)
            assert not answer["ok"], (job.__name__, target)
            said = " ".join(errors(answer))
            assert "shortcut (symlink)" in said and str(store / "runA") in said, said
            assert answer["wrote"] == []
    assert snapshot(store) == before


def test_wrote_names_each_file_where_it_is_and_flags_one_written_outside(needs_symlinks,
                                                                         tmp_path):
    rec = standalone(tmp_path / "real" / "rec")
    link = tmp_path / "link"
    link.symlink_to(tmp_path / "real", target_is_directory=True)
    answer = quiet(run_qc_job, link / "rec")
    assert answer["ok"], errors(answer)
    assert answer["wrote"] and all(p.startswith(str(rec) + os.sep) for p in answer["wrote"])
    ## A folder deep in qc/ that leads elsewhere: what is written there is
    ## named where it is, and the run is not ok.
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    integrity = rec / "qc" / "integrity"
    for path in sorted(integrity.rglob("*"), reverse=True):
        path.unlink() if path.is_file() else path.rmdir()
    integrity.rmdir()
    integrity.symlink_to(elsewhere, target_is_directory=True)
    answer = quiet(run_qc_job, rec)
    assert not answer["ok"]
    outside = [p for p in answer["wrote"] if p.startswith(str(elsewhere) + os.sep)]
    assert outside and any("outside" in e and str(rec) in e for e in errors(answer))


def test_an_output_folder_linked_outside_is_refused_before_anything_is_written(needs_symlinks,
                                                                               tmp_path):
    rec = standalone(tmp_path / "rec")
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    (rec / "analysis").symlink_to(elsewhere, target_is_directory=True)
    answer = quiet(run_analysis_job, rec)
    assert not answer["ok"] and answer["wrote"] == []
    assert "analysis is a shortcut (symlink)" in " ".join(errors(answer))
    assert not any(elsewhere.iterdir()) and not (rec / "qc").exists()


# --------------------------------------------------------------------------- the command line


def _run(*args: str) -> subprocess.CompletedProcess:
    env = {**os.environ, "PYTHONDONTWRITEBYTECODE": "1"}
    env.pop("LABHUB_PERSON", None)
    return subprocess.run([sys.executable, "-m", "pyflic", *args], cwd=_REPO, env=env,
                          capture_output=True, text=True, timeout=600)


def test_the_command_prints_only_the_answer_and_its_progress_on_stderr(tmp_path):
    rec = standalone(tmp_path / "rec")
    done = _run("run-qc", str(rec), "--person=scott")
    assert done.returncode == 0, done.stderr
    answer = json.loads(done.stdout)
    assert answer["result"]["person"] == "scott" and answer["app"]["name"] == "pyFLIC"
    assert list(answer)[:3] == ["ok", "dry_run", "cannot_write"]
    assert "Run QC complete" in done.stderr
    done.stdout.encode("ascii")
    ## Without --json, pyflic report is as it was: one line naming the PDF.
    done = _run("report", str(rec))
    assert done.returncode == 0 and done.stdout.splitlines()[-1] == (
        f"wrote {rec / 'analysis' / 'experiment_report.pdf'}")


def test_a_run_of_each_job_imports_no_qt(tmp_path):
    """Run, not only imported: nothing on the way pulls in Qt."""
    rec = standalone(tmp_path / "study" / "rec")
    code = (
        "import contextlib, io, sys\n"
        "from pyflic.base.run_jobs import report_job, run_analysis_job, run_qc_job\n"
        "from pyflic.base.project_jobs import project_create, project_init\n"
        f"study, rec, mine = {[str(p) for p in (rec.parent, rec, tmp_path / 'mine')]!r}\n"
        "with contextlib.redirect_stdout(io.StringIO()):\n"
        "    answers = [run_qc_job(rec), run_analysis_job(rec), report_job(rec),\n"
        "               project_init(study),\n"
        "               project_create(mine, [rec], commit=True)]\n"
        "assert all(a['ok'] for a in answers), [a['problems'] for a in answers]\n"
        "bad = [m for m in sys.modules if m.split('.')[0] in ('PyQt6', 'PySide6', 'qtpy')]\n"
        "sys.exit(f'Qt imported: {bad}' if bad else 0)\n")
    env = {**os.environ, "PYTHONDONTWRITEBYTECODE": "1"}
    env.pop("QT_QPA_PLATFORM", None)
    done = subprocess.run([sys.executable, "-c", code], cwd=_REPO, env=env,
                          capture_output=True, text=True, timeout=600)
    assert done.returncode == 0, done.stderr[-2000:]


@pytest.mark.parametrize("command, first", [
    ("run-qc", "usage: pyflic run-qc"),
    ("run-analysis", "usage: pyflic run-analysis"),
    ("report", "usage: pyflic report"),
])
def test_each_command_says_what_it_does(command, first):
    done = _run(command, "--help")
    assert done.returncode == 0 and done.stdout.startswith(first)
    for part in ("What it is for:", "What it needs:", "no dry run", "LABHUB_PERSON",
                 "result holds:"):
        assert part in done.stdout, part


def test_the_manifests_help_is_each_commands_first_words():
    """Each Job in labapp.toml runs a command whose --help says it, and names
    only options that command takes."""
    import tomllib

    manifest = tomllib.loads((_REPO / "labapp.toml").read_text(encoding="utf-8"))
    commands = {"describe-set": "describe set", "move-into-data": "move-into-data",
                "run-qc": "run-qc", "run-analysis": "run-analysis",
                "project-init": "project init", "project-create": "project create",
                "report": "report"}
    assert set(manifest["jobs"]) == set(commands)
    for name, job in manifest["jobs"].items():
        command = commands[name]
        takes, flags = jobs._OPTIONS[command]
        for arg in job["run"][1 + len(command.split()):]:
            option = arg.split("=", 1)[0]
            if option.startswith("--"):
                assert option in takes or option in flags or option == "--person", (name, arg)
        if job.get("commit"):
            assert job["commit"] in flags
        for value in job.get("values", {}).values():
            if value["kind"] == "flag":
                assert value["option"] in flags
        assert jobs.HELP[command].startswith(f"usage: pyflic {command}")


# --------------------------------------------------------------------------- test_experiment_small


def _small(tmp_path: Path) -> Path:
    found = _REPO.parent.parent / "test_experiment_small"
    if not (found / "flic_config.yaml").is_file():
        found = _REPO / "test_experiment_small"
    if not (found / "flic_config.yaml").is_file():
        pytest.skip("test_experiment_small is not beside this clone")
    copy = tmp_path / "test_experiment_small"
    copy.mkdir(parents=True)
    (copy / "flic_config.yaml").write_bytes((found / "flic_config.yaml").read_bytes())
    (copy / "data").mkdir()
    for csv in (found / "data").iterdir():
        if csv.is_file():
            (copy / "data" / csv.name).write_bytes(csv.read_bytes())
    return copy


@pytest.mark.slow
def test_on_test_experiment_small_each_job_runs_twice_alike_and_writes_only_there(tmp_path):
    rec = _small(tmp_path)
    outside = snapshot(tmp_path)
    first = {job: quiet(job, rec) for job in (run_qc_job, run_analysis_job, report_job)}
    for job, answer in first.items():
        assert answer["ok"], (job.__name__, errors(answer))
        assert longest_number_list(answer) < 20
    ## The recording's config names DFMs 1 to 8; its data holds 1 and 2.
    assert [d["dfm_id"] for d in first[run_qc_job]["result"]["dfms"]] == [1, 2]
    assert any("[3, 4, 5, 6, 7, 8]" in p["message"]
               for p in first[run_qc_job]["problems"])
    changed = [p for p, seen in snapshot(tmp_path).items() if outside.get(p) != seen]
    assert changed and all(p.startswith(str(rec) + os.sep) for p in changed)
    tables = outputs(rec)
    for job in (run_qc_job, run_analysis_job, report_job):
        again = quiet(job, rec)
        assert again["result"] == first[job]["result"]
    assert_same_outputs(outputs(rec), tables)


# --------------------------------------------------------------------------- the AI narrative

NARRATIVE = "A saved narrative the report must carry: marker 4417."


def _with_narrative(root: Path) -> Path:
    """*root*, a Project combined, with a saved AI narrative beside its
    Combined Analysis (written by hand: no provider is asked)."""
    from pyflic.base.ai import narrative_path
    from pyflic.base.project import Project

    proj = Project(str(root))
    assert quiet(proj.run_all, make_reports=False) == []
    quiet(proj.build_combined_analysis)
    path = Path(narrative_path(proj))
    path.write_text(NARRATIVE + "\n", encoding="utf-8")
    return path


def test_the_report_job_puts_a_saved_narrative_into_the_project_report(tmp_path):
    """The Lab Hub's APP_FAULTS_PLAN, decision 8: ai/__init__.py says the
    report embeds the narrative while its file exists."""
    root = project(tmp_path / "P")
    _with_narrative(root)
    answer = quiet(report_job, root)
    assert answer["ok"], errors(answer)
    text = Path(answer["result"]["markdown"]).read_text(encoding="utf-8")
    assert NARRATIVE in text and "AI summary" in text


def test_pyflic_report_puts_a_saved_narrative_into_the_project_report(tmp_path):
    root = project(tmp_path / "P")
    _with_narrative(root)
    done = _run("report", str(root))
    assert done.returncode == 0, done.stderr[-2000:]
    text = (root / "P_report.md").read_text(encoding="utf-8")
    assert NARRATIVE in text


def test_a_project_report_without_a_narrative_has_no_ai_summary(tmp_path):
    root = project(tmp_path / "P")
    path = _with_narrative(root)
    path.unlink()
    answer = quiet(report_job, root)
    assert answer["ok"], errors(answer)
    assert "AI summary" not in Path(answer["result"]["markdown"]).read_text(encoding="utf-8")
