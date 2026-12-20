"""Tests for the migration checks — the whole crossing, since there is no tool."""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml

from pyflic.base.migration_lint import check_directory, check_tree


def _experiment(root: Path, config: dict, name: str = "flic_config.yaml") -> Path:
    root.mkdir(parents=True, exist_ok=True)
    (root / name).write_text(yaml.safe_dump(config), encoding="utf-8")
    return root


def _messages(issues) -> str:
    return "\n".join(f"{i.severity}: {i.message} | {i.fix}" for i in issues)


def test_retired_experiment_type_names_the_replacement(tmp_path: Path):
    root = _experiment(tmp_path / "exp", {
        "global": {"experiment_type": "two_well",
                   "params": {"chamber_size": 2}},
        "dfms": []})
    text = _messages(check_directory(root))
    assert "no longer an experiment type" in text
    assert "chamber_layout: two_well" in text


def test_chamber_size_on_an_untyped_config_suggests_the_layout(tmp_path: Path):
    root = _experiment(tmp_path / "exp", {
        "global": {"params": {"chamber_size": 1}}, "dfms": []})
    text = _messages(check_directory(root))
    assert "chamber_layout: single_well" in text


def test_typed_config_stating_an_owned_key_is_an_error(tmp_path: Path):
    root = _experiment(tmp_path / "exp", {
        "global": {"experiment_type": "Hedonic",
                   "well_names": {"A": "S5", "B": "S5Y5"},
                   "params": {"chamber_size": 2}},
        "dfms": []})
    issues = check_directory(root)
    assert any(i.severity == "error" and "chamber_size" in i.message
               for i in issues)


def test_multiple_config_yamls_are_an_error_that_refuses_to_guess(tmp_path: Path):
    root = tmp_path / "exp"
    _experiment(root, {"global": {}, "dfms": []})
    _experiment(root, {"global": {}, "dfms": []}, name="variant_b.yaml")
    issues = check_directory(root)
    text = _messages(issues)
    assert any(i.severity == "error" for i in issues)
    assert "exactly one" in text
    assert "cannot be automated" in text


def test_the_file_a_mac_leaves_beside_the_config_is_no_second_config(tmp_path: Path):
    """A Mac writing to a share or a USB drive leaves an AppleDouble
    ``._flic_config.yaml`` beside the config, which Windows and Linux list."""
    root = _experiment(tmp_path / "exp", {"global": {}, "dfms": []})
    (root / "._flic_config.yaml").write_bytes(b"\x00\x05\x16\x07\x00\x02\x00\x00Mac OS X")
    assert "exactly one" not in _messages(check_directory(root))


def test_a_differently_named_single_config_is_an_error(tmp_path: Path):
    root = _experiment(tmp_path / "exp", {"global": {}, "dfms": []},
                       name="my_config.yaml")
    text = _messages(check_directory(root))
    assert "rename it to flic_config.yaml" in text


def test_orphaned_results_directories_are_reported_never_deleted(tmp_path: Path):
    root = _experiment(tmp_path / "exp", {"global": {}, "dfms": []})
    (root / "flic_config_results").mkdir()
    (root / "analysis_0_360").mkdir()
    text = _messages(check_directory(root))
    assert "flic_config_results/" in text
    assert "analysis_0_360/" in text
    assert "never touch it" in text
    # Nothing was removed.
    assert (root / "flic_config_results").is_dir()
    assert (root / "analysis_0_360").is_dir()


def test_windowed_output_points_at_facets(tmp_path: Path):
    root = _experiment(tmp_path / "exp", {"global": {}, "dfms": []})
    (root / "qc_0_360").mkdir()
    assert "facet_cutoffs" in _messages(check_directory(root))


def test_experiment_script_named_batch_is_flagged(tmp_path: Path):
    root = _experiment(tmp_path / "exp", {
        "global": {}, "dfms": [],
        "scripts": [{"name": "batch", "steps": []}]})
    text = _messages(check_directory(root))
    assert "no longer has special meaning" in text


def test_analysis_override_inside_a_project_is_an_error(tmp_path: Path):
    root = tmp_path / "proj"
    (root).mkdir()
    (root / "project.yaml").write_text(yaml.safe_dump(
        {"name": "p", "design": {"global": {"params": {"feeding_threshold": 20}}}}),
        encoding="utf-8")
    _experiment(root / "rep1", {
        "dfms": [{"id": 1, "params": {"feeding_threshold": 33}}]})
    issues = check_tree(root)
    assert any(i.severity == "error" and "feeding_threshold" in i.message
               for i in issues)


def test_physical_override_inside_a_project_is_fine(tmp_path: Path):
    root = tmp_path / "proj"
    (root).mkdir()
    (root / "project.yaml").write_text(yaml.safe_dump(
        {"name": "p", "design": {"global": {"params": {"feeding_threshold": 20}}}}),
        encoding="utf-8")
    _experiment(root / "rep1", {
        "dfms": [{"id": 1, "params": {"pi_direction": "left"}}]})
    assert not any(i.severity == "error" for i in check_tree(root))


def test_a_project_without_a_design_is_warned(tmp_path: Path):
    root = tmp_path / "proj"
    (root).mkdir()
    (root / "project.yaml").write_text(yaml.safe_dump({"name": "p"}),
                                       encoding="utf-8")
    assert "no design.global" in _messages(check_tree(root))


def test_check_tree_descends_a_batch(tmp_path: Path):
    batch = tmp_path / "batch"
    project = batch / "proj"
    project.mkdir(parents=True)
    (project / "project.yaml").write_text(yaml.safe_dump({"name": "p"}),
                                          encoding="utf-8")
    _experiment(project / "rep1", {"dfms": []})
    assert check_tree(batch)          # found the project below


# A config the schema linter already calls wrong (``global: must be a
# mapping``) does not stop the migration checks: they read what they can and
# report the rest, so ``pyflic lint`` gives every finding, not a traceback.
WRONG_SHAPES = {
    "global: a list": {"global": [{"experiment_type": "Hedonic"}], "dfms": []},
    "global: a word": {"global": "two_well", "dfms": []},
    "the whole file a list": [{"global": {}}],
    "params: a list": {"global": {"params": [1, 2]}, "dfms": []},
    "chamber_size: a word": {"global": {"params": {"chamber_size": "two"}}, "dfms": []},
    "dfms: a word": {"global": {}, "dfms": "all"},
    "scripts: a mapping": {"global": {}, "dfms": [], "scripts": {"name": "batch"}},
    "a script's steps: a word": {"global": {}, "dfms": [],
                                 "scripts": [{"name": "s", "steps": "all"}]},
}


@pytest.mark.parametrize("config", WRONG_SHAPES.values(), ids=list(WRONG_SHAPES))
def test_a_config_of_the_wrong_shape_does_not_stop_the_checks(tmp_path: Path, config):
    root = _experiment(tmp_path / "exp", config)
    (root / "old_results").mkdir()
    issues = check_tree(root)
    assert "old_results/ is an orphaned output directory" in _messages(issues)


@pytest.mark.parametrize("member", [
    {"global": [1], "dfms": [{"id": 1, "params": [1]}]},
    {"dfms": [{"id": 1, "params": "fast"}]},
], ids=["global: a list", "a DFM's params: a word"])
@pytest.mark.parametrize("project", [
    {"name": "p", "design": [1]},
    {"name": "p", "design": {"global": [1]}},
    {"name": "p", "experiment_scripts": {"name": "s"}},
    ["p"],
], ids=["design: a list", "design.global: a list", "experiment_scripts: a mapping",
        "the whole file a list"])
def test_a_project_of_the_wrong_shape_does_not_stop_the_checks(tmp_path: Path, project,
                                                                member):
    root = tmp_path / "proj"
    root.mkdir()
    (root / "project.yaml").write_text(yaml.safe_dump(project), encoding="utf-8")
    _experiment(root / "rep1", member)
    (root / "rep1" / "old_results").mkdir()
    assert "old_results/ is an orphaned output directory" in _messages(check_tree(root))



# ---------------------------------------------------------------------------
# Scripts: what a run would refuse, lint says first (the Lab Hub's batch plan,
# decision 3; pyFLIC's D14).  Every finding is an error, since the run refuses
# the whole script before its first step.
# ---------------------------------------------------------------------------

def _project_with_scripts(root: Path, *, member_scripts=None, **meta) -> Path:
    root.mkdir(parents=True)
    (root / "project.yaml").write_text(yaml.safe_dump(
        {"name": "p", "design": {"global": {"chamber_layout": "two_well"}}, **meta}),
        encoding="utf-8")
    config = {"dfms": [{"id": 1, "chambers": {1: "Ctrl"}}]}
    if member_scripts is not None:
        config["scripts"] = member_scripts
    _experiment(root / "rep1", config)
    return root


def _script_errors(issues) -> list:
    return [i for i in issues if i.severity == "error" and "script" in i.message.lower()]


def test_a_mistyped_step_in_a_members_script_is_an_error(tmp_path: Path):
    root = _experiment(tmp_path / "exp", {"dfms": [], "scripts": [
        {"name": "std", "steps": [{"action": "load"}, {"action": "basic_analysys"}]}]})
    found = _script_errors(check_directory(root))
    assert len(found) == 1
    assert "'std'" in found[0].message and "step 2" in found[0].message
    assert "basic_analysys" in found[0].message and "basic_analysis" in found[0].message
    assert found[0].path == str(root / "flic_config.yaml")


def test_each_problem_of_a_script_is_its_own_finding(tmp_path: Path):
    root = _experiment(tmp_path / "exp", {"dfms": [], "scripts": [
        {"name": "std", "steps": [{"action": "binned_csv", "bin_size": 5},
                                  {"action": "plot_binned", "mode": "sum"}]},
        {"name": "empty"}]})
    text = _messages(_script_errors(check_directory(root)))
    assert "bin_size" in text and "mode" in text and "'empty'" in text
    assert len(_script_errors(check_directory(root))) == 3


def test_the_projects_scripts_are_checked_at_their_own_level(tmp_path: Path):
    root = _project_with_scripts(
        tmp_path / "proj",
        experiment_scripts=[{"name": "central", "steps": [{"action": "feeding_cvs"}]}],
        scripts=[{"name": "batch", "steps": [{"action": "run_all_analyses",
                                              "report": True},
                                             {"action": "basic_analysis"}]}])
    found = _script_errors(check_tree(root))
    text = _messages(found)
    assert "'central'" in text and "feeding_cvs" in text
    assert "'batch'" in text and "report" in text
    assert "experiment-level action" in text
    assert all(i.path == str(root / "project.yaml") for i in found)


def test_two_scripts_of_one_name_are_an_error(tmp_path: Path):
    root = _project_with_scripts(
        tmp_path / "proj",
        scripts=[{"name": "batch", "steps": [{"action": "validate_design"}]},
                 {"name": "batch", "steps": [{"action": "project_report"}]}])
    assert "2 Project Scripts named 'batch'" in _messages(_script_errors(check_tree(root)))


def test_scripts_that_run_are_not_findings(tmp_path: Path):
    example = Path(__file__).resolve().parents[1] / "examples" / "flic_config.yaml"
    root = tmp_path / "exp"
    root.mkdir()
    (root / "flic_config.yaml").write_text(example.read_text(encoding="utf-8"),
                                           encoding="utf-8")
    assert _script_errors(check_directory(root)) == []
    project = _project_with_scripts(
        tmp_path / "proj",
        member_scripts=[{"name": "own", "steps": [{"action": "feeding_csv", "start": 0,
                                                   "end": 60}]}],
        experiment_scripts=[{"name": "central", "steps": [{"action": "light_summary",
                                                           "slice": "early"}]}])
    assert _script_errors(check_tree(project)) == []
