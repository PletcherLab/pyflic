"""Executor for **Project Scripts**.

Mirrors the Experiment-level runner one level up.  Every action here is a
project-level action; the only step that reaches down a level is
``run_in_experiments``, which is the sole bridge between the two registries
(ADR-0005/0006).
"""

from __future__ import annotations

import os

from .project_actions import PROJECT_ACTIONS_BY_NAME, PROJECT_REGISTRY


def _as_list(value) -> list[str]:
    """A list setting as names: text split on commas, a list, or one name
    or number (``only: 5`` is member ``5``, never ``int`` iterated)."""
    if value is None:
        return []
    if isinstance(value, str):
        return [v.strip() for v in value.split(",") if v.strip()]
    if isinstance(value, (list, tuple, set)):
        return [str(v).strip() for v in value if str(v).strip()]
    return [str(value).strip()] if str(value).strip() else []


def validate_project_script(project, script: dict) -> list[str]:
    """Problems with *script* before running it, as human-readable lines.

    Pre-run validation exists so an overnight Batch Run fails on a typo in the
    first second rather than after the third member's analysis.  It checks
    what :func:`~.actions.script_problems` checks of any script (a step or a
    setting the catalogue does not know, a value of the wrong kind or out of
    its choices, a required value left out, a step that is not a mapping, a
    script with no steps), a second Project Script of the same name, and what
    each ``run_in_experiments`` step will run: the Experiment Script it names
    is found and passes :func:`~.runner.validate_experiment_script`, in the
    Project's ``experiment_scripts:`` or in each member's own ``scripts:``.
    """
    from .actions import script_problems

    def elsewhere(name: str) -> str:
        if name in _experiment_action_names():
            return (" — that is an experiment-level action; run it through "
                    "run_in_experiments")
        return ""

    problems = script_problems(script, PROJECT_REGISTRY, unknown_hint=elsewhere)
    if project is not None and isinstance(script, dict):
        problems += _same_name(script, getattr(project, "scripts", None) or [],
                               "project.yaml holds {n} Project Scripts named "
                               "'{name}': only the first can run; rename the others")
    if not isinstance(script, dict) or not isinstance(script.get("steps"), (list, tuple)):
        return problems
    for index, step in enumerate(script["steps"], start=1):
        if (isinstance(step, dict) and PROJECT_REGISTRY.action_name(step) == "run_in_experiments"
                and project is not None):
            problems += [f"step {index}: {problem}" for problem in _bridge_problems(project, step)]
    return problems


def _same_name(script: dict, scripts, message: str) -> list[str]:
    """*message* when *script* is one of *scripts* and shares its name with
    another: ``find_script`` returns the first, so the others never run."""
    name = script.get("name")
    if not name or not any(other is script for other in scripts):
        return []
    n = sum(1 for other in scripts if isinstance(other, dict) and other.get("name") == name)
    return [message.format(n=n, name=name)] if n > 1 else []


def _bridge_problems(project, step: dict) -> list[str]:
    """What a ``run_in_experiments`` *step* would refuse in the members: the
    Experiment Script it names is found nowhere, has a problem of its own, or
    shares its name; ``only`` names a member that is not there."""
    from .runner import validate_experiment_script

    problems: list[str] = []
    name = str(step.get("script") or "").strip()
    only = _as_list(step.get("only"))
    if name:
        central = project.find_experiment_script(name)
        if central is not None:
            problems += _same_name(central, getattr(project, "experiment_scripts", None) or [],
                                   "experiment_scripts: holds {n} Experiment Scripts "
                                   "named '{name}': only the first can run; rename "
                                   "the others")
            problems += [f"Experiment Script '{name}': {problem}"
                         for problem in validate_experiment_script(central)]
        else:
            members = only or list(project.member_names)
            found = False
            for member in members:
                own = _member_script(project, member, name)
                if own is None:
                    continue
                found = True
                problems += [f"Experiment Script '{name}' of member {member}: {problem}"
                             for problem in validate_experiment_script(own)]
            if not found:
                problems.append(
                    f"no Experiment Script named '{name}' in the project's "
                    f"experiment_scripts: or in any member's scripts:")
    for member in only:
        if member not in project.member_names:
            problems.append(f"'only' names member '{member}', which is not in "
                            f"this project")
    return problems


def _experiment_action_names() -> set[str]:
    from .actions import ACTIONS

    return {a.action for a in ACTIONS}


def _member_script(project, member: str, name: str) -> dict | None:
    for script in (project.configs.get(member, {}).get("scripts") or []):
        if isinstance(script, dict) and script.get("name") == name:
            return script
    return None


def run_project_script(project, script: dict, log=print) -> dict:
    """Run *script* against *project*.  Returns a per-step outcome summary.

    A step that fails raises, after logging, and the steps after it do not
    run: ``run_in_experiments`` and ``run_all_analyses`` run every member
    first, then fail naming the members that failed, so a Batch Run counts
    the Project as failed (the Lab Hub's batch plan, decision 2)."""
    problems = validate_project_script(project, script)
    if problems:
        name = script.get("name") if isinstance(script, dict) else None
        raise ValueError("Project Script '"
                         + str(name or "?")
                         + "' is not runnable:\n  - " + "\n  - ".join(problems))

    outcomes: list[dict] = []
    for index, step in enumerate(script.get("steps") or [], start=1):
        action = PROJECT_REGISTRY.action_name(step)
        label = PROJECT_ACTIONS_BY_NAME[action].label
        log(f"[{index}] {label}")
        try:
            _dispatch(project, action, step, log)
            outcomes.append({"step": index, "action": action, "ok": True})
        except Exception as err:  # noqa: BLE001
            outcomes.append({"step": index, "action": action, "ok": False,
                             "error": f"{type(err).__name__}: {err}"})
            raise
    return {"script": script.get("name"), "steps": outcomes}


def _dispatch(project, action: str, step: dict, log) -> None:
    if action == "validate_design":
        ## Loading the Project already validated; re-reading it here is what
        ## makes the step fail *early* if the yaml changed under a long run.
        from ..project import Project

        fresh = Project(project.project_directory)
        log(f"    design OK — {len(fresh.member_names)} member(s)")
        for warning in fresh.warnings:
            log(f"    note: {warning}")
        return

    if action == "run_in_experiments":
        name = str(step.get("script")).strip()
        only = _as_list(step.get("only"))
        targets = only or list(project.member_names)
        central = project.find_experiment_script(name)
        ## Every member runs, whatever happens in one; the step then fails
        ## naming those that did not complete, so the Project is not counted
        ## a success (the batch audit's D3).
        failures: list[str] = []
        for member in targets:
            recipe = central or _member_script(project, member, name)
            if recipe is None:
                log(f"    [{member}] no script '{name}' — skipped")
                failures.append(f"{member}: no script '{name}'")
                continue
            try:
                _run_experiment_script(project, member, recipe, log)
            except Exception as err:  # noqa: BLE001
                failures.append(f"{member}: {type(err).__name__}: {err}")
                log(f"    [{member}] FAILED: {type(err).__name__}: {err}")
        log(f"    {len(targets) - len(failures)}/{len(targets)} member(s) ok")
        if failures:
            raise RuntimeError(
                f"{len(failures)} member(s) failed: " + "; ".join(failures))
        return

    if action == "run_all_analyses":
        failures = project.run_all(
            ## Reports by default, as the Hub's Analyze all (D7).
            make_reports=_flag(step, "reports", True),
            skip_analyzed=_flag(step, "skip_analyzed", False),
            log=lambda m: log(f"    {m}"))
        if failures:
            raise RuntimeError(
                f"{len(failures)} member(s) failed: " + "; ".join(failures))
        return

    if action == "build_combined_analysis":
        ## The whole recording's, then every Slice's (ADR-0020).
        results = project.build_all_combined_analyses(log=lambda m: log(f"    {m}"))
        for name, result in results.items():
            where = "" if name is None else f"slices/{name}/: "
            for path in result["written"]:
                log(f"    {where}wrote {os.path.basename(path)}")
            if result["missing"]:
                log(f"    {where}omitted (no saved analysis): "
                    f"{', '.join(result['missing'])}")
            if result.get("not_covered"):
                log(f"    {where}left out (do not cover the Slice): "
                    f"{', '.join(result['not_covered'])}")
        return

    if action == "project_report":
        from ..project_report import write_all_project_reports

        for path in write_all_project_reports(
                project, ai_summary=_flag(step, "ai_summary", False), log=log):
            log(f"    wrote {os.path.relpath(path, project.project_directory)}")
        return

    if action == "render_publication_figures":
        from .. import pubfigures

        ## As the Hub's Render figures: every figure the data supports, from
        ## its Spec in plot_specs.yaml or its default (D8).  render_all skips
        ## a figure with no data, with a line.
        if not os.path.isfile(os.path.join(project.project_directory,
                                           pubfigures.SPECS_FILENAME)):
            log("    no plot_specs.yaml: drawing every figure from its default")
        written = pubfigures.render_all(
            project, fmt=str(step.get("format") or "svg"),
            only=_as_list(step.get("only")) or None, log=log)
        log(f"    {len(written)} figure(s) written")
        return

    if action == "generate_ai_narrative":
        from ..ai import generate_project_narrative

        path = generate_project_narrative(
            project, provider=str(step.get("provider") or "anthropic"))
        log(f"    wrote {os.path.basename(path)}")
        return

    raise ValueError(f"Unhandled project action '{action}'")


def _flag(step: dict, key: str, default: bool) -> bool:
    """A yes/no setting, *default* when left out or blank."""
    from .actions import is_blank

    value = step.get(key)
    return default if is_blank(value) else bool(value)


def _run_experiment_script(project, member: str, recipe: dict, log) -> None:
    """Run one Experiment Script inside one Member.

    Goes through the Project so the Member loads with the Design's
    ``global:`` inherited and per-DFM overrides restricted.
    """
    from .runner import run_experiment_script

    log(f"    [{member}] {recipe.get('name')}")
    exp = project.load_member(member)
    run_experiment_script(exp, recipe, log=lambda m: log(f"      [{member}] {m}"))
