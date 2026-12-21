"""Action catalogue for **Project Scripts** (ADR-0005/0006).

A Project Script is a saved step list of project-level actions, stored in
``project.yaml`` under ``scripts:``.  It has the same shape and the same visual
editor as an Experiment Script but a **separate action registry** — the levels
cannot mix.  The only bridge is ``run_in_experiments``, which runs a named
Experiment Script in every Member.

There is no third (Batch) script level: what a Batch Run executes IS a Project
Script, named by ``batch.yaml``'s ``script:`` key.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

from ..project import default_project_script  # noqa: F401 - importable from here too
## Qt-free: lint (a Lookup) and a headless Batch Run read the catalogue.
## The windows that draw it import pyFLIC's choices for the UI kit
## (``pyflic.base.ui``) themselves.
from labkit.ui.theme import Category
## A Project action's parameters are the catalogue's kind: none has a unit,
## a box that leaves it unset, or a default derived from another.
from .actions import Param, Registry


@dataclass(frozen=True)
class ProjectAction:
    action: str
    label: str
    blurb: str
    icon: str
    category: Category
    produces: Literal["figure", "csv", "pdf", "none"]
    params: list[Param] = field(default_factory=list)
    notes: str = ""
    #: A project action runs on any Project, so the editor dims none.
    requires: None = None


PROJECT_ACTIONS: list[ProjectAction] = [
    ProjectAction(
        action="validate_design",
        label="Validate design",
        blurb="Check every member against the project design",
        icon="basic", category=Category.LOAD, produces="none",
        notes="Fails the script when a member contradicts the design. "
              "Loading the Project already performs this check, so a script "
              "only needs the step to fail *early*, before an expensive run.",
    ),
    ProjectAction(
        action="run_in_experiments",
        label="Run script in members",
        blurb="The only bridge from project level to experiment level",
        icon="scripts", category=Category.SCRIPTS, produces="none",
        params=[
            Param(key="script", label="Experiment Script name", type="string",
                  note="Resolved project-first: the Project's "
                       "experiment_scripts: section, then each member's own "
                       "scripts:.",
                  required=True),
            Param(key="only", label="Only these members", type="list_str",
                  note="Directory names, comma separated. Blank = every "
                       "member."),
        ],
        notes="Every member runs, whatever happens in one: a member that "
              "fails, or where the name resolves nowhere, is logged and "
              "counted, and the run carries on to the next.  The step then "
              "fails, naming them, so the Project's run is not counted a "
              "success.  Before anything runs, the Experiment Script is "
              "checked like any script.",
    ),
    ProjectAction(
        action="run_all_analyses",
        label="Analyze all members",
        blurb="Basic analysis in every member",
        icon="basic", category=Category.ANALYZE, produces="csv",
        params=[
            Param(key="skip_analyzed", label="Skip already-analyzed", type="bool",
                  default=False,
                  note="Skip members whose saved feeding_summary.csv is "
                       "up to date.  A member reading 're-run needed' — its "
                       "exclusions or settings changed since — runs again."),
            Param(key="reports", label="Also write per-member reports",
                  type="bool", default=True,
                  note="Each member's experiment_report.pdf and its figures, "
                       "as the Hub's Analyze all writes them."),
        ],
    ),
    ProjectAction(
        action="build_combined_analysis",
        label="Build combined analysis",
        blurb="Stack member summaries; pooled + mixed statistics",
        icon="csv", category=Category.ANALYZE, produces="csv",
        notes="Members with no saved summary are omitted and listed — "
              "never silently analyzed.",
    ),
    ProjectAction(
        action="project_report",
        label="Create project report",
        blurb="Pooled figures, statistics, per-member table",
        icon="pdf", category=Category.ANALYZE, produces="pdf",
        params=[
            Param(key="ai_summary", label="Include AI narrative", type="bool",
                  default=False,
                  note="Includes the narrative already saved (analysis/"
                       "ai_summary.txt), while it exists; needs no API key. "
                       "Generating one (generate_ai_narrative) does."),
        ],
        notes="Builds the Combined Analysis first if it is missing, so this "
              "one action is the whole Create-report button.",
    ),
    ProjectAction(
        action="render_publication_figures",
        label="Render publication figures",
        blurb="Vector figures into figures/, as Render figures draws them",
        icon="plot", category=Category.PLOTS, produces="figure",
        params=[
            Param(key="format", label="Format", type="choice",
                  choices=["svg", "pdf"], default="svg"),
            Param(key="only", label="Only these plot ids", type="list_str",
                  note="Blank = every figure."),
        ],
        notes="Draws every figure the Project's data supports, as the Hub's "
              "Render figures does: from its Spec in plot_specs.yaml, or its "
              "default when the file has none or there is no file.  A figure "
              "with no data is skipped with a log line.",
    ),
    ProjectAction(
        action="generate_ai_narrative",
        label="Generate AI narrative",
        blurb="AI-written summary of the combined analysis",
        icon="scripts", category=Category.TOOLS, produces="none",
        params=[
            Param(key="provider", label="Provider", type="choice",
                  choices=["anthropic", "openai"], default="anthropic"),
        ],
    ),
]

PROJECT_ACTIONS_BY_NAME: dict[str, ProjectAction] = {
    a.action: a for a in PROJECT_ACTIONS
}

#: What the Script Editor offers on a ``project.yaml``.
PROJECT_REGISTRY = Registry(PROJECT_ACTIONS, unknown="unknown project action")

# ---------------------------------------------------------------------------
# Built-in pipelines
# ---------------------------------------------------------------------------

#: Every Project can run these without authoring anything.  Never written to
#: ``project.yaml``, so they track the shipped default.
BUILTIN_PROJECT_SCRIPTS: dict[str, dict] = {
    "Standard Pipeline": {
        "name": "Standard Pipeline",
        "steps": [
            {"action": "validate_design"},
            {"action": "project_report"},
            {"action": "render_publication_figures"},
        ],
    },
    "Report Pipeline": {
        "name": "Report Pipeline",
        "steps": [
            {"action": "project_report"},
            {"action": "render_publication_figures"},
        ],
    },
}


def builtin_project_script(name: str) -> dict | None:
    """A built-in pipeline by name, or ``None``."""
    script = BUILTIN_PROJECT_SCRIPTS.get(name)
    return dict(script) if script else None
