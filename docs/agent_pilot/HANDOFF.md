# The Chat pilot in pyFLIC: handoff

**Status:** written 2026-12-03, at the end of F5, on pyFLIC's branch `claudecode`. The brief is
the Lab Hub's `docs/requests/pyflic.md`; the plan is its `docs/CHAT_ROUTE_PLAN.md`. F0
(`F0.md`) checked the request against the code; F1 to F4 built it, and F5 hands it over. Each step's details, with
its tests, are in `CHANGELOG.md` under *Unreleased*. Nothing is merged: the branch waits for
Scott.

## What was built

| Step | What | Commit |
|---|---|---|
| F0 | The request checked against the code, and four questions for Scott (`F0.md`) | `59c863d` |
| F1 | Lookups `inspect`, `lint --json` and `experiment-types` | `537d712` |
| F2 | Lookup `describe show`; Jobs `describe set` and `move-into-data` | `d7a8f7e` |
| F3 | Jobs `run-qc`, `run-analysis`, `report --json`, `project init` and `project create`; `labapp.toml` at format 2 | `afd4e73` |
| F4 | pyFLIC's own Skill in a plugin (`agent/pyflic-plugin`), the Lookup `skill`, and `TRIAL.md` | `e9aec25` |
| F5 | This handoff | the commit after `e9aec25` |

Every command the pilot added, with `lint --json` and `report --json`:
- runs as `pyflic <command>` and `python -m pyflic <command>`;
- prints one JSON answer, in ASCII, with absolute paths, and nothing else on stdout;
- takes `--person HANDLE`, then `LABHUB_PERSON`;
- opens no window and imports no Qt, proven by a test that runs it with no display;
- exits 0, 1 or 2, and on failure ends stderr with a sentence a person can act on;
- has a `--help` that stands without the Skill.

Lookups and dry runs write nothing and give the same answer on a folder that cannot be written,
but for `writable` (`inspect`) and `cannot_write` (a Job's dry run). A Job with a dry run writes
only with `--commit`, and with `--if-unchanged BASIS` writes nothing if a file the dry run read
has changed since. No answer holds a recording's signal.

## What was not built

- **The trials.** `TRIAL.md` gives Scott three requests to type into Claude Code; none has been
  run. No model session was started in this work.
- **Anything outside pyFLIC:** the tool server (H2), the Lab Plugin and its Skills (K1), and
  quarantine (L1) are the Lab Hub's and LabData's.
- **The Start from another recording… bug** found in F2, left for Scott's decision (see *Open
  questions*). The trials avoid it.
- **The `test_selections` failure on `labapp`** (`experiment_report.md` not owned), and
  `test_parity_r`'s two failures where `Rscript` is missing, as before the pilot.
- **The stop in `migration_lint.check_config` on a `global:` that is a list** (found in F1).
  `describe` does not run that check; `lint` still stops on such a config.
- **Windows.** No new command has been tried on a Windows PC.
- **Claude Desktop and Claude Science.** pyFLIC's part for them is that every help stands alone,
  `pyflic skill` gives the Skill's text, and Lookups and dry runs work read-only. Nothing was
  tried in either client.

## Decisions made

Scott's answers of 2026-12-03 (F0's four questions):
- `describe set` refuses what makes the analysis wrong (`level: error`, with the Editor's
  message) and passes on the Editor's warnings. Saving over an error is done in the Experiment
  Editor.
- `run-analysis` on a Project runs **Analyze all members**, then **Build combined analysis**.
- pyFLIC may write `flic_member.yaml`, with the same keys and absolute paths (`project create`).
- `describe set` writes the Organism default, and the answer marks it as pyFLIC's (`defaults`).

Made in the work, within the request:
- **Names:** `run-qc` and `run-analysis`, since `pyflic qc` opens the QC Viewer;
  `experiment-types`, since `pyflic-types` opens the Experiment Type Editor; `skill` for the
  Skill's Lookup.
- **`basis` and `--if-unchanged`:** a fingerprint of every file a dry run read, given back on
  commit.
- **`writable`** in `inspect` and `cannot_write` in a dry run, so that a read-only folder
  changes one field and nothing else.
- **Jobs with no dry run:** `run-qc`, `run-analysis` and `report --json` write only their
  results inside the folder they are given, as the Standard allows.
- **The manifest went to format 2 in F3**, with help on every Window, Lookup, Job and value; the
  Lab Hub's parser reads it with no notes.
- **Pure functions moved out of windows** where a Job needed them, still importable from where
  they were (`design_form.py`, `project.py`'s four pieces, `default_project_script`).
- **The plugin** (F4):
  - `agent/pyflic-plugin`, named `pyflic`, with one Skill, `skills/pyflic/SKILL.md`, and no tool
    server or hooks.
  - Its marketplace file is `agent/.claude-plugin/marketplace.json`, also named `pyflic`, so
    everything for Claude stays under `agent/`.
  - `plugin.json` has no `version`: pyFLIC's version comes from git, and a plugin loaded in
    place is pinned by none. `claude plugin validate` warns of it, and `--strict` fails on it.
  - The Skill points to the interpretation guide through `pyflic skill`'s
    `interpretation_guide`, rather than carrying a copy: a component path may not leave the
    plugin's folder.
- **The Skill's rules** are the plan's R1 to R4 in pyFLIC's words, plus a fifth: leave to the
  windows what a person decides there. It names neither LabData nor the Lab Hub.
- **A fix in F4:** after `--start-from`, `defaults` no longer loses the Organism default.

## For the Lab Hub

### Running pyFLIC's Skill in Claude Code (trial E1)

Until `claudecode` is merged, the commands exist only in the worktree. A Claude Code session in
the trial's folder needs pyFLIC's environment on `PATH`, the worktree's code in front of the
installed package, and the plugin:

```bash
cd /tmp/pyflic-trial.XXXXXX          # copies of the fixtures only; see TRIAL.md
PATH=/home/scott/GithubLocal/pyflic/.venv/bin:$PATH \
PYTHONPATH=/home/scott/GithubLocal/pyflic/.worktrees/claudecode \
claude --plugin-dir /home/scott/GithubLocal/pyflic/.worktrees/claudecode/agent/pyflic-plugin
```

- Check first, in the same shell: `pyflic version --json` must give `claudecode`'s commit, and
  `pyflic skill` must give a `path` inside the worktree. `PYTHONPATH` comes before the installed
  package on Python's path, so the worktree's code runs; checked on 2026-12-03.
- Once merged and installed: `PATH=<pyFLIC's clone>/.venv/bin:$PATH claude --plugin-dir <pyFLIC's
  clone>/agent/pyflic-plugin`. `--plugin-dir` may be given again for the Lab Plugin.
- `LABHUB_PERSON` may be set; when it is not, the Skill has Claude ask the person's handle and
  pass `--person`. Leave it unset to try that.
- The Skill needs `pyflic` on the Bash tool's `PATH`. The Lab Hub knows each app's environment,
  so K1 can put pyFLIC's `.venv/bin` there when it starts a session. A plugin's own `bin/`
  folder would also do it, but claude.ai and Cowork refuse a plugin that has one, so pyFLIC's has
  none.
- Not confirmed: whether `--plugin-dir` works with `claude -p`; nothing here ran a model
  session.
- To install rather than load for one session: `claude plugin marketplace add <clone>/agent`,
  then `claude plugin install pyflic@pyflic`. The Skill is `/pyflic:pyflic`.

### The manifest

`labapp.toml` (format 2) publishes these. All but `version` are new in the pilot.

| Lookup | Asks | Values |
|---|---|---|
| `version` | `pyflic version --json` | |
| `inspect` | `pyflic inspect {folder}` | |
| `lint` | `pyflic lint {folder} --json` | |
| `experiment-types` | `pyflic experiment-types {in_folder}` | `in_folder`: folder, not required |
| `describe-show` | `pyflic describe show {folder}` | |
| `skill` (F4) | `pyflic skill` | none; the answer's `text` is SKILL.md, for the tool server's `guide` |

| Job | Runs | Dry run | Values |
|---|---|---|---|
| `describe-set` | `pyflic describe set {folder} --from=- --start-from={start_from} --if-unchanged={if_unchanged} --person={person}` | `commit = "--commit"` | `description` (text, stdin), `start_from` (folder, `writes = false`), `if_unchanged` (text) |
| `move-into-data` | `pyflic move-into-data {folder} --new-folder={new_folder} --if-unchanged={if_unchanged}` | `commit = "--commit"` | `new_folder` (name), `if_unchanged` |
| `run-qc` | `pyflic run-qc {folder}` | none | |
| `run-analysis` | `pyflic run-analysis {folder} --binsize={binsize}` | none | `binsize` (text) |
| `project-init` | `pyflic project init {folder} --design=- {write_design_copy} --if-unchanged={if_unchanged}` | `commit = "--commit"` | `design` (text, stdin), `write_design_copy` (flag `--write-design-copy`), `if_unchanged` |
| `project-create` | `pyflic project create {folder} --recording={recording} --design=- --if-unchanged={if_unchanged}` | `commit = "--commit"` | `recording` (folder, required, many, `writes = false`), `design` (text, stdin), `if_unchanged` |
| `report` | `pyflic report {folder} --json` | none | |

### Wording to change in the Lab Hub

In `tools/integration_docs.py`, pyFLIC's part:
- add the row for Lookup `skill`: `pyflic skill`, used by the tool server's `guide` for a client
  that loads no Skill, and the plugin's folder, `agent/pyflic-plugin`;
- "**Written by LabData, read by pyFLIC:** `flic_member.yaml`" is no longer whole: pyFLIC's
  `project create` writes it too, with the same keys and absolute paths;
- `run-analysis`'s row says **Analyze all** then the Combined Analysis; the Hub's labels are
  **Analyze all members** and **Build combined analysis**.

No label a Wizard quotes changed, and no Wizard step needs new words. The Lab Plugin's Skills
(K1) may quote labels the Skill quotes; every one of them is a label pyFLIC's windows show today:
**Save Exclusions…**, **Run QC**, **Run analysis**, **Analyze all members**, **Build combined
analysis**, **Start from another recording…**, and the window titles FLIC QC Viewer, pyFLIC Plot
Editor, Experiment Type Editor, FLIC Config Editor, pyFLIC Analysis Hub and FLIC Experiment
Editor. Of these, only **Save Exclusions…**, **Run QC**, **Start from another recording…** and
**FLIC Experiment Editor** are in the guide's list today.

## For LabData

LabData's `quarantine submit` takes a statement on stdin (`[jobs.submit.values.statement]` in
LabData's `labapp.toml`, and `docs/QUARANTINE_PLAN.md`, *The statement*): `values` (a source for
every About value), `design`, `questions` and `apps`. pyFLIC's answers give Claude most of it.

| The statement's field | From pyFLIC | How |
|---|---|---|
| `values`: the keys | `describe show` and `describe set`: `description.about` | Each key path as pyFLIC writes it, `about.title`, `about.factors.Diet.levels.Ctrl`: the same form as LabData's. In a Project, `project init`'s `members[].name` gives the prefix (`rep1/about.title`) |
| `{source: default, by: pyFLIC}` | `describe set`'s `result.defaults` (and `describe show`'s `defaults`) | Each `where` is a key; `from` says why. Today: the Organism, and the person as Experimenter when the recording names none |
| `{source: person}` | The description Claude gave `describe set --from -` | What it states, the person said. `result.changed` lists every key the commit changed |
| `{source: file, file: ...}` | `describe set --start-from`'s `result.started_from` and `result.took`; a value already in the recording's own `flic_config.yaml` | `took` says what came from the other recording's config: the About (naming its keys), the design, each DFM's chamber map and PI Direction |
| `started: {source: file, file: Program.txt}` | `describe show`'s `program`: what `Program.txt` says was run, and when | When a recording has no `Program.txt` (the fixtures have none), the day comes from the person |
| `design` | `describe set`'s `result.description.global` and `dfms` | `person` when Claude typed the factors, levels and chambers; `file` when they came with `--start-from` or were already in the config |
| `questions` | `describe show`'s `missing` | pyFLIC gives the questions to ask (`where`, `question`); the statement records the ones Claude asked and the answers |
| `apps` | `app` in every Job's answer: `name`, `version`, `commit`, `release` | `describe set` and `move-into-data` wrote the `description`; `run-qc`, `run-analysis` and `report --json` wrote the `results` |

What is missing:
- **A source per value, from pyFLIC.** pyFLIC says what it filled in (`defaults`) and what it
  took from another recording (`took`, partly in words). Claude must assemble the rest: a key it
  stated is the person's, a key already in the file is the file's. A `sources` map in `describe
  set`'s result, key path to `stated`, `taken` (with the file), `in the file` or `default`, would
  make this mechanical. Not built: it is a new field in an answer, for Scott to decide.
- **A file outside the submitted folder.** With `--start-from` an earlier recording that is not
  in the submission (a run filed last month, say), the source is that recording's
  `flic_config.yaml`, which LabData's `file` cannot name today ("the file of the submitted
  folder"). In a Project the earlier replicate is a member, and `rep1/flic_config.yaml` does.
- **The Chamber Layout and PI Direction pyFLIC starts with** (`two_well`, `left`) are not listed
  in `defaults`. The Skill has Claude ask both, but if a person leaves them, nothing marks them
  as pyFLIC's. They decide which well is which side, so they belong to the `design`.
- **Well contents** (`global.well_names`, what each well held) are not an About value, and the
  statement's `design` names only factors, levels and the unit map. Whose they are is not said.
- **`about.experimenter` from the person handed over** is listed as a default with `from`
  "the person pyFLIC was run for"; LabData may prefer `{source: person}` for it.

## For pyTrack, pySurv and pyEggs

What to copy:
- **The command line:** `pyflic/base/lookups.py`'s `main`, `_SHAPE`, `_BUILD` and `HELP` with its
  `_RULES`; `pyflic/base/jobs.py`'s answer (`_empty_answer`, `basis`, `--if-unchanged`, the
  `_DRY_RUN` and `_OPTIONS` tables, stdout redirected to stderr while working); `handover.py`'s
  `take_person`.
- **The rules as tests:** `tests/test_lookups.py` and `tests/test_jobs.py` (nothing written,
  checked by a snapshot of the folder; the same answer read-only; stdout only ASCII JSON with
  absolute paths; a sentence last on stderr; no Qt with no display; help that stands alone; the
  manifest read with the Lab Hub's parser).
- **A model of each window a Job stands for**, without Qt, tested against the window on the same
  folder: `description.Form` against the Experiment Editor, `design_form.DesignForm` against the
  Project design dialog, `run_jobs` against the Hub's buttons, file for file.
- **The Skill:** a plugin folder `agent/<app>-plugin` with one Skill, the Lookup `skill`, and
  `tests/test_skill.py`, which finds every command and option the Skill names in the command line
  and in that command's `--help`, and checks that the Skill names every Lookup and Job the
  manifest publishes.

What turned out particular to pyFLIC:
- PyMCU's loose files and `move-into-data`; DFMs, chambers and PI Direction; Chamber Groups.
- The Organism default: a value no one states, written so that the Editor's Save leaves the file
  as it is.
- Two ways to make a Project (`init` for one to file, `create` for filed runs), and pyFLIC
  writing `flic_member.yaml`.
- `.pyflic_cache` round-trips floats through CSV, so a Job's tables can differ from a window's
  in the last digit; the parity tests compare numbers to 1e-12.
- The Analysis Hub's Selection and Slices, which `run_jobs` repeats step by step.

## To unify

Each was written afresh beside a window's own code and is held to it by a test:
- F2: `description.PARAM_RANGES` and `config_editor._make_param_widget`'s ranges; `ChamberMap`
  and `DFMWidget`; `Form` and the Experiment Editor's load, collect and Start from;
  `describe._type_copy` and the Editor's `_write_type_copy`; `Form.program` and the Editor's
  `_program_path` and `_refresh_started`.
- F3: `DesignForm` and `SliceTable` and `ProjectDesignDialog` and `SlicesWidget`;
  `run_jobs._each_slice` and the script runner's `run_qc` and `run_analysis` steps;
  `project_jobs._write_beside` and the dialog's `_write_type_copy`; `_refuse_init` and
  `_resolve_existing_directory`.
- F4: none. `describe.defaults_of` now reads the files themselves; the Editor has no such list.

## Open questions

1. **Fix Start from another recording…?** When the other recording does not map a DFM this one
   holds, a chamber can lose its levels, in the Editor and in `describe set --start-from`. The
   Skill steers round it; the fix is in `description.py`'s Start from and the Editor's.
2. **Should a DFM described with no data be a warning in `describe show` and `describe set`?**
   The Editor's Save does not warn; the loader does, at QC and analysis, and skips the DFM. The
   Skill has Claude compare `dfms_in_data` with what is described (trial 3).
3. **Should `defaults` list the Chamber Layout and PI Direction pyFLIC starts with?** (See *For
   LabData*.)
4. **Should `describe set` answer with a `sources` map?** (See *For LabData*.)
5. **Should the plugin carry a version?** Only if it is installed from a git marketplace, where
   a version pins it.
6. **How does K1 put `pyflic` on the session's `PATH`?** (See *For the Lab Hub*.)
7. **May the statement's `file` name a file outside the submitted folder?** (LabData's to
   answer.)
8. **The `migration_lint` stop on a `global:` that is a list**: fix it in `lint`?

## Tests run

On 2026-12-03, after F4, with pyFLIC's own interpreter, `QT_QPA_PLATFORM=offscreen` and
`-m "not slow"`:
- the whole suite: 2505 passed, 11 skipped, and the three failures known before the pilot
  (`test_parity_r`'s two, for want of `Rscript`, and `test_selections`'s one);
- the files F4 touched or that import what it changed (`test_skill`, `test_jobs`,
  `test_lookups`, `test_cli`, `test_describe`, `test_description_editor`, `test_about`,
  `test_run_jobs`, `test_project_jobs`, `test_handover`, `test_app_identity`, `test_help_refs`,
  `test_help_placement_ui`, `test_hub_ribbon_ui`, `test_experiment_editor_ui`,
  `test_dfm_pi_direction_ui`): 625 passed.

The slow acceptance runs on a copy of `test_experiment_small` passed in F3 and were not run
again: F4 changed nothing they run. `labapp.toml` reads as format 2 with no notes in the Lab
Hub's parser, and `claude plugin validate` passes the plugin and its marketplace, with the
warning about `version`.

## Trying it

The three trials, with their setup, are `docs/agent_pilot/TRIAL.md`. The tests, from the
worktree, with pyFLIC's own interpreter and no `uv`:

```bash
cd /home/scott/GithubLocal/pyflic/.worktrees/claudecode
QT_QPA_PLATFORM=offscreen /home/scott/GithubLocal/pyflic/.venv/bin/python -m pytest \
  tests/test_skill.py tests/test_lookups.py tests/test_jobs.py tests/test_describe.py \
  tests/test_description_editor.py tests/test_design_form.py tests/test_project_jobs.py \
  tests/test_run_jobs.py tests/test_run_jobs_ui.py tests/test_cli.py tests/test_handover.py \
  tests/test_app_identity.py tests/test_help_refs.py -m "not slow"
```

Drop `-m "not slow"` to add the acceptance runs on a copy of `test_experiment_small` (about five
minutes). The manifest, with the Lab Hub's own parser:

```bash
PYTHONPATH=/home/scott/GithubLocal/PletcherLabHub/.worktrees/claudecode/src \
/home/scott/GithubLocal/PletcherLabHub/.venv/bin/python -c "from pathlib import Path; \
from labhub.manifest import parse_manifest; m = parse_manifest(Path('labapp.toml').read_text()); \
print(m.format, m.notes, list(m.lookups), list(m.jobs))"
```

The plugin: `claude plugin validate agent/pyflic-plugin` and `claude plugin validate agent`.

A few commands by hand, on a copy of a fixture (never the lab's data):

```bash
T=$(mktemp -d) && cp -r /home/scott/GithubLocal/pyflic/test_experiment_small/flic_config.yaml \
  /home/scott/GithubLocal/pyflic/test_experiment_small/data "$T/"
export PYTHONPATH=/home/scott/GithubLocal/pyflic/.worktrees/claudecode
PY=/home/scott/GithubLocal/pyflic/.venv/bin/python
$PY -m pyflic inspect "$T"
$PY -m pyflic describe show "$T"
$PY -m pyflic lint "$T" --json
$PY -m pyflic run-qc "$T"            # writes qc/ in the copy
$PY -m pyflic skill
```
