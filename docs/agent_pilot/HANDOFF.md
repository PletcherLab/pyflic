# The Chat pilot in pyFLIC: handoff

**Status:** written 2026-12-03, at the end of F5, on pyFLIC's branch `claudecode`; brought up to
date the same day at the end of F6, with Scott's answers to its open questions, and on
2026-12-05 with the Experiment Editor's Save warning, which Scott okayed then. The brief is
the Lab Hub's `docs/requests/pyflic.md`; the plan is its `docs/CHAT_ROUTE_PLAN.md`. F0
(`F0.md`) checked the request against the code; F1 to F4 built it, F5 hands it over, and F6
made the three fixes Scott okayed. Each step's details, with its tests, are in `CHANGELOG.md`
under *Unreleased*. Nothing is merged: the branch waits for Scott.

## What was built

| Step | What | Commit |
|---|---|---|
| F0 | The request checked against the code, and four questions for Scott (`F0.md`) | `59c863d` |
| F1 | Lookups `inspect`, `lint --json` and `experiment-types` | `537d712` |
| F2 | Lookup `describe show`; Jobs `describe set` and `move-into-data` | `d7a8f7e` |
| F3 | Jobs `run-qc`, `run-analysis`, `report --json`, `project init` and `project create`; `labapp.toml` at format 2 | `afd4e73` |
| F4 | pyFLIC's own Skill in a plugin (`agent/pyflic-plugin`), the Lookup `skill`, and `TRIAL.md` | `e9aec25` |
| F5 | This handoff | `fa1aefd` |
| F6 | Three fixes Scott okayed: **Start from another recording…** keeps a DFM the other recording does not map; `describe show` and `describe set` warn of a DFM described with no data; `lint` no longer stops on a `global:` that is a list. Then this handoff, with Scott's answers (`1125c50`); and, okayed 2026-12-05, the Experiment Editor's Save warns of a DFM described with no data | `66e3322`, `8562a63`, `a02f043`, `1125c50`, and the commit after them |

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
has changed since, or if what it is given is not the dry run's: `describe set`'s description,
person and `--start-from`, `project init`'s and `create`'s design and options, `move-into-data`'s
new folder. No answer holds a recording's signal.

## What was not built

- **The trials.** `TRIAL.md` gives Scott three requests to type into Claude Code; none has been
  run. No model session was started in this work.
- **Anything outside pyFLIC:** the tool server (H2), the Lab Plugin and its Skills (K1), and
  quarantine (L1) are the Lab Hub's and LabData's.
- **Questions 3 and 4** (the Chamber Layout and PI Direction in `defaults`, and a `sources` map):
  yes, after trial E1, not now.
- **The `test_selections` failure on `labapp`** (`experiment_report.md` not owned), and
  `test_parity_r`'s two failures where `Rscript` is missing, as before the pilot.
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
  commit. Since the review of 2026-12-05, `project init`'s and `create`'s also binds what the
  command states (the design and the options), and `describe set`'s binds the description,
  the person and the recording to start from, so a commit with other values is refused. Each
  is `v1:<files>+<stated>`.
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

Scott's answers of 2026-12-03 to this handoff's open questions, and what F6 made of them:
- **Start from another recording…** is fixed in `description.py`'s Start from and the
  Experiment Editor's (`66e3322`). A DFM the other recording does not map keeps every level of
  each chamber, under its factor by name, when the factors stay the same in any order; it is
  still cleared when they change. The button's label is unchanged. The Skill no longer steers
  round it.
- **A DFM described with no data** is a warning in `describe show`'s and `describe set`'s
  `problems`, at `dfms[i]`, as the loader's is at QC (`8562a63`). `describe set` still saves.
  Nothing is said while the folder has no DFM files at all, as in the Editor.
- **The Experiment Editor's Save warns of it too** (Scott, 2026-12-05). The words and the fix
  are one function, `description.dfms_without_data`, which `Form.findings`, the Editor's
  `problems` and so `describe` all use. **Save with problems?** lists each such DFM with its
  fix; the title and the *No data for: …* line are unchanged. `describe`'s `problems` are as
  `8562a63` made them: one warning at `dfms[i]` per DFM, none while no DFM files are found.
- **`lint`** reads what it can of a config whose blocks have the wrong shape, and finishes
  (`a02f043`). The schema linter's *global: must be a mapping* stands as the error.
- **Questions 3 and 4:** yes, after trial E1. Not now.
- **Question 5:** the plugin carries no version.
- **Question 6:** answered by the Lab Hub's rule R8: only `labhub` is on a Chat's `PATH`. The
  Lab Plugin reads pyFLIC's Skill through the `skill` Lookup, and its guard turns a `pyflic`
  command into the Hub Command. The proposal to put pyFLIC's `.venv/bin` on the `PATH`, and to
  load pyFLIC's plugin beside the Lab Plugin, is dropped (the Lab Hub's
  `docs/LAB_PLUGIN_PLAN.md`, *What contradicts this design*).
- **Question 7** goes to LabData after trial E1, from the Lab Hub.

## For the Lab Hub

### Running pyFLIC's own Skill in Claude Code (`TRIAL.md`)

This is pyFLIC's Skill on its own, as a lab without the Lab Hub would use it. A Chat (trial E1
and after) does not run it this way: there only `labhub` is on the `PATH`, pyFLIC's plugin is
not loaded, the Lab Plugin reads the Skill through the `skill` Lookup, and its guard turns a
`pyflic` command into the Hub Command (R8).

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
  clone>/agent/pyflic-plugin`.
- `LABHUB_PERSON` may be set; when it is not, the Skill has Claude ask the person's handle and
  pass `--person`. Leave it unset to try that.
- On its own, the Skill needs `pyflic` on the Bash tool's `PATH`. A plugin's own `bin/` folder
  would put it there, but claude.ai and Cowork refuse a plugin that has one, so pyFLIC's has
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

After F6, the Lab Hub's `docs/LAB_PLUGIN_PLAN.md` (*pyFLIC's know-how, without naming `pyflic`*)
names two traps that are gone: **Start from another recording…** losing a chamber's levels is
fixed, and a DFM described with no data is now a warning in `problems`, which the Skill has
Claude raise with the person. No answer changed shape: `describe show` and `describe set` may hold one more warning, and `lint`
on a `global:` that is a list no longer holds the error *the migration checks stopped*. The
Skill names no new command or option.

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
| `{source: default, by: pyFLIC}` | `describe set`'s `result.defaults` (and `describe show`'s `defaults`) | Each `where` is a key; `from` says why. Today: the Organism, and the person as Experimenter when the recording names none; `mixed` as the Sex for a design with a Sex factor (`about.sex`), and the paired chambers a Progressive Ratio DFM's new tab starts with (`dfms[i].paired_chambers`), both since 2026-12-05. `value` is the value as written: text, or for these two a list |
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
  make this mechanical. Scott: yes, after trial E1.
- **A file outside the submitted folder.** With `--start-from` an earlier recording that is not
  in the submission (a run filed last month, say), the source is that recording's
  `flic_config.yaml`, which LabData's `file` cannot name today ("the file of the submitted
  folder"). In a Project the earlier replicate is a member, and `rep1/flic_config.yaml` does.
  Scott: the Lab Hub asks LabData after trial E1.
- **The Chamber Layout and PI Direction pyFLIC starts with** (`two_well`, `left`) are not listed
  in `defaults`. The Skill has Claude ask both, but if a person leaves them, nothing marks them
  as pyFLIC's. They decide which well is which side, so they belong to the `design`. Scott:
  list them in `defaults`, after trial E1.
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
- F6: `Form._maps_kept` and `_keep_maps` and the Editor's, each over its own widgets; both use
  `description._levels_for`. The Editor's `_refresh_data_label`, which lists the DFMs with no
  data in its own words, and `description.dfms_without_data`.

## Open questions

Scott answered all eight on 2026-12-03, and the one F6 added on 2026-12-05 (see *Decisions
made*). None is open.

1. **Answered: fix Start from another recording…?** Yes. Fixed in F6 (`66e3322`).
2. **Answered: should a DFM described with no data be a warning in `describe show` and
   `describe set`?** Yes. Built in F6 (`8562a63`).
   - **Answered: should the Experiment Editor's Save warn of it too?** (Added in F6.) Yes,
     2026-12-05. Built in F6: the Save lists it under **Save with problems?**, from the one
     function `describe` uses.
3. **Answered: should `defaults` list the Chamber Layout and PI Direction pyFLIC starts with?**
   Yes, after trial E1.
4. **Answered: should `describe set` answer with a `sources` map?** Yes, after trial E1.
5. **Answered: should the plugin carry a version?** No.
6. **Answered: how does K1 put `pyflic` on the session's `PATH`?** It does not: only `labhub` is
   on a Chat's `PATH` (R8). The proposal is dropped.
7. **Answered: may the statement's `file` name a file outside the submitted folder?** Goes to
   LabData after trial E1, from the Lab Hub.
8. **Answered: the `migration_lint` stop on a `global:` that is a list.** Fixed in F6
   (`a02f043`).

## Tests run

On 2026-12-05, after the Experiment Editor's Save warning, the same way: the whole suite, 2532
passed, 11 skipped and the same three failures; the Editor's and `describe`'s files
(`test_experiment_editor_ui`, `test_describe`, `test_description_editor`, `test_jobs`,
`test_skill`, `test_lookups`, `test_dfm_pi_direction_ui`, `test_help_refs`, `test_about`,
`test_filing_offer_ui`, `test_handover`), 518 passed.

On 2026-12-03, after F6, with pyFLIC's own interpreter, `QT_QPA_PLATFORM=offscreen` and
`-m "not slow"`:
- the whole suite: 2529 passed, 11 skipped, and the same three failures known before the pilot;
- each fix with the files it touched: the Start-from fix with `test_description_editor`,
  `test_describe`, `test_jobs`, `test_skill`, `test_experiment_editor_ui`,
  `test_dfm_pi_direction_ui`, `test_help_refs` and `test_about` (417 passed); the warning with
  `test_jobs`, `test_describe`, `test_description_editor`, `test_skill`, `test_lookups` and
  `test_help_refs` (372 passed); `lint` with `test_migration_lint`, `test_yaml_lint`,
  `test_lookups` and `test_help_refs` (147 passed);
- `labapp.toml` did not change in F6, and still reads as format 2 with no notes in the Lab
  Hub's parser.

Before, after F4:
- the whole suite: 2505 passed, 11 skipped, and the three failures known before the pilot
  (`test_parity_r`'s two, for want of `Rscript`, and `test_selections`'s one);
- the files F4 touched or that import what it changed (`test_skill`, `test_jobs`,
  `test_lookups`, `test_cli`, `test_describe`, `test_description_editor`, `test_about`,
  `test_run_jobs`, `test_project_jobs`, `test_handover`, `test_app_identity`, `test_help_refs`,
  `test_help_placement_ui`, `test_hub_ribbon_ui`, `test_experiment_editor_ui`,
  `test_dfm_pi_direction_ui`): 625 passed.

The slow acceptance runs on a copy of `test_experiment_small` passed in F3 and were not run
again: F4 and F6 changed nothing they run (QC, the analysis and the report). `labapp.toml` reads as format 2 with no notes in the Lab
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
