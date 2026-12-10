# Mirrored files

**2026-12-10: checked against the code, and five fixes carried in.** This is
Phase 0 of the Lab Hub's plan for one shared shell library
(`../PletcherLabHub/docs/SHARED_SHELL_PLAN.md`). Five fixes that sibling copies
had and pyflic lacked were carried in; they are listed under
[The 2026-12-10 pass](#the-2026-12-10-pass-phase-0) and in the rows they
touch. Every row was then checked against the four apps' working trees and
git logs that day (heads: pyflic `73fb65f`, PyTrackingAnalysis `139fb85`,
pySurvAnalysis `9cfe674`, pyEggAnalysis `2994cf4`). Rows that were wrong were
corrected: `textformat.py`, `widgets.py`, `about.py`, `handover.py`,
`plot_editor.py`, `hub.py`, `layout.py`, `batch.py` and the "fifth subtile"
divergence. Rows that were missing were added: `fonts.py`, `ui/settings.py`,
`ui/__init__.py`, `exclusions.py`, the Experiment Editor's tables,
`pubfigures.py`, the `ai/` modules and `MemberConfigsDialog`. A commit named
for a sibling is that sibling's; "upstream" still means PyTrackingAnalysis.

pyflic duplicates generic UI and scripting code from
[PyTrackingAnalysis](../PyTrackingAnalysis) rather than sharing a package, and
some of its own code has been copied out to the siblings in turn. The four
sibling apps — pyflic, PyTrackingAnalysis, pySurvAnalysis and pyEggAnalysis —
keep their own copies of the Hub shell, the Script Editor, the Plot Editor,
`ui/`, and `help/`, because their domains have diverged. (Diverged dependency
floors were the other reason once given; the Lab Hub's survey of 2026-12-09
found that every app's environment now runs the same libraries.) Duplication is
the cheaper option today, but its cost is drift, and drift that nobody can see
is drift nobody fixes.

This file makes it visible. Each row records what was copied, from where, and at
which upstream commit, so a future extraction into a shared package is
mechanical rather than archaeological.

**Format note.** This file's shape and conventions are owned by pySurvAnalysis,
which introduced the ledger; pyflic follows the convention, it does not define
it.

**Upstream baseline:** `PyTrackingAnalysis@067e38e` (2026-08-30), raised from
`8d71a42` by the ribbon pass below. Later carries name their own commits.

| File here | Upstream path | Relationship |
|---|---|---|
| `pyflic/base/ui/tiles.py` | `pytrackinganalysis/apps/_hub_tiles.py` | **structure ported**, docstrings rewritten; `StatusReadout` here is upstream's `StatusPanel`. Now carries the full dim treatment (background, title *and* icon), `TilePanel._content_height`, and `TilePanel.cards()`. Since 2026-12-10 a tile **accepts** the left press it acts on, and `ClickAwayFilter` hands the Hub the object the press is delivered to along with the event (see `hub.py`). Both are carried from pySurvAnalysis's `apps/_hub_tiles.py` at `b4bd84b` (2026-08-30), which pyEggAnalysis also carries. Upstream still passes the press on to the tile's parents |
| `pyflic/base/ui/widgets.py` | `pytrackinganalysis/ui/widgets.py` | pyflic is the **origin** of this file; upstream vendored it and grew. Taken back: `Card.set_dimmed`/`restyle`, `OutputLog.append_stream`/`clear_log`/`line_appended`, `PlotDock`'s Errors tab, clear bar, and `add_widget`. `Card.add_title_widget` keeps pyflic's insert-after-title placement (upstream right-aligns it); `add_figure` keeps returning its content `QSize`. Since 2026-09-24 `CardGroup.add_title_widget` puts the widget at the right of the group's first member when the group has no note, rather than on a row of its own, which opened an empty band under the title; `CardGroup.reflow_title_widget()` moves it beside the first member not hidden by hand, for groups that show and hide members. pyflic's own, with no counterpart upstream: `Card.title()` (2026-09-24, `b680a8b`), `CardGroup` as a whole, and `NoWheelComboBox`, `NoWheelSpinBox` and `NoWheelDoubleSpinBox` (2026-10-29, `77bb5e8` and `780d0a0`), which pass the mouse wheel on to the panel instead of changing their value. pyEggAnalysis's Hub has a `NoWheelComboBox` of its own, "as pyflic's". `OutputLog` draws in the fixed-width font that `fonts.py` chooses (next row). Upstream has `SidebarNav.add_action`, which pyflic lacks |
| `pyflic/base/ui/fonts.py` | — | pyflic's **own** (2026-11-19, `7d94a8d`). No sibling has it. It chooses the logs' fixed-width family from the fonts this machine actually has (`PREFERRED_FIXED_FAMILIES`, `fixed_font`), so a missing JetBrains Mono never falls back to a proportional face. `OutputLog` and `textformat.py` use it |
| `pyflic/base/ui/icons.py` | `pytrackinganalysis/ui/icons.py` | pyflic is the **origin** of this file; upstream vendored it and says so at its top. The glyph table and `icon()` are the shared part; `icon()`'s `color=` and the help colours are pyflic's. Since 2026-11-28 the app's badge is here, under the names upstream already had for its own: `render_app_badge(size)` and `app_icon()`, plus `apply_app_identity(app)`, the one call a program makes once its `QApplication` exists. The three sibling apps are meant to agree on those names and on the badge's shape (the Lab Hub's: a glyph in white in a box 58% of the side, on a rounded square whose corner radius is 22% of it; the icon at 16, 24, 32, 48, 64, 128 and 256 px), and each draws its own glyph and colour, the ones its `labapp.toml` states (here `pyflic.APP_GLYPH`, `APP_COLOR`). The same change was asked of PyTrackingAnalysis and pySurvAnalysis that day; their copies were not compared with this one |
| `pyflic/base/ui/zoom.py` | `pytrackinganalysis/ui/zoom.py` | **verbatim**, plus `ZoomableMarkdownView` and its `_ImageScalingBrowser` copied from pyEggAnalysis `pyegganalysis/ui/zoom.py` (originally pySurvAnalysis `ui/zoom.py` at 9ce0e5b), for the reports' Markdown tabs |
| `pyflic/base/ui/textformat.py` | `pytrackinganalysis/ui/textformat.py` | **diverged**: `diff` counts 54 changed lines against upstream's head. Since 2026-10-18 (`c67f3ce`) `_ERRISH` takes a bare `Error` as a failure only when it opens a message (`Error:`, `ValueError:`), because the DFM's firmware column is named `Error` and the integrity report names it on a clean recording, which painted three lines red. Since 2026-11-19 (`7d94a8d`) the logs are fixed-width throughout. `MONO_FAMILY` is built from `fonts.PREFERRED_FIXED_FAMILIES`, and tabs expand to 8-column stops. Leading spaces and prose spacing are kept (`_fixed`, where upstream's escape collapses them). A tabular log line is shown exactly as printed, its long decimals shortened in place. The module docstring says so. Upstream has neither change |
| `pyflic/base/ui/theme.py` | `pytrackinganalysis/ui/theme.py` | pyflic's own; + `blocked_color()`, so the Batch table, the Project table, and the preflight tree paint one fact one way |
| `pyflic/base/ui/settings.py` | `pytrackinganalysis/ui/settings.py` | pyflic is the **origin** (2026-04-22, `6299355`); upstream vendored `ui/` from it on 2026-04-24 (`d47c54e`), and pySurvAnalysis and pyEggAnalysis copied upstream's. Since 2026-11-22 (`430d6e9`) the folder is `utils.user_config_dir()`, asked on every call; an empty or relative `XDG_CONFIG_HOME` counts as unset. **Not taken back:** upstream writes `ui.json` atomically (`io_utils.atomic_write_text`); pyflic still writes it in place |
| `pyflic/base/ui/__init__.py` | `pytrackinganalysis/ui/__init__.py` | pyflic is the **origin**, vendored by upstream with the same commit as `settings.py` (its docstring says so); pySurvAnalysis's and pyEggAnalysis's come through upstream. Only the exports are alike: pyflic's add `CardGroup`, the `NoWheel*` widgets, `apply_app_identity`, `render_app_badge`, `blocked_color`, `surface_colors` and the zoom views; upstream's add `set_windows_app_id` |
| `pyflic/base/gui_env.py` | `pytrackinganalysis/gui_env.py` | **verbatim** — same toolkit, same Wayland/IBus complaint at startup. **Plus**, since 2026-12-10, `install_excepthook(window, report=None)`, carried from pySurvAnalysis's `apps/hub.py` (added at `13a21fb`, 2026-10-03) and pyEggAnalysis's per-window copies (`apps/config_editor.py`, `apps/qc_viewer.py`). PyQt6 aborts the process when an exception escapes a slot under the default hook. Here it is one function, called by the entry point of every window: the Hub, the Config Editor, the Experiment Editor, the QC Viewer, the Plot Editor, the Type Editor and help. The traceback goes to stderr, and through a signal to the window: the Hub passes its `_log_issue` (the Output and Errors tabs); any other window shows one line in its status bar, as pyEggAnalysis's Config Editor does. Upstream has no hook |
| `pyflic/base/layout.py` | `pytrackinganalysis/layout.py` | **structure ported, body rewritten** — same `classify` / members-in contract, the same "decide with the loader's own rule" principle, and the same filing allowlist. The recording is many `DFM*.csv` rather than one workbook, so "several recordings here" is normal and the ambiguity is "which copy", not "which file". Since 2026-10-17 a `DFM99_*.csv` (the Environmental Monitor's id) is filed with the recording but is never a DFM, so it alone does not make a folder experiment-shaped. Since 2026-11-17 it carries upstream's ADR-0018 resolver as ADR-0021 here, ported from `PyTrackingAnalysis@e91adf5` (made on branch `referenced-data`; on upstream's `main` and `alpha_trial` since): `DATA_FOLDER_KEY`, `DataLocation` (plus `describe()`, not upstream's), `DataLocationError`, `configured_data_folder`, `resolve_data_folder`, `data_location`, `require_data_location` (which also takes `config=`), `classify` split into `_classify` / `_classify_referenced`, the `DUPLICATE` status, `DataLocations` and `duplicate_detail` in `members_in`, and `plan_filing` refusing a referencing Member. Two divergences: "a recording of its own" is pyflic's — any DFM export or `Program.txt` / `Messages.csv` / `Baselines.csv` in the Member's own `data/`, and at its root only the DFM exports the loader would find — where upstream counts workbooks and export CSVs; and without the key the resolver keeps pyflic's exact-case `data/` (see the divergence below). **The other way:** `flic_member.yaml`, `ConfigLocation`, `config_location` and `config_path`, a Member reading its recording's own config (ADR-0031), **originated here** (2026-11-22, `0436b56`). Upstream copied them as `tracking_member.yaml` and its own `ConfigLocation` (2026-11-27, `2277100`, its ADR-0020, "as pyflic's ADR-0031 did") |
| `pyflic/base/batch.py` | `pytrackinganalysis/batch.py` | **structure ported, much of it line for line** (earlier recorded as "reimplemented"): recursive walk with pruning, `project_kind`, relative-path keys, scoped `run_batch`, coverage-aware summary, lazy `batch.yaml`, `resolve_designated_script` central→own→built-in with no implicit fallback. Thirteen module-level functions and classes share a name with upstream's. Set docstrings and comments aside, and `load_batch_file`, `discover` and `_has_report` are identical to upstream's; most of the rest differ only in names (`discover_projects` for `discover_members`, `members_in` for `experiments_in`, a Project's file names). `_Walk`, `run_batch`, `resolve_designated_script` and `save_batch_designation` differ in substance. pyflic's designation save refuses to write over a `batch.yaml` it cannot read; upstream's starts again from an empty one. Upstream's `BatchMember` is `BatchProject` here (see the divergence below) |
| `pyflic/base/batch_preflight.py` | `pytrackinganalysis/apps/batch_preflight.py` | **structure ported** — same always-shown review modal, tree of Projects → blocked children, reason-matched repair, Rescan, derive-don't-remember check state. Its sheet section previews an Exclusion Sheet rather than a Removal Sheet |
| `pyflic/base/exclusion_sheet.py` | `pytrackinganalysis/removals.py` (sheet half only) | **reimplemented** on the same contract — `find_sheet` / `read_sheet` / `plan_sheet` / `apply_sheet`, standing-declaration-wins, conflict reporting, root-escape refusal. The unit is a chamber, and the target is the Member's existing `remove_chambers.csv` rather than a new sidecar |
| `pyflic/base/exclusions.py` | — | pyflic is the **origin** (2026-04-23, `c06fd92`). pySurvAnalysis modelled `pysurvanalysis/exclusions.py` on it (2026-04-25, `68a4781`; its docstring says so): the same groups in `remove_chambers.csv`, without the `dfm_id` column. pyEggAnalysis ported pySurvAnalysis's (`domain/exclusions.py`, wells and timepoints, written atomically). R scripts read pyflic's file, so its columns stay pyflic's own |
| `pyflic/base/experiment_editor.py` (`FactorTable`, `MeaningTable`, `_ColumnShares`) | — | pyflic is the **origin** (2026-11-21, `8a528e2`; `_ColumnShares` 2026-11-22, `aa25ef5`). pyEggAnalysis copied `_ColumnShares` as `ColumnShares` in `apps/config_tabs.py` ("adapted from pyflic `base/experiment_editor.py@f14b78b`", 2026-12-01, `b731951`), and upstream took pyEggAnalysis's (`apps/_config_tabs.py`, 2026-12-01, `a588094`): the code is the same, the docstrings differ. The **factor and meaning tables** were laid out after `FactorTable` and `MeaningTable` by both, the same day (pyEggAnalysis `b4d53db`, `123d831`; upstream `a588094`). They have the same columns (Factor, Kind, Levels (comma-separated); Factor and Level three tenths each), Add factor and Remove, and a wide Kind column, but each is built in the app's own tab and no class was copied |
| `pyflic/base/hub.py` | `pytrackinganalysis/apps/hub.py` | **structure ported, body rewritten** — same tile strip and panel model, FLIC domain. Now also the cached recursive scan, the batch table with keys/status/red rows/context menu/check column, card dimming, always-lit Batch and Project tiles, tab suppression, stream logging, "View reports", and project-wide YAML validation. Double-clicking a Batch row opens its Project. Double-clicking a member loads it and shows the Experiment sub-strip, opening no panel (since 2026-09-22, `9fe42d1`; ADR-0012 had it open QC, and earlier still it opened Analyze). The QC, Analyze and Plots panels are a **Selection** over one button each (ADR-0018, 2026-10-18), following **pySurvAnalysis's** ADR-0012, not upstream. Since 2026-11-17 **Copy config from…** leaves out `data_folder:` (ADR-0021), rewriting the YAML only when the source had the key, as upstream's does (`PyTrackingAnalysis@e91adf5`). Since 2026-12-10, three carries ([below](#the-2026-12-10-pass-phase-0)). **Click-away** hit-tests a press in window coordinates, mapped from the widget it is delivered to, and ignores a press in another window and the native window's delivery (pySurvAnalysis `apps/hub.py` at `b4bd84b`; pyEggAnalysis has the same). The task **`Worker`** routes its own thread's output through `route_output`, and closing the Hub mid-task asks, then waits for the task (`shutdown_worker`); both are upstream's `apps/common.py` and `HubWindow.closeEvent` at `2106387` (2026-08-03), and pyEggAnalysis's `common.py` is the same. Two differences from upstream's close: the question comes before the click-away filter is removed, so a close called off leaves the Hub whole; and a wait that times out unblocks the worker's signals again, so the result of the task still reaches the Hub that stays open. **`main`** installs `gui_env.install_excepthook` |
| `pyflic/base/hub.py` (`MemberConfigsDialog`) | `ExperimentConfigsDialog` in `pytrackinganalysis/apps/hub.py` (2026-08-21, `2f228aa`) | **structure ported, body rewritten** (pyflic `dfe4d48`, 2026-08-25): every immediate subdirectory of the Project with its config status, a missing config scaffolded from the design, an existing one opened for editing, and the Batch preflight opening the same dialog for a "no config" repair. Here the scaffold is a design-conformant `dfms:` block, Edit opens the Experiment Editor and **All settings** the Config Editor, and the dialog is window-modal so the editor it opens takes input. pySurvAnalysis's `MemberConfigsDialog` (`apps/project_dialogs.py`) also comes from upstream's, not from this one |
| `pyflic/base/plot_editor.py` | `pytrackinganalysis/apps/plot_editor.py` | **structure ported, body rewritten** — same Spec/Style split, same one-plot-at-a-time model (a **Plot combo** in the toolbar, never a checkable list: only one figure can be previewed, and a Project's figure set is not something the editor curates), same lazily-created Specs and `Restore defaults` reset. Now also the single controls column of four group boxes (Style / This plot / Facets / Treatments), the per-facet width and height, the three-column Treatments table, and the fit-to-pane preview. pyflic keeps its explicit **Save** button and its *write nothing when nothing changed* rule. Since 2026-12-10 it also **autosaves**: an edit reaches `plot_specs.yaml` half a second after it is made; the open Project's edits are saved before another Project is opened; and an autosave that fails says so in the status bar. This is carried from upstream at `287b977` (2026-10-02), with the quiet status-bar report of `715463c` (2026-10-06): the Hub's Project report and its Render figures read that file, and could not see the edits in an editor still open. Unlike upstream's, the autosave and the close still write nothing when nothing changed |
| `pyflic/base/pubfigures.py` | `pytrackinganalysis/pubfigures.py` | **structure ported, body extended** (pyflic `e0cb983`, 2026-08-22): the same `PlotSpec` / `PlotStyle` / `ProjectSpecs` model and `plot_specs.yaml`, with `load_project_specs`, `save_project_specs`, `specs_path`, `default_spec`, `render_png_bytes`, `resolve_font_family`, the effective-size helpers and `render_all`. pyflic has three spec families where upstream has one (faceted, time course, the Progressive Ratio scatters), plus the light measures, a Slice per Spec, and a figure set the editor does not curate (the module docstring). pySurvAnalysis and pyEggAnalysis built theirs from upstream's, not this one |
| `pyflic/base/ai/base.py` | `pytrackinganalysis/ai/base.py` (2026-08-20, `df77b7a`) | **structure ported** (pyflic `e0cb983`, 2026-08-22): `AISummaryError`, `AISummarizer` (`provider_name`, `display_name`, `env_var`, `models`, `is_available`, `fetch_models`, `summarize`, `_request`) and `load_api_env`. Here `SummaryPayload` lives in this module rather than in `payload.py`, and the `.env` folder is `utils.user_config_dir()`, which ignores an empty `XDG_CONFIG_HOME` (upstream does not). Since 2026-12-10 `AISummarizer._import_sdk` turns a missing provider library into an `AISummaryError` that names it, as pySurvAnalysis's `ProviderError` does (`ai/*_provider.py`, `e5f5f31`). Neither `anthropic` nor `openai` is a declared dependency of pyflic, so a key in `.env` can name a provider whose library is not installed |
| `pyflic/base/ai/anthropic_provider.py`, `pyflic/base/ai/openai_provider.py` | `pytrackinganalysis/ai/anthropic_provider.py`, `…/openai_provider.py` (`df77b7a`) | **structure ported**: the same thin request builders, `fetch_models` with `_filter_model_ids`, and the same translation of each SDK error into `AISummaryError`; the curated model lists are pyflic's. Since 2026-12-10 each imports its library through `_import_sdk` (the `base.py` row) |
| `pyflic/base/ai/payload.py` | `pytrackinganalysis/ai/payload.py` (`df77b7a`) | **reimplemented** on the same rule (the reader's own text, the figures as PNGs and the small summary CSVs, never raw data; `MAX_IMAGES`, `MAX_CSV_CHARS`): it builds a Project's payload (`build_project_payload`, `PROJECT_INSTRUCTIONS`), where upstream's builds one experiment's |
| `pyflic/base/ai/__init__.py` | `pytrackinganalysis/batch.py` (narrative half) | **reimplemented** — `generate_batch_narrative` synthesizes the Projects' own narratives into one at the Batch root, on the same "synthesis, not pooling" contract |
| `pyflic/base/about.py` | `pytrackinganalysis/about.py`, `pysurvanalysis/about.py`, `pyegganalysis/about.py` | pyflic is the **origin** of this file (ADR-0024, ADR-0026 here). Three apps keep a **verbatim** copy of `pyflic@30211ab` (2026-11-21), which is `f6fb479` plus `declared_levels`, so that a factor whose levels are not a list never raises. They are PyTrackingAnalysis (`3b97421`, recopied at `1e8ddb4`, 2026-11-21), pySurvAnalysis (`4432d37`, 2026-11-27) and pyEggAnalysis (`622bdd8`, 2026-11-27). Each says so in a note above its docstring, and each `tests/test_about_mirror.py` pins the copy to the SHA-256 of this file at `30211ab`. pySurvAnalysis and pyEggAnalysis also copy `tests/test_about.py`. **This file's docstring still says "PyTrackingAnalysis keeps a verbatim copy of this module"** and names neither of the other two. That line is left as it is: the copies are pinned to this file's text at `30211ab`, so changing it here would put all three behind the origin until each is copied again. Fix the line the next time the module itself changes. It holds what the apps must agree on for the `about:` section a catalogue also writes: the field names, the order written (`KEY_ORDER`), the six factor kinds, the title limit, the shared keys (`SHARED_KEYS`) and the helpers (`clean_about`, `with_meaning`, `declared_levels`, `shared_about`, `start_from`, `about_problems`, `meaning_spread`). **Change it here first, then copy**, and raise the commit in this row and in each copy's note and pin. Everything around it is each app's own and is not mirrored: the editors, the linter, scaffolding, and here `project.about_on_disk` / `with_about` / `without_run`, which read and place the section in a `flic_config.yaml` |
| `pyflic/handover.py` | `pytrackinganalysis/handover.py`, `pysurvanalysis/handover.py`, `pyegganalysis/handover.py` | pyflic is the **origin** of this file, committed here at `e4921bc` (2026-11-28) and unchanged since. It holds what the apps must agree on with the Pletcher Lab's Lab Hub: the person option and its environment variable (`take_person`), how a title names the person (`titled`), and the answer to `version --json` (`clone_commit`, `version_answer`). **Change it here first, then copy.** Its copies: PyTrackingAnalysis (`f58255b`, 2026-11-28) and pySurvAnalysis (`5f8d51f`, 2026-11-28) are **verbatim** but for their header notes. pySurvAnalysis's note names `e4921bc`; PyTrackingAnalysis's still says the commit does not exist yet. pyEggAnalysis copied PyTrackingAnalysis's at `1e3bcc7`, naming `e4921bc` (2026-11-30, `8774b0d`), with two edits ruff asked for: an explicit `check=False` on the `git rev-parse` call, and a formatted slice. What pyEggAnalysis adds around it, `take_handover` (`LABHUB_FOLDER`) and `person_args`, is in its own `apps/handover.py`, not in the copy |

### The 2026-12-10 pass (Phase 0)

The Lab Hub's survey of 2026-12-09 (`SHARED_SHELL_PLAN.md`, *Defects one copy
has fixed and another has not*) listed five defects in pyflic that a sibling
copy had already fixed. All five were carried in, adapted to pyflic's names,
each with a test:

| Defect here | Carried from | Where here | Test |
|---|---|---|---|
| A press outside an open tile panel did not close it. The Hub looked the widget up by the press's global position, which means nothing on Wayland, and a tile passed its press on to its parents | pySurvAnalysis `apps/_hub_tiles.py` and `apps/hub.py` at `b4bd84b` (2026-08-30); pyEggAnalysis has the same | `ui/tiles.py` (`StatusTile.mousePressEvent`, `ClickAwayFilter`), `hub.py` (`_handle_click_away`) | `tests/test_hub_ribbon_ui.py`, *Click-away* |
| No exception hook, so an error in a button's handler aborted the app | pySurvAnalysis `apps/hub.py` (`13a21fb`, 2026-10-03); pyEggAnalysis's `config_editor.py` and `qc_viewer.py` | `gui_env.py` (`install_excepthook`), called by all seven window entry points | `tests/test_excepthook.py` |
| The Hub's task worker swapped the whole process's `sys.stdout` and `sys.stderr` while a task ran, and closing the Hub mid-task destroyed a running thread | PyTrackingAnalysis `apps/common.py` (`_ThreadRouter`, `route_output`, `shutdown_worker`) and `HubWindow.closeEvent` at `2106387` (2026-08-03); pyEggAnalysis's `common.py` is the same | `hub.py` (worker plumbing, `Worker.run`, `closeEvent`) | `tests/test_worker_output.py` |
| With an API key set but its library not installed, the AI narrative failed with a raw `ModuleNotFoundError`. It was not a crash: the Hub's log showed the traceback, and the "Task failed" box showed `ModuleNotFoundError: No module named 'anthropic'` | pySurvAnalysis's `ProviderError` (`ai/anthropic_provider.py`, `ai/openai_provider.py`, `e5f5f31`) | `ai/base.py` (`_import_sdk`), both providers | `tests/test_ai_providers.py` |
| The Plot Editor saved only when asked, so the Hub's Project report and Render figures could not see edits in an editor still open (it is not modal, and the Hub re-reads nothing when it closes) | PyTrackingAnalysis `apps/plot_editor.py` at `287b977` (2026-10-02) and `715463c` (2026-10-06) | `plot_editor.py` (`_save_timer`, `_schedule_save`, `_persist_specs`) | `tests/test_plot_editor_ui.py` |

Not carried, because no defect was listed for pyflic: upstream's atomic write
of `ui.json` (the `ui/settings.py` row).

### The 2026-08-30 pass (the ribbon)

Ported (ADR-0012 here, mirroring upstream's ADR-0012 and its 2026-08-29
follow-ups): the two-row ribbon — wide container tiles (Batch · Project ·
Experiment, `StatusTile(wide=True)` at 1.75×¾) over a collapsible sub-strip of
compact title-only subtiles (Analyze · Plots · Scripts · AI, 38px, status in
the tooltip) that the Experiment group tile expands; the group tile as the one
dimmed-*and*-inert tile (`set_clickable`); one-thing-open-at-a-time between the
group and a container panel; narrow button-column subtile panels; the
three-card Project panel (Create/Load with the three disjoint ways in plus
full-width Validate YAMLs and the always-visible project summary, Experiments,
Analysis built hidden until a Project opens); the Project-level
publication-figure buttons on the Analysis card rather than the Plots panel;
the tile/card color pairing (Batch=LOAD blue, Project=neutral,
Experiment=QC red) with `Category.AI` and upstream's surface palette; the Plot
Editor flushing every style and spec to `plot_specs.yaml` on close (skipping
the write when nothing changed — a look-and-close must not rewrite the file);
and the default `batch` Project Script carrying its explanatory `notes:`, with
its steps spelling out the whole unattended run (analyze → pool → report →
figures) because pyflic's `project_report`, unlike upstream's, does not analyze
members itself.  Tools keeps its chip and panel for now — upstream removed
theirs, and this one is expected to follow.

### The 2026-08-24 pass

Ported: recursive Batch discovery with pruning and relative-path keys, the
Blocked-Member concept and its layout classifier, filing an Unfiled Recording,
the always-shown preflight, the scoped run and its coverage-aware summary,
`StatusTile`'s full dim treatment, `TilePanel._content_height` and `cards()`,
`Card.set_dimmed`/`restyle`, `OutputLog.append_stream`, the `PlotDock` clear bar
and Errors tab, the suppress-tabs switch, "View reports", project-wide YAML
validation, the batch AI narrative, and the sheet-preview/decline switch.

## Not mirrored — deliberate divergences

* **QC is the first subtile.** pyflic's Experiment sub-strip is QC · Analyze ·
  Plots · Scripts · AI (ADR-0012 here). FLIC QC is heavyweight and central —
  per-DFM integrity/bleeding reports and the raw / baselined /
  cumulative-licks signal plots, plus an interactive viewer that decides
  exclusions — and the subtile gives the reports, the viewer, the saved plots,
  and the folder one home beside the analysis they qualify. Upstream folded QC
  into its Load + QC step until 2026-12-08, when it gave QC a subtile of its
  own too (`84947f4`), placed **after** Analyze: Analyze · QC · Plots ·
  Scripts · AI. The order is the divergence now, not the subtile.

* **A Project's children are Members, not replicates** (ADR-0009). Upstream's
  Project holds the same experiment repeated; pyflic's holds different
  experiments addressing one question. Every mirrored surface renames the word,
  and the Combined Analysis keeps `Experiment` as a column because the rows are
  not interchangeable. This is the single biggest reason a shared package would
  need a vocabulary layer.

* **A Project inside a Batch is a `BatchProject`, never a "member".** Upstream
  calls it `BatchMember`, which is free there because its Project's children are
  replicates. Here it would collide head-on: "a member with four members" is a
  sentence this codebase must not be able to write. `normalize_member_key` is
  kept as an alias of `normalize_key` so upstream-shaped calls still resolve.

* **No Removed Regions and no `removed_regions.yaml`.** Upstream's unit is a
  tracking region and its sidecar is new machinery. Here the **Excluded
  Chamber** (`remove_chambers.csv`, active group named by the Design) already
  removes chambers from the analysis population and is already stamped on every
  output, so only the bulk-authoring half was needed — the **Exclusion Sheet**
  (ADR-0010) — plus upstream ADR-0010's **stale rule**, implemented here by
  comparing the declaration's mtime against the saved `feeding_summary.csv`
  rather than by stamping provenance into an on-disk format that R scripts read.

* **"Several recordings here" is not ambiguous.** Upstream refuses to file when
  a directory holds two workbooks, because it cannot tell which is the
  experiment. A FLIC recording is many files — one or more per DFM — so the
  refusal here is narrower and sharper: the same DFM id present both loose and
  in `data/`, which is "which copy", not "which file".

* **No case-insensitive `data/` match.** Upstream's `Experiment._find_subdir`
  takes the first case-insensitive match, so its classifier has to match the
  same way. `load_experiment_yaml` builds `experiment_dir / "data"` and nothing
  else, so a `Data/` here is genuinely invisible to the loader and the
  classifier says so.

* **No `install_desktop.py` and no artifact tabs in the QC viewer.** Not
  ported; nothing here needs them yet.

* **`script_editor/` is not part of this pass.** Upstream's palette height fix
  and its `textformat`-driven inspector changes were left alone; only
  `textformat.py` itself came across, for the Output log.

* **Experiment Types are definitions a lab builds, not classes** (ADR-0019,
  2026-10-18; originates here). Upstream's ADR-0001 keeps its types in code, as
  pyflic did. Here a type is a yaml definition combining Analysis Modules, the
  three shipped types are read-only definitions, a lab builds the rest in an
  Experiment Type Editor, and the data carries a copy (`experiment_type.yaml`).
  The cause is pyflic's own: optogenetic light, layout and controls multiplied
  the assays past what a fixed set of types could name. The siblings: not
  planned. The `ExperimentType` interface the shared surfaces call (`name`,
  `display_name`, `chamber_layout`, `report_set`, `validate`) is unchanged, so a
  later port would not disturb them.

## Keeping this honest

When you copy something new across, add a row. When you edit a file marked
*verbatim*, change its relationship to describe the edit — a row that claims
"verbatim" while the file has diverged is worse than no row at all.
