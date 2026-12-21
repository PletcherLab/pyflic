# Mirrored files

**The shared shell is pyLabKit now** (2026-12-10, Phase 3 of the Lab Hub's
`docs/SHARED_SHELL_PLAN.md`; the Lab Hub's ADR-0012). The parts the analysis
apps share live in the library `labkit` (the clone `../pyLabKit`), and pyflic
imports them: `appinfo`, `about`, `handover`, `version`, `gui_env`, `worker`
(the Hub's task worker and its wait on close), the UI kit (`labkit.ui`: theme,
icons, widgets, tiles, zoom, settings, fonts, textformat, the exception hook),
the in-app manual's reader (`labkit.help`), the AI providers (`labkit.ai`), the
publication-figure core (`labkit.figures`), the changed-on-disk question, the
Exclusion Groups file and `ColumnShares` (`labkit.description`), and the test
setup (`labkit.testing`). Where each came from, and what each app passes it,
is `../pyLabKit/ORIGINS.md`. pyflic keeps no copy of them. Its choices for them
are in `pyflic/__init__.py` (the identity), `pyflic/base/ui/__init__.py` (the
extra glyphs, the theme's options, the dock's labels, the error wording, the
`?` button), `pyflic/help/__init__.py` (the manual and its labels),
`pyflic/base/ai/__init__.py` (the old names), `pubfigures.py` (its fields and
fonts), `exclusions.py` (`FORMAT`), `experiment_editor.py` (`DISK_QUESTION`)
and `hub.py` (`StatusTile`, the ribbon's geometry).

Much of what moved **originated here**, and ORIGINS.md names `pyflic@73fb65f`
as its start: `about.py` and `handover.py` (which the three siblings copied),
`ui/widgets.py`, `ui/icons.py`, `ui/settings.py`, `ui/__init__.py`,
`ui/fonts.py`, the fixed-width log of `ui/textformat.py`, the zoom views and
the help reader (`help/topics.py`, `window.py`, `button.py`, `toc.py`'s
lookups). Change them in `../pyLabKit`, following its `CLAUDE.md`, not here.

What is left below is what pyflic still copies from a sibling, or originated
and still holds: its windows, its domain and its own report engine. The cost of
a copy is drift; this file makes it visible.

**Format note.** This file's shape and conventions are owned by pySurvAnalysis,
which introduced the ledger; pyflic follows the convention, it does not define
it.

**Upstream baseline:** `PyTrackingAnalysis@067e38e` (2026-08-30), raised from
`8d71a42` by the ribbon pass below. Later carries name their own commits.

| File here | Upstream path | Relationship |
|---|---|---|
| `pyflic/base/layout.py` | `pytrackinganalysis/layout.py` | **structure ported, body rewritten** — same `classify` / members-in contract, the same "decide with the loader's own rule" principle, and the same filing allowlist. The recording is many `DFM*.csv` rather than one workbook, so "several recordings here" is normal and the ambiguity is "which copy", not "which file". Since 2026-10-17 a `DFM99_*.csv` (the Environmental Monitor's id) is filed with the recording but is never a DFM, so it alone does not make a folder experiment-shaped. Since 2026-11-17 it carries upstream's ADR-0018 resolver as ADR-0021 here, ported from `PyTrackingAnalysis@e91adf5` (made on branch `referenced-data`; on upstream's `main` and `alpha_trial` since): `DATA_FOLDER_KEY`, `DataLocation` (plus `describe()`, not upstream's), `DataLocationError`, `configured_data_folder`, `resolve_data_folder`, `data_location`, `require_data_location` (which also takes `config=`), `classify` split into `_classify` / `_classify_referenced`, the `DUPLICATE` status, `DataLocations` and `duplicate_detail` in `members_in`, and `plan_filing` refusing a referencing Member. Two divergences: "a recording of its own" is pyflic's — any DFM export or `Program.txt` / `Messages.csv` / `Baselines.csv` in the Member's own `data/`, and at its root only the DFM exports the loader would find — where upstream counts workbooks and export CSVs; and without the key the resolver keeps pyflic's exact-case `data/` (see the divergence below). **The other way:** `flic_member.yaml`, `ConfigLocation`, `config_location` and `config_path`, a Member reading its recording's own config (ADR-0031), **originated here** (2026-11-22, `0436b56`). Upstream copied them as `tracking_member.yaml` and its own `ConfigLocation` (2026-11-27, `2277100`, its ADR-0020, "as pyflic's ADR-0031 did") **Same fixes 2026-12-12** (the Windows and macOS review): `resolve_data_folder` reads a backslash as a separator on POSIX too, and `plan_filing` (with `recording_folder.plan`) leaves `SYSTEM_FILES` (`Thumbs.db`, `ehthumbs.db`, `desktop.ini`, `Icon\r`) where they are. pyLabKit's `labkit/project/layout.py` and upstream's copy made the same two fixes that day, so the change is the same in all three |
| `pyflic/base/batch.py` | `pytrackinganalysis/batch.py` | **structure ported, much of it line for line** (earlier recorded as "reimplemented"): recursive walk with pruning, `project_kind`, relative-path keys, scoped `run_batch`, coverage-aware summary, lazy `batch.yaml`, `resolve_designated_script` central→own→built-in with no implicit fallback. Thirteen module-level functions and classes share a name with upstream's. Set docstrings and comments aside, and `load_batch_file`, `discover` and `_has_report` are identical to upstream's; most of the rest differ only in names (`discover_projects` for `discover_members`, `members_in` for `experiments_in`, a Project's file names). `_Walk`, `run_batch`, `resolve_designated_script` and `save_batch_designation` differ in substance. pyflic's designation save refuses to write over a `batch.yaml` it cannot read; upstream's starts again from an empty one. Upstream's `BatchMember` is `BatchProject` here (see the divergence below). Since 2026-12-20 (the Lab Hub's batch plan, BS-A1) two more differ: `scope_sheet_rows` and `row_project_key` take the Batch root and keep a sheet row in another case where the disk opens the same folder (`os.path.samefile`, the audit's D25), and `run_batch` lists the failed Projects first and ends on one line naming those that did not complete (decision 2); upstream's do neither |
| `pyflic/base/batch_preflight.py` | `pytrackinganalysis/apps/batch_preflight.py` | **structure ported** — same always-shown review modal, tree of Projects → blocked children, reason-matched repair, Rescan, derive-don't-remember check state. Its sheet section previews an Exclusion Sheet rather than a Removal Sheet |
| `pyflic/base/exclusion_sheet.py` | `pytrackinganalysis/removals.py` (sheet half only) | **reimplemented** on the same contract — `find_sheet` / `read_sheet` / `plan_sheet` / `apply_sheet`, standing-declaration-wins, conflict reporting, root-escape refusal. The unit is a chamber, and the target is the Member's existing `remove_chambers.csv` rather than a new sidecar |
| `pyflic/base/exclusions.py` | — | pyflic is the **origin** (2026-04-23, `c06fd92`). pySurvAnalysis modelled `pysurvanalysis/exclusions.py` on it (2026-04-25, `68a4781`; its docstring says so): the same groups in `remove_chambers.csv`, without the `dfm_id` column. pyEggAnalysis ported pySurvAnalysis's (`domain/exclusions.py`, wells and timepoints, written atomically). **Since 2026-12-10 the reading and writing are pyLabKit's** (`labkit.description.exclusions`, which started from pyEggAnalysis's), told pyflic's file by `FORMAT`: `remove_chambers.csv` is written byte for byte as before, CRLF and all, because R scripts read it. pyflic keeps its functions' names and answers over it, an unreadable file still raises `OSError` on write, and `read_csv_text` stays here for the Exclusion Sheet. The one change: a header is now matched case-insensitively and trimmed |
| `pyflic/base/qc_viewer.py` (`_CornerFittingTabBar`) | pyLabKit `labkit/ui/widgets.py` (`_CornerFittingTabBar`, the `PlotDock`'s tab bar; HI1, `8cacd44`, not yet merged) | **copied small** (2026-12-20, the Lab Hub's EX-flic): a tab bar whose tabs are at least as tall as the tab widget's corner, so the 36-pixel `?` that `_follow_tabs` puts there shows whole. pyLabKit's class is private, so it is copied rather than imported. Two differences: the corner here is the `?` itself, whose fixed size (36) is larger than its size hint (35), so the larger of the two is asked for; and the corner is set once, before any tab, so there is no `relayout` to follow a corner that grows. If pyLabKit makes its class public, import it and drop this copy |
| `pyflic/base/experiment_editor.py` (`FactorTable`, `MeaningTable`, the About tab) | — | pyflic is the **origin** (2026-11-21, `8a528e2`). pyEggAnalysis copied `_ColumnShares` (2026-11-22, `aa25ef5`) as `ColumnShares` (2026-12-01, `b731951`), and upstream took pyEggAnalysis's (2026-12-01, `a588094`). **Since 2026-12-10 `ColumnShares` is pyLabKit's** (`labkit.description.design_tables`), the same code. The **factor and meaning tables** were laid out after `FactorTable` and `MeaningTable` by both siblings, the same day (pyEggAnalysis `b4d53db`, `123d831`; upstream `a588094`), but each built its own, and pyLabKit's `DesignTables` started from pyEggAnalysis's. pyflic keeps its two tables: pyLabKit's add a dialog for levels, move buttons and renames carried into the units, which would change what a person sees and does here. The **About tab** (`_build_about_page`) is pyflic's own and stays here for the same reason: pyLabKit's `AboutForm` is pyEggAnalysis's form. The **changed-on-disk question** is pyLabKit's (`labkit.description.disk_conflict`), asked in pyflic's words (`DISK_QUESTION`): its title and text, Reload as the accepting button, and Escape not taken for Cancel, as before |
| `pyflic/base/hub.py` | `pytrackinganalysis/apps/hub.py` | **structure ported, body rewritten** — same tile strip and panel model, FLIC domain. Now also the cached recursive scan, the batch table with keys/status/red rows/context menu/check column, card dimming, always-lit Batch and Project tiles, tab suppression, stream logging, "View reports", and project-wide YAML validation. Double-clicking a Batch row opens its Project. Double-clicking a member loads it and shows the Experiment sub-strip, opening no panel (since 2026-09-22, `9fe42d1`; ADR-0012 had it open QC, and earlier still it opened Analyze). The QC, Analyze and Plots panels are a **Selection** over one button each (ADR-0018, 2026-10-18), following **pySurvAnalysis's** ADR-0012, not upstream. Since 2026-11-17 **Copy config from…** leaves out `data_folder:` (ADR-0021), rewriting the YAML only when the source had the key, as upstream's does (`PyTrackingAnalysis@e91adf5`). **Since 2026-12-10 the shell around it is pyLabKit's:** the tiles, the tile panels, the status panel and the click-away filter (`labkit.ui.tiles`; `StatusTile` here sets the ribbon's geometry, 1.75×¾ wide tiles and 96–150 px chips); the task worker and the wait on close (`labkit.worker`: `TaskWorker`, whose `returned` hands the Hub the task's result, and `shutdown_worker(unblock_on_timeout=True)`, so a wait that runs out still lets the result reach the Hub that stays open); and the exception hook (`labkit.ui.excepthook`, writing to the Output and Errors tabs). Two differences from upstream's close stay here: the question comes before the click-away filter is removed, so a close called off leaves the Hub whole; and, since 2026-12-20 (the Lab Hub's batch plan, BS-A2, D10), closing the Hub first asks each open Script Editor, the Hub's child, about its unsaved work, and a Cancel there keeps the Hub open |
| `pyflic/base/hub.py` (`MemberConfigsDialog`) | `ExperimentConfigsDialog` in `pytrackinganalysis/apps/hub.py` (2026-08-21, `2f228aa`) | **structure ported, body rewritten** (pyflic `dfe4d48`, 2026-08-25): every immediate subdirectory of the Project with its config status, a missing config scaffolded from the design, an existing one opened for editing, and the Batch preflight opening the same dialog for a "no config" repair. Here the scaffold is a design-conformant `dfms:` block, Edit opens the Experiment Editor and **All settings** the Config Editor, and the dialog is window-modal so the editor it opens takes input. pySurvAnalysis's `MemberConfigsDialog` (`apps/project_dialogs.py`) also comes from upstream's, not from this one |
| `pyflic/base/plot_editor.py` | `pytrackinganalysis/apps/plot_editor.py` | **structure ported, body rewritten** — same Spec/Style split, same one-plot-at-a-time model (a **Plot combo** in the toolbar, never a checkable list: only one figure can be previewed, and a Project's figure set is not something the editor curates), same lazily-created Specs and `Restore defaults` reset. Now also the single controls column of four group boxes (Style / This plot / Facets / Treatments), the per-facet width and height, the three-column Treatments table, and the fit-to-pane preview. pyflic keeps its explicit **Save** button and its *write nothing when nothing changed* rule. Since 2026-12-10 it also **autosaves**: an edit reaches `plot_specs.yaml` half a second after it is made; the open Project's edits are saved before another Project is opened; and an autosave that fails says so in the status bar. This is carried from upstream at `287b977` (2026-10-02), with the quiet status-bar report of `715463c` (2026-10-06): the Hub's Project report and its Render figures read that file, and could not see the edits in an editor still open. Unlike upstream's, the autosave and the close still write nothing when nothing changed |
| `pyflic/base/pubfigures.py` | `pytrackinganalysis/pubfigures.py` | **structure ported, body extended** (pyflic `e0cb983`, 2026-08-22): the same `PlotSpec` / `PlotStyle` / `ProjectSpecs` model and `plot_specs.yaml`. pyflic has three spec families where upstream has one (faceted, time course, the Progressive Ratio scatters), plus the light measures, a Slice per Spec, and a figure set the editor does not curate (the module docstring). **Since 2026-12-10 the core is pyLabKit's** (`labkit.figures`: the base `PlotStyle` and `PlotSpec` and their forgiving reading, `ProjectSpecs`, `resolve_font_family`, `effective_width_mm`, the renderer and `save_figure`). pyflic keeps its fields, its key order (so `plot_specs.yaml` is written byte for byte as before), its font fallbacks, its plot kinds, `default_spec`, every builder and `render_all`. pySurvAnalysis and pyEggAnalysis built theirs from upstream's, not this one |
| `pyflic/base/ai/payload.py` | `pytrackinganalysis/ai/payload.py` (`df77b7a`) | **reimplemented** on the same rule (the reader's own text, the figures as PNGs and the small summary CSVs, never raw data; `MAX_IMAGES`, `MAX_CSV_CHARS`): it builds a Project's payload (`build_project_payload`, `PROJECT_INSTRUCTIONS`), where upstream's builds one experiment's. `SummaryPayload` lives here since 2026-12-10 (it was in `ai/base.py`, now gone) |
| `pyflic/base/ai/__init__.py` | `pytrackinganalysis/batch.py` (narrative half) | **reimplemented** — `generate_batch_narrative` synthesizes the Projects' own narratives into one at the Batch root, on the same "synthesis, not pooling" contract. **Since 2026-12-10 the providers are pyLabKit's** (`labkit.ai`); the old names (`AISummaryError`, `AISummarizer`, `AnthropicSummarizer`, `OpenAISummarizer`, `get_summarizer`) are kept as aliases of its names |
| `pyflic/base/report_layout.py`, `pyflic/base/report_markdown.py` | — | pyflic's **own** report engine: matplotlib pages laid out on US Letter, and the Markdown beside them. It is not the report block model the three siblings share (`labkit.report`), and it stays here unless pyflic moves to that model |
| `pyflic/help/toc.py`, `pyflic/help/content/` | — | pyflic's **own** pages and contents (sections and reading guides). The reader that shows them, and the lookups that were in `toc.py`, are pyLabKit's since 2026-12-10 (`labkit.help`, which started from pyflic's) |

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
of `ui.json`. Since 2026-12-10 the click-away, the exception hook, the task
worker and the named missing AI library are pyLabKit's code (`labkit.ui.tiles`,
`labkit.ui.excepthook`, `labkit.worker`, `labkit.ai`), and `ui.json` is written
atomically there; the tests named above still hold pyflic to them.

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

* **No desktop install and no artifact tabs in the QC viewer.** pyLabKit has
  `install_desktop`, but nothing here calls it yet.

* **`script_editor/` is not part of this pass.** Upstream's palette height fix
  and its `textformat`-driven inspector changes were left alone
  (`textformat` itself is pyLabKit's since 2026-12-10).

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
