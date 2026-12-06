---
status: accepted
---

# A run on a loaded member reads `remove_chambers.csv` as it stands

## Context

A member's exclusions (ADR-0010) are applied when it is loaded: the loader
reads `remove_chambers.csv` for the active groups and drops those chambers
from the design.  The Hub keeps the loaded member for as long as it is open,
and hands that same copy to the QC Viewer so the viewer need not parse the
recording again.

The viewer's **Save Exclusions…** writes the file, and the Hub's copy never
saw it.  A starved-against-sated Project showed what that does.  Someone
loaded a member, opened the QC Viewer, chose the chambers to exclude, saved,
and pressed Run analysis.  The run applied the list the file held at load:
three chambers they had let back in stayed out, and so did two the save had
removed.  `feeding_summary.csv`, every figure, the statistics and the
report's *Chambers left out of the results* all described the old list.
Nothing warned them.  The Project's "re-run needed" rule saw a summary newer
than the file and called it current.

The same save erased every `note` in the group, because the viewer's ticks
carry none, and Auto Filter cleared the hand ticks before ticking its own.
With no cutoffs it cleared them all.

## Decision

- **The loader records what it read.**  An Experiment keeps
  `exclusions_read` (its groups' chambers as the file named them, merged),
  `exclusion_notes`, and `excluded_treatments`, each excluded chamber's
  treatment taken before the exclusion removed it from the design.
  `exclusions_read` is `None` when the load applied no group, as the QC
  Viewer's own Load tab does.
- **`Experiment.with_exclusions_as_saved()`** returns the experiment as the
  file stands now.  If the file still names the same chambers of its DFMs,
  it returns itself, with the notes re-read.  If not, it returns the
  experiment loaded again the way it was loaded (`load_slice`, the Design
  re-read), with a phrase naming what is now excluded and what no longer is.
- **The Hub calls it in the worker before every run on the loaded member:**
  Run QC, Run analysis, Generate plots and Experiment Scripts.  A changed file
  is said in the log, the run uses the new member, and the Hub keeps it.
  Nothing is asked: the file is the authority, and the run does what it says.
- **A save keeps the notes of the chambers it keeps.**  `write_exclusions`
  gives a kept chamber the note the file had for it unless the caller names
  that chamber in `notes`; the Exclusion Sheet still writes its own reasons.
- **Auto Filter adds to the ticks already there** and never clears one.
- **The reports name the reason.**  A hand exclusion's Reason is its note
  before where it came from (the member report also fills its Treatment),
  and the Project report's Note column does the same.

## Considered

- **Reload the Hub's member when the viewer saves.**  This catches only the
  viewer; an edit in a spreadsheet or an applied Exclusion Sheet would still
  run stale.  A run that checks the file catches every edit, and costs one
  small CSV read when nothing changed.
- **Refuse the run and ask for a reload.**  This is one more click for an
  answer that is never in doubt.
- **Re-apply exclusions to the loaded member in place.**  Letting a chamber
  back in needs its assignment and factor levels from the config, which is
  what the loader does; a second way to build the design would drift from
  the first.

## Consequences

- A run after a changed file costs one reload, done in the worker like any
  load.
- A copy held anywhere else is not checked: the QC Viewer's own (it re-reads
  the file for its ticks) and a notebook's Experiment.  Batch Runs, Project
  scripts and the CLI load each member fresh, so this does not apply to them.
- When a member is loaded with exclusions applied, its Feeding Summary tab
  still has no row for an excluded chamber; the tick is on the DFM tab.
