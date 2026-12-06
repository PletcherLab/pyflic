---
status: accepted
---

# Simple 12-well ships as a type

Extends ADR-0019, which shipped three types (Custom, Hedonic and
ProgressiveRatio), with a fourth.

## Context

The lab's commonest FLIC run is a consumption assay: one fly in each chamber
of a single-well DFM, twelve to a DFM, each chamber offering one food, no
light, and a design of factors and levels such as fed against starved.  It
had no type of its own.  It was analysed as a Custom experiment with
`chamber_layout: single_well`, which says nothing about the assay: a config
had to state the layout, a lit program was taken without a word, and the
report set and modules were Custom's, built for any design.

Analysing a starved-versus-sated Project that way showed two more gaps.  Its
pooled statistics tested licks, events and bout durations but not the time
between feeding events, which the feeding summary carries.  And its Project
Report's *Pooled figures* section was empty: the report drew faceted figures
from the facet table only, which a Project with no Facets does not have.  That
had been so since the Project Report's first draft, for every type.

## Decision

- **pyflic ships `Simple12Well`, shown as *Simple 12-well*,** read-only, beside
  the other three (`experiment_types/shipped/simple_12well.yaml`):
  - the `single_well` Chamber Layout, owned: its config states neither
    `chamber_layout:` nor `params.chamber_size`;
  - `light: none`.  A program that lights a well fails to load.  A program
    whose wells are all `Off` runs nothing, so the `Program.txt` PyMCU writes
    for an unlit run is welcome;
  - no Analysis Module, no factor names and no Treatment control.  The
    Design names its own factors and levels, as for Custom;
  - no constants beyond the signal-ceiling cutoff every type has;
  - a report set of faceted licks, events and median duration, and licks and
    events over time.  Nothing that needs two wells.
- **It ships rather than living in a lab library.**  Every machine with
  pyFLIC has it, the data carries no `experiment_type.yaml` copy, and no copy
  can drift from a master.  The name is an identifier, as `experiment_type:`
  needs.  `SingleWell` could not be used: `single_well` is a retired type
  name that now names a layout, and names compare without case or
  underscores.
- **A single-well layout's treatment comparisons test the time between
  feeding events,** `MedTimeBtw` and `MeanTimeBtw`, beside `Licks`, `Events`,
  `MedDuration` and `MeanDuration`.  This applies in a member's report and in
  its Project's Combined Analysis, which share one list
  (`metrics.SINGLE_WELL_TESTED`).  The list belongs to the layout, so a Custom
  single-well Project tests the same metrics.  Signal intensity (`MeanInt`,
  `MedianInt`) stays in the feeding summary and the report's appendix figure,
  untested.  Scott chose this on 2026-12-06.
- **A chamber with no feeding event is left out of the time between events**
  in those comparisons, and in the member report's figures of it, as it is
  already left out of the bout durations.  R's `Get.Intervals` rule, which the
  feeding summary keeps, gives such a chamber one interval: the whole window.
  A sated fly that never fed would otherwise enter the test at the length of
  the recording.  `feeding_summary.csv` keeps R's value, so R parity is
  unchanged (`analytics.BETWEEN_EVENT_METRICS`).  Scott chose this on
  2026-12-06 too.
- **A Project with no Facets draws its pooled figures** from the pooled
  summary, as the Plot Editor already did (`pubfigures.project_frames`).  The
  statistics still read the facet table as before.

Rejected:

- **Custom with `chamber_layout: single_well`, as before.**  It accepts any
  light, and the type it names says nothing about the assay.
- **A lab type.**  The assay is the lab's standard one, not one study's, and a
  lab type must be copied beside every Project that uses it.
- **No time between events in the feeding summary for a chamber that never
  fed.**  It would change a column R computes the same way, for every layout,
  and every summary already saved and cached.
- **A type key listing the metrics to test.**  The metrics a comparison can
  test follow from the data's shape, which the layout decides.
- **Turning the light QC off for a type that expects no light.**  Under
  `optogenetics: auto`, a firmware-4 `Program.txt` with every well `Off` still
  puts its DFMs under the light QC, which then fails any light at all: a
  check that the LED stayed dark, as for Hedonic.  `optogenetics: no` in the
  Design turns it off.

## Consequences

- A config naming `Simple12Well` needs a pyFLIC that ships it.  An older one
  refuses the name and lists the types it knows.
- A Custom single-well Project becomes one of this type by naming
  `experiment_type: Simple12Well` in its design instead of `chamber_layout:`.
  Saving the design in its editor drops the two-well settings an older
  single-well design may still carry (`pi_direction`,
  `correct_for_dual_feeding`).
- Every single-well `Stats.txt` and report has two more comparisons per
  Facet, and a member's report has one more row of figures.
- Time courses in a Project Report still need each member's binned summary,
  for this type as for every other.
