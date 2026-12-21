# AI summary

An optional, AI-written narrative of a Project's Combined Analysis, up to about a page
(at most 400 words).

## Making one

Build the Combined Analysis first (the Project panel's **Combine**), then use any of:

- the AI panel's **Generate narrative**, with the **Provider** and **Model** chosen there;
- **AI narrative…** on the Project panel's Analysis card, which needs only a Project open;
- a Project Script's `generate_ai_narrative` step, whose one setting is the **Provider**
  (`anthropic` or `openai`); it uses that provider's default model.

It is saved as `ai_summary.txt` in the Project's `analysis/` folder. While that file
exists, the Project Report includes it, under a warning to check every claim: the one the
Hub's **Create report** writes, `pyflic report`'s and the `report` Job's, and a Project
Script's `project_report` step's when its **Include AI narrative** is ticked.

A Batch Run with **AI narrative of the batch** ticked also writes `batch_ai_narrative.md`
at the batch folder: a synthesis of the Projects' own saved narratives, saying where they
agree and where they do not. A Project with no narrative is skipped.

## What it is given

Exactly what the report's reader sees: the cover text, the pooled figures as images (each
corrected for the experiment where the report corrects it, and captioned), the statistics
table, and the Combined Analysis's tables: `<name>_Summary.csv` and, where they exist,
`_Summary_Facet.csv`, `_PairedYokedDiff.csv`, `_Excluded.csv` and `_ExperimentTests.csv`. Never the rendered PDF, and never raw
per-sample signal data.

## What it must not do

It **summarizes** the pipeline's analysis; it never performs its own. The instructions tell
it that every number it states must appear in the input, that it must say plainly when a
comparison is not significant, and that it should point out where the pooled and
mixed-model p-values disagree — that gap is between-member variation, and it matters.

## It is a derivative of one run

An AI summary describes one Combined Analysis's numbers. Rebuilding the Combined Analysis
**deletes** it, so a stale narrative can never sit beside fresh numbers. Generate it again
afterwards if you still want one.

## Providers and keys

Anthropic or OpenAI, chosen in the AI panel. A provider is offered only when its API key is
present:

```
ANTHROPIC_API_KEY=...
OPENAI_API_KEY=...
```

in your environment or a `.env` file: `~/.config/pyflic/.env`, or a `.env` in the folder
pyFLIC was started from or one above it. Real environment variables always win.

Presence of a key is all that is checked — validity is only discovered when you actually
ask for a summary. A failed generation never blocks a report; you get an error message
instead.
