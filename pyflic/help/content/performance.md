# Performance and caching

Loading is the expensive step in pyFLIC: reading CSVs, subtracting baselines, and running
detection across every well of every device. Everything after it is comparatively cheap.
These are the levers.

## Parallel loading

```python
exp = load_experiment_yaml(path, parallel=True)
```

DFMs are loaded concurrently. It is on by default — in the loader and in the Hub's **Load
DFMs in parallel** option — and worth keeping on for any experiment with more than one
device. Turn it off (`parallel=False`, or untick the option) only to debug a load, or on a
machine with a slow disk. A script's `load` step changes nothing: the member is loaded
before the script runs, so its `parallel` is ignored.

## The disk cache

With `use_disk_cache=True` (the default), the computed feeding summary is cached in
`<experiment directory>/.pyflic_cache/`.

The cache key is derived from the **SHA-256 hash of the configuration file** together with
the **modification times and sizes of every DFM CSV** in `data/` (or the folder
`data_folder` names), and of `Program.txt`, `Messages.csv` and `Baselines.csv` there when
present, and from the time range and lick transform asked for, the Project design's
`global:` a member inherits, the chambers its exclusion groups removed, and the Slice.
Change a parameter, edit the configuration, or replace a data file, and the key changes and
the cache is bypassed automatically. A pyFLIC release that changes how the summary is
computed retires the old entries the same way.

That construction is why you almost never need to clear it: a stale entry cannot be
served for changed inputs. Clearing is a disk-space operation, not a correctness one.

```bash
pyflic clear-cache /path/to/experiment
```

```python
from pathlib import Path
from pyflic.base import cache
cache.clear(Path("/path/to/experiment"))
```

The directory is safe to delete by hand, and safe to exclude from version control — add
`.pyflic_cache/` to your `.gitignore`.

One caveat worth knowing: the key uses CSV modification time and size, not a content hash,
for speed. A file edited in place to exactly the same size within the same timestamp
resolution would not invalidate the cache. This does not happen with rig output, but if you
are generating synthetic test data programmatically, clear the cache between runs.

## Lazy loading

```python
exp = load_experiment_yaml(path, eager=False)
```

Skips pre-computing the feeding summary at load time. Use it when you only want to inspect
raw data or run the QC viewer — the summary is computed on demand if you later ask for it.

## Restricting the time range

```python
exp = load_experiment_yaml(path, range_minutes=(0, 240))
```

Analysing a window rather than a whole multi-day recording is often the largest saving
available. Outputs still go to `analysis/`, so a ranged run replaces the whole-recording
results there. To analyse a part of a recording on its own, beside the whole, declare a
[Slice](concepts-slices.md), whose outputs go to `slices/<name>/`; to compare phases of
one recording within one analysis, use [Facets](concepts-facets.md).

## In the hub

**Load DFMs in parallel** and the **Workers** count (`auto` by default) sit under *Load
options* on the Project panel's Experiments card, below the members table. Figures are embedded as static images, rasterised once and released, so many tabs
cost little memory; **Clear Tabs** in the output area closes them all. During a Batch Run,
**Suppress new plot / output tabs** stops them being created at all. **Clear cache** on the
Tools panel clears the loaded member's cache, or, with only a Project open, every member's.

---

Related: [Python API](python-api.md) · [Analysis Hub](app-hub.md) ·
[Troubleshooting](troubleshooting.md)
