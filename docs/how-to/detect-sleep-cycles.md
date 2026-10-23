# How to Finalize Sleep Cycles & Stage Durations

This guide shows you how to run the **post-detection finalize step**: detect
NREM-REM sleep cycles from a scored hypnogram and populate the events database
with per-cycle boundaries, per-stage sleep durations, and cycle-tagged events.

This is not a peer detector alongside spindles, slow waves, or K-complexes —
it doesn't detect anything from the raw EEG signal. Run it **once, after**
event detection has already populated the events database (or as a standalone
backfill against a database you detected into previously); it reads only the
scored hypnogram and the events already in the database.

!!! info "Since 4.3, a detection run does this automatically"
    `detect_spindles`, `detect_slow_waves` and `detect_kcomplexes` now call
    `finalize_cycles_and_durations` themselves after a run (via
    `dbwrite.ensure_cycles_populated` / `dbwrite.tag_run_cycles`), so
    `sleep_cycles`, `stage_durations` and `events.cycle` are normally already
    populated without you calling this page's steps yourself. It's a no-op on
    the second and later detector run against a subject that already has
    cycles stored. You still need this page directly for: a database detected
    into before 4.3, a subject whose cycle back-fill failed and was logged
    (a completed detection is never lost to a cycle-detection failure), or
    finer control over `methods`/`wake_thresh`/`nrem_min`/`rem_min` than the
    automatic call uses (`('2022', '1979')`, `tag_method='2022'`, detector
    defaults — not currently overridable from `detect_*`). Either way, the
    annotation XML is never written by a detection run itself — see
    [What lands in the database](direct-to-database-detection.md#cycles-and-stage-durations-populate-automatically).

    A detection run **never re-detects stored cycles**. Cycles you stored
    with your own thresholds (a backfill with a shorter Wake bout, say) stay as
    they are; only `finalize_cycles_and_durations`, or
    `ensure_cycles_populated(..., force=True)`, recomputes them. What a
    detection run does add is missing per-cycle coverage: if a cut
    recording already has cycles but no `analysed_time_cycles` rows for the
    run's stages and reject set, those rows are computed from the **stored**
    cycles, with one INFO line saying how many were added.

    A recording staged from its stage events has no full-night hypnogram, so
    its cycles can never be computed. The first finalize records that as
    "cycles unavailable" (a `stage_durations` row with `time_base='cut'` and no
    `sleep_cycles` rows). Later detection runs skip the step with one INFO
    line instead of retrying and logging the ERROR again. To get cycles,
    re-annotate the recording so the sidecar holds a full-night hypnogram,
    then run `finalize_cycles_and_durations`.

## When to use this

**Problem:** You have detected events (spindles, slow waves, K-complexes)
across a night, but `events.cycle` is empty, there's no per-cycle NREM/REM
breakdown, and no per-stage minute totals — every downstream analysis that
needs "which cycle did this spindle fall in" or "how many minutes of N3" has
nothing to query.

**Solution:** Call `finalize_cycles_and_durations`. A single call detects
sleep cycles under both definitions, writes them to the `sleep_cycles` table,
computes per-stage minutes into `stage_durations`, tags every event in
`events.cycle`, and writes cycle markers back into the annotation XML so the
review GUI shows cycle bands. All writes are idempotent, so re-running is
always safe.

## The two cycle definitions

Two NREM-REM cycle definitions are supported via `method`. Both work on
30-s epochs by default and treat artefact/unscored epochs as wake.

- **`'2022'`** (default `tag_method`) — the modified rule. An NREM period is
  a run of NREM sleep longer than `nrem_min` epochs (15 min) within which
  wake bouts of up to `wake_thresh` epochs (5 min) are absorbed; a longer
  awakening ends the period. The period starts at its first N2/N3 epoch
  (`nrem_onset='n2n3'`; pass `'any'` for the pre-4.5 any-stage onset) and
  ends on its last NREM epoch. The REM segment of a cycle is everything from
  the end of the NREM period to the start of the next one, whatever stages it
  holds, with no minimum REM duration, so every NREM period yields a cycle.
  The last segment ends at the last sleep epoch of the night; trailing wake
  is outside every cycle. Sources: Feinberg & Floyd 1979 for the 15-min NREM
  minimum, Hartmann 1968 / Talukder 2023 for the 5-min wake tolerance,
  Aeschbach & Borbély 1993 for the segment-as-REM-period, Březinová 1974 and
  Le Bon 2002 for the absent REM minimum.
- **`'1979'`** — Feinberg & Floyd (1979, *Psychophysiology* 16:283). Sleep
  onset is the first N2/N3 epoch. REM runs separated by fewer than `nrem_min`
  epochs of NREM sleep (`rem_gap`, default = `nrem_min`) form one REM
  episode. A REM episode is a REM period if it holds at least `rem_min` REM
  epochs (5 min); the first REM period of the night needs only one REM epoch,
  and a REM episode that appears before `nrem_min` epochs of NREM sleep have
  accumulated is a sleep-onset REM episode, absorbed and flagged `sorem` on
  cycle 1. Shorter later episodes are absorbed into the surrounding NREM
  period (their minutes appear in `rem_in_nremp_min`). Wake is never a
  boundary; it is only subtracted from `nrem_sleep_min`. NREM period *i* runs
  from the first N2/N3 epoch after REM period *i-1* to the epoch before REM
  period *i*, and the segment of cycle *i* runs from the first REM epoch of
  REM period *i* to the epoch before NREM period *i+1* (the paper's NREM
  cycle, stage-2 onset to stage-2 onset). A trailing NREM period with at
  least `nrem_min` epochs of NREM sleep and no REM period is returned as an
  incomplete final cycle, as the paper carries such periods forward.

Every cycle dict carries clock-time durations (`nrem_dur_min`, `rem_dur_min`,
`cycle_dur_min`), sleep-only durations (`nrem_n23_dur_min`, `nrem_sleep_min`,
`rem_sleep_min`, `rem_in_nremp_min`, `wake_in_seg_min`), a `rem_class`
(`'full'` when the segment holds at least `rem_min` REM epochs, `'short'`
for fewer but at least one, `'none'`), and `complete` — `False` on the final
cycle when fewer than `completion_min` sleep epochs (`'2022'`) or NREM
epochs (`'1979'`) follow it, Feinberg & Floyd's end-of-night rule. The
`sleep_cycles` table stores the original columns only; the extra keys are
available from the returned dicts.

!!! warning "Behaviour change in 4.5"
    Before 4.5, `'2022'` started NREM periods at any NREM stage and counted
    trailing wake in the last segment, and `'1979'` was a REM-closed variant
    of `'2022'` that merged unpaired NREM periods forward. Cycles stored in
    a database by an earlier release keep the old definitions until
    `examples/backfill_cycles.py` is re-run against it.

By default `finalize_cycles_and_durations` detects and stores **both**
definitions side by side in `sleep_cycles` (keyed by `(subject, method)`), but
only `tag_method` (`'2022'` by default) owns `events.cycle` and the XML cycle
markers, since a single event can only carry one cycle number.

## Run it after detection (fresh database)

Mirror
[`examples/hdEEG_cycle_detector.py`](https://github.com/TancyKao/TurtleWave-hdEEG/blob/master/examples/hdEEG_cycle_detector.py):

```python
import os
from turtlewave_hdEEG import (CustomAnnotations, existing_db_in,
                              finalize_cycles_and_durations)

root_dir = "data/sub-001js/ses-1/"
annot_file = os.path.join(root_dir, "wonambi", "sub-001js_annotations.xml")
# The database in that folder: neural_events.db (before 4.7) or
# <recording>_neural_events.db (4.7 and later).
db_path = existing_db_in(os.path.join(root_dir, "wonambi"))
subject = "sub-001js"

annot = CustomAnnotations(annot_file)

# Detects cycles for both '2022' and '1979', writes stage durations, tags
# events.cycle with the '2022' definition, and writes '2022' XML markers.
cycles_by_method = finalize_cycles_and_durations(
    annot,
    db_path,
    subject=subject,
    # Defaults; override if needed:
    # methods=('2022', '1979'),  # cycle definitions to store
    # tag_method='2022',         # which definition owns events.cycle + XML
    # wake_thresh=10,            # max Wake epochs absorbed into NREM
    # nrem_min=30,               # min NREM epochs to count as an NREM period
    # rem_min=10,                # min REM epochs for a REM period (1979 only)
    # nrem_onset='n2n3',         # where a '2022' NREM period starts
)

for method, cycles in cycles_by_method.items():
    print(f"Method '{method}': {len(cycles)} cycle(s)")
    for c in cycles:
        print(f"  cycle {c['cycle_number']}: "
              f"NREM {c['nrem_dur_min']:.1f} min, "
              f"REM {c['rem_dur_min']:.1f} min, "
              f"total {c['cycle_dur_min']:.1f} min "
              f"(start {c['nrem_start_sec']:.0f}s)")
```

`finalize_cycles_and_durations` returns `{method: [cycle dicts]}` for every
method requested. Each cycle dict carries `cycle_number`, `method`,
epoch/second boundaries (`nrem_start_epoch`, `nrem_end_epoch`,
`rem_start_epoch`, `rem_end_epoch`, `nrem_start_sec`, `nrem_end_sec`,
`rem_end_sec`), durations `nrem_dur_min`, `nrem_n23_dur_min` (N2+N3
minutes only), `nrem_sleep_min`, `rem_dur_min`, `rem_sleep_min`,
`rem_in_nremp_min`, `wake_in_seg_min`, `cycle_dur_min`, plus `rem_class`,
`complete` and `sorem`.

## Backfill an existing database (batch)

If you already have a fleet of events databases with events detected
but no cycle/duration data, run the same finalize call over every subject.
Mirror
[`examples/backfill_cycles.py`](https://github.com/TancyKao/TurtleWave-hdEEG/blob/master/examples/backfill_cycles.py):

```python
import glob
import os

from turtlewave_hdEEG import (CustomAnnotations, existing_db_in,
                              finalize_cycles_and_durations)

ROOT = "/path/to/subjects_root"

for name in sorted(os.listdir(ROOT)):
    subj_dir = os.path.join(ROOT, name)
    wonambi_dir = os.path.join(subj_dir, "wonambi")
    db_path = existing_db_in(wonambi_dir)   # either database name
    if db_path is None:
        continue  # not a subject folder with a detection DB

    xmls = sorted(glob.glob(os.path.join(wonambi_dir, "sub-*.xml")))
    if not xmls:
        print(f"[{name}] no annotation XML found, skipping")
        continue

    annot = CustomAnnotations(xmls[0])
    cycles_by_method = finalize_cycles_and_durations(
        annot, db_path, subject=name)
    summary = ", ".join(f"{m}={len(c)} cyc" for m, c in cycles_by_method.items())
    print(f"[{name}] {summary}")
```

Passing the bare folder name (`name`, e.g. `'10sd'`) as `subject` above is
fine as written: `subject` is normalised to the canonical `sub-` form on
write (and on every read, e.g. by `density.event_density`), so `'10sd'` and
`'sub-10sd'` name the same recording throughout `sleep_cycles`,
`stage_durations`, `analysed_time` and `pac_coupling`.

If an earlier run already wrote `sleep_cycles`/`stage_durations` rows under a
different, non-canonical spelling of this recording's subject (e.g. `'10sd'`
from a script that predates normalisation, alongside a later run's
`'sub-10sd'`), re-running `store_cycles_to_database` / `store_stage_durations`
replaces those older-spelling rows rather than leaving them alongside the new
ones — `stage_durations` in particular has one row per subject as its whole
contract, and a stale second spelling would double any total computed from
it. A `logger.warning` names every older spelling found and how many rows it
replaced, so check the log after a re-run on a recording you've run under
more than one subject spelling.

`examples/backfill_cycles.py` is a hardened, ready-to-run version of this loop
(subject-id derivation, per-subject try/except so one bad folder doesn't abort
the batch, and a PASS/FAIL summary). A subject whose database write succeeds
but whose PNG cannot be drawn (missing matplotlib, an unwritable output
directory, a headless-backend problem) still counts as a **PASS**, with an
extra `WARN: database written, plot skipped` line naming the error — the
derived tables (`sleep_cycles`, `stage_durations`, `events.cycle`) are the
deliverable, and the plot is a convenience the script can redraw on a later
run. Only a failure at or before the database write counts as FAIL. The
final tally names how many passing subjects had their plot skipped:

```bash
# 1. See which databases and XMLs would be modified, then exit
python examples/backfill_cycles.py --root /data/study --dry-run

# 2. Run it; it lists the files and asks before writing
python examples/backfill_cycles.py --root /data/study

# Only some subjects, no question asked (needed without a terminal)
python examples/backfill_cycles.py --root /data/study --subjects sub-01 sub-02 --yes
```

`--root` is required: the folder holding one subfolder per subject, each with
`wonambi/neural_events.db` or `wonambi/<recording>_neural_events.db` and a
`sub-*.xml`. A `wonambi/` folder with more than one database is an error. `--subjects` lists subfolder
names (default: every folder that has a database). `--dry-run` prints what
would be modified and exits. Without `--yes` the script lists every database
and XML it will write and asks `Proceed? [y/N]`; with no terminal (a batch job,
a pipe) it aborts without writing unless you pass `--yes`.

The thresholds are options too, in minutes, plus the epoch
length used to convert them for `detect_cycles`: `--wake-thresh-min` (minutes
of Wake absorbed into a surrounding NREM period; library default 5 min, i.e.
`wake_thresh=10` epochs at 30 s — a Wake bout **up to and including** this
many minutes is absorbed), `--nrem-min-min` (minimum length of an NREM period
to count at all; library default 15 min, i.e. `nrem_min=30` epochs — an
NREM run must be **longer than** this many minutes to survive; a run of
exactly `--nrem-min-min` is dropped), and `--epoch-length` (the scoring's epoch
length in seconds, used to convert both of the above from minutes to epochs
before calling `finalize_cycles_and_durations`).

!!! warning
    `--epoch-length` is a property of the sleep scoring, not a tunable
    parameter — it must match the epoch length the hypnogram was actually
    scored at (30 s for standard AASM scoring). Setting it to the wrong
    value silently rescales every minute-based threshold and duration in
    the run, with no error to flag the mismatch.

!!! note
    Re-running with different `--wake-thresh-min` / `--nrem-min-min` values
    replaces the subject's existing `sleep_cycles` rows, `events.cycle`
    tags, and XML cycle markers outright — the database does not record
    which threshold produced them, so name `export_cycle_events.py` output
    folders after the threshold you used if you need to keep runs
    distinguishable. A re-run whose hypnogram now yields no cycles at all
    still clears every event's `events.cycle` tag, since none of them fall
    inside any cycle; an empty or unscored hypnogram fails loudly instead
    of writing that silently.

`rem_min` (the minimum REM epochs for a `'1979'` REM period;
library default 10 epochs) is not exposed by `backfill_cycles.py` and always runs at the library
default — the script has no equivalent option.

!!! note
    `finalize_cycles_and_durations` (and `ParalCycles.run`) are strictly
    post-detection: they annotate an existing events database and never
    create one. If `db_path` doesn't exist — most often a mistyped `--root` in
    `backfill_cycles.py` — they raise `FileNotFoundError` naming the path
    rather than silently creating an empty database that would only fail
    later, on `no such table: main.events`. Run event detection first, or
    correct the path.

## Cycles on a cut recording

**Problem:** The recording had data cut out before you received it (EEGLAB
`pop_select` boundary events, as in Compumedics exports), and cycles and stage
minutes must still describe the whole night.

**Solution:** Annotate the file first so the timeline sidecar
(`<xml stem>_timeline.json`) exists beside the XML, then call the finalize step
with `timeline='auto'`, the default. See
[How to analyse Compumedics and other cut EEGLAB recordings](analyse-compumedics-recordings.md)
for the annotation step and
[About cut recordings and time bases](../explanation/cut-recordings-and-time-bases.md)
for the reasoning.

```python
cycles_by_method = finalize_cycles_and_durations(
    annot,
    db_path,
    subject=subject,
    timeline="auto",          # "auto" (default), "none" or a RecordingTimeline
    coverage_floor_min=5.0,   # per-cycle, per-stage analysed-time floor, minutes
)
```

`timeline` takes three kinds of value.

- `'auto'` loads the sidecar if there is one. With a valid sidecar, cycles and
  stage durations are computed on the full-night hypnogram at 30 s, and the
  cycle boundaries are converted to the cut file's time. With no sidecar, it
  behaves as in earlier releases, provided the XML has uniform 30 s epochs.
- `'none'` ignores any sidecar. It raises `ValueError` if the XML has
  variable-length epochs.
- A `RecordingTimeline` object is used as given.

On a cut file the converted values are not the full-night values. In
`sleep_cycles`, `nrem_start_sec`, `nrem_end_sec` and `rem_end_sec` hold cut
time, snapped to an epoch edge, and the originals are kept in
`nrem_start_orig`, `nrem_end_orig` and `rem_end_orig`. The `time_base` column
says which: `'cut'` for a converted row. The `*_min` durations stay full-night.
Consequently `cycle_dur_min` is the full-night span of the cycle and does not
equal the difference of the second columns on a cut file. Tables written by
earlier releases gain the new columns on the next write, with NULL in the old
rows. `stage_durations` gains `time_base` the same way.

The `analysed_time_cycles` table reports how much of each cycle a detector
could actually use, per `(subject, method, cycle_number, stage, reject_types)`:
`fullnight_seconds`, `removed_seconds` (lost to the cut), `masked_seconds`
(lost to artefact rejection), `analysed_seconds`, `coverage`
(`analysed_seconds / fullnight_seconds`) and `low_coverage`, set when
`analysed_seconds` is under `coverage_floor_min` (5 minutes by default,
stored in `coverage_floor_seconds`). Filter on `low_coverage` before you pool
cycle-level results. Rows are per single stage (`NREM1`, `NREM2`, `NREM3`,
`REM` by default; `stages=` changes this) and exist only when the sidecar holds
a full-night hypnogram. `coverage` is capped at 1 and is NULL when the
cycle has no full-night time in the stage. Read the table with
`turtlewave_hdEEG.density.read_cycle_analysed_time(db_path, subject=None)`,
which returns a DataFrame with `low_coverage` as bool.

### Sidecar failure modes

| Situation | Result |
|---|---|
| No sidecar, uniform 30 s epochs | Works as in earlier releases (`timeline='auto'`). |
| No sidecar, variable-length epochs | `ValueError`. Re-run the annotation step; the finalize step never guesses. |
| Sidecar present but its `annotation_file`, schema, `cut_epochs` or `last_second` disagree with the XML | `SidecarMismatchError` listing the first three differing epochs. Re-run the annotation step to rewrite the XML and sidecar together. |
| Sidecar from before 4.5.0 (schema 1) | `SidecarMismatchError`; re-annotate. |
| `timeline='none'` on a cut file | The sidecar is ignored, so a variable-length XML raises `ValueError` as in the second row. Use it only for uniform-epoch files. |
| Sidecar from a file staged from its stage events (`fullnight_stages` is empty) | No cycles. One `ERROR` is logged; `sleep_cycles`, `events.cycle` and `analysed_time_cycles` are cleared for the subject. `stage_durations` is written from the cut file's epoch durations with `time_base='cut'`, and its `epoch_length` is the median epoch duration, not 30. |
| An unknown `timeline` value | `ValueError`. |

## What lands in the database

- **`sleep_cycles`** — one row per `(subject, method, cycle_number)`: NREM/REM
  start/end times and `nrem_dur_min`, `nrem_n23_dur_min`, `rem_dur_min`,
  `cycle_dur_min`. Re-running replaces the existing rows for that
  `(subject, method)` pair, so it stays idempotent. `store_cycles_to_database`
  (called by `run`/`finalize_cycles_and_durations`, always with `method` set)
  needs `method` to know which rows to replace: since this release it
  **raises `ValueError`** rather than silently doing nothing if it's called
  directly with an empty `cycles` list and `method=None` — deleting nothing
  and leaving a stale run's rows in place while `events.cycle` and the XML
  markers had already moved on used to be a warning, which is easy to miss in
  a batch log. This only matters if you call `store_cycles_to_database`
  yourself rather than going through `run`/`finalize_cycles_and_durations`,
  which always pass their own `method`.
- **`stage_durations`** — one row per subject: minutes in Wake / N1 / N2 / N3
  / REM / artefact, reconciled to the full hypnogram span. Written even when
  no cycles are detected (an all-Wake or unscorable night still has stage
  durations). `time_base` is `'original'` normally and `'cut'`
  for a file staged from its stage events; there `epoch_length` is the median
  epoch duration.
- **`events.cycle`** — every event in the `events` table gets tagged with its
  cycle number under `tag_method` (`'2022'` by default). Because tagging
  rewrites event rows by time window regardless of method ("last run wins"),
  `finalize_cycles_and_durations` always runs `tag_method` last among
  `methods` so its numbering is the one that survives.
- **Annotation XML** — cycle markers for `tag_method` only, so
  `Annotations.get_cycles()` and the review GUI show cycle bands without a
  numbering conflict between the two definitions. `write_cycle_markers`
  always clears the previous run's markers before writing the new ones —
  including on a run that finds **zero** cycles — so a re-run under a raised
  `nrem_min` or a rescored hypnogram never leaves stale markers behind. That
  clear-then-write is a real write either way: Wonambi's `clear_cycles()`
  saves the file and stamps the rater's `modified` attribute with the current
  time, so a zero-cycle night still shows a fresh `modified` timestamp and a
  changed file on disk, even though the only content change is the *removal*
  of the previous run's markers. File timestamps and version-control diffs
  therefore cannot tell "cycles were written" from "cycles were cleared" —
  read `Annotations.get_cycles()` or the `sleep_cycles` table for that.

## Plot the hypnogram with cycle bands

The finalize call never plots by default. To get the PNG (blue NREM / red REM
bars over the hypnogram, one row per method), either pass `plot=True` /
`plot_path=...` to `finalize_cycles_and_durations`, or call
`plot_from_annotations` directly once you have `cycles_by_method`:

```python
from turtlewave_hdEEG import plot_from_annotations

out_png = os.path.join(root_dir, "wonambi",
                       f"{subject}_hypnogram_cycles_2022_vs_1979.png")
plot_from_annotations(annot, cycles_by_method, out_png, subject=subject)
```

`examples/backfill_cycles.py` produces the same plot for every subject it
processes; drawing the plot is the default, and `--no-plot`
turns it off. It passes its own `plot_path`, named for the wake and NREM
thresholds rather than for the methods, so each threshold pair keeps its own
PNG.

## Lower-level building blocks

`finalize_cycles_and_durations` is a convenience wrapper around two lower
level pieces, useful if you need finer control:

- `detect_cycles(hypnogram, epoch_length=30, wake_thresh=10, nrem_min=30, method='2022', rem_min=10, epoch_starts=None, nrem_onset='n2n3', rem_gap=None, completion_min=10)`
  — the pure hypnogram-in, cycle-list-out detector. No dataset, annotations,
  or database required; works on any numeric per-epoch stage sequence
  (Wake=0, NREM1/2/3=1/2/3, REM=4, artefact/undefined=-1).
- `ParalCycles(dataset=None, annotations=annot, subject=subject).run(db_path, method='2022', write_xml=True, subject=None, epoch_length=30, wake_thresh=10, nrem_min=30, rem_min=10)`
  — detects cycles for a single method and persists them (cycles, stage
  durations, event tagging, optional XML markers) in one call. Use this
  directly if you only want one cycle definition rather than both.

## Common Issues

### No Cycles Detected

If `cycles_by_method[method]` comes back empty:

- **Check the hypnogram**: An empty or all-Wake hypnogram legitimately
  returns no cycles — `stage_durations` is still written.
- **Check `nrem_min`**: NREM runs shorter than `nrem_min` epochs (default 30,
  i.e. 15 minutes at 30 s epochs) are dropped as too short to count as an
  NREM period.
- **Under `'1979'`**: a night can have `'2022'` cycles and no `'1979'`
  cycles when no NREM period reaches `nrem_min` epochs of NREM *sleep*
  (wake subtracted) before the end of the night, or when the only REM
  episodes are sleep-onset REM. Conversely a fragmented night can have
  `'1979'` cycles and no `'2022'` cycles, because wake never ends a
  Feinberg & Floyd NREM period.

### `ValueError: tag_method` is not one of `methods`

```text
ValueError: tag_method='2022' is not one of methods=('1979',) ...
```

Since 4.3, `finalize_cycles_and_durations` **raises** instead of silently
mistagging: passing a `tag_method` that isn't in `methods` used to write no
XML cycle markers at all while still letting the last-run method own
`events.cycle`, so the database and the XML disagreed about the cycle
numbering with nothing recording which was which. Keep `tag_method` within
`methods` (the default already satisfies this), or pass `tag_method=None` if
you genuinely want cycles stored but nothing tagged.

### `FileNotFoundError: No database at ...`

```text
FileNotFoundError: No database at /path/to/wonambi/neural_events.db. Sleep-cycle
backfill annotates an existing neural_events.db and never creates one -- run
event detection first, or correct the path.
```

The realistic trigger is a mistyped `--root` in `backfill_cycles.py` (or a
subject folder that hasn't had spindle/slow-wave/K-complex detection run
yet). Before this check existed, a bad path was silently created as an
empty database and the run died later on `no such table: main.events`,
leaving a stray file behind — on a network share, in whatever journal mode
the creating call chose. Fix `--root`/`db_path` so it points at an
events database that event detection has already populated, or run
detection first.

### "disk I/O error" writing to the database

`finalize_cycles_and_durations` / `backfill_cycles.py` opens several
connections to the events database per subject, so if that database lives on a
mapped network drive or a Dropbox-/OneDrive-synced folder, it's the most
likely place to hit `sqlite3.OperationalError: disk I/O error` — this means
the database is stuck in SQLite's WAL journal mode, which does not work over
a network filesystem. A database created since 4.0.2 defaults to the
network-safe `DELETE` mode, so this now points at a database that predates
4.0.2 or was explicitly created with `TURTLEWAVE_SQLITE_JOURNAL=WAL`. See
[How to run with the database on a network drive](run-with-database-on-a-network-drive.md)
for the fix.

## Next Steps

After finalizing cycles and stage durations, you might want to:

- Query `sleep_cycles` / `stage_durations` directly, or join `events` on
  `cycle` for per-cycle event density
- Review events with cycle context in the QC dashboard — [Review EEG Events](review-eeg-events.md)
- Reference: [Sleep Cycle Processor](../reference/api/cycleprocessor.md),
  [Sleep Cycle Plotting](../reference/api/cycleplot.md)
