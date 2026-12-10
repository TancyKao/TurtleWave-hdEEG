# How to Run PAC Analysis

This guide shows you how to run phase-amplitude coupling (PAC) analysis —
e.g. slow-wave/spindle coupling — on already-detected events in
the events database, using `ParalPAC.analyze_pac`.

This guide covers **running** PAC analysis. If you already have PAC result
CSVs from an older run and just need to load them into the database, see
[Back-fill PAC Results into the Database](backfill-pac-to-database.md)
instead.

## Prerequisites

- Slow wave and/or spindle events already detected into the events database
  (see [Detect Slow Waves](detect-slow-waves.md) / [Detect Spindles](detect-spindles.md))
- `tensorpac` installed (PAC analysis is built on it)

!!! warning "Preferred-phase fix"
    Versions before the 4.0 preferred-phase fix reported
    `preferred_phase_rad` / `preferred_phase_deg` 180 degrees off. If you are
    migrating results produced before this fix, read
    [Upgrade to 4.0 — Step 3](upgrade-to-4.0.md#step-3-regenerate-pac-preferred-phase)
    before trusting any preferred-phase values from old runs.

!!! warning "PAC on continuous data now rejects the reject-set time — pre-4.4 PAC rows did not"
    `analyze_pac` takes a `reject_types` argument (default `['Artefact']` since
    4.8.0, `['Artefact', 'Arousal', 'Move']` in 4.4 to 4.7, same as the event
    detectors), but
    before 4.4 the argument existed and was silently never passed to the
    underlying `fetch` call — every PAC result computed on **continuous**
    data (`use_detected_events=False`, e.g. theta-gamma coupling with no
    anchoring event) included artefact and arousal windows regardless of what
    you passed. It is applied for real from 4.4 on. Every extra reject type
    also costs something specific to PAC on this path: with the default
    `cat=(1, 1, 1, 0)`, `analyze_pac` concatenates the surviving fragments
    into one continuous signal rather than analysing masked windows as
    separate pieces, so each added mask becomes an internal splice — a step
    discontinuity that the phase filter smears across a neighbourhood on
    either side, rather than a boundary the analysis respects. `min_dur`
    does not drop short fragments; it only gates whether the outer buffer is
    trimmed off the concatenated signal, so it has no bearing on how many
    splices a wider reject set creates. More masked windows means more
    splices — a second reason `Resp`/`Snore` stay opt-in here too.
    **`reject_types` has no effect on the event-locked path shown
    in the example below** (`use_detected_events=True`) — those segments are
    built directly around already-detected events, not re-fetched with
    artefact rejection, so what got masked out is entirely down to the
    `reject_types` the slow-wave/spindle detection run itself used. **Re-run
    continuous PAC rather than pooling pre-4.4 `pac_coupling` rows computed
    that way with new ones** — they were computed over a different amount of
    signal.

!!! note "`pac_coupling` records the reject set, since 4.8.0"
    The table has a `reject_types` column, and it is part of the primary key.
    A re-run under another set adds rows beside the old ones instead of
    replacing them, so a query that does not filter on `reject_types` mixes
    runs. Rows from before 4.8.0 are labelled `<not recorded>`. See
    [Upgrade to 4.8.0](upgrade-to-4.8.0.md#the-pac-table-has-a-reject_types-column)
    and
    [Read the database with pandas and R](read-database-with-pandas-and-r.md#read-pac-results).

## Use the PAC Analysis tab

The **PAC Analysis** tab of `turtlewave_gui` sets up the same analysis without
code.

![PAC Analysis tab](../images/gui_pac_v4.6.0.png)

*The PAC Analysis tab with PAC Type set to SW-Spindle.*

1. **PAC Analysis Method**: **PAC Type** selects the kind of coupling. Here it
   is `SW-Spindle`.
2. **Event Selection**: pick the **Slow Wave Method** and **Spindle Method**
   among the runs stored in the database, and set the **Time Window (s)**. The
   **Excluded event types** line has a **Change...** link, and a note says that
   signal inside these events is not used for coupling.
3. **Advanced Options**: a checkbox that switches on **PAC Method**,
   **Surrogate Method** and **Correction Method**. It is unticked in the
   screenshot.
4. **Channel Selection**: move channels from **Available Channels** to
   **Selected Channels** with **Add >**, **< Remove**, **Add All >>** and
   **<< Remove All**.
5. **Run PAC Analysis**: starts the run. **View Results** is greyed out until
   it has finished.

## Run coupling analysis between detected slow waves and spindles

Mirror
[`examples/hdEEG_pac_detector.py`](https://github.com/TancyKao/TurtleWave-hdEEG/blob/master/examples/hdEEG_pac_detector.py):

```python
from wonambi.dataset import Dataset as WonambiDataset
from turtlewave_hdEEG import ParalPAC, CustomAnnotations

data = WonambiDataset('subject001.set')
annot = CustomAnnotations('subject001_annotations.xml')

pac_processor = ParalPAC(
    dataset=data,
    annotations=annot,
    rootpath='data/subject001',
)

event_opts = {
    'buffer': 1.0,               # seconds of context around each event
    'sw_method': 'Staresina2015',
    'spindle_method': 'Moelle2011',
    'sw_freq_range': (0.5, 1.25),      # the band the SW run stored; None = any band
    'spindle_freq_range': (11, 16),    # the band the spindle run stored; None = any band
    'stages': 'NREM2NREM3',      # combined stage string, not a list
}

result = pac_processor.analyze_pac(
    chan=['E110', 'E111', 'E112'],
    stage=['NREM2', 'NREM3'],
    phase_freq=(0.5, 1.25),      # slow-wave phase band
    amp_freq=(11, 16),           # spindle amplitude band
    idpac=(1, 2, 4),             # (method, surrogate, correction) — see below
    use_detected_events=True,
    event_type='slow_wave',
    pair_with_spindles=True,     # pair each slow wave with a nearby spindle
    time_window=1.0,             # seconds to search for a spindle around each SW
    db_path='data/subject001/wonambi/subject001_neural_events.db',
    out_dir='data/subject001/wonambi/pac_results',
    event_opts=event_opts,
)
```

This already writes the per-channel results to the `pac_coupling` table in
`db_path` — `write_db` defaults to `None` (AUTO), which persists to the
database whenever the run's scope can be named, with no per-channel CSV. See
[Write results straight to the database](#write-results-straight-to-the-database)
below for `subject=` and the continuous-PAC case.

`analyze_pac` reads events straight out of the events database (rather than
re-detecting) when `use_detected_events=True`; `event_type` and
`pair_with_spindles` control which events anchor the analysis:

- `event_type='slow_wave'`, `pair_with_spindles=False` — PAC on slow-wave
  windows alone.
- `event_type='slow_wave'`, `pair_with_spindles=True` — slow-wave/spindle
  coupling: each slow wave is paired with a spindle found within
  `time_window` seconds, and PAC is computed on the paired window. This is
  the canonical slow-wave-phase / spindle-amplitude coupling analysis.
- `event_type='spindle'` — PAC on spindle windows alone.

`idpac` selects the PAC method, surrogate method, and normalization,
following `tensorpac`'s numbering:

| idpac[0] method | idpac[1] surrogate | idpac[2] correction |
|---|---|---|
| 1 = Mean Vector Length (Canolty 2006) | 0 = none | 0 = none |
| 2 = Modulation Index (Tort 2010) | 1 = swap phase/amplitude across trials | 1 = subtract surrogate mean |
| 3 = Heights Ratio (Lakatos 2005) | 2 = swap amplitude time blocks | 2 = divide by surrogate mean |
| 4 = ndPAC (Ozkurt 2012) | 3 = time lag (Canolty 2006) | 3 = subtract then divide |
| 5 = Phase-Locking Value | | 4 = Z-score |
| 6 = Gaussian Copula PAC | | |

Call `pac_processor.pac_method(0, 0, 0, list_methods=True)` to get these
descriptions programmatically at runtime.

## Write results straight to the database

`write_db` defaults to `None` (**AUTO**): on the event-locked path
(`use_detected_events=True`, shown above), `analyze_pac` already persists the
per-channel PAC results to the `pac_coupling` table in `db_path` without you
passing anything — this happened in the very first example on this page.
Pass `subject=...` explicitly so the row is keyed correctly:

```python
result = pac_processor.analyze_pac(
    chan=['E110', 'E111', 'E112'],
    stage=['NREM2', 'NREM3'],
    phase_freq=(0.5, 1.25),
    amp_freq=(11, 16),
    idpac=(1, 2, 4),
    use_detected_events=True,
    event_type='slow_wave',
    pair_with_spindles=True,
    db_path='data/subject001/wonambi/subject001_neural_events.db',
    out_dir='data/subject001/wonambi/pac_results',
    subject='sub-001',
)
```

If `subject` is omitted, it is derived from the root path basename (with a
warning) — pass it explicitly to avoid an ambiguous subject id in
`pac_coupling`. Pass `write_db=False` to skip the database write entirely
(the legacy CSV-only behaviour).

!!! warning "The stored scope must be nameable"
    On the event-locked path above, the stored `event_type`/`method` are
    derived automatically from `event_type` / `pair_with_spindles` /
    `event_opts`. If you instead run **continuous** PAC
    (`use_detected_events=False`, e.g. theta-gamma coupling with no anchoring
    event), there is no event scope to derive a label from — AUTO logs an
    error and skips the write rather than guessing. Pass `stored_event_type=`
    and `stored_method=` yourself (e.g. `stored_event_type='continuous'`,
    `stored_method='theta_gamma'`) to store it; combine with `write_db=True`
    to make a missing label raise `ValueError` at entry instead of being
    silently skipped.

    The database write itself (`store_pac_to_database`) raises on failure
    instead of logging a traceback and returning as if nothing had gone
    wrong — a failed write can no longer look like a successful one that
    happened to store zero rows.

## Export results to CSV

By default (`write_db=None`/AUTO), `analyze_pac` does **not** write the
per-channel `*_pac_parameters.csv` files — only `pac_coupling` and the
sibling `*_mean_amps.npy` (always written, holding the per-event modulogram
matrix). Pass `write_csv=True` to get the per-channel CSVs too (they're
implicit on the legacy `write_db=False` path):

```python
result = pac_processor.analyze_pac(
    ...,
    write_csv=True,
)
```

Both the `pac_coupling` row and the per-channel CSV carry two
coupling-strength columns: `mi_raw`, the unnormalised modulation index (Tort
2010 under the default `idpac=(2, 3, 4)`, non-negative and bounded by 1), and
`mi_norm`, the same estimate normalised against the surrogates — a z-score
under the default settings, signed, and the one to compare across channels or
subjects. Before 4.4 both columns held the z-score.

`export_pac_parameters_to_csv` then builds **one summary CSV** across
channels — it globs for those per-channel `*_pac_parameters.csv` files under
`out_dir/<method_dir>/<stage_str>/` and aggregates them (falling back to the
in-memory tracking dict, with fewer columns, if none are found — e.g. because
`write_csv` was left at its AUTO default of `False`):

```python
method_info = {
    'sw_method': 'Staresina2015',
    'spindle_method': 'Moelle2011',
    'event_type': 'slow_wave',
    'pair_with_spindles': True,
    'stage': ['NREM2', 'NREM3'],
}

export_result = pac_processor.export_pac_parameters_to_csv(
    csv_file='data/subject001/wonambi/pac_results/sw_spindle_coupling_pac_summary.csv',
    phase_freq=(0.5, 1.25),
    amp_freq=(11, 16),
    method_info=method_info,
    out_dir='data/subject001/wonambi/pac_results',
)
print(f"Exported {export_result['channels']} channels, {export_result['rows']} rows")
```

The per-channel CSVs `write_csv=True` produces live under
`out_dir/<method_dir>/<stage_str>/`, which is exactly the tree layout
[`backfill_pac_to_db.py`](backfill-pac-to-database.md) expects if you need to
re-import them later. If you just want `pac_coupling` as a data frame without
any of this, query it directly — see
[Read the database with pandas and R](read-database-with-pandas-and-r.md#read-pac-results).

### Select events by the exact stored band

`sw_freq_range` and `spindle_freq_range` match the band stored with each event
**exactly** (`freq_lower = lo AND freq_upper = hi`). Pass the band your
detection run used, for example `(0.5, 1.25)` for a `Staresina2015` run. A band
that was never stored selects no events: the channel is skipped and a warning
lists the bands the database does hold for that method. Leave the key `None` to
take events from every stored band.

!!! warning "Results from databases with nested bands need re-running"
    Before 4.6.3 the band was a range test (`freq_lower >= lo AND freq_upper <=
    hi`), so a database holding two runs of one method at nested bands (say
    11-16 Hz and 12-15 Hz spindles) pooled both into a single PAC estimate.
    Re-run `analyze_pac` for those databases. See
    [Upgrade to 4.6.3](upgrade-to-4.6.3.md).

!!! note "`idpac` with no surrogates gives no p-value"
    With `idpac[1] == 0` (no surrogates) there is no null distribution, so the
    stored MI p-value (`median_mi_pval`) is NaN. Before 4.6.3 this raised an
    error that dropped the channel from the run.

## Generate a comodulogram

To visualize coupling strength across a grid of phase/amplitude bands for one
channel, use `generate_comodulogram`:

```python
comod_result = pac_processor.generate_comodulogram(
    chan='E110',
    stage=['NREM2', 'NREM3'],
    phase_freqs=[(0.5, 1.0), (1.0, 1.5), (1.5, 2.0), (2.0, 3.0), (3.0, 4.0)],
    amp_freqs=[(8, 12), (12, 16), (16, 20), (20, 25), (25, 30)],
    idpac=(1, 2, 4),
    out_dir='data/subject001/wonambi/pac_results',
)
if comod_result is not None:
    comod_matrix = comod_result['comod']     # (n_amp, n_pha), z-scored by default
    comod_pvalues = comod_result['pvalues']  # same shape; NaN when idpac[1] == 0
```

`generate_comodulogram` did not run before 4.6.3. It now returns the
normalised map and surrogate p-values (200 surrogates per cell, seeded so the
map is identical run to run). See the
[PAC Processor reference](../reference/api/pacprocessor.md) for every key.

## Common Issues

### No Events Found for the Requested Method/Stage

`analyze_pac` reads events by `(method, stage)` scope from the events database.
Verify the scope exists first:

```python
import sqlite3

conn = sqlite3.connect(db_path)
cursor = conn.execute(
    "SELECT DISTINCT method FROM events WHERE event_type = 'slow_wave'")
print([row[0] for row in cursor.fetchall()])
```

`examples/hdEEG_pac_detector.py --list_methods` and `--stats` do this check
for you from the command line.

### No Channels With Both Slow Waves and Spindles

When pairing slow waves with spindles (`pair_with_spindles=True`), only
channels with **both** event types for the requested methods/stage are usable.
`examples/hdEEG_pac_detector.py` auto-selects the channel intersection when no
explicit channel list is given — reuse that logic
(`get_common_channels` in the script) if you're writing your own driver.

## Next Steps

- [Read the database with pandas and R](read-database-with-pandas-and-r.md) —
  query `pac_coupling` directly for statistics
- [Back-fill PAC Results into the Database](backfill-pac-to-database.md) —
  loading PAC CSVs from an older run
- [Upgrade to 4.0](upgrade-to-4.0.md) — the preferred-phase 180-degree fix
- [Upgrade to 4.2](upgrade-to-4.2.md) — `write_db`/`write_csv` AUTO defaults
- [Upgrade to 4.6.3](upgrade-to-4.6.3.md) — exact band matching for PAC event selection
- Reference: [PAC Processor](../reference/api/pacprocessor.md)
