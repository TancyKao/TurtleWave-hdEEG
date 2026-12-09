# How to Detect K-Complexes

This guide shows you how to detect K-complexes in your sleep EEG data using
TurtleWave.

## Prerequisites

Before detecting K-complexes, ensure you have:

- Loaded your EEG data file
- Generated sleep annotations
- Set an output directory

If you haven't done these steps, refer to the [Getting Started tutorial](../tutorials/getting-started.md).

!!! warning "K-complex counts and densities change in this release — do not pool with older runs"
    `ImprovedDetectKComplex` moved on two axes: the `'AASM/Massimini2004'`
    amplitude defaults changed from `neg_peak_thresh=-37.0` /
    `p2p_thresh=70.0` (which matched no published criterion) to Wonambi's own
    published `-40.0` / `75.0`, and `min_isolation` is now measured between
    successive **negative** peaks instead of positive ones. Both change which
    events are kept and how many. Do not pool K-complex counts or densities
    detected before this release with ones detected after it — re-run
    detection on any scope you need to compare across.

## Using the GUI

Starting a new K-complex detection run from the **K-Complex Detection** tab
in `turtlewave_gui` is turned off in this release, at the user's request. The
tab itself, its parameter controls, and everything that reads
already-detected K-complexes out of the database (event review, **Export
CSV**) stay available — only the **Detect K-Complexes** button is disabled,
with a tooltip explaining why.

This switch is GUI-only. It does not gate the library: scripted and cluster
code that calls `ParalKC.detect_kcomplexes` directly runs exactly as before,
with the changed defaults and isolation measurement described above.

## Using the Python API

K-complex detection follows the same `Paral*` shape as spindles and slow
waves, but through the `ParalKC` class. Mirror
[`examples/hdEEG_kcomplex_detector.py`](https://github.com/TancyKao/TurtleWave-hdEEG/blob/master/examples/hdEEG_kcomplex_detector.py):

```python
from wonambi.dataset import Dataset as WonambiDataset
from turtlewave_hdEEG import ParalKC, CustomAnnotations

# Load dataset and annotations
data = WonambiDataset('subject001.set')
annot = CustomAnnotations('subject001_annotations.xml')

# Create the processor
event_processor = ParalKC(dataset=data, annotations=annot)

# Run detection. write_db defaults to None (AUTO): events go straight into
# database resolved from json_dir (existing neural_events.db, else
# <recording>_neural_events.db); no per-channel JSON is written.
kcomplexes = event_processor.detect_kcomplexes(
    method='AASM/Massimini2004',
    chan=['E110', 'E111', 'E112'],
    frequency=(0.1, 4.0),
    # trough_duration / neg_peak_thresh / p2p_thresh: leave unset (None, the
    # default) to run the method's published criteria. For this method they
    # are (0.25, 1.0) s, -40 uV and 75 uV; passing a value overrides them.
    min_isolation=1.0,
    polar='normal',
    stage=['NREM2'],
    reject_types=['Artefact'],  # the 4.8.0 default; pass explicitly to pin it
    cat=(1, 1, 1, 0),
    save_to_annotations=False,
    json_dir='wonambi/kc_results',
    subject='sub-001',
)
```

!!! note "`reject_types` replaces `reject_artifacts`/`reject_arousals`"
    Since 4.4, the annotation event types excluded from detection (and from
    the density denominator) are a single `reject_types` list, not two
    booleans. The default is `['Artefact']` since 4.8.0 (4.4 to 4.7:
    `['Artefact', 'Arousal', 'Move']`); `Arousal`, `Move`, `Resp` and `Snore`
    are opt-in. `reject_artifacts=True` / `reject_arousals=True` still work as
    deprecated shims but cannot express `Move`; use `reject_types` for
    anything beyond the default. A run that relied on the default now excludes
    less time: see [Upgrade to 4.8.0](upgrade-to-4.8.0.md). See
    [Which events are rejected by default, and why](../explanation/overview.md#which-annotation-events-are-rejected-by-default).

!!! tip "K-complexes are the one case with a genuine `Resp` opt-in"
    Respiratory events (hypopnea, obstructive apnea, SpO2 desaturation) can
    evoke a K-complex at their termination — a real cortical response, not an
    artefact. If your question is *spontaneous* K-complex density in a
    sleep-disordered-breathing cohort, pass
    `reject_types=['Artefact', 'Arousal', 'Move', 'Resp']` to mask those
    respiratory-evoked K-complexes out. This is a scientific choice about what
    counts as "spontaneous" that belongs in your methods section, not a
    clean-up step, and it is why `Resp` is opt-in here and everywhere else in
    the toolkit rather than in the default set — see
    [Which events are rejected by default, and why](../explanation/overview.md#which-annotation-events-are-rejected-by-default).

`method` accepts `'AASM/Massimini2004'` (default) or `'Massimini2004'`. No
other Wonambi slow-wave methods are exposed here, since they target slow
oscillations rather than the isolated K-complex morphology.

`trough_duration`, `neg_peak_thresh` and `p2p_thresh` default to `None`, which
means the criteria of the chosen method:

| Method | `trough_duration` (s) | `neg_peak_thresh` (µV) | `p2p_thresh` (µV) |
|--------|-----------------------|------------------------|-------------------|
| `AASM/Massimini2004` | (0.25, 1.0) | -40 | 75 |
| `Massimini2004` | (0.3, 1.0) | -80 | 140 |

The AASM numbers are Wonambi's own published `'AASM/Massimini2004'` values, not
`turtlewave_hdEEG`'s pre-4.3 `-37.0`/`70.0` defaults, which matched no published
criterion. Before 4.6.3 the AASM numbers were the default for **every** method,
so `method='Massimini2004'` with no explicit criteria silently ran with AASM
criteria; it now uses Massimini's own and detects fewer, larger events. The
criteria a run actually applied are stored in `detection_runs.params_json`
(`resolved_criteria`, per method), never as `None`. See
[Upgrade to 4.6.3](upgrade-to-4.6.3.md).

`min_isolation` is K-complex-specific: it is the minimum gap, in seconds,
required between successive K-complex trough times — measured between the
**negative** peaks. It is what distinguishes an isolated K-complex from one
cycle of a continuous N3 slow-oscillation train — set it to `0` to disable
the isolation filter. K-complexes are typically scored in N2 only; pass
`stage=['NREM2', 'NREM3']` to also include N3.

## Interpreting Results

K-complexes are in the events database (`events` table, `event_type =
'k_complex'`) as soon as detection returns — this keeps them distinguishable
from slow waves in the same database without any extra step. Query it with
pandas or R:

```python
import sqlite3
import pandas as pd
from turtlewave_hdEEG import existing_db_in

# The one database in the folder: <recording>_neural_events.db, or
# neural_events.db in a folder from before 4.7. Open it read-only so a wrong
# path cannot create an empty file that later blocks detection.
db = existing_db_in('wonambi')
conn = sqlite3.connect(f'file:{db}?mode=ro', uri=True)
kcomplexes = pd.read_sql_query(
    "SELECT channel, start_time, duration, stage, min_amp, peak2peak_amp "
    "FROM events WHERE event_type = 'k_complex' AND method = 'AASM/Massimini2004'",
    conn,
)
```

In a folder that holds several recordings' databases, `existing_db_in` raises.
Pass that recording's `<recording>_neural_events.db` path instead.


and report density from the database directly — its denominator is the
artefact-free in-stage time this run actually analysed, stored automatically
in `analysed_time`:

```python
from turtlewave_hdEEG import existing_db_in
from turtlewave_hdEEG.density import event_density, format_density_table

density_df = event_density(
    existing_db_in('wonambi'), event_type='k_complex',
    method='AASM/Massimini2004', stage=['NREM2'], subject='sub-001',
    reject_types=['Artefact'],  # must match the detection call
)
print(format_density_table(density_df))
```

See [Read the database with pandas and R](read-database-with-pandas-and-r.md)
for more query patterns, including how to pull a flat CSV back out with
`export_events_to_csv` if a downstream tool needs one.

!!! note "Using the legacy JSON → CSV → import path instead"
    If you passed `write_db=False` above, detection wrote one JSON file per
    channel to `json_dir`, using the `kcomplex_` filename prefix so results
    stay distinct from slow waves on disk. K-complex export reuses the
    `ParalSWA` CSV helpers internally (K-complex parameters are structurally
    identical to slow-wave parameters), so `export_kc_parameters_to_csv` /
    `export_kc_density_to_csv` pass the K-complex event type through for you:
    ```python
    from turtlewave_hdEEG.dbwrite import fmt_freq_token

    method_db = 'AASM/Massimini2004'   # canonical, unescaped — the value used in the DB
    method_str = method_db.replace('/', '_')  # filesystem-safe — filenames/patterns ONLY
    freq_range = fmt_freq_token(0.1, 4.0)     # must match `frequency` above
    file_pattern = f'kcomplex_{method_str}_{freq_range}_NREM2'

    param_csv = f'wonambi/kc_results/kc_parameters_{method_str}_{freq_range}_NREM2.csv'
    density_csv = f'wonambi/kc_results/kc_density_{method_str}_{freq_range}_NREM2.csv'

    event_processor.export_kc_parameters_to_csv(
        json_input='wonambi/kc_results',
        csv_file=param_csv,
        file_pattern=file_pattern,
        frequency=(0.1, 4.0),
    )
    event_processor.export_kc_density_to_csv(  # deprecated; JSON-only
        json_input='wonambi/kc_results',
        csv_file=density_csv,
        stage=['NREM2'],
        file_pattern=file_pattern,
    )
    event_processor.import_parameters_csv_to_database(  # deprecated
        csv_file=param_csv,
        db_path='wonambi/subject001_neural_events.db',  # named after the recording
        method=method_db,  # the canonical, UNESCAPED method string — never method_str
    )
    ```
    Always pass `method=` explicitly with `method_db`, the original unescaped
    method string (e.g. `'AASM/Massimini2004'`, not the filename-escaped
    `'AASM_Massimini2004'`). The importer's filename parser breaks on the
    escaped form and would otherwise record just `'AASM'`. See
    [About naming, subject identity & provenance conventions](../explanation/naming-and-identity-conventions.md).
    It also raises rather than returning `{"error": ..., "added": 0}` on
    failure, and refuses to import over rows already written by the
    direct-write path unless you pass `force=True`.

## Optimizing Detection

### For High Sensitivity

If you want to detect more K-complexes:

- Lower `neg_peak_thresh` / `p2p_thresh` (e.g. −30 / 60 µV)
- Widen `trough_duration`
- Shorten `min_isolation`

### For High Specificity (AASM-strict)

If you want only unambiguous, AASM-conforming K-complexes:

- Use the `'AASM/Massimini2004'` defaults (leave the three criteria unset):
  `neg_peak_thresh=-40.0`, `p2p_thresh=75.0`, `trough_duration=(0.25, 1.0)`
- Keep `min_isolation=1.0` so consecutive slow-oscillation cycles in N3 are
  not double-counted as separate K-complexes
- Restrict `stage=['NREM2']` only

## Common Issues

### No K-Complexes Detected

If detection produces no results:

- **Check annotations**: Ensure N2 sleep staging completed successfully
- **Verify data quality**: Check for excessive artifacts
- **Relax thresholds**: Try lowering `neg_peak_thresh` / `p2p_thresh`

### Too Many False Positives / Slow-Oscillation Contamination

If N3 slow oscillations are being counted as separate K-complexes:

- **Restrict to N2**: Keep `stage=['NREM2']`
- **Increase `min_isolation`**: A longer minimum gap between troughs filters
  out consecutive slow-oscillation cycles

## Next Steps

After detecting K-complexes, you might want to:

- Run slow wave detection for comparison — [Detect Slow Waves](detect-slow-waves.md)
- Review detected events in the QC dashboard — [Review EEG Events](review-eeg-events.md)
- Read the database from pandas or R — [Read the Database with pandas and R](read-database-with-pandas-and-r.md)
- Resume interrupted runs, verify coverage, or opt out to legacy JSON — [Direct-to-Database Detection](direct-to-database-detection.md)
