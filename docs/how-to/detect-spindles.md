# How to Detect Spindles

This guide shows you how to detect sleep spindles in your sleep EEG data using
TurtleWave.

## Prerequisites

Before detecting spindles, ensure you have:

- Loaded your EEG data file
- Generated sleep annotations
- Set an output directory

If you haven't done these steps, refer to the [Getting Started tutorial](../tutorials/getting-started.md).

## Using the GUI

### Basic Detection

To detect spindles with default parameters:

1. Open the **Spindle Detection** tab
2. Click **"Detect Spindles"**
3. Wait for processing to complete

![Spindle Detection tab](../images/gui_spindle_v4.6.0.png)

*The Spindle Detection tab, with the Detection Method list open.*

1. **Detection Method**: the drop-down is open and lists `Moelle2011`,
   `Ferrarelli2007`, `Lacourse2018`, `Ray2015`, `Martin2013`, `Wamsley2012`,
   `Nir2011` and `CIRUS`.
2. **Method-Specific Parameters**: a one-line description of the selected
   method.
3. **Detection Parameters**: the threshold and **RMS Parameters** of the
   method, then **Frequency Range (Hz)**, **Duration Range (s)** and the
   **Excluded event types** line, which has a **Change...** link.
4. **Signal Processing Options**: the **Invert Signal** checkbox.
5. **Sleep Stage Selection**: the stages to search. Here NREM2 and NREM3 are
   ticked.
6. **Channel Selection**: move channels from **Available Channels** to
   **Selected Channels** with **Add >**, **< Remove**, **Add All >>** and
   **<< Remove All**. **Show non-EEG channels (20)** adds the other channels to
   the list. Channel names in italics are interpolated channels.
7. **Detect Spindles**: starts detection. **View Results** and **Export CSV**
   sit beside it.

Results are written straight into the recording's database in your output
directory's `wonambi/` folder (`<recording>_neural_events.db`, or an existing
`neural_events.db` there) — there is no per-channel JSON or CSV step, and
no GUI toggle to opt back into one. If you need the legacy JSON/CSV files,
run `examples/hdEEG_spindle_detector.py --legacy-json` instead of the GUI tab.

### Adjusting Detection Parameters

To customize spindle detection for your specific needs:

**Detection Method:**

1. Locate the **"Method"** dropdown
2. Choose a detector: `Ferrarelli2007`, `Moelle2011`, `Nir2011`,
   `Wamsley2012`, `Martin2013`, `Ray2015`, or `Lacourse2018`

Each method implements a different published algorithm; they differ in
threshold basis (RMS, sigma-band envelope) and smoothing, so detected counts
will vary across methods on the same data.

**Frequency Range:**

1. Locate the **"Frequency Range (Hz)"** controls
2. Set the low frequency (default: 11 Hz)
3. Set the high frequency (default: 16 Hz)

Typical spindle bands are 11-16 Hz (all spindles) or split into slow
(9-12 Hz) / fast (12-16 Hz) sub-bands depending on your research question.

**Duration:**

1. Find the **"Duration (s)"** group
2. Set the minimum and maximum spindle duration in seconds. The boxes are
   prefilled from the selected method's own default and change when you
   switch methods: 0.3-3 s for `Ferrarelli2007` and `Wamsley2012`, 0.5-3 s
   for `Moelle2011`, 0.5-2 s for `Nir2011`, 0.49-3 s for `Ray2015`, and
   0.3-2.5 s for `Lacourse2018`

**Channel Selection:**

Select the channels of interest before running detection. The GUI does not
start with an empty selection: it shows the error "No channels selected. Please
select at least one channel." Click **Add All >>** to run every channel.

### Running Detection

After configuring parameters:

1. Click **"Detect Spindles"**
2. Monitor progress in the status panel
3. Review detection statistics when complete

![Spindle detection finished message](../images/gui_spindle_detInfo_v4.6.0.png)

*The message box shown when spindle detection finishes (highlighted).*

The highlighted box says that the events were written to the database, gives
the path of the database, and says that no CSV is written by detection.
Use **Export CSV** on the tab if you need a flat file. It points you to the
**Log** tab for the per-stage counts and density.

![Log tab after a spindle run](../images/gui_spindle_detLogInfo_v4.6.0.png)

*The Log tab after a run.*

The Log lists, in order, the excluded event types, the method and its
parameters, the database that was written, the analysed time per stage used as
the density denominator, the number of spindles found per channel, and the
final density line. **Clear Log** empties it.

## Using the Python API

For programmatic access or batch processing, mirror
[`examples/hdEEG_spindle_detector.py`](https://github.com/TancyKao/TurtleWave-hdEEG/blob/master/examples/hdEEG_spindle_detector.py):

```python
from wonambi.dataset import Dataset as WonambiDataset
from turtlewave_hdEEG import ParalEvents, CustomAnnotations

# Load dataset and annotations
data = WonambiDataset('subject001.set')
annot = CustomAnnotations('subject001_annotations.xml')

# Create the processor
event_processor = ParalEvents(dataset=data, annotations=annot)

# Run detection. write_db defaults to None (AUTO): events go straight into
# database resolved from json_dir (or an explicit db_path); no
# per-channel JSON is written.
spindles = event_processor.detect_spindles(
    method='Moelle2011',
    chan=['E110', 'E111', 'E112'],
    frequency=(11, 13),
    duration=(0.5, 3),
    stage=['NREM2', 'NREM3'],
    reject_types=['Artefact'],  # the 4.8.0 default; pass explicitly to pin it
    cat=(1, 1, 1, 0),  # concatenate across cycles, stages, and discontinuities
    save_to_annotations=False,
    json_dir='wonambi/spindle_results',
    subject='sub-001',
)
```

!!! warning "Add `Arousal` for whole-signal-threshold methods on recordings with many arousals"
    `Ferrarelli2007`, `Moelle2011`, `Nir2011`, `Wamsley2012`, `Martin2013`,
    `CIRUS` and `Lacourse2018` with a negative `abs_pow_thresh` (the adaptive
    form) take their threshold from the whole analysed signal, so arousals left
    in raise it. These are the spindle entries of
    `turtlewave_hdEEG.utils.WHOLE_SIGNAL_THRESHOLD_METHODS`. `Ray2015` and
    `Lacourse2018` with its default fixed `abs_pow_thresh` are not affected.
    With one of the affected methods, `Arousal` not excluded and scored arousals
    in the analysed stages, the run logs one WARNING: `Moelle2011 sets its
    threshold from the whole analysed signal, and this recording has 347 scored
    arousals (1912 s) in the analysed stages that are not excluded. Arousals can
    raise the threshold and hide spindles. To exclude them pass
    reject_types=['Artefact', 'Arousal'].` (the counts depend on the run).
    It counts events named exactly `Arousal` and does not subtract arousal time
    that `Artefact` already covers. In
    one night of one participant (347 scored arousals, 4.8% of N2 and N3 time),
    `Moelle2011` found 7 spindles at 9-12 Hz on one central channel with
    arousals left in, against 122 with `Arousal` excluded. `Lacourse2018` (default
    form) and `Ray2015` changed little. In such cases, and whenever groups with different
    arousal load are compared, pass `reject_types=['Artefact', 'Arousal']` and
    keep one set for the whole cohort. See
    [When to add Arousal](upgrade-to-4.8.0.md#when-to-add-arousal).

!!! note "`reject_types` replaces `reject_artifacts`/`reject_arousals`"
    Since 4.4, the annotation event types excluded from detection (and from
    the density denominator) are a single `reject_types` list, not two
    booleans. The default is `['Artefact']` since 4.8.0 (4.4 to 4.7:
    `['Artefact', 'Arousal', 'Move']`); `Arousal`, `Move`, `Resp` and `Snore`
    are opt-in. A run that relied on the default now excludes less time, so its
    thresholds, counts and densities differ from a 4.4 to 4.7 run: see
    [Upgrade to 4.8.0](upgrade-to-4.8.0.md). `reject_artifacts=True` /
    `reject_arousals=True` still work as deprecated shims (they only ever add
    or remove those two names relative to the default), but they cannot express
    `Move`, `Resp` or `Snore` — use `reject_types` for anything beyond the
    default.
    See
    [Which events are rejected by default, and why](../explanation/overview.md#which-annotation-events-are-rejected-by-default)
    for the reasoning, and
    [Read the database with pandas and R](read-database-with-pandas-and-r.md#the-tables-youll-query)
    for how the resolved set is recorded and keyed.

`method` also accepts `'Ferrarelli2007'`, `'Nir2011'`, `'Wamsley2012'`,
`'Martin2013'`, `'Ray2015'`, or `'Lacourse2018'`. `polar='opposite'` is
available for inverted-reference recordings, and `ref_chan=[...]` re-references
before detection.

`cat` is passed straight through to Wonambi's `wonambi.trans.select.fetch`,
which defines it as a 4-position concatenation flag (`0` = keep separate,
`1` = concatenate):

- position 1 — concatenate across sleep **cycles**
- position 2 — concatenate across sleep **stages**
- position 3 — concatenate across **discontinuous** segments of signal
  (gaps within an otherwise matching stage/cycle/event-type condition)
- position 4 — concatenate across **event types** (not relevant here, since
  `detect_spindles` only fetches one event type at a time)

So `cat=(1, 1, 1, 0)` merges signal across cycles, stages, and
discontinuities into one continuous run per channel before detection, rather
than detecting cycle-by-cycle or stage-by-stage. Use `cat=(0, 0, 0, 0)` if you
want cycles and stages kept separate instead.

Since 4.6 `cat` defaults to `(1, 1, 1, 0)` in all three detectors, and passing
`cat=None` means that default. Anything that is not a four-flag tuple of 0 and 1
raises `ValueError` before detection starts.

## Interpreting Results

Spindles are in the events database (`events` table, `event_type = 'spindle'`)
as soon as detection returns — there's no export or import step. Query it
with pandas or R:

```python
import sqlite3
import pandas as pd
from turtlewave_hdEEG import existing_db_in

# The one database in the folder: <recording>_neural_events.db, or
# neural_events.db in a folder from before 4.7. Open it read-only so a wrong
# path cannot create an empty file that later blocks detection.
db = existing_db_in('wonambi')
conn = sqlite3.connect(f'file:{db}?mode=ro', uri=True)
spindles = pd.read_sql_query(
    "SELECT channel, start_time, duration, stage, peak2peak_amp, rms "
    "FROM events WHERE event_type = 'spindle' AND method = 'Moelle2011'",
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
    existing_db_in('wonambi'), event_type='spindle', method='Moelle2011',
    stage=['NREM2', 'NREM3'], subject='sub-001',
    reject_types=['Artefact'],  # must match the detection call
)
print(format_density_table(density_df))
```

See [Read the database with pandas and R](read-database-with-pandas-and-r.md)
for more query patterns, including how to pull a flat CSV back out with
`export_events_to_csv` if a downstream tool needs one.

!!! note "Using the legacy JSON → CSV → import path instead"
    If you passed `write_db=False` above, detection wrote one JSON file per
    channel to `json_dir` instead. Aggregate and import it the pre-4.2 way:
    ```python
    from turtlewave_hdEEG.dbwrite import fmt_freq_token

    freq_range = fmt_freq_token(11, 13)  # must match `frequency` above
    file_pattern = f"spindles_Moelle2011_{freq_range}_NREM2NREM3"

    event_processor.export_spindle_parameters_to_csv(
        json_input='wonambi/spindle_results',
        csv_file='wonambi/spindle_results/spindle_parameters.csv',
        file_pattern=file_pattern,
    )
    event_processor.export_spindle_density_to_csv(  # deprecated; JSON-only
        json_input='wonambi/spindle_results',
        csv_file='wonambi/spindle_results/spindle_density.csv',
        stage=['NREM2', 'NREM3'],
        file_pattern=file_pattern,
    )
    event_processor.import_parameters_csv_to_database(  # deprecated
        csv_file='wonambi/spindle_results/spindle_parameters.csv',
        db_path='wonambi/subject001_neural_events.db',  # named after the recording
        method='Moelle2011',
    )
    ```
    Build `file_pattern`'s frequency segment with `fmt_freq_token`, not a
    hand-written f-string — a formatter that doesn't match what
    `detect_spindles` wrote (e.g. rounding `11` to `11.0`) matches zero JSON
    files and, by default, raises `FileNotFoundError` rather than silently
    exporting an empty CSV. `import_parameters_csv_to_database` accepts an
    optional `event_type=` / `method=` override and refuses to import over
    rows the direct-write path already wrote unless you pass `force=True` —
    see
    [Write Detection Results Directly to the Database](direct-to-database-detection.md#pull-a-csv-back-out-of-the-database)
    and
    [About naming, subject identity & provenance conventions](../explanation/naming-and-identity-conventions.md).

## Optimizing Detection

### For High Sensitivity

If you want to detect more spindles (higher sensitivity):

- Widen the frequency range (e.g. 9-16 Hz)
- Widen the duration range, or lower the minimum duration
- Try `Wamsley2012`, which tends to be more permissive than amplitude-threshold
  methods like `Ferrarelli2007`

!!! note "Lacourse2018 (A7) is not a permissive method"
    `Lacourse2018` uses four thresholds — `abs_pow_thresh`, `rel_pow_thresh`,
    `covar_thresh`, `corr_thresh` — passed via `**detector_params`. The usual
    `det_thresh` / `sel_thresh` overrides do nothing for this method.
    `abs_pow_thresh` (default 1.25, in log10(uV^2) of 11-16 Hz power) is an
    absolute floor calibrated on young adults, and it is usually the binding
    criterion: on lower-amplitude recordings (older adults, Parkinson's, some
    OSA) it can suppress most or all detections even though the other three
    criteria pass freely. A negative `abs_pow_thresh` switches to an adaptive
    `mean + |t|*SD` rule instead of the fixed floor, but that is a calibration
    choice to validate against scored data, not a published A7 setting. The
    default `duration` for this method is `(0.3, 2.5)`, A7's own bound per
    Lacourse et al. 2018 — leave it unset unless you have a reason to
    override it. Overriding it to anything else, such as the package's
    global `(0.5, 3.0)`, cuts recall substantially and logs a warning.

### For High Specificity

If you want only clear, unambiguous spindles:

- Narrow the frequency range to a sub-band (e.g. 12-14 Hz)
- Raise the minimum duration
- Pass method-specific threshold overrides via `**detector_params` (e.g.
  `det_thresh`, `sel_thresh` for RMS-based methods)

### For Specific Sleep Stages

Pass the stages you want directly to `stage`:

```python
spindles = event_processor.detect_spindles(
    method='Moelle2011',
    chan=test_channels,
    stage=['NREM2', 'NREM3'],  # Only NREM stages 2 and 3
)
```

## Common Issues

### No Spindles Detected

If detection produces no results:

- **Check annotations**: Ensure sleep staging completed successfully
- **Verify data quality**: Check for excessive artifacts
- **Check frequency range**: Ensure it matches your data's spindle band
- **Try a different method**: Methods differ substantially in sensitivity

### Too Many False Positives

If you're getting many artifacts detected as spindles:

- **Narrow frequency range**: Use a tighter sigma-band
- **Raise thresholds**: Pass a stricter `det_thresh` / `sel_thresh` via
  `**detector_params`
- **Improve preprocessing**: Run artifact detection first
- **Check specific channels**: Some channels may be noisier

### Performance Issues

If detection is slow:

- **Reduce channel count**: Process only channels of interest
- **Use batch processing**: Process multiple files overnight
- **Check system resources**: Ensure adequate RAM available

## Batch Processing Multiple Files

To process multiple files efficiently, loop over subjects and reuse the same
`ParalEvents` call shape:

```python
import os
from wonambi.dataset import Dataset as WonambiDataset
from turtlewave_hdEEG import ParalEvents, CustomAnnotations

subjects = ['sub-001', 'sub-002', 'sub-003']

for subject in subjects:
    root_dir = f'data/{subject}/'
    data = WonambiDataset(os.path.join(root_dir, f'{subject}_eeg.set'))
    annot = CustomAnnotations(os.path.join(root_dir, 'wonambi', f'{subject}_annotations.xml'))

    event_processor = ParalEvents(dataset=data, annotations=annot)
    # AUTO resolves the database as a sibling of json_dir, i.e. an existing
    # data/<subject>/wonambi/neural_events.db, else a new
    # data/<subject>/wonambi/<subject>_eeg_neural_events.db — one database
    # per recording.
    spindles = event_processor.detect_spindles(
        method='Moelle2011',
        chan=['E110', 'E111', 'E112'],
        frequency=(11, 13),
        stage=['NREM2', 'NREM3'],
        json_dir=os.path.join(root_dir, 'wonambi', 'spindle_results'),
        subject=subject,
    )
    print(f"{subject}: detected spindles on {len(spindles)} channels")
```

## Next Steps

After detecting spindles, you might want to:

- Run slow wave detection for comparison — [Detect Slow Waves](detect-slow-waves.md)
- Analyze slow-wave/spindle coupling — [Run PAC Analysis](run-pac-analysis.md)
- Review detected events in the QC dashboard — [Review EEG Events](review-eeg-events.md)
- Read the database from pandas or R — [Read the Database with pandas and R](read-database-with-pandas-and-r.md)
- Resume interrupted runs, verify coverage, or opt out to legacy JSON — [Direct-to-Database Detection](direct-to-database-detection.md)
