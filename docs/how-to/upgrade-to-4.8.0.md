# How to Upgrade to turtlewave-hdEEG 4.8.0

4.8.0 changes which annotation types a detection excludes when you do not say, and a database now keeps one such set for each kind of event, method and band. This guide covers what that does to databases and scripts you already have, how to keep a cohort comparable, and what to regenerate.

The library calls the set of excluded annotation types the reject set and names movements `Move`; the detection GUI calls it the exclusion set and shows Movement. They are the same thing. This guide uses the library words in the library and script sections and the GUI words in the GUI sections.

A scope is one event type, method and band, for example Moelle2011 spindles at 11-13 Hz. A database keeps one reject set for each scope.

If you use only the GUIs: back up your databases (see Before you start), then read [What the detection GUI dialogs mean](#what-the-detection-gui-dialogs-mean) and [Review GUI changes](#review-gui-changes).

## Before you start

Upgrade every environment that opens the database to 4.8.0 first, including cluster environments, and do this before you write to it. A database that you write with 4.8.0 and then read with an older release gives wrong results in two ways: the older release does not know `reject_types` in `pac_coupling`, and it does not know the `DeltaZC` rows. See [Upgrade Before Writing DeltaZC Rows](upgrade-before-delta-waves.md) for the `DeltaZC` side, which stays a separate page because it concerns anyone who shares a database between environments, whether or not they use delta waves.

Copy every database you will open with 4.8.0. The first time 4.8.0 opens a database for writing, it adds a column to `pac_coupling` (see [The PAC table has a `reject_types` column](#the-pac-table-has-a-reject_types-column)). In the detection GUI the database is in the `wonambi` folder inside the Output Directory.

```bash
cp wonambi/subject001_neural_events.db wonambi/subject001_neural_events.db.bak-pre-4.8.0
```

## What changed

- **The default reject set is `Artefact` only.** `turtlewave_hdEEG.utils.DEFAULT_REJECT_TYPES` is `('Artefact',)`. It was `('Artefact', 'Arousal', 'Move')` in 4.4 to 4.7 and `('Artefact', 'Arousal')` before 4.4. `PRE_4_8_DEFAULT_REJECT_TYPES` keeps the 4.4 to 4.7 set. EEGLAB boundary markers (where data were cut out) stay excluded, because they are written as `Artefact`.
- **Scripts that list `reject_types` explicitly are unchanged.** A script that relies on the default now excludes only `Artefact`. That changes the analysed time. For a detector whose threshold is computed from the whole analysed signal (the methods in `turtlewave_hdEEG.utils.WHOLE_SIGNAL_THRESHOLD_METHODS`, listed under [When to add Arousal](#when-to-add-arousal)) it also changes the thresholds, and so the event counts. Results from the 4.8.0 default are not comparable with results from the 4.4 to 4.7 default. Do not pool them.
- **`event_density` and `read_analysed_time` called without `reject_types` do not guess.** One stored set is used (and logged). More than one raises `ValueError`.
- **A scope keeps one reject set.** A run that would write events under a different set to channels that already hold that scope's events is refused, unless those channels are listed in `replace_channels`.
- **`pac_coupling` records the reject set** in a new `reject_types` column that is part of its primary key.
- **`LargeDataset` reads a lone event** in an older-format `.set` (see [Regenerate files from older-format `.set` recordings](#regenerate-files-from-older-format-set-recordings)).
- **The GUIs follow the new default.** See [What the detection GUI dialogs mean](#what-the-detection-gui-dialogs-mean).

## Keep an ongoing cohort comparable

If part of a cohort was detected with the 4.4 to 4.7 default, pass that set explicitly for the rest of it:

```python
spindles = event_processor.detect_spindles(
    method='Moelle2011',
    chan=['E110', 'E111', 'E112'],
    frequency=(11, 13),
    stage=['NREM2', 'NREM3'],
    reject_types=['Artefact', 'Arousal', 'Move'],   # the 4.4 to 4.7 default
    json_dir='wonambi/spindle_results',
    subject='sub-001',
)
```

`reject_types=list(PRE_4_8_DEFAULT_REJECT_TYPES)` says the same thing (`from turtlewave_hdEEG import PRE_4_8_DEFAULT_REJECT_TYPES`). A cohort started before 4.4 used the pre-4.4 set, usually `['Artefact', 'Arousal']`. Use the same set for `analyze_pac`, `event_density` and `read_analysed_time`.

In the detection GUI, tick **Arousal** and **Movement** in **Excluded event types**, or press **Tick Arousal and Movement** in the notice above the checkboxes.

A new cohort has no earlier results to match. Choose the set that suits the question and write it in your methods. `Move` is worth considering for slow-wave and K-complex runs, because electrode movement produces large slow deflections those detectors can take for events.

## When to add Arousal

The 4.8.0 default leaves scored arousals in the analysed signal. For most uses that is fine. For one kind of detector it can matter a lot. One recording shows how much, and it is one recording, not a rule.

The recording is one night of one participant, from obstructive sleep apnoea treatment data. It has 347 scored arousals, which cover 4.8% of N2 and N3 time. Three channels of the 256-channel recording were detected twice, once with `Arousal` excluded and once with it left in. In every "X against Y" below, X is the count with arousals left in (the 4.8.0 default, `Artefact` only) and Y is the count with `Arousal` excluded.

`Moelle2011` takes its threshold from the mean and standard deviation of the whole analysed signal. On one central channel it found 7 spindles against 122 at 9-12 Hz, and 10 against 222 at 12-15 Hz. The threshold rose from 3.43 to 6.20 microvolts at 9-12 Hz and from 2.85 to 4.95 microvolts at 12-15 Hz. Most of the lost spindles were more than 5 seconds from any arousal. On a second channel the loss was smaller: 151 against 231 at 9-12 Hz and 772 against 840 at 12-15 Hz.

Methods with fixed or local thresholds changed little. At 11-16 Hz, `Lacourse2018` found 35 against 31 on a central channel and 793 against 745 on a parietal channel (the two pairs are two channels, not two bands; the first number of each pair is with arousals left in, the second with `Arousal` excluded). `Ray2015` at 11-16 Hz on the same two channels found 415 against 338 and 1108 against 1029, in the same order. Most of the extra events were inside scored arousals.

### Which methods are affected

The constant `turtlewave_hdEEG.utils.WHOLE_SIGNAL_THRESHOLD_METHODS` lists the methods whose threshold comes from the whole analysed signal, and so can move when arousals are left in:

- Spindles: `Ferrarelli2007`, `Moelle2011`, `Nir2011`, `Wamsley2012`, `Martin2013`, `CIRUS`, and `Lacourse2018` only in its adaptive form (a negative `abs_pow_thresh`).
- Slow waves and delta waves: `Ngo2015`, `Staresina2015`, and `DeltaZC` with the percentile rule (`DeltaZC-P`, which is the default delta-wave rule) or the MAD rule (`DeltaZC-M`).

These are not affected: `Ray2015`, `Lacourse2018` with its default fixed `abs_pow_thresh`, `Massimini2004` and `AASM/Massimini2004` (fixed microvolt cut-offs), `DeltaZC-F` (fixed microvolts), and the K-complex detector with its default method. The function `turtlewave_hdEEG.utils.threshold_from_whole_signal(method, detector_params=None)` answers the question for one method.

### The warning

A detection call logs one WARNING when a method of the run is in the constant, `Arousal` is not in the resolved reject set, and the annotations hold at least one `Arousal` event inside the analysed stages. The text is:

```text
WARNING Moelle2011 sets its threshold from the whole analysed signal, and this recording has 347 scored arousals (1912 s) in the analysed stages that are not excluded. Arousals can raise the threshold and hide spindles. To exclude them pass reject_types=['Artefact', 'Arousal'].
```

The method name, the count, the seconds, the event name (`spindles`, `slow waves` and so on) and the list at the end depend on the run. With two affected methods in one call the first clause reads `Ngo2015 and Staresina2015 set their thresholds`. The warning changes no result.

Two limits. It counts annotation events named exactly `Arousal`. It does not subtract arousal time that `Artefact` already covers, so the count and the seconds can include arousals that are excluded anyway.

### When to pass Arousal

Pass `reject_types=['Artefact', 'Arousal']` in three cases:

- You use a method listed above on recordings with many arousals.
- You compare groups whose arousal load differs, such as patients and controls, or treated and untreated nights.
- You want a cohort to match earlier results that excluded `Arousal`.

Keep one set for a whole cohort. A cohort detected under two sets is not comparable (see [Keep an ongoing cohort comparable](#keep-an-ongoing-cohort-comparable)).

```python
spindles = event_processor.detect_spindles(
    method='Moelle2011',
    chan=['E110', 'E111', 'E112'],
    frequency=(9, 12),
    stage=['NREM2', 'NREM3'],
    reject_types=['Artefact', 'Arousal'],
    json_dir='wonambi/spindle_results',
    subject='sub-001',
)
```

### In the detection GUI

Tick **Arousal** under **Excluded event types** on the Setup tab, and choose a **new Output Directory**, so the run writes a new database. Running again into the same database runs, but arousals are still not excluded. A database keeps one exclusion set for each kind of event, method and band, so the pre-run dialog **Exclusion set differs from earlier runs** offers only **Use the earlier set** (which unticks Arousal again, because that is the set the events there were detected with), or **Cancel**.

After the arousal warning, the GUI adds this log line:

> In this window: to exclude arousals, tick Arousal under Excluded event types on the Setup tab and run again into a new Output Directory (this database keeps the exclusion set these events were detected with).

The GUI log prefixes the library warning itself with `WARNING:`.

## Check what a database holds

List the reject set of each scope, through the run that wrote its events:

```python
import sqlite3

conn = sqlite3.connect('file:wonambi/subject001_neural_events.db?mode=ro', uri=True)  # read-only: never creates a file
for row in conn.execute(
        "SELECT e.event_type, e.method, e.freq_lower, e.freq_upper, "
        "r.reject_types, COUNT(*) "
        "FROM events e LEFT JOIN detection_runs r ON r.run_id = e.run_id "
        "GROUP BY 1, 2, 3, 4, 5"):
    print(row)
```

`reject_types` is the sorted, comma-joined key, so `Arousal,Artefact,Move` is a 4.4 to 4.7 default run and `Artefact` is a 4.8.0 default run. `None` means the run recorded no set (a run from before 4.4, or events imported from CSV). A database from before 4.4 uses its stored `reject_artifacts` and `reject_arousals` flags when you read densities.

The density denominators are stored per set:

```python
print(conn.execute(
    "SELECT reject_types, COUNT(*) FROM analysed_time GROUP BY 1").fetchall())
```

## Read a database that holds two sets

Called without `reject_types`, `event_density` and `read_analysed_time` use the one set the database stores. When it stores more than one, they raise `ValueError` that names the sets and the argument to pass:

```text
This database stores density denominators for 2 different reject sets ('Arousal,Artefact,Move'; 'Artefact') and the read did not say which one to use. ...
```

Name the set the counted events were detected under:

```python
from turtlewave_hdEEG import read_analysed_time
from turtlewave_hdEEG.density import event_density, format_density_table

db = 'wonambi/subject001_neural_events.db'
density_df = event_density(
    db, event_type='spindle', method='Moelle2011',
    stage=['NREM2', 'NREM3'],
    reject_types=['Artefact', 'Arousal', 'Move'],
)
print(format_density_table(density_df))

denominators = read_analysed_time(db, subject='sub-001',
                                  reject_types=['Artefact', 'Arousal', 'Move'])
```

`missing='nan'` does not soften this error. The deprecated `reject_artifacts` and `reject_arousals` booleans follow the same rule.

The set a run used is in `detection_runs.reject_types`, reached from an event through `events.run_id`. The `events` table itself does not carry it.

The `v_event_density` view is unchanged and pairs each scope with every stored set, so a database that holds two sets returns two rows per scope. Add `reject_types = 'Artefact'` (or the set you want) to the `WHERE` clause. See [Read the database with pandas and R](read-database-with-pandas-and-r.md).

!!! warning "One set per scope when you pass `reject_types=`"
    An explicit-set read counts every event of the scope against that set's denominator. If some of the scope's events were detected under another set, `event_density` logs one WARNING and changes no number. Keep one set per scope. For example (the sets and channels depend on the database):

    ```text
    WARNING This read uses the denominator of reject_types='Artefact', but 12 event(s) on channel(s) E110 were detected with reject_types='Arousal,Artefact,Move'. Their density is still computed against the 'Artefact' denominator, which is not the analysed time those events were detected in. Read them with the reject set their runs used (reject_types=), or re-detect those channels under one set (replace_channels=) so the scope holds a single reject set. Channels with no events cannot be checked: their zero rows are always reported under the set requested.
    ```

    The check reads the set each event's run recorded, so events with no run link and runs with no recorded set are not compared, and a channel with no events cannot be checked.

    In the detection GUI, the library warning is followed by this log line:

    > In this window: these densities mix exclusion sets and should not be reported. To get comparable densities, detect these events again into a new Output Directory with one exclusion set ticked.

!!! note "A limit of the write check"
    The check that refuses a run under another set looks at the events and at the run each event is linked to. After a forced CSV re-import leaves events with no run link in a scope that was later fully replaced under another set, a run under the same set as the stored events can be refused. A run with `replace_channels` gets through. Treat the refusal as a prompt to replace the whole scope, as in the next section.

!!! note "A replace leaves the old denominators"
    After you move a scope to another set (next section), the `analysed_time` rows of the old set stay in the database. A read with no `reject_types` therefore still raises until you pass the set. This is expected: the denominators are keyed on the set, and nothing deletes the earlier ones.

## Move a scope to another set

Re-detecting a scope with a different set, on channels that already hold that scope's events, is refused, so that the scope never becomes the union of two searches that cover different time. The message names the set stored, and the `reject_types=` to pass to keep it. To change the set instead, use one of two routes. Neither deletes anything unless you ask.

**Write the new set to a new database.** Choose a new Output Directory (GUI) or a new `db_path` (script). The run writes a new database. The old one is untouched. A new `json_dir` alone is not enough: with no `db_path`, the database is taken from the parent folder of `json_dir`, so a `json_dir` beside the old one uses the same database. This is the safe route when you want to compare the two sets.

**Replace the whole scope in place, from a script.** List every channel that holds the scope's events, and pass the list as both `chan` and `replace_channels`. The old events of those channels are deleted in the same transaction as the new ones are written.

```python
import sqlite3

db = 'wonambi/subject001_neural_events.db'
conn = sqlite3.connect(f'file:{db}?mode=ro', uri=True)
channels = [r[0] for r in conn.execute(
    "SELECT DISTINCT channel FROM events "
    "WHERE event_type = 'spindle' AND method = 'Moelle2011' "
    "AND freq_lower = 11 AND freq_upper = 13 ORDER BY channel")]
conn.close()

spindles = event_processor.detect_spindles(
    method='Moelle2011',
    chan=channels,
    frequency=(11, 13),
    stage=['NREM2', 'NREM3'],
    reject_types=['Artefact'],
    replace_channels=channels,   # every channel of the scope, not a subset
    db_path=db,
    json_dir='wonambi/spindle_results',
    subject='sub-001',
)
```

Replace every channel. The check looks only at the channels a run is about to write, so a run on a subset can leave the scope under two sets, and then density reads need `reject_types=` for each channel group. Later runs under the new set work once the whole scope has switched.

Replacing is a new analysis, not a repair. Counts change, and for the whole-signal-threshold methods the thresholds change too. See [Re-run detection on reviewer-selected channels](rerun-detection-on-channels.md) and [Upgrade to 4.7](upgrade-to-4.7.md#sleep-scoring-changed-since-the-events-were-detected) for how `replace_channels` treats review decisions.

## The PAC table has a `reject_types` column

`pac_coupling` gains a `reject_types` column, and the column is part of its primary key:

- The migration happens on a write open, the first time 4.8.0 opens the database for writing (`ensure_pac_schema`). It runs in one transaction. Existing rows are kept and labelled `<not recorded>`, because the set they were computed under was never stored and cannot be recovered.
- A PAC run under another set adds rows beside the old ones. It does not replace them. After a run from the GUI, the log counts the rows under other sets (see [What the PAC database check logs](#what-the-pac-database-check-logs)).
- Older TurtleWave versions can still write to a migrated database, but should not: their rows are labelled `<not recorded>`, and they give wrong results on `reject_types` and `DeltaZC` rows. See [Before you start](#before-you-start) and [Upgrade Before Writing DeltaZC Rows](upgrade-before-delta-waves.md).
- SQL and R users must filter on `reject_types`, or a query returns rows of every set. See [Read the database with pandas and R](read-database-with-pandas-and-r.md#read-pac-results).

```python
import sqlite3

conn = sqlite3.connect('file:wonambi/subject001_neural_events.db?mode=ro', uri=True)
print(conn.execute(
    "SELECT reject_types, COUNT(*) FROM pac_coupling GROUP BY 1").fetchall())
```

What the migration keeps, skips and loses:

- **Kept.** Every row, with the values of every column the new table has. Indexes and triggers you made on the table, or on a view that reads it, are kept and recreated from their stored SQL.
- **Skipped.** An index, trigger or view whose SQL names a column the new table lacks (a column you added) is skipped, and the log quotes its SQL. A view that no longer reads once recreated is dropped, and the log says so. Recreate a skipped object by hand from the logged SQL if it still means something.
- **Lost.** The data in user-added columns. The new table does not have them.
- **Not shrunk.** The migration does not run `VACUUM`, so the file keeps its size.

To label old rows with their set, re-run the PAC analysis under it. A CSV back-fill does the same only when you pass `reject_types=`; see [Back-fill PAC results into the database](backfill-pac-to-database.md).

### What the PAC database check logs

After a PAC run from the GUI, the log counts the rows the database holds for the subject:

```text
Database check: {total} pac_coupling row(s) for subject '{subject}' with {ticked} excluded in {db_path}, by scope:
```

When the table also holds rows under other sets, one more line follows:

```text
Also in this database for subject '{subject}': {n} pac_coupling row(s) under other exclusion sets ({sets}). Do not pool them with this run's rows.
```

Rows with no recorded set appear in `{sets}` as `set not recorded, written before 4.8.0`.

For example (the numbers and names depend on the database):

```text
Database check: 48 pac_coupling row(s) for subject 'sub-001' with Artefact excluded in wonambi/sub-001_neural_events.db, by scope:
    event_type='slow_wave', method='Massimini2004': 48 row(s)
Also in this database for subject 'sub-001': 48 pac_coupling row(s) under other exclusion sets (set not recorded, written before 4.8.0). Do not pool them with this run's rows.
```

## Regenerate files from older-format `.set` recordings

Before 4.8.0, an older-format (non-HDF5) EEGLAB `.set` that held exactly one event was read as if it had none. Four things went wrong on such a file:

- A lone `boundary` was not masked as `Artefact`, and was not used as a `DeltaZC` cut.
- The recording start date was not read.
- With `etc.stages` and a boundary that removed data, the scoring came out all `Unknown`.
- No lone event of any type was read, so none became an annotation.

Files with no event, or two or more, were read correctly; a file with no `event` field at all reads as zero events. To see whether a file is affected, open it with 4.8.0:

```python
import h5py
from turtlewave_hdEEG import LargeDataset

path = 'sub-001_eeg.set'
data = LargeDataset(path)
print('HDF5 (v7.3):', h5py.is_hdf5(path))
print('events:', len(data.header.get('event', {}).get('onsets', [])))
```

A file that prints `HDF5 (v7.3): False` and `events: 1` was affected. Regenerate the scoring XML for it, and re-run the detections made from it. Files that are HDF5 (v7.3) were not affected.

## What the detection GUI dialogs mean

Only **Artefact** is ticked in **Excluded event types** by default, and the boxes always appear in the same order: Artefact, Arousal, Movement, Respiratory, Snoring. A notice above them reads:

> Changed in 4.8.0: only Artefact is excluded by default. Earlier versions also excluded Arousal and Movement. Counts and densities from the two settings cover different amounts of sleep and are not comparable. To match runs made before 4.8.0, tick Arousal and Movement.

**Got it** dismisses the notice for good: the notice does not come back in later sessions, and any later window that finds the saved setting keeps it hidden, whatever version saved it. **Tick Arousal and Movement** ticks the two boxes. **Restore defaults** returns to Artefact only. After a run that used the default, the log adds a note that the default changed.

Before each spindle, slow-wave, delta-wave and K-complex run, the GUI checks the database for that kind of event, method and band. Two dialogs can appear.

**Exclusion set differs from earlier runs** appears when the database holds that method and band under one set and the ticked set is different. It reads, for example:

> This database holds spindles (Moelle2011 11–13 Hz) detected with Artefact, Arousal, Movement excluded. This run would exclude Artefact.

Its explanation says that a database keeps one set for each kind of event, method and band, and that the default changed in 4.8.0. It has two buttons:

- **Use the earlier set** ticks the stored set and runs with it (`Use the earlier set: this run excludes Artefact, Arousal, Movement. Nothing is deleted.`).
- **Cancel** does not run. To detect with the ticked set instead, the dialog says: `To detect with Artefact excluded instead, cancel and choose a new Output Directory: the run then writes a new database.`

**Exclusion sets are mixed in this database** appears when the database holds that method and band under two or more sets. It has only a **Close** button. It reads, for example:

> This database holds spindles (Moelle2011 11–13 Hz) detected under 2 different exclusion sets: Artefact; Artefact, Arousal, Movement. Detection cannot add to them with any exclusion set.

Its explanation adds that densities for these events cannot be computed until every channel uses one set. To detect now, choose a new Output Directory: the run then writes a new database. To bring the database back to one set, the dialog says to re-detect every channel holding these events with one set in a single scripted run, as in [Move a scope to another set](#move-a-scope-to-another-set).

A database from before 4.4 records no set, so no dialog appears. The log says once that the earlier runs of that method and band recorded no exclusion set (made before 4.4.0) and probably excluded the pre-4.4 set, and asks you not to pool their counts or densities.

When the earlier runs of that method and band left no events in the database, there is nothing to differ from, so the GUI skips both dialogs and writes this line to the log:

> Earlier runs of Moelle2011 spindles (11–13 Hz) in this database left no events, so this run is not held to their exclusion set (Artefact, Arousal, Movement) and excludes Artefact.

When another program is using the database, the run is not started. The status bar shows:

> Detection not run: another program is using the database. Try Run again when it has finished.

The log gets a longer line that names the database file (`{db_path}` stands for its path):

> Detection not run: {db_path} is locked by another program (for example another detection run or a script writing to it). Nothing was written. Try Run again when it has finished; if it stays locked with nothing else running, the database may be on a network drive, so copy it to a local disk.

Click **Run** again once the other process has finished with the database.

When the database exists but cannot be opened, the log shows `Could not read the recorded exclusion sets from {db_path}: ...` (the error type and message follow), and the run goes on with the ticked set. It is not checked against earlier runs.

If the database changed between the check and the run (for example a script wrote to it) and the library still refuses the run, the GUI shows `Detection stopped` and asks you to click **Run** again to see the choices.

## Review GUI changes

- A channel's interpolated, excluded and queued-for-re-detect marks share one tooltip, one line per mark. The wording of the interpolated line is `Interpolated: its signal was rebuilt from neighbouring channels by the cleaning pipeline, not recorded.` See [Channel Marks and Defaults](../reference/eeg-review-gui.md#channel-marks-and-defaults).
- The status bar ends with the running version, and **Help ▸ About** names it.
- **Draw sample…** writes nothing until you press **Draw**, so **Cancel** leaves the database unchanged.
- Part of a 256-channel EGI net can be sampled when the recording is open in the GUI. From Python, pass `recording_channels=` to `prepare_population`, `preview_allocation`, `draw_review_sample`, `utils.detect_montage` and `utils.region_map`.
- When no event of a scope can be sampled, the refusal is a message in words, raised as `review_sampling.NoSampleableEventsError` (a `ValueError`).
- The warning that the scoring changed between detection runs lists at most 12 channels, then `and N more`.

## See also

- [Which annotation events are rejected by default](../explanation/overview.md#which-annotation-events-are-rejected-by-default)
- [Event density API](../reference/api/density.md)
- [Run PAC analysis](run-pac-analysis.md)
- [Upgrade to 4.7](upgrade-to-4.7.md)
- [Upgrade to 4.6.3](upgrade-to-4.6.3.md)
