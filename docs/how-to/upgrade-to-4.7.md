# How to Upgrade to turtlewave-hdEEG 4.7

4.7 names new databases after the recording, checks that each database is only
ever written with the recording it was built from, stops detection from adding
events beside events found under a different sleep scoring, and records which
review decisions were made inside a review sample. This guide covers what
happens to your existing folders and what to re-run.

## Before you start

Back up each database. Close the detection GUI, the review GUI and any running
script first.

```bash
cp wonambi/neural_events.db wonambi/neural_events.db.bak-pre-4.7
```

## What changes for existing folders

Nothing is renamed for you.

- A folder that holds `neural_events.db` keeps using it. Detection, the review
  GUI and the scripts open it exactly as before.
- A new database is named `<recording stem>_neural_events.db`, where the stem is
  the `.set` file name without its extension. `MCI042_BL.set` gives
  `MCI042_BL_neural_events.db`.
- Databases of several recordings can sit side by side in one folder, each named
  after its recording.
- If a folder holds both `neural_events.db` and this recording's named database,
  detection stops with a message naming both files. Move the one you do not want
  out of the folder, then run again. Check which of the two holds your review
  decisions before you delete either.
- A legacy `neural_events.db` that is stamped with another recording is skipped
  only if that recording's file is still in the same folder. If that file is
  gone, 4.7 takes the database to be this recording renamed, and the identity
  check decides.

See [the resolver rules](../reference/api/dbwrite.md#database-naming-and-recording-identity-47)
for the full order.

## Rename an existing database

Renaming is optional. Do it when you want one folder to hold several recordings,
or want the file to say which recording it belongs to.

1. Close every GUI and every script that has the database open. The tool cannot
   see an idle program. If one still has it open, the rename goes ahead and that
   program's next write fails; it has to reopen the database under the new name.
2. Run:

    ```bash
    turtlewave_rename_db /data/MCI042/wonambi/neural_events.db /data/MCI042/MCI042_BL.set
    ```

3. Open the database in the review GUI under its new name
   (**File → Open Database…**).

The tool moves the `-journal`, `-wal` and `-shm` files with the database. It
refuses, and changes nothing, when the file does not exist, when the new name
already exists, when the database is locked, or when the database records a
different recording than the one you named. See the
[command reference](../reference/api/cli.md#rename-a-database-after-its-recording).

Pass the recording as a full path. A bare name resolves against the current
folder, which is rarely the folder you meant.

## The recording is now checked

The first 4.7 detection run into a database stores the recording's file name,
number of samples, sampling rate and start time in `db_meta`. Every later run
compares the recording with that record:

- A different number of samples or sampling rate **refuses** the run. Nothing
  is written.
- A different file name or start time only **warns**. A renamed file is the
  usual cause.
- The review GUI unloads an EEG file whose length or sampling rate differs, and
  keeps a renamed file that matches.
- A database from before 4.7 has no record yet. Until its first 4.7 run, both
  programs fall back to the subject-name check. Neither GUI ever stamps a
  database; only detection does.

!!! warning "An unstamped database that holds two recordings"
    A legacy database that holds events from two recordings is stamped by the
    first 4.7 run with **that run's recording**. The subject guard allows only
    one subject per database, so the subject cannot show this. Check the
    database against each recording instead:

    ```bash
    sqlite3 neural_events.db "SELECT MIN(start_time), MAX(end_time) FROM events;"
    ```

    Compare that range with the length of each recording. Events past the end of
    a recording came from a longer one. Also ask whether the folder ever held two
    recordings of the same subject, for example a baseline and a follow-up. If it
    did, treat the database as mixed.

    You can also list the annotation files the stored analysis used:

    ```bash
    sqlite3 neural_events.db "SELECT annotation_file, COUNT(*) FROM analysed_time GROUP BY 1;"
    ```

    More than one file is conclusive: the database holds more than one
    recording. One file proves nothing. A second recording of the same subject
    with the same stages and reject set replaces the first one's row, so the
    query then shows a single file.

## Sleep scoring changed since the events were detected

Every run records a fingerprint of the sleep scoring it used. If you re-score
the recording and then run detection onto channels that already hold events from
the old scoring, 4.7 stops with `ScoringChangedError` and writes nothing. Adding
new events beside the old ones would count both scorings in the density.

To fix it, re-detect the affected channels with `replace_channels`:

```python
spindles = event_processor.detect_spindles(
    method='Moelle2011',
    chan=['Cz', 'Fz', 'Pz'],
    frequency=(11, 13),
    stage=['NREM2', 'NREM3'],
    replace_channels=['Cz', 'Fz'],   # the channels named in the error
)
```

Their old events are deleted and detected again. Other channels and methods are
not changed. In the detection GUI the same choice appears as a dialog, `Scoring
changed since these events were detected`, with the buttons **Replace and
re-run** and **Cancel** (the default).

Review decisions carry over to the new events. A decision moves to the new event
of the same method and band that starts within 0.1 s of the old one, when
exactly one such event exists. Any other decision stays in the database but is
hidden in the review GUI. The run log reports how many moved and how many were
kept.

`event_density` gains a `scoring_changed` column, true for a channel whose
density mixes two scorings. It is set per channel, so after a
`replace_channels` re-run only the channels left under the old scoring read
true. A database from before 4.7 has no fingerprints, so it reads false.

## `detrend=True` now runs

In the slow-wave and K-complex detectors, `detrend=True` failed silently inside
a try block and the data was never detrended. It runs now. If you used
`detrend=True`, **your results change** and you should re-detect. The default is
off, so runs that never set it are unaffected.

## The detection GUI reused the first recording's annotations

In 4.6.x the detection GUI cached the scoring at the first detection **Run** of
a session and ignored any later change. Loading another recording, **Generate
Annotations** (for example ticking artefacts), re-scoring in Wonambi, or browsing
to another annotation file all went unnoticed, and later runs used the cached
scoring. **Re-run any detection GUI session in which the scoring XML or the
recording changed after the first Run.** 4.7 reads the scoring XML again on every
**Run**.

The detection GUI also:

- shows its version at the right of the status bar (`v4.7.0`) and in **Help →
  About**;
- refuses an Output Directory inside a `qc_backup` folder, or one that holds
  `rerun_sidecar.xml`, and offers the recording folder instead;
- refuses to run when you browsed to a new EEG Data File but did not click
  **Load Data**, with the dialog `EEG file not loaded`;
- refuses to run when the output folder holds a database built from another
  recording, or two databases for this recording, and names both.

## Review decisions and the review sample

`event_reviews` gains `sample_id` and `blind` the first time a 4.7 program opens
the database. At that moment the database records `review_context_since`.

- `sample_id` is the review sample a decision was made in.
- `blind` is 1 when other reviewers' decisions were hidden, 0 when visible.

Only decisions made **in** the sample count toward its precision. A decision made
while browsing no longer enters the estimate. Decisions made before the upgrade
still count. The precision report gains `n_nonblind`, the number of counted
decisions made with others visible. They are counted, not excluded.

Three consequences for a team:

- **Every reviewer must use 4.7 once a database is migrated.** A 4.6.3 review GUI
  writes no `sample_id`, so its sample decisions stop counting. It also wipes
  `sample_id` and `blind` on any row it rewrites.
- **A comment edit on a pre-4.7 sample label, made while browsing, drops that
  label from the precision.** The edit rewrites the row outside the sample. Edit
  comments from inside the sample.
- Deciding, outside sample mode, an event you already labelled in the sample asks
  first (`Event is in the review sample`). **Cancel** is the default.

The review GUI also reorders **File** to Open EEG File…, Open Database…, Open
Annotation File…, Export re-run package…, Exit. It warns when you open a
`_review-qc.xml` or a `rerun_sidecar.xml` as the annotation file, because the
exclusions are then counted twice, and it shows a `Decision not saved` dialog
when the database refuses a write.

## Verify

```bash
python -c "import turtlewave_hdEEG; print(turtlewave_hdEEG.__version__)"
```

```bash
sqlite3 MCI042_BL_neural_events.db "SELECT key, value FROM db_meta WHERE key LIKE 'recording_%';"
```

The second command lists the stamped file name, number of samples, sampling rate
and start time after the first 4.7 detection run.
