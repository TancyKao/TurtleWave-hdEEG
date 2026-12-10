# Direct-to-Database Write API Reference

The `dbwrite` module holds the shared primitives that `ParalEvents`, `ParalSWA`,
`ParalKC` and `ParalPAC` use to write results straight into the recording's database
(`<recording>_neural_events.db` since 4.7, or an existing `neural_events.db`)
— the default path since 4.2 (`write_db=None`). It also provides the on-demand
DB → CSV export used to pull a flat file back out of the database, and the
`analysed_time` schema/readers that back
[`turtlewave_hdEEG.density`](density.md).

See [Direct-to-database detection](../../how-to/direct-to-database-detection.md)
for a task-oriented walkthrough, and
[About naming, subject identity & provenance conventions](../../explanation/naming-and-identity-conventions.md)
for the reasoning behind `fmt_freq_token` and the `method_db`/`method_str`
split.

A few of these primitives are worth knowing about even outside a detection call:

- **`resolve_db_target(db_path, output_dir, logger, recording)`** is the single
  source of truth for "which database file does this run write to" — explicit
  `db_path` wins, then a database beside `output_dir`/`json_dir`, then one in
  the current folder. Every detector and `analyze_pac` call this rather than
  resolving a path locally; an unresolvable target raises instead of silently
  downgrading to no write at all. See
  [Database naming and recording identity](#database-naming-and-recording-identity-47)
  for the rules inside a folder.
- **`recording_root_from_db(db_path)`** derives the recording's root directory
  from a database path (stripping a trailing `wonambi` component), used as the
  `root_dir` hint for `derive_subject`.
- **`ensure_analysed_time_schema` / `record_analysed_time` / `store_analysed_time`
  / `read_analysed_time`** create and populate the `analysed_time` table — the
  artefact-free density denominator every direct-write detection run stores
  automatically, and the only thing
  [`density.event_density`](density.md) reads besides `events` itself.
  `store_analysed_time` swallows its own failure by default (a detector run
  that already succeeded must not be lost to a denominator problem) — pass
  `strict=True` to raise instead, for a caller whose whole job *is* that
  write, such as a back-fill script. Additive; the default is unchanged, so
  the three detectors' own behaviour doesn't change.
- **`resolve_stored_reject_key` / `stored_reject_keys`** decide which stored
  reject set a density read uses. Given no `reject_types`, a database that
  stores one set uses it (logged at INFO) and one that stores more than one
  raises `ValueError` that names the sets and the `reject_types=` to pass. A
  database from before 4.4 resolves from its stored `reject_artifacts` and
  `reject_arousals` flags. `read_analysed_time` and
  [`event_density`](density.md) follow the same rule.
- **`ensure_pac_schema(conn, logger=None)`** creates `pac_coupling` and, since
  4.8.0, migrates a table that lacks the `reject_types` column in one
  transaction. The column is part of the primary key. Existing rows are kept and
  labelled `PAC_REJECT_NOT_RECORDED` (`'<not recorded>'`), the same label a row
  gets from a CSV back-fill that was not told the set, or from an older
  TurtleWave writing into a migrated database. A re-run under another set adds
  rows beside the old ones. The migration happens on a write open. It keeps
  user indexes and triggers (recreated from their stored SQL); skips, and logs
  with the SQL, any index, trigger or view that names a column the new table
  lacks; drops and logs a view that no longer reads once recreated; loses the
  data in user-added columns; and does not shrink the file (no `VACUUM`). See
  [Upgrade to 4.8.0](../../how-to/upgrade-to-4.8.0.md#the-pac-table-has-a-reject_types-column).
- **`assert_stage_format_compatible`** also refuses a run whose reject set
  differs from the set a scope's channels already hold (check 4). The refusal is
  a `ValueError` that names the stored set and the `reject_types=` that keeps it.
  Only runs that still own an event row count, so a scope can be re-detected
  under a new set after a whole-scope `replace_channels` run. The check looks at
  the channels the run will write, so a run on channels with no rows yet is not
  checked against the scope's other channels.
- **`fmt_freq_token(lo, hi)`** is the single source of truth for the
  `{freq_lo}-{freq_hi}Hz` filename/pattern token — use it on both sides of any
  round-trip that names or re-finds a detector's output.
- **`verify_channel_coverage`** answers "did every requested channel actually
  make it into the database" for a completed run; a batch script can call it
  and exit non-zero on a gap. Its return dict's `failed` and
  `events_only` keys distinguish an in-scope crash from a channel only
  vouched for by (stage-unscoped) event rows, and `scoped_status=False` flags
  a database that predates the per-scope `processing_status` schema, where the
  check falls back to a weaker, event-type-only comparison.
- **`guard_run_id`** is what a CSV import (`import_parameters_csv_to_database`
  and friends) consults before writing: it refuses to blank the `run_id`
  provenance link on rows the direct-write path already wrote, unless the
  caller passes `force=True`.
- **`open_write_connection` preserves an existing database's journal mode; a
  database it *creates* gets `DEFAULT_NEW_DB_JOURNAL_MODE` (`'DELETE'`), not
  `WAL`.** `DELETE` needs no shared-memory sidecar, so a database created
  straight on a network share or a synced cloud folder is usable from its
  first write. Converting an existing database with `set_journal_mode`
  sticks either way — a later detection run or review-GUI connection will
  not silently flip it back. See
  [Database concurrency and journalling](../../explanation/database-concurrency-and-journalling.md#why-open_write_connection-preserves-rather-than-imposes)
  for the rationale.
- **`TURTLEWAVE_SQLITE_JOURNAL`** is an explicit override in either
  direction — it forces the named mode on every database the process opens,
  including ones it creates, and beats both the `DELETE` default and the
  preserve rule above. Its main remaining job is opting a fresh database
  *into* `WAL` on fast local disk (`TURTLEWAVE_SQLITE_JOURNAL=WAL`), or
  handling a colleague still on a pre-4.0.2 install whose databases default
  to `WAL`. Precedence is: an explicit `journal=`/`mode=` argument, then this
  environment variable, then `DEFAULT_NEW_DB_JOURNAL_MODE`. See
  [Run with the database on a network drive](../../how-to/run-with-database-on-a-network-drive.md)
  and `set_journal_mode` for converting an existing database permanently.
- **`VALID_JOURNAL_MODES`** is the public tuple of journal modes SQLite
  accepts (`DELETE, TRUNCATE, PERSIST, MEMORY, WAL, OFF`) — both
  `TURTLEWAVE_SQLITE_JOURNAL` and the `journal`/`mode` arguments of
  `open_write_connection`/`set_journal_mode` are validated against it, and
  the [`turtlewave_set_journal_mode` console script](cli.md) uses it directly
  as its `--mode` argparse `choices`, so a typo is rejected at the CLI before
  any database is touched.

### Database naming and recording identity (4.7)

Since 4.7 a database is named after the recording it holds:
`<recording stem>_neural_events.db`, where the stem is the `.set` file name
without its extension (`MCI042_BL.set` gives `MCI042_BL_neural_events.db`).

`resolve_db_target` picks the file inside a folder in this order:

1. An existing `neural_events.db`. A folder from before 4.7 keeps using it.
   The exception is a legacy `neural_events.db` stamped with another
   recording: it is skipped only if that other recording's file is still in the
   same folder (it is then that recording's database). If the stamped file is
   gone, the database is taken to be this recording renamed, and the identity
   check below decides.
2. An existing `<stem>_neural_events.db` for this recording.
3. A new `<stem>_neural_events.db`, when `recording` is given.
4. `neural_events.db`, when no recording is given (callers that predate 4.7).

Named databases of different recordings sit side by side in one folder; each
recording gets its own and the others are left alone. If a folder holds both
`neural_events.db` and this recording's named database, the run cannot tell
which one is meant and `resolve_db_target` raises
[`DatabaseFolderConflict`][turtlewave_hdEEG.dbwrite.DatabaseFolderConflict]
naming both files. Move one out of the folder and run again; check which one
holds your review decisions before deleting either.

- **`db_name_for(recording)`** returns the file name for a recording. It raises
  `ValueError` for a name with no usable stem.
- **`existing_db_in(folder)`** returns the one database in a folder, for
  callers with no recording, and raises when there are several.
- **`is_database_name(name)`** is true for both naming forms.
- **`rename_db_to_recording(db_path, recording)`** renames a database to its
  recording's name and moves its `-journal`, `-wal` and `-shm` files with it.
  It refuses when the target exists, when the database is locked, or when its
  stored recording has another stem. Close every GUI and script that has the
  database open first: an idle connection cannot always be detected, and that
  program's next write then fails. The command-line wrapper is
  [`turtlewave_rename_db`](cli.md#rename-a-database-after-its-recording).

#### Recording identity

Detection stamps the recording into `db_meta` the first time it writes:
`recording_file`, `recording_n_samples`, `recording_s_freq` and
`recording_start_time`. On every later run it compares:

- A different **number of samples** or **sampling rate** raises
  [`RecordingIdentityError`][turtlewave_hdEEG.dbwrite.RecordingIdentityError]
  before anything is written. Another recording's events never belong in this
  database.
- A different **file name** or **start time** alone only logs a warning (a
  renamed or re-exported file).
- A database with no stamp (written before 4.7) falls back to the subject-name
  check. The first 4.7 detection run stamps it. If an unstamped legacy database
  holds events from two recordings, that run stamps it with its own recording;
  check such a database before you continue.

The functions are `recording_identity`, `stored_recording_identity`,
`check_recording_identity` (read-only), `stamp_recording_identity` and
`enforce_recording_identity` (the check-then-stamp call detectors make). The
review GUI and the detection GUI only read the identity; **neither GUI ever
stamps it.**

### Reject set changed since the events were detected (4.8)

A scope keeps one reject set. When a run would add events to channels that hold
the scope under another set, it raises
[`RejectSetChangedError`][turtlewave_hdEEG.dbwrite.RejectSetChangedError] and
writes nothing. It is a `ValueError` subclass, exported at top level, with the
attributes `event_type`, `method`, `channels`, `recorded`, `requested` and
`db_path`. Re-run the listed `channels` with `replace_channels` to move them to
the new set. One accepted limit: after a forced CSV re-import leaves events with
no run link in a scope that was later fully replaced, a run under the same set
can be refused; `replace_channels` gets through. See
[Upgrade to 4.8.0](../../how-to/upgrade-to-4.8.0.md#move-a-scope-to-another-set).

### Scoring changed since the events were detected (4.7)

Each detection run records an `annotation_hash` (`scoring_hash`) of the sleep
scoring it used, in `analysed_time` and `detection_runs`. The hash covers the
epochs and the rejection events for one rater, not XML formatting, cycle
markers or detector events.

- **`assert_scoring_unchanged`** runs before a detector's first write. If any
  channel of the run already holds events of the same scope (event type,
  method, band, stages) detected under a different hash, it raises
  [`ScoringChangedError`][turtlewave_hdEEG.dbwrite.ScoringChangedError]
  and writes nothing. Adding new events beside the old ones would count both
  scorings in the density numerator. Rows from before 4.7 have no hash and are
  never compared.
- **`stale_scoring_channels`** is the read-only version: it lists the stale
  channels of a scope. The detection GUI calls it before it starts a run.
- **`replace_channels`** on the detectors names the channels to re-detect. Their
  old events are deleted and detected again under the current scoring. Other
  channels and methods are not changed.
- Review decisions are carried over to the new events. A decision moves to the
  new event of the same method and band that starts within 0.1 s of the old
  one, when exactly one such event exists. A decision with no match, or more
  than one, stays in the database but is hidden in the review GUI.
- **`SCORING_CHANGED_ADVICE`** is the closing sentence of every "scoring
  changed" message, so a script user is told to use `replace_channels`.
- `density.event_density` adds a `scoring_changed` column, set per channel.
  It is true for a channel whose events came from a run that used a different
  scoring from the one that produced the denominator, so a channel re-detected
  with `replace_channels` reads false while channels left under the old
  scoring read true. If the denominator itself mixes two scorings, every
  channel of that event type and method reads true. A warning names the
  flagged channels. Rows from before 4.7, and zero-event rows, read false
  unless the denominator mixes two scorings.

### Review sample columns (4.7)

`event_reviews` gains two columns, added to an existing database on first open.
At that moment `db_meta['review_context_since']` records the time.

- **`sample_id`** is the review sample a decision was made in. `store_event_review`
  takes `sample_id=None, blind=None`; the review GUI passes the current sample
  when you decide an event that belongs to it.
- **`blind`** is 1 when the other reviewers' decisions were hidden while you
  decided, 0 when they were visible, and NULL when not recorded.

Only decisions made in the sample count toward its precision
(`review_sampling.compute_review_precision`). A decision with no `sample_id` was
made while browsing and is void with reason `not_in_sample`. A legacy row,
meaning one reviewed before `review_context_since` or on a table without the
column, still counts. `review_precision` gains `n_nonblind`, the number of
counted decisions made with others visible. They are counted, not excluded.

### Event reviews, thresholds and population figures (4.6)

- **`ensure_event_reviews_schema` / `store_event_review` /
  `delete_event_review` / `read_event_reviews`** create and use `event_reviews`,
  one row per event and reviewer. It is separate from `events`, so a re-detection
  cannot erase it. `store_event_review` copies the event's identity from
  `events`, refuses an unknown decision or reason, and requires a comment for
  reason `other`. `delete_event_review` and the `reviewed_at` argument are what
  undo and Clear use.
- **`REVIEW_DECISIONS`, `REVIEW_REASONS`, `REVIEW_REASON_CATEGORY`,
  `review_category(decision, reason)`** are the vocabulary and the mapping to
  the RA categories TP, Ambiguous, FP-artifact and FP-other. See
  [Decide whether an event is genuine](../../how-to/decide-if-an-event-is-genuine.md#reason-codes-and-their-ra-categories).
- **`ensure_reviewed_view`** creates the `events_reviewed` and
  `v_event_density_reviewed` views: events no reviewer rejected, with review
  counts. `review_exclusion_clause` returns the SQL predicate behind
  `exclude_rejected`.
- **`rematch_orphaned_reviews`** proposes (or, with `dry_run=False`, applies) a
  new event for a review whose uuid disappeared. A change of method or band is
  reported, never applied.
- **`ensure_detection_thresholds_schema` / `store_detection_thresholds` /
  `read_detection_thresholds`** hold the thresholds each run resolved, per
  channel and segment. Read them with the event's own `run_id` and
  `at_time=start_time`.
- **`event_population_summary(db, run_id, event_type)`** returns one row per
  channel and stage with the shares and medians behind the Channels-tab
  population checks. Each share has its own count beside it, and rows without
  stored figures return an empty frame. `pooled=True` returns one row per
  channel over all stages (`stage = 'all'`), with shares, medians and quartiles
  recomputed on the pooled events. Besides `share_off_band` it returns
  `share_at_ceiling` (events within 0.05 s of the upper duration limit),
  `n_off_band`, `off_band_below_share` and `off_band_above_share` (where off-band
  peaks lie against the run band) and `off_band_mode_lo`, `off_band_mode_hi`,
  `off_band_mode_share` (the most common integer 1 Hz bin of the off-band peaks,
  NULL with fewer than 5 off-band events; the review GUI list shows it from 10). Low prominence is reported but is
  context only.
- **`export_events_to_csv`** gained `exclude_rejected` and `reviewer`, and 20 new
  columns (see [Upgrade to 4.6](../../how-to/upgrade-to-4.6.md#what-changed)).

### Stage tokens

Since 4.3, `events.stage` stores a run's canonical **joint** stage token
(`'NREM2NREM3'` for a run over N2+N3) rather than each event's own epoch —
see
[What `events.stage` means](../../how-to/direct-to-database-detection.md#what-eventsstage-means).
This vocabulary is what every reader and writer uses instead of a raw
`''.join(stage)`:

- **`join_stage_token(stages)`** — the one write-side function. Dedupes and
  sorts into canonical order (NREM1, NREM2, NREM3, REM, Wake, then anything
  else alphabetically) before joining, so a caller passing
  `['NREM3', 'NREM2']` writes the same token as one passing
  `['NREM2', 'NREM3']`. Round-trips with `split_stage_token`.
- **`split_stage_token(stage)`** / **`stage_components(stage)`** — the
  read-side decomposition. `split_stage_token` raises on an unfamiliar label;
  `stage_components` is the forgiving counterpart used by every reader (an
  unsplittable token, e.g. `'Undefined'`, is returned as a one-item list
  rather than failing the whole query).
- **`stage_tokens_covering(tokens, requested)`** — the single read-side
  primitive: which of the stored tokens fall inside a requested stage set.
  This is what keeps a reader correct against **both** a pre-4.3 per-epoch
  database (one-component tokens) and a joint one at once. A request for
  `['NREM2']` alone does **not** cover a stored `'NREM2NREM3'` row — a joint
  row cannot be attributed to one of its components, so that is a missing
  answer, not a wrong one.
- **`resolve_stage_tokens(conn, requested, where, params)`** — the
  query-building counterpart: reads `SELECT DISTINCT stage` (or another
  column) under an optional `WHERE`, then calls `stage_tokens_covering`. What
  callers put in `stage IN (...)`; an empty return means "no stored token is
  inside the requested set" and must be rendered as a matched-nothing filter,
  never as "no filter."
- **`pooled_denominator(token, denom)`** — sums `analysed_time`'s
  per-single-stage `analysed_seconds` / `artefact_seconds_excluded` across a
  token's components. All-or-nothing: `NaN`, never a partial sum, if any
  component is missing from `denom`. What
  [`density.event_density`](density.md) and `v_event_density` (below) both
  use.
- **`db_meta` / `stage_format(conn)` / `assert_stage_format_compatible(conn,
  event_type, methods, freq_lower, freq_upper, *, stage_token, channels=None,
  replace_channels=None, db_path=None, logger=None)`** — the `db_meta`
  key/value table (created by `ensure_direct_write_schema`) carries a
  `stage_format` marker: `'joint'` for a 4.3+ database, `'per_epoch'` or
  absent for one written by 4.2 and earlier. `assert_stage_format_compatible`
  is called by every direct-write detection before its first write, and
  **raises `ValueError` in two independent situations**, both because
  `event_uuid5` hashes the stage and the stage is also the last column of the
  `event_chan_time` UNIQUE constraint — so a re-detection whose rows would
  carry a different `stage` than what's stored produces both a new primary
  key and a new unique key, and `INSERT OR REPLACE` appends a duplicate set
  instead of replacing:
  1. the database is unmarked or `'per_epoch'` and already holds rows for the
     scope about to be written (a pre-4.3 database) — fixed by
     `examples/migrate_stage_to_joint.py`;
  2. the scope already holds rows under a stage token **different** from
     `stage_token` — the run's own canonical token
     (`join_stage_token(stage)`) — even on a database that is fully
     `'joint'`, since both runs are "joint," just over different stage sets.
     `stage_token` is a **required keyword-only argument** precisely so this
     check can't be silently skipped by a caller that omits it. Fixed by
     re-detecting with `replace_channels=<the affected channels>` (named in
     the error message itself), not by the migration script.
  See
  [A database refuses a re-detection that would duplicate events](../../how-to/direct-to-database-detection.md#a-database-refuses-a-re-detection-that-would-duplicate-events)
  for both error messages and the escape hatch for each.
- **`ensure_density_view(conn)`** creates the `v_event_density` SQL view
  (part of `ensure_direct_write_schema`), so R, `sqlite3` and any BI tool can
  read density without Python. See
  [density reference: `v_event_density`](density.md#v_event_density-density-in-plain-sql-for-r-and-non-python-callers).
- **`ensure_cycles_populated(conn, annotations, subject, ...)`** /
  **`tag_run_cycles(conn, subject, run_id, method)`** — called automatically
  by all three detectors so `sleep_cycles`, `stage_durations` and
  `events.cycle` populate on a normal detection run, with no separate
  `finalize_cycles_and_durations` call needed. Both pass
  `write_xml=False, plot=False` unconditionally to the cycle finalizer — a
  detection run never modifies the annotation XML. See
  [Cycles and stage durations populate automatically](../../how-to/direct-to-database-detection.md#cycles-and-stage-durations-populate-automatically).

::: turtlewave_hdEEG.dbwrite
    options:
      show_root_heading: true
      show_source: true
      heading_level: 2
