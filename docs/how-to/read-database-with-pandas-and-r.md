# How to Read the Events Database from pandas and R

Since 4.2, detection writes straight into the events database and does not
produce a CSV. Since 4.7 that file is named `<recording>_neural_events.db`; a
folder from before 4.7 keeps `neural_events.db`. The examples below use either
name. This guide shows the query patterns that replace loading a CSV
for downstream statistics, in both pandas and R.

## Where did my CSV go?

**Problem:** You upgraded to 4.2, ran detection the way you always have, and
there's no `spindle_parameters_*.csv` where you expect one.

**Solution:** As of 4.2, `write_db` defaults to `None` (AUTO), which means
"write to the database" — the JSON → CSV → import pipeline that used to
produce that CSV no longer runs unless you ask for it. You have three ways to
get tabular data back:

1. **Query the database directly** — the rest of this page. This is the
   recommended path: no intermediate file to go stale, and it's faster for
   anything beyond "give me one flat file."
2. **Export one scope to CSV on demand** —
   [`export_events_to_csv`](../reference/api/dbwrite.md), which writes the
   same column layout the legacy exporters did:
   ```python
   from turtlewave_hdEEG import export_events_to_csv, existing_db_in

   csv_path = export_events_to_csv(
       db_path=existing_db_in("wonambi"),
       event_type="spindle", method="Moelle2011",
       frequency=(11, 13), stage=["NREM2", "NREM3"],
       output_dir="wonambi/spindle_results",
   )
   ```
3. **Opt back into the legacy pipeline** for new runs — pass `write_db=False`
   (or `--legacy-json` on the driver scripts). See
   [Write Detection Results Directly to the Database](direct-to-database-detection.md#opt-out-the-legacy-json-csv-import-path).

Density CSVs are a special case: they're not just "the same numbers as a CSV
export" — see [Report density](#report-event-density) below, which uses
[`turtlewave_hdEEG.density.event_density`](../reference/api/density.md)
rather than a CSV at all.

## Prerequisites

- Events (and, if you want density, `analysed_time`) already detected into
  the events database — see [Detect Spindles](detect-spindles.md) or the other
  detector how-to pages. A database produced with `--legacy-json` /
  `write_db=False` has no `analysed_time` table; density queries against it
  will fail (see [Report event density](#report-event-density)).
- Python: `pandas` (already a dependency of `turtlewave_hdEEG`).
- R: the [`DBI`](https://dbi.r-dbi.org/) and
  [`RSQLite`](https://rsqlite.r-dbi.org/) packages
  (`install.packages(c("DBI", "RSQLite"))`).

## The tables you'll query

| Table | One row per | Key columns |
|---|---|---|
| `events` | detected event | `event_type`, `channel`, `method`, `stage`, `start_time`, `duration`, `freq_lower`/`freq_upper`, `run_id` |
| `detection_runs` | detection invocation | `run_id`, `method`, `citation`, `params_json`, `reject_types` (since 4.4; `reject_artifacts`/`reject_arousals` kept for old readers) |
| `pac_coupling` | channel × scope PAC result | `subject`, `channel`, `event_type`, `method`, `stage`, `reject_types` (since 4.8.0, part of the key), `mi_norm`, `preferred_phase_deg`, `mean_vector_length` |
| `analysed_time` | subject × stage × `reject_types` | `analysed_seconds`, `artefact_seconds_excluded` — the density denominator |
| `sleep_cycles`, `stage_durations` | cycle / stage, per subject | populated by [Finalize Sleep Cycles & Stage Durations](detect-sleep-cycles.md) |
| `processing_status` | channel × detection scope | `success`, `error_message` — what `resume=True` reads |
| `db_meta` | one row per `key` | `key='turtlewave_version'` — which release last opened the database for writing (`dbwrite.get_db_meta(conn, 'turtlewave_version')`) |

`events.method` is the canonical, unescaped method string (e.g.
`'AASM/Massimini2004'`, not `'AASM_Massimini2004'`) — see
[About naming, subject identity & provenance conventions](../explanation/naming-and-identity-conventions.md).

## Read events into a pandas DataFrame

```python
import sqlite3
import pandas as pd
from turtlewave_hdEEG import existing_db_in

# The one database in the folder: <recording>_neural_events.db, or
# neural_events.db in a folder from before 4.7. Open it read-only so a wrong
# path cannot create an empty file that later blocks detection.
db = existing_db_in("wonambi")
conn = sqlite3.connect(f"file:{db}?mode=ro", uri=True)

spindles = pd.read_sql_query(
    """
    SELECT channel, start_time, duration, stage, method,
           freq_lower, freq_upper, peak2peak_amp, rms
    FROM events
    WHERE event_type = 'spindle'
      AND method = 'Moelle2011'
      AND stage IN ('NREM2', 'NREM3')
    """,
    conn,
)
conn.close()

spindles.groupby(['channel', 'stage']).size()
```

Join in the run's provenance (parameters, reference channel, citation) when
you need to report or verify what a run actually used — add `run_id` to the
event query and join it against `detection_runs`:

```python
spindles = pd.read_sql_query(
    "SELECT run_id, channel, start_time, duration, stage, method, "
    "freq_lower, freq_upper, peak2peak_amp, rms FROM events "
    "WHERE event_type = 'spindle' AND method = 'Moelle2011'",
    conn,
)
runs = pd.read_sql_query(
    "SELECT run_id, citation, params_json, reject_types FROM detection_runs",
    conn,
)
spindles_with_provenance = spindles.merge(runs, on='run_id', how='left')
```

## Read events into R

```r
library(DBI)
library(RSQLite)

# The one database in the folder: <recording>_neural_events.db (4.7 and later)
# or neural_events.db. Read-only, so a wrong path cannot create an empty file.
db <- list.files("wonambi", pattern = "neural_events\\.db$", full.names = TRUE)
stopifnot(length(db) == 1)
con <- dbConnect(RSQLite::SQLite(), db, flags = SQLITE_RO)

spindles <- dbGetQuery(con, "
    SELECT channel, start_time, duration, stage, method,
           freq_lower, freq_upper, peak2peak_amp, rms
    FROM events
    WHERE event_type = 'spindle'
      AND method = 'Moelle2011'
      AND stage IN ('NREM2', 'NREM3')
")

aggregate(start_time ~ channel + stage, data = spindles, FUN = length)

dbDisconnect(con)
```

`dbGetQuery` returns a plain `data.frame`; pipe it into `dplyr` /
`tidyverse` as usual. Parameterise with `dbGetQuery(con, sql, params = list(...))`
rather than pasting user-supplied values into the query string.

## Report event density

Density (events per minute) needs an artefact-free denominator that isn't a
column on `events` — use
[`turtlewave_hdEEG.density.event_density`](../reference/api/density.md)
rather than computing it yourself from `events` and `stage_durations`.
`stage_durations` holds **raw hypnogram time with no artefact subtraction**;
dividing by it under-estimates density in proportion to each recording's
artefact load. `event_density` reads the correct denominator from
`analysed_time`, which detection stores automatically on the direct-write
path:

```python
from turtlewave_hdEEG import existing_db_in
from turtlewave_hdEEG.density import event_density, format_density_table

density_df = event_density(
    existing_db_in("wonambi"),
    event_type="spindle", method="Moelle2011",
    stage=["NREM2", "NREM3"],
    reject_types=["Artefact"],  # must match the detection run (4.8.0 default)
)
print(format_density_table(density_df))
```

`density_df` is a regular DataFrame (`subject`, `channel`, `stage`,
`n_events`, `analysed_minutes`, `density_per_min`, ...) — write it to CSV with
`density_df.to_csv(...)` if you need a flat file, or hand it straight to R via
`density_df.to_csv()` / `pyreadr`, or query `analysed_time` from R directly if
you'd rather compute the ratio there:

```r
counts <- dbGetQuery(con, "
    SELECT channel, stage, COUNT(*) AS n_events
    FROM events WHERE event_type = 'spindle' AND method = 'Moelle2011'
    GROUP BY channel, stage
")
denom <- dbGetQuery(con, "
    SELECT stage, analysed_seconds FROM analysed_time
    WHERE subject = 'sub-001' AND reject_types = 'Artefact'
")
merged <- merge(counts, denom, by = "stage")
merged$density_per_min <- merged$n_events / (merged$analysed_seconds / 60)
```

`reject_types` must match the set the detection run used — it's part of
`analysed_time`'s primary key `(subject, stage, reject_types)`, since a run
that kept arousal epochs analysed more seconds than one that dropped them.
The stored key is [`reject_key`](../reference/api/utils.md)'s form: the
reject types sorted and comma-joined (the 4.8.0 default is `'Artefact'`; a 4.4
to 4.7 default run is `'Arousal,Artefact,Move'`, not `'Artefact,Arousal,Move'`
or `'Artefact, Arousal, Move'`) — build it with
`reject_key(...)` rather than hand-writing the string, and never pool
`analysed_time` or `events` rows across two different keys; they cover
different amounts of analysed time and are not the same measurement.

Since 4.8.0, `event_density` with no `reject_types` uses the one stored set
and raises `ValueError` when the database holds more than one, naming the sets.
The `events` table does not carry the set; `detection_runs.reject_types` does,
through `events.run_id`. See
[Upgrade to 4.8.0](upgrade-to-4.8.0.md#read-a-database-that-holds-two-sets).

### Density without Python: `v_event_density`

If you're working entirely in R or `sqlite3` and don't want to shell out to
`event_density`, query the `v_event_density` SQL view directly — it does the
same stage-token pooling in SQL:

```r
density <- dbGetQuery(con, "
    SELECT channel, event_type, stage, n_events, analysed_minutes,
           density_per_min
    FROM v_event_density
    WHERE event_type = 'spindle' AND method = 'Moelle2011'
")
```

`v_event_density` is unchanged in 4.8.0 and pairs each scope with every stored
reject set, so a database that holds two sets returns two rows per scope. Add
`AND reject_types = 'Artefact'` (or the set you want) to the `WHERE` clause, as
you would filter `analysed_time`.

Differences from `event_density` to know about before trusting a montage
summary built from the view alone: it has **no honest zeros** (a channel that
ran and detected nothing has no row, since there's nothing in `events` to
join), **no per-identity stage scope** (it shows every
`event_type`/`method`/`stage` combination that exists in `events`, not only
the ones a particular run actually searched), and it **under-reports density
for an out-of-vocabulary stage label** (something outside NREM1/NREM2/NREM3/
REM/Wake, e.g. `'Undefined'`) even when `analysed_time` holds a matching row
— `density_per_min` comes back `NULL` there rather than the number
`event_density` would compute. See
[Reference: `v_event_density`](../reference/api/density.md#v_event_density-density-in-plain-sql-for-r-and-non-python-callers)
for the full column list and behaviour.

!!! note "`missing=` only governs an EXPLICIT `stage=`"
    Omitting `stage` resolves the scope in two steps, both logged: it first
    tries the stage set the matching run actually searched (recovered from
    `processing_status` / `detection_runs`), which includes a stage that was
    analysed and found nothing; only if the database records **no** detection
    scope at all does it fall back to the stages that happen to appear in
    `events` — a weaker fallback that a `logger.warning` names explicitly,
    since a stage searched and found nothing is invisible to it.

    `stage=None` never *raises* over a missing denominator, regardless of
    `missing=`. A stage in the implicit (recorded) scope with no stored
    `analysed_time` row for your `reject_types=`
    (commonly because `processing_status` carries a row from a run with
    a *different* reject set — it isn't keyed by it) is left out of
    the stage *scope*: no zero-event filler row is added for it, and it takes
    no part in a pooled denominator. But it is **not** dropped from the
    output wholesale — if that stage actually has events, those rows are
    still returned, with `analysed_minutes` and `density_per_min` as `NaN`
    and `denominator_source='missing'` (`format_density_table` renders them
    as `nan/min`, easy to miss if you're skimming). `missing='raise'`/`'nan'`
    only takes effect when you pass `stage=` **explicitly** — then a missing
    denominator for one of *your* requested stages raises (`'raise'`, the
    default) or returns `NaN` rows (`'nan'`) instead of being left out of
    scope. Pass `stage=` explicitly if you want a missing denominator to be
    an error rather than a `NaN` row you have to notice yourself.

!!! note "A subset request against a PARTIALLY-migrated identity warns, and returns the narrower answer"
    `stage=['NREM2']` against an `(event_type, method)` identity that holds
    **only** a wider joint token (`'NREM2NREM3'`) returns no row — those
    events can't be attributed to N2 alone. But if that identity holds
    **both** a token the request covers (a per-epoch `'NREM2'` row, or an
    earlier narrower run) **and** a non-covering one — the state a
    partially-migrated database or a scope detected twice under different
    stage sets is in — `event_density` does not refuse: it returns the
    density computed over the covered rows only, and logs a warning naming
    how many events were excluded:
    ```text
    WARNING stage=['NREM2'] does not cover stage token(s) ['NREM2NREM3'] that
    event_type=spindle, method=Moelle2011 also holds, so 5760 event(s) are
    EXCLUDED from this density and 945 are reported. ...
    ```
    Read the warning before trusting the number — a silently narrower
    denominator looks identical to a clean result unless you're watching the
    log. See
    [`event_density` and a partially-covered identity](../reference/api/density.md#event_density-and-a-partially-covered-identity)
    for the full rule.

## Read PAC results

```python
pac = pd.read_sql_query(
    "SELECT channel, stage, mi_norm, preferred_phase_deg, mean_vector_length, "
    "rayleigh_p, n_events FROM pac_coupling "
    "WHERE subject = ? AND method = ? AND reject_types = ?",
    conn, params=["sub-001", "Staresina2015_paired_Moelle2011", "Artefact"],
)
```

```r
pac <- dbGetQuery(con, "
    SELECT channel, stage, mi_norm, preferred_phase_deg, mean_vector_length,
           rayleigh_p, n_events
    FROM pac_coupling
    WHERE subject = ? AND method = ? AND reject_types = ?
", params = list("sub-001", "Staresina2015_paired_Moelle2011", "Artefact"))
```

Filter on `reject_types`. Since 4.8.0 it is part of the primary key, so a re-run
under another set adds rows beside the old ones, and a query without the filter
returns both. Rows written before 4.8.0 carry `'<not recorded>'`, because the
set they were computed under was never stored. List what the table holds with
`SELECT reject_types, COUNT(*) FROM pac_coupling GROUP BY reject_types`.

`pac_coupling` holds two coupling-strength columns and they are not
interchangeable. `mi_raw` is the unnormalised modulation index (Tort 2010 under
the default `idpac=(2, 3, 4)`): a Kullback–Leibler divergence of the
phase-binned amplitude from uniform, so it is non-negative and bounded by 1.
`mi_norm` is that same estimate scored against the surrogate distribution — a
z-score under the default settings, so it is signed and can be negative when
coupling sits at or below chance. Use `mi_norm` to compare channels or
subjects, and note that rows written before 4.4 carry a z-score in `mi_raw`
too.

`pac_coupling` does not store the per-event modulogram matrix — that's in the
sibling `*_mean_amps.npy` file next to wherever PAC's `out_dir` pointed
(always written, regardless of `write_csv`); read it with `numpy.load` in
Python, or `reticulate`/`RcppCNPy` from R if you need it there.

## A note on concurrent access

The events database is a single SQLite file. Reading it from pandas or R while
a detection run or the review GUI holds a write connection can block for the
duration of a busy-timeout, or fail outright on some network filesystems. See
[Database concurrency and journalling](../explanation/database-concurrency-and-journalling.md)
and [Run with the database on a network drive](run-with-database-on-a-network-drive.md)
if you're reading from a shared or mapped-drive copy. Reading is always safe
once no detection job is actively writing.

## Next steps

- [Reference: density module](../reference/api/density.md)
- [Reference: dbwrite module](../reference/api/dbwrite.md)
- [Write Detection Results Directly to the Database](direct-to-database-detection.md) —
  what `events.stage` means since 4.3, and the pre-4.3 refusal on a
  duplicating re-detection.
- [Review EEG Events](review-eeg-events.md)
