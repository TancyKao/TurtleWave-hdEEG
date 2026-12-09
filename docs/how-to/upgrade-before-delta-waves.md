# How to Upgrade Before Writing DeltaZC Rows

Upgrade every environment that reads a database before `DeltaZC` rows are written into it. An older TurtleWave release does not know the `so_overlap` flag or the delta-wave kind, and it gives wrong results on a database that holds `DeltaZC` rows. This matters most for shared environments, for example the Gadi cluster, where a batch job may run an older installed release against a database that you wrote from a newer one.

## What goes wrong in an older release

- **Density counts flagged waves.** An older release does not filter on `so_overlap`, so it counts waves that lie inside a slow oscillation. The density it reports for a `DeltaZC` method is higher than the density this release reports.
- **Coupling can take delta rows as the phase source.** An older release stores delta waves as `slow_wave` rows like any other, so a phase-amplitude coupling run with no `sw_method` pools them with the slow oscillations. At 35 to 47 delta waves per minute against about 1 slow oscillation per minute, they would dominate the result.
- It also has no per-kind labels, so the review GUI of an older release shows delta waves as slow waves.

## Steps

1. Check the version in each environment that will read or write the database:

    ```bash
    python -c "import turtlewave_hdEEG; print(turtlewave_hdEEG.__version__)"
    ```

2. Upgrade each environment that is older than the release that introduces `DeltaZC`, see
   [Installation](installation.md). Do this before the first `DeltaZC` run, on every machine that will open the database, including cluster environments and the machines your collaborators use.
3. Before sharing a database, check whether it already holds `DeltaZC` rows:

    ```bash
    sqlite3 wonambi/subject001_neural_events.db "SELECT method, COUNT(*) FROM events WHERE method LIKE 'DeltaZC-%' GROUP BY method;"
    ```

4. If an environment cannot be upgraded yet, keep `DeltaZC` rows out of the database it uses. Write them to a separate database by running detection with a different `db_path` (a `json_dir` beside the old one resolves to the same database, because the database is taken from the parent folder of `json_dir`).

If you must read a `DeltaZC` database with an older release, filter the rows yourself. Count only `COALESCE(so_overlap, 0) = 0` rows for density, and name the slow-oscillation method in `sw_method` for any coupling run, as in
[Run PAC Analysis](run-pac-analysis.md).
