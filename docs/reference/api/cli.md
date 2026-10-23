# Command-Line Tools Reference

The `cli` module backs two console scripts: `turtlewave_set_journal_mode`, and
(since 4.7) `turtlewave_rename_db`.

## Journal mode: `turtlewave_set_journal_mode`

The repair for a database (`neural_events.db` or `<recording>_neural_events.db`) stuck in SQLite's WAL journal mode on a mapped
network drive, an SMB/NFS share, or a Dropbox-/OneDrive-synced folder. It
exists as a console script (rather than only an `examples/` script) because
`examples/` is not part of the installed wheel, so a `pip install
turtlewave-hdEEG` user has no other way to reach it.

See [Run with the database on a network drive](../../how-to/run-with-database-on-a-network-drive.md)
for the task-oriented walkthrough, and
[Database concurrency and journalling](../../explanation/database-concurrency-and-journalling.md)
for why journal mode matters and why it is safe to leave a database's mode
alone.

## Launch command

```bash
turtlewave_set_journal_mode /path/to/wonambi/neural_events.db
```

The positional argument is either a single `.db` file (any name), or a
directory that is searched recursively for files named `neural_events.db` or
`<recording>_neural_events.db` (both names, since 4.7) — other `*.db` files
under the tree are left alone. `--glob
PATTERN` matches several databases by an explicit pattern instead (quote it
so the shell does not expand it, and use it to reach a non-standard
filename).
`--mode` selects the target journal mode and defaults to `DELETE`, the
network-safe choice; valid values are `DELETE`, `TRUNCATE`, `PERSIST`,
`MEMORY`, `WAL`, `OFF`.

```bash
# Every database (both names) under a subject tree
turtlewave_set_journal_mode /data/participants

# An explicit pattern
turtlewave_set_journal_mode --glob "K:/study/*/wonambi/neural_events.db"

# Back to WAL, on local disk only
turtlewave_set_journal_mode --mode WAL ./neural_events.db
```

Close every GUI and script using the target database(s) first. Converting
takes an exclusive lock; another open connection makes the change a
silent no-op, which `set_journal_mode` turns into an error and this CLI
reports per database as `[FAIL]` rather than pretending it worked.

Exit status is `0` when every database converted, `1` if any failed or
nothing matched, and `2` for a usage error (unknown flag, invalid `--mode`,
or giving both a path and `--glob`) — suitable for scripting in a batch
pipeline.

!!! note "The example script still works"
    `examples/set_db_journal_mode.py` (only present in a repo checkout, not
    in the installed wheel) is now a thin wrapper that calls the same
    `main()` this console script calls. If you're already used to running it
    from a checkout, there is no need to switch — both invoke identical code.

## Rename a database after its recording

`turtlewave_rename_db` renames a `neural_events.db` to
`<recording>_neural_events.db`, the name 4.7 gives new databases. It moves the
`-journal`, `-wal` and `-shm` files with it.

```bash
turtlewave_rename_db DATABASE RECORDING
```

`DATABASE` is the database file, for example `wonambi/neural_events.db`.
`RECORDING` is the recording (`.set`) it belongs to; only its file name is used.

```bash
turtlewave_rename_db /data/MCI042/wonambi/neural_events.db /data/MCI042/MCI042_BL.set
```

A successful rename prints `[PASS]` with the old and new path and the sidecar
files moved, and exits `0`. A database that already has the right name prints
`[SKIP]` and exits `0`. Every refusal prints `[FAIL]` with one reason line,
changes nothing and exits `1`:

- the database file does not exist, or is a folder, or is not a SQLite
  database;
- `RECORDING` gives no usable name (empty, or starting with a dot such as
  `.set`);
- `<recording>_neural_events.db` already exists in that folder;
- the database is locked by another program;
- the database records a different recording than `RECORDING`;
- the file system refuses the move (`The file system refused the rename: …`).

!!! warning "Close every GUI and script first"
    The tool cannot see an idle program that has the database open. If one
    does, the rename goes ahead and that program's next write fails with a
    "readonly database" error. It has to reopen the database under its new
    name. Close the detection GUI, the review GUI and any running script before
    you rename.

See [Upgrade to 4.7](../../how-to/upgrade-to-4.7.md#rename-an-existing-database).

## API

::: turtlewave_hdEEG.cli
    options:
      show_root_heading: true
      show_source: true
      heading_level: 2
