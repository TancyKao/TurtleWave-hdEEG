"""Command-line entry points shipped with the installed package.

Two console scripts:

* ``turtlewave_set_journal_mode`` (:func:`main`) converts existing databases
  to another SQLite journal mode. It exists as a console script because the
  equivalent example script (``examples/set_db_journal_mode.py``) is not part
  of the wheel, so a user who installed from PyPI has no way to reach it.
* ``turtlewave_rename_db`` (:func:`rename_main`) renames a
  ``neural_events.db`` to ``<recording>_neural_events.db``.

This module deliberately imports nothing from :mod:`frontend` and no Qt: the
repair it performs is most often needed on a headless cluster node or from a
plain terminal on a machine where the GUIs will not even start.
"""

import argparse
import glob as globmod
import os
import sqlite3
import sys

from .dbwrite import (VALID_JOURNAL_MODES, set_journal_mode, is_database_name,
                      rename_db_to_recording, DB_NAME_SUFFIX,
                      DatabaseInUseError)

__all__ = ['DB_FILENAME', 'current_mode', 'find_databases', 'main',
           'rename_main']

# The project's canonical database filename before 4.7. Directory mode matches
# this and the 4.7 name <recording>_neural_events.db and nothing else, so a
# recursive search never converts (or fails on) a file this tool does not own.
# --glob is the escape hatch for a non-standard name.
DB_FILENAME = 'neural_events.db'


def current_mode(db_path):
    """Read a database's journal mode without changing it.

    Parameters
    ----------
    db_path : str
        Path to the SQLite database file.

    Returns
    -------
    str
        Journal mode as SQLite reports it (lower-case), or ``'?'`` if it could
        not be read, so a reporting failure never aborts the conversion this
        is only annotating.
    """
    try:
        conn = sqlite3.connect(db_path, timeout=60.0)
        try:
            return str(conn.execute('PRAGMA journal_mode').fetchone()[0]).lower()
        finally:
            conn.close()
    except Exception:
        return '?'


def find_databases(target=None, pattern=None):
    """Resolve the CLI's target into a sorted list of database paths.

    Directory mode searches for this project's canonical database filename,
    :data:`DB_FILENAME` (``neural_events.db``), **not** every ``*.db`` beneath
    the tree, plus the 4.7 name ``<recording>_neural_events.db``. Converting
    the journal mode of an arbitrary ``.db`` is a
    persistent change to a file this tool does not own: a broad ``*.db`` sweep
    silently re-modes a third-party database that happens to live under the
    same study folder and reports it ``[PASS]``, and a stray non-SQLite
    ``.db`` file makes the whole batch exit non-zero even though every real
    database converted. ``--glob`` remains the escape hatch for a
    non-standard name, where the user has named the target explicitly.

    Parameters
    ----------
    target : str or None, optional
        A single database file -- any filename, since naming a file is
        explicit -- or a directory to search recursively for
        :data:`DB_FILENAME` and ``*_neural_events.db``. A directory is how the subject-tree case
        (``ROOT/<subject>/wonambi/neural_events.db``) is reached without
        having to quote a shell glob, which is awkward in PowerShell.
    pattern : str or None, optional
        Glob matching several databases, e.g.
        ``'ROOT/*/wonambi/neural_events.db'``. Expanded here rather than by the
        shell, so the caller must quote it. Not filtered by name: an explicit
        pattern is the user saying exactly which files they mean.

    Returns
    -------
    list of str
        Sorted, de-duplicated paths. A `target` naming a single file is
        returned as-is without an existence check, so a typo is reported per
        database by the caller rather than silently yielding an empty list.

    Raises
    ------
    ValueError
        If neither or both of `target` and `pattern` were given. Exactly one
        is required; accepting both would leave the precedence between them
        undefined.
    """
    if bool(target) == bool(pattern):
        raise ValueError(
            "give exactly one of a path (file or directory) or --glob PATTERN")
    if pattern:
        return sorted(set(globmod.glob(pattern, recursive=True)))
    if os.path.isdir(target):
        # Canonical filename only -- see the docstring: a '*.db' sweep would
        # re-mode databases this tool does not own and fail the batch on
        # unrelated files.
        found = globmod.glob(os.path.join(target, '**', '*' + DB_FILENAME),
                             recursive=True)
        return sorted({p for p in found if is_database_name(p)})
    return [target]


def main(argv=None):
    """Convert one or more databases to a SQLite journal mode. Console script.

    Installed as ``turtlewave_set_journal_mode``. The repair for a
    ``neural_events.db`` that fails with ``disk I/O error`` on a mapped network
    drive, an SMB/NFS share or a Dropbox/OneDrive-synced folder: those
    filesystems cannot provide the memory-mapped ``-shm`` file that WAL
    journalling needs. Journal mode is a persistent on-disk property, so a
    database created by an older TurtleWave (or with
    ``TURTLEWAVE_SQLITE_JOURNAL=WAL``) stays in WAL until it is converted once,
    here.

    Close every review GUI and any other process using the databases first.
    Leaving WAL takes an exclusive lock; while another connection holds the
    file the change is a silent no-op, which
    :func:`~turtlewave_hdEEG.dbwrite.set_journal_mode` turns into an error and
    this reports as ``[FAIL]`` rather than pretending it worked.

    Parameters
    ----------
    argv : list of str or None, optional
        Argument vector, excluding the program name. ``None`` (the default)
        reads :data:`sys.argv`. Passing a list is what makes this testable.

    Returns
    -------
    int
        Process exit status: ``0`` when every database converted, ``1`` if any
        failed or nothing matched. Suitable for ``sys.exit(main())``. A usage
        error -- an unknown flag, a bad ``--mode``, or giving both a path and
        ``--glob`` -- never reaches this return: :mod:`argparse` prints the
        usage message and exits ``2`` directly.

    Notes
    -----
    One failing database never aborts the batch: each is reported ``[PASS]``
    or ``[FAIL]`` with its before/after mode and the run continues, because a
    single locked subject should not block the other 40.

    A directory argument matches ``neural_events.db`` only, not every ``*.db``
    beneath the tree (:func:`find_databases`); use ``--glob`` for a
    non-standard filename.

    Converting is not destructive, but a WAL database can hold committed rows
    in its ``-wal`` sidecar;
    :func:`~turtlewave_hdEEG.dbwrite.set_journal_mode` checkpoints before
    converting and warns if the checkpoint was blocked. Never copy a WAL
    database without its ``-wal``/``-shm`` sidecars.

    Examples
    --------
    One database::

        turtlewave_set_journal_mode /path/to/wonambi/neural_events.db

    Every ``neural_events.db`` under a subject tree::

        turtlewave_set_journal_mode /data/participants

    An explicit pattern (quote it so the shell does not expand it)::

        turtlewave_set_journal_mode --glob "K:/study/*/wonambi/neural_events.db"

    Back to WAL, on local disk only::

        turtlewave_set_journal_mode --mode WAL ./neural_events.db
    """
    parser = argparse.ArgumentParser(
        prog='turtlewave_set_journal_mode',
        description="Set the SQLite journal mode of one or more "
                    "neural_events.db files (fixes 'disk I/O error' on "
                    "network and cloud-synced drives). Close every GUI first.")
    parser.add_argument(
        'path', nargs='?', default=None,
        help=f"A single database file (any name), or a directory to search "
             f"recursively for {DB_FILENAME} and *{DB_NAME_SUFFIX} files. Other *.db files under a "
             f"directory are ignored -- use --glob to reach them.")
    parser.add_argument(
        '--glob', dest='pattern', default=None,
        help="Glob matching several databases by an explicit pattern, e.g. "
             "'ROOT/*/wonambi/neural_events.db'. Quote it. Use this for a "
             "database whose filename is not the canonical one.")
    # Validated up front against the library's own list, so a typo fails once
    # here rather than once per database in the loop below.
    parser.add_argument(
        '--mode', default='DELETE', type=str.upper,
        choices=list(VALID_JOURNAL_MODES),
        help="Target journal mode (default: DELETE, the network-safe choice).")
    args = parser.parse_args(argv)

    try:
        paths = find_databases(args.path, args.pattern)
    except ValueError as exc:
        parser.error(str(exc))     # exits 2

    if not paths:
        where = args.pattern if args.pattern else args.path
        print(f"No databases matched: {where}")
        if not args.pattern and os.path.isdir(args.path):
            # The narrowed directory search is the likely surprise here: say so
            # rather than leave the user thinking the tree is empty.
            print(f"A directory is searched for {DB_FILENAME} and "
                  f"*{DB_NAME_SUFFIX} only. For a "
                  f"database with a different filename, name the file "
                  f"directly or use --glob \"{args.path}/**/*.db\".")
        return 1

    print(f"Setting journal_mode={args.mode} on {len(paths)} database(s)\n")

    n_pass = 0
    n_fail = 0
    for path in paths:
        try:
            if not os.path.isfile(path):
                raise FileNotFoundError(f"no such file: {path}")
            before = current_mode(path)
            after = set_journal_mode(path, mode=args.mode)
            print(f"[PASS] {path}\n       {before} -> {after}")
            n_pass += 1
        except Exception as exc:  # one bad database must not abort the batch
            print(f"[FAIL] {path}\n       {type(exc).__name__}: {exc}")
            n_fail += 1

    print("\n" + "=" * 60)
    print(f"Done. {n_pass} passed, {n_fail} failed, {len(paths)} total.")
    if n_fail:
        print("Close every GUI/process using the failed databases and retry. "
              "If the write itself fails, copy the database and its "
              "-wal/-shm sidecars to local disk, convert there, copy back.")
    return 1 if n_fail else 0


RENAME_DESCRIPTION = (
    "Rename a neural_events.db to <recording>_neural_events.db so it is named "
    "after the recording it belongs to. Moves the -journal, -wal and -shm "
    "files with it. Close every GUI first.")
RENAME_EPILOG = (
    "Close every GUI and script that has the database open first. A program "
    "that holds the database open but is idle cannot be detected when the "
    "database is in DELETE journal mode (the default), nor in TRUNCATE or "
    "PERSIST mode: the rename then goes ahead and that program's next write "
    "fails; reopen the database under its new name.")
RENAME_NOT_DB = "This file is not a SQLite database. Nothing was renamed."
RENAME_DATABASE_HELP = ("The database file to rename, e.g. "
                        "wonambi/neural_events.db.")
RENAME_RECORDING_HELP = ("The recording (.set) the database belongs to. Only "
                         "its file name is used.")
RENAME_MISSING = "No such file."
RENAME_IS_FOLDER = ("This is a folder, not a database file. Pass the database "
                    "file inside it, e.g. wonambi/neural_events.db. Nothing "
                    "was renamed.")
RENAME_LOCKED = ("The database is open in another program (a GUI or a "
                 "running detection). Close it and try again.")


def rename_main(argv=None):
    """Rename a database after its recording. Console script.

    Installed as ``turtlewave_rename_db DATABASE RECORDING``. Wraps
    :func:`~turtlewave_hdEEG.dbwrite.rename_db_to_recording`.

    Parameters
    ----------
    argv : list of str or None, optional
        Argument vector, excluding the program name. ``None`` (the default)
        reads :data:`sys.argv`.

    Returns
    -------
    int
        ``0`` when renamed or already correctly named, ``1`` on any refusal
        (missing file, a folder, not a database or an empty file, a
        recording name with no stem such as ``.set``, target exists,
        database locked, database built from another recording, file system
        refused the move). Nothing is moved on a refusal, except that a refusal from the
        file system after the database itself moved leaves the database under
        its new name (the message says what the file system reported).

    Notes
    -----
    Close every GUI and script that has the database open first: an idle
    connection to a database in DELETE (the default), TRUNCATE or PERSIST
    journal mode cannot be detected. The rename then goes ahead and that
    program's next write fails; it has to reopen the database under its new
    name.
    """
    parser = argparse.ArgumentParser(
        prog='turtlewave_rename_db', usage='%(prog)s DATABASE RECORDING',
        description=RENAME_DESCRIPTION, epilog=RENAME_EPILOG)
    parser.add_argument('database', metavar='DATABASE',
                        help=RENAME_DATABASE_HELP)
    parser.add_argument('recording', metavar='RECORDING',
                        help=RENAME_RECORDING_HELP)
    args = parser.parse_args(argv)
    rec_base = os.path.basename(args.recording.rstrip('/\\'))
    try:
        res = rename_db_to_recording(args.database, args.recording)
    except FileNotFoundError:
        reason = RENAME_MISSING
    except IsADirectoryError:
        reason = RENAME_IS_FOLDER
    except DatabaseInUseError:
        reason = RENAME_LOCKED
    except (FileExistsError, ValueError) as exc:
        reason = str(exc)
    except sqlite3.OperationalError as exc:   # e.g. unable to open
        reason = f"SQLite could not open the database: {exc}"
    except sqlite3.DatabaseError:
        reason = RENAME_NOT_DB
    except OSError as exc:      # os.rename refused (permissions, share lock)
        reason = f"The file system refused the rename: {exc}"
    else:
        if res['skipped']:
            print(f"[SKIP] {args.database}\n       Already named after "
                  f"{rec_base}.")
            return 0
        moved = ", ".join(res['moved']) or "no other files"
        print(f"[PASS] Renamed {res['old']}\n       -> {res['new']}\n"
              f"       Also moved: {moved}\n"
              f"       Reopen it in the review GUI under its new name.")
        return 0
    print(f"[FAIL] {args.database}\n       {reason}")
    return 1


if __name__ == '__main__':
    sys.exit(main())
