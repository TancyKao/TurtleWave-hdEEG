#!/usr/bin/env python3
"""Database naming and recording identity (4.7).

Asserted here:

* ``resolve_db_target`` picks, in a folder: an existing ``neural_events.db``;
  an existing ``<stem>_neural_events.db``; a new ``<stem>_neural_events.db``
  when a recording is given; else ``neural_events.db``. Other recordings'
  ``*_neural_events.db`` in the folder are left alone and this recording
  gets its own (several recordings flat in one folder, one database each);
  a folder holding both names for this recording raises
  ``DatabaseFolderConflict``.
* ``rename_db_to_recording`` / ``turtlewave_rename_db`` move the database and
  its ``-journal``/``-wal``/``-shm`` files, and refuse (moving nothing) when
  the file is missing or a folder or empty, the recording name has no stem
  (``.set``), the target exists, the database is locked, or its stored
  identity names another recording.
* ``cli.find_databases`` finds both names and nothing else.
* ``recording_identity`` / ``check_recording_identity`` /
  ``stamp_recording_identity`` / ``enforce_recording_identity``: stamp once,
  never overwrite, n_samples or s_freq mismatch is fatal, a different file
  name or start time only warns, EEGLAB's 2000-01-01 placeholder start is
  not compared, an MNE-Raw-shaped object works, the check is read-only.
* End to end on synthetic ``.set`` files: detection creates
  ``<stem>_neural_events.db``, a second run reuses it, a second recording
  into the same folder gets its own database, three recordings in one folder
  give three databases and a second run of each reuses its own, a recording
  of another length is refused by the identity check, a renamed copy of the
  same recording is accepted.

Run standalone: ``python tests/test_db_naming.py``. Exits non-zero if any
test fails.
"""

import contextlib
import datetime
import gc
import io
import logging
import os
import shutil
import sqlite3
import sys
import tempfile
import traceback

for _stream in (sys.stdout, sys.stderr):
    if hasattr(_stream, 'reconfigure'):
        _stream.reconfigure(errors='replace')

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
sys.path.insert(0, HERE)

import eeglab_fixture as fx  # noqa: E402
from turtlewave_hdEEG import dbwrite, cli  # noqa: E402
from turtlewave_hdEEG.dbwrite import (  # noqa: E402
    resolve_db_target, db_name_for, DatabaseFolderConflict,
    RecordingIdentityError, rename_db_to_recording, recording_identity,
    check_recording_identity, stamp_recording_identity,
    stored_recording_identity, enforce_recording_identity, existing_db_in)

FS = 128.0
LABELS = ['Fz', 'Cz', 'Pz']


class Workdir:
    """Temporary directory removed on exit."""

    def __enter__(self):
        self.path = tempfile.mkdtemp(prefix='tw_naming_')
        return self.path

    def __exit__(self, *exc):
        gc.collect()
        shutil.rmtree(self.path, ignore_errors=True)


def _touch_db(path):
    conn = sqlite3.connect(path)
    conn.execute("CREATE TABLE IF NOT EXISTS t (x)")
    conn.commit()
    conn.close()
    return path


class _Rec:
    """Minimal Dataset-shaped recording."""

    def __init__(self, filename, n=1000, s_freq=100.0, start=None):
        self.filename = filename
        self.header = {'n_samples': n, 's_freq': s_freq,
                       'start_time': start or datetime.datetime(2026, 1, 2, 22)}


class _Records(logging.Handler):
    def __init__(self):
        super().__init__(level=logging.DEBUG)
        self.messages = []

    def emit(self, record):
        self.messages.append((record.levelno, record.getMessage()))


# --------------------------------------------------------------- resolver

def test_resolver_order():
    print("\n1. Resolver order and one-database-per-recording:")
    with Workdir() as tmp:
        rec = os.path.join(tmp, 'MCI042_BL.set')
        assert db_name_for(rec) == 'MCI042_BL_neural_events.db'
        assert db_name_for(_Rec(rec)) == 'MCI042_BL_neural_events.db'

        # empty folder: new stem name with a recording, legacy name without
        w = os.path.join(tmp, 'a', 'wonambi')
        out = os.path.join(w, 'spindle_results')
        os.makedirs(out)
        got = resolve_db_target(output_dir=out, recording=rec)
        assert got == os.path.join(w, 'MCI042_BL_neural_events.db'), got
        assert resolve_db_target(output_dir=out) == os.path.join(
            w, 'neural_events.db')
        assert resolve_db_target(db_path=w, recording=rec) == got
        print("   [ok] empty folder -> <stem>_neural_events.db with a "
              "recording, neural_events.db without")

        # existing legacy database is kept
        legacy = _touch_db(os.path.join(w, 'neural_events.db'))
        assert resolve_db_target(output_dir=out, recording=rec) == legacy
        assert resolve_db_target(db_path=w, recording=rec) == legacy
        print("   [ok] an existing neural_events.db is kept")

        # both names present: refuse to guess
        _touch_db(got)
        try:
            resolve_db_target(output_dir=out, recording=rec)
            raise AssertionError("both names must raise")
        except DatabaseFolderConflict as e:
            assert e.reason == 'both_names', e.reason
            assert e.existing == ['MCI042_BL_neural_events.db',
                                  'neural_events.db'], e.existing
        os.remove(legacy)
        assert resolve_db_target(output_dir=out, recording=rec) == got
        print("   [ok] existing <stem>_neural_events.db reused; legacy + stem "
              "together raise")

        # another recording's database only: this recording gets its own,
        # beside it
        other = resolve_db_target(output_dir=out, recording='/x/OTHER.set')
        assert other == os.path.join(w, 'OTHER_neural_events.db'), other
        assert resolve_db_target(db_path=w, recording='/x/OTHER.set') == other
        print("   [ok] folder with another recording's database -> this "
              "recording's own <stem>_neural_events.db beside it")

        # an explicit file path is used as given
        explicit = os.path.join(tmp, 'b', 'mine.db')
        assert resolve_db_target(db_path=explicit, recording=rec) == explicit

        # existing_db_in
        assert existing_db_in(w) == got
        assert existing_db_in(os.path.join(tmp, 'nope')) is None
        _touch_db(os.path.join(w, 'X_neural_events.db'))
        try:
            existing_db_in(w)
            raise AssertionError("two databases must raise")
        except ValueError:
            pass
        print("   [ok] explicit file kept; existing_db_in finds one, refuses "
              "several")

        # A database INSIDE the output directory that this run could mean
        # (legacy name, or this recording's) is refused; nothing is created
        # in the parent. Another recording's database inside it is not.
        w2 = os.path.join(tmp, 'c', 'wonambi')
        out2 = os.path.join(w2, 'sw_results')
        os.makedirs(out2)
        p = _touch_db(os.path.join(out2, 'OTHER_neural_events.db'))
        assert resolve_db_target(output_dir=out2, recording=rec) == \
            os.path.join(w2, 'MCI042_BL_neural_events.db')
        os.remove(p)
        for inside in ('neural_events.db', 'MCI042_BL_neural_events.db'):
            p = _touch_db(os.path.join(out2, inside))
            try:
                resolve_db_target(output_dir=out2, recording=rec)
                raise AssertionError(f"{inside} inside out_dir must raise")
            except DatabaseFolderConflict:
                raise AssertionError("expected the inside-output ValueError")
            except ValueError as e:
                assert inside in str(e) and 'parent' in str(e), str(e)
            os.remove(p)
        assert os.listdir(w2) == ['sw_results'], os.listdir(w2)
        print("   [ok] conflict .reason both_names, both names listed; the "
              "legacy or this recording's database inside the output "
              "directory is refused, another recording's is not")

        # Flat folder of recordings (routine EEG layout): output_dir is the
        # data folder itself, which holds other recordings' databases.
        flat = os.path.join(tmp, 'flat')
        os.makedirs(flat)
        for k in ('A', 'B'):
            _touch_db(os.path.join(flat, k + '_neural_events.db'))
        got = resolve_db_target(db_path=flat,
                                recording=os.path.join(flat, 'C.set'))
        assert got == os.path.join(flat, 'C_neural_events.db'), got
        got = resolve_db_target(output_dir=flat,
                                recording=os.path.join(flat, 'C.set'))
        assert got == os.path.join(tmp, 'C_neural_events.db'), got
        print("   [ok] flat folder with A/B databases: C gets its own, as "
              "db_path folder and as output_dir")


def test_find_databases_both_names():
    print("\n2. cli.find_databases matches both names only:")
    with Workdir() as tmp:
        for rel in ('s1/wonambi/neural_events.db',
                    's2/wonambi/S2_neural_events.db',
                    's3/wonambi/other.db',
                    's4/wonambi/_neural_events.dbx',
                    's5/wonambi/my_neural_events.db.bak'):
            p = os.path.join(tmp, rel)
            os.makedirs(os.path.dirname(p), exist_ok=True)
            open(p, 'w').close()
        found = [os.path.relpath(p, tmp) for p in cli.find_databases(tmp)]
        assert found == ['s1/wonambi/neural_events.db'.replace('/', os.sep),
                         's2/wonambi/S2_neural_events.db'.replace('/', os.sep)
                         ], found
    print(f"   [ok] {found}")


def test_rename():
    print("\n3. rename_db_to_recording and turtlewave_rename_db:")
    with Workdir() as tmp:
        # Left-over sidecars (here: junk, as a Dropbox restore can leave)
        # are consolidated by SQLite when the database is opened and closed.
        db = _touch_db(os.path.join(tmp, 'neural_events.db'))
        for suf in ('-journal', '-wal'):
            with open(db + suf, 'wb') as f:
                f.write(b'x')
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            rc = cli.rename_main([db, '/data/sub-01/S01.set'])
        new = os.path.join(tmp, 'S01_neural_events.db')
        assert rc == 0, out.getvalue()
        assert '[PASS] Renamed' in out.getvalue() and \
            'Reopen it in the review GUI under its new name.' in \
            out.getvalue(), out.getvalue()
        assert os.path.isfile(new)
        assert not any(os.path.exists(db + s)
                       for s in ('', '-journal', '-wal', '-shm'))
        assert not any(os.path.exists(new + s)
                       for s in ('-journal', '-wal', '-shm'))
        print("   [ok] renamed; stray -journal/-wal left nothing behind; "
              "exit 0, [PASS]")

        def refused(argv, reason, code=1):
            before = sorted(os.listdir(tmp))
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                rc = cli.rename_main(argv)
            assert rc == code, (rc, buf.getvalue())
            assert reason in buf.getvalue(), buf.getvalue()
            assert sorted(os.listdir(tmp)) == before
            return buf.getvalue()

        refused([new, '/data/S01.set'], 'Already named after S01.set.', 0)
        refused([os.path.join(tmp, 'missing.db'), 'S01.set'],
                '       No such file.')
        os.makedirs(os.path.join(tmp, 'afolder'))
        refused([os.path.join(tmp, 'afolder'), 'S01.set'],
                'This is a folder, not a database file.')
        os.rmdir(os.path.join(tmp, 'afolder'))
        open(os.path.join(tmp, 'empty.db'), 'w').close()
        refused([os.path.join(tmp, 'empty.db'), 'E.set'],
                'This file is not a SQLite database. Nothing was renamed.')
        os.remove(os.path.join(tmp, 'empty.db'))
        _touch_db(os.path.join(tmp, 'neural_events.db'))
        for bad in ('.set', '/data/.set', '', '/'):
            out = refused([os.path.join(tmp, 'neural_events.db'), bad],
                          'no usable file name')
        assert not os.path.exists(os.path.join(tmp, '.set_neural_events.db'))
        refused([os.path.join(tmp, 'neural_events.db'), 'S01.set'],
                'S01_neural_events.db already exists in this folder. '
                'Nothing was renamed.')
        # stored identity of another recording
        conn = sqlite3.connect(os.path.join(tmp, 'neural_events.db'))
        stamp_recording_identity(conn, _Rec('/x/S02.set'))
        conn.close()
        refused([os.path.join(tmp, 'neural_events.db'), 'S03.set'],
                'This database was built from S02.set, not S03.set. '
                'Nothing was renamed.')
        # locked by another connection: a writer (DELETE mode), and an idle
        # WAL reader that BEGIN EXCLUSIVE cannot see
        locked = ('The database is open in another program (a GUI or a '
                  'running detection). Close it and try again.')
        holder = sqlite3.connect(os.path.join(tmp, 'neural_events.db'))
        holder.execute('BEGIN IMMEDIATE')
        try:
            refused([os.path.join(tmp, 'neural_events.db'), 'S02.set'], locked)
        finally:
            holder.rollback()
            holder.close()
        wal = _touch_db(os.path.join(tmp, 'wal.db'))
        holder = sqlite3.connect(wal)
        holder.execute('PRAGMA journal_mode=WAL')
        holder.execute('INSERT INTO t VALUES (1)')
        holder.commit()
        try:
            refused([wal, 'W.set'], locked)
        finally:
            holder.close()
        os.remove(wal)
        # not a database
        junk = os.path.join(tmp, 'junk.db')
        with open(junk, 'wb') as f:
            f.write(b'this is not sqlite' * 100)
        refused([junk, 'J.set'], 'This file is not a SQLite database. '
                'Nothing was renamed.')
        os.remove(junk)
        # the file system refuses the move: [FAIL], no traceback
        real_rename = os.rename

        def _deny(*a, **k):
            raise PermissionError(13, 'Permission denied (share lock)')
        os.rename = _deny
        try:
            refused([os.path.join(tmp, 'neural_events.db'), 'S02.set'],
                    'The file system refused the rename: ')
        finally:
            os.rename = real_rename
        # SQLite cannot open the file (not "not a database"): [FAIL] naming
        # SQLite's own reason, no traceback.
        real_connect = dbwrite.sqlite3.connect

        def _cannot_open(*a, **k):
            raise sqlite3.OperationalError('unable to open database file')
        dbwrite.sqlite3.connect = _cannot_open
        try:
            out = refused([os.path.join(tmp, 'neural_events.db'), 'S02.set'],
                          'SQLite could not open the database: unable to '
                          'open database file')
            assert 'not a SQLite database' not in out, out
        finally:
            dbwrite.sqlite3.connect = real_connect
        # --help states the limit plainly.
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            try:
                cli.rename_main(['--help'])
            except SystemExit:
                pass
        helptext = ' '.join(buf.getvalue().split())
        assert ('Close every GUI and script that has the database open first'
                in helptext and 'cannot be detected' in helptext
                and 'DELETE journal mode' in helptext), helptext
        # A trailing separator (an .mff folder) is stripped before the stem.
        d_mff = os.path.join(tmp, 'mff')
        os.makedirs(d_mff)
        for rec_arg, want in (('/data/S05.mff/', 'S05_neural_events.db'),
                              ('sub' + os.sep, 'sub_neural_events.db')):
            db_m = _touch_db(os.path.join(d_mff, 'neural_events.db'))
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                rc = cli.rename_main([db_m, rec_arg])
            assert rc == 0 and os.path.isfile(os.path.join(d_mff, want)), \
                (rec_arg, buf.getvalue(), os.listdir(d_mff))
        assert not any(f.startswith('.') for f in os.listdir(d_mff))
        shutil.rmtree(d_mff)
        res = rename_db_to_recording(os.path.join(tmp, 'neural_events.db'),
                                     '/y/S02.set')
        assert res['moved'] == [] and os.path.isfile(
            os.path.join(tmp, 'S02_neural_events.db'))
        print("   [ok] SKIP when already named; refusals (missing, folder, "
              "empty file, '.set' recording, not a database, target exists, "
              "other recording, locked, cannot open, file system refusal) "
              "move nothing, exit 1; matching identity renames; a trailing-slash "
              "recording (S05.mff/, sub/) renames to its stem")

        # TRUNCATE and PERSIST keep -journal between transactions: renamed,
        # with the journal moved.
        for mode in ('TRUNCATE', 'PERSIST'):
            d = os.path.join(tmp, mode)
            os.makedirs(d)
            db = os.path.join(d, 'neural_events.db')
            c = sqlite3.connect(db)
            c.execute(f'PRAGMA journal_mode={mode}')
            c.execute('CREATE TABLE t (x)')
            c.execute('INSERT INTO t VALUES (1)')
            c.commit()
            c.close()
            assert os.path.exists(db + '-journal'), (mode, os.listdir(d))
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                rc = cli.rename_main([db, 'M.set'])
            assert rc == 0, buf.getvalue()
            assert 'Also moved: M_neural_events.db-journal' in buf.getvalue()
            assert sorted(os.listdir(d)) == ['M_neural_events.db',
                                             'M_neural_events.db-journal']
            c = sqlite3.connect(os.path.join(d, 'M_neural_events.db'))
            assert c.execute('SELECT x FROM t').fetchone() == (1,)
            c.close()
        print("   [ok] TRUNCATE and PERSIST databases renamed with their "
              "-journal moved; data intact")

    with open(os.path.join(ROOT, 'pyproject.toml'), encoding='utf-8') as f:
        assert ('turtlewave_rename_db = "turtlewave_hdEEG.cli:rename_main"'
                in f.read())
    print("   [ok] turtlewave_rename_db registered in pyproject.toml")


# --------------------------------------------------------------- identity

def test_identity_functions():
    print("\n4. Recording identity: stamp, check, enforce:")
    with Workdir() as tmp:
        db = os.path.join(tmp, 'x.db')
        conn = sqlite3.connect(db)
        a = _Rec('/d/A.set', n=1000, s_freq=100.0)
        assert stored_recording_identity(conn) is None
        assert check_recording_identity(conn, a) == []
        assert not dbwrite._table_columns(conn, 'db_meta'), \
            "a check must not create db_meta"
        written = stamp_recording_identity(conn, a)
        assert set(written) == set(dbwrite.RECORDING_IDENTITY_KEYS), written
        assert stamp_recording_identity(conn, _Rec('/d/Z.set')) == []
        ident = stored_recording_identity(conn)
        assert ident == {'recording_file': 'A.set', 'recording_n_samples': 1000,
                         'recording_s_freq': 100.0,
                         'recording_start_time': '2026-01-02T22:00:00'}, ident
        assert check_recording_identity(conn, a) == []
        print("   [ok] stamped once, never overwritten; check is read-only "
              "and empty on a match")

        m = check_recording_identity(conn, _Rec('/d/A.set', n=1001))
        assert m == [{'key': 'recording_n_samples', 'stored': 1000,
                      'current': 1001, 'fatal': True}], m
        m = check_recording_identity(conn, _Rec('/d/A.set', s_freq=250.0))
        assert [x['key'] for x in m] == ['recording_s_freq'] and m[0]['fatal']
        m = check_recording_identity(
            conn, _Rec('/e/A_renamed.set',
                       start=datetime.datetime(2026, 1, 3, 22)))
        assert {x['key'] for x in m} == {'recording_file',
                                         'recording_start_time'}
        assert not any(x['fatal'] for x in m)
        # EEGLAB placeholder start time is not compared
        from wonambi.ioeeg.utils import DEFAULT_DATETIME
        m = check_recording_identity(
            conn, _Rec('/d/A.set', start=DEFAULT_DATETIME))
        assert m == [], m
        assert recording_identity(_Rec('/d/A.set', start=DEFAULT_DATETIME))[
            'recording_start_time'] is None
        # a plain dict and an MNE-Raw-shaped object
        assert check_recording_identity(conn, {'recording_n_samples': '1000',
                                               'recording_s_freq': 100}) == []

        class _Raw:
            filenames = ('/d/A.set',)
            n_times = 999
            info = {'sfreq': 100.0, 'meas_date': None}
        m = check_recording_identity(conn, _Raw())
        assert [x['key'] for x in m] == ['recording_n_samples'], m
        print("   [ok] n_samples/s_freq fatal; file/start non-fatal; "
              "placeholder start skipped; dict and MNE Raw accepted")

        log = logging.getLogger('tw_test_identity')
        h = _Records()
        log.addHandler(h)
        try:
            try:
                enforce_recording_identity(conn, _Rec('/d/A.set', n=5),
                                           db_path=db, logger=log)
                raise AssertionError("fatal mismatch must raise")
            except RecordingIdentityError as e:
                assert e.mismatches[0]['key'] == 'recording_n_samples'
                assert 'A.set' in str(e)
            enforce_recording_identity(conn, _Rec('/d/B.set'), db_path=db,
                                       logger=log)
            assert any(lv == logging.WARNING and 'treated as the same' in msg
                       for lv, msg in h.messages), h.messages
            assert stored_recording_identity(conn)['recording_file'] == 'A.set'
        finally:
            log.removeHandler(h)
        conn.close()
    print("   [ok] enforce raises RecordingIdentityError on length, warns on "
          "a renamed file and keeps the stored identity")


# ------------------------------------------------------------ end to end

def _write_recording(folder, stem, n_epochs, seed=0):
    from turtlewave_hdEEG.annotation import CustomAnnotations, XLAnnotations
    from turtlewave_hdEEG.dataset import LargeDataset
    n = int(30 * n_epochs * FS)
    t = np.arange(n) / FS
    rng = np.random.default_rng(seed)
    base = 60.0 * np.sin(2 * np.pi * 0.8 * t) + 5.0 * rng.standard_normal(n)
    for i in range(n_epochs):
        t0 = i * 30.0 + 12.0
        burst = (t >= t0) & (t < t0 + 1.0)
        base[burst] += 30.0 * np.sin(2 * np.pi * 13.5 * (t[burst] - t0))
    data = np.vstack([base + 0.5 * k * rng.standard_normal(n)
                      for k in range(len(LABELS))]).astype(np.float32)
    path = os.path.join(folder, stem + '.set')
    fx.write_set(path, 'root', True, n_samples=n, srate=FS, labels=LABELS,
                 types=['EEG'] * len(LABELS), ref='average', n_good=3,
                 stages=['2'] * n_epochs, data=data)
    dataset = LargeDataset(path)
    xml = os.path.join(folder, 'wonambi', stem + '.xml')
    os.makedirs(os.path.dirname(xml), exist_ok=True)
    xl = XLAnnotations(dataset, xml, rater_name='tester')
    assert xl.process_all() is True, "header staging was not imported"
    return dataset, CustomAnnotations(xml)


def _detect(dataset, annot, out_dir, db_path=None, log=None):
    from turtlewave_hdEEG import ParalEvents
    proc = ParalEvents(dataset, annot, log_level=logging.WARNING)
    if log is not None:
        proc.logger.addHandler(log)
    try:
        return proc.detect_spindles(
            method='Moelle2011', frequency=(11, 16), chan=LABELS,
            stage=['NREM2'], json_dir=out_dir, db_path=db_path,
            subject='sub-T', cat=(1, 1, 1, 0))
    finally:
        if log is not None:
            proc.logger.removeHandler(log)


def test_end_to_end_set():
    print("\n5. End to end on synthetic .set recordings:")
    with Workdir() as tmp:
        print(f"   scratch tree: {tmp}")
        rec = os.path.join(tmp, 'sub-T')
        os.makedirs(rec)
        ds_a, an_a = _write_recording(rec, 'RecA', 4)
        out = os.path.join(rec, 'wonambi', 'spindle_results')

        _detect(ds_a, an_a, out)
        db_a = os.path.join(rec, 'wonambi', 'RecA_neural_events.db')
        dbs = sorted(f for f in os.listdir(os.path.join(rec, 'wonambi'))
                     if f.endswith('.db'))
        assert dbs == ['RecA_neural_events.db'], dbs
        conn = sqlite3.connect(db_a)
        ident = stored_recording_identity(conn)
        n_ev = conn.execute("SELECT COUNT(*) FROM events").fetchone()[0]
        conn.close()
        assert ident['recording_file'] == 'RecA.set' and \
            ident['recording_n_samples'] == int(30 * 4 * FS) and \
            ident['recording_s_freq'] == FS, ident
        assert n_ev > 0
        print(f"   [ok] first run created RecA_neural_events.db ({n_ev} "
              f"events) and stamped {ident}")

        _detect(ds_a, an_a, out)
        dbs = sorted(f for f in os.listdir(os.path.join(rec, 'wonambi'))
                     if f.endswith('.db'))
        conn = sqlite3.connect(db_a)
        n_runs = conn.execute("SELECT COUNT(*) FROM detection_runs"
                              ).fetchone()[0]
        n_ev2 = conn.execute("SELECT COUNT(*) FROM events").fetchone()[0]
        conn.close()
        assert dbs == ['RecA_neural_events.db'] and n_runs == 2 \
            and n_ev2 == n_ev, (dbs, n_runs, n_ev2)
        print("   [ok] second run reused it (2 runs, same events, no new "
              "file)")

        ds_b, an_b = _write_recording(rec, 'RecB', 5, seed=1)
        out_b = os.path.join(rec, 'wonambi', 'spindle_results_B')
        _detect(ds_b, an_b, out_b)
        db_b = os.path.join(rec, 'wonambi', 'RecB_neural_events.db')
        conn = sqlite3.connect(db_b)
        assert stored_recording_identity(conn)['recording_file'] == 'RecB.set'
        conn.close()
        conn = sqlite3.connect(db_a)
        assert conn.execute("SELECT COUNT(*) FROM detection_runs"
                            ).fetchone()[0] == 2
        conn.close()
        print("   [ok] RecB into the same folder got its own "
              "RecB_neural_events.db; RecA's untouched")

        try:
            _detect(ds_b, an_b, out, db_path=db_a)
            raise AssertionError("another length must be refused")
        except RecordingIdentityError as e:
            fatal = [m['key'] for m in e.mismatches if m['fatal']]
            assert fatal == ['recording_n_samples'], e.mismatches
        conn = sqlite3.connect(db_a)
        n_runs = conn.execute("SELECT COUNT(*) FROM detection_runs"
                              ).fetchone()[0]
        conn.close()
        assert n_runs == 2, n_runs
        print("   [ok] RecB forced into RecA's database refused by the "
              "identity check before any write")

        # a renamed copy of RecA (same .fdt) is the same recording
        shutil.copy(os.path.join(rec, 'RecA.set'),
                    os.path.join(rec, 'RecA_renamed.set'))
        from turtlewave_hdEEG.dataset import LargeDataset
        ds_r = LargeDataset(os.path.join(rec, 'RecA_renamed.set'))
        h = _Records()
        _detect(ds_r, an_a, out, db_path=db_a, log=h)
        assert any(lv == logging.WARNING and 'treated as the same' in msg
                   for lv, msg in h.messages), h.messages
        print("   [ok] renamed copy of RecA accepted with a warning")


def test_three_recordings_one_folder():
    print("\n6. Three recordings flat in one folder, one shared output dir:")
    with Workdir() as tmp:
        flat = os.path.join(tmp, 'condition-a')
        os.makedirs(flat)
        out = os.path.join(flat, 'wonambi', 'spindle_results')
        recs = {}
        for k, (stem, n_ep) in enumerate((('S01', 4), ('S02', 5),
                                          ('S03', 6))):
            recs[stem] = _write_recording(flat, stem, n_ep, seed=k) + (n_ep,)
        wdir = os.path.join(flat, 'wonambi')

        def snapshot():
            snap = {}
            for stem in recs:
                db = os.path.join(wdir, stem + '_neural_events.db')
                conn = sqlite3.connect(db)
                ident = stored_recording_identity(conn)
                snap[stem] = (
                    ident['recording_file'], ident['recording_n_samples'],
                    conn.execute("SELECT COUNT(*) FROM detection_runs"
                                 ).fetchone()[0],
                    conn.execute("SELECT COUNT(*) FROM events").fetchone()[0])
                conn.close()
            return snap

        for stem, (ds, an, _) in recs.items():
            _detect(ds, an, out)
        dbs = sorted(f for f in os.listdir(wdir) if f.endswith('.db'))
        assert dbs == ['S01_neural_events.db', 'S02_neural_events.db',
                       'S03_neural_events.db'], dbs
        first = snapshot()
        for stem, (_, _, n_ep) in recs.items():
            f, n, runs, n_ev = first[stem]
            assert f == stem + '.set' and n == int(30 * n_ep * FS) \
                and runs == 1 and n_ev > 0, (stem, first[stem])
        print(f"   [ok] three runs -> three databases, each stamped with its "
              f"own recording: {first}")

        for stem, (ds, an, _) in recs.items():
            _detect(ds, an, out)
        second = snapshot()
        assert sorted(f for f in os.listdir(wdir) if f.endswith('.db')) \
            == dbs
        for stem in recs:
            assert second[stem][:2] == first[stem][:2] \
                and second[stem][2] == 2 \
                and second[stem][3] == first[stem][3], (first, second)
        print("   [ok] a second run of each reused its own database (2 runs, "
              "same events, no new file)")


def test_legacy_db_of_another_recording_is_skipped():
    print("\n7. Legacy neural_events.db stamped with another recording:")
    with Workdir() as tmp:
        w = os.path.join(tmp, 'wonambi')
        out = os.path.join(w, 'spindle_results')
        os.makedirs(out)
        rec_a, rec_c = os.path.join(tmp, 'A.set'), os.path.join(tmp, 'C.set')
        legacy = _touch_db(os.path.join(w, 'neural_events.db'))
        # unstamped legacy: still used
        assert resolve_db_target(output_dir=out, recording=rec_c) == legacy
        conn = sqlite3.connect(legacy)
        stamp_recording_identity(conn, _Rec(rec_a))
        conn.close()
        # stamped A, A.set gone: C is taken to be A renamed -> legacy used
        # (the identity check decides on write)
        assert resolve_db_target(output_dir=out, recording=rec_c) == legacy
        # A.set beside C.set: legacy is A's, C gets its own
        for r in (rec_a, rec_c):
            open(r, 'w').close()
        assert resolve_db_target(output_dir=out, recording=rec_a) == legacy
        own_c = resolve_db_target(output_dir=out, recording=rec_c)
        assert own_c == os.path.join(w, 'C_neural_events.db'), own_c
        assert resolve_db_target(db_path=w, recording=rec_c) == own_c
        # A bare name means the current directory: run from the data folder.
        cwd = os.getcwd()
        os.chdir(tmp)
        try:
            assert resolve_db_target(db_path=w, recording='C.set') == own_c
        finally:
            os.chdir(cwd)
        # An .mff folder (trailing separator) looks in its parent folder.
        mff = os.path.join(tmp, 'D.mff')
        os.makedirs(mff)
        assert resolve_db_target(db_path=w, recording=mff + os.sep) == \
            os.path.join(w, 'D_neural_events.db')
        # C's own database existing beside A's legacy one is not both_names
        _touch_db(own_c)
        assert resolve_db_target(output_dir=out, recording=rec_c) == own_c
        # A's own named database beside A's legacy one still is
        _touch_db(os.path.join(w, 'A_neural_events.db'))
        try:
            resolve_db_target(output_dir=out, recording=rec_a)
            raise AssertionError("both names for A must raise")
        except DatabaseFolderConflict as e:
            assert e.reason == 'both_names', e.reason
        # the probe is read-only: no journal or identity written
        conn = sqlite3.connect(legacy)
        assert stored_recording_identity(conn)['recording_file'] == 'A.set'
        conn.close()
    print("   [ok] unstamped legacy used; legacy stamped A: used for C when "
          "A.set is gone (a rename), skipped for C when A.set sits beside it "
          "(C_neural_events.db), also for a bare 'C.set' run from that "
          "folder and a 'D.mff/' folder; used for A; A's two names still "
          "raise")


def test_scoring_changed_refuses_until_replaced():
    print("\n8. Scoring changed: detection refuses, replace_channels fixes:")
    from wonambi.attr import Annotations as _WA
    from turtlewave_hdEEG import (ParalEvents, ParalSWA, ParalKC,
                                  ScoringChangedError, stale_scoring_channels,
                                  SCORING_CHANGED_ADVICE)
    from turtlewave_hdEEG.annotation import CustomAnnotations
    from turtlewave_hdEEG.density import event_density
    with Workdir() as tmp:
        rec = os.path.join(tmp, 'sub-T')
        os.makedirs(rec)
        ds, an = _write_recording(rec, 'RecA', 4)
        out = os.path.join(rec, 'wonambi', 'spindle_results')
        db = os.path.join(rec, 'wonambi', 'RecA_neural_events.db')
        xml = an.xml_file
        kw = dict(chan=LABELS, stage=['NREM2'], json_dir=out,
                  subject='sub-T', cat=(1, 1, 1, 0))

        def spindles(annot, **extra):
            p = ParalEvents(ds, annot, log_level=logging.WARNING)
            p.detect_spindles(method='Moelle2011', frequency=(11, 16),
                              **kw, **extra)
            return p

        def sw(annot, **extra):
            ParalSWA(ds, annot, log_level=logging.CRITICAL).detect_slow_waves(
                method='AASM/Massimini2004', frequency=(0.5, 4), **kw,
                **extra)

        def kc(annot, **extra):
            ParalKC(ds, annot, log_level=logging.CRITICAL).detect_kcomplexes(
                method='AASM/Massimini2004', frequency=(0.5, 4), **kw,
                **extra)

        def per_channel(event_type):
            conn = sqlite3.connect(db)
            try:
                return dict(conn.execute(
                    "SELECT channel, COUNT(*) FROM events WHERE "
                    "event_type = ? GROUP BY channel", (event_type,)))
            finally:
                conn.close()

        def snapshot():
            conn = sqlite3.connect(db)
            try:
                return tuple(conn.execute(q).fetchall() for q in (
                    "SELECT COUNT(*) FROM events",
                    "SELECT COUNT(*) FROM detection_runs",
                    "SELECT stage, annotation_hash, analysed_seconds FROM "
                    "analysed_time ORDER BY stage"))
            finally:
                conn.close()

        spindles(an)
        sw(an)
        kc(an)
        before = per_channel('spindle')
        n_sw, n_kc = per_channel('slow_wave'), per_channel('k_complex')
        assert sorted(before) == sorted(LABELS) and all(
            v == 4 for v in before.values()), before
        # One review decision on Fz's spindle at ~42 s (inside the artefact
        # added below), one at ~12 s (kept by the new scoring).
        conn = sqlite3.connect(db)
        u_gone, u_kept = (conn.execute(
            "SELECT uuid FROM events WHERE event_type = 'spindle' AND "
            "channel = 'Fz' AND start_time BETWEEN ? AND ?", rng).fetchone()[0]
            for rng in ((40.0, 45.0), (10.0, 15.0)))
        dbwrite.ensure_event_reviews_schema(conn)
        dbwrite.store_event_review(conn, u_kept, 'reject', 'alice',
                                   reason='artefact')
        dbwrite.store_event_review(conn, u_gone, 'accept', 'alice')
        conn.close()

        # Re-score: an artefact over 40-55 s.
        a = _WA(xml)
        a.add_event('Artefact', (40.0, 55.0), chan='')
        a.save()
        an2 = CustomAnnotations(xml)
        conn = sqlite3.connect(db)
        stale = stale_scoring_channels(conn, 'spindle', 'Moelle2011', 11, 16,
                                       ['NREM2'], annotations=an2)
        assert stale == sorted(LABELS), stale
        assert stale_scoring_channels(conn, 'spindle', 'Moelle2011', 11, 16,
                                      ['NREM2'], annotations=an2,
                                      channels=['Fz']) == ['Fz']
        assert stale_scoring_channels(conn, 'spindle', 'Moelle2011', 11, 16,
                                      ['NREM2'], annotations=an) == []
        conn.close()
        print(f"   [ok] stale_scoring_channels lists {stale} after the "
              f"re-score, nothing for the old scoring")

        # Plain re-run: refused, nothing written.
        snap = snapshot()
        for name, run, n_prior in (('spindle', spindles, before),
                                   ('slow_wave', sw, n_sw),
                                   ('k_complex', kc, n_kc)):
            if not n_prior:
                print(f"   (no {name} events in the fixture: refusal not "
                      f"exercisable for it)")
                continue
            try:
                run(an2)
                raise AssertionError(f"{name}: a plain re-run must be refused")
            except ScoringChangedError as e:
                assert e.event_type == name and e.channels == sorted(n_prior) \
                    and e.db_path == db and 'replace_channels' in str(e) \
                    and SCORING_CHANGED_ADVICE in str(e), (name, e.channels,
                                                           str(e))
            assert snapshot() == snap, (name, snapshot(), snap)
        print(f"   [ok] plain re-run refused for spindle (and slow_wave "
              f"{bool(n_sw)}, k_complex {bool(n_kc)}); ScoringChangedError "
              f"names the channels; no row written")

        # Replace re-run of the spindle channels: 3 events each, reviews
        # carried over, density not flagged.
        p = spindles(an2, replace_channels=list(LABELS))
        after = per_channel('spindle')
        assert all(after[c] == 3 for c in LABELS), after
        assert p.last_review_carryover['carried'] == 1 and \
            p.last_review_carryover['unmatched'] == 1, p.last_review_carryover
        conn = sqlite3.connect(db)
        kept = conn.execute("SELECT r.decision FROM event_reviews r JOIN "
                            "events e ON e.uuid = r.uuid WHERE r.reviewer = "
                            "'alice'").fetchall()
        assert kept == [('reject',)], kept
        assert stale_scoring_channels(conn, 'spindle', 'Moelle2011', 11, 16,
                                      ['NREM2'], annotations=an2) == []
        conn.close()
        h = _Records()
        log = logging.getLogger('tw_test_scoring')
        log.propagate = False
        log.addHandler(h)
        df = event_density(db, event_type='spindle', method='Moelle2011',
                           stage=['NREM2'], logger_=log)
        assert len(df) == len(LABELS) and not df['scoring_changed'].any() \
            and (df['n_events'] == 3).all(), df
        assert not [m for lv, m in h.messages if 'scoring changed' in m]
        print(f"   [ok] replace_channels re-run: 3 events per channel, "
              f"carry-over {p.last_review_carryover}, density "
              f"scoring_changed False")
        # Slow waves still under the old scoring are flagged by density.
        if n_sw:
            df = event_density(db, event_type='slow_wave', logger_=log)
            assert df['scoring_changed'].all(), df
            assert any(SCORING_CHANGED_ADVICE in m
                       for lv, m in h.messages if lv == logging.WARNING)
            print("   [ok] slow waves left under the old scoring: density "
                  "warns with the advice constant")
        log.removeHandler(h)


def test_scoring_changed_per_channel():
    print("\n9. Density scoring_changed is per channel after a partial "
          "replace:")
    from wonambi.attr import Annotations as _WA
    from turtlewave_hdEEG import ParalEvents, SCORING_CHANGED_ADVICE
    from turtlewave_hdEEG.annotation import CustomAnnotations
    from turtlewave_hdEEG.density import event_density
    chans = ['Fz', 'Cz']
    with Workdir() as tmp:
        rec = os.path.join(tmp, 'sub-T')
        os.makedirs(rec)
        ds, an = _write_recording(rec, 'RecA', 4)
        out = os.path.join(rec, 'wonambi', 'spindle_results')
        db = os.path.join(rec, 'wonambi', 'RecA_neural_events.db')

        def spindles(annot, chan, **extra):
            ParalEvents(ds, annot, log_level=logging.WARNING).detect_spindles(
                method='Moelle2011', frequency=(11, 16), chan=chan,
                stage=['NREM2'], json_dir=out, subject='sub-T',
                cat=(1, 1, 1, 0), **extra)

        spindles(an, chans)
        # Re-score (an artefact over 40-55 s), then re-detect Fz only.
        a = _WA(an.xml_file)
        a.add_event('Artefact', (40.0, 55.0), chan='')
        a.save()
        an2 = CustomAnnotations(an.xml_file)
        spindles(an2, ['Fz'], replace_channels=['Fz'])

        conn = sqlite3.connect(db)
        run_hash = dict(conn.execute(
            "SELECT e.channel, MIN(d.annotation_hash) FROM events e JOIN "
            "detection_runs d ON d.run_id = e.run_id GROUP BY e.channel"))
        denom = {r[0] for r in conn.execute(
            "SELECT annotation_hash FROM analysed_time")}
        conn.close()
        assert run_hash['Fz'] != run_hash['Cz'], run_hash
        assert denom == {run_hash['Fz']}, (denom, run_hash)

        h = _Records()
        log = logging.getLogger('tw_test_scoring_per_channel')
        log.propagate = False
        log.addHandler(h)
        try:
            df = event_density(db, event_type='spindle', method='Moelle2011',
                               stage=['NREM2'], logger_=log)
        finally:
            log.removeHandler(h)
        flag = dict(zip(df['channel'], df['scoring_changed']))
        print(f"   run hash per channel: "
              f"{ {c: v[:10] for c, v in run_hash.items()} }, denominator "
              f"{run_hash['Fz'][:10]}; scoring_changed {flag}")
        assert flag == {'Fz': False, 'Cz': True}, flag
        warns = [m for lv, m in h.messages if lv == logging.WARNING
                 and 'scoring changed' in m]
        assert len(warns) == 1 and 'channels Cz' in warns[0] \
            and 'Fz' not in warns[0] \
            and SCORING_CHANGED_ADVICE in warns[0], warns
        print("   [ok] replaced Fz reads False, untouched Cz reads True; the "
              "warning names Cz only")

        # Replace the remaining channel: nothing flagged, no warning.
        spindles(an2, ['Cz'], replace_channels=['Cz'])
        df = event_density(db, event_type='spindle', method='Moelle2011',
                           stage=['NREM2'])
        assert not df['scoring_changed'].any(), df
        print("   [ok] after replacing Cz too, no channel is flagged")


TESTS = [
    test_resolver_order,
    test_find_databases_both_names,
    test_rename,
    test_identity_functions,
    test_end_to_end_set,
    test_three_recordings_one_folder,
    test_legacy_db_of_another_recording_is_skipped,
    test_scoring_changed_refuses_until_replaced,
    test_scoring_changed_per_channel,
]


if __name__ == "__main__":
    print("TESTING database naming and recording identity")
    print("==============================================")
    failed = []
    for test in TESTS:
        try:
            test()
        except Exception:
            failed.append(test.__name__)
            traceback.print_exc()
    print()
    if failed:
        print(f"FAILED {len(failed)} of {len(TESTS)}: {', '.join(failed)}")
        sys.exit(1)
    print(f"All {len(TESTS)} tests passed.")
