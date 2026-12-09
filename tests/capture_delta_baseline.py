"""Capture the pre-DeltaZC baseline fixtures (build step 0).

Not a test itself. Run once at the base commit, before any library change
for the DeltaZC delta-wave detector, and commit its output:

* ``tests/fixtures/delta_baseline/golden_sw_events.json`` -- event lists of
  Massimini2004, AASM/Massimini2004, Ngo2015 and Staresina2015 run through
  ``ParalSWA.detect_slow_waves`` on ``_synthetic_recording`` (128 Hz), with
  ``polar`` normal and opposite (acceptance check 8);
* ``tests/fixtures/delta_baseline/prechange.db`` -- a database holding one
  Staresina2015 run and one Moelle2011 spindle run written through the
  direct-database path (acceptance check 23);
* ``tests/fixtures/delta_baseline/prechange_snapshot.json`` -- that
  database's ``v_event_density`` rows, ``event_population_summary`` per run,
  and the column list of the slow-wave CSV export.

Each file records the git SHA it was captured at.

The folder is frozen. To re-capture only the snapshot from the base source
(leaving ``golden_sw_events.json`` and ``prechange.db`` byte-identical), run
this script from an exported copy of the base commit, never from the
working tree::

    git archive 53b81a4 | tar -x -C <scratch>/base_tree
    cd <scratch>/base_tree
    PYTHONPATH=. python tests/capture_delta_baseline.py --snapshot-only \
        --db <repo>/tests/fixtures/delta_baseline/prechange.db \
        --out <repo>/tests/fixtures/delta_baseline

usage: python tests/capture_delta_baseline.py [--snapshot-only --db PATH]
       [--out DIR] [--base-sha SHA]
"""
import argparse
import json
import logging
import os
import shutil
import sqlite3
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import pandas as pd  # noqa: E402

from test_turtlewave import _synthetic_recording  # noqa: E402

OUT = os.path.join(HERE, 'fixtures', 'delta_baseline')
CSV_BANNER = 'Wonambi'
STAGES = ('NREM2', 'NREM2', 'NREM3', 'NREM3', 'NREM2', 'NREM3')
METHODS = ('Massimini2004', 'AASM/Massimini2004', 'Ngo2015', 'Staresina2015')
FIELDS = ('start', 'end', 'trough_time', 'zero_time', 'peak_time',
          'trough_val', 'peak_val', 'ptp')


def git_sha():
    """Return the HEAD commit SHA of the repository holding this file."""
    return subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=HERE,
                                   text=True).strip()


def event_lists(events):
    """Per-field lists, events sorted by start, floats rounded to 1e-9."""
    events = sorted(events, key=lambda e: float(e['start']))
    return {f: [round(float(e[f]), 9) for e in events] for f in FIELDS}


def csv_columns(path):
    """Column names of a slow-wave parameter CSV, skipping the banner line.

    The exporter writes one banner line (``Wonambi v7.15``) before the
    header row; reading the first line returns the banner, not the columns.
    """
    with open(path, newline='') as f:
        first = f.readline()
    skip = 1 if first.startswith(CSV_BANNER) else 0
    return list(pd.read_csv(path, skiprows=skip).columns)


def capture_golden(tmp):
    from turtlewave_hdEEG import ParalSWA

    dataset, annot = _synthetic_recording(tmp, STAGES, s_freq=128.0)
    golden = {}
    for polar in ('normal', 'opposite'):
        for meth in METHODS:
            run_dir = tempfile.mkdtemp(prefix='gold_', dir=tmp)
            events = ParalSWA(dataset, annot,
                              log_level=logging.CRITICAL).detect_slow_waves(
                method=meth, chan=['Cz'], stage=['NREM2', 'NREM3'],
                polar=polar, json_dir=run_dir,
                db_path=os.path.join(run_dir, 'neural_events.db'),
                subject='sub-T', cat=(1, 1, 1, 0))
            golden[f'{meth}|{polar}'] = {'Cz': event_lists(events)}
            print(f"{meth:20s} {polar:8s} {len(events):4d} events")
    return golden


def capture_db(tmp, out=OUT, existing_db=None):
    """Snapshot of a pre-change database and of the legacy slow-wave CSV.

    With ``existing_db`` the database is read as it is (and not rewritten);
    without it a new one is built and copied to ``out/prechange.db``.
    """
    from turtlewave_hdEEG import ParalEvents, ParalSWA
    from turtlewave_hdEEG import dbwrite

    rec = os.path.join(tmp, 'rec')
    os.makedirs(rec)
    dataset, annot = _synthetic_recording(rec, STAGES, s_freq=128.0)
    db = existing_db or os.path.join(rec, 'neural_events.db')
    if existing_db is None:
        kw = dict(chan=['Cz'], stage=['NREM2', 'NREM3'], json_dir=rec,
                  db_path=db, subject='sub-T', cat=(1, 1, 1, 0))
        ParalSWA(dataset, annot,
                 log_level=logging.CRITICAL).detect_slow_waves(
            method='Staresina2015', **kw)
        ParalEvents(dataset, annot,
                    log_level=logging.CRITICAL).detect_spindles(
            method='Moelle2011', frequency=(11, 16), **kw)

    # Legacy JSON path, only for the CSV column list.
    jdir = os.path.join(tmp, 'json')
    os.makedirs(jdir)
    sw = ParalSWA(dataset, annot, log_level=logging.CRITICAL)
    sw.detect_slow_waves(method='Staresina2015', chan=['Cz'],
                         stage=['NREM2', 'NREM3'], json_dir=jdir,
                         write_db=False, cat=(1, 1, 1, 0))
    csv = os.path.join(tmp, 'sw_parameters_Staresina2015.csv')
    sw.export_slow_wave_parameters_to_csv(jdir, csv)
    sw_columns = csv_columns(csv)

    conn = sqlite3.connect(db)
    try:
        dens = pd.read_sql_query(
            "SELECT * FROM v_event_density ORDER BY event_type, method, "
            "stage, channel, reject_types", conn)
        runs = conn.execute(
            "SELECT run_id, event_type FROM detection_runs "
            "ORDER BY event_type").fetchall()
        pops = {}
        for run_id, et in runs:
            pops[et] = dbwrite.event_population_summary(
                conn, run_id, et).to_dict(orient='list')
    finally:
        conn.close()
    if existing_db is None:
        shutil.copy(db, os.path.join(out, 'prechange.db'))
    return {'v_event_density': dens.to_dict(orient='list'),
            'v_event_density_columns': list(dens.columns),
            'event_population_summary': pops,
            'sw_csv_columns': sw_columns}


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--snapshot-only', action='store_true',
                    help='re-capture prechange_snapshot.json only, from the '
                         'existing database given by --db')
    ap.add_argument('--db', help='existing prechange.db (snapshot-only)')
    ap.add_argument('--out', default=OUT, help='fixture folder')
    ap.add_argument('--base-sha', help='SHA to record (default: git HEAD)')
    args = ap.parse_args()
    if args.snapshot_only and not args.db:
        ap.error('--snapshot-only needs --db')
    out = args.out
    os.makedirs(out, exist_ok=True)
    sha = args.base_sha or git_sha()
    tmp = tempfile.mkdtemp(prefix='tw_delta_baseline_')
    try:
        if not args.snapshot_only:
            golden = capture_golden(tmp)
            with open(os.path.join(out, 'golden_sw_events.json'), 'w') as f:
                json.dump({'base_sha': sha, 's_freq': 128.0,
                           'stages': STAGES, 'runs': golden}, f, indent=1)
        snap = capture_db(tmp, out, existing_db=args.db)
        snap['base_sha'] = sha
        with open(os.path.join(out, 'prechange_snapshot.json'), 'w') as f:
            json.dump(snap, f, indent=1, default=str)
        print(f"captured at {sha} into {out}")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == '__main__':
    main()
