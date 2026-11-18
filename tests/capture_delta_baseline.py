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

usage: python tests/capture_delta_baseline.py
"""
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


def capture_db(tmp):
    from turtlewave_hdEEG import ParalEvents, ParalSWA
    from turtlewave_hdEEG import dbwrite

    rec = os.path.join(tmp, 'rec')
    os.makedirs(rec)
    dataset, annot = _synthetic_recording(rec, STAGES, s_freq=128.0)
    db = os.path.join(rec, 'neural_events.db')
    kw = dict(chan=['Cz'], stage=['NREM2', 'NREM3'], json_dir=rec,
              db_path=db, subject='sub-T', cat=(1, 1, 1, 0))
    ParalSWA(dataset, annot, log_level=logging.CRITICAL).detect_slow_waves(
        method='Staresina2015', **kw)
    ParalEvents(dataset, annot, log_level=logging.CRITICAL).detect_spindles(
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
    csv_columns = list(pd.read_csv(csv).columns)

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
    shutil.copy(db, os.path.join(OUT, 'prechange.db'))
    return {'v_event_density': dens.to_dict(orient='list'),
            'v_event_density_columns': list(dens.columns),
            'event_population_summary': pops,
            'sw_csv_columns': csv_columns}


def main():
    os.makedirs(OUT, exist_ok=True)
    sha = git_sha()
    tmp = tempfile.mkdtemp(prefix='tw_delta_baseline_')
    try:
        golden = capture_golden(tmp)
        with open(os.path.join(OUT, 'golden_sw_events.json'), 'w') as f:
            json.dump({'base_sha': sha, 's_freq': 128.0, 'stages': STAGES,
                       'runs': golden}, f, indent=1)
        snap = capture_db(tmp)
        snap['base_sha'] = sha
        with open(os.path.join(OUT, 'prechange_snapshot.json'), 'w') as f:
            json.dump(snap, f, indent=1, default=str)
        print(f"captured at {sha} into {OUT}")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == '__main__':
    main()
