#!/usr/bin/env python3
"""Stratified review sample and design-weighted precision (``review_sampling``).

Method Spec: ``_scratch/research/event-review/sample_spec.md`` revision 2.
Asserted here:

* Allocation: equal over cells, census and surplus redistribution, sums to T,
  adaptive flagged share ``ceil(max(0.5, N_F/N_h) n_h)`` capped at
  ``n_h - 1``, every non-empty sub-cell sampled, ``T < 2H`` refused.
* The hash draw is simple random sampling without replacement within a cell
  (all subsets equally likely).
* The estimator: equal weights give the plain proportion and exact-count
  Wilson; the Method Spec worked example reproduces 0.727 / 18.0 /
  0.496-0.878; MOVER differences.
* Pre-registered coverage simulation (seeds 9000-9399, precision 0.90
  unflagged / 0.55 flagged, 8 % unsure) at flag prevalence 0.21 and 0.85:
  coverage >= 0.94, |bias| <= 0.02; negative control (equal precision) gap
  interval includes 0 in >= 93 % of seeds.
* Database: the population is the detection scope across runs; a draw is
  deterministic and idempotent; a changed population or seed gives a new id;
  5 % of events removed keeps >= 90 % of the sample; mixed parameters,
  empty (EGI) scopes are refused; a legacy scope draws with flagged NULL.
* Labels: precision from stored reviews matches a hand computation, partial
  review uses the reviewed count, a moved end time voids a label, consensus
  substitution, ``review_precision`` rows are replaced not duplicated,
  ``top_up_region`` once per region.
* Events without figures in a scope with figures form their own ``|N``
  sub-cell and leave other events' flags unchanged; a domain cutting across
  sub-cells (``near_splice``) uses whole-sub-cell weights; an uneven partial
  review is weighted by the labelled count ``m_k``, not ``n_k``.
* ``preview_allocation`` writes nothing and equals the drawn allocation;
  ``read_sample_labels`` voids a deleted or moved-end event and its valid
  labels match ``sample_progress`` ``n_reviewed``.
* ``label_agreement``: hand-computed kappa, positive / negative agreement,
  undefined kappa, clustered bootstrap only with >= 10 subjects.

Run standalone: ``python tests/test_review_sampling.py``. Exits non-zero if
any test fails.
"""

import itertools
import json
import math
import os
import sqlite3
import sys
import tempfile
import time
import traceback
from collections import Counter

# Windows consoles and CI pipes default to cp1252, which cannot encode some
# glyphs these checks print; replace rather than crash.
for _stream in (sys.stdout, sys.stderr):
    if hasattr(_stream, 'reconfigure'):
        _stream.reconfigure(errors='replace')

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))

from turtlewave_hdEEG import dbwrite  # noqa: E402
from turtlewave_hdEEG import review_sampling as rs  # noqa: E402

CHANNELS = ['Fz', 'F3', 'F4', 'Cz', 'C3', 'C4', 'Pz', 'P3', 'P4', 'T7', 'T8',
            'O1', 'O2', 'M1']
SCOPE_STAGE = 'NREM2NREM3'
FIG_COLS = ('in_band', 'low_prominence', 'amp_ratio', 'near_splice',
            'near_bound')


def make_db(path, per_channel=150, figures=True, labels=None, seed=0,
            params_b=None):
    """Synthetic one-subject database: one spindle scope over two runs.

    Run A holds Fz/F3 (a scoped re-run), run B the rest, same parameters
    apart from ``interpolated_channels``.
    """
    rng = np.random.default_rng(seed)
    chans = labels or CHANNELS
    conn = sqlite3.connect(path)
    fig_ddl = (', in_band INTEGER, low_prominence INTEGER, amp_ratio REAL, '
               'near_splice INTEGER, near_bound INTEGER') if figures else ''
    conn.execute(f'''CREATE TABLE events (uuid TEXT PRIMARY KEY,
        event_type TEXT, channel TEXT, start_time REAL, end_time REAL,
        duration REAL, stage TEXT, epoch_stage TEXT, method TEXT,
        freq_lower REAL, freq_upper REAL, run_id TEXT{fig_ddl})''')
    conn.execute('CREATE TABLE detection_runs (run_id TEXT PRIMARY KEY, '
                 'subject TEXT, params_json TEXT)')
    base = {'method': 'Moelle2011', 'frequency': [11.0, 16.0],
            'duration': [0.5, 3.0]}
    pa = dict(base, interpolated_channels=['Fz'])
    pb = dict(params_b or base, interpolated_channels=['O1', 'O2'])
    conn.execute("INSERT INTO detection_runs VALUES ('run-A', 'sub-01', ?)",
                 (json.dumps(pa),))
    conn.execute("INSERT INTO detection_runs VALUES ('run-B', 'sub-01', ?)",
                 (json.dumps(pb),))
    rows = []
    for ch in chans:
        run = 'run-A' if ch in ('Fz', 'F3') else 'run-B'
        starts = np.sort(rng.uniform(0, 20000, per_channel))
        for st in starts:
            dur = float(rng.uniform(0.5, 2.0))
            u = dbwrite.event_uuid5('spindle', ch, float(st), 'Moelle2011',
                                    11.0, 16.0, SCOPE_STAGE)
            row = [u, 'spindle', ch, float(st), float(st) + dur, dur,
                   SCOPE_STAGE, 'NREM2' if rng.random() < 0.7 else 'NREM3',
                   'Moelle2011', 11.0, 16.0, run]
            if figures:
                row += [int(rng.random() > 0.1), int(rng.random() < 0.15),
                        float(rng.lognormal(1.2, 0.4)), int(rng.random() < 0.03),
                        0]
            rows.append(row)
    conn.executemany(f"INSERT INTO events VALUES ({', '.join('?' * len(rows[0]))})",
                     rows)
    conn.commit()
    return conn


def tmpdb():
    d = tempfile.mkdtemp(prefix='tw_rs_')
    return os.path.join(d, 'neural_events.db')


# ---------------------------------------------------------------------------

def test_allocation():
    al = rs.allocate_cells({i: 10 ** 4 for i in range(10)}, 120)
    assert al == {i: 12 for i in range(10)}, al
    sizes = {0: 3, 1: 5, 2: 10 ** 4, 3: 10 ** 4, 4: 9, 5: 10 ** 4,
             6: 10 ** 4, 7: 10 ** 4, 8: 10 ** 4, 9: 13}
    al = rs.allocate_cells(sizes, 120)
    assert sum(al.values()) == 120 and al[0] == 3 and al[1] == 5 \
        and al[4] == 9 and al[9] == 13, al
    al = rs.allocate_cells({0: 50, 1: 400, 2: 400}, 121)
    assert al == {0: 40, 1: 41, 2: 40} or sum(al.values()) == 121, al
    assert rs.allocate_cells({0: 50, 1: 400, 2: 300}, 121)[1] == 41
    # adaptive flagged share
    assert rs.split_flagged(12, 210, 790) == (6, 6)
    assert rs.split_flagged(12, 850, 150) == (11, 1)
    assert rs.split_flagged(12, 620, 380) == (8, 4)
    assert rs.split_flagged(13, 500, 500) == (7, 6)
    assert rs.split_flagged(12, 3, 900) == (3, 9)
    assert rs.split_flagged(12, 900, 0) == (12, 0)
    assert rs.split_flagged(2, 999, 1) == (1, 1)
    assert rs.split_flagged(5, 2, 2) == (2, 2)  # census
    assert rs.split_cell(12, 300, 600, 100) == (6, 5, 1)
    assert rs.split_cell(12, 300, 300, 400) == (4, 3, 5)
    assert rs.split_cell(12, 0, 0, 50) == (0, 0, 12)
    assert rs.split_cell(4, 1, 1, 1) == (1, 1, 1)
    try:
        rs.split_cell(2, 50, 50, 50)
        raise AssertionError("2 slots for 3 parts accepted")
    except ValueError:
        pass
    ev = [(f'u{i}', 'frontal', 'NREM2', i % 7 == 0) for i in range(500)]
    rows = rs.select_sample(ev, seed=3, total=40)
    assert len(rows) == 40 and {r['flagged'] for r in rows} == {True, False}
    try:
        rs.select_sample(ev + [('x', 'central', 'NREM3', False)], seed=1,
                         total=3)
        raise AssertionError("T < 2H accepted")
    except ValueError:
        pass
    print("  allocation: equal, census, surplus, adaptive share, guards: OK")


def test_srswor():
    uu = [f'event-{i}' for i in range(6)]
    cnt = Counter()
    n_seeds = 15000
    for s in range(n_seeds):
        pick = sorted((rs.prn_key(s, u), u) for u in uu)[:2]
        cnt[tuple(sorted(u for _, u in pick))] += 1
    obs = np.array([cnt[c] for c in itertools.combinations(uu, 2)])
    exp = n_seeds / 15.0
    chi2 = float(((obs - exp) ** 2 / exp).sum())
    # chi-square, 14 df: 99.9th percentile 36.1
    assert len(cnt) == 15 and chi2 < 36.1, (len(cnt), chi2)
    print(f"  hash draw N=6 n=2: 15/15 subsets, chi2 {chi2:.1f} (14 df): OK")


def test_estimator():
    est = rs.weighted_precision([3.0] * 10, ['accept'] * 7 + ['reject'] * 3)
    lo, hi = rs.wilson(0.7, 10)
    assert abs(est['p_hat'] - 0.7) < 1e-12 and abs(est['n_eff'] - 10) < 1e-9
    assert abs(est['ci_lo'] - lo) < 1e-12 and abs(est['ci_hi'] - hi) < 1e-12
    cells = [(1500, 6, 2, 3, 1), (2166, 6, 5, 1, 0), (400, 6, 3, 3, 0),
             (988, 6, 6, 0, 0)]
    w, lab = [], []
    for N, n, a, r, u in cells:
        w += [N / n] * n
        lab += ['accept'] * a + ['reject'] * r + ['unsure'] * u
    est = rs.weighted_precision(w, lab)
    print(f"  worked example: P {est['p_hat']:.4f} n_eff {est['n_eff']:.2f} "
          f"CI {est['ci_lo']:.4f}-{est['ci_hi']:.4f} U {est['unsure_rate']:.4f}")
    assert round(est['p_hat'], 3) == 0.727 and round(est['n_eff'], 1) == 18.0
    assert round(est['ci_lo'], 3) == 0.496 and round(est['ci_hi'], 3) == 0.878
    assert round(est['unsure_rate'], 3) == 0.049
    d, l, h = rs.mover_difference(0.6, 0.5, 0.7, 0.6, 0.5, 0.7)
    assert d == 0 and abs(l + h) < 1e-12 and h > 0
    nan = rs.weighted_precision([1.0], ['unsure'])
    assert math.isnan(nan['p_hat']) and nan['n_decided'] == 0
    print("  estimator: equal weights = exact Wilson, worked example, MOVER: OK")


def _coverage(prevalence, n_pop=6000, seeds=range(9000, 9400)):
    rng = np.random.default_rng(0)
    p_cells = np.array([.20, .04, .18, .04, .15, .03, .20, .05, .09, .02])
    h = rng.choice(10, n_pop, p=p_cells / p_cells.sum())
    flag = rng.random(n_pop) < prevalence
    uu = [f'{i:08d}-synthetic' for i in range(n_pop)]
    index = {u: i for i, u in enumerate(uu)}
    ev = [(uu[i], rs.REGIONS[h[i] // 2], rs.STAGES[h[i] % 2], bool(flag[i]))
          for i in range(n_pop)]
    names = np.array(['reject', 'accept', 'unsure'], dtype=object)
    cov = bias = gap0 = 0.0
    for s in seeds:
        rows = rs.select_sample(ev, seed=s, total=120, n_shared=0)
        idx = np.array([index[r['uuid']] for r in rows])
        w = np.array([r['weight'] for r in rows])
        fl = np.array([r['flagged'] for r in rows])
        r_ = np.random.default_rng(s)
        x, y = r_.random(n_pop), r_.random(n_pop)
        for scenario, (pf, pu) in (('main', (.55, .90)), ('neg', (.75, .75))):
            lab = np.where(x < .08, 2, np.where(y < np.where(flag, pf, pu), 1, 0))
            if scenario == 'main':
                tp = (lab == 1).sum() / (lab != 2).sum()
                e = rs.weighted_precision(w, names[lab[idx]])
                cov += e['ci_lo'] <= tp <= e['ci_hi']
                bias += e['p_hat'] - tp
            else:
                ef = rs.weighted_precision(w[fl], names[lab[idx][fl]])
                eu = rs.weighted_precision(w[~fl], names[lab[idx][~fl]])
                _, lo, hi = rs.mover_difference(
                    ef['p_hat'], ef['ci_lo'], ef['ci_hi'],
                    eu['p_hat'], eu['ci_lo'], eu['ci_hi'])
                gap0 += lo <= 0 <= hi
    n = len(seeds)
    return cov / n, bias / n, gap0 / n


def test_coverage_simulation():
    t0 = time.time()
    for prev in (0.21, 0.85):
        cov, bias, gap0 = _coverage(prev)
        print(f"  prevalence {prev:.2f}: coverage {cov:.3f}  bias {bias:+.4f}  "
              f"negative-control gap CI covers 0 in {gap0:.3f}")
        assert cov >= 0.94, cov
        assert abs(bias) <= 0.02, bias
        assert gap0 >= 0.93, gap0
    print(f"  coverage simulation (2 x 400 seeds) in {time.time() - t0:.1f} s: OK")


def test_draw_scope_idempotent_and_redraw():
    path = tmpdb()
    conn = make_db(path)
    sid = rs.draw_review_sample(conn, run_id='run-A', seed=1)
    sid_b = rs.draw_review_sample(conn, run_id='run-B', seed=1)
    assert sid == sid_b, "two runs of one scope are one sample"
    n_rows = conn.execute("SELECT COUNT(*) FROM review_samples").fetchone()[0]
    assert n_rows == 120, n_rows
    runs = {r[0] for r in conn.execute(
        "SELECT DISTINCT run_id FROM review_samples")}
    assert runs == {'run-A', 'run-B'}, runs
    des = rs._design_row(conn, sid)
    assert json.loads(des['run_ids']) == ['run-A', 'run-B']
    assert json.loads(des['n_out_of_scope']) == {'region:other': 150}
    assert des['flag_available'] == 1
    shared = conn.execute("SELECT region, stage, COUNT(*) FROM review_samples "
                          "WHERE is_shared = 1 GROUP BY region, stage").fetchall()
    assert sum(r[2] for r in shared) == 30 and all(r[2] == 3 for r in shared)
    sid2 = rs.draw_review_sample(conn, run_id='run-A', seed=2)
    assert sid2 != sid
    assert conn.execute("SELECT COUNT(*) FROM review_samples").fetchone()[0] == 240
    # redraw after a re-detection that removed 5 % of events
    drop = [r[0] for r in conn.execute("SELECT uuid FROM events")
            if rs.prn_key(7, r[0], 'drop') < 0.05 * 2 ** 64]
    conn.executemany("DELETE FROM events WHERE uuid = ?", [(u,) for u in drop])
    conn.commit()
    sid3 = rs.draw_review_sample(conn, run_id='run-B', seed=1)
    assert sid3 != sid, "changed population must give a new id"
    old = {r[0] for r in conn.execute(
        "SELECT uuid FROM review_samples WHERE sample_id = ?", (sid,))}
    new = {r[0] for r in conn.execute(
        "SELECT uuid FROM review_samples WHERE sample_id = ?", (sid3,))}
    survivors = old - set(drop)
    kept = len(survivors & new)
    print(f"  redraw after removing {len(drop)} events: {kept}/{len(survivors)} "
          f"surviving sampled events kept ({len(old & set(drop))} removed)")
    assert kept >= 0.9 * len(old), kept
    conn.close()
    print("  draw: scope across runs, idempotent, new id on change: OK")


def test_refusals_and_legacy():
    path = tmpdb()
    conn = make_db(path, params_b={'method': 'Moelle2011',
                                   'frequency': [11.0, 16.0],
                                   'duration': [0.3, 3.0]})
    try:
        rs.draw_review_sample(conn, run_id='run-A')
        raise AssertionError("mixed params accepted")
    except ValueError as err:
        assert 'different parameters' in str(err)
    sid = rs.draw_review_sample(conn, run_id='run-A', allow_mixed_params=True)
    assert json.loads(rs._design_row(conn, sid)['design_json'])[
        'allow_mixed_params'] is True
    conn.close()

    egi = [f'E{i}' for i in range(1, 30)]
    conn = make_db(tmpdb(), labels=egi, per_channel=20)
    try:
        rs.draw_review_sample(conn, run_id='run-B')
        raise AssertionError("EGI population drew")
    except ValueError as err:
        assert "EGI" in str(err)
    conn.close()

    conn = make_db(tmpdb(), figures=False)
    sid = rs.draw_review_sample(conn, run_id='run-B')
    flags = {r[0] for r in conn.execute(
        "SELECT DISTINCT flagged FROM review_samples")}
    assert flags == {None}, flags
    assert rs._design_row(conn, sid)['flag_available'] == 0
    cells = {r[0] for r in conn.execute("SELECT DISTINCT cell FROM review_samples")}
    assert all(c.endswith('|A') for c in cells), cells
    conn.close()
    print("  refusals (mixed params, EGI) and legacy scope (flagged NULL): OK")


def test_egi256_draw():
    """An EGI HydroCel GSN 256 scope draws over the built-in region table."""
    from turtlewave_hdEEG.utils import region_map
    egi = [f'E{i}' for i in range(1, 257)]
    reg = region_map(egi)
    conn = make_db(tmpdb(), labels=egi, per_channel=4)
    sid = rs.draw_review_sample(conn, run_id='run-B', n_total=120)
    rows = conn.execute("SELECT channel, region, stage FROM review_samples "
                        "WHERE sample_id = ?", (sid,)).fetchall()
    assert rows and all(reg[c] == r for c, r, _ in rows), rows[:5]
    assert {r for _, r, _ in rows} == set(rs.REGIONS)
    assert not any(reg[c] == 'other' for c, _, _ in rows)
    design = json.loads(rs._design_row(conn, sid)['design_json'])
    assert design['region_map'] == 'egi256'
    conn.close()
    # 10-20 designs do not carry the key (their sample ids are unchanged)
    conn = make_db(tmpdb())
    sid = rs.draw_review_sample(conn, run_id='run-B')
    assert 'region_map' not in json.loads(
        rs._design_row(conn, sid)['design_json'])
    conn.close()
    print(f"  EGI 256 scope drew {len(rows)} events, no face/neck channel, "
          f"design region_map='egi256': OK")


EGI256_LABELS = [f'E{i}' for i in range(1, 257)]
PART_256 = ['E85', 'E110', 'E111']
NEEDS = ("The sample needs events on frontal, central, parietal, temporal "
         "or occipital channels in NREM2 or NREM3.")


def _hint(top):
    # Spec 4e as corrected at sign-off 2026-12-09, character for character.
    return (f"These channels are numbered E1 to E{top}, so TurtleWave cannot "
            f"tell which EGI net they come from. If the recording is a "
            f"HydroCel GSN 256 net and its EEG file is not open, open it so "
            f"TurtleWave can see the whole net. EGI 64 and 128 nets need "
            f"their channels mapped to 10-20 names.")


def _refusal(fn, *args, **kw):
    """Message of the ValueError ``fn`` raises (fails if it draws)."""
    try:
        fn(*args, **kw)
    except ValueError as err:
        return err
    raise AssertionError(f"{fn.__name__} did not refuse")


def _assert_plain(text):
    assert 'can be sampled:' in text, text
    bad = [c for c in "{}'" if c in text]
    assert not bad, (bad, text)


def test_partial_egi256_recording_channels():
    """Part of a 256 net samples when the recording's channels are given
    (4.8.0 spec 4e); without them the draw refuses as before."""
    from turtlewave_hdEEG.utils import region_map
    conn = make_db(tmpdb(), labels=PART_256, per_channel=40)
    n = 3 * 40
    # Without the list: refused exactly as before, now in words + new hint
    err = _refusal(rs.draw_review_sample, conn, run_id='run-B')
    assert isinstance(err, rs.NoSampleableEventsError)
    _assert_plain(str(err))
    want = (f"None of the {n} events of spindles · Moelle2011 11–16 Hz can be "
            f"sampled: {n} on channels outside the five scalp regions. "
            f"{NEEDS} {_hint(111)}")
    assert str(err) == want, str(err)
    assert err.out_of_scope == {'region:other': n}, err.out_of_scope
    _refusal(rs.prepare_population, conn, run_id='run-B')
    _refusal(rs.preview_allocation, conn, run_id='run-B')
    # 129-channel recording list: still unknown, hint names E129
    egi129 = [f'E{i}' for i in range(1, 130)]
    err = _refusal(rs.draw_review_sample, conn, run_id='run-B',
                   recording_channels=egi129)
    assert str(err).endswith(_hint(129)), str(err)
    print("  E85/E110/E111 without the list (and with 129): refused, hint "
          "E1 to E111 / E129: OK")

    # With the 256 list: E85 central, E110 parietal, E111 out (face ring)
    reg = region_map(PART_256, recording_channels=EGI256_LABELS)
    prep = rs.prepare_population(conn, run_id='run-B',
                                 recording_channels=EGI256_LABELS)
    assert prep['n_population'] == n and prep['n_in_scope'] == 80, prep[
        'n_in_scope']
    pv = rs.preview_allocation(conn, run_id='run-B', n_total=40,
                               recording_channels=EGI256_LABELS)
    pv2 = rs.preview_allocation(conn, n_total=40, prepared=prep)
    assert pv['sample_id'] == pv2['sample_id']
    by_region = Counter()
    for c in pv['cells']:
        by_region[c['region']] += c['N_h']
    assert dict(by_region) == {'central': 40, 'parietal': 40}, by_region
    assert all(c['n_h'] > 0 for c in pv['cells'])
    assert pv['n_out_of_scope'] == {'region:other': 40}
    assert pv['design']['region_map'] == 'egi256'
    assert not _cols_exist(conn, 'review_sample_designs')
    sid = rs.draw_review_sample(conn, run_id='run-B', n_total=40,
                                recording_channels=EGI256_LABELS)
    assert sid == pv['sample_id']
    rows = conn.execute("SELECT channel, region FROM review_samples WHERE "
                        "sample_id = ?", (sid,)).fetchall()
    assert rows and all(reg[c] == r for c, r in rows), rows[:5]
    assert {r for _, r in rows} == {'central', 'parietal'}
    # top-up re-reads the population with the design's region map
    added = rs.top_up_region(conn, sid, 'central')
    assert added > 0, added
    conn.close()
    print(f"  E85/E110/E111 with the 256 list: central 40 + parietal 40 "
          f"previewed, {len(rows)} drawn, top-up {added}: OK")

    # A full-256 scope: the list changes nothing (same design, same id)
    conn = make_db(tmpdb(), labels=EGI256_LABELS, per_channel=2)
    a = rs.preview_allocation(conn, run_id='run-B')
    b = rs.preview_allocation(conn, run_id='run-B',
                              recording_channels=EGI256_LABELS)
    assert a['sample_id'] == b['sample_id'] and a['cells'] == b['cells']
    conn.close()
    # 10-20 names: the list changes nothing
    conn = make_db(tmpdb())
    a = rs.preview_allocation(conn, run_id='run-B')
    b = rs.preview_allocation(conn, run_id='run-B',
                              recording_channels=CHANNELS + ['Oz', 'ECG'])
    assert a['sample_id'] == b['sample_id'] and a['cells'] == b['cells']
    assert 'region_map' not in b['design']
    conn.close()
    print("  full 256 scope and 10-20 scope: same sample id with or without "
          "the list: OK")


def _cols_exist(conn, table):
    return bool(rs._cols(conn, table))


def test_no_events_message():
    """Draw refusal names its counts in words (4.8.0 spec 4d)."""
    head = "None of the {n} events of {ev} · {m} 11–16 Hz can be sampled: "
    # 1. outside the five regions (10-20 names: no EGI hint)
    conn = make_db(tmpdb(), labels=['Nz', 'M1'], per_channel=10)
    msg = str(_refusal(rs.draw_review_sample, conn, run_id='run-B'))
    _assert_plain(msg)
    assert msg == (head.format(n=20, ev='spindles', m='Moelle2011')
                   + f"20 on channels outside the five scalp regions. {NEEDS}"
                   ), msg
    conn.close()
    print(f"  outside regions: {msg}")
    # 2. other stages
    conn = make_db(tmpdb(), labels=['Cz', 'Pz'], per_channel=10)
    conn.execute("UPDATE events SET epoch_stage = 'NREM1' WHERE channel='Cz'")
    conn.execute("UPDATE events SET epoch_stage = 'REM' WHERE channel='Pz'")
    conn.commit()
    msg = str(_refusal(rs.draw_review_sample, conn, run_id='run-B'))
    _assert_plain(msg)
    assert msg == (head.format(n=20, ev='spindles', m='Moelle2011')
                   + f"20 in other stages (NREM1, REM). {NEEDS}"), msg
    print(f"  other stages: {msg}")
    # 3. excluded channels
    msg = str(_refusal(rs.draw_review_sample, conn, run_id='run-B',
                       exclude_channels=['Cz', 'Pz']))
    _assert_plain(msg)
    assert msg == (head.format(n=20, ev='spindles', m='Moelle2011')
                   + f"20 on excluded channels. {NEEDS}"), msg
    conn.close()
    print(f"  excluded channels: {msg}")
    # 4. inside slow oscillations (DeltaZC scope), and all four together
    conn = make_db(tmpdb(), labels=['Cz', 'Pz', 'Fz', 'Nz', 'O1'],
                   per_channel=10)
    conn.execute("ALTER TABLE events ADD COLUMN so_overlap INTEGER")
    conn.execute("UPDATE events SET event_type = 'slow_wave', "
                 "method = 'DeltaZC-top25', so_overlap = 1")
    conn.commit()
    msg = str(_refusal(rs.draw_review_sample, conn, run_id='run-B'))
    _assert_plain(msg)
    assert msg == (head.format(n=50, ev='delta waves', m='DeltaZC-top25')
                   + f"50 inside slow oscillations. {NEEDS}"), msg
    print(f"  inside slow oscillations: {msg}")
    conn.execute("UPDATE events SET so_overlap = 0 WHERE channel != 'O1'")
    conn.execute("UPDATE events SET epoch_stage = 'Wake' WHERE channel='Cz'")
    conn.commit()
    err = _refusal(rs.draw_review_sample, conn, run_id='run-B',
                   exclude_channels=['Pz', 'Fz'])
    msg = str(err)
    _assert_plain(msg)
    assert msg == (head.format(n=50, ev='delta waves', m='DeltaZC-top25')
                   + "10 on channels outside the five scalp regions, "
                   "10 in other stages (Wake), 20 on excluded channels, "
                   f"10 inside slow oscillations. {NEEDS}"), msg
    assert isinstance(err, ValueError)
    conn.close()
    print(f"  all four parts: {msg}")


def _label_all(conn, sid, reviewer, rule, uuids=None):
    rows = rs._sample_rows(conn, sid)
    for r in rows:
        if uuids is not None and r['uuid'] not in uuids:
            continue
        dec = rule(r)
        dbwrite.store_event_review(
            conn, r['uuid'], dec, reviewer,
            reason='artefact' if dec == 'reject' else None, commit=False,
            sample_id=sid)
    conn.commit()
    return rows


def test_precision_from_reviews():
    conn = make_db(tmpdb())
    sid = rs.draw_review_sample(conn, run_id='run-B', seed=5)

    def rule(r):
        k = int(r['sort_key'], 16)
        if k % 13 == 0:
            return 'unsure'
        return 'reject' if (r['flagged'] and k % 2) else 'accept'
    rows = _label_all(conn, sid, 'alice', rule)
    df = rs.compute_review_precision(conn, sid)
    scope = df[df.domain_type == 'scope'].iloc[0]
    w = [r['pop_k'] / r['n_k'] for r in rows]
    hand = rs.weighted_precision(w, [rule(r) for r in rows])
    assert abs(scope.p_hat - hand['p_hat']) < 1e-12, (scope.p_hat, hand)
    assert scope.reviewer == 'alice' and scope.n_reviewed == 120
    assert scope.verdict in ('TRUSTWORTHY', 'NOT_TRUSTWORTHY')
    types = Counter(df.domain_type)
    assert types['region'] == 5 and types['region_stage'] == 10 \
        and types['difference'] == 1, types
    gap = df[df.domain_type == 'difference'].iloc[0]
    assert gap.p_hat < 0 and gap.ci_lo <= gap.p_hat <= gap.ci_hi
    print(f"  precision: scope P {scope.p_hat:.3f} [{scope.ci_lo:.3f}, "
          f"{scope.ci_hi:.3f}] n_eff {scope.n_eff:.1f} -> {scope.verdict}; "
          f"flagged-unflagged {gap.p_hat:+.3f} [{gap.ci_lo:+.3f}, {gap.ci_hi:+.3f}]")
    n1 = conn.execute("SELECT COUNT(*) FROM review_precision").fetchone()[0]
    rs.compute_review_precision(conn, sid)
    n2 = conn.execute("SELECT COUNT(*) FROM review_precision").fetchone()[0]
    assert n1 == n2 == len(df), (n1, n2)

    # consensus substitution on the shared subset
    shared = [r for r in rows if r['is_shared']]
    for r in shared:
        dbwrite.store_event_review(conn, r['uuid'], 'accept', 'consensus',
                                   commit=False, sample_id=sid)
    conn.commit()
    dc = rs.compute_review_precision(conn, sid, reviewer='alice',
                                     label_source='consensus')
    c_scope = dc[dc.domain_type == 'scope'].iloc[0]
    assert c_scope.label_source == 'consensus' and c_scope.p_hat >= scope.p_hat
    n3 = conn.execute("SELECT COUNT(*) FROM review_precision").fetchone()[0]
    assert n3 == 2 * len(df), n3

    # end time moved by a re-detection: the label is void
    victim = rows[0]['uuid']
    conn.execute("UPDATE events SET end_time = end_time + 0.2 WHERE uuid = ?",
                 (victim,))
    conn.commit()
    prog = rs.sample_progress(conn, sid, reviewer='alice')
    assert prog['stale'] == [victim] and prog['n_reviewed'] == 119, prog['stale']
    df2 = rs.compute_review_precision(conn, sid, reviewer='alice', write=False)
    assert df2[df2.domain_type == 'scope'].iloc[0].n_reviewed == 119
    conn.close()
    print("  precision from reviews: hand match, replace-not-duplicate, "
          "consensus, stale end time: OK")


def test_partial_review_and_order():
    conn = make_db(tmpdb())
    sid = rs.draw_review_sample(conn, run_id='run-B', seed=9)
    prog = rs.sample_progress(conn, sid, reviewer='bob')
    order = prog['next_uuids']
    assert len(order) == 120 and len(set(order)) == 120
    first = order[:40]
    rows = _label_all(conn, sid, 'bob', lambda r: 'accept'
                      if int(r['sort_key'], 16) % 3 else 'reject',
                      uuids=set(first))
    prog = rs.sample_progress(conn, sid, reviewer='bob')
    assert prog['n_reviewed'] == 40 and prog['next_uuids'] == order[40:]
    df = rs.compute_review_precision(conn, sid, reviewer='bob', write=False)
    scope = df[df.domain_type == 'scope'].iloc[0]
    lab = {r['uuid']: r for r in rows if r['uuid'] in set(first)}
    m = Counter(r['cell'] for r in lab.values())
    w = [r['pop_k'] / m[r['cell']] for r in lab.values()]
    hand = rs.weighted_precision(w, ['accept' if int(r['sort_key'], 16) % 3
                                     else 'reject' for r in lab.values()])
    assert abs(scope.p_hat - hand['p_hat']) < 1e-12
    conn.close()
    print(f"  partial review (40/120 in presentation order): weights use "
          f"reviewed count, P {scope.p_hat:.3f}, verdict {scope.verdict}: OK")


def test_top_up():
    conn = make_db(tmpdb())
    sid = rs.draw_review_sample(conn, run_id='run-B', seed=4)
    before = conn.execute("SELECT cell, n_k, weight FROM review_samples WHERE "
                          "sample_id = ? AND region = 'temporal'",
                          (sid,)).fetchall()
    added = rs.top_up_region(conn, sid, 'temporal')
    assert added == 12, added
    after = conn.execute("SELECT cell, COUNT(*), MIN(n_k), MAX(n_k), "
                         "MIN(pop_k) FROM review_samples WHERE sample_id = ? "
                         "AND region = 'temporal' GROUP BY cell",
                         (sid,)).fetchall()
    assert sum(r[1] for r in after) == len(before) + 12
    assert all(r[1] == r[2] == r[3] for r in after), after
    assert conn.execute("SELECT COUNT(*) FROM review_samples WHERE "
                        "sample_id = ? AND draw_round = 1", (sid,)
                        ).fetchone()[0] == 12
    try:
        rs.top_up_region(conn, sid, 'temporal')
        raise AssertionError("second top-up accepted")
    except ValueError:
        pass
    conn.close()
    print("  top-up: 12 added, n_k/weights updated, once only: OK")


def test_label_agreement():
    a = ['accept'] * 6 + ['reject'] * 2 + ['accept', 'reject', 'unsure']
    b = ['accept'] * 5 + ['reject'] + ['reject'] * 2 + ['reject', 'accept',
                                                        'accept']
    out = rs.label_agreement(a, b)
    # both decided: 10 pairs; aa 5, ar 2, ra 1, rr 2
    po = 7 / 10
    pa, pb = 7 / 10, 6 / 10
    pe = pa * pb + (1 - pa) * (1 - pb)
    assert abs(out['kappa'] - (po - pe) / (1 - pe)) < 1e-12, out['kappa']
    assert abs(out['percent_agreement'] - 7 / 11) < 1e-12
    assert abs(out['positive_agreement'] - 10 / 13) < 1e-12
    assert abs(out['negative_agreement'] - 4 / 7) < 1e-12
    assert out['confusion']['accept']['reject'] == 2
    assert out['kappa_ci'] is None and 'no subjects' in out['kappa_ci_note']
    allacc = rs.label_agreement(['accept'] * 5, ['accept'] * 5)
    assert math.isnan(allacc['kappa']) and allacc['percent_agreement'] == 1.0
    rng = np.random.default_rng(1)
    n = 300
    subj = [f's{i % 12}' for i in range(n)]
    x = np.where(rng.random(n) < 0.8, 'accept', 'reject')
    y = np.where(rng.random(n) < 0.9, x, np.where(x == 'accept', 'reject',
                                                   'accept'))
    out = rs.label_agreement(dict(zip(range(n), x)), dict(zip(range(n), y)),
                             subjects=dict(zip(range(n), subj)),
                             flags=dict(zip(range(n), [i % 2 == 0
                                                        for i in range(n)])),
                             n_boot=500)
    assert out['kappa_ci'] is not None and out['kappa_ci'][0] < out['kappa'] \
        < out['kappa_ci'][1], out['kappa_ci']
    assert set(out['by_flag']) == {False, True}
    few = rs.label_agreement(x[:20], y[:20],
                             subjects=[f's{i % 8}' for i in range(20)])
    assert few['kappa_ci'] is None and '< 10' in few['kappa_ci_note']
    print(f"  label agreement: hand kappa, PA/NA, undefined kappa, bootstrap "
          f"kappa {out['kappa']:.3f} {tuple(round(v, 3) for v in out['kappa_ci'])}: OK")


def test_qt_free():
    src = open(rs.__file__).read()
    assert 'PyQt' not in src and 'pyqtgraph' not in src
    print("  module imports no Qt: OK")


def test_no_figure_events():
    """Events with near_splice NULL in a scope with figures: own sub-cell."""
    conn = make_db(tmpdb())
    base_pop = rs._population(conn, rs._resolve_scope(conn, 'run-B', None,
                                                      None))
    base_flag = {e['uuid']: e['flagged'] for e in base_pop['events']}
    nulled = ('C3', 'P3')
    conn.execute(f"UPDATE events SET {', '.join(c + ' = NULL' for c in FIG_COLS)}"
                 f" WHERE channel IN (?, ?)", nulled)
    conn.commit()
    pop = rs._population(conn, rs._resolve_scope(conn, 'run-B', None, None))
    assert pop['flag_available']
    for e in pop['events']:
        if e['channel'] in nulled:
            assert e['flagged'] is None and e['flag_components'] is None, e
        else:
            assert e['flagged'] == base_flag[e['uuid']], e
    expect = Counter(f"{e['region']}|{e['stage']}" for e in pop['events']
                     if e['channel'] in nulled)
    assert pop['no_figures'] == dict(sorted(expect.items())), pop['no_figures']
    sid = rs.draw_review_sample(conn, run_id='run-B', seed=3)
    des = rs._design_row(conn, sid)
    assert json.loads(des['n_no_figures']) == pop['no_figures']
    rows = rs._sample_rows(conn, sid)
    assert len(rows) == 120
    n_cells = [r for r in rows if r['cell'].endswith('|N')]
    assert n_cells and all(r['flagged'] is None and r['channel'] in nulled
                           for r in n_cells), n_cells
    assert all(r['flagged'] is not None for r in rows
               if not r['cell'].endswith('|N'))
    for cell in {r['cell'][:-2] for r in n_cells}:
        nk = {h: sum(1 for r in rows if r['cell'] == f'{cell}|{h}')
              for h in 'FUN'}
        Nk = {h: next((r['pop_k'] for r in rows if r['cell'] == f'{cell}|{h}'),
                      0) for h in 'FUN'}
        assert (nk['F'], nk['U'], nk['N']) == rs.split_cell(
            sum(nk.values()), Nk['F'], Nk['U'], Nk['N']), (cell, nk, Nk)
    # labels -> a no_figures domain and unchanged flagged/unflagged domains
    _label_all(conn, sid, 'alice', lambda r: 'accept')
    df = rs.compute_review_precision(conn, sid, write=False)
    assert 'no_figures' in set(df.domain)
    nf_row = df[df.domain == 'no_figures'].iloc[0]
    assert nf_row.n_sampled == len(n_cells)
    added = rs.top_up_region(conn, sid, 'central')
    assert added == 12, added
    conn.close()
    print(f"  no-figure events: {sum(expect.values())} on {nulled} sampled as "
          f"|N ({len(n_cells)} drawn), other flags unchanged, top-up OK: OK")


def test_domain_uses_subcell_weights():
    """A domain cutting across sub-cells uses the whole sub-cell's m_k."""
    k1 = {'cell': 'frontal|NREM2|F', 'pop_k': 1000}
    k2 = {'cell': 'frontal|NREM2|U', 'pop_k': 100}
    rows_lab = ([(k1, ('reject', 'artefact', None))]
                + [(k2, ('accept', None, None))] * 3)
    m_k = {'frontal|NREM2|F': 10, 'frontal|NREM2|U': 10}
    est = rs._domain_row(rows_lab, {k1['cell'], k2['cell']}, m_k)
    right = (3 * 10.0) / (100.0 + 3 * 10.0)          # w = 100 and 10
    wrong = (3 * 100 / 3.0) / (1000.0 + 3 * 100 / 3.0)  # m_k from the domain
    print(f"  cross-cell domain: P {est['p_hat']:.4f} (sub-cell weights "
          f"{right:.4f}; domain-local weights would give {wrong:.4f})")
    assert abs(est['p_hat'] - right) < 1e-12 and abs(right - wrong) > 0.1


def test_uneven_partial_review():
    """Uneven labelling across sub-cells: weights must use m_k, not n_k."""
    conn = make_db(tmpdb())
    sid = rs.draw_review_sample(conn, run_id='run-B', seed=11)
    rows = rs._sample_rows(conn, sid)          # sorted by cell, sort_key
    cells = sorted({r['cell'] for r in rows})
    take = {c: 1 + (i * 3) % 6 for i, c in enumerate(cells)}
    chosen, seen = [], Counter()
    for r in rows:
        if seen[r['cell']] < take[r['cell']]:
            chosen.append(r)
            seen[r['cell']] += 1

    def rule(r):
        return 'reject' if (r['flagged'] and int(r['sort_key'], 16) % 2) \
            else 'accept'
    _label_all(conn, sid, 'carol', rule, uuids={r['uuid'] for r in chosen})
    df = rs.compute_review_precision(conn, sid, reviewer='carol', write=False)
    p = df[df.domain_type == 'scope'].iloc[0].p_hat
    m = Counter(r['cell'] for r in chosen)
    by_m = rs.weighted_precision([r['pop_k'] / m[r['cell']] for r in chosen],
                                 [rule(r) for r in chosen])['p_hat']
    by_n = rs.weighted_precision([r['pop_k'] / r['n_k'] for r in chosen],
                                 [rule(r) for r in chosen])['p_hat']
    print(f"  uneven partial review ({len(chosen)} of 120): P {p:.4f} = m_k "
          f"weights {by_m:.4f}; n_k weights would give {by_n:.4f}")
    assert abs(p - by_m) < 1e-12 and abs(by_m - by_n) > 1e-3
    conn.close()


def test_preview_matches_draw():
    """preview_allocation writes nothing and equals the drawn allocation."""
    conn = make_db(tmpdb())
    conn.execute(f"UPDATE events SET {', '.join(c + ' = NULL' for c in FIG_COLS)}"
                 f" WHERE channel = 'C3'")
    conn.commit()
    schema_before = conn.execute("SELECT name, sql FROM sqlite_master").fetchall()
    changes = conn.total_changes
    prev = rs.preview_allocation(conn, run_id='run-B', seed=7)
    assert conn.total_changes == changes and not conn.in_transaction
    assert conn.execute("SELECT name, sql FROM sqlite_master").fetchall() \
        == schema_before, "preview created something"
    assert prev['exists'] is False and prev['flag_available'] is True
    assert sum(c['n_h'] for c in prev['cells']) == 120 == prev['n_total']
    assert prev['n_shared'] == 30 and prev['n_no_figures']
    sid = rs.draw_review_sample(conn, run_id='run-B', seed=7)
    assert sid == prev['sample_id']
    rows = rs._sample_rows(conn, sid)
    drawn = Counter(r['cell'] for r in rows)
    pop_k = {r['cell']: r['pop_k'] for r in rows}
    shared = Counter(f"{r['region']}|{r['stage']}" for r in rows if r['is_shared'])
    for c in prev['cells']:
        cell = f"{c['region']}|{c['stage']}"
        assert shared[cell] == c['n_shared'], (cell, shared[cell], c)
        for part, v in c['parts'].items():
            assert drawn[f'{cell}|{part}'] == v['n'], (cell, part, v)
            assert pop_k[f'{cell}|{part}'] == v['N'], (cell, part, v)
    assert sum(len(c['parts']) for c in prev['cells']) == len(drawn)
    assert rs.preview_allocation(conn, run_id='run-B', seed=7)['exists'] is True
    conn.close()
    print(f"  preview: {len(prev['cells'])} cells, {len(drawn)} parts equal to "
          f"the draw; no write, no schema change; exists after drawing: OK")


def test_prepared_preview_and_small_total():
    """prepared= gives the same preview; shared count capped at n_h."""
    conn = make_db(tmpdb())
    prep = rs.prepare_population(conn, run_id='run-B')
    for total, seed, shared in ((120, 1, 30), (40, 9, 30), (20, 3, 30)):
        a = rs.preview_allocation(conn, run_id='run-B', n_total=total,
                                  seed=seed, n_shared=shared)
        b = rs.preview_allocation(conn, n_total=total, seed=seed,
                                  n_shared=shared, prepared=prep)
        assert a == b, (total, seed)
    small = rs.preview_allocation(conn, n_total=20, seed=3, n_shared=30,
                                  prepared=prep)
    assert len(small['cells']) == 10
    assert all(c['n_h'] == 2 and c['n_shared'] == 2 for c in small['cells'])
    assert small['n_shared'] == 20, small['n_shared']
    sid = rs.draw_review_sample(conn, run_id='run-B', n_total=20, seed=3,
                                n_shared=30)
    assert sid == small['sample_id']
    n_shared = conn.execute("SELECT COUNT(*) FROM review_samples WHERE "
                            "sample_id = ? AND is_shared = 1",
                            (sid,)).fetchone()[0]
    assert n_shared == 20, n_shared
    t0 = time.time()
    for seed in range(20):
        rs.preview_allocation(conn, n_total=120, seed=seed, prepared=prep)
    t_prep = (time.time() - t0) / 20
    conn.close()
    print(f"  prepared preview equals the direct one (3 settings); total 20 "
          f"with 30 shared -> 2 shared per cell, 20 in all (draw agrees); "
          f"{t_prep * 1000:.1f} ms per prepared preview: OK")


def test_read_sample_labels():
    """Voiding rules: missing and moved-end labels are invalid."""
    conn = make_db(tmpdb())
    sid = rs.draw_review_sample(conn, run_id='run-B', seed=8)
    rows = _label_all(conn, sid, 'alice', lambda r: 'accept')
    dbwrite.store_event_review(conn, rows[5]['uuid'], 'reject', 'bob',
                               reason='artefact', sample_id=sid)
    moved, gone = rows[0]['uuid'], rows[1]['uuid']
    conn.execute("UPDATE events SET end_time = end_time + 0.2 WHERE uuid = ?",
                 (moved,))
    conn.execute("DELETE FROM events WHERE uuid = ?", (gone,))
    conn.commit()
    df = rs.read_sample_labels(conn, sid, reviewer='alice')
    assert list(df.columns) == list(rs.SAMPLE_LABEL_COLUMNS)
    assert len(df) == 120
    why = dict(zip(df.uuid, df.void_reason))
    assert why[moved] == 'end_moved' and why[gone] == 'missing'
    n_valid = int(df.valid.sum())
    prog = rs.sample_progress(conn, sid, reviewer='alice')
    assert n_valid == prog['n_reviewed'] == 118, (n_valid, prog['n_reviewed'])
    est = rs.compute_review_precision(conn, sid, reviewer='alice', write=False)
    assert est[est.domain_type == 'scope'].iloc[0].n_reviewed == n_valid
    both = rs.read_sample_labels(conn, sid)
    assert set(both.reviewer) == {'alice', 'bob'} and len(both) == 121
    conn.close()
    print(f"  read_sample_labels: {n_valid} valid = sample_progress n_reviewed; "
          f"moved end -> end_moved, deleted -> missing: OK")


def test_sample_context_rule():
    """4.7: only decisions made in the sample (or legacy ones) count.

    A decision with NULL sample_id made after db_meta review_context_since
    was made while browsing and is void ('not_in_sample'); one made before
    it is a legacy row and counts. A decision made in another sample still
    counts when that sample stored the same end time. n_nonblind counts the
    labels made with others' decisions visible (blind = 0).
    """
    conn = make_db(tmpdb())
    sid = rs.draw_review_sample(conn, run_id='run-B', seed=5)
    rows = rs._sample_rows(conn, sid)
    since = dbwrite.get_db_meta(conn, dbwrite.REVIEW_CONTEXT_SINCE_KEY)
    if since is None:      # table not created yet by the fixture
        dbwrite.ensure_event_reviews_schema(conn)
        since = dbwrite.get_db_meta(conn, dbwrite.REVIEW_CONTEXT_SINCE_KEY)
    assert since
    u = [r['uuid'] for r in rows]
    # in the sample: blind, not blind, unknown
    dbwrite.store_event_review(conn, u[0], 'accept', 'alice', sample_id=sid,
                               blind=True)
    dbwrite.store_event_review(conn, u[1], 'reject', 'alice', sample_id=sid,
                               blind=False, reason='artefact')
    dbwrite.store_event_review(conn, u[2], 'accept', 'alice', sample_id=sid)
    # browsing, after the boundary: void
    dbwrite.store_event_review(conn, u[3], 'reject', 'alice',
                               reason='artefact', blind=False)
    # legacy: no sample_id, reviewed long before the boundary
    dbwrite.store_event_review(conn, u[4], 'accept', 'alice',
                               reviewed_at='2020-01-01T09:00:00+10:00')
    # another sample of the same events (same end times): counts
    conn.execute("INSERT INTO review_samples (sample_id, uuid, end_time) "
                 "SELECT 'OTHER', uuid, end_time FROM review_samples "
                 "WHERE sample_id = ? AND uuid = ?", (sid, u[5]))
    dbwrite.store_event_review(conn, u[5], 'accept', 'alice',
                               sample_id='OTHER', blind=False)
    conn.commit()

    df = rs.read_sample_labels(conn, sid, reviewer='alice')
    why = dict(zip(df.uuid, df.void_reason))
    valid = dict(zip(df.uuid, df.valid))
    assert why[u[3]] == 'not_in_sample' and not valid[u[3]], why
    for k in (0, 1, 2, 4, 5):
        assert valid[u[k]], (k, why.get(u[k]))
    prog = rs.sample_progress(conn, sid, reviewer='alice')
    assert prog['n_reviewed'] == 5, prog['n_reviewed']
    est = rs.compute_review_precision(conn, sid, reviewer='alice', write=True)
    scope = est[est.domain_type == 'scope'].iloc[0]
    assert scope.n_reviewed == 5 and scope.n_nonblind == 2, \
        (scope.n_reviewed, scope.n_nonblind)
    stored = conn.execute(
        "SELECT n_nonblind FROM review_precision WHERE sample_id = ? AND "
        "domain_type = 'scope'", (sid,)).fetchone()[0]
    assert stored == 2, stored
    conn.close()
    print("  sample context: browsing decision void (not_in_sample), legacy "
          "and same-sample and matching other-sample labels count; "
          "n_nonblind 2 of 5, stored: OK")


def test_pre47_reviews_still_count():
    """A real pre-4.7 event_reviews table (no sample_id/blind, rows in it)
    is migrated; its rows predate review_context_since and still count, also
    when stamped in another UTC offset or with no offset at all."""
    conn = make_db(tmpdb())
    sid = rs.draw_review_sample(conn, run_id='run-B', seed=5)
    rows = rs._sample_rows(conn, sid)
    u = [r['uuid'] for r in rows]
    # Rebuild event_reviews as 4.6 shipped it and fill it the 4.6 way.
    conn.execute("DROP VIEW IF EXISTS v_event_density_reviewed")
    conn.execute("DROP VIEW IF EXISTS events_reviewed")
    conn.execute("DROP TABLE IF EXISTS event_reviews")
    dbwrite.ensure_db_meta_schema(conn)
    conn.execute("DELETE FROM db_meta WHERE key = ?",
                 (dbwrite.REVIEW_CONTEXT_SINCE_KEY,))
    ddl46 = "\n".join(
        line for line in dbwrite._event_reviews_ddl('event_reviews').splitlines()
        if 'sample_id TEXT' not in line and 'blind INTEGER' not in line)
    conn.execute(ddl46)
    stamps = ['2026-10-01T09:00:00+10:00',      # local offset
              '2026-09-30T23:00:00+00:00',      # UTC
              '2026-10-01T05:00:00-04:00',      # another zone
              '2026-10-01T09:00:00']            # no offset (read as local)
    for k, at in enumerate(stamps):
        conn.execute("INSERT INTO event_reviews (uuid, reviewer, decision, "
                     "reviewed_at) VALUES (?, 'alice', 'accept', ?)",
                     (u[k], at))
    conn.commit()
    assert 'sample_id' not in rs._cols(conn, 'event_reviews')
    # Before migration (old table, read-only use): legacy, all count.
    assert rs.sample_progress(conn, sid, reviewer='alice')['n_reviewed'] == 4
    dbwrite.ensure_event_reviews_schema(conn)
    assert 'sample_id' in rs._cols(conn, 'event_reviews')
    assert dbwrite.get_db_meta(conn, dbwrite.REVIEW_CONTEXT_SINCE_KEY)
    # After migration: still legacy (reviewed before the boundary), count.
    assert rs.sample_progress(conn, sid, reviewer='alice')['n_reviewed'] == 4
    # A new browsing decision after the boundary does not.
    dbwrite.store_event_review(conn, u[4], 'accept', 'alice')
    df = rs.read_sample_labels(conn, sid, reviewer='alice')
    why = dict(zip(df.uuid, df.void_reason))
    assert why[u[4]] == 'not_in_sample' and all(
        why[x] is None for x in u[:4]), why
    # The comparison is in absolute (UTC) time. Boundary 05:00Z: the two
    # stamps at 23:00Z the day before are legacy; 05:00-04:00 (= 09:00Z) is
    # after it, although its wall-clock text reads 05:00. (The naive stamp
    # depends on this machine's zone and is not asserted here.)
    dbwrite.set_db_meta(conn, dbwrite.REVIEW_CONTEXT_SINCE_KEY,
                        '2026-10-01T15:00:00+10:00')   # = 05:00Z
    df = rs.read_sample_labels(conn, sid, reviewer='alice')
    why = dict(zip(df.uuid, df.void_reason))
    assert why[u[0]] is None and why[u[1]] is None, why
    assert why[u[2]] == 'not_in_sample', why
    # The naive stamp is read as local time. Pin the zone (POSIX only) so it
    # is deterministic: in UTC+10 '09:00' is 23:00Z the day before (legacy);
    # in UTC-10 it is 19:00Z (after the 05:00Z boundary, void).
    if hasattr(time, 'tzset'):
        old_tz = os.environ.get('TZ')
        try:
            for tz, expect in (('Etc/GMT-10', None),
                               ('Etc/GMT+10', 'not_in_sample')):
                os.environ['TZ'] = tz
                time.tzset()
                df = rs.read_sample_labels(conn, sid, reviewer='alice')
                why = dict(zip(df.uuid, df.void_reason))
                assert why[u[3]] == expect, (tz, why[u[3]])
        finally:
            if old_tz is None:
                os.environ.pop('TZ', None)
            else:
                os.environ['TZ'] = old_tz
            time.tzset()
    conn.close()
    print("  pre-4.7 table migrated: its 4 legacy rows (mixed UTC offsets) "
          "still count; a later browsing decision is void; boundary compared "
          "in UTC: OK")


def test_precision_column_migration():
    """An existing review_precision gains n_nonblind without data loss."""
    conn = make_db(tmpdb())
    rs.ensure_review_sampling_schema(conn)
    conn.execute("ALTER TABLE review_precision DROP COLUMN n_nonblind")
    conn.execute("INSERT INTO review_precision (sample_id, reviewer, "
                 "label_source, domain_type, domain, p_hat) VALUES "
                 "('S', 'r', 'primary', 'scope', 'all', 0.9)")
    conn.commit()
    assert 'n_nonblind' not in rs._cols(conn, 'review_precision')
    assert rs.ensure_review_sampling_schema(conn) is False
    assert 'n_nonblind' in rs._cols(conn, 'review_precision')
    assert conn.execute("SELECT p_hat FROM review_precision").fetchone()[0] \
        == 0.9
    conn.close()
    print("  review_precision gains n_nonblind additively: OK")


TESTS = [
    test_allocation,
    test_srswor,
    test_estimator,
    test_coverage_simulation,
    test_draw_scope_idempotent_and_redraw,
    test_refusals_and_legacy,
    test_egi256_draw,
    test_partial_egi256_recording_channels,
    test_no_events_message,
    test_precision_from_reviews,
    test_partial_review_and_order,
    test_top_up,
    test_no_figure_events,
    test_domain_uses_subcell_weights,
    test_uneven_partial_review,
    test_preview_matches_draw,
    test_prepared_preview_and_small_total,
    test_read_sample_labels,
    test_sample_context_rule,
    test_pre47_reviews_still_count,
    test_precision_column_migration,
    test_label_agreement,
    test_qt_free,
]


if __name__ == "__main__":
    import logging
    logging.basicConfig(level=logging.ERROR)
    print("TESTING review sampling")
    print("=======================")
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
