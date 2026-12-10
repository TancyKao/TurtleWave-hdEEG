#!/usr/bin/env python3
"""Headless acceptance checks for ``_scratch/gui_spec_4_8_0.md`` sections 1-4.

1. Artefact-only default exclusion set in the detection GUI and the pre-run
   exclusion check of Amendment B (1.1-1.19; 1.20-1.22 need a display).
   1.10, 1.12 and 1.15 include real Moelle2011 runs through the GUI worker on
   a synthetic five-channel EDF.
2. Version label and About text in the review GUI (2.1-2.3).
3. One tooltip for all marks on a channel (3.1-3.3).
4. Small fixes from the 4.7.0 checks: 4a.1, 4b.1-4b.2, 4c.1, 4d (heading and
   4d.1), 4e.1-4e.2, 4f.1, and the review GUI's recorded empty exclusion set
   in the figure recomputation (4.x).

Synthetic databases in a temporary folder only; QSettings isolated by
``gui_settings_guard``.

Run with:
    QT_QPA_PLATFORM=offscreen python tests/test_gui_4_8_0.py
"""
import hashlib
import json
import os
import re
import shutil
import sqlite3
import subprocess
import sys
import tempfile
import time
from types import SimpleNamespace

for _stream in (sys.stdout, sys.stderr):
    if hasattr(_stream, 'reconfigure'):
        _stream.reconfigure(errors='replace')

REAL_STDOUT = sys.stdout          # TurtleWaveGUI reassigns sys.stdout
os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
sys.path.insert(0, HERE)

import numpy as np                                            # noqa: E402
import gui_settings_guard                                    # noqa: E402
gui_settings_guard.isolate()      # before any frontend import
from PyQt5 import QtCore, QtWidgets                           # noqa: E402
from PyQt5.QtCore import Qt                                   # noqa: E402

import frontend.turtlewave_gui as tg                          # noqa: E402
import frontend.eeg_review_gui as rg                          # noqa: E402
from frontend import event_review as er                       # noqa: E402
from frontend import sample_review as sr                      # noqa: E402
import turtlewave_hdEEG                                       # noqa: E402
from turtlewave_hdEEG.utils import reject_key                 # noqa: E402
import review_population_fixture as fx                        # noqa: E402

FAILURES = []
CHECKS = [0]
NOT_RUN = []


def say(*a):
    print(*a, file=REAL_STDOUT, flush=True)


def check(item, label, ok, detail=""):
    CHECKS[0] += 1
    say(f"  [{'PASS' if ok else 'FAIL'}] ({item}) {label}"
        + (f"  -> {detail}" if detail else ""))
    if not ok:
        FAILURES.append(f"({item}) {label}: {detail}")


app = QtWidgets.QApplication.instance() or QtWidgets.QApplication(sys.argv)
TMP = tempfile.mkdtemp(prefix='tw_gui_480_')
TOKENS = ['Artefact', 'Arousal', 'Move', 'Resp', 'Snore']


class LogSpy:
    def __init__(self, win):
        self.lines = []
        win.write_log = lambda m: self.lines.append(str(m))

    def text(self):
        return "\n".join(self.lines)


def title_ok(seen, expected):
    """macOS shows no title on a QMessageBox and windowTitle() reads ''."""
    return seen == expected or (sys.platform == 'darwin' and seen == '')


def states(win):
    return [win.reject_type_checks[t].isChecked() for t in TOKENS]


def close_tg(win):
    """Close a detection-GUI window without its modal 'Are you sure you
    want to exit?' question (answered No: the log is not saved)."""
    real = QtWidgets.QMessageBox.question
    QtWidgets.QMessageBox.question = staticmethod(
        lambda *a, **k: QtWidgets.QMessageBox.No)
    try:
        win.close()
    finally:
        QtWidgets.QMessageBox.question = real


say("=" * 78)
say("Headless: 4.8.0 GUI spec sections 1-4")
say("=" * 78)

# =========================================================================== 1
say("\n== 1. Default exclusion set: Artefact only")
win = tg.TurtleWaveGUI()
spy = LogSpy(win)
check('1.1', "fresh window: Artefact, Arousal, Move, Resp, Snore ticked "
      "True, False, False, False, False",
      states(win) == [True, False, False, False, False], repr(states(win)))
check('1.1', "selected_reject_types() == ['Artefact'] and reject_key "
      "'Artefact'", win.selected_reject_types() == ['Artefact']
      and reject_key(win.selected_reject_types()) == 'Artefact',
      repr(win.selected_reject_types()))

check('1.2', "REJECT_TYPE_ORDER[:5] in both GUI modules",
      tg.REJECT_TYPE_ORDER[:5] == tuple(TOKENS)
      and rg.REJECT_TYPE_ORDER[:5] == tuple(TOKENS),
      repr((tg.REJECT_TYPE_ORDER, rg.REJECT_TYPE_ORDER)))
win.reject_type_checks['Snore'].setChecked(True)
win.reject_type_checks['Arousal'].setChecked(True)
check('1.2', "ticking Snore then Arousal gives ['Artefact', 'Arousal', "
      "'Snore']", win.selected_reject_types()
      == ['Artefact', 'Arousal', 'Snore'], repr(win.selected_reject_types()))

win.reject_type_checks['Artefact'].setChecked(False)
win.reject_type_checks['Resp'].setChecked(True)
spy.lines.clear()
win.restore_reject_defaults()
check('1.3', "Restore defaults gives the state of 1.1 and logs Artefact",
      states(win) == [True, False, False, False, False]
      and spy.lines[-1].endswith(': Artefact'), repr((states(win), spy.lines)))

# 1.4 The notice about the changed default was removed (Tancy, 2026-12-10):
# no widget, constant, slot or settings key for it is left.
NOTICE_NAMES = ('REJECT_DEFAULT_NOTICE', 'REJECT_DEFAULT_TICK',
                'REJECT_DEFAULT_GOT_IT', 'REJECT_DEFAULT_TICK_LOG',
                'REJECT_DEFAULT_LOG', 'REJECT_NOTICE_KEY',
                '_detection_settings', 'reject_default_notice',
                'reject_default_tick_btn', 'reject_default_got_it_btn',
                'tick_pre_4_8_reject_types', 'dismiss_reject_default_notice',
                '_reject_default_logged', 'rejectDefaultNotice',
                'reject_default_notice_dismissed', "'detection/")
src_tg_14 = open(os.path.join(ROOT, 'frontend', 'turtlewave_gui.py'),
                 encoding='utf-8').read()
check('1.4', "no constant, helper, widget, slot or settings key of the "
      "removed notice in the module, the window or the source",
      not [n for n in NOTICE_NAMES if hasattr(tg, n) or hasattr(win, n)
           or n in src_tg_14]
      and not win.findChildren(QtWidgets.QFrame, 'rejectDefaultNotice'),
      repr([n for n in NOTICE_NAMES if hasattr(tg, n) or hasattr(win, n)
            or n in src_tg_14]))
w14 = tg.TurtleWaveGUI()
grp = w14.reject_types_group
expected_widgets = ([w14.reject_type_checks[t] for t in tg.REJECT_TYPE_ORDER]
                    + [w14.reject_type_counts[t] for t in tg.REJECT_TYPE_ORDER]
                    + [w14.reject_summary_label,
                       w14.restore_reject_defaults_btn])
others = [w for w in grp.findChildren(QtWidgets.QWidget)
          if w not in expected_widgets]
check('1.4', "fresh window: only Artefact ticked; the group holds the blurb, "
      "the tick boxes with their counts, the echo line and Restore defaults, "
      "nothing else",
      states(w14) == [True, False, False, False, False]
      and len(others) == 1 and isinstance(others[0], QtWidgets.QLabel)
      and others[0].text().startswith("Time marked with these events")
      and [b.text() for b in grp.findChildren(QtWidgets.QPushButton)]
      == ['Restore defaults']
      and w14.reject_summary_label.text() == 'Excluding: Artefact',
      repr(([type(w).__name__ for w in others], states(w14),
            w14.reject_summary_label.text())))
close_tg(w14)
del w14

tips = {t: win.reject_type_checks[t].toolTip() for t in TOKENS}
check('1.5', "Arousal, Movement, Respiratory tooltips verbatim",
      tips['Arousal'] == (
          "Cortical arousals scored on the EEG. Not excluded by default. "
          "Tick to leave arousal time out of the search. Methods that set their threshold from the "
          "whole analysed signal (Moelle2011, Ferrarelli2007 and others) can "
          "miss events when arousals are left in; the run log warns when "
          "this applies.")
      and tips['Move'] == (
          "Body movements and leg movements marked in the annotation file. "
          "Not excluded by default. Electrode movement can cause large slow deflections that "
          "amplitude-threshold slow-wave and K-complex detectors take for "
          "events, so consider ticking it for those runs.")
      and tips['Resp'] == (
          "Apnoeas, hypopnoeas and desaturations, scored on airflow and "
          "oximetry, not on the EEG. Not excluded by default: removing all "
          "respiratory time would remove sleep in proportion to how severe a "
          "patient's apnoea is."), repr(tips))
check('1.5', "Restore defaults tooltip verbatim",
      win.restore_reject_defaults_btn.toolTip() == (
          "Back to Artefact only, the set every detector applies when nothing "
          "is passed."))
group_tips = [w.toolTip() for w in
              win.reject_types_group.findChildren(QtWidgets.QWidget)]
check('1.5', "no tooltip in the group says 'already excluded above' or "
      "'excluded by default because', or names an earlier version",
      not any('already excluded above' in t or 'excluded by default because'
              in t or 'since 4.8' in t or 'earlier version' in t
              for t in group_tips), repr(group_tips))
win.restore_reject_defaults()


# ---- 1.6 a run logs its set and nothing about the default having changed ---
#: Phrases of the removed session note; none may reach a run's log.
DEFAULT_CHANGED_PHRASES = ('since 4.8', 'earlier versions', 'earlier default',
                           'default changed', 'Changed in 4.8')


def default_changed_lines(lines):
    return [ln for ln in lines
            if any(p in ln for p in DEFAULT_CHANGED_PHRASES)]


fresh = tg.TurtleWaveGUI()
fspy = LogSpy(fresh)
for rt in (['Artefact'], ['Artefact', 'Arousal'], ['Artefact']):
    fresh._log_excluding(rt)
check('1.6', "each run logs only its 'Excluding:' line, with no note about "
      "the default",
      fspy.lines == ['Excluding: Artefact', 'Excluding: Artefact, Arousal',
                     'Excluding: Artefact'], repr(fspy.lines))
close_tg(fresh)
del fresh


# ---- 1.7 headless and library-absent imports --------------------------------
def py(code):
    r = subprocess.run([sys.executable, '-c', code], cwd=ROOT,
                       capture_output=True, text=True,
                       env=dict(os.environ, QT_QPA_PLATFORM='offscreen'))
    return r.returncode, (r.stdout.strip().splitlines() or [''])[-1], r.stderr


rc, out, err = py("import sys; sys.modules['PyQt5'] = None; "
                  "sys.modules['pyqtgraph'] = None; import turtlewave_hdEEG; "
                  "print('lib', turtlewave_hdEEG.__version__)")
check('1.7', "import turtlewave_hdEEG works without PyQt5",
      rc == 0 and out.startswith('lib '), repr((rc, out, err[-300:])))
rc, out, err = py(
    "import sys; sys.modules['turtlewave_hdEEG'] = None; "
    "import frontend.turtlewave_gui as tg, frontend.eeg_review_gui as rg; "
    "print(tg.DEFAULT_REJECT_TYPES, "
    "hasattr(rg, 'DEFAULT_REJECT_TYPES'), "
    "tg.REJECT_TYPE_ORDER[:5] == rg.REJECT_TYPE_ORDER[:5] == "
    "('Artefact', 'Arousal', 'Move', 'Resp', 'Snore'))")
check('1.7', "both GUI modules import with the library absent; detection "
      "GUI fallback ('Artefact',); the review GUI holds no default set of "
      "its own (it reads the set each run recorded)", rc == 0
      and out == "('Artefact',) False True",
      repr((rc, out, err[-300:])))

# ---- 1.8 the ticked set is not remembered -----------------------------------
w8 = tg.TurtleWaveGUI()
w8.reject_type_checks['Arousal'].setChecked(True)
close_tg(w8)
del w8
w8b = tg.TurtleWaveGUI()
check('1.8', "tick Arousal, close, open a new window: the state of 1.1",
      states(w8b) == [True, False, False, False, False]
      and w8b.selected_reject_types() == ['Artefact'], repr(states(w8b)))
close_tg(w8b)
del w8b


def detection_settings_keys():
    """Every key under detection/ in the detection GUI's QSettings (the
    isolated temporary INI of gui_settings_guard)."""
    st = QtCore.QSettings(QtCore.QSettings.defaultFormat(),
                          QtCore.QSettings.UserScope, 'turtlewave',
                          'turtlewave_gui')
    return [k for k in st.allKeys() if k.startswith('detection/')]


check('1.8', "opening and closing windows writes no key under detection/",
      detection_settings_keys() == [], repr(detection_settings_keys()))


# ---- 1.9 - 1.18 pre-run exclusion check -------------------------------------
AAM = 'Arousal,Artefact,Move'
BAND = (11.0, 16.0)


def make_db(path, runs, events, with_column=True):
    """A spindle database: ``runs`` = ``(run_id, band, reject_types key,
    timestamp)``; ``events`` = ``(channel, run_id, band)``, three each."""
    con = fx.open_schema(path)
    for run_id, band, rt, ts in runs:
        params = {'frequency': list(band)}
        con.execute(
            "INSERT INTO detection_runs (run_id, subject, event_type, method, "
            "params_json, reject_types, reject_artifacts, reject_arousals, "
            "timestamp) VALUES (?,?,?,?,?,?,?,?,?)",
            (run_id, 'sub-fx', 'spindle', 'Moelle2011', json.dumps(params),
             rt, 1, 1, ts))
    for i, (ch, run_id, band) in enumerate(events):
        rows, _ = fx.make_rows(ch, 3, run_id, np.random.default_rng(i),
                               band=band, t0=100.0 * i)
        fx.insert_rows(con, rows)
    if not with_column:
        con.execute("UPDATE detection_runs SET reject_types = NULL")
    con.commit()
    con.close()


def counts(path):
    con = sqlite3.connect(path)
    try:
        return tuple(con.execute(f"SELECT COUNT(*) FROM {t}").fetchone()[0]
                     for t in ('events', 'detection_runs'))
    finally:
        con.close()


C13 = [('C1', 'r1', BAND), ('C2', 'r1', BAND), ('C3', 'r1', BAND)]
DB_ONE = os.path.join(TMP, 'one_set.db')
make_db(DB_ONE, [('r1', BAND, AAM, '2026-10-01T10:00:00')], C13)
DB_MIX = os.path.join(TMP, 'mixed.db')
make_db(DB_MIX, [('r1', BAND, AAM, '2026-10-01T10:00:00'),
                 ('r2', BAND, 'Artefact', '2026-12-01T10:00:00')],
        [('C1', 'r1', BAND), ('C2', 'r2', BAND)])
DB_LIVE = os.path.join(TMP, 'live.db')        # r1's events all replaced by r2
make_db(DB_LIVE, [('r1', BAND, AAM, '2026-10-01T10:00:00'),
                  ('r2', BAND, 'Artefact', '2026-12-01T10:00:00')],
        [('C1', 'r2', BAND), ('C2', 'r2', BAND), ('C3', 'r2', BAND)])
DB_PRE = os.path.join(TMP, 'pre44.db')
make_db(DB_PRE, [('r1', BAND, None, '2025-01-01T10:00:00')], C13,
        with_column=False)
DB_ORPHAN = os.path.join(TMP, 'orphan.db')    # events link to no run
make_db(DB_ORPHAN, [('r1', BAND, AAM, '2026-10-01T10:00:00'),
                    ('r2', BAND, 'Artefact', '2026-12-01T10:00:00')],
        [('C1', 'zz', BAND)])
DB_NORUNID = os.path.join(TMP, 'no_run_id.db')
shutil.copy(DB_LIVE, DB_NORUNID)
_c = sqlite3.connect(DB_NORUNID)
for (_ix,) in _c.execute("SELECT name FROM sqlite_master WHERE type='index' "
                         "AND tbl_name='events' AND sql LIKE '%run_id%'"
                         ).fetchall():
    _c.execute(f'DROP INDEX "{_ix}"')
_c.execute("ALTER TABLE events DROP COLUMN run_id")
_c.commit()
_c.close()

run = tg.TurtleWaveGUI()
rspy = LogSpy(run)
annot = os.path.join(TMP, 'annot.xml')
open(annot, 'w').write('<annotations/>')
run.annot_file_path = annot
run.output_dir = TMP
run.dataset = object()
run.selected_channels = ['C1', 'C2', 'C3']
run._db_run_gate = lambda: True
run._fresh_annotations = lambda: object()
run._scoring_gate = lambda *a, **k: (True, None)
run.method_combo.setCurrentText('Moelle2011')
for c in run.stage_checks.values():
    c.setChecked(False)
run.stage_checks['NREM2'].setChecked(True)
captured = []
_RealThread = tg.threading.Thread


class _CaptureThread:
    """Records what the Run handler would hand its worker thread."""

    def __init__(self, target=None, args=(), **_):
        self.args = args

    def start(self):
        captured.append(list(self.args[3]))     # reject_types


tg.threading.Thread = _CaptureThread
boxes = []


def snap(box):
    def txt(b):
        return b.text() if b is not None else None
    return {'title': box.windowTitle(), 'text': box.text(),
            'info': box.informativeText(), 'details': box.detailedText(),
            # Qt's own Show Details... button (present because the
            # dialogs carry detailed text) is not one of the dialog's choices
            'buttons': [b.text() for b in box.buttons()
                        if not b.text().startswith(('Show Details',
                                                    'Hide Details'))],
            'default': txt(box.defaultButton()),
            'escape': txt(box.escapeButton())}


def answer(which):
    def _exec(box):
        boxes.append(snap(box))
        for b in box.buttons():
            if b.text().replace('&', '') == which:
                b.click()
                return 0
        raise AssertionError(f"no button {which!r} in {boxes[-1]}")
    return _exec


def run_spindles(db, band, which, channels=('C1', 'C2', 'C3'), win=None,
                 spy=None):
    win = win or run
    spy = spy or rspy
    win._events_db_path = lambda: db
    win.selected_channels = list(channels)
    win.min_freq_spin.setValue(band[0])
    win.max_freq_spin.setValue(band[1])
    win._exec_box = answer(which)
    del captured[:]
    del boxes[:]
    del spy.lines[:]
    win.statusBar().clearMessage()
    win.detect_spindles_thread()


def tick(win, tokens):
    for t, cb in win.reject_type_checks.items():
        cb.setChecked(t in tokens)


def live_sets(db, win=None):
    return (win or run).db_run_reject_sets(
        db, 'spindle', method='Moelle2011', frequency=BAND,
        recorded_only=True, live_only=True)


DB_TXT = QtCore.QDir.toNativeSeparators(DB_ONE)
TEXT_ONE = ("This database holds spindles (Moelle2011 11–16 Hz) detected "
            "with Artefact, Arousal, Movement excluded. This run would "
            "exclude Artefact.")
INFO_ONE = (
    "Counts and densities from different exclusion sets cover different "
    "amounts of sleep, so a database keeps one set for each kind of event, "
    "method and band.\n\n"
    "Use the earlier set: this run excludes Artefact, Arousal, Movement. "
    "Nothing is deleted.\n\n"
    "To detect with Artefact excluded instead, cancel and choose a new "
    "Output Directory: the run then writes a new database.")
DIALOG_ONE = {'title': 'Exclusion set differs from earlier runs',
              'text': TEXT_ONE, 'info': INFO_ONE,
              'details': 'Database: ' + DB_TXT,
              'buttons': ['Use the earlier set', 'Cancel'],
              'default': 'Use the earlier set', 'escape': 'Cancel'}


def same_dialog(b, want):
    return (title_ok(b.get('title'), want['title'])
            and all(b.get(k) == want[k] for k in want if k != 'title'))


# 1.9 dialog 1, case a
tick(run, ['Artefact'])
run_spindles(DB_ONE, BAND, 'Use the earlier set')
b9 = boxes[0] if boxes else {}
check('1.9', "dialog 1: title, text, three informative paragraphs and "
      "details verbatim (recorded Artefact, Arousal, Movement; ticked "
      "Artefact)", same_dialog(b9, DIALOG_ONE), repr(b9))
check('1.9', "buttons exactly 'Use the earlier set', 'Cancel' in that "
      "order; default 'Use the earlier set'; Esc 'Cancel'; none starts "
      "'Run with' or 'Replace'",
      b9.get('buttons') == ['Use the earlier set', 'Cancel']
      and b9.get('default') == 'Use the earlier set'
      and b9.get('escape') == 'Cancel'
      and not any(t.startswith(('Run with', 'Replace'))
                  for t in b9.get('buttons', [])), repr(b9))

# 1.10 the gate half (the real run is below)
check('1.10', "Use the earlier set: selected_reject_types() and the worker's "
      "set are ['Artefact', 'Arousal', 'Move']; EXCLUSION_USE_LOG filled",
      run.selected_reject_types() == ['Artefact', 'Arousal', 'Move']
      and captured == [['Artefact', 'Arousal', 'Move']]
      and ('Exclusion set changed to the one recorded for earlier runs in '
           'this database: Artefact, Arousal, Movement.') in rspy.lines,
      repr((run.selected_reject_types(), captured, rspy.lines[:3])))

# 1.11 Cancel
tick(run, ['Artefact'])
before = counts(DB_ONE)
run_spindles(DB_ONE, BAND, 'Cancel')
check('1.11', "Cancel: no detector call, row counts unchanged, status bar "
      "EXCLUSION_CANCEL_STATUS filled, log EXCLUSION_CANCEL_LOG",
      captured == [] and counts(DB_ONE) == before
      and run.statusBar().currentMessage() == (
          "Detection not run: Moelle2011 spindles in this database were "
          "detected with Artefact, Arousal, Movement excluded.")
      and 'Exclusion set check: run cancelled.' in rspy.lines,
      repr((captured, before, counts(DB_ONE),
            run.statusBar().currentMessage(), rspy.lines)))

# 1.12 dialog 1, case c (channels new to the scope), gate half
tick(run, ['Artefact'])
run_spindles(DB_ONE, BAND, 'Use the earlier set', channels=('C4', 'C5'))
check('1.12', "run on C4, C5: the same dialog as 1.9, string for string and "
      "button for button; worker gets ['Artefact', 'Arousal', 'Move']",
      boxes and boxes[0] == b9
      and captured == [['Artefact', 'Arousal', 'Move']],
      repr((boxes[:1], captured)))

# 1.13 no dialog
tick(run, ['Artefact', 'Arousal', 'Move'])
run_spindles(DB_ONE, BAND, 'Cancel')
ok_a = boxes == [] and captured == [['Artefact', 'Arousal', 'Move']]
tick(run, ['Artefact'])
run_spindles(DB_ONE, (9.0, 12.0), 'Cancel')
ok_b = boxes == [] and captured == [['Artefact']]
del boxes[:]
run._exec_box = answer('Cancel')
got_sw = run._exclusion_gate('slow_wave', 'Moelle2011', BAND)
ok_c = boxes == [] and got_sw == ['Artefact']
check('1.13', "no dialog: ticked == recorded; same method at another band; "
      "another event type (slow_wave gate on the spindle database)",
      ok_a and ok_b and ok_c, repr((ok_a, ok_b, ok_c, boxes)))

# 1.14 dialog 2
MIX_TEXT = ("This database holds spindles (Moelle2011 11–16 Hz) detected "
            "under 2 different exclusion sets: Artefact; Artefact, Arousal, "
            "Movement. Detection cannot add to them with any exclusion set.")
MIX_INFO = (
    "Densities for these events cannot be computed until every channel uses "
    "one set.\n\nTo detect now, choose a new Output Directory: the run then "
    "writes a new database.\n\nTo bring this database back to one set, "
    "re-detect every channel holding these events with one set in a single "
    "scripted run (see Re-run detection on channels in the documentation).")
MIX_STATUS = ("Detection not run: Moelle2011 spindles in this database are "
              "under 2 exclusion sets. Choose a new Output Directory to "
              "detect them.")
MIX_LOG = (f"Exclusion set check: Moelle2011 spindles (11–16 Hz) in {DB_MIX} "
           f"are under 2 exclusion sets (Artefact; Artefact, Arousal, "
           f"Movement); run not started.")
mix_ok = []
for ticked_set, chans in ((['Artefact'], ('C1',)),
                          (['Artefact', 'Arousal', 'Move'], ('C1',)),
                          (['Artefact'], ('C4',))):
    tick(run, ticked_set)
    before = counts(DB_MIX)
    run_spindles(DB_MIX, BAND, 'Close', channels=chans)
    b = boxes[0] if boxes else {}
    mix_ok.append((
        title_ok(b.get('title'), 'Exclusion sets are mixed in this database')
        and b.get('text') == MIX_TEXT and b.get('info') == MIX_INFO
        and b.get('details') == (
            'Database: ' + QtCore.QDir.toNativeSeparators(DB_MIX)
            + '\nSets:\nArtefact\nArtefact, Arousal, Movement')
        and b.get('buttons') == ['Close'] and b.get('default') == 'Close'
        and b.get('escape') == 'Close' and captured == []
        and counts(DB_MIX) == before
        and run.statusBar().currentMessage() == MIX_STATUS
        and MIX_LOG in rspy.lines, b, rspy.lines))
check('1.14', "dialog 2 (Artefact ticked on C1; Artefact, Arousal, Movement "
      "ticked; a run on C4): verbatim title, text (k = 2), informative "
      "text, details; one button Close, default and Esc; no detector call; "
      "status and log filled", all(m[0] for m in mix_ok),
      repr([m[1:] for m in mix_ok if not m[0]][:1]))

# 1.15 live sets only
tick(run, ['Artefact'])
run_spindles(DB_LIVE, BAND, 'Cancel')
ok_a = boxes == [] and captured == [['Artefact']]
tick(run, ['Artefact', 'Arousal', 'Move'])
run_spindles(DB_LIVE, BAND, 'Cancel')
b = boxes[0] if boxes else {}
ok_b = (len(boxes) == 1 and b.get('text') == (
    "This database holds spindles (Moelle2011 11–16 Hz) detected with "
    "Artefact excluded. This run would exclude Artefact, Arousal, Movement.")
    and b.get('buttons') == ['Use the earlier set', 'Cancel'])
check('1.15', "old run's row kept, its events all replaced: Artefact ticked "
      "gives no dialog; Artefact, Arousal, Movement ticked gives dialog 1 "
      "with recorded = Artefact (not dialog 2)", ok_a and ok_b,
      repr((ok_a, boxes)))
check('1.15', "db_run_reject_sets live_only: the live set only; without "
      "live_only both; falls back to every run when no event links to a "
      "recorded run or events has no run_id",
      live_sets(DB_LIVE) == [['Artefact']]
      and run.db_run_reject_sets(DB_LIVE, 'spindle', method='Moelle2011',
                                 frequency=BAND, recorded_only=True)
      == [['Artefact'], ['Artefact', 'Arousal', 'Move']]
      and live_sets(DB_ORPHAN) == [['Artefact'], ['Artefact', 'Arousal',
                                                  'Move']]
      and live_sets(DB_NORUNID) == [['Artefact'], ['Artefact', 'Arousal',
                                                   'Move']],
      repr((live_sets(DB_LIVE), live_sets(DB_ORPHAN),
            live_sets(DB_NORUNID))))

# 1.16 before 4.4.0
UNREC = ("Earlier runs of Moelle2011 spindles in this database recorded no "
         "exclusion set (made before 4.4.0) and probably excluded Artefact, "
         "Arousal. This run excludes Artefact. Do not pool their counts or "
         "densities.")
w16 = tg.TurtleWaveGUI()
s16 = LogSpy(w16)
for attr in ('annot_file_path', 'output_dir', 'dataset', '_db_run_gate',
             '_fresh_annotations', '_scoring_gate'):
    setattr(w16, attr, getattr(run, attr))
w16.method_combo.setCurrentText('Moelle2011')
for c in w16.stage_checks.values():
    c.setChecked(c is w16.stage_checks['NREM2'])
seen16 = []
for _ in range(2):
    run_spindles(DB_PRE, BAND, 'Cancel', win=w16, spy=s16)
    seen16.append((list(boxes), list(captured),
                   [ln for ln in s16.lines if ln == UNREC]))
ok_a = (all(bx == [] and cp == [['Artefact']] for bx, cp, _ in seen16)
        and [len(u) for _, _, u in seen16] == [1, 0])
close_tg(w16)
w16b = tg.TurtleWaveGUI()
s16b = LogSpy(w16b)
for attr in ('annot_file_path', 'output_dir', 'dataset', '_db_run_gate',
             '_fresh_annotations', '_scoring_gate'):
    setattr(w16b, attr, getattr(run, attr))
w16b.method_combo.setCurrentText('Moelle2011')
for c in w16b.stage_checks.values():
    c.setChecked(c is w16b.stage_checks['NREM2'])
tick(w16b, ['Artefact', 'Arousal'])
run_spindles(DB_PRE, BAND, 'Cancel', win=w16b, spy=s16b)
ok_b = (boxes == [] and not any('recorded no exclusion set' in ln
                                for ln in s16b.lines))
check('1.16', "pre-4.4.0 database, Artefact ticked: no dialog, "
      "EXCLUSION_UNRECORDED_LOG with Artefact, Arousal once in two Runs; "
      "Artefact and Arousal ticked: no line", ok_a and ok_b,
      repr((seen16, ok_b)))
close_tg(w16b)

# 1.13e no dialog when the scope holds no events (orchestrator's ruling): runs
# recorded under other sets but no event of the scope left, or no events table
DB_EMPTY1 = os.path.join(TMP, 'empty_one.db')     # one run, set AAM, 0 events
make_db(DB_EMPTY1, [('r1', BAND, AAM, '2026-10-01T10:00:00')], [])
DB_EMPTY2 = os.path.join(TMP, 'empty_two.db')     # two runs, two sets, 0 events
make_db(DB_EMPTY2, [('r1', BAND, AAM, '2026-10-01T10:00:00'),
                    ('r2', BAND, 'Artefact', '2026-12-01T10:00:00')], [])
DB_NOEVT = os.path.join(TMP, 'no_events_table.db')
shutil.copy(DB_MIX, DB_NOEVT)
_c = sqlite3.connect(DB_NOEVT)
_c.execute("DROP TABLE events")
_c.commit()
_c.close()
EMPTY_LOG = ("Earlier runs of Moelle2011 spindles (11–16 Hz) in this "
             "database left no events, so this run is not held to their "
             "exclusion set ({}) and excludes {}.")
TWO_SETS = "Artefact; Artefact, Arousal, Movement"   # most recent run first
empty_ok = []
for db, ticked_set, recorded in (
        (DB_EMPTY1, ['Artefact'], "Artefact, Arousal, Movement"),
        (DB_EMPTY2, ['Artefact'], TWO_SETS),
        (DB_EMPTY2, ['Artefact', 'Arousal', 'Move'], TWO_SETS),
        (DB_NOEVT, ['Artefact'], TWO_SETS)):
    tick(run, ticked_set)
    try:
        run_spindles(db, BAND, 'Cancel')
    except AssertionError:          # dialog 2 has no Cancel: boxes says so
        pass
    want = EMPTY_LOG.format(recorded, tg.reject_types_display(ticked_set))
    empty_ok.append((boxes == [] and captured == [ticked_set]
                     and rspy.lines.count(want) == 1,
                     os.path.basename(db), boxes, captured, rspy.lines[:3]))
check('1.13e', "scope with recorded runs but no events (one set; two sets "
      "with either ticked; no events table): no dialog, the ticked set "
      "runs, one EXCLUSION_EMPTY_SCOPE_LOG line naming the band and every "
      "recorded set",
      all(e[0] for e in empty_ok), repr([e[1:] for e in empty_ok
                                         if not e[0]][:1]))
check('1.13e', "EXCLUSION_EMPTY_SCOPE_LOG verbatim",
      tg.EXCLUSION_EMPTY_SCOPE_LOG == (
          "Earlier runs of {method} {events} ({lo:g}–{hi:g} Hz) in this "
          "database left no events, so this run is not held to their "
          "exclusion set ({recorded}) and excludes {ticked}."))
# count unreadable (locked or corrupt file): the dialog is kept, no line
tick(run, ['Artefact'])
run._scope_event_count = lambda *a, **k: None
run_spindles(DB_EMPTY1, BAND, 'Cancel')
del run._scope_event_count
ok_kept = (len(boxes) == 1 and captured == []
           and not any('left no events' in ln for ln in rspy.lines))
tick(run, ['Artefact'])
run_spindles(annot, BAND, 'Cancel')         # not a SQLite database at all
ok_notdb = not any('left no events' in ln for ln in rspy.lines)
check('1.13e', "count unreadable: dialog 1 kept, no empty-scope line; a file "
      "that is not a database writes no empty-scope line",
      ok_kept and ok_notdb, repr((boxes, captured, rspy.lines)))

def file_sha(path):
    with open(path, 'rb') as fh:
        return hashlib.sha256(fh.read()).hexdigest()


def busy_log(db):
    return tg.DB_BUSY_LOG.format(db_path=QtCore.QDir.toNativeSeparators(db))


# Proves the busy timeout is in force (old wait 60 s+), not speed; slow CI.
BUSY_BOUND_S = tg.GATE_BUSY_TIMEOUT_SECONDS + 20


# 1.19b the gate on a database another connection holds: back within
# BUSY_BOUND_S, no detector call, DB_BUSY_STATUS in the
# status bar, DB_BUSY_LOG (with the path) in the log, the file unchanged
DB_LOCK = os.path.join(TMP, 'locked.db')
shutil.copy(DB_ONE, DB_LOCK)
_c = sqlite3.connect(DB_LOCK)
_c.execute("PRAGMA journal_mode = DELETE")  # WAL readers are never blocked
_c.close()
sha_before = file_sha(DB_LOCK)
lock = sqlite3.connect(DB_LOCK, isolation_level=None)
lock.execute("BEGIN EXCLUSIVE")
tick(run, ['Artefact'])
_t0 = time.monotonic()
run_spindles(DB_LOCK, BAND, 'Cancel')
busy_s = time.monotonic() - _t0
busy_status = run.statusBar().currentMessage()
busy_lines = list(rspy.lines)
busy_seen = (list(boxes), list(captured))
lock.execute("ROLLBACK")
lock.close()
sha_after = file_sha(DB_LOCK)
run_spindles(DB_LOCK, BAND, 'Cancel')       # released: dialog 1 again
check('1.19b', "locked database: gate returns within "
      "GATE_BUSY_TIMEOUT_SECONDS + 20 s, no dialog, no detector call, status "
      "bar DB_BUSY_STATUS, log DB_BUSY_LOG with the path once and no line "
      "equal to DB_BUSY_STATUS, file unchanged; once released, dialog 1 shows",
      busy_s < BUSY_BOUND_S and busy_seen == ([], [])
      and busy_status == tg.DB_BUSY_STATUS
      and busy_lines.count(busy_log(DB_LOCK)) == 1
      and tg.DB_BUSY_STATUS not in busy_lines
      and sha_after == sha_before and len(boxes) == 1,
      repr((round(busy_s, 2), busy_seen, busy_status, busy_lines, boxes)))
check('1.19b', "DB_BUSY_STATUS and DB_BUSY_LOG verbatim",
      tg.DB_BUSY_STATUS == (
          "Detection not run: another program is using the database. Try Run "
          "again when it has finished.")
      and tg.DB_BUSY_LOG == (
          "Detection not run: {db_path} is locked by another program (for "
          "example another detection run or a script writing to it). Nothing "
          "was written. Try Run again when it has finished; if it stays "
          "locked with nothing else running, the database may be on a network "
          "drive, so copy it to a local disk."))
check('1.19b', "busy test matches SQLite's own messages only",
      [tg.is_sqlite_busy(sqlite3.OperationalError(m)) for m in (
          'database is locked', 'database table is locked',
          'database table is locked: events', 'database is busy',
          'no such table: locked_runs', 'no such column: busy',
          'unable to open database file')]
      == [True, True, True, True, False, False, False]
      and not tg.is_sqlite_busy(sqlite3.DatabaseError('database is locked')))

# A. a database file that exists but cannot be opened (no read permission;
# a network share with bad permissions does the same): Run must not raise
# (an exception in a Qt slot aborts the process), the reject-set read's log
# line appears and the detector is called with the ticked set
DB_UNREAD = os.path.join(TMP, 'unreadable.db')
shutil.copy(DB_ONE, DB_UNREAD)
os.chmod(DB_UNREAD, 0)
if os.access(DB_UNREAD, os.R_OK):
    NOT_RUN.append("(A) unreadable database: this platform ignores the "
                   "permission bits (running as root?), so the file stays "
                   "readable")
else:
    tick(run, ['Artefact'])
    try:
        run_spindles(DB_UNREAD, BAND, 'Cancel')
        raised = None
    except Exception as e:      # noqa: BLE001 - the defect being checked
        raised = repr(e)
    unread_lines = list(rspy.lines)
    unread_seen = (list(boxes), list(captured))
    stale_unread = run._stale_channels(
        'spindle', 'Moelle2011', BAND, ['NREM2'], ['C1'], ['Artefact'],
        annotations=SimpleNamespace(xml_file=annot))
    stale_lines = rspy.lines[len(unread_lines):]
    check('A', "unreadable database file: Run does not raise, logs 'Could "
          "not read the recorded exclusion sets from <db>: "
          "OperationalError: ...', no dialog, detector called with the ticked "
          "set; the scoring check logs 'Could not check' and lets the run go "
          "on; no busy message",
          raised is None and unread_seen == ([], [['Artefact']])
          and sum(ln.startswith(
              f"Could not read the recorded exclusion sets from {DB_UNREAD}: "
              f"OperationalError: ") for ln in unread_lines) == 1
          and stale_unread == (None, [], [])
          and any(ln.startswith('Could not check whether the scoring '
                                'changed') for ln in stale_lines)
          and not any(tg.DB_BUSY_STATUS in ln or 'is locked by another'
                      in ln for ln in unread_lines + stale_lines),
          repr((raised, unread_seen, unread_lines, stale_unread,
                stale_lines)))
os.chmod(DB_UNREAD, 0o644)

# 1.19b a scoring-check failure that is not a lock, even one naming the word,
# keeps the scoring-check path: its 'Could not check' line, the run goes on
_real_ssc = tg.stale_scoring_channels


def _schema_error(*a, **k):
    raise sqlite3.OperationalError("no such table: locked_channels")


tg.stale_scoring_channels = _schema_error
try:
    del rspy.lines[:]
    run.statusBar().clearMessage()
    stale_schema = run._stale_channels(
        'spindle', 'Moelle2011', BAND, ['NREM2'], ['C1'], ['Artefact'],
        annotations=SimpleNamespace(xml_file=annot))
finally:
    tg.stale_scoring_channels = _real_ssc
run._events_db_path = lambda: DB_ONE
check('1.19b', "stubbed OperationalError naming 'locked' that is not a lock: "
      "'Could not check...' line, (None, [], []), no busy message",
      stale_schema == (None, [], [])
      and rspy.lines == ["Could not check whether the scoring changed since "
                         "earlier runs (no such table: locked_channels)."]
      and run.statusBar().currentMessage() != tg.DB_BUSY_STATUS,
      repr((stale_schema, rspy.lines)))
check('1.13e', "_scope_event_count: 0 with no events table, 0 on an empty "
      "scope, None when the file is not a database (the dialog is kept)",
      run._scope_event_count(DB_NOEVT, 'spindle', 'Moelle2011', *BAND) == 0
      and run._scope_event_count(DB_EMPTY2, 'spindle', 'Moelle2011',
                                 *BAND) == 0
      and run._scope_event_count(annot, 'spindle', 'Moelle2011',
                                 *BAND) is None)

# 1.18 order of checks: exclusion gate, then the scoring-changed dialog
order, stale_seen = [], []
_real_scoring_gate = tg.TurtleWaveGUI._scoring_gate
run._scoring_gate = lambda *a, **k: _real_scoring_gate(run, *a, **k)


def fake_stale(event_type, method, frequency, stages, channels, reject_types,
               annotations=None):
    stale_seen.append(list(reject_types))
    return DB_ONE, ['C1'], ['C1']


run._stale_channels = fake_stale


def by_text(box):
    order.append(box.text())
    want = ('Use the earlier set' if box.text() == TEXT_ONE
            else 'Replace and re-run')
    for b in box.buttons():
        if b.text() == want:
            b.click()
            return 0
    raise AssertionError(f"no {want!r} in {snap(box)}")


tick(run, ['Artefact'])
run._events_db_path = lambda: DB_ONE
run.selected_channels = ['C1']
run._exec_box = by_text
del captured[:]
run.detect_spindles_thread()
check('1.18', "Use the earlier set is followed by the scoring-changed "
      "dialog, which sees the earlier set; Replace and re-run then starts "
      "the run with replace_channels ['C1']",
      len(order) == 2 and order[0] == TEXT_ONE and order[1] != TEXT_ONE
      and stale_seen == [['Artefact', 'Arousal', 'Move']]
      and captured == [['Artefact', 'Arousal', 'Move']]
      and run._spindle_replace_channels == ['C1'],
      repr((order, stale_seen, captured)))
run._scoring_gate = lambda *a, **k: (True, None)
del run._stale_channels

# DB.busy2 the scoring-changed check on a database another connection takes
# right after the exclusion gate passed (same set ticked as recorded): back
# within a few seconds, no detector call, DB_BUSY_STATUS in the status bar and
# the log; once released, the scoring check runs and shows its dialog
DB_LOCK2 = os.path.join(TMP, 'locked_scoring.db')
shutil.copy(DB_ONE, DB_LOCK2)
_c = sqlite3.connect(DB_LOCK2)
_c.execute("PRAGMA journal_mode = DELETE")
_c.execute("UPDATE detection_runs SET annotation_hash = ?", ('0' * 40,))
# the fixture's 'NREM2+NREM3' is not the library's joint token
from turtlewave_hdEEG.dbwrite import join_stage_token  # noqa: E402
_c.execute("UPDATE events SET stage = ?",
           (join_stage_token(['NREM2', 'NREM3']),))
_c.commit()
_c.close()
SCORING_XML = os.path.join(TMP, 'scoring_busy.xml')
open(SCORING_XML, 'w').write(
    '<annotations><rater name="fx"><stages><epoch><epoch_start>0'
    '</epoch_start><epoch_end>30</epoch_end><stage>NREM2</stage>'
    '<quality>Good</quality></epoch></stages><events/></rater>'
    '</annotations>')
_real_excl = run._exclusion_gate
held = []


def gate_then_lock(*a, **k):
    out = _real_excl(*a, **k)
    if out is not None and not held:
        lk = sqlite3.connect(DB_LOCK2, isolation_level=None)
        lk.execute("BEGIN EXCLUSIVE")
        held.append(lk)
    return out


run._exclusion_gate = gate_then_lock
run._fresh_annotations = lambda: SimpleNamespace(xml_file=SCORING_XML)
run._scoring_gate = lambda *a, **k: _real_scoring_gate(run, *a, **k)
tick(run, ['Artefact', 'Arousal', 'Move'])
run.stage_checks['NREM3'].setChecked(True)     # the fixture's stage scope
sha2_before = file_sha(DB_LOCK2)
_t0 = time.monotonic()
run_spindles(DB_LOCK2, BAND, 'Cancel')
busy2_s = time.monotonic() - _t0
busy2 = (run.statusBar().currentMessage(), list(rspy.lines), list(boxes),
         list(captured), len(held))
held[0].execute("ROLLBACK")
held[0].close()
sha2_after = file_sha(DB_LOCK2)
run._exclusion_gate = _real_excl
run_spindles(DB_LOCK2, BAND, 'Cancel')       # released: scoring dialog
check('1.19b', "exclusion gate passes, then the database is locked: the "
      "scoring-changed check returns within GATE_BUSY_TIMEOUT_SECONDS + 20 s, "
      "no dialog, no detector call, DB_BUSY_STATUS in the status bar, "
      "DB_BUSY_LOG once in the log and no line equal to DB_BUSY_STATUS, no "
      "'Could not check' line, file unchanged; once released, the "
      "scoring-changed dialog shows",
      busy2_s < BUSY_BOUND_S and busy2[4] == 1
      and busy2[2] == [] and busy2[3] == []
      and busy2[0] == tg.DB_BUSY_STATUS
      and busy2[1].count(busy_log(DB_LOCK2)) == 1
      and tg.DB_BUSY_STATUS not in busy2[1]
      and sha2_after == sha2_before
      and not any('Could not check' in s for s in busy2[1])
      and len(boxes) == 1
      and title_ok(boxes[0]['title'], tg.SCORING_CHANGED_TITLE)
      and captured == [],
      repr((round(busy2_s, 2), busy2, boxes, captured, rspy.lines)))
run._scoring_gate = lambda *a, **k: (True, None)
run._fresh_annotations = lambda: object()
run.stage_checks['NREM3'].setChecked(False)
tick(run, ['Artefact'])

gate_calls = []
_real_gate = run._exclusion_gate
run._exclusion_gate = lambda *a, **k: gate_calls.append(a) or _real_gate(
    *a, **k)
run._events_db_path = lambda: DB_ONE
run.pac_method_combo.setCurrentText('Theta-Gamma')
for c in run.pac_stage_checks.values():
    c.setChecked(True)
run.pac_selected_channels = ['C1']
pac_started = []


class _PacThread:
    def __init__(self, target=None, **_):
        self.target = target

    def start(self):
        pac_started.append(getattr(self.target, '__name__', ''))


tg.threading.Thread = _PacThread
del boxes[:]
run._exec_box = answer('Cancel')
run.run_pac_analysis_thread()
tg.threading.Thread = _CaptureThread
check('1.18', "a PAC run into the fixture database calls no exclusion gate "
      "and shows no dialog",
      gate_calls == [] and boxes == [] and pac_started
      == ['run_pac_analysis'], repr((gate_calls, boxes, pac_started)))
run._exclusion_gate = _real_gate


# 1.18w the gate is wired into the slow-wave, delta-wave and K-complex Run
# paths, ahead of the scoring read, the scoring-changed check and the thread.
# A gate that refuses must stop the run with nothing else called; a gate that
# passes must come first. Removing the gate call fails both halves.
def gate_wiring(win, start):
    """``start()`` twice: gate refusing, then passing. Returns the call order
    of each and the gate's arguments."""
    _missing = object()
    names = ('_exclusion_gate', '_fresh_annotations', '_scoring_gate')
    saved = {n: win.__dict__.get(n, _missing) for n in names}
    order, gate_args = [], []

    class _OrderThread:
        def __init__(self, target=None, **_):
            pass

        def start(self):
            order.append('thread')

    tg.threading.Thread = _OrderThread
    runs = []
    try:
        for refuse in (True, False):
            del order[:]

            def gate(event_type, method, frequency, _refuse=refuse):
                order.append('gate')
                gate_args.append((event_type, method, tuple(frequency)))
                return None if _refuse else win.selected_reject_types()
            win._exclusion_gate = gate
            win._fresh_annotations = (
                lambda: order.append('fresh') or object())
            win._scoring_gate = (
                lambda *a, **k: order.append('scoring') or (True, None))
            start()
            runs.append(list(order))
    finally:
        tg.threading.Thread = _CaptureThread
        for n, v in saved.items():
            if v is _missing:
                win.__dict__.pop(n, None)
            else:
                setattr(win, n, v)
    return runs, gate_args


WANT_ORDER = [['gate'], ['gate', 'fresh', 'scoring', 'thread']]
run.selected_channels = ['C1']
tick(run, ['Artefact'])
for c in run.sw_stage_checks.values():
    c.setChecked(c is run.sw_stage_checks['NREM3'])

run.sw_method_combo.setCurrentText('Massimini2004')
sw_runs, sw_args = gate_wiring(run, run.detect_sw_thread)
check('1.18w', "slow-wave Run (Massimini2004): the gate is called first; "
      "refused, nothing else runs; passed, then the scoring read, the "
      "scoring-changed check and the thread, in that order",
      sw_runs == WANT_ORDER and len(sw_args) == 2
      and sw_args[0][:2] == ('slow_wave', 'Massimini2004'),
      repr((sw_runs, sw_args)))

run.sw_method_combo.setCurrentText(tg.DELTAZC_METHOD)
dz_runs, dz_args = gate_wiring(run, run.detect_sw_thread)
dz_method = dz_args[0][1] if dz_args else None
check('1.18w', "delta-wave Run (DeltaZC): same order; the gate gets "
      "slow_wave, the stored DeltaZC token and the fixed band",
      dz_runs == WANT_ORDER and len(dz_args) == 2
      and dz_args[0][0] == 'slow_wave'
      and isinstance(dz_method, str) and dz_method != tg.DELTAZC_METHOD
      and tg.parse_deltazc_token(dz_method) is not None
      and dz_args[0][2] == tuple(tg.fixed_sw_band(dz_method)),
      repr((dz_runs, dz_args)))

# K-complex detection is disabled in this release; its wiring is tested with
# the flag patched on this window only.
for c in run.kc_stage_checks.values():
    c.setChecked(c is run.kc_stage_checks['NREM2'])
run.KC_DETECTION_ENABLED = True
try:
    kc_runs, kc_args = gate_wiring(run, run.detect_kc_thread)
finally:
    del run.KC_DETECTION_ENABLED
check('1.18w', "K-complex Run (KC_DETECTION_ENABLED patched True): same "
      "order; the gate gets k_complex and the tab's method",
      kc_runs == WANT_ORDER and len(kc_args) == 2
      and kc_args[0][:2] == ('k_complex',
                             run.kc_method_combo.currentText()),
      repr((kc_runs, kc_args)))
check('1.18w', "K-complex flag restored: the class default is still False "
      "and this window reads False again",
      tg.TurtleWaveGUI.KC_DETECTION_ENABLED is False
      and run.KC_DETECTION_ENABLED is False)

# 1.17 backstop
LIB_MSG = (
    f"{DB_ONE} already holds 9 spindle row(s) across 3 channel(s) detected "
    f"with reject set(s) ['Arousal,Artefact,Move'], and this run rejects "
    f"'Artefact'. The reject set is NOT part of the event uuid5, so ... "
    f"re-detect with replace_channels=<the channels above> ... pass "
    f"reject_types=['Arousal', 'Artefact', 'Move']")
BACKSTOP = ("Detection stopped: this database holds Moelle2011 spindles "
            "detected with another exclusion set, so TurtleWave did not add "
            "to them. Click Run again to see the choices.")
from turtlewave_hdEEG import dbwrite as _dbw                   # noqa: E402
RSCE = getattr(_dbw, 'RejectSetChangedError', None)
errors = []
if RSCE is None:
    NOT_RUN.append("1.17 RejectSetChangedError half: the library does not "
                   "define it; only the message-phrase path was checked")
else:
    def _rsce(msg):
        return RSCE(msg, event_type='spindle', method='Moelle2011',
                    channels=['C1', 'C2', 'C3'], recorded=[AAM],
                    requested='Artefact', db_path=DB_ONE)
    errors.append(('RejectSetChangedError', _rsce(LIB_MSG)))
    # by type alone: a message without the check-4 phrase is still the
    # refusal when it is a RejectSetChangedError, and is not when it is a
    # plain ValueError
    _bare = "Channels C1-C3 hold events under another reject set."
    check('1.17', "is_reject_set_changed_error recognises "
          "RejectSetChangedError by type (message without the phrase); a "
          "plain ValueError with that message is not recognised; the class "
          "is a ValueError and carries channels, recorded, requested",
          tg.is_reject_set_changed_error(_rsce(_bare))
          and not tg.is_reject_set_changed_error(ValueError(_bare))
          and tg.EXCLUSION_CHECK4_PHRASE not in _bare
          and issubclass(RSCE, ValueError)
          and _rsce(_bare).channels == ['C1', 'C2', 'C3']
          and _rsce(_bare).recorded == [AAM]
          and _rsce(_bare).requested == 'Artefact')
errors.append(('ValueError', ValueError(LIB_MSG)))
criticals = []
_real_critical = QtWidgets.QMessageBox.critical
QtWidgets.QMessageBox.critical = staticmethod(
    lambda parent, title, text, *a, **k: criticals.append((title, text)))


class _Raising:
    exc = None

    def __init__(self, *a, **k):
        pass

    def detect_spindles(self, **kw):
        raise _Raising.exc


class _SyncThread:
    def __init__(self, target=None, args=(), kwargs=None, **_):
        self.target, self.args, self.kwargs = target, args, kwargs or {}

    def start(self):
        self.target(*self.args, **self.kwargs)


_real_pe = tg.ParalEvents
tg.ParalEvents = _Raising
tg.threading.Thread = _SyncThread
run.run_db_path = lambda: DB_ONE
run.resolve_subject = lambda *a, **k: 'sub-fx'
run._fresh_annotations = lambda: object()
FORBIDDEN = ('replace_channels', 'uuid5', 'reject_types=')
for label, exc in errors:
    _Raising.exc = exc
    tick(run, ['Artefact', 'Arousal', 'Move'])
    del boxes[:]
    del criticals[:]
    del rspy.lines[:]
    run._exec_box = answer('OK')
    run._events_db_path = lambda: DB_ONE
    run.selected_channels = ['C1']
    run.detect_spindles_thread()
    app.processEvents()
    b = boxes[0] if boxes else {}
    shown = ' '.join([b.get('text', ''), b.get('info', '')]
                     + rspy.lines)
    check('1.17', f"backstop ({label}): title 'Detection stopped', text "
          f"EXCLUSION_BACKSTOP filled, library message only in Show "
          f"Details, log has the plain line and no library wording",
          len(boxes) == 1 and title_ok(b.get('title'), 'Detection stopped')
          and b.get('text') == BACKSTOP and b.get('info') == ''
          and b.get('details') == LIB_MSG and BACKSTOP in rspy.lines
          and not any(f in shown for f in FORBIDDEN) and criticals == [],
          repr((b, rspy.lines, criticals)))
_Raising.exc = ValueError("Some other problem with the montage.")
del boxes[:]
del criticals[:]
del rspy.lines[:]
run.detect_spindles_thread()
app.processEvents()
check('1.17', "any other ValueError keeps today's error path",
      boxes == [] and criticals == [
          ('Error', 'Failed to detect spindles: Some other problem with the '
                    'montage.')]
      and 'Error detecting spindles: Some other problem with the montage.'
      in rspy.lines, repr((boxes, criticals, rspy.lines)))
QtWidgets.QMessageBox.critical = _real_critical
tg.ParalEvents = _real_pe


# ---- 1.10 / 1.12 / 1.15 real runs on a synthetic recording ------------------
def synthetic_recording(folder, n_epochs=4, s_freq=128.0):
    """Five channels C1-C5, every epoch NREM2, one 13.5 Hz burst per epoch
    per channel; EDF plus a scoring XML read back by CustomAnnotations."""
    from wonambi import Dataset
    from wonambi.attr import Annotations
    from wonambi.attr.annotations import create_empty_annotations
    from wonambi.ioeeg import write_edf
    from wonambi.utils.simulate import create_data
    chans = ['C1', 'C2', 'C3', 'C4', 'C5']
    duration = 30.0 * n_epochs
    data = create_data(datatype='ChanTime', n_trial=1, s_freq=s_freq,
                       chan_name=chans, time=(0, duration))
    t = data.axis['time'][0]
    rng = np.random.default_rng(5)
    for k in range(len(chans)):
        sig = 5.0 * rng.standard_normal(len(t))
        for i in range(n_epochs):
            t0 = i * 30.0 + 8.0 + 2.0 * k
            burst = (t >= t0) & (t < t0 + 1.2)
            sig[burst] += 40.0 * np.sin(2 * np.pi * 13.5 * (t[burst] - t0))
        data.data[0][k] = sig.astype('f')
    edf = os.path.join(folder, 'sub-T.edf')
    write_edf(data, edf)
    dataset = Dataset(edf)
    xml = os.path.join(folder, 'sub-T_scoring.xml')
    create_empty_annotations(xml, dataset)
    ann = Annotations(xml)
    ann.add_rater('tester')
    for i in range(n_epochs):
        ann.set_stage_for_epoch(i * 30.0, 'NREM2', save=True)
    return dataset, xml


REAL = os.path.join(TMP, 'real')
os.makedirs(REAL)
real_ds, real_xml = synthetic_recording(REAL)


def base_db(name, replace_with=None):
    """A real database: Moelle2011 11-16 Hz on C1-C3 under Artefact,
    Arousal, Move; ``replace_with`` then re-detects all three under that
    set with replace_channels (a scripted full replace)."""
    import logging
    folder = os.path.join(REAL, name)
    os.makedirs(folder)
    db = os.path.join(folder, 'neural_events.db')
    kw = dict(method='Moelle2011', chan=['C1', 'C2', 'C3'], frequency=BAND,
              duration=(0.5, 3.0), stage=['NREM2'], cat=(1, 1, 1, 0),
              save_to_annotations=False, json_dir=folder, db_path=db,
              subject='sub-T')
    _real_pe(real_ds, tg.CustomAnnotations(real_xml),
             log_level=logging.CRITICAL).detect_spindles(
        reject_types=['Artefact', 'Arousal', 'Move'], **kw)
    if replace_with is not None:
        _real_pe(real_ds, tg.CustomAnnotations(real_xml),
                 log_level=logging.CRITICAL).detect_spindles(
            reject_types=list(replace_with),
            replace_channels=['C1', 'C2', 'C3'], **kw)
    return db


detector_kw = []


class _RecordingPE(_real_pe):
    def detect_spindles(self, **kw):
        detector_kw.append(dict(kw))
        return super().detect_spindles(**kw)


def real_window():
    w = tg.TurtleWaveGUI()
    s = LogSpy(w)
    w.dataset = real_ds
    w.annot_file_path = real_xml
    w.output_dir = REAL
    w._db_run_gate = lambda: True
    w.resolve_subject = lambda *a, **k: 'sub-T'
    w.show_run_finished_dialog = lambda *a, **k: None
    w.method_combo.setCurrentText('Moelle2011')
    w.min_dur_spin.setValue(0.5)
    w.max_dur_spin.setValue(3.0)
    for c in w.stage_checks.values():
        c.setChecked(c is w.stage_checks['NREM2'])
    return w, s


def real_run(db, channels, ticked, which):
    w, s = real_window()
    w.run_db_path = lambda: db
    tick(w, ticked)
    criticals.clear()
    detector_kw.clear()
    run_spindles(db, BAND, which, channels=channels, win=w, spy=s)
    app.processEvents()
    return w, s


real_fail = None
try:
    tg.ParalEvents = _RecordingPE
    tg.threading.Thread = _SyncThread
    QtWidgets.QMessageBox.critical = staticmethod(
        lambda parent, title, text, *a, **k: criticals.append((title, text)))
    for name, chans in (('1.10', ['C1', 'C2', 'C3']),
                        ('1.12', ['C4', 'C5'])):
        db = base_db('case_' + name.replace('.', '_'))
        w, s = real_run(db, chans, ['Artefact'], 'Use the earlier set')
        kw = detector_kw[0] if detector_kw else {}
        n_live = live_sets(db, w)
        chans_db = sorted(r[0] for r in sqlite3.connect(db).execute(
            "SELECT DISTINCT channel FROM events"))
        check(name, f"real run on {', '.join(chans)} after Use the earlier "
              f"set: the detector gets channels {chans} with ['Artefact', "
              f"'Arousal', 'Move'] and no replace_channels; it ends without "
              f"an error; the scope then holds exactly one set",
              len(boxes) == 1 and kw.get('chan') == chans
              and kw.get('reject_types') == ['Artefact', 'Arousal', 'Move']
              and 'replace_channels' not in kw and criticals == []
              and not any(ln.startswith('Error detecting') for ln in s.lines)
              and n_live == [['Artefact', 'Arousal', 'Move']]
              and set(chans) <= set(chans_db),
              repr((len(boxes), {k: kw.get(k) for k in
                                 ('chan', 'reject_types', 'replace_channels')},
                    criticals, n_live, chans_db,
                    [ln for ln in s.lines if 'rror' in ln][:3])))
        close_tg(w)

    # 1.15 on a real scripted full replace: no dialog; the library either
    # accepts the run (check-4 fix in) or stops it into the 1.17 backstop
    db = base_db('case_1_15', replace_with=['Artefact'])
    w, s = real_run(db, ['C1', 'C2', 'C3'], ['Artefact'], 'OK')
    stopped = [b for b in boxes if b.get('text') == BACKSTOP]
    passed = (not boxes and criticals == [] and detector_kw
              and not any(ln.startswith('Error detecting') for ln in s.lines))
    leaked = [ln for ln in s.lines if any(f in ln for f in FORBIDDEN)]
    check('1.15', "real scripted full replace, Artefact ticked: no exclusion "
          "dialog; the run "
          + ("passed the library" if passed else
             "ended in the backstop with no library wording in the log"),
          (passed or (len(boxes) == 1 and len(stopped) == 1
                      and criticals == [] and not leaked)),
          repr((boxes, criticals, leaked[:2])))
    check('1.6', "a real run with the default set (Artefact) logs "
          "'Excluding: Artefact' and no line about the default having "
          "changed",
          'Excluding: Artefact' in s.lines
          and not default_changed_lines(s.lines),
          repr(default_changed_lines(s.lines) or s.lines[:6]))
    close_tg(w)
    check('1.8', "opening, running and closing windows writes no key under "
          "detection/", detection_settings_keys() == [],
          repr(detection_settings_keys()))
except Exception as e:                     # noqa: BLE001
    import traceback
    real_fail = traceback.format_exc()
    check('1.10/1.12/1.15', "real runs on the synthetic recording", False,
          real_fail[-1500:])
finally:
    tg.ParalEvents = _real_pe
    QtWidgets.QMessageBox.critical = _real_critical
    tg.threading.Thread = _RealThread

# 1.19 withdrawn strings and constants
src_tg = open(os.path.join(ROOT, 'frontend', 'turtlewave_gui.py'),
              encoding='utf-8').read()
gone = ('EXCLUSION_RUN_LOG', 'EXCLUSION_USE_RECENT',
        'EXCLUSION_DIFFERS_SEVERAL', 'exclusion_run_button',
        'exclusion_replace_button', 'EXCLUSION_REPLACE', 'EXCLUSION_ADDED',
        'EXCLUSION_REVIEWS', 'EXCLUSION_NO_REPLACE', 'scope_reject_summary')
named = ('EXCLUSION_DIFFERS_TITLE', 'EXCLUSION_DIFFERS_TEXT',
         'EXCLUSION_DIFFERS_INFO', 'EXCLUSION_KEEP_INFO',
         'EXCLUSION_NEW_FOLDER_INFO', 'EXCLUSION_USE_EARLIER',
         'EXCLUSION_CANCEL', 'EXCLUSION_USE_LOG', 'EXCLUSION_CANCEL_STATUS',
         'EXCLUSION_CANCEL_LOG', 'EXCLUSION_MIXED_TITLE',
         'EXCLUSION_MIXED_TEXT', 'EXCLUSION_MIXED_INFO', 'EXCLUSION_CLOSE',
         'EXCLUSION_MIXED_STATUS', 'EXCLUSION_MIXED_LOG',
         'EXCLUSION_BACKSTOP_TITLE', 'EXCLUSION_BACKSTOP',
         'EXCLUSION_UNRECORDED_LOG', 'EXCLUSION_EMPTY_SCOPE_LOG',
         'PAC_CHECK_LOG', 'PAC_OTHER_SETS_LOG', 'DB_BUSY_STATUS',
         'DB_BUSY_LOG', 'AROUSAL_THRESHOLD_GUI_HINT', 'MIXED_SETS_GUI_HINT')
check('1.19', "turtlewave_gui.py holds none of the withdrawn names; every "
      "Amendment B string is a module-level str constant",
      not [g for g in gone if g in src_tg]
      and all(isinstance(getattr(tg, n, None), str) for n in named),
      repr(([g for g in gone if g in src_tg],
            [n for n in named if not isinstance(getattr(tg, n, None), str)])))
check('1.19', "constants verbatim (title, buttons, backstop title)",
      (tg.EXCLUSION_MIXED_TITLE, tg.EXCLUSION_CLOSE,
       tg.EXCLUSION_BACKSTOP_TITLE, tg.EXCLUSION_USE_EARLIER,
       tg.EXCLUSION_CANCEL, tg.EXCLUSION_CANCEL_LOG) == (
          'Exclusion sets are mixed in this database', 'Close',
          'Detection stopped', 'Use the earlier set', 'Cancel',
          'Exclusion set check: run cancelled.'))


# ---- PAC row count by exclusion set (verify_pac_rows) ----------------------
def pac_db(path, rows, with_column=True):
    """A minimal pac_coupling table: ``rows`` = (event_type, method,
    reject_types key, n)."""
    con = sqlite3.connect(path)
    cols = "subject TEXT, channel TEXT, event_type TEXT, method TEXT"
    if with_column:
        cols += ", reject_types TEXT NOT NULL DEFAULT '<not recorded>'"
    con.execute(f"CREATE TABLE pac_coupling ({cols})")
    for et, m, rt, n in rows:
        for i in range(n):
            if with_column:
                con.execute("INSERT INTO pac_coupling VALUES (?,?,?,?,?)",
                            ('sub-P', f'C{i}', et, m, rt))
            else:
                con.execute("INSERT INTO pac_coupling VALUES (?,?,?,?)",
                            ('sub-P', f'C{i}', et, m))
    con.commit()
    con.close()


SCOPE = ('continuous', 'ThetaGamma')
PAC_NEW = os.path.join(TMP, 'pac_new.db')
pac_db(PAC_NEW, [('continuous', 'ThetaGamma', 'Artefact', 4),
                 ('continuous', 'ThetaGamma', AAM, 2),
                 ('continuous', 'ThetaGamma', '<not recorded>', 1),
                 ('slow_wave', 'SWsp', 'Artefact', 3)])
PAC_OLD = os.path.join(TMP, 'pac_old.db')
pac_db(PAC_OLD, [('continuous', 'ThetaGamma', None, 5)], with_column=False)
pac_win = tg.TurtleWaveGUI()
pspy = LogSpy(pac_win)
n_new = pac_win.verify_pac_rows(PAC_NEW, 'sub-P', expect_scope=SCOPE,
                                reject_types=['Artefact'])
head_new = pspy.lines[0] if pspy.lines else ''
OTHER_NEW = ("Also in this database for subject 'sub-P': {} pac_coupling "
             "row(s) under other exclusion sets ({}). Do not pool them with "
             "this run's rows.")
NOT_REC = "set not recorded, written before 4.8.0"
check('PAC.1', "landed count is the run's set only (4 of the scope's 7 "
      "rows); header PAC_CHECK_LOG filled, per-scope lines, then one "
      "PAC_OTHER_SETS_LOG line naming the never-recorded set",
      n_new == 4 and pspy.lines == [
          f"Database check: 7 pac_coupling row(s) for subject 'sub-P' with "
          f"Artefact excluded in {PAC_NEW}, by scope:",
          "    event_type='continuous', method='ThetaGamma': 4 row(s)",
          "    event_type='slow_wave', method='SWsp': 3 row(s)",
          OTHER_NEW.format(3, f"Artefact, Arousal, Movement; {NOT_REC}")],
      repr((n_new, pspy.lines)))
check('PAC.1', "no line holds 'exclusion set nothing' or '(not recorded'; "
      "PAC_CHECK_LOG and PAC_OTHER_SETS_LOG verbatim",
      not any('exclusion set nothing' in ln or '(not recorded' in ln
              for ln in pspy.lines)
      and tg.PAC_CHECK_LOG == (
          "Database check: {total} pac_coupling row(s) for subject "
          "'{subject}' with {ticked} excluded in {db_path}, by scope:")
      and tg.PAC_OTHER_SETS_LOG == (
          "Also in this database for subject '{subject}': {n} pac_coupling "
          "row(s) under other exclusion sets ({sets}). Do not pool them with "
          "this run's rows."))
del pspy.lines[:]
n_sw = pac_win.verify_pac_rows(PAC_NEW, 'sub-P', expect_scope=SCOPE,
                               reject_types=['Artefact', 'Arousal', 'Move'])
check('PAC.1', "run under Artefact, Arousal, Movement: 2 rows landed",
      n_sw == 2, repr((n_sw, pspy.lines)))
del pspy.lines[:]
ALL_OTHER = OTHER_NEW.format(
    10, f"Artefact, Arousal, Movement; Artefact; {NOT_REC}")
n_empty = pac_win.verify_pac_rows(PAC_NEW, 'sub-P', expect_scope=SCOPE,
                                  reject_types=[])
check('PAC.1', "empty set with no rows: zero-row warning 'with nothing "
      "excluded', then the '!!! '-prefixed other-sets line inside the banner",
      n_empty == 0 and pspy.lines == [
          "!" * 60,
          "!!! Database check: 0 pac_coupling rows for subject 'sub-P' with "
          "nothing excluded under the scope this run should have written, "
          "event_type='continuous', method='ThetaGamma'.",
          "!!! The results did not reach the database under the expected "
          "labels; only the CSV files were written.",
          "!!! " + ALL_OTHER, "!" * 60],
      repr((n_empty, pspy.lines)))
del pspy.lines[:]
n_any = pac_win.verify_pac_rows(PAC_NEW, 'sub-P', reject_types=[])
check('PAC.1', "no scope expected, empty set, no rows: the other zero-row "
      "warning, same wording rule",
      n_any == 0 and pspy.lines == [
          "!" * 60,
          f"!!! Database check: 0 pac_coupling rows for subject 'sub-P' with "
          f"nothing excluded in {PAC_NEW}. The PAC results did NOT reach the "
          f"database; only the CSV files were written.",
          "!!! " + ALL_OTHER, "!" * 60],
      repr((n_any, pspy.lines)))
del pspy.lines[:]
# 1.19a addition: rows of the run's set in other scopes, none in the
# expected one: the other-sets line once, inside the banner only; NULL and
# the library's sentinel both name the unknown set, once, last
PAC_NULL = os.path.join(TMP, 'pac_null.db')
_c = sqlite3.connect(PAC_NULL)           # a nullable column, as SQLite allows
_c.execute("CREATE TABLE pac_coupling (subject TEXT, channel TEXT, "
           "event_type TEXT, method TEXT, reject_types TEXT)")
_c.executemany("INSERT INTO pac_coupling VALUES (?,?,?,?,?)",
               [('sub-P', f'C{i}', 'continuous', 'ThetaGamma', rt)
                for i, rt in enumerate(['Artefact'] * 4 + [None]
                                       + ['<not recorded>'] + [AAM] * 2)])
_c.commit()
_c.close()
MISSING = ('spindle', 'Moelle2011')
n_miss = pac_win.verify_pac_rows(PAC_NULL, 'sub-P', expect_scope=MISSING,
                                 reject_types=['Artefact'])
other_lines = [ln for ln in pspy.lines if 'under other exclusion sets' in ln]
BANNER_OTHER = "!!! " + OTHER_NEW.format(
    4, f"Artefact, Arousal, Movement; {NOT_REC}")
check('PAC.1', "rows of the run's set only in another scope: header and "
      "scope line, then the expected-scope banner holding the other-sets "
      "line once (NULL and '<not recorded>' named once, last)",
      n_miss == 0 and len(other_lines) == 1 and pspy.lines == [
          f"Database check: 4 pac_coupling row(s) for subject 'sub-P' with "
          f"Artefact excluded in {PAC_NULL}, by scope:",
          "    event_type='continuous', method='ThetaGamma': 4 row(s)",
          "!" * 60,
          "!!! Database check: 0 pac_coupling rows for subject 'sub-P' with "
          "Artefact excluded under the scope this run should have written, "
          "event_type='spindle', method='Moelle2011'.",
          "!!! The results did not reach the database under the expected "
          "labels; only the CSV files were written.",
          BANNER_OTHER, "!" * 60],
      repr((n_miss, pspy.lines)))
del pspy.lines[:]
n_old = pac_win.verify_pac_rows(PAC_OLD, 'sub-P', expect_scope=SCOPE,
                                reject_types=['Artefact'])
n_none = pac_win.verify_pac_rows(PAC_NEW, 'sub-P', expect_scope=SCOPE)
check('PAC.1', "a database without the reject_types column counts every "
      "row and names no set; reject_types=None keeps the old count",
      n_old == 5 and n_none == 7
      and pspy.lines[0] == (f"Database check: 5 pac_coupling row(s) for "
                            f"subject 'sub-P' in {PAC_OLD}, by scope:"),
      repr((n_old, n_none, pspy.lines[:2])))
close_tg(pac_win)
close_tg(run)


# ---- 1.19c / 1.19d GUI follow-up lines after two library warnings ----------
# The real library functions log through the handler the window attaches at
# setup; the follow-up is chosen by LogRecord.funcName, so renaming either
# library function fails these checks instead of silently dropping the line.
import logging                                                # noqa: E402
from turtlewave_hdEEG import utils as tw_utils                # noqa: E402
from turtlewave_hdEEG import density as tw_density            # noqa: E402
from turtlewave_hdEEG import dbwrite as tw_dbwrite            # noqa: E402
from turtlewave_hdEEG import ParalSWA                         # noqa: E402

_STAMP = re.compile(r'^\[\d{4}-\d\d-\d\d \d\d:\d\d:\d\d\] ')


def panel(win):
    """The log panel's lines without their timestamps."""
    app.processEvents()
    return [_STAMP.sub('', ln)
            for ln in win.log_text.toPlainText().split('\n') if ln]


def clear_panel(win):
    app.processEvents()
    win.log_text.clear()


hw = tg.TurtleWaveGUI()
check('1.19c', "LIBRARY_LOG_FOLLOW_UPS keys are the library function names, "
      "both functions exist, hints verbatim",
      tg.LIBRARY_LOG_FOLLOW_UPS == {
          'warn_arousals_in_whole_signal_threshold':
              tg.AROUSAL_THRESHOLD_GUI_HINT,
          '_warn_mixed_reject_sets': tg.MIXED_SETS_GUI_HINT}
      and callable(getattr(tw_utils,
                           'warn_arousals_in_whole_signal_threshold', None))
      and callable(getattr(tw_density, '_warn_mixed_reject_sets', None))
      and tg.AROUSAL_THRESHOLD_GUI_HINT == (
          "In this window: to exclude arousals, tick Arousal under Excluded "
          "event types on the Setup tab and run again into a new Output "
          "Directory (this database keeps the exclusion set these events "
          "were detected with).")
      and tg.MIXED_SETS_GUI_HINT == (
          "In this window: these densities mix exclusion sets and should not "
          "be reported. To get comparable densities, detect these events "
          "again into a new Output Directory with one exclusion set ticked."))


class _ArousalAnnot:
    """One Arousal inside one NREM2 epoch."""

    def get_events(self, name=None, **_):
        return ([{'start': 40.0, 'end': 50.0}] if name == 'Arousal' else [])

    def get_epochs(self, **_):
        return [{'start': 30.0, 'end': 60.0, 'stage': 'NREM2'}]


def arousal_lines(method, reject):
    clear_panel(hw)
    fn = getattr(tw_utils, 'warn_arousals_in_whole_signal_threshold', None)
    if fn is None:
        return None
    fn(method, reject, _ArousalAnnot(), ['NREM2'], 'spindles',
       logger_=logging.getLogger('turtlewave_hdEEG.eventprocessor'))
    return panel(hw)


ar = arousal_lines('Moelle2011', ['Artefact'])
warn_ix = [i for i, ln in enumerate(ar or [])
           if ln.startswith('WARNING: Moelle2011 sets its threshold')]
check('1.19c', "arousal left in a whole-signal threshold: the library's "
      "WARNING line, then AROUSAL_THRESHOLD_GUI_HINT on the next line, each "
      "once",
      ar is not None and len(warn_ix) == 1
      and ar.count(tg.AROUSAL_THRESHOLD_GUI_HINT) == 1
      and ar[warn_ix[0] + 1:warn_ix[0] + 2]
      == [tg.AROUSAL_THRESHOLD_GUI_HINT], repr(ar))
ar_ex = arousal_lines('Moelle2011', ['Artefact', 'Arousal'])
ar_ray = arousal_lines('Ray2015', ['Artefact'])
check('1.19c', "Arousal excluded, or Ray2015: neither line",
      ar_ex is not None and ar_ray is not None
      and not any(ln.startswith('WARNING:')
                  or ln == tg.AROUSAL_THRESHOLD_GUI_HINT
                  for ln in ar_ex + ar_ray), repr((ar_ex, ar_ray)))


def mixed_db(name, cz_run):
    """Spindles on Cz (run ``cz_run``) and C4 (run r_new, Artefact)."""
    db = os.path.join(TMP, name)
    ParalSWA(None, None, log_level=logging.CRITICAL
             ).initialize_sqlite_database(db)
    conn = tw_dbwrite.open_write_connection(db)
    try:
        tw_dbwrite.ensure_direct_write_schema(conn)
        for rid, rs in (('r_old', ['Artefact', 'Arousal', 'Move']),
                        ('r_new', ['Artefact'])):
            tw_dbwrite.record_run(conn, rid, 'spindle', 'Moelle2011', 'c',
                                  json.dumps({'frequency': [11.0, 16.0]}),
                                  'None', 'normal', 'NREM2', subject='sub-M',
                                  reject_types=rs)
        for ch, rid in (('Cz', cz_run), ('C4', 'r_new')):
            for t0 in (10.0, 40.0):
                conn.execute(
                    "INSERT INTO events (uuid, event_type, channel, "
                    "start_time, end_time, duration, stage, method, "
                    "freq_lower, freq_upper, run_id) "
                    "VALUES (?,?,?,?,?,?,?,?,?,?,?)",
                    (tw_dbwrite.event_uuid5('spindle', ch, t0, 'Moelle2011',
                                            11.0, 16.0, 'NREM2'),
                     'spindle', ch, t0, t0 + 1.0, 1.0, 'NREM2',
                     'Moelle2011', 11.0, 16.0, rid))
        tw_dbwrite.record_analysed_time(conn, 'sub-M', 'NREM2', 600.0,
                                        reject_types=['Artefact'])
        conn.commit()
    finally:
        conn.close()
    return db


def density_lines(db):
    clear_panel(hw)
    tw_density.event_density(db, event_type='spindle', method='Moelle2011',
                             stage=['NREM2'], reject_types=['Artefact'],
                             missing='nan')
    return panel(hw)


mx = density_lines(mixed_db('mixed_density.db', 'r_old'))
mx_ix = [i for i, ln in enumerate(mx)
         if ln.startswith("WARNING: This read uses the denominator")]
check('1.19d', "density over two exclusion sets: the library's WARNING line, "
      "then MIXED_SETS_GUI_HINT on the next line, each once",
      len(mx_ix) == 1 and mx.count(tg.MIXED_SETS_GUI_HINT) == 1
      and mx[mx_ix[0] + 1:mx_ix[0] + 2] == [tg.MIXED_SETS_GUI_HINT],
      repr(mx))
one = density_lines(mixed_db('single_density.db', 'r_new'))
check('1.19d', "single-set scope: neither line",
      not any(ln.startswith("WARNING: This read uses the denominator")
              or ln == tg.MIXED_SETS_GUI_HINT for ln in one), repr(one))
close_tg(hw)


# GUILogHandler.emit never raises into the code that logged, and writes the
# follow-up only for a WARNING-or-above record from the library's logger tree.
# Each probe logger has its own handler and does not propagate, so the
# window's handler on 'turtlewave_hdEEG' is not involved.
import io                                                     # noqa: E402


def probe(name, signal_fn):
    lg = logging.getLogger(name)
    lg.propagate = False
    lg.setLevel(logging.DEBUG)
    for old in list(lg.handlers):
        lg.removeHandler(old)
    h = tg.GUILogHandler(signal_fn)
    lg.addHandler(h)
    return lg, h


def logs_quietly(call, stderr=None):
    """``(raised, stderr text)``: ``call()`` with stderr captured."""
    saved, buf = sys.stderr, (stderr if stderr is not None else io.StringIO())
    sys.stderr = buf
    try:
        call()
        raised = None
    except Exception as e:                    # what emit must never let out
        raised = f"{type(e).__name__}: {e}"
    finally:
        sys.stderr = saved
    return raised, (buf.getvalue() if not buf.closed else '')


got = []
plg, ph = probe('turtlewave_hdEEG.probe480', got.append)
raised, err = logs_quietly(lambda: plg.warning("%d spindles", "x"))
plg.warning("after the malformed call")
check('1.19c', "a malformed library log call does not raise out of "
      "logger.warning; one 'Logging error' report on stderr; the handler "
      "still writes the next record",
      raised is None and err.count('--- Logging error ---') == 1
      and got == ["WARNING: after the malformed call"],
      repr((raised, got, err[:80])))


def _deleted_widget(_msg):
    raise RuntimeError(
        'wrapped C/C++ object of type QTextEdit has been deleted')


got = []
ph.signal_fn = _deleted_widget
raised, err = logs_quietly(lambda: plg.warning("widget gone"))
closed = io.StringIO()
closed.close()
raised_closed, _ = logs_quietly(lambda: plg.warning("stderr closed too"),
                                stderr=closed)
ph.signal_fn = got.append
plg.warning("widget back")
check('1.19c', "a raising signal function does not raise out of "
      "logger.warning (nor with stderr closed); the handler still writes the "
      "next record",
      raised is None and raised_closed is None
      and err.count('--- Logging error ---') == 1
      and got == ["WARNING: widget back"],
      repr((raised, raised_closed, got, err[:80])))


def warn_arousals_in_whole_signal_threshold(lg, level):
    """Same name as the library function, so LogRecord.funcName matches."""
    lg.log(level, "probe")


def _warn_mixed_reject_sets(lg, level):
    lg.log(level, "probe")


fu = {}
for lname in ('turtlewave_hdEEG.probe480', 'turtlewave_hdEEG',
              'other_pkg.utils', 'turtlewave_hdEEG_other'):
    for lvl in (logging.INFO, logging.WARNING):
        for fn in (warn_arousals_in_whole_signal_threshold,
                   _warn_mixed_reject_sets):
            got = []
            plg2, _ = probe(lname, got.append)
            fn(plg2, lvl)
            fu[(lname, logging.getLevelName(lvl), fn.__name__)] = \
                [ln for ln in got if ln in (tg.AROUSAL_THRESHOLD_GUI_HINT,
                                            tg.MIXED_SETS_GUI_HINT)]
fu_neg = {k: v for k, v in fu.items()
          if k[1] == 'INFO' or not (k[0] == 'turtlewave_hdEEG'
                                    or k[0].startswith('turtlewave_hdEEG.'))}
check('1.19c', "matching funcName: an INFO record from the library tree, and "
      "a WARNING from a logger outside it, write no follow-up",
      len(fu_neg) == 12 and all(v == [] for v in fu_neg.values()),
      repr({k: v for k, v in fu_neg.items() if v}))
check('1.19c', "control: a WARNING from the library tree in a matching "
      "function writes its follow-up once",
      all(fu[(ln, 'WARNING', fn)] == [hint]
          for ln in ('turtlewave_hdEEG.probe480', 'turtlewave_hdEEG')
          for fn, hint in (('warn_arousals_in_whole_signal_threshold',
                            tg.AROUSAL_THRESHOLD_GUI_HINT),
                           ('_warn_mixed_reject_sets',
                            tg.MIXED_SETS_GUI_HINT))),
      repr({k: len(v) for k, v in fu.items() if k not in fu_neg}))


# =========================================================================== 2
say("\n== 2. Version label in the review GUI")
rwin = rg.EventReviewGUI()
rwin.show()
app.processEvents()
sb = rwin.status_bar
lbl = rwin.version_label
others = [w for w in sb.findChildren(QtWidgets.QWidget)
          if w.parent() is sb and w.isVisible() and w is not lbl
          and not isinstance(w, QtWidgets.QSizeGrip)]
check('2.1', "rightmost status-bar segment is a QLabel 'v' + __version__ "
      "with the tooltip",
      isinstance(lbl, QtWidgets.QLabel)
      and lbl.text() == 'v' + turtlewave_hdEEG.__version__
      and lbl.toolTip() == 'TurtleWave hdEEG version'
      and all(lbl.geometry().x() > w.geometry().x() for w in others),
      repr((lbl and lbl.text(), lbl and lbl.geometry().x(),
            [(type(w).__name__, w.geometry().x())
                                 for w in others])))
about = []
_real_about = QtWidgets.QMessageBox.about
QtWidgets.QMessageBox.about = staticmethod(
    lambda parent, title, text: about.append(text))


def trigger_about(w):
    for a in w.menuBar().actions():
        for b in (a.menu().actions() if a.menu() else []):
            if b.text() == 'About':
                b.trigger()


trigger_about(rwin)
check('2.1', "About text with the version line",
      about[-1:] == ['TurtleWave hdEEG · Event Review\nVersion '
                     f'{turtlewave_hdEEG.__version__}\n\nDocumentation: '
                     'https://turtlewave-hdeeg.readthedocs.io/en/latest/'],
      repr(about))
rwin.close()
_real_version = rg.turtlewave_version
rg.turtlewave_version = lambda: ''
rwin2 = rg.EventReviewGUI()
trigger_about(rwin2)
check('2.2', "version unknown: no version label, no Version line",
      rwin2.version_label is None
      and not any(re.fullmatch(r'v\d.*', w.text())
                  for w in rwin2.status_bar.findChildren(QtWidgets.QLabel))
      and about[-1] == ('TurtleWave hdEEG · Event Review\n\nDocumentation: '
                        'https://turtlewave-hdeeg.readthedocs.io/en/latest/'),
      repr(about[-1:]))
rg.turtlewave_version = _real_version
QtWidgets.QMessageBox.about = _real_about
rwin2.close()
src = open(os.path.join(ROOT, 'frontend', 'event_review.py'),
           encoding='utf-8').read()
check('2.3', "frontend/event_review.py imports no Qt",
      not re.search(r'^\s*(from|import)\s+PyQt5', src, re.M))
check('2.x', "both GUIs use the one turtlewave_version (event_review)",
      tg.turtlewave_version is er.turtlewave_version
      and _real_version is er.turtlewave_version)

# =========================================================================== 3
say("\n== 3. One tooltip for all marks on a channel")
THREE = "\n".join([er.MARK_INTERP_LINE, er.MARK_EXCLUDED_LINE,
                   er.MARK_QUEUED_LINE])
check('3.1', "(True, True, True) is the three lines in order; (False,)*3 is "
      "''; (False, True, False) is the excluded line",
      er.channel_marks_tooltip(True, True, True) == THREE
      and er.channel_marks_tooltip(False, False, False) == ''
      and er.channel_marks_tooltip(False, True, False)
      == er.MARK_EXCLUDED_LINE)
check('3.1', "line texts verbatim", (
    er.MARK_INTERP_LINE, er.MARK_EXCLUDED_LINE, er.MARK_QUEUED_LINE) == (
    "~  Interpolated: its signal was rebuilt from neighbouring channels by "
    "the cleaning pipeline, not recorded.",
    "⚑  Excluded: left out of review samples, the re-run export, the flag "
    "statistics and the topography. Its events and density are not changed.",
    "↻  Queued for re-detection: File ▸ Export re-run package… writes it to "
    "the re-run list."))
check('3.x', "INTERPOLATED_TOOLTIP and INTERP_LEGEND_TIP are the line "
      "without '~  '", rg.INTERPOLATED_TOOLTIP == er.MARK_INTERP_LINE[3:]
      and rg.INTERP_LEGEND_TIP == er.MARK_INTERP_LINE[3:])
check('3.x', "EXCLUDE_TIP ends without 'in 4.6.0'", rg.EXCLUDE_TIP.endswith(
    "Event density and exported events are not changed. Click again to "
    "include it."))

CH = ['Fz', 'F3', 'Cz', 'C3', 'Pz', 'P3']
P3 = os.path.join(TMP, 'marks.db')
con = fx.open_schema(P3)
fx.add_run(con, 'run-m')
for i, ch in enumerate(CH):
    rows, _ = fx.make_rows(ch, 30, 'run-m', np.random.default_rng(i),
                           t0=1000.0 * i)
    fx.insert_rows(con, rows)
con.commit()
con.close()


def review_window(path):
    w = rg.EventReviewGUI()
    w.db = rg.EventDatabase(path)
    w.qc_widget.evt_combo.blockSignals(True)
    w.qc_widget.evt_combo.setCurrentText('spindle')
    w.qc_widget.evt_combo.blockSignals(False)
    w._ask_reviewer_name = lambda prefill: ('TK', True)
    w.set_reviewer_name('TK')
    w.refresh_qc_dashboard()
    w.wait_population()
    app.processEvents()
    return w


mw = review_window(P3)
mw.load_channels()
mw._eeg_channel_info = lambda: (CH, {}, {'Fz'})
mw.db.set_channel_verdict('Fz', 'spindle', 'drop')
mw.on_qc_add_redetect('Fz')
app.processEvents()


def dock_tip(w, ch):
    lst = w.channel_list
    for i in range(lst.count()):
        if lst.item(i).data(Qt.UserRole) == ch:
            return lst.item(i).toolTip()


def qc_tip(w, ch, key):
    m = w.qc_widget.model
    for r in range(m.rowCount()):
        if m.channel_at(r) == ch:
            v = m.data(m.index(r, rg._QC_COL_INDEX[key]), Qt.ToolTipRole)
            return v if isinstance(v, str) else ''


check('3.2', "interpolated + excluded + queued: dock item and QC Status "
      "tooltips are the three lines",
      dock_tip(mw, 'Fz') == THREE and qc_tip(mw, 'Fz', 'verdict') == THREE,
      repr((dock_tip(mw, 'Fz'), qc_tip(mw, 'Fz', 'verdict'))))
check('3.2', "interpolated channel: QC Channel cell carries the same text",
      qc_tip(mw, 'Fz', 'channel') == THREE)
check('3.2', "a channel with no mark: empty tooltip in the dock, the Status "
      "and the Channel cell",
      dock_tip(mw, 'Cz') == '' and qc_tip(mw, 'Cz', 'verdict') == ''
      and qc_tip(mw, 'Cz', 'channel') == '',
      repr((dock_tip(mw, 'Cz'), qc_tip(mw, 'Cz', 'verdict'))))
mw.close()
hits = [ln for ln in open(os.path.join(ROOT, 'frontend', 'eeg_review_gui.py'),
                          encoding='utf-8') if 'in 4.6.0' in ln]
check('3.3', "no 'in 4.6.0' in frontend/eeg_review_gui.py", hits == [],
      repr(hits))

# =========================================================================== 4
say("\n== 4. Small fixes from the 4.7.0 checks")


def pick(path):
    QtWidgets.QFileDialog.getOpenFileName = staticmethod(
        lambda *a, **k: (path, ''))


P4A = os.path.join(TMP, 'spindle_only.db')
shutil.copy(P3, P4A)
aw = rg.EventReviewGUI()
aw._ask_reviewer_name = lambda prefill: ('TK', True)
pick(P4A)
aw.open_database()
app.processEvents()
check('4a.1', "spindle-only database opens on spindle in the QC combo, the "
      "Epochs panel and the detail dock",
      aw.qc_widget.current_event_type() == 'spindle'
      and aw.epochs_panel._event_type == 'spindle'
      and aw.detail_dock_w._event_type == 'spindle',
      repr((aw.qc_widget.current_event_type(), aw.epochs_panel._event_type,
            aw.detail_dock_w._event_type)))
aw.close()

check('4c.1', "no database: Resume, Exit and Precision report disabled "
      "without opening the menu",
      not rwin.act_resume_sample.isEnabled()
      and not rwin.act_exit_sample.isEnabled()
      and not rwin.act_precision_report.isEnabled())


def sample_tables(path):
    con = sqlite3.connect(path)
    try:
        return sorted(r[0] for r in con.execute(
            "SELECT name FROM sqlite_master WHERE type='table' AND name LIKE "
            "'review_sample%'"))
    finally:
        con.close()


def sha(path):
    h = hashlib.sha256()
    for p in (path, path + '-wal'):
        if os.path.exists(p):
            h.update(open(p, 'rb').read())
    return h.hexdigest()


P4B = os.path.join(TMP, 'draw.db')
shutil.copy(P3, P4B)
bw = review_window(P4B)
bw.on_qc_drill('Fz', switch_tab=True)
app.processEvents()
tables0, sha0 = sample_tables(P4B), sha(P4B)
bw._exec_dialog = lambda dlg: QtWidgets.QDialog.Rejected
bw._open_draw_dialog()
app.processEvents()
check('4b.1', "Draw dialog then Cancel: no review_sample* table, file "
      "unchanged", tables0 == [] and sample_tables(P4B) == []
      and sha(P4B) == sha0, repr((tables0, sample_tables(P4B))))


def drive(dlg, size=40, seed=7):
    dlg.size_spin.setValue(size)
    dlg.seed_spin.setValue(seed)
    dlg.refresh_preview()
    return QtWidgets.QDialog.Accepted


bw._exec_dialog = drive
bw._open_draw_dialog()
app.processEvents()
n_rows = (sqlite3.connect(P4B).execute(
    "SELECT COUNT(*) FROM review_samples").fetchone()[0]
    if 'review_samples' in sample_tables(P4B) else 0)
check('4b.2', "Draw: the tables exist and the sample is drawn",
      {'review_sample_designs', 'review_samples'} <= set(sample_tables(P4B))
      and bw._sample is not None and n_rows == 40, repr(n_rows))
check('4c.1', "after drawing (sample active): Resume disabled, Exit enabled",
      bw._sample_active and not bw.act_resume_sample.isEnabled()
      and bw.act_exit_sample.isEnabled()
      and bw.act_precision_report.isEnabled())
bw._exit_sample()
check('4c.1', "after Exit: Resume enabled, Exit disabled",
      bw.act_resume_sample.isEnabled() and not bw.act_exit_sample.isEnabled())
bw.close()

# 4d, the GUI half: the heading over a "no event can be sampled" refusal
old_msg = ("No in-scope events in {'event_type': 'spindle'}: every event fell "
           "outside the five scalp regions ({'region:other': 412}).")
new_msg = ("None of the 412 events of spindles · Moelle2011 11–16 Hz can be "
           "sampled: 412 on channels outside the five scalp regions. The "
           "sample needs events on frontal, central, parietal, temporal or "
           "occipital channels in NREM2 or NREM3.")
import frontend.review_sample_widgets as rsw                 # noqa: E402
d1 = rsw.DrawSampleDialog('sub-fx', 'x', None, error=old_msg)
d2 = rsw.DrawSampleDialog('sub-fx', 'x', None,
                          error='This sample was drawn on another run.')


def raising(size, seed):
    raise ValueError(new_msg)


d3 = rsw.DrawSampleDialog('sub-fx', 'x', raising)
check('4d', "heading 'No events to sample' over the no-events refusal "
      "(current and 4.8.0 library wording), not over other refusals",
      d1.error_title.isVisibleTo(d1) and d3.error_title.isVisibleTo(d3)
      and d1.error_title.text() == 'No events to sample'
      and not d2.error_title.isVisibleTo(d2) and d3.error.text() == new_msg)
# 4d.1: the real library refusal for a scope whose events are all on Nz
P4D = os.path.join(TMP, 'nz.db')
con = fx.open_schema(P4D)
fx.add_run(con, 'run-nz')
rows, _ = fx.make_rows('Nz', 30, 'run-nz', np.random.default_rng(11))
fx.insert_rows(con, rows)
con.commit()
con.close()
dw = review_window(P4D)
dw.on_qc_drill('Nz', switch_tab=True)
app.processEvents()
seen_dlg = []


def keep(dlg):
    seen_dlg.append(dlg)
    return QtWidgets.QDialog.Rejected


dw._exec_dialog = keep
dw._open_draw_dialog()
dd = seen_dlg[-1] if seen_dlg else None
etxt = dd.error.text() if dd is not None else ''
NSE = getattr(sr._rs(), 'NoSampleableEventsError', None)
check('4d.1', "scope all on Nz: the dialog error text contains 'can be "
      "sampled:' and no '{', '}' or \"'\"; heading 'No events to sample'",
      dd is not None and 'can be sampled:' in etxt
      and not any(c in etxt for c in "{}'")
      and dd.error_title.isVisibleTo(dd), repr(etxt))
if NSE is not None:
    typed = NSE('a refusal reworded later', n_population=3,
                out_of_scope={'region:other': 3}, montage=None)
    check('4d', "the refusal is recognised by type "
          "(NoSampleableEventsError) even without the phrase; a plain "
          "ValueError without it is not",
          sr.is_no_events_error(typed)
          and not sr.is_no_events_error(ValueError('a refusal reworded '
                                                   'later'))
          and sr.is_no_events_error(ValueError('x can be sampled: y')))
else:
    NOT_RUN.append("4d type check: the library has no "
                   "NoSampleableEventsError")
dw.close()

# 4e.1: library region_map on part of a 256 net
from turtlewave_hdEEG.utils import region_map                 # noqa: E402
NET = [f'E{i}' for i in range(1, 257)]
try:
    rm = region_map(['E85', 'E110', 'E111'], recording_channels=NET)
    check('4e.1', "region_map(['E85','E110','E111'], recording_channels="
          "E1..E256): E85 central, E110 parietal",
          rm.get('E85') == 'central' and rm.get('E110') == 'parietal',
          repr(rm))
except TypeError as e:
    check('4e.1', "region_map takes recording_channels", False, repr(e))

# 4e.2: Draw dialog on a database with only E85, E110, E111 events and a
# 256-channel EEG loaded; the draw gets the preview's channel list
P4E = os.path.join(TMP, 'egi_part.db')
con = fx.open_schema(P4E)
fx.add_run(con, 'run-e')
for i, ch in enumerate(['E85', 'E110', 'E111']):
    rows, _ = fx.make_rows(ch, 40, 'run-e', np.random.default_rng(20 + i),
                           t0=1000.0 * i)
    fx.insert_rows(con, rows)
con.commit()
con.close()
import functools                                              # noqa: E402
_rsm = sr._rs()
lib_seen = {}


def _spy(name):
    real = getattr(_rsm, name)

    @functools.wraps(real)
    def wrapper(*a, **k):
        lib_seen.setdefault(name, []).append(k.get('recording_channels'))
        return real(*a, **k)
    return real, wrapper


_spied = {}
for _n in ('prepare_population', 'preview_allocation', 'draw_review_sample'):
    _spied[_n], _w = _spy(_n)
    setattr(_rsm, _n, _w)
try:
    ew = review_window(P4E)
    ew._eeg_channel_info = lambda: (list(NET), None, set())
    ew.on_qc_drill('E85', switch_tab=True)
    app.processEvents()
    cells = {}

    def read_preview(dlg):
        dlg.size_spin.setValue(40)
        dlg.seed_spin.setValue(3)
        dlg.refresh_preview()
        for r in range(dlg.table.rowCount()):
            g = dlg.table.item(r, 0)
            n = dlg.table.item(r, 1)
            if g is not None and n is not None:
                cells[g.text()] = n.text()
        seen_dlg.append(dlg)
        return QtWidgets.QDialog.Accepted

    ew._exec_dialog = read_preview
    ew._open_draw_dialog()
    app.processEvents()

    def n_of(region):
        return sum(int(v.replace(' ', '')) for k, v in cells.items()
                   if k.startswith(region + ' ·'))

    lists = [x for v in lib_seen.values() for x in v]
    check('4e.2', "256-channel EEG loaded, events on E85/E110/E111 only: "
          "the preview has non-zero central and parietal cells",
          n_of('central') > 0 and n_of('parietal') > 0, repr(cells))
    check('4e.2', "prepare_population, preview_allocation (when called "
          "without a prepared population) and draw_review_sample all get "
          "the same 256-channel list; the sample is drawn",
          lib_seen.get('prepare_population') == [NET]
          and lib_seen.get('draw_review_sample') == [NET]
          and all(x == NET for x in lib_seen.get('preview_allocation', [])
                  if x is not None)
          and ew._sample is not None,
          repr({k: [None if x is None else len(x) for x in v]
                for k, v in lib_seen.items()}))
    ew._eeg_channel_info = lambda: ([], None, set())
    check('4e', "no EEG loaded: the recording list falls back to every "
          "channel in the database; no database gives None",
          ew._recording_channels() == ['E110', 'E111', 'E85'])
    ew.close()
finally:
    for _n, _f in _spied.items():
        setattr(_rsm, _n, _f)
nw = rg.EventReviewGUI()
check('4e', "no EEG and no database: recording channels None",
      nw._recording_channels() is None)
nw.close()
check('4e', "an older library without recording_channels is called "
      "without it", sr.channels_kw(lambda conn, scope=None: 0, NET) == {}
      and sr.channels_kw(lambda conn, **kw: 0, NET)
      == {'recording_channels': NET}
      and sr.channels_kw(lambda conn, recording_channels=None: 0, None)
      == {})

# 4f.1: the density scoring_changed warning caps its channel list at 12
import logging                                                # noqa: E402
from turtlewave_hdEEG import density as _density             # noqa: E402
if not hasattr(_density, '_scoring_changed_identities'):
    NOT_RUN.append("4f.1: density._scoring_changed_identities not found")
else:
    fcon = sqlite3.connect(':memory:')
    fcon.executescript(
        "CREATE TABLE analysed_time (subject TEXT, reject_types TEXT, "
        "annotation_hash TEXT, stage TEXT);"
        "CREATE TABLE detection_runs (run_id TEXT, annotation_hash TEXT);"
        "CREATE TABLE events (channel TEXT, run_id TEXT, event_type TEXT, "
        "method TEXT, stage TEXT);")
    fcon.execute("INSERT INTO analysed_time VALUES "
                 "('sub-fx', 'Artefact', 'new', 'NREM2')")
    fcon.execute("INSERT INTO detection_runs VALUES ('r-old', 'old')")
    names40 = [f'C{i:02d}' for i in range(1, 41)]
    fcon.executemany("INSERT INTO events VALUES (?, 'r-old', 'spindle', "
                     "'Moelle2011', 'NREM2')", [(c,) for c in names40])
    warned = []

    class _Grab(logging.Handler):
        def emit(self, record):
            warned.append(record.getMessage())

    flog = logging.getLogger('tw_gui_480_4f')
    flog.propagate = False
    flog.addHandler(_Grab())
    _density._scoring_changed_identities(
        fcon, 'sub-fx', 'Artefact', [], [],
        {('spindle', 'Moelle2011'): ['NREM2']}, flog)
    fcon.close()
    msg = warned[0] if warned else ''
    m = re.search(r'\(channels (.*?)\)', msg)
    listed = m.group(1) if m else ''
    shown = re.findall(r'\bC\d\d\b', listed)
    check('4f.1', "a warning built for 40 channels names exactly 12 and ends "
          "its list with 'and 28 more'",
          len(shown) == 12 and listed.endswith('and 28 more'),
          repr(listed))

# 4.x: a run's recorded empty exclusion set is honoured by the figure
# recomputation; only an unrecorded set falls back to Artefact, Arousal
check('4.x', "run_reject_types: column '' is [], params [] is [], column "
      "beats params, booleans read exactly, nothing recorded is None",
      er.run_reject_types({'reject_types': '', 'params': {}}) == []
      and er.run_reject_types({'reject_types': None,
                               'params': {'reject_types': []}}) == []
      and er.run_reject_types({'reject_types': 'Arousal,Artefact,Move',
                               'params': {'reject_types': ['Artefact']}})
      == ['Arousal', 'Artefact', 'Move']
      and er.run_reject_types({'reject_artifacts': 1,
                               'reject_arousals': 0}) == ['Artefact']
      and er.run_reject_types({'params': {}}) is None
      and er.run_reject_types(None) is None)

from turtlewave_hdEEG import event_metrics as _em            # noqa: E402
asked, got_rej = [], []


class _Ann:
    def get_events(self, name=None):
        asked.append(name)
        return [{'start': 12.0, 'end': 13.0}]


class _Fig:
    def as_dict(self):
        return {}


_real_ef = _em.event_figures


def _fake_ef(*a, **k):
    got_rej.append(k.get('reject_intervals'))
    return _Fig()


_em.event_figures = _fake_ef
xw = rg.EventReviewGUI()
try:
    xw.annotations = _Ann()
    xw._eeg_channel_info = lambda: (['Cz'], None, set())
    sf_ = 100.0
    ts_ = np.arange(0, 30, 1 / sf_)
    xw._read_eeg_channels = lambda chans, a, b: (
        ts_, np.zeros((1, len(ts_))), sf_, ['Cz'])
    row = {'start_time': 10.0, 'end_time': 11.0, 'channel': 'Cz',
           'run_id': 'r', 'uuid': 'u', 'freq_lower': 11.0,
           'freq_upper': 16.0, 'method': 'Moelle2011'}
    out = []
    for run_ in ({'reject_types': '', 'params': {}},
                 {'reject_types': None, 'params': {}},
                 {'reject_types': 'Arousal,Artefact,Move', 'params': {}}):
        del asked[:]
        del got_rej[:]
        xw._compute_figures(row, run_)
        out.append((list(asked), got_rej[-1] if got_rej else 'not called'))
    check('4.x', "_compute_figures: recorded empty set asks for no "
          "annotation events and passes no reject intervals; nothing "
          "recorded uses Artefact, Arousal (pre-4.4.0); a recorded set is "
          "used as recorded",
          out == [([], None),
                  (['Artefact', 'Arousal'], [(12.0, 13.0), (12.0, 13.0)]),
                  (['Arousal', 'Artefact', 'Move'],
                   [(12.0, 13.0)] * 3)], repr(out))
finally:
    _em.event_figures = _real_ef
    xw.close()

say("\n" + "=" * 78)
check('settings', "the real review-GUI preferences file was not touched",
      *gui_settings_guard.untouched())
say(f"{CHECKS[0] - len(FAILURES)}/{CHECKS[0]} checks passed")
for f in FAILURES:
    say("  FAILED: " + f)
for n in NOT_RUN:
    say("  NOT RUN: " + n)
say("=" * 78)
shutil.rmtree(TMP, ignore_errors=True)

if __name__ == "__main__":
    sys.exit(1 if FAILURES else 0)
