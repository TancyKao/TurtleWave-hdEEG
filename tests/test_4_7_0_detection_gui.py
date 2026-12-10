#!/usr/bin/env python3
"""Headless checks: the detection GUI half of the 4.7.0 first slice.

Acceptance criteria of ``_scratch/4_7_0_message_spec.md`` items 1 (database
belongs to another recording, incl. the two-databases case; since the
side-by-side decision a folder holding only other recordings' databases is
not a conflict, check 1.4), 3 (Output
Directory inside a re-run snapshot) and 5 (version label and About).

Run with:
    QT_QPA_PLATFORM=offscreen python tests/test_4_7_0_detection_gui.py

TurtleWaveGUI.__init__ reassigns sys.stdout to its log widget, so the real
stdout is captured before any window is built and every report goes there.
"""
import os
import shutil
import sqlite3
import sys
import tempfile

REAL_STDOUT = sys.stdout          # captured BEFORE any TurtleWaveGUI exists

import faulthandler                                          # noqa: E402
import traceback                                             # noqa: E402

faulthandler.enable(file=sys.__stderr__)


def _report_uncaught(etype, value, tb):
    print(''.join(traceback.format_exception(etype, value, tb)),
          file=REAL_STDOUT, flush=True)
    sys.exit(1)


sys.excepthook = _report_uncaught


def say(*a):
    print(*a, file=REAL_STDOUT, flush=True)


FAILURES = []
CHECKS = [0]


def check(item, label, ok, detail=""):
    CHECKS[0] += 1
    say(f"  [{'PASS' if ok else 'FAIL'}] ({item}) {label}"
        + (f"  -> {detail}" if detail else ""))
    if not ok:
        FAILURES.append(f"({item}) {label}: {detail}")


os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, HERE)
import gui_settings_guard                                    # noqa: E402
gui_settings_guard.isolate()   # before any frontend import
from PyQt5 import QtWidgets                                   # noqa: E402
import frontend                                               # noqa: E402
import frontend.turtlewave_gui as tg                          # noqa: E402
import turtlewave_hdEEG                                       # noqa: E402
from turtlewave_hdEEG import dbwrite                          # noqa: E402
from frontend.event_review import fmt_recording               # noqa: E402

app = QtWidgets.QApplication.instance() or QtWidgets.QApplication(sys.argv)
TMP = tempfile.mkdtemp(prefix='tw_470_det_')


def title_ok(seen_title, expected):
    """macOS shows no title on a QMessageBox and windowTitle() reads ''."""
    return seen_title == expected or (sys.platform == 'darwin'
                                      and seen_title == '')


class Starts:
    """Stand-in for threading.Thread that records start() and runs nothing."""
    n = 0

    def __init__(self, *a, **k):
        self.daemon = False

    def start(self):
        Starts.n += 1


tg.threading.Thread = Starts


class DS:
    """A loaded dataset as far as the identity check reads it."""

    def __init__(self, path, n, s_freq=100.0):
        self.filename = path
        self.header = {'n_samples': n, 's_freq': s_freq, 'start_time': None}


def driver(log, choice):
    def run(box):
        log.append({
            'title': box.windowTitle(), 'text': box.text(),
            'info': box.informativeText(), 'detail': box.detailedText(),
            'icon': box.icon(),
            'buttons': [b.text() for b in box.buttons()],
            'default': (box.defaultButton().text()
                        if box.defaultButton() is not None else None)})
        for b in box.buttons():
            if b.text() == choice:
                b.click()
                break
        return 0
    return run


def make_db(path, identity=None):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    con = sqlite3.connect(path)
    con.execute("CREATE TABLE events (uuid TEXT PRIMARY KEY, channel TEXT)")
    if identity:
        dbwrite.stamp_recording_identity(con, identity)
    con.commit()
    con.close()


def meta_rows(path):
    con = sqlite3.connect(path)
    try:
        return con.execute("SELECT key, value FROM db_meta WHERE key LIKE "
                           "'recording_%' ORDER BY key").fetchall()
    except sqlite3.Error:
        return []
    finally:
        con.close()


def pick_dir(path):
    tg.QFileDialog.getExistingDirectory = staticmethod(lambda *a, **k: path)


def new_window():
    w = tg.TurtleWaveGUI()
    w._logs = []
    w.write_log = lambda message, _l=w._logs: _l.append(str(message))
    return w


say("=" * 78)
say("Headless: detection GUI, 4.7.0 first slice")
say("=" * 78)

# ===================================================================== item 5
say("\n== 5. Version label and About")
win = new_window()
win.show()
app.processEvents()
ver = turtlewave_hdEEG.__version__
lbl = win.version_label
sb = win.statusBar()
right = max((w.geometry().right() for w in sb.findChildren(QtWidgets.QWidget)
             if w.isVisible() and w.parent() is sb
             and not isinstance(w, QtWidgets.QSizeGrip)), default=None)
check('5a', "status-bar label reads v<version>, with its tooltip",
      lbl is not None and lbl.text() == f"v{ver}"
      and lbl.toolTip() == 'TurtleWave hdEEG version',
      repr(lbl.text() if lbl else None))
check('5b', "it is the rightmost item of the status bar",
      lbl is not None and lbl.geometry().right() == right,
      repr((lbl.geometry().right() if lbl else None, right)))
about = []
_about = tg.QMessageBox.about
tg.QMessageBox.about = staticmethod(lambda parent, title, text:
                                    about.append(text))
win.show_about()
check('5c', "About carries 'Version <version>' as its second line",
      about and about[-1].split('\n')[1] == f"Version {ver}"
      and about[-1].split('\n')[0] == 'TurtleWave hdEEG - Sleep Event '
                                      'Detection and Coupling Suite',
      repr(about[-1:]))
win.hide()
_v1, _v2 = turtlewave_hdEEG.__version__, frontend.__version__
turtlewave_hdEEG.__version__ = ''
frontend.__version__ = ''
try:
    w2 = new_window()
    w2.show_about()
    check('5d', "no version known: no label, no Version line",
          w2.version_label is None and 'Version' not in about[-1],
          repr(about[-1]))
    w2.hide()
finally:
    turtlewave_hdEEG.__version__, frontend.__version__ = _v1, _v2
    tg.QMessageBox.about = _about

# ===================================================================== item 1
say("\n== 1. Database belongs to another recording")
STORED = {'recording_file': 'rec.set', 'recording_n_samples': 1000,
          'recording_s_freq': 100.0}
R1 = os.path.join(TMP, 'R1')
DB1 = os.path.join(R1, 'wonambi', 'rec_neural_events.db')
make_db(DB1, STORED)
meta0 = meta_rows(DB1)
win = new_window()
win.output_dir = R1
win.output_dir_edit.setText(R1)
win.data_file_path = os.path.join(R1, 'rec.set')
win.dataset = DS(win.data_file_path, 1001)
log = []
win._exec_box = driver(log, 'Close')
win.finish_loading()
b = log[-1] if log else {}
info = tg.DB_MISMATCH_INFO.format(
    db_basename='rec_neural_events.db',
    stored=fmt_recording('rec.set', 1000, 100.0),
    current=fmt_recording('rec.set', 1001, 100.0))
check('1.1', "N vs N+1 samples after load: one warning with the spec "
      "title, text and informative text naming both recordings",
      len(log) == 1 and title_ok(b.get('title'), tg.DB_OTHER_TITLE)
      and b.get('text') == tg.DB_MISMATCH_TEXT and b.get('info') == info
      and 'rec_neural_events.db' in info and 'rec.set' in info
      and fmt_recording('rec.set', 1001, 100.0) in info
      and DB1 in b.get('detail', '') and win.data_file_path in b['detail']
      and b.get('default') == 'Choose output folder…'
      and set(b.get('buttons', [])) - {'Show Details...'}
      == {'Choose output folder…', 'Close'},
      repr(b))
check('1.1b', "status bar and log say why runs are blocked",
      win.statusBar().currentMessage() == tg.DB_BLOCKED_STATUS
      and any(DB1 in m and win.data_file_path in m for m in win._logs),
      repr(win.statusBar().currentMessage()))
log.clear()
Starts.n = 0
handlers = [('detect_sw_thread', ()), ('detect_spindles_thread', ()),
            ('run_pac_analysis_thread', ()),
            ('export_scope_csv', ('Spindle', 'spindle'))]
if win.KC_DETECTION_ENABLED:
    handlers.append(('detect_kc_thread', ()))
for name, args in handlers:
    getattr(win, name)(*args)
check('1.2', "each Run handler starts no thread and shows the dialog again",
      Starts.n == 0 and len(log) == len(handlers)
      and all(x['text'] == tg.DB_MISMATCH_TEXT for x in log),
      repr((Starts.n, len(log), [h for h, _ in handlers])))
raised = None
try:
    win.run_db_path()
except ValueError as e:
    raised = str(e)
check('1.2b', "run_db_path itself refuses (fallback for the worker thread)",
      raised is not None and 'rec.set' in raised, repr(raised))
check('1.6', "no recording_* key written by load or a blocked run",
      meta_rows(DB1) == meta0, repr(meta_rows(DB1)))

# Choose output folder… -> a folder with no database clears the block
R2 = os.path.join(TMP, 'R2')
os.makedirs(R2)
log.clear()
pick_dir(R2)
win._exec_box = driver(log, 'Choose output folder…')
win.check_db_identity(context='output')
check('1.3a', "Choose output folder… on a folder with no database clears "
      "the block (EEG stays loaded)", not win.db_blocked
      and win.output_dir == R2 and win.output_dir_edit.text() == R2
      and win.dataset is not None, repr((win.db_blocked, win.output_dir)))
check('1.3b', "a Run then resolves that folder's new database",
      win._db_run_gate() and win.run_db_path() == os.path.join(
          os.path.abspath(R2), 'wonambi', 'rec_neural_events.db'),
      repr(win.run_db_path()))
check('1d', "no database yet: the log says a new one will be created",
      any(m.startswith('A new database will be created for this recording: ')
          for m in win._logs), repr(win._logs[-3:]))
# a folder whose (legacy-named) database matches
R2b = os.path.join(TMP, 'R2b')
DB2b = os.path.join(R2b, 'wonambi', 'neural_events.db')
make_db(DB2b, dict(STORED, recording_n_samples=1001))
pick_dir(R2b)
log.clear()
win.browse_output_dir()
check('1.3c', "browse to a folder whose database matches: no dialog, "
      "runs go to its neural_events.db", not log and not win.db_blocked
      and win.run_db_path() == os.path.abspath(DB2b),
      repr((log, win.run_db_path())))

# Another recording's named database beside this one is not a conflict
# (4.7.0 decision: named databases of several recordings may sit side by
# side in one folder). This recording gets its own; no dialog.
R3 = os.path.join(TMP, 'R3')
OTHER3 = os.path.join(R3, 'wonambi', 'other_neural_events.db')
make_db(OTHER3)
other_meta = meta_rows(OTHER3)
win.output_dir = R3
log.clear()
win._exec_box = driver(log, 'Close')
gate = win._db_run_gate()
check('1.4', "folder with other_neural_events.db only: no dialog, run "
      "allowed into this recording's own rec_neural_events.db; the other "
      "database untouched",
      gate is True and not log and win.run_db_path() == os.path.join(
          os.path.abspath(R3), 'wonambi', 'rec_neural_events.db')
      and meta_rows(OTHER3) == other_meta,
      repr((gate, log, win.run_db_path())))
# both names for this recording
R4 = os.path.join(TMP, 'R4')
make_db(os.path.join(R4, 'wonambi', 'neural_events.db'))
make_db(os.path.join(R4, 'wonambi', 'rec_neural_events.db'))
win.output_dir = R4
log.clear()
gate = win._db_run_gate()
b = log[0] if log else {}
check('1.4b', "folder with neural_events.db and rec_neural_events.db: the "
      "two-databases dialog names both; run blocked",
      gate is False and b.get('text') == tg.DB_BOTH_TEXT
      and 'neural_events.db' in b.get('info', '')
      and 'rec_neural_events.db' in b.get('info', '')
      and win.statusBar().currentMessage() == tg.DB_BOTH_STATUS, repr(b))
check('C1', "two-databases dialog: 'Show folder' (default) and 'Close'; the "
      "spec's text, status and log line",
      set(b.get('buttons', [])) - {'Show Details...'} == {'Show folder',
                                                          'Close'}
      and b.get('default') == 'Show folder'
      and b.get('info') == tg.DB_BOTH_INFO.format(
          names='neural_events.db, rec_neural_events.db')
      and tg.DB_BOTH_INFO.endswith("Check which one holds your review "
                                   "decisions before you delete either.")
      and tg.DB_BOTH_STATUS == "Output folder holds two databases for this "
      "recording. Move one out of the folder before running detection."
      and any(m == tg.DB_BOTH_LOG.format(
          wonambi_dir=os.path.abspath(os.path.join(R4, 'wonambi')),
          set_path=win.data_file_path,
          names='neural_events.db, rec_neural_events.db')
          for m in win._logs), repr((b, win._logs[-2:])))
shown_dirs = []
win._show_folder = shown_dirs.append
win._exec_box = driver(log, 'Show folder')
win._db_run_gate()
check('C1b', "Show folder opens the wonambi folder and changes nothing",
      shown_dirs == [os.path.abspath(os.path.join(R4, 'wonambi'))]
      and win.output_dir == R4, repr(shown_dirs))
win._exec_box = driver(log, 'Close')
win.output_dir = R1
st = win.db_identity_state()
check('C2', "fallback mismatch message gives both recordings' lengths",
      st['kind'] == 'mismatch' and st['message'] == (
          f"{os.path.abspath(DB1)} was built from "
          f"{fmt_recording('rec.set', 1000, 100.0)}; this recording is "
          f"{fmt_recording('rec.set', 1001, 100.0)}. Its events cannot be "
          f"added to that database. Choose the output folder that belongs "
          f"to this recording."), repr(st['message']))
# C3: the 1a box is at least 560 px wide; each full fmt_recording line of a
# realistic night fits on one line of its informative text, in this font.
# Measured from the layout and the label's font metrics, never show(): a
# QMessageBox shown under Qt offscreen on Windows crashed CI (access
# violation in show), and the layout is what decides the width anyway.


def spacer_width(box):
    """Width the ``_min_width`` spacer reserves in the box's layout."""
    lay = box.layout()
    return max((lay.itemAt(i).spacerItem().sizeHint().width()
                for i in range(lay.count())
                if lay.itemAt(i).spacerItem() is not None), default=0)


box_seen = []


def keep_box(box):
    box_seen.append(box)
    for bt in box.buttons():
        if bt.text() == 'Close':
            bt.click()
    return 0


R1c = os.path.join(TMP, 'R1c')
make_db(os.path.join(R1c, 'wonambi', 'rec_neural_events.db'),
        {'recording_file': 'SUBJ07_BL.set',
         'recording_n_samples': 14155500, 'recording_s_freq': 500.0})
win.output_dir = R1c
win._exec_box = keep_box
win.check_db_identity(context='output')
mb = box_seen[-1] if box_seen else None
info_lbl = mb.findChild(QtWidgets.QLabel, 'qt_msgbox_informativelabel') \
    if mb else None
rec_lines = [ln for ln in info_lbl.text().split('\n') if 'samples' in ln] \
    if info_lbl else []
need = max((info_lbl.fontMetrics().horizontalAdvance(ln)
            for ln in rec_lines), default=None) if info_lbl else None
check('C3', "1a dialog is at least 560 px wide and each full fmt_recording "
      "line, here a 7 h 51 min night, fits on one line of its informative "
      "text",
      mb is not None and spacer_width(mb) >= 560 and len(rec_lines) == 2
      and '  built from SUBJ07_BL.set: 14,155,500 samples at 500 Hz '
          '(7 h 51 min)' in rec_lines
      and need is not None and need <= info_lbl.minimumWidth(),
      repr((spacer_width(mb) if mb else None,
            info_lbl.minimumWidth() if info_lbl else None, need,
            info_lbl.font().family() if info_lbl else None)))
win.output_dir = R1
win._exec_box = driver(log, 'Close')

# 1c: same length and rate, renamed file
R5 = os.path.join(TMP, 'R5')
DB5 = os.path.join(R5, 'wonambi', 'neural_events.db')
make_db(DB5, dict(STORED, recording_file='old.set',
                  recording_n_samples=1001))
win.output_dir = R5
log.clear()
win._logs.clear()
blocked = win.check_db_identity(context='load')
check('1.5', "renamed recording: no dialog; the log says it is treated as "
      "the same recording", not blocked and not log
      and any('treated as the same recording' in m and 'old.set' in m
              for m in win._logs), repr(win._logs))

# EEG Data File browsed or typed but not loaded (quality review, finding 1)
R6 = os.path.join(TMP, 'R6')
os.makedirs(R6)
A = os.path.join(TMP, 'A.set')
B = os.path.join(TMP, 'B.set')
win.output_dir = R6
win.dataset = DS(A, 1000)
win.loaded_data_path = A
win.data_file_edit.setText(A)
win.data_file_path = B                  # browse_data_file without Load
log.clear()
win._exec_box = driver(log, 'Close')
Starts.n = 0
gate = win._db_run_gate()
win.detect_sw_thread()
b = log[0] if log else {}
raised = None
try:
    win.run_db_path()
except ValueError as e:
    raised = str(e)
check('1.7', "browsed B.set without loading: Run is blocked with the "
      "not-loaded dialog; run_db_path refuses; no thread",
      gate is False and Starts.n == 0 and len(log) == 2
      and b.get('text') == tg.DATA_NOT_LOADED_TEXT
      and b.get('info') == tg.DATA_NOT_LOADED_INFO.format(
          loaded_basename='A.set', box_basename='B.set')
      and win.statusBar().currentMessage() == tg.DATA_NOT_LOADED_STATUS
      and raised is not None and not os.path.exists(
          os.path.join(R6, 'wonambi', 'B_neural_events.db')),
      repr((gate, Starts.n, b, raised)))
win.data_file_path = A
win.data_file_edit.setText(B)           # typed into the box, not loaded
log.clear()
check('1.7b', "a path typed into the box but not loaded also blocks",
      win._db_run_gate() is False and log
      and log[0]['text'] == tg.DATA_NOT_LOADED_TEXT, repr(log[:1]))
win.data_file_edit.setText(A)
log.clear()
ident = win._current_identity()
check('1.7c', "back on the loaded file: the run goes to A's database and "
      "the identity names A.set",
      win._db_run_gate() and not log
      and os.path.basename(win.run_db_path()) == 'A_neural_events.db'
      and ident['recording_file'] == 'A.set', repr((log, ident)))
win.hide()

# ===================================================================== item 3
say("\n== 3. Output Directory inside a re-run snapshot")
R = os.path.join(TMP, 'R')
SNAP = os.path.join(R, 'qc_backup', '20261019T101500Z')
os.makedirs(SNAP)
os.makedirs(os.path.join(R, 'wonambi'))
OLD = os.path.join(TMP, 'old_out')
os.makedirs(OLD)
win = new_window()
win.output_dir = OLD
win.output_dir_edit.setText(OLD)
log = []
win._exec_box = driver(log, 'Use recording folder')
pick_dir(SNAP)
win.browse_output_dir()
b = log[-1] if log else {}
check('3.1', "browse to R/qc_backup/<ts>: dialog offers R; accepting sets "
      "the attribute and the box to R",
      title_ok(b.get('title'), tg.SNAPSHOT_TITLE)
      and b.get('text') == tg.SNAPSHOT_TEXT
      and b.get('info') == tg.SNAPSHOT_INFO.format(recording_folder=R)
      and b.get('default') == 'Use recording folder'
      and win.output_dir == R and win.output_dir_edit.text() == R, repr(b))
win.output_dir = OLD
win.output_dir_edit.setText(OLD)
win._exec_box = driver(log, 'Cancel')
win.browse_output_dir()
check('3.2', "Cancel keeps the previous folder in the attribute and the box",
      win.output_dir == OLD and win.output_dir_edit.text() == OLD,
      repr((win.output_dir, win.output_dir_edit.text())))
LOOSE = os.path.join(TMP, 'loose')
os.makedirs(LOOSE)
open(os.path.join(LOOSE, 'rerun_sidecar.xml'), 'w').write('<x/>')
log.clear()
pick_dir(LOOSE)
win.browse_output_dir()
b = log[-1] if log else {}
check('3.3', "a folder holding rerun_sidecar.xml outside qc_backup: the "
      "critical variant, nothing changed",
      b.get('icon') == QtWidgets.QMessageBox.Critical
      and b.get('info') == tg.SNAPSHOT_NO_RECORDING_INFO
      and b.get('text') == tg.SNAPSHOT_TEXT
      and win.output_dir == OLD and win.output_dir_edit.text() == OLD,
      repr(b))
# load_data_thread reads the box before validating
SET = os.path.join(TMP, 'rec.set')
open(SET, 'w').write('x')
win.data_file_edit.setText(SET)
win.annot_file_edit.setText('')
win.output_dir = OLD
win.output_dir_edit.setText(SNAP)
log.clear()
Starts.n = 0
win._exec_box = driver(log, 'Cancel')
win.load_data_thread()
check('3.4', "load with the box on a snapshot and a valid old attribute: "
      "the snapshot is refused; Cancel starts no load",
      log and log[-1]['info'] == tg.SNAPSHOT_INFO.format(recording_folder=R)
      and Starts.n == 0 and win.output_dir == OLD
      and win.output_dir_edit.text() == OLD,
      repr((len(log), Starts.n, win.output_dir)))
log.clear()
win.output_dir_edit.setText(R)
win.annot_file_edit.setText(os.path.join(SNAP, 'rerun_sidecar.xml'))
win.load_data_thread()
check('3.5', "annotation file R/qc_backup/<ts>/rerun_sidecar.xml with "
      "output R: loads with no dialog", not log and Starts.n == 1
      and win.output_dir == R, repr((log, Starts.n)))
win.hide()

# ============================================================== Round 3
say("\n== R3.1 EEG Data File changed but not loaded: corrected strings")
src = open(tg.__file__, encoding='utf-8').read()
check('R3.1', "DATA_NOT_LOADED strings are the Round 3 text; no 'Load data' "
      "left in turtlewave_gui.py",
      tg.DATA_NOT_LOADED_TITLE == "EEG file not loaded"
      and tg.DATA_NOT_LOADED_TEXT == "The EEG Data File was changed but not "
      "loaded. Detection runs on the recording that is loaded, not on the "
      "new file."
      and tg.DATA_NOT_LOADED_INFO == "Loaded: {loaded_basename}\nEEG Data "
      "File: {box_basename}\n\nClick Load Data to load the new file, or set "
      "the EEG Data File back to {loaded_basename}."
      and tg.DATA_NOT_LOADED_STATUS == "EEG Data File changed but not "
      "loaded. Click Load Data before running detection."
      and tg.DATA_NOT_LOADED_LOG == "Blocked: the EEG Data File {box_path} "
      "is not the loaded recording {loaded_path}; click Load Data."
      and 'Load data' not in src)

say("\n== R3.2 Scoring changed since these events were detected")
import review_population_fixture as fx                       # noqa: E402
import numpy as np                                            # noqa: E402
from wonambi import Dataset as _WD                            # noqa: E402
from wonambi.attr.annotations import create_empty_annotations  # noqa: E402
from wonambi.ioeeg import write_edf as _wedf                  # noqa: E402
from wonambi.utils.simulate import create_data as _cdata      # noqa: E402
from turtlewave_hdEEG.utils import reject_key                 # noqa: E402
from turtlewave_hdEEG import CustomAnnotations                # noqa: E402

RS = os.path.join(TMP, 'RS')
os.makedirs(os.path.join(RS, 'wonambi'))
EDF = os.path.join(RS, 'rec.edf')
_wedf(_cdata(datatype='ChanTime', n_trial=1, s_freq=1.0, chan_name=['Cz'],
             time=(0, 120.0)), EDF)
XML = os.path.join(RS, 'rec.xml')
create_empty_annotations(XML, _WD(EDF))
_ann = CustomAnnotations(XML)
_ann.wonb_annot.add_rater('scorer', epoch_length=30)
for _k in range(4):
    _ann.wonb_annot.set_stage_for_epoch(_k * 30, 'NREM2', save=False)
_ann.wonb_annot.save()
CURRENT = dbwrite.scoring_hash(XML)
assert CURRENT is not None, 'the fixture scoring must hash'
_RealCustomAnnotations = tg.CustomAnnotations
rng = np.random.default_rng(3)


class Sync:
    """threading.Thread stand-in that runs the target at start()."""
    started = []

    def __init__(self, target=None, args=(), kwargs=None, **k):
        self.target, self.args, self.kwargs = target, args, kwargs or {}
        self.daemon = False

    def start(self):
        Sync.started.append(self.target.__name__)
        self.target(*self.args, **self.kwargs)


class _Stop(Exception):
    pass


captured = []


proc_annots = []      # the annotations each processor was built with


class FakeEvents:
    def __init__(self, *a, **k):
        proc_annots.append(k.get('annotations'))
        self.last_review_carryover = {'carried': 7, 'unmatched': 2,
                                      'near_miss': 0, 'failed_channels': []}

    def detect_spindles(self, **kw):
        captured.append(kw)
        raise _Stop('STOP')


def spindle_db(path, stale, fresh=(), hash_old='0' * 40):
    """Moelle2011 9-12 Hz NREM2+NREM3 spindles: ``stale`` channels from a
    run under another scoring, ``fresh`` ones from the current scoring."""
    con = fx.open_schema(path)
    token = dbwrite.join_stage_token(['NREM2', 'NREM3'])
    for run_id, chans, h in (('run-old', stale, hash_old),
                             ('run-new', fresh, CURRENT)):
        if not chans:
            continue
        fx.add_run(con, run_id)
        con.execute("UPDATE detection_runs SET annotation_hash = ?, "
                    "reject_types = ? WHERE run_id = ?",
                    (h, reject_key(win.selected_reject_types()), run_id))
        for ch in chans:
            rows, _ = fx.make_rows(ch, 5, run_id, rng)
            fx.insert_rows(con, rows)
    con.execute("UPDATE events SET stage = ?", (token,))
    con.commit()
    con.close()


def events_snapshot(path):
    con = sqlite3.connect(path)
    try:
        return sorted(r[0] for r in con.execute("SELECT uuid FROM events"))
    finally:
        con.close()


win = new_window()
win.output_dir = RS
win.output_dir_edit.setText(RS)
win.data_file_path = os.path.join(RS, 'rec.set')
win.dataset = DS(win.data_file_path, 120, 1.0)
win.annot_file_path = XML
win.annot_file_edit.setText(XML)
win.annotations = CustomAnnotations(XML)     # loaded, as after a run
win.resolve_subject = lambda explicit=None: 'sub-fx'
win.db_run_ids = lambda *a, **k: set()
win.method_combo.setCurrentText('Moelle2011')
win.min_freq_spin.setValue(9.0)
win.max_freq_spin.setValue(12.0)
for st, cb in win.stage_checks.items():
    cb.setChecked(st in ('NREM2', 'NREM3'))
DBS = os.path.join(RS, 'wonambi', 'rec_neural_events.db')
spindle_db(DBS, stale=['Cz', 'Fz', 'O1'], fresh=['Pz'])
check('R3.0', "fixture: the library lists Cz and Fz (of Cz, Fz, Pz) as "
      "stale, and O1 outside the run",
      win._stale_channels('spindle', 'Moelle2011', (9.0, 12.0),
                          ['NREM2', 'NREM3'], ['Cz', 'Fz', 'Pz'],
                          win.selected_reject_types())[1:]
      == (['Cz', 'Fz'], ['Cz', 'Fz', 'O1']))
win.selected_channels = ['Cz', 'Fz', 'Pz']
tg.threading.Thread = Sync
tg.ParalEvents = FakeEvents
# the fake detector's stop reaches show_error through a queued slot;
# never let it open a real modal
_critical = tg.QMessageBox.critical
tg.QMessageBox.critical = staticmethod(lambda *a, **k: None)
before = events_snapshot(DBS)
log = []
win._logs.clear()
Sync.started.clear()
captured.clear()
box_w = []


def scoring_driver(choice):
    base = driver(log, choice)

    def run(box):
        # from the layout, not show(): see C3
        box_w.append(spacer_width(box))
        return base(box)
    return run


win._exec_box = scoring_driver('Cancel')
win.detect_spindles_thread()
b = log[-1] if log else {}
info_expected = tg.SCORING_CHANGED_INFO.format(
    event_plural='spindles', method='Moelle2011', band='9–12 Hz',
    stages='NREM2+NREM3', channels='Cz, Fz',
    others_line=tg.SCORING_CHANGED_OTHER_ONE, these_channels='these channels',
    db_basename='rec_neural_events.db')
check('R3.2.1', "stale Cz, Fz in a run on Cz, Fz, Pz: one dialog with the "
      "spec title, text and informative text; Channels: Cz, Fz",
      len(log) == 1
      and title_ok(b.get('title'), tg.SCORING_CHANGED_TITLE)
      and b.get('text') == tg.SCORING_CHANGED_TEXT.format(
          method='Moelle2011', event_plural='spindles',
          n_channels='2 channels')
      and b.get('info') == info_expected
      and '\nChannels: Cz, Fz\n' in b.get('info', ''), repr(b))
check('R3.2.k', "stale channels outside the run add the 'other channels' "
      "line, singular for one channel", "\n1 other channel also has events "
      "from the old scoring and is not in this run.\n" in b.get('info', '')
      and tg.SCORING_CHANGED_OTHERS.format(k=3).startswith(
          "3 other channels also have events"), repr(b.get('info')))
check('R3.2.2', "buttons Replace and re-run and Cancel; default and Esc "
      "Cancel", set(b.get('buttons', [])) - {'Show Details...'}
      == {'Replace and re-run', 'Cancel'} and b.get('default') == 'Cancel',
      repr(b))
check('R3.2.3', "Cancel: no thread, events unchanged, cancel status and log",
      not Sync.started and events_snapshot(DBS) == before
      and win.statusBar().currentMessage()
      == tg.SCORING_CHANGED_CANCEL_STATUS.format(
          n_channels='2 channels', method='Moelle2011',
          event_plural='spindles')
      and any(m.endswith('; run cancelled.') and '(Cz, Fz)' in m
              for m in win._logs), repr((Sync.started,
                                         win.statusBar().currentMessage())))
check('R3.2.7', "the dialog's layout keeps it at least 560 px wide",
      box_w and box_w[-1] >= 560, repr(box_w))
log.clear()
win._logs.clear()
win._exec_box = scoring_driver('Replace and re-run')
win.detect_spindles_thread()
check('R3.2.4', "Replace and re-run starts the run with replace_channels "
      "== ['Cz', 'Fz']", Sync.started == ['detect_spindles']
      and captured and captured[-1].get('replace_channels') == ['Cz', 'Fz']
      and any(m.endswith('; replacing them.') for m in win._logs),
      repr((Sync.started, captured[-1:] and
            captured[-1].get('replace_channels'))))
# the pre-check is handed the very object the worker builds its processor
# with (read once, on the GUI thread); the file path only without one
_seen_kw = []
_orig_stale = tg.stale_scoring_channels
tg.stale_scoring_channels = lambda *a, **k: (_seen_kw.append(k), [])[1]
proc_annots.clear()
Sync.started.clear()
win.detect_spindles_thread()
win._stale_channels('spindle', 'Moelle2011', (9.0, 12.0), ['NREM2'],
                    ['Cz'], None)
tg.stale_scoring_channels = _orig_stale
check('R3.2.a', "the pre-check and the run get one annotations object, "
      "read from the file at this Run; annotation_file only when the caller "
      "has none",
      _seen_kw and proc_annots
      and _seen_kw[0].get('annotations') is proc_annots[-1]
      and _seen_kw[0].get('annotations') is not None
      and 'annotation_file' not in _seen_kw[0]
      and _seen_kw[-1].get('annotation_file') == XML
      and 'annotations' not in _seen_kw[-1],
      repr((_seen_kw, proc_annots)))
# the carry-over line after a replace run
win._logs.clear()
win.log_review_carryover(FakeEvents(), ['Cz'])
win.log_review_carryover(FakeEvents(), None)
check('R3.2.c', "after a replace run the carry-over counts are logged once",
      win._logs == ["Review decisions: 7 moved to new events, 2 kept "
                    "without a matching event."], repr(win._logs))
# one stale channel: singular wording everywhere (sign-off C6)
os.remove(DBS)
spindle_db(DBS, stale=['Cz'], fresh=['Fz'])
win.selected_channels = ['Cz', 'Fz']
log.clear()
win._logs.clear()
Sync.started.clear()
captured.clear()
win._exec_box = scoring_driver('Cancel')
win.detect_spindles_thread()
b1 = log[-1] if log else {}
cancel1 = win.statusBar().currentMessage()
win._exec_box = scoring_driver('Replace and re-run')
win.detect_spindles_thread()
rendered = [b1.get('text', ''), b1.get('info', ''), cancel1,
            tg.SCORING_CHANGED_REPLACE_STATUS.format(
                method='Moelle2011', event_plural='spindles',
                n_channels=tg.n_channels(1))] + list(win._logs)
check('C6', "one stale channel: 'on 1 channel were detected', 'on this "
      "channel', and no rendered string says '1 channels'",
      'on 1 channel were detected' in b1.get('text', '')
      and 'on this channel' in b1.get('info', '')
      and cancel1 == "Detection not run: Moelle2011 spindles on 1 channel "
                     "were detected with a different scoring."
      and win._replace_status('spindle', 'Moelle2011', ['Cz'])
      == "Replacing Moelle2011 spindles on 1 channel with the current "
         "scoring\u2026"
      and any('was detected on 1 channel (Cz)' in m for m in win._logs)
      and not any('1 channels' in t for t in rendered)
      and captured and captured[-1].get('replace_channels') == ['Cz'],
      repr((b1.get('text'), cancel1, win._logs)))
# 15 stale channels
CH15 = [f"E{i:02d}" for i in range(1, 16)]
os.remove(DBS)
spindle_db(DBS, stale=CH15)
win.selected_channels = list(CH15)
log.clear()
Sync.started.clear()
win._exec_box = scoring_driver('Cancel')
win.detect_spindles_thread()
b = log[-1] if log else {}
chan_line = next((ln for ln in b.get('info', '').split('\n')
                  if ln.startswith('Channels: ')), '')
check('R3.2.5', "15 stale channels: 12 listed then 'and 3 more'; the "
      "detailed text lists all 15",
      chan_line == 'Channels: ' + ', '.join(CH15[:12]) + ' and 3 more'
      and b.get('detail', '').startswith('Channels: ' + ', '.join(CH15))
      and 'others' not in b.get('info', '') and not Sync.started,
      repr((chan_line, b.get('detail'))))
# nothing stale: the run starts as before
os.remove(DBS)
spindle_db(DBS, stale=[], fresh=['Cz', 'Fz'])
win.selected_channels = ['Cz', 'Fz', 'Pz']
log.clear()
Sync.started.clear()
captured.clear()
win.detect_spindles_thread()
check('R3.2.6', "no stale channels: no dialog, the run starts with no "
      "replace_channels", not log and Sync.started == ['detect_spindles']
      and captured and 'replace_channels' not in captured[-1],
      repr((log, Sync.started)))

say("\n== Each Run reads the scoring afresh (quality review round 3)")
# (a) recording A, run; then recording B with other staging, run: the run
# for B gets B's scoring, not a cached parse of A's
os.remove(DBS)
spindle_db(DBS, stale=[], fresh=['Cz'])
XML_B = os.path.join(RS, 'recB.xml')
create_empty_annotations(XML_B, _WD(EDF))
_b = CustomAnnotations(XML_B)
_b.wonb_annot.add_rater('scorer', epoch_length=30)
for _k in range(4):
    _b.wonb_annot.set_stage_for_epoch(_k * 30, 'NREM3', save=False)
_b.wonb_annot.save()
HASH_B = dbwrite.scoring_hash(XML_B)
win.selected_channels = ['Cz']
win._exec_box = scoring_driver('Cancel')
log.clear()
proc_annots.clear()
win.annot_file_path = XML
win.detect_spindles_thread()
win.annot_file_edit.setText(XML_B)      # load B: the box is read at load
win.annot_file_path = XML_B
win._exec_box = scoring_driver('Replace and re-run')
win.detect_spindles_thread()
got = [dbwrite.scoring_hash(a) for a in proc_annots]
check('A1', "run A then run B: each run's processor gets that recording's "
      "scoring (B's staging, not a cached A), and B's run is asked about "
      "A's events first", got == [CURRENT, HASH_B] and HASH_B != CURRENT
      and len(log) == 1, repr((got, len(log))))
win._exec_box = scoring_driver('Cancel')
win.annot_file_path = XML
win.annot_file_edit.setText(XML)
# load_data_thread, Browse and Generate Annotations drop any cached parse
win.annotations = object()
win.data_file_edit.setText(win.data_file_path)
win.output_dir_edit.setText(RS)
open(win.data_file_path, 'w').write('x')
Sync.started.clear()
_ld = win.load_data
win.load_data = lambda: None
tg.threading.Thread = Starts
win.load_data_thread()
tg.threading.Thread = Sync
win.load_data = _ld
check('A2', "Load Data drops the cached annotations object",
      win.annotations is None, repr(win.annotations))
# (b) the XML re-scored in place between two runs: the second Run asks
os.remove(DBS)
spindle_db(DBS, stale=[], fresh=['Cz', 'Fz'])
win.selected_channels = ['Cz', 'Fz']
log.clear()
Sync.started.clear()
win.detect_spindles_thread()
first = (len(log), list(Sync.started))
_r = CustomAnnotations(XML)
_r.wonb_annot.set_stage_for_epoch(0, 'Wake', save=False)
_r.wonb_annot.save()
log.clear()
Sync.started.clear()
win.detect_spindles_thread()
b = log[-1] if log else {}
check('A3', "scoring re-scored in place between runs: the first Run starts "
      "with no dialog, the second lists Cz, Fz and asks",
      first == (0, ['detect_spindles']) and not Sync.started
      and '\nChannels: Cz, Fz\n' in b.get('info', ''),
      repr((first, Sync.started, b.get('info'))))

say("\n== Slow-wave and K-complex refusal paths")
sw_kw, kc_kw = [], []


class FakeSWA:
    def __init__(self, *a, **k):
        proc_annots.append(k.get('annotations'))
        self.last_review_carryover = {'carried': 1, 'unmatched': 0,
                                      'near_miss': 0, 'failed_channels': []}

    def detect_slow_waves(self, **kw):
        sw_kw.append(kw)
        raise _Stop('STOP')


class FakeKC(FakeSWA):
    def detect_kcomplexes(self, **kw):
        kc_kw.append(kw)
        raise _Stop('STOP')


tg.ParalSWA = FakeSWA
tg.ParalKC = FakeKC
gate_seen = []
_orig_stale_ch = win._stale_channels


def fake_stale(event_type, method, frequency, stages, channels, reject_types,
               annotations=None):
    gate_seen.append((event_type, annotations))
    return DBS, ['Cz'], ['Cz']


win._stale_channels = fake_stale
win.selected_channels = ['Cz', 'Fz']
win.selected_stages = ['NREM2']
for st, cb in getattr(win, 'sw_stage_checks', {}).items():
    cb.setChecked(st == 'NREM2')
win.sw_method_combo.setCurrentText('Massimini2004')
log.clear()
proc_annots.clear()
Sync.started.clear()
win._exec_box = scoring_driver('Replace and re-run')
win.detect_sw_thread()
check('SW1', "slow waves: the refusal dialog, then Replace starts the run "
      "with replace_channels == ['Cz'] and the gate's scoring object",
      len(log) == 1 and Sync.started == ['detect_sw'] and sw_kw
      and sw_kw[-1].get('replace_channels') == ['Cz']
      and gate_seen and gate_seen[-1][0] == 'slow_wave'
      and proc_annots and gate_seen[-1][1] is proc_annots[-1],
      repr((len(log), Sync.started, sw_kw[-1:] and
            sw_kw[-1].get('replace_channels'))))
log.clear()
Sync.started.clear()
sw_kw.clear()
win._exec_box = scoring_driver('Cancel')
win.detect_sw_thread()
check('SW2', "slow waves: Cancel starts nothing",
      len(log) == 1 and not Sync.started and not sw_kw, repr(Sync.started))
win.KC_DETECTION_ENABLED = True       # disabled in this release; the path
for st, cb in getattr(win, 'kc_stage_checks', {}).items():
    cb.setChecked(st == 'NREM2')
log.clear()
proc_annots.clear()
Sync.started.clear()
win._exec_box = scoring_driver('Replace and re-run')
win.detect_kc_thread()
check('KC1', "K-complexes: Replace starts the run with replace_channels == "
      "['Cz'] and the gate's scoring object",
      len(log) == 1 and Sync.started == ['detect_kc'] and kc_kw
      and kc_kw[-1].get('replace_channels') == ['Cz']
      and gate_seen[-1][0] == 'k_complex'
      and proc_annots and gate_seen[-1][1] is proc_annots[-1],
      repr((len(log), Sync.started, kc_kw[-1:] and
            kc_kw[-1].get('replace_channels'))))
win._stale_channels = _orig_stale_ch
app.processEvents()
tg.QMessageBox.critical = _critical
win.hide()

ok, detail = gui_settings_guard.untouched()
check('settings', "the real review-GUI preferences file was not touched",
      ok, detail)
shutil.rmtree(TMP, ignore_errors=True)
say(f"\n{CHECKS[0] - len(FAILURES)}/{CHECKS[0]} checks passed")
say("=" * 78)
if FAILURES:
    for f in FAILURES:
        say("  FAIL " + f)
    sys.exit(1)
