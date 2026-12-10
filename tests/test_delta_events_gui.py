#!/usr/bin/env python3
"""Headless checks: DeltaZC (delta waves) in the detection and review GUIs.

Acceptance criteria 1-30 of ``_scratch/delta_events_gui_spec.md`` (4.8.0),
numbered as in the spec; criterion 31 needs a real display. A synthetic
two-channel recording is detected through the library (Staresina2015,
DeltaZC-P75 and DeltaZC-F10) into a scratch database; nothing outside a
temporary folder is read or written.

Run with:
    QT_QPA_PLATFORM=offscreen python tests/test_delta_events_gui.py

TurtleWaveGUI.__init__ reassigns sys.stdout to its log widget, so the real
stdout is captured first and every report goes there.
"""
import glob
import os
import re
import shutil
import sqlite3
import subprocess
import sys
import tempfile

REAL_STDOUT = sys.stdout
for _stream in (sys.stdout, sys.stderr):
    if hasattr(_stream, 'reconfigure'):
        _stream.reconfigure(errors='replace')

FAILURES = []
CHECKS = [0]
GAPS = []


def say(*a):
    print(*a, file=REAL_STDOUT, flush=True)


def check(item, label, ok, detail=""):
    CHECKS[0] += 1
    say(f"  [{'PASS' if ok else 'FAIL'}] ({item}) {label}"
        + (f"  -> {detail}" if detail else ""))
    if not ok:
        FAILURES.append(f"({item}) {label}: {detail}")


def gap(item, label, detail=""):
    """A criterion the GUI cannot meet without a library change."""
    say(f"  [GAP ] ({item}) {label}" + (f"  -> {detail}" if detail else ""))
    GAPS.append(f"({item}) {label}: {detail}")


os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
sys.path.insert(0, HERE)
PY = sys.executable

# library-side helpers first (test_turtlewave reloads the package)
import io                                                     # noqa: E402
import contextlib                                             # noqa: E402
with contextlib.redirect_stdout(io.StringIO()):
    import test_turtlewave as tt                              # noqa: E402
import gui_settings_guard                                    # noqa: E402
gui_settings_guard.isolate()     # before any frontend import

import numpy as np                                            # noqa: E402
import pandas as pd                                           # noqa: E402
from PyQt5 import QtWidgets, QtCore, QtGui                   # noqa: E402
from PyQt5.QtCore import Qt                                   # noqa: E402
import frontend.turtlewave_gui as tg                          # noqa: E402
import frontend.eeg_review_gui as rg                          # noqa: E402
from frontend import event_review as er                       # noqa: E402
from frontend import sample_review as sr                      # noqa: E402
from turtlewave_hdEEG.utils import event_kind, deltazc_token  # noqa: E402
import review_population_fixture as fx                        # noqa: E402

app = QtWidgets.QApplication.instance() or QtWidgets.QApplication(sys.argv)
# the saved theme (TW_REVIEW_THEME=dark runs these checks in dark)
THEME_NAME = rg.apply_theme_from_settings()
print(f"  review theme: {THEME_NAME}", file=sys.__stdout__, flush=True)
TMP = tempfile.mkdtemp(prefix='tw_delta_gui_')

say("=" * 78)
say("Headless: DeltaZC delta waves in the detection and review GUIs")
say("=" * 78)

# ---------------------------------------------------------------------------
# Synthetic recording (two channels) and a database built by the library
# ---------------------------------------------------------------------------
FS = 128.0
x = tt._dz_so_and_delta(FS, 180.0)
y = tt._dz_so_and_delta(FS, 180.0, seed=11)
STAGES = ('NREM2', 'NREM3') * 3
dataset, annot = tt._dz_edf(TMP, {'Cz': x, 'Fz': y}, FS, STAGES)
DB = os.path.join(TMP, 'w', 'neural_events.db')
for m in ('Staresina2015', 'DeltaZC-P75', 'DeltaZC-F10'):
    tt._dz_run(dataset, annot, os.path.join(TMP, 'w'), method=m,
               chan=['Cz', 'Fz'], resume=m != 'Staresina2015')


def q(sql, params=(), db=DB):
    con = sqlite3.connect(db)
    try:
        return con.execute(sql, params).fetchall()
    finally:
        con.close()


N_TYPE = dict(q("SELECT method, COUNT(*) FROM events GROUP BY method"))
say(f"  fixture: {N_TYPE}")
assert all(N_TYPE.get(m) for m in ('Staresina2015', 'DeltaZC-P75',
                                   'DeltaZC-F10')), N_TYPE

# ===========================================================================
# A. Detection GUI, slow-wave tab
# ===========================================================================
say("\n-- Detection GUI --")


class _SyncThread:
    def __init__(self, target=None, **kwargs):
        self._target = target
        self.daemon = True

    def start(self):
        self._target()


warnings_seen, infos_seen, errors_seen = [], [], []
_real_warning = tg.QMessageBox.warning
tg.QMessageBox.warning = staticmethod(
    lambda *a, **k: warnings_seen.append((a[1], a[2])))
tg.QMessageBox.information = staticmethod(
    lambda *a, **k: infos_seen.append((a[1], a[2])))
tg.QMessageBox.critical = staticmethod(
    lambda *a, **k: errors_seen.append((a[1], a[2])))
_real_thread = tg.threading.Thread
tg.threading.Thread = _SyncThread

win = tg.TurtleWaveGUI()
LOG = []
win.write_log = lambda message: LOG.append(str(message))
win.output_dir = os.path.join(TMP, 'gui_out')
os.makedirs(win.output_dir, exist_ok=True)
win.annot_file_path = annot.xml_file
win.dataset = dataset
win.selected_channels = ['Cz', 'Fz']
win.resolve_subject = lambda explicit=None: 'sub-D'
win._db_run_gate = lambda: True
GUI_DB = os.path.join(win.output_dir, 'neural_events.db')
win.run_db_path = lambda: GUI_DB
win.show_run_finished_dialog = lambda *a, **k: None
win.populate_detection_methods = lambda *a, **k: None
for st, box in win.sw_stage_checks.items():
    box.setChecked(st in ('NREM2', 'NREM3'))
STAGE_BEFORE = {st: b.isChecked() for st, b in win.sw_stage_checks.items()}

combo = win.sw_method_combo
items = [combo.itemText(i) for i in range(combo.count())]
check(1, "method combo lists the five methods in order; DeltaZC tooltip",
      items == ['Massimini2004', 'AASM/Massimini2004', 'Ngo2015',
                'Staresina2015', 'DeltaZC']
      and combo.itemData(4, Qt.ToolTipRole)
      == "Delta waves, 1.25–4.5 Hz. Adapted method.", repr(items))


def off(w):
    """Disabled by its own setEnabled(False), not by the tab (the whole tab
    is off until a recording is loaded)."""
    return w.testAttribute(Qt.WA_ForceDisabled)


def panel_texts(gets=('text', 'toolTip', 'title')):
    out = []
    for w in win.method_params_container.findChildren(QtWidgets.QWidget):
        for get in gets:
            fn = getattr(w, get, None)
            if callable(fn):
                try:
                    t = fn()
                except TypeError:
                    continue
                if isinstance(t, str) and t:
                    out.append(t)
    return out


combo.setCurrentText('DeltaZC')
app.processEvents()
W = win.sw_param_widgets
texts = panel_texts()
check(2, "description box shows the section 1 text verbatim; no citation",
      tg.DELTAZC_DESCRIPTION in texts
      and tg.DELTAZC_DESCRIPTION.startswith("Delta waves: zero-crossing")
      and not any('Wüst' in t or 'Wust' in t or 'et al' in t for t in texts))
dur = W['duration']
band_lbl = win.sw_band_label.text()
check(3, "duration 0.220 / 0.800 and the band label, read-only, "
      "FIXED_DELTAZC_TIP, and no 'published' anywhere on the panel",
      (dur['min'].value(), dur['max'].value()) == (0.22, 0.8)
      and dur['min'].decimals() == 3
      and off(dur['min']) and off(dur['max'])
      and band_lbl == "1.25–4.5 Hz band-pass · fixed for this method"
      and dur['min'].toolTip() == tg.FIXED_DELTAZC_TIP
      == "Fixed for DeltaZC; the detector does not take a custom band or "
         "duration for this method."
      and not any('published' in t.lower()
                  for t in panel_texts(('toolTip',)))
      and 'Butterworth' in W['filter_order_label'].text(),
      repr((dur['min'].value(), band_lbl)))
dz = W['deltazc']
R, B = dz['radios'], dz['boxes']
check(4, "three exclusive radios; percentile at 75 checked, k 3, fixed "
      "'not set'; only the selected row's box is enabled",
      win.deltazc_group.exclusive() and R['P'].isChecked()
      and B['P'].value() == 75 and B['M'].value() == 3.0
      and B['F'].text() == 'not set'
      and not off(B['P']) and off(B['F']) and off(B['M']), B['F'].text())
v3 = lambda box, t: box.validate(t, len(t))[0]
acc = QtGui.QValidator.Acceptable
check(5, "ranges: P 1-99 step 1; F 0-300 two decimals step 0.5; k "
      "0.25-10 two decimals step 0.5; a third decimal cannot be typed",
      (B['P'].minimum(), B['P'].maximum(), B['P'].singleStep()) == (1, 99, 1)
      and (B['F'].minimum(), B['F'].maximum(), B['F'].decimals(),
           B['F'].singleStep()) == (0.0, 300.0, 2, 0.5)
      and (B['M'].minimum(), B['M'].maximum(), B['M'].decimals(),
           B['M'].singleStep()) == (0.25, 10.0, 2, 0.5)
      and v3(B['F'], '24.255 µV') != acc and v3(B['M'], '2.555') != acc
      and v3(B['F'], '24.25 µV') == acc)


def stored_for(rule, value):
    R[rule].setChecked(True)
    B[rule].setValue(value)
    app.processEvents()
    return dz['stored'].text()


want = [('P', 75, 'DeltaZC-P75'), ('P', 80, 'DeltaZC-P80'),
        ('F', 24.5, 'DeltaZC-F24.5'), ('F', 24.25, 'DeltaZC-F24.25'),
        ('F', 40, 'DeltaZC-F40'), ('M', 3, 'DeltaZC-M3'),
        ('M', 2.5, 'DeltaZC-M2.5')]
got = [stored_for(r, v) for r, v, _ in want]
no_name = [stored_for('F', v) for v in (0.0, 0.5, 0.99)]
src = ''.join(open(f, encoding='utf-8').read()
              for f in glob.glob(os.path.join(ROOT, 'frontend', '*.py')))
fmt_hits = re.findall(r"""f?["']DeltaZC-""", src)
check(6, "'Stored as method:' follows deltazc_token for the seven settings; "
      "no frontend code spells a 'DeltaZC-' token",
      got == [f"Stored as method: {w}" for *_, w in want] and not fmt_hits,
      repr((got, fmt_hits)))
check('6b', "fixed rule unset or below 1 µV: no stored name is shown (Run "
      "would refuse it)",
      no_name == ["Stored as method: — (enter a fixed amplitude)"] * 3
      and stored_for('F', 1.0) == "Stored as method: DeltaZC-F1",
      repr(no_name))
stored_for('P', 80)
hint80 = dz['hint'].text()
warn_p = dz['warning'].isVisibleTo(win.method_params_container)
R['M'].setChecked(True)
app.processEvents()
warn_m = dz['warning'].isVisibleTo(win.method_params_container)
check(7, "percentile hint updates; warning only under P; MAD tooltip "
      "states 1.4826",
      hint80 == "keeps the top 20% of candidate waves on each channel"
      and warn_p and not warn_m and '1.4826' in R['M'].toolTip()
      and '1.4826' in B['M'].toolTip(), repr((hint80, warn_p, warn_m)))

# ---- 8: refused runs ---------------------------------------------------------
win.show()
started = []
_real_detect = win.detect_sw
win.detect_sw = lambda: started.append(1)
R['F'].setChecked(True)
B['F'].setValue(0.0)
focus_calls = []
B['F'].setFocus = lambda *a: focus_calls.append(a)  # offscreen has no focus
warnings_seen.clear()
win.detect_sw_thread()
app.processEvents()
w0 = list(warnings_seen)
B['F'].setValue(0.5)
warnings_seen.clear()
win.detect_sw_thread()
app.processEvents()
w1 = list(warnings_seen)
focus = len(focus_calls) == 2
_tok = tg.deltazc_token
tg.deltazc_token = lambda *a, **k: (_ for _ in ()).throw(ValueError('no'))
B['F'].setValue(24.5)
warnings_seen.clear()
win.detect_sw_thread()
w2 = list(warnings_seen)
tg.deltazc_token = _tok
check(8, "fixed rule unset / below 1 µV / refused token: the section 1 "
      "message, no run, nothing written, focus on the fixed box",
      w0 == [(tg.DELTAZC_NEEDED_TITLE, tg.DELTAZC_NEEDED_TEXT)]
      and w1 == [(tg.DELTAZC_RANGE_TITLE, "0.5 µV is below the 1 µV "
                  "minimum for a fixed DeltaZC amplitude. Enter a value "
                  "between 1 and 300 µV, with at most two decimals.")]
      and w2 == [(tg.DELTAZC_REFUSED_TITLE, "24.5 cannot be stored in the "
                  "method name. Use at most two decimals, for example 24.5 "
                  "or 24.25; values are not rounded for you.")]
      and not started and not os.path.exists(GUI_DB) and focus,
      repr((w0, w1, w2, started, focus)))
win.detect_sw = _real_detect

# ---- 9, 10, 14: a real DeltaZC-P75 run ----------------------------------------
captured = []
_RealSWA = tg.ParalSWA


class _SpySWA(_RealSWA):
    def detect_slow_waves(self, **kw):
        captured.append(dict(kw))
        return super().detect_slow_waves(**kw)


tg.ParalSWA = _SpySWA
import logging                                                # noqa: E402
lib_lines = []


class _Grab(logging.Handler):
    def emit(self, rec):
        lib_lines.append(rec.getMessage())


grab = _Grab()
logging.getLogger('turtlewave_hdEEG').addHandler(grab)
stored_for('P', 75)
LOG.clear()
errors_seen.clear()
win.detect_sw_thread()
for _ in range(5):
    app.processEvents()
logging.getLogger('turtlewave_hdEEG').removeHandler(grab)
tg.ParalSWA = _RealSWA
kw = captured[-1] if captured else {}
rows = q("SELECT DISTINCT event_type, method, freq_lower, freq_upper "
         "FROM events", db=GUI_DB) if os.path.exists(GUI_DB) else []
log_txt = '\n'.join(LOG)
uses = ["Using method: DeltaZC-P75 (delta waves, adapted method; top 25% "
        "per channel)", "Calling detect_slow_waves with method=DeltaZC-P75"]
check(9, "the run stores event_type slow_wave, method DeltaZC-P75, band "
      "1.25-4.5; the run scope and the log use the same name",
      rows == [('slow_wave', 'DeltaZC-P75', 1.25, 4.5)]
      and all(u in LOG for u in uses)
      and win._last_run_scope['Slow wave']['method'] == 'DeltaZC-P75'
      and tuple(win._last_run_scope['Slow wave']['frequency'])
      == (1.25, 4.5) and not errors_seen,
      repr((rows, errors_seen[-1:] if errors_seen else None)))
banned = ('frequency', 'min_dur', 'max_dur', 'trough_duration',
          'neg_peak_thresh', 'p2p_thresh', 'peak_thresh_sigma',
          'ptp_thresh_sigma')
check(10, "the detect_slow_waves call sends none of the band, duration or "
      "amplitude arguments other than None; no R14 error",
      kw.get('method') == 'DeltaZC-P75'
      and all(kw.get(k) is None for k in banned)
      and kw.get('cat') == (1, 1, 1, 0)
      and not any('only method' in str(e) for e in errors_seen),
      repr({k: kw.get(k) for k in banned}))
n_so_db = q("SELECT COUNT(*) FROM events WHERE so_overlap = 1", db=GUI_DB)[0][0]
p_rule = [ln for ln in lib_lines if ln.startswith('DeltaZC-P counts')]
check(14, "log: method line, fixed-duration line, P-rule note with the "
      "near_splice sentence, density header naming the waves inside SOs; "
      "the library's P-rule line once",
      "Duration range: 0.22-0.8 s (fixed for DeltaZC)" in LOG
      and tg.deltazc_rule_note('DeltaZC-P75') in LOG
      and 'near_splice' in tg.deltazc_rule_note('DeltaZC-P75')
      and any(ln.startswith("Delta wave density (events per minute of "
                            "searched time, excluding ") and
              f"and excluding {n_so_db} waves inside slow oscillations, "
              f"from " in ln for ln in LOG)
      and "Starting delta wave detection..." in LOG
      and any(ln.startswith("Delta wave detection finished") for ln in LOG)
      and len(p_rule) == 1
      and not any('published' in ln.lower() for ln in LOG),
      repr((n_so_db, p_rule)))

# the same header on a scope that has waves inside slow oscillations
LOG.clear()
n_so_f10 = q("SELECT COUNT(*) FROM events WHERE method = 'DeltaZC-F10' AND "
             "so_overlap = 1")[0][0]
win.report_db_density("Delta wave", DB, 'slow_wave', 'DeltaZC-F10',
                      (1.25, 4.5), ['NREM2', 'NREM3'], 'sub-D',
                      win._last_run_scope['Slow wave']['reject_types'])
check('14b', "density header on DeltaZC-F10 names its waves inside slow "
      "oscillations, and the fixed-rule note follows the block",
      n_so_f10 > 0 and any(f"and excluding {n_so_f10} waves inside slow "
                           f"oscillations" in ln for ln in LOG)
      and LOG[-1] == tg.deltazc_rule_note('DeltaZC-F10')
      and LOG[-1].startswith("Note: DeltaZC-F10 counts waves of at least "
                             "10 µV peak-to-peak."), repr((n_so_f10, LOG[:2])))

# ---- 11: R14 one-method refusal -------------------------------------------------
class _MixedSWA:
    def __init__(self, **k):
        pass

    def detect_slow_waves(self, **k):
        raise ValueError("A DeltaZC token must be the only method of its "
                         "run; got ['DeltaZC-P75', 'Staresina2015']. Run "
                         "DeltaZC and other slow-wave methods separately.")


tg.ParalSWA = _MixedSWA
n_before = q("SELECT COUNT(*) FROM events", db=GUI_DB)[0][0]
rule_before = dict(win._deltazc_rule)
warnings_seen.clear()
errors_seen.clear()
win.detect_sw_thread()
for _ in range(3):
    app.processEvents()
tg.ParalSWA = _RealSWA
check(11, "the R14 ValueError shows 'DeltaZC runs alone' verbatim, writes "
      "nothing and resets nothing",
      warnings_seen == [("DeltaZC runs alone", "DeltaZC must be the only "
                         "method in its run. Run DeltaZC on its own, then run "
                         "the other slow-wave methods separately. Nothing was "
                         "written to the database.")]
      and not errors_seen
      and q("SELECT COUNT(*) FROM events", db=GUI_DB)[0][0] == n_before
      and win._deltazc_rule == rule_before
      and combo.currentText() == 'DeltaZC' and not off(win.detect_sw_btn),
      repr((warnings_seen, errors_seen)))

# ---- 12, 13: switching ---------------------------------------------------------
R['M'].setChecked(True)
B['M'].setValue(2.5)
B['F'].setValue(33.25)
B['P'].setValue(90)
R['M'].setChecked(True)
app.processEvents()
win.selected_channels = ['Cz']
combo.setCurrentText('Staresina2015')
app.processEvents()
st_ok = ('lowpass' in win.sw_param_widgets
         and 'ptp_thresh' in win.sw_param_widgets
         and 'deltazc' not in win.sw_param_widgets
         and win.sw_band_label.text().startswith('0.5–1.25 Hz'))
combo.setCurrentText('DeltaZC')
app.processEvents()
dz2 = win.sw_param_widgets['deltazc']
check(12, "DeltaZC -> Staresina2015 -> DeltaZC keeps the rule and the three "
      "values; Staresina2015 shows its own panel; stages and channels kept",
      st_ok and dz2['radios']['M'].isChecked()
      and dz2['boxes']['M'].value() == 2.5
      and dz2['boxes']['F'].value() == 33.25
      and dz2['boxes']['P'].value() == 90
      and {s_: b.isChecked() for s_, b in win.sw_stage_checks.items()}
      == STAGE_BEFORE and win.selected_channels == ['Cz'],
      repr(win._deltazc_rule))
panels = {}
for m in ('Massimini2004', 'AASM/Massimini2004', 'Ngo2015', 'Staresina2015'):
    combo.setCurrentText(m)
    app.processEvents()
    panels[m] = sorted(win.sw_param_widgets)
with contextlib.redirect_stdout(io.StringIO()):
    f0 = tt._FAILURES
    try:
        tt.test_staresina_and_ngo_are_untouched()
        untouched = tt._FAILURES == f0
    except AssertionError:
        untouched = False
check(13, "the four other methods build their 4.7.0 panels; "
      "test_staresina_and_ngo_are_untouched passes",
      panels['Massimini2004'] == panels['AASM/Massimini2004']
      == ['filter', 'invert', 'max_trough_amp', 'min_ptp', 'trough_duration']
      and panels['Ngo2015'] == ['duration', 'invert', 'lowpass',
                                'peak_thresh', 'ptp_thresh']
      and panels['Staresina2015'] == ['duration', 'invert', 'lowpass',
                                      'ptp_thresh'] and untouched,
      repr(panels))

# ---- 15, 16: export and scope chooser -------------------------------------------
infos_seen.clear()
win._last_run_scope['Slow wave']['out_dir'] = os.path.join(TMP, 'export')
win.selected_reject_types = lambda: list(
    win._last_run_scope['Slow wave']['reject_types'])
win.export_sw_csv()
msg = infos_seen[-1][1] if infos_seen else ''
files = sorted(os.listdir(os.path.join(TMP, 'export'))) \
    if os.path.isdir(os.path.join(TMP, 'export')) else []
csv_lines = [ln for f in files
             for ln in open(os.path.join(TMP, 'export', f), encoding='utf-8')]
check(15, "Export CSV on a DeltaZC scope: files named with the token, rule "
      "note in the message, no comment line in the CSVs",
      files == ['slow_wave_DeltaZC-P75_1.25-4.5Hz_NREM2NREM3_density.csv',
                'slow_wave_DeltaZC-P75_1.25-4.5Hz_NREM2NREM3_events.csv']
      and tg.deltazc_rule_note('DeltaZC-P75') in msg
      and not any(ln.startswith('#') for ln in csv_lines), repr(files))
entries_seen = []
QtWidgets.QInputDialog.getItem = staticmethod(
    lambda parent, title, label, entries, *a, **k:
    (entries_seen.extend(entries), ('', False))[1])
win._choose_db_scope('Slow wave', DB, 'slow_wave')
check(16, "the scope chooser shows DeltaZC scopes as 'Delta waves · "
      "DeltaZC-…'",
      any(e.startswith('Delta waves · DeltaZC-P75') for e in entries_seen)
      and any(e.startswith('Delta waves · DeltaZC-F10') for e in entries_seen)
      and any(e.startswith('Staresina2015') for e in entries_seen),
      repr(entries_seen))

# ---- 17: PAC phase sources ---------------------------------------------------------
del win.populate_detection_methods
win._events_db_path = lambda: DB
pc = win.sw_method_pac_combo
win.pac_show_delta_check.setChecked(False)
win.populate_detection_methods()
hidden = [pc.itemText(i) for i in range(pc.count())]
win.pac_show_delta_check.setChecked(True)
shown = [pc.itemText(i) for i in range(pc.count())]
dname = next((n for n in shown if 'DeltaZC-P75' in n), None)
pc.setCurrentText(dname or '')
phase_method = win.sw_methods_info.get(pc.currentText(), {}).get('method')
LOG.clear()
win.pac_show_delta_check.setChecked(False)
after = pc.currentText()
check(17, "PAC list hides DeltaZC until 'Show delta-wave methods'; then "
      "'Delta waves · DeltaZC-…' names the phase source; unticking falls "
      "back to a non-delta scope and logs it",
      hidden and not any('DeltaZC' in n for n in hidden)
      and all(n.startswith('Delta waves · DeltaZC-') for n in shown
              if 'DeltaZC' in n) and len(shown) == len(hidden) + 2
      and phase_method == 'DeltaZC-P75' and 'DeltaZC' not in after
      and any('delta-wave methods hidden' in ln for ln in LOG)
      and win.pac_show_delta_check.toolTip() == tg.SHOW_DELTA_TIP,
      repr((hidden, shown, after)))
KEEP = [win]

# ---- 18: optional imports --------------------------------------------------------
# tg.threading is the threading module itself; subprocess on Windows reads
# the child's output in threads, so the real Thread is put back for the
# two calls.
tg.threading.Thread = _real_thread
no_qt = subprocess.run(
    [PY, '-c', "import sys; sys.modules['PyQt5'] = None; "
     "sys.modules['pyqtgraph'] = None; import turtlewave_hdEEG as t; "
     "assert 'PyQt5' not in [m for m in sys.modules if sys.modules[m]]; "
     "print(t.__version__)"], cwd=ROOT, capture_output=True, text=True)
no_lib = subprocess.run(
    [PY, '-c', "import sys; sys.modules['turtlewave_hdEEG'] = None; "
     "import frontend.turtlewave_gui as tg, frontend.eeg_review_gui as rg; "
     "from frontend import event_review as er; "
     "assert all(callable(getattr(tg, n)) for n in ('deltazc_token', "
     "'parse_deltazc_token', 'event_kind', 'fixed_sw_band', "
     "'fixed_sw_duration')); "
     "assert tg.event_kind('slow_wave', 'X') == 'slow_wave'; "
     "assert er.event_kind('slow_wave', 'X') == 'slow_wave'; print('ok')"],
    cwd=ROOT, capture_output=True, text=True,
    env=dict(os.environ, QT_QPA_PLATFORM='offscreen'))
tg.threading.Thread = _SyncThread
check(18, "the library imports with PyQt5/pyqtgraph blocked; both GUI "
      "modules import with the library blocked and carry the stubs",
      no_qt.returncode == 0 and no_lib.returncode == 0
      and no_lib.stdout.strip().endswith('ok'),
      repr((no_qt.stdout[-80:], no_qt.stderr[-300:], no_lib.stdout[-80:],
            no_lib.stderr[-300:])))

# ===========================================================================
# B. Review GUI
# ===========================================================================
say("\n-- Review GUI --")


def pick(path):
    QtWidgets.QFileDialog.getOpenFileName = staticmethod(
        lambda *a, **k: (path, ''))


def open_window(path):
    w = rg.EventReviewGUI()
    w._ask_reviewer_name = lambda prefill: ('TK', True)
    w.set_reviewer_name('TK')
    pick(path)
    w.open_database()
    app.processEvents()
    return w


RDB = os.path.join(TMP, 'review.db')
shutil.copy(DB, RDB)
win = open_window(RDB)
fd = win.filter_dock
pairs = q("SELECT event_type, method, COUNT(*) FROM events GROUP BY "
          "event_type, method", db=RDB)
split = {}
for et, m, n in pairs:
    split[event_kind(et, m)] = split.get(event_kind(et, m), 0) + n
n_sw_total = sum(n for et, m, n in pairs if et == 'slow_wave')
lbl = fd._count_labels
check(19, "filter dock: separate Slow wave and Delta wave rows whose counts "
      "follow event_kind and sum to the slow_wave total",
      list(fd.evt_checks)[:2] == ['slow_wave', 'delta_wave']
      and fd.evt_checks['delta_wave'].text() == 'Delta wave'
      and fd.evt_checks['delta_wave'].isChecked()
      and lbl['slow_wave'].text() == f"{split['slow_wave']:,}"
      and lbl['delta_wave'].text() == f"{split['delta_wave']:,}"
      and split['slow_wave'] + split['delta_wave'] == n_sw_total
      and rg.EVT_COLOR['delta_wave'] not in (
          set(rg.EVT_COLOR.values()) - {rg.EVT_COLOR['delta_wave']})
      | set(rg.STAGE_COLOR.values()),
      repr((split, lbl['slow_wave'].text(), lbl['delta_wave'].text())))

qcw = win.qc_widget
kinds = [qcw.evt_combo.itemText(i) for i in range(qcw.evt_combo.count())]


def counted(kind_methods):
    ph = ','.join('?' * len(kind_methods))
    return q(f"SELECT COUNT(*) FROM events WHERE method IN ({ph}) AND "
             f"COALESCE(so_overlap, 0) = 0", kind_methods, db=RDB)[0][0]


qcw.evt_combo.setCurrentText('slow_wave')
app.processEvents()
n_so = int(win._qc_df['n'].sum())
m_so = [win.method_combo.itemText(i) for i in range(win.method_combo.count())]
worst_so = {r['channel'] for r in win._global_worst_rows(
    win._qc_events_df, 'slow_wave')}
qcw.evt_combo.setCurrentText('delta_wave')
app.processEvents()
n_dz = int(win._qc_df['n'].sum())
m_dz = [win.method_combo.itemText(i) for i in range(win.method_combo.count())]
check(20, "QC combo offers delta_wave; slow_wave shows no DeltaZC row and "
      "delta_wave only DeltaZC rows; METHOD lists the kind's methods only",
      kinds == ['slow_wave', 'delta_wave', 'spindle', 'k_complex', 'pac']
      and n_so == counted(['Staresina2015'])
      and n_dz == counted(['DeltaZC-F10', 'DeltaZC-P75'])
      and m_so == ['All Methods', 'Staresina2015']
      and m_dz == ['All Methods', 'DeltaZC-F10', 'DeltaZC-P75']
      and worst_so <= {'Cz', 'Fz'},
      repr((n_so, n_dz, m_so, m_dz)))
check(23, "two DeltaZC rules under All Methods: the pooled-rules warning",
      qcw.rules_warn_lbl.isVisibleTo(qcw)
      and qcw.rules_warn_lbl.text() == "Pooled over 2 delta rules "
      "(DeltaZC-F10, DeltaZC-P75): choose one under Method for a clean "
      "density.", qcw.rules_warn_lbl.text())
win.method_combo.setCurrentText('DeltaZC-P75')
app.processEvents()
note_ok = (win.qc_widget.model.headerData(
    rg._QC_COL_INDEX['density'], Qt.Horizontal, Qt.ToolTipRole)
    == er.PERCENTILE_DENSITY_NOTE
    and win.detail_dock_w.density_note.text() == er.PERCENTILE_DENSITY_NOTE
    and not qcw.rules_warn_lbl.isVisibleTo(qcw))
win.method_combo.setCurrentText('DeltaZC-F10')
app.processEvents()
note_off = (not win.detail_dock_w.density_note.text()
            and win.qc_widget.model.headerData(
                rg._QC_COL_INDEX['density'], Qt.Horizontal,
                Qt.ToolTipRole) in (None, rg.QVariant()))
check(28, "percentile scope: density header tooltip and dock line carry the "
      "warning; a fixed-rule scope does not", note_ok and note_off,
      repr(win.detail_dock_w.density_note.text()))
# the delta drill with the most waves inside slow oscillations
DM, DCH = q("SELECT method, channel FROM events WHERE so_overlap = 1 "
            "GROUP BY method, channel ORDER BY COUNT(*) DESC LIMIT 1",
            db=RDB)[0]
win.method_combo.setCurrentText(DM)
app.processEvents()

# ---- 22, 24: delta drill ----------------------------------------------------------
win.on_qc_drill(DCH)
app.processEvents()
ep = win.epochs_panel
n_cz = q("SELECT SUM(COALESCE(so_overlap,0)=0), SUM(so_overlap=1) FROM "
         "events WHERE method=? AND channel=?", (DM, DCH), db=RDB)[0]
title = ep.title.text()
check(22, "delta drill title and filtered trace header",
      title.startswith(f"<b>{DCH}</b> · delta waves · {DM} · 1.25–4.5 Hz "
                       f"· n={n_cz[0]} counted (+{n_cz[1]} inside slow "
                       f"oscillations)")
      and ep.filt_hdr.text() == "filtered 1.25–4.5 Hz (from events)"
      and rg.DEFAULT_BAND['delta_wave'] == (1.25, 4.5), repr(title))
flag_uuid = next(iter(ep._ev.loc[ep._ev['_so'], 'uuid']), None)
_f, pen, *_ = ep._band_style(flag_uuid, False, so=True)
_f0, pen0, *_ = ep._band_style(flag_uuid, False, so=False)
win._on_event_selected(flag_uuid)
tag = win.detail_dock_w.event_panel.row_text('so_overlap')
vis = ep.so_hide_chk.isVisibleTo(ep) and not ep.so_hide_chk.isChecked()
ep.so_hide_chk.setChecked(True)
app.processEvents()
hidden_ok = not ep._ev['_so'].any() and title == ep.title.text()
ep.so_hide_chk.setChecked(False)
app.processEvents()
strip_n = int(ep._agg['n_events'].sum()) if len(ep._agg) else 0
check('24b', "the epoch strip and the outlier rule count only counted "
      "waves, as the title does",
      strip_n == int(n_cz[0]) and ep._amp_n == int(n_cz[0])
      and f"n={int(n_cz[0])})" in ep.strip_hdr.text(),
      repr((strip_n, ep._amp_n, int(n_cz[0]), ep.strip_hdr.text())))
check(24, "flagged waves: dashed, lighter band; event-panel tag; the hide "
      "box (delta drills only) hides them; n and density leave them out "
      "and '+m' matches the so_overlap = 1 count",
      flag_uuid is not None and pen.style() == Qt.DashLine
      and _f[3] < _f0[3] and tag == er.SO_OVERLAP_TAG and vis and hidden_ok
      and ep._ev['_so'].any() and int(n_cz[1]) > 0,
      repr((tag, vis, hidden_ok)))

# ---- 26: background figures -------------------------------------------------------
unflag = next(iter(ep._ev.loc[~ep._ev['_so'], 'uuid']))
win._on_event_selected(unflag)
panel = win.detail_dock_w.event_panel
bg_row = panel.row('signal_bg')
row = win.db.get_event(unflag)
dock = win.detail_dock_w
amp_i = dock.topo_combo.findData('med_amp_ratio')
amp_item = dock.topo_combo.model().item(amp_i) if amp_i >= 0 else None
win._on_check_link(DCH, 'med_amp_ratio')
status = win.status_bar.currentMessage()
pop = er.population_from_summary(pd.DataFrame({
    'channel': ['Cz', 'Fz', 'E1', 'E2'], 'n': [50] * 4,
    'n_amp': [50] * 4, 'amp_ratio_median': [np.nan, 0.1, 3, 3]}))
pflags, _m = er.population_flags(pop, event_type='delta_wave')
texts_all = ' '.join(str(r['value']) + str(r.get('tooltip'))
                     for r in panel._rows)
check(26, "delta event: 'not applicable for delta waves' in the figure row, "
      "the topography item and the Epochs filter, with the R16 tooltip; no "
      "'too little background' / 'missing' wording; never a flag",
      row.get('amp_ratio') is None and bg_row is not None
      and bg_row['value'] == er.BG_NA_TEXT == 'not applicable for delta waves'
      and bg_row['tooltip'] == er.BG_NA_TIP and bg_row['level'] == 'muted'
      and 'too little background' not in texts_all
      and 'background missing' not in texts_all
      and amp_item is not None and not amp_item.isEnabled()
      and amp_item.text().endswith('— n/a')
      and dock.topo_combo.itemData(amp_i, Qt.ToolTipRole) == er.BG_NA_TIP
      and er.BG_NA_TEXT in status and ep._check_filter is None
      and (pflags['flag_med_amp_ratio'] == '').all()
      and panel.row('wave_freq') is not None
      and panel.row('duration') is not None,
      repr((bg_row, status)))

# ---- 25: shared exclusions ----------------------------------------------------------
qcw.select_channel('Fz')
win._set_channel_excluded('Fz', True)
st_line = win.status_bar.currentMessage()
qc_rows = q("SELECT channel, event_type, verdict FROM channel_qc WHERE "
            "channel = 'Fz'", db=RDB)
tip_dz = qcw.btn_exclude.toolTip()
excl_dz = 'Fz' in win._excluded_now('delta_wave')
excl_so = 'Fz' in win._excluded_now('slow_wave')
qcw.evt_combo.setCurrentText('slow_wave')
app.processEvents()
tip_so = rg.exclude_tip('slow_wave', win._shared_verdicts('slow_wave'))
win._set_channel_excluded('Fz', False)
back = not win._excluded_now('delta_wave')
check(25, "an exclusion under delta_wave is one channel_qc row keyed "
      "slow_wave and holds under both kinds; tooltip and status say so",
      qc_rows == [('Fz', 'slow_wave', 'drop')] and excl_dz and excl_so
      and back and st_line.endswith(er.SHARED_VERDICT_NOTE)
      and tip_dz.endswith(er.SHARED_VERDICT_NOTE)
      and tip_so.endswith(er.SHARED_VERDICT_NOTE)
      and rg.exclude_tip('slow_wave').endswith('Applies to slow waves only.'),
      repr((qc_rows, st_line[-90:])))

# ---- 27: review sample -------------------------------------------------------------
qcw.evt_combo.setCurrentText('delta_wave')
win.method_combo.setCurrentText(DM)        # a scope with flagged waves
app.processEvents()
win.on_qc_drill(DCH)
scope = win._current_scope()
words = sr.scope_words(scope) if scope else ''
tag_s = win._sample_scope_tag(scope)
from turtlewave_hdEEG import review_sampling as rsm           # noqa: E402
rsm.ensure_review_sampling_schema(win.db.conn)
try:
    sid = rsm.draw_review_sample(win.db.conn, scope=scope, n_total=40,
                                 seed=3)
    drawn = q("SELECT COUNT(*), SUM(e.so_overlap = 1) FROM review_samples s "
              "JOIN events e ON e.uuid = s.uuid WHERE s.sample_id = ?",
              (sid,), db=RDB)[0]
except ValueError as e:
    drawn = (0, None, str(e))
note = win._draw_scope_note(scope)
# the population the library draws from (what decides the criterion; a
# 40-event draw can miss every flagged wave by chance)
prep = sr.prepare(win.db.conn, scope)
pop_ids = [str(e[0]) for e in prep['events']]
pop_flag = sum(q(f"SELECT COUNT(*) FROM events WHERE so_overlap = 1 AND "
                 f"uuid IN ({','.join('?' * len(pop_ids[k:k + 900]))})",
                 pop_ids[k:k + 900], db=RDB)[0][0]
               for k in range(0, len(pop_ids), 900))
n_scope_flag = q("SELECT COUNT(*) FROM events WHERE method = ? AND "
                 "so_overlap = 1", (DM,), db=RDB)[0][0]
check('27a', "sample wording: 'delta waves · DeltaZC-… 1.25–4.5 Hz' in "
      "the bar and dialog line; report title by kind; the draw note is "
      "shown only when it is true",
      words == f'delta waves · {DM} 1.25–4.5 Hz'
      and tag_s == f" · {words}"
      and sr.report_title(scope, 'TK').startswith(f'Delta waves · {DM}')
      and (note is None) == bool(pop_flag),
      repr((words, tag_s, note, drawn, pop_flag)))
if pop_flag:
    gap(27, "samples draw only so_overlap = 0 events",
        f"turtlewave_hdEEG.review_sampling._population reads every event of "
        f"the scope: {pop_flag} of its {len(pop_ids)} population events are "
        f"inside a slow oscillation (this draw of {drawn[0]} held "
        f"{drawn[1] or 0}). Needs a library filter "
        f"(COALESCE(so_overlap, 0) = 0 for DeltaZC scopes); the GUI then "
        f"shows the draw note on its own.")
else:
    check(27, "samples draw only so_overlap = 0 events, and the dialog "
          "says so (on a scope holding flagged waves)",
          drawn[0] > 0 and n_scope_flag > 0 and not drawn[1]
          and note == sr.DELTA_DRAW_NOTE, repr((drawn, n_scope_flag)))
KEEP.append(win)

# ---- 21: first kind with rows -------------------------------------------------------
DZ_ONLY = os.path.join(TMP, 'dz_only.db')
shutil.copy(DB, DZ_ONLY)
con = sqlite3.connect(DZ_ONLY)
con.execute("DELETE FROM events WHERE method = 'Staresina2015'")
con.commit()
con.close()
SP_ONLY = os.path.join(TMP, 'sp_only.db')
c2 = fx.open_schema(SP_ONLY)
fx.add_run(c2, 'run-sp')
fx.insert_rows(c2, fx.make_rows('Cz', 30, 'run-sp',
                                np.random.default_rng(1))[0])
c2.commit()
c2.close()
opened = {}
for name, path in (('dz', DZ_ONLY), ('sp', SP_ONLY), ('both', RDB)):
    w = open_window(path)
    opened[name] = (w.qc_widget.current_event_type(),
                    w.epochs_panel._event_type, w.detail_dock_w._event_type)
    KEEP.append(w)
check(21, "on open the dashboard, Epochs panel and detail dock take the "
      "first kind with rows",
      opened == {'dz': ('delta_wave',) * 3, 'sp': ('spindle',) * 3,
                 'both': ('slow_wave',) * 3}, repr(opened))

# ---- 29: kind decisions go through event_kind --------------------------------------
prefix_tests = re.findall(r"startswith\(\s*['\"]DeltaZC", src) + \
    re.findall(r"['\"]DeltaZC-['\"]", src)
qt_import = re.compile(r"^\s*(from|import)\s+(PyQt5|pyqtgraph)", re.M)
with open(os.path.join(ROOT, 'frontend', 'event_review.py'),
          encoding='utf-8') as fh:
    er_src = fh.read()
with open(os.path.join(ROOT, 'frontend', 'db_connect.py'),
          encoding='utf-8') as fh:
    dc_src = fh.read()
check(29, "frontend never tests the DeltaZC prefix; event_review.py and "
      "db_connect.py import no Qt",
      not prefix_tests and not qt_import.search(er_src)
      and not qt_import.search(dc_src), repr(prefix_tests))

# ---- 30: performance harness is run separately -------------------------------------
say("  [INFO] (30) run QT_QPA_PLATFORM=offscreen python "
    "tests/test_gui_performance.py for the _refresh_all budget")

ok_prefs, prefs_detail = gui_settings_guard.untouched()
check('prefs', "the real review-GUI preferences file was not touched",
      ok_prefs, prefs_detail)
shutil.rmtree(TMP, ignore_errors=True)

say("")
if GAPS:
    say(f"{len(GAPS)} criterion(s) blocked by the library:")
    for g in GAPS:
        say(f"  GAP: {g}")
if FAILURES:
    say(f"{len(FAILURES)}/{CHECKS[0]} checks FAILED:")
    for f in FAILURES:
        say(f"  FAILED: {f}")
    sys.exit(1)
say(f"{CHECKS[0]}/{CHECKS[0]} checks passed")
