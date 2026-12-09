#!/usr/bin/env python3
"""Headless checks: the review GUI half of the 4.7.0 first slice.

Acceptance criteria of ``_scratch/4_7_0_message_spec.md`` items 2 (EEG
does not match the database's recording), 4 (opening the review copy or the
re-run sidecar as the annotation file), 6 (File menu order) and 8 (show
other reviewers), plus the review-context columns of plan section 3: a
decision stores ``sample_id`` (in sample mode, for a sample event) and
``blind``; undo restores both; deciding a sample-labelled event outside the
sample asks first; a refused write is shown in a dialog.

Run with:
    QT_QPA_PLATFORM=offscreen python tests/test_4_7_0_review_gui.py
"""
import os
import shutil
import sqlite3
import sys
import tempfile

for _stream in (sys.stdout, sys.stderr):
    if hasattr(_stream, 'reconfigure'):
        _stream.reconfigure(errors='replace')

os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, HERE)

import numpy as np                                            # noqa: E402
from PyQt5 import QtWidgets                                   # noqa: E402

TMP = tempfile.mkdtemp(prefix='tw_470_review_')
import gui_settings_guard                                    # noqa: E402
gui_settings_guard.isolate()     # before any frontend import

import frontend.eeg_review_gui as rg                          # noqa: E402
from frontend import event_review as er                       # noqa: E402
from turtlewave_hdEEG import dbwrite                          # noqa: E402
import review_population_fixture as fx                        # noqa: E402
from wonambi import Dataset as _WD                            # noqa: E402
from wonambi.attr.annotations import create_empty_annotations  # noqa: E402
from wonambi.ioeeg import write_edf as _wedf                  # noqa: E402
from wonambi.utils.simulate import create_data as _cdata      # noqa: E402

REAL_STDOUT = sys.stdout
FAILURES = []
CHECKS = [0]


def say(*a):
    print(*a, file=REAL_STDOUT, flush=True)


def check(item, label, ok, detail=""):
    CHECKS[0] += 1
    say(f"  [{'PASS' if ok else 'FAIL'}] ({item}) {label}"
        + (f"  -> {detail}" if detail else ""))
    if not ok:
        FAILURES.append(f"({item}) {label}: {detail}")


app = QtWidgets.QApplication.instance() or QtWidgets.QApplication(sys.argv)
rng = np.random.default_rng(7)
RUN = 'run-fixture'
_open = QtWidgets.QFileDialog.getOpenFileName


def pick(path):
    QtWidgets.QFileDialog.getOpenFileName = staticmethod(
        lambda *a, **k: (path, ''))


def boxes_driver(log, choice):
    """``_exec_dialog`` stand-in: record a QMessageBox, click ``choice``."""
    def run(box):
        log.append({
            'title': box.windowTitle(), 'text': box.text(),
            'info': box.informativeText(), 'detail': box.detailedText(),
            'buttons': [b.text() for b in box.buttons()],
            'default': (box.defaultButton().text()
                        if box.defaultButton() is not None else None),
            'escape': (box.escapeButton().text()
                       if box.escapeButton() is not None else None)})
        for b in box.buttons():
            if b.text() == choice:
                b.click()
                break
        return 0
    return run


def title_ok(seen_title, expected):
    """macOS shows no title on a QMessageBox and windowTitle() reads ''."""
    return seen_title == expected or (sys.platform == 'darwin'
                                      and seen_title == '')


def make_db(path, subject='sub-fx', identity=None):
    con = fx.open_schema(path)
    fx.add_run(con, RUN)
    con.execute("UPDATE detection_runs SET subject = ?", (subject,))
    rows, _ = fx.make_rows('Cz', 30, RUN, rng)
    fx.insert_rows(con, rows)
    if identity:
        dbwrite.stamp_recording_identity(con, identity)
    con.commit()
    con.close()


def make_edf(path, seconds, s_freq=1.0):
    _wedf(_cdata(datatype='ChanTime', n_trial=1, s_freq=s_freq,
                 chan_name=['Cz'], time=(0, float(seconds))), path)
    return path


def make_xml(path, edf):
    create_empty_annotations(path, _WD(edf))
    return path


def meta_rows(path):
    con = sqlite3.connect(path)
    try:
        return con.execute("SELECT key, value FROM db_meta WHERE key LIKE "
                           "'recording_%' ORDER BY key").fetchall()
    except sqlite3.Error:
        return []
    finally:
        con.close()


def fresh_window():
    win = rg.EventReviewGUI()
    win._ask_reviewer_name = lambda prefill: ('TK', True)
    win.set_reviewer_name('TK')
    return win


say("=" * 78)
say("Headless: review GUI, 4.7.0 first slice")
say("=" * 78)

# ===================================================================== item 8
say("\n== 8. Show other reviewers warning")
SPEC8 = ("Decisions you make while other reviewers' choices are visible are "
         "not independent. Each one is recorded as made with others visible, "
         "and should not be used for inter-rater agreement.")
check('8a', "SHOW_OTHERS_WARNING is the spec text", rg.SHOW_OTHERS_WARNING
      == SPEC8, repr(rg.SHOW_OTHERS_WARNING))
win = fresh_window()
seen = []
win._exec_dialog = boxes_driver(seen, 'Cancel')
_orig_exec = QtWidgets.QMessageBox.exec_
QtWidgets.QMessageBox.exec_ = lambda self: (seen.append(
    {'info': self.informativeText()}), 0)[1]
win._confirm_show_others()
QtWidgets.QMessageBox.exec_ = _orig_exec
check('8b', "_confirm_show_others shows it as the informative text",
      seen and seen[-1]['info'] == SPEC8, repr(seen[-1:]))
win.close()

# ===================================================================== item 6
say("\n== 6. File menu order and status tips")
win = fresh_window()
m_file = next(a.menu() for a in win.menuBar().actions()
              if a.text() == '&File')
texts = ['---' if a.isSeparator() else a.text() for a in m_file.actions()]
check('6a', "File menu reads EEG, Database, Annotation, -, Export, -, Exit",
      texts == ['Open EEG File…', 'Open Database…', 'Open Annotation File…',
                '---', 'Export re-run package…', '---', 'Exit'], repr(texts))
tips = {a.text(): a.statusTip() for a in m_file.actions()}
check('6b', "each open action has its status tip",
      tips['Open EEG File…'] == 'The recording the events were detected on '
      '(.set, .edf, .bdf, .fif). Needed to see waveforms.'
      and tips['Open Database…'] == "The events database detection wrote, in "
      "the recording's wonambi folder ({recording}_neural_events.db or "
      "neural_events.db)."
      and tips['Open Annotation File…'] == "The scorer's sleep staging file "
      "(.xml), not the _review-qc copy.", repr(tips))
win.close()

# ===================================================================== item 2
say("\n== 2. EEG does not match the database's recording")
check('2.4a', "file_belongs walks up to the first sub- folder",
      er.file_belongs('/d/sub-01/ses-1/eeg/x.set', ['01']) is True)
check('2.4b', "no sub- folder and no match: False, not an error",
      er.file_belongs('/d/a/b/c/x.set', ['01']) is False)
check('2.4c', "no subjects: None", er.file_belongs('/d/x.set', []) is None)
check('2.4d', "the walk stops at the first sub- folder (sub-02 is not 01)",
      er.file_belongs('/d/sub-01/sub-02/ses-1/eeg/x.set', ['01']) is False)
check('2.4f', "below a sub- folder, session / run folders are not compared "
      "(sub-1 is neither the ses-1 nor the 1 under sub-10)",
      er.file_belongs('/d/sub-10/ses-1/eeg/sub-10_ses-1_eeg.set',
                      ['sub-1']) is False
      and er.file_belongs('/d/sub-10/BL/1/x.set', ['sub-1']) is False
      and er.file_belongs('/d/sub-10/BL/1/x.set', ['sub-10']) is True)
check('2.4e', "cut layout without sub-: parent folder still matches",
      er.file_belongs('/d/MCI042_BL/eeg/x.set', ['MCI042']) is True)
check('fmt', "fmt_recording example",
      er.fmt_recording('MCI042_BL.set', 14155500, 500)
      == 'MCI042_BL.set: 14,155,500 samples at 500 Hz (7 h 51 min)'
      and er.fmt_recording(None, 100, 1).startswith('unknown file: '),
      er.fmt_recording('MCI042_BL.set', 14155500, 500))

# database stamped with rec.set: 120 samples at 1 Hz; EEG with 240 samples
D2 = os.path.join(TMP, 'sub-fx')
os.makedirs(D2)
DB_ID = os.path.join(D2, 'rec_neural_events.db')
make_db(DB_ID, identity={'recording_file': 'rec.set',
                         'recording_n_samples': 120,
                         'recording_s_freq': 1.0})
EDF_LONG = make_edf(os.path.join(D2, 'sub-fx_long.edf'), 240)
before_meta = meta_rows(DB_ID)
win = fresh_window()
pick(DB_ID)
win.open_database()
check('2.5', "opening the database writes no db_meta identity",
      meta_rows(DB_ID) == before_meta and len(before_meta) == 3,
      repr(meta_rows(DB_ID)))
win.load_eeg_file(EDF_LONG)
app.processEvents()
msg = win.status_bar.currentMessage()
check('2.1', "EEG of 240 samples against a 120-sample identity is unloaded, "
      "the message names both files and says Load rec.set",
      win.eeg_data is None and win.eeg_file_path is None
      and msg.startswith('EEG file unloaded:')
      and 'sub-fx_long.edf' in msg and 'rec.set' in msg
      and 'Load rec.set' in msg
      and er.fmt_recording('sub-fx_long.edf', 240, 1.0) in msg
      and er.fmt_recording('rec.set', 120, 1.0) in msg, repr(msg))
check('2.1b', "message is the module constant filled in",
      msg == rg.EEG_IDENTITY_UNLOADED.format(
          eeg_stem='sub-fx_long',
          current=er.fmt_recording('sub-fx_long.edf', 240, 1.0),
          stored=er.fmt_recording('rec.set', 120, 1.0),
          stored_name='rec.set'), repr(msg))
win.close()

# same length and rate, different name, a subject the name check rejects
D2b = os.path.join(TMP, 'plain')
os.makedirs(D2b)
DB_ID2 = os.path.join(D2b, 'rec_neural_events.db')
make_db(DB_ID2, subject='sub-zz',
        identity={'recording_file': 'rec.set', 'recording_n_samples': 120,
                  'recording_s_freq': 1.0})
EDF_SAME = make_edf(os.path.join(D2b, 'renamed.edf'), 120)
check('2.2pre', "the subject-name check would reject this file",
      er.file_belongs(EDF_SAME, ['sub-zz']) is False)
win = fresh_window()
pick(DB_ID2)
win.open_database()
win.load_eeg_file(EDF_SAME)
note = rg.EEG_IDENTITY_RENAMED_NOTE.format(eeg_stem='renamed',
                                           stored_name='rec.set')
win.eeg_file_path = EDF_SAME
win._unload_msg = None
win._check_recording_files()
check('2.2', "renamed but matching EEG stays loaded, with the note",
      win.eeg_data is not None and win.eeg_file_path == EDF_SAME
      and note in (win.status_bar.currentMessage() or ''),
      repr((win.eeg_file_path, win.status_bar.currentMessage())))
check('2.2b', "note text", note == "renamed has a different name from the "
      "recording this database was built from (rec.set). Length and "
      "sampling rate match, so it is kept.", note)
win.close()

# database without identity: the subject-name messages, byte for byte
D2c = os.path.join(TMP, 'legacy')
os.makedirs(D2c)
DB_OLD = os.path.join(D2c, 'neural_events.db')
make_db(DB_OLD, subject='sub-aa')
EDF_BB = make_edf(os.path.join(D2c, 'sub-bb_task-psg_eeg.edf'), 120)
XML_BB = make_xml(os.path.join(D2c, 'sub-bb_task-psg.xml'), EDF_BB)
win = fresh_window()
pick(DB_OLD)
win.open_database()
win.load_eeg_file(EDF_BB)
m_eeg = win.status_bar.currentMessage()
pick(XML_BB)
win.open_annotation_file()
m_ann = win.status_bar.currentMessage()
check('2.3', "no identity: today's EEG and annotation messages, unchanged",
      m_eeg == "EEG file unloaded: it belongs to sub-bb_task-psg_eeg. Load "
               "the EEG file for sub-aa."
      and m_ann == "Annotation file unloaded: it belongs to sub-bb_task-psg. "
                   "Load the annotation for sub-aa."
      and win.eeg_data is None and win.annot_file_path is None,
      repr((m_eeg, m_ann)))
DB_NOSUB = os.path.join(D2c, 'nosub.db')
make_db(DB_NOSUB, subject='')
win2 = fresh_window()
pick(DB_NOSUB)
win2.open_database()
win2.load_eeg_file(EDF_BB)
win2._check_recording_files()              # the load's own status replaced it
m_ns = win2.status_bar.currentMessage()
check('2.3b', "no identity, no subject: the 'Cannot check' note, unchanged",
      "Cannot check that sub-bb_task-psg_eeg belongs to this database (no "
      "subject recorded). Check it is the right recording." in (m_ns or '')
      and win2.eeg_data is not None, repr(m_ns))
win.close()
win2.close()

# ===================================================================== item 4
say("\n== 4. Annotation file is the review copy or the re-run sidecar")
R = os.path.join(TMP, 'R')
os.makedirs(os.path.join(R, 'qc_backup', '20261019T101500Z'))
EDF_R = make_edf(os.path.join(R, 'sub-fx_eeg.edf'), 120)
X = make_xml(os.path.join(R, 'X.xml'), EDF_R)
XQC = os.path.join(R, 'X_review-qc.xml')
shutil.copy(X, XQC)
win = fresh_window()
log = []
win._exec_dialog = boxes_driver(log, "Open scorer's file")
pick(XQC)
win.open_annotation_file()
b = log[-1] if log else {}
check('4.1', "review-qc with X.xml present: the dialog, three buttons, "
      "default 'Open scorer's file'; choosing it loads X.xml",
      title_ok(b.get('title'), rg.NOT_SCORER_TITLE)
      and b.get('text') == rg.NOT_SCORER_REVIEW_QC_TEXT.format(
          basename='X_review-qc.xml')
      and b.get('info') == "Scorer's file: X.xml"
      and sorted(b.get('buttons', [])) == sorted(
          ["Open scorer's file", 'Continue anyway', 'Cancel'])
      and b.get('default') == "Open scorer's file"
      and b.get('escape') == 'Cancel'
      and win.annot_file_path == X, repr((b, win.annot_file_path)))
log.clear()
win._exec_dialog = boxes_driver(log, 'Continue anyway')
win.open_annotation_file()
check('4.2', "Continue anyway loads the review copy; status says it is not "
      "the scorer's file", win.annot_file_path == XQC
      and '(not the scorer\'s file)' in win.status_bar.currentMessage(),
      repr((win.annot_file_path, win.status_bar.currentMessage())))
before = (win.annot_file_path, win.annotations)
pick(X)
win.open_annotation_file()                 # back to X, no dialog
check('4.6', "a normal X.xml opens with no dialog",
      len(log) == 1 and win.annot_file_path == X, repr(len(log)))
before = (win.annot_file_path, win.annotations)
win._exec_dialog = boxes_driver(log, 'Cancel')
pick(XQC)
win.open_annotation_file()
check('4.3', "Cancel changes nothing",
      (win.annot_file_path, win.annotations) == before,
      repr(win.annot_file_path))
# rerun sidecar: scorer resolves to R/Y.xml, ignoring the copies
R2 = os.path.join(TMP, 'R2')
TS = os.path.join(R2, 'qc_backup', '20261019T101500Z')
os.makedirs(TS)
EDF_R2 = make_edf(os.path.join(R2, 'sub-fx_eeg.edf'), 120)
Y = make_xml(os.path.join(R2, 'Y.xml'), EDF_R2)
shutil.copy(Y, os.path.join(R2, 'Y_review-qc.xml'))
shutil.copy(Y, os.path.join(R2, 'Y.xml.bak'))
SIDE = os.path.join(TS, 'rerun_sidecar.xml')
shutil.copy(Y, SIDE)
check('4.4', "rerun_sidecar.xml: scorer is R/Y.xml (review-qc and .bak "
      "ignored)", er.scorer_file_for(SIDE) == ('rerun_sidecar', Y, R2),
      repr(er.scorer_file_for(SIDE)))
R3 = os.path.join(TMP, 'R3')
TS3 = os.path.join(R3, 'qc_backup', 'ts')
os.makedirs(TS3)
os.makedirs(os.path.join(R3, 'wonambi'))
Z = make_xml(os.path.join(R3, 'wonambi', 'Z.xml'), EDF_R2)
shutil.copy(Z, os.path.join(TS3, 'rerun_sidecar.xml'))
check('4.4b', "rerun_sidecar.xml with the scorer file in R/wonambi: found",
      er.scorer_file_for(os.path.join(TS3, 'rerun_sidecar.xml'))[1] == Z)
log.clear()
win._exec_dialog = boxes_driver(log, 'Cancel')
pick(SIDE)
win.open_annotation_file()
b = log[-1] if log else {}
check('4.4c', "sidecar dialog text names the snapshot copy",
      b.get('text') == rg.NOT_SCORER_SIDECAR_TEXT.format(
          basename='rerun_sidecar.xml')
      and b.get('info') == "Scorer's file: Y.xml", repr(b))
# scorer missing: default Cancel, 'Choose scorer's file…'
LONE = os.path.join(TMP, 'lone')
os.makedirs(LONE)
LQC = os.path.join(LONE, 'W_review-qc.xml')
shutil.copy(X, LQC)
log.clear()
pick(LQC)
win.open_annotation_file()
b = log[-1] if log else {}
check('4.5', "scorer missing: 'Choose scorer's file…', default Cancel",
      b.get('default') == 'Cancel'
      and "Choose scorer's file…" in b.get('buttons', [])
      and b.get('info') == "The scorer's file was not found next to it.",
      repr(b))
win.close()

# ============================================================ review context
say("\n== Review context: sample_id, blind, undo, outside-sample warning")
P = os.path.join(TMP, 'sample.db')
con = fx.open_schema(P)
fx.add_run(con, RUN, figures=True)
for i, ch in enumerate(['Fz', 'F3', 'Cz', 'C3', 'Pz', 'P3', 'T7', 'T8',
                        'O1', 'O2']):
    rows, _ = fx.make_rows(ch, 80, RUN, rng, off_band=0.06 + 0.01 * (i % 5),
                           low_prom=0.3, t0=0.0, figures=True)
    fx.insert_rows(con, rows)
con.commit()
con.close()
win = rg.EventReviewGUI()
win.db = rg.EventDatabase(P)
win.qc_widget.evt_combo.blockSignals(True)
win.qc_widget.evt_combo.setCurrentText('spindle')
win.qc_widget.evt_combo.blockSignals(False)
win._ask_reviewer_name = lambda prefill: ('TK', True)
win.refresh_qc_dashboard()
win.wait_population()
win.show()
app.processEvents()
win.on_qc_drill('Fz', switch_tab=True)


def drive(dlg):
    dlg.size_spin.setValue(40)
    dlg.seed_spin.setValue(3)
    dlg.refresh_preview()
    return QtWidgets.QDialog.Accepted


win._exec_dialog = drive
win._open_draw_dialog()
app.processEvents()
sid = win._sample['id']
win._start_sample()
app.processEvents()
ep = win.epochs_panel


def row(u, who='TK'):
    return win.db.get_review(u, who) or {}


def goto(u):
    """Select ``u`` outside or inside sample mode."""
    ch = win._sample['rows'][u]['channel'] if u in win._sample['rows'] \
        else None
    if ch and ep._channel != ch:
        win.on_qc_drill(ch, switch_tab=False)
    ep.select_event(u)
    app.processEvents()


u1 = win.selected_event_uuid
win._show_others = False
win._write_decision('accept', None)
r1 = row(u1)
check('B1', "sample-mode decision stores the sample's id and blind = 1",
      r1.get('sample_id') == sid and r1.get('blind') == 1, repr(r1))
u2 = win.selected_event_uuid
check('B1pre', "auto-advance moved to another sample event", u2 != u1
      and u2 in win._sample['rows'], repr(u2))
win._show_others = True
win._write_decision('accept', None)
r2 = row(u2)
check('8c', "decision with others shown stores blind = 0",
      r2.get('blind') == 0 and r2.get('sample_id') == sid, repr(r2))
goto(u2)
win._show_others = False
win._write_decision('unsure', None)
r2b = row(u2)
win._undo()
r2c = row(u2)
check('8d', "undo of a changed decision restores blind and sample_id",
      r2b.get('decision') == 'unsure' and r2b.get('blind') == 1
      and r2c.get('decision') == 'accept' and r2c.get('blind') == 0
      and r2c.get('sample_id') == sid, repr((r2b, r2c)))
win._exit_sample()
app.processEvents()
# outside sample mode, on an event TK labelled in the sample
log = []
win._exec_dialog = boxes_driver(log, 'Cancel')
goto(u1)
ok = win._write_decision('reject', 'artefact')
b = log[-1] if log else {}
check('B2a', "outside sample mode on a sample-labelled event: the warning, "
      "Cancel by default; Cancel keeps the sample label",
      ok is False and b.get('text') == rg.DECIDE_OUTSIDE_SAMPLE_TEXT
      == "You labelled this event in the review sample. Change it here?"
      and b.get('info') == rg.DECIDE_OUTSIDE_SAMPLE_INFO
      == ("A change made outside the sample replaces your sample label, and "
          "the event stops counting toward the sample's precision. To keep "
          "it in the estimate, change it in the sample (Review \u25b8 "
          "Resume review sample).")
      and b.get('default') == 'Cancel' and b.get('escape') == 'Cancel'
      and sorted(b.get('buttons', [])) == ['Cancel', 'Change anyway']
      and row(u1).get('decision') == 'accept'
      and row(u1).get('sample_id') == sid, repr((b, row(u1))))
log.clear()
win._exec_dialog = boxes_driver(log, 'Change anyway')
goto(u1)
win._write_decision('reject', 'artefact')
check('B2b', "Change anyway stores a browsing decision (sample_id NULL)",
      len(log) == 1 and row(u1).get('decision') == 'reject'
      and row(u1).get('sample_id') is None, repr(row(u1)))
win._undo()
check('B2c', "undo brings the sample label back",
      row(u1).get('decision') == 'accept' and row(u1).get('sample_id') == sid
      and row(u1).get('blind') == 1, repr(row(u1)))
log.clear()
goto(u2)
win._write_decision('accept', None)        # same call: a comment re-save
check('B2d', "re-saving the same decision outside the sample keeps its "
      "context and asks nothing", not log and row(u2).get('sample_id') == sid
      and row(u2).get('blind') == 0, repr((log, row(u2))))
free = next(u for u in ep._ev['uuid'] if u not in win._sample['rows'])
goto(free)
win._write_decision('accept', None)
check('B3', "a browsing decision on a non-sample event: no dialog, "
      "sample_id NULL, blind 1", not log and row(free).get('sample_id') is None
      and row(free).get('blind') == 1, repr(row(free)))
# a write the database refuses is shown in a dialog
log.clear()
win._exec_dialog = boxes_driver(log, 'OK')
_add = win.db.add_review


def refuse(*a, **k):
    raise sqlite3.OperationalError('attempt to write a readonly database')


goto(free)                                  # auto-advance moved on
win.db.add_review = refuse
win._write_decision('reject', 'artefact')
win.db.add_review = _add
b = log[-1] if log else {}
check('W1', "a refused write shows a dialog with the database's message",
      title_ok(b.get('title'), rg.DECISION_NOT_SAVED_TITLE)
      and 'attempt to write a readonly database' in b.get('detail', '')
      and b.get('info') == rg.WRITE_FAILED_INFO == (
          "The database did not save the change. It may have been moved or "
          "renamed, be read-only, or be open in another program. Reopen it "
          "with File \u25b8 Open Database\u2026 and try again. Show "
          "Details\u2026 has the database's own message.")
      and row(free).get('decision') == 'accept', repr(b))
evp = win.detail_dock_w.event_panel
shown = ({d: bt.isChecked() for d, bt in evp.btn.items()},
         (ep._reviews.get(free) or (None,))[0])
check('W2', "after the refused reject the event list and the decision "
      "buttons show the stored accept, not the reject that failed",
      shown == ({'accept': True, 'reject': False, 'unsure': False}, 'accept')
      and win.selected_event_uuid == free, repr(shown))
win.close()

QtWidgets.QFileDialog.getOpenFileName = _open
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
