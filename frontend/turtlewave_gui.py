#!/usr/bin/env python3

"""
TurtleWave hdEEG GUI
A graphical user interface for the TurtleWave hdEEG package, combining annotation
and spindle detection functionalities in a user-friendly interface.

Importing this module sets the environment variable
``TURTLEWAVE_QUIET_WONAMBI=1`` when it is not already set (``setdefault``),
before the first ``turtlewave_hdEEG`` import, so the GUI does not print
Wonambi's two harmless DeprecationWarnings. Export
``TURTLEWAVE_QUIET_WONAMBI=0`` to see them.
"""

import os
import sqlite3
import sys
import threading
import json
from datetime import datetime

from PyQt5 import QtWidgets, QtCore, QtGui
from PyQt5.QtWidgets import (QApplication, QMainWindow, QTabWidget, QWidget, QVBoxLayout, 
                            QHBoxLayout, QLabel, QLineEdit, QPushButton, QFileDialog, 
                            QGroupBox, QCheckBox, QListWidget, QListWidgetItem, QComboBox, 
                            QSpinBox, QDoubleSpinBox, QTextEdit, QMessageBox, QFrame,
                            QSplitter, QAbstractItemView, QProgressBar)
import logging

# Try importing the required packages
# Hide Wonambi's two harmless DeprecationWarnings (the fooof notice and a
# NumPy scalar conversion) in the GUI. The library reads this variable before
# its first Wonambi import, so it must be set before the import below; a call
# after it would be too late for the fooof notice. setdefault: export
# TURTLEWAVE_QUIET_WONAMBI=0 to see the warnings.
os.environ.setdefault('TURTLEWAVE_QUIET_WONAMBI', '1')

try:
    from turtlewave_hdEEG import LargeDataset, XLAnnotations, ParalEvents, ParalSWA, ParalKC, CustomAnnotations
    from turtlewave_hdEEG.extensions import ImprovedDetectSlowWave, ImprovedDetectSpindle, ImprovedDetectKComplex
    # Single source of truth for the '{lo}-{hi}Hz' filename token, shared with
    # the detectors so any filename this GUI builds matches what the library
    # writes.
    #
    # The rest of these are the database-era result path. Detection no longer
    # writes per-channel JSON: neural_events.db is the store of record, so the
    # GUI resolves the target up front (resolve_db_target), checks afterwards
    # that every requested channel is accounted for (verify_channel_coverage),
    # derives density from the stored denominator (event_density), and offers
    # a flat CSV on demand (export_events_to_csv).
    #
    # resolve_stage_tokens translates a requested stage set into the tokens
    # actually stored, so a post-run count reads joint-token rows
    # ('NREM2NREM3') and legacy per-epoch rows ('NREM2', 'NREM3') alike.
    from turtlewave_hdEEG.dbwrite import (fmt_freq_token, resolve_db_target,
                                          verify_channel_coverage,
                                          export_events_to_csv,
                                          resolve_stage_tokens,
                                          join_stage_token)
    from turtlewave_hdEEG.density import event_density
    # The reject-set vocabulary. Imported rather than restated so the GUI can
    # never offer a type the library does not know, nor drift from the default
    # set the detectors apply when nothing is passed.
    from turtlewave_hdEEG.utils import (DEFAULT_REJECT_TYPES,
                                        KNOWN_REJECT_TYPES, reject_key)
    # Published-filter slow-wave methods (Ngo2015, Staresina2015): their band
    # and duration come from Wonambi's defaults, owned by the library so the
    # GUI and the detectors agree on the stored band token.
    from turtlewave_hdEEG.utils import (PUBLISHED_BAND_SW_METHODS,
                                        published_sw_band,
                                        published_sw_duration)
    # DeltaZC (delta waves): the library builds and reads the method token
    # and owns the fixed band, duration and filter; the GUI formats none of
    # them.
    from turtlewave_hdEEG.utils import (DELTAZC_METHOD, deltazc_token,
                                        parse_deltazc_token, event_kind,
                                        fixed_sw_band, fixed_sw_duration,
                                        DELTAZC_FILTER_ORDER, MAD_SCALE)

    #from wonambi.dataset import Dataset as WonambiDataset
except ImportError as e:
    print(f"Error importing TurtleWave hdEEG package: {e}")
    # Keep the module importable without the library so a missing dependency
    # shows up as one error at startup rather than a NameError per widget.
    DEFAULT_REJECT_TYPES = ('Artefact',)
    KNOWN_REJECT_TYPES = ('Artefact', 'Arousal', 'Resp', 'Move', 'Snore')

    def reject_key(reject_types):
        """The library's key: the set sorted and comma-joined."""
        if isinstance(reject_types, str):
            reject_types = [reject_types]
        return ','.join(sorted({str(t).strip() for t in reject_types or ()
                                if str(t).strip()}))
    PUBLISHED_BAND_SW_METHODS = ('Ngo2015', 'Staresina2015')

    def published_sw_band(method):
        raise RuntimeError("TurtleWave hdEEG library not available; "
                           f"cannot look up the published band of {method}")

    def published_sw_duration(method):
        raise RuntimeError("TurtleWave hdEEG library not available; "
                           f"cannot look up the published duration of {method}")

    DELTAZC_METHOD = 'DeltaZC'
    DELTAZC_FILTER_ORDER = None
    MAD_SCALE = 1.4826

    def deltazc_token(rule='P', value=75):
        raise RuntimeError("TurtleWave hdEEG library not available; "
                           "cannot build a DeltaZC method name")

    def parse_deltazc_token(token):
        raise RuntimeError("TurtleWave hdEEG library not available; "
                           f"cannot read the DeltaZC method name {token}")

    def fixed_sw_band(method):
        raise RuntimeError("TurtleWave hdEEG library not available; "
                           f"cannot look up the fixed band of {method}")

    def fixed_sw_duration(method):
        raise RuntimeError("TurtleWave hdEEG library not available; "
                           f"cannot look up the fixed duration of {method}")

    def event_kind(event_type, method):
        """Library absent: no delta waves, every row is its event type."""
        return event_type

try:
    from frontend.db_connect import connect_events_db
except ImportError:  # run as a script: frontend/ is on sys.path, not its parent
    from db_connect import connect_events_db

# Database naming and recording identity (4.7). Optional so the module still
# imports against an older library; the GUI then keeps the pre-4.7 name and
# skips the identity check. Read-only use: the GUI never stamps identity.
try:
    from turtlewave_hdEEG.dbwrite import (DatabaseFolderConflict,
                                          db_name_for, recording_identity,
                                          stored_recording_identity,
                                          check_recording_identity)
except ImportError:
    DatabaseFolderConflict = None
    db_name_for = recording_identity = None
    stored_recording_identity = check_recording_identity = None

try:
    from frontend.event_review import (fmt_recording, EVENT_PLURAL,
                                       turtlewave_version, VERSION_TOOLTIP)
except ImportError:  # run as a script
    from event_review import (fmt_recording, EVENT_PLURAL,
                              turtlewave_version, VERSION_TOOLTIP)

# Scoring changed since a scope's events were detected (4.7). Optional like
# the identity helpers above: an older library has no check and no refusal.
try:
    from turtlewave_hdEEG.dbwrite import stale_scoring_channels
except ImportError:
    stale_scoring_channels = None

#: Database in the output folder belongs to another recording (spec 1a/1b).
DB_OTHER_TITLE = 'Database belongs to another recording'
DB_MISMATCH_TEXT = (
    "The database in this output folder was built from a different "
    "recording. This recording's events cannot be added to it.")
DB_MISMATCH_INFO = (
    "Database: {db_basename}\n"
    "  built from {stored}\n"
    "This recording:\n"
    "  {current}\n"
    "\n"
    "Choose the output folder that belongs to this recording.")
#: The folder holds both neural_events.db and <stem>_neural_events.db for
#: this recording (DatabaseFolderConflict reason 'both_names').
DB_BOTH_TITLE = 'Two databases for this recording'
DB_BOTH_TEXT = (
    "This output folder holds two databases for this recording. TurtleWave "
    "will not guess which one to add events to.")
DB_BOTH_INFO = (
    "Found: {names}\n"
    "\n"
    "Move the one you do not want out of this folder, then run again. Check "
    "which one holds your review decisions before you delete either.")
DB_SHOW_FOLDER = 'Show folder'
DB_BOTH_LOG = 'Blocked: {wonambi_dir} holds two databases for {set_path}: {names}.'

#: Minimum width of the dialogs whose lines the user compares (sign-off C3).
DIALOG_MIN_WIDTH = 560
DB_CHOOSE_FOLDER = 'Choose output folder\u2026'
DB_CLOSE = 'Close'
DB_BLOCKED_STATUS = (
    "Output folder holds another recording's database. Choose another "
    "output folder before running detection.")
DB_BOTH_STATUS = (
    "Output folder holds two databases for this recording. Move one out of "
    "the folder before running detection.")
DB_SOFT_NOTE = (
    "Note: this database was built from {stored_name}{stored_start}; this "
    "recording is {set_basename}{start}. Length and sampling rate match, so "
    "it is treated as the same recording.")
#: The EEG Data File names another file than the loaded recording (browsed
#: or typed, not loaded).
DATA_NOT_LOADED_TITLE = 'EEG file not loaded'
DATA_NOT_LOADED_TEXT = (
    "The EEG Data File was changed but not loaded. Detection runs on the "
    "recording that is loaded, not on the new file.")
DATA_NOT_LOADED_INFO = (
    "Loaded: {loaded_basename}\n"
    "EEG Data File: {box_basename}\n"
    "\n"
    "Click Load Data to load the new file, or set the EEG Data File back to "
    "{loaded_basename}.")
DATA_NOT_LOADED_STATUS = (
    "EEG Data File changed but not loaded. Click Load Data before running "
    "detection.")
DATA_NOT_LOADED_LOG = (
    "Blocked: the EEG Data File {box_path} is not the loaded recording "
    "{loaded_path}; click Load Data.")

#: A Run whose scope already has events, on some of its channels, detected
#: under another scoring file (spec Round 3, R3.2).
SCORING_CHANGED_TITLE = "Scoring changed since these events were detected"
SCORING_CHANGED_TEXT = (
    "The sleep scoring has changed since {method} {event_plural} on "
    "{n_channels} were detected. Running again would add new events beside "
    "the old ones and count them twice.")
SCORING_CHANGED_INFO = (
    "{event_plural}, {method}, {band}, {stages}\n"
    "Channels: {channels}\n"
    "{others_line}"
    "Database: {db_basename}\n"
    "\n"
    "Replace deletes the {method} {event_plural} on {these_channels} and "
    "detects them again with the current scoring. Other channels and methods are not "
    "changed. A review decision moves to the new event of the same method "
    "and band that starts within 0.1 s of the old one, when there is exactly "
    "one; otherwise it is kept in the database but no longer appears in the "
    "review GUI.")
#: Added to SCORING_CHANGED_INFO when stale channels exist outside the run.
SCORING_CHANGED_OTHERS = (
    "{k} other channels also have events from the old scoring and are not in "
    "this run.\n")
SCORING_CHANGED_OTHER_ONE = (
    "1 other channel also has events from the old scoring and is not in this "
    "run.\n")
SCORING_CHANGED_REPLACE = 'Replace and re-run'
SCORING_CHANGED_CANCEL = 'Cancel'
SCORING_CHANGED_CANCEL_STATUS = (
    "Detection not run: {method} {event_plural} on {n_channels} were "
    "detected with a different scoring.")
SCORING_CHANGED_REPLACE_STATUS = (
    "Replacing {method} {event_plural} on {n_channels} with the current "
    "scoring\u2026")
SCORING_CHANGED_LOG = (
    "Scoring changed since {event_type} / {method} / {band} / {stages} was "
    "detected on {n_channels} ({channels_all}) in {db_path}; {outcome}.")
REVIEW_CARRYOVER_LOG = (
    "Review decisions: {moved} moved to new events, {kept} kept without a "
    "matching event.")


def n_channels(n):
    """``'1 channel'`` or ``'{n} channels'``."""
    return '1 channel' if n == 1 else f"{n} channels"


def these_channels(n):
    """``'this channel'`` or ``'these channels'``."""
    return 'this channel' if n == 1 else 'these channels'


#: Channels named in the informative text before "and {k} more".
SCORING_CHANGED_MAX_LISTED = 12
DB_FOUND_LOG = 'Found existing neural events database: {path}'
DB_NEW_LOG = 'A new database will be created for this recording: {path}'

#: Output Directory inside a re-run snapshot (spec 3).
SNAPSHOT_TITLE = 'Output folder is a re-run snapshot'
SNAPSHOT_TEXT = (
    "This folder is a snapshot made by the review GUI's re-run package. "
    "Detection results must go to the recording folder, not into the "
    "snapshot.")
SNAPSHOT_INFO = 'Use the recording folder instead?\n\n{recording_folder}'
SNAPSHOT_NO_RECORDING_INFO = (
    'Choose the recording folder that holds the wonambi folder.')
SNAPSHOT_USE = 'Use recording folder'
SNAPSHOT_CANCEL = 'Cancel'


def _native(path):
    """``path`` with the platform's separators, for display."""
    return QtCore.QDir.toNativeSeparators(str(path)) if path else ''


def _min_width(box, width=None):
    """Keep a QMessageBox at least ``DIALOG_MIN_WIDTH`` px wide, so the
    lines the user compares do not wrap: a spacer across the last row of its
    grid layout."""
    lay = box.layout()
    if lay is None or not hasattr(lay, 'rowCount'):
        return
    lay.addItem(QtWidgets.QSpacerItem(width or DIALOG_MIN_WIDTH, 0,
                                      QtWidgets.QSizePolicy.Minimum,
                                      QtWidgets.QSizePolicy.Expanding),
                lay.rowCount(), 0, 1, lay.columnCount())


def _detection_settings():
    """The detection GUI's ``QSettings`` (org ``turtlewave``, app
    ``turtlewave_gui``) in ``QSettings.defaultFormat()``, the review GUI's
    pattern, so a test's temporary format is honoured."""
    return QtCore.QSettings(QtCore.QSettings.defaultFormat(),
                            QtCore.QSettings.UserScope, 'turtlewave',
                            'turtlewave_gui')


def snapshot_recording_folder(path):
    """Whether ``path`` is inside a re-run snapshot, and its recording folder.

    A snapshot is any folder with a ``qc_backup`` component in its path, or
    one that directly holds ``rerun_sidecar.xml``. The recording folder is
    the parent of the ``qc_backup`` component, and only when it holds a
    ``wonambi`` folder.

    Returns
    -------
    tuple
        ``(is_snapshot, recording_folder or None)``.
    """
    if not path:
        return False, None
    p = os.path.abspath(os.path.expanduser(str(path)))
    parts = p.split(os.sep)
    if 'qc_backup' in parts:
        i = parts.index('qc_backup')
        rec = os.sep.join(parts[:i]) or os.sep
        return True, (rec if os.path.isdir(os.path.join(rec, 'wonambi'))
                      else None)
    if os.path.isfile(os.path.join(p, 'rerun_sidecar.xml')):
        return True, None
    return False, None


# Channel-type rule, Dataset Information text and load-failure wording, shared
# with the review GUI. Qt-free.
try:
    from frontend.channel_types import (ChannelTypeSummary, format_dataset_info,
                                        load_failure_message)
except ImportError:  # run as a script
    from channel_types import (ChannelTypeSummary, format_dataset_info,
                               load_failure_message)


def _as_names(channels):
    """Channel names as a list of str; ``None`` and numpy arrays are fine."""
    return [] if channels is None else [str(c) for c in channels]


#: The single event scan XLAnnotations offers, and what it actually writes.
#: ``add_artefacts_from_events`` walks the EEGLAB event list once and adds
#: Artefact, Arousal, Resp, Move and Snore annotations in the same pass, so
#: artefacts and arousals cannot be imported independently of each other.
ANNOTATION_EVENT_STEP = (
    'add_artefacts_from_events',
    "artefact and arousal events (plus respiratory, movement and snore)",
)

#: Staging import. Returns False when the recording header carries no staging.
ANNOTATION_STAGE_STEP = (
    'add_stages_from_header',
    "sleep stages from the recording header",
)

LINKED_EVENT_TOOLTIP = (
    "Artefacts and arousals are read from one pass over the recording's "
    "event list, so ticking either one imports both\n(along with any "
    "respiratory, movement and snore events found)."
)

#: Fallback min/max spindle duration, in seconds, for the spindle tab's shared
#: duration spinboxes. Used only when the selected method's detector leaves a
#: bound unset -- Ray2015 has no upper limit -- so the spinbox still shows a
#: deterministic value instead of whatever the previously selected method left
#: behind. Every other method's bounds come from the detector itself.
SPINDLE_FALLBACK_DURATION = (0.5, 3.0)

#: Canonical order for every reject set this GUI builds, logs or displays.
#:
#: FIXED, not sorted, and never derived from ``DEFAULT_REJECT_TYPES`` (4.8
#: shrank the default to Artefact only, which would have reordered every
#: panel, echo and log line), so a set reads the same in the log, in the panel
#: and in the four tab echoes no matter what order the boxes were ticked in,
#: or what the default is. It is deliberately NOT
#: the database key order -- the library sorts the key alphabetically, where
#: 'Arousal' precedes 'Artefact'. The rule, and the reason this GUI offers no
#: token accessor of its own: every HUMAN-facing string comes from
#: :func:`reject_types_display` over this order, every STORED or COMPARED value
#: comes from :func:`turtlewave_hdEEG.utils.reject_key`, and nothing here
#: reimplements the key. Two comma-joined spellings of one set is the class of
#: bug this release exists to remove.
REJECT_TYPE_ORDER = ('Artefact', 'Arousal', 'Move', 'Resp', 'Snore')

#: Any known type the library gained that this GUI's order does not name yet,
#: appended so a new reject type is still offered rather than silently dropped.
REJECT_TYPE_ORDER = REJECT_TYPE_ORDER + tuple(
    t for t in KNOWN_REJECT_TYPES if t not in REJECT_TYPE_ORDER)

#: Stored token -> the word a sleep researcher uses. The token is what goes into
#: the detector call, the log and the database; the label is only ever shown.
REJECT_TYPE_LABELS = {
    'Artefact': 'Artefact',
    'Arousal': 'Arousal',
    'Move': 'Movement',
    'Resp': 'Respiratory',
    'Snore': 'Snoring',
}

#: One line each, on the Setup checkboxes. Says what the type is and WHY it is
#: or is not excluded by default, because that is the part a researcher cannot
#: work out from the label.
REJECT_TYPE_TOOLTIPS = {
    'Artefact': (
        "Segments the scorer flagged as bad signal, plus EEGLAB reject flags "
        "and splice (boundary) markers - never searched for events."),
    'Arousal': (
        "Cortical arousals scored on the EEG. Not excluded by default since "
        "4.8.0; earlier versions excluded them. Tick to leave arousal time "
        "out of the search. Methods that set their threshold from the whole "
        "analysed signal (Moelle2011, Ferrarelli2007 and others) can miss "
        "events when arousals are left in; the run log warns when this "
        "applies."),
    'Move': (
        "Body movements and leg movements marked in the annotation file. Not "
        "excluded by default since 4.8.0; earlier versions excluded them. "
        "Electrode movement can cause large slow deflections that "
        "amplitude-threshold slow-wave and K-complex detectors take for "
        "events, so consider ticking it for those runs."),
    'Resp': (
        "Apnoeas, hypopnoeas and desaturations, scored on airflow and "
        "oximetry, not on the EEG. Not excluded by default: removing all "
        "respiratory time would remove sleep in proportion to how severe a "
        "patient's apnoea is."),
    'Snore': (
        "Snoring and jaw-clench events from the acoustic/vibration channel - "
        "left in by default because snoring artefact sits around 30 Hz, above "
        "the spindle and slow-oscillation bands the detectors filter to, and "
        "in habitual snorers this mask can cover most of the night."),
}

#: The exclusion set every run before 4.4.0 used. Those runs had exactly two
#: booleans and no way to say anything else, so this is what an unrecorded set
#: WAS - not a guess at today's default.
PRE_4_4_REJECT_TYPES = ('Artefact', 'Arousal')

#: Tooltip of the group's Restore defaults button (4.8.0 spec 1).
RESTORE_DEFAULTS_TIP = ("Back to Artefact only, the set every detector "
                        "applies when nothing is passed (since 4.8.0).")

#: The Setup group's notice of the 4.8.0 default change, its two buttons, and
#: the QSettings key that remembers Got it (the running version string).
REJECT_DEFAULT_NOTICE = (
    "Changed in 4.8.0: only Artefact is excluded by default. Earlier versions "
    "also excluded Arousal and Movement. Counts and densities from the two "
    "settings cover different amounts of sleep and are not comparable. To "
    "match runs made before 4.8.0, tick Arousal and Movement.")
REJECT_DEFAULT_TICK = 'Tick Arousal and Movement'
REJECT_DEFAULT_GOT_IT = 'Got it'
REJECT_DEFAULT_TICK_LOG = (
    "Ticked Arousal and Movement to match runs made before 4.8.0.")
REJECT_NOTICE_KEY = 'detection/reject_default_notice_dismissed'
#: Once per session, after a run's "Excluding: ..." line, when the ticked set
#: is the 4.8.0 default.
REJECT_DEFAULT_LOG = (
    "Note: since 4.8.0 the default excludes Artefact only; earlier versions "
    "also excluded Arousal and Movement. Do not pool this run's counts or "
    "densities with runs made under the earlier default.")

#: Pre-run check (4.8.0 spec 1, Amendment B): one scope (event type, method,
#: band) keeps one exclusion set. Dialog 1: the scope holds one set that
#: differs from the ticked one. Nothing is ever deleted from here.
EXCLUSION_DIFFERS_TITLE = "Exclusion set differs from earlier runs"
EXCLUSION_DIFFERS_TEXT = (
    "This database holds {events} ({method} {lo:g}–{hi:g} Hz) detected "
    "with {recorded} excluded. This run would exclude {ticked}.")
EXCLUSION_DIFFERS_INFO = (
    "Counts and densities from different exclusion sets cover different "
    "amounts of sleep, so a database keeps one set for each kind of event, "
    "method and band. The default changed in 4.8.0: earlier runs excluded "
    "Artefact, Arousal and Movement unless set otherwise.")
EXCLUSION_KEEP_INFO = (
    "Use the earlier set: this run excludes {recorded}. Nothing is deleted.")
EXCLUSION_NEW_FOLDER_INFO = (
    "To detect with {ticked} excluded instead, cancel and choose a new Output "
    "Directory: the run then writes a new database.")
EXCLUSION_DETAILS = "Database: {db_path}"
EXCLUSION_USE_EARLIER = 'Use the earlier set'
EXCLUSION_CANCEL = 'Cancel'
EXCLUSION_USE_LOG = (
    "Exclusion set changed to the one recorded for earlier runs in this "
    "database: {recorded}.")
EXCLUSION_CANCEL_STATUS = (
    "Detection not run: {method} {events} in this database were detected "
    "with {recorded} excluded.")
EXCLUSION_CANCEL_LOG = "Exclusion set check: run cancelled."

#: Dialog 2: the scope already holds two or more sets. Nothing to choose.
EXCLUSION_MIXED_TITLE = "Exclusion sets are mixed in this database"
EXCLUSION_MIXED_TEXT = (
    "This database holds {events} ({method} {lo:g}–{hi:g} Hz) detected under "
    "{k} different exclusion sets: {sets}. Detection cannot add to them with "
    "any exclusion set.")
EXCLUSION_MIXED_INFO = (
    "Densities for these events cannot be computed until every channel uses "
    "one set.\n\nTo detect now, choose a new Output Directory: the run then "
    "writes a new database.\n\nTo bring this database back to one set, "
    "re-detect every channel holding these events with one set in a single "
    "scripted run (see Re-run detection on channels in the documentation).")
EXCLUSION_MIXED_DETAILS = "Database: {db_path}\nSets:\n{sets}"
EXCLUSION_CLOSE = 'Close'
EXCLUSION_MIXED_STATUS = (
    "Detection not run: {method} {events} in this database are under {k} "
    "exclusion sets. Choose a new Output Directory to detect them.")
EXCLUSION_MIXED_LOG = (
    "Exclusion set check: {method} {events} ({lo:g}–{hi:g} Hz) in {db_path} "
    "are under {k} exclusion sets ({sets}); run not started.")

#: The worker's error path when the library's reject-set check (check 4 of
#: assert_stage_format_compatible) fires anyway. The library text goes to
#: Show Details only.
EXCLUSION_BACKSTOP_TITLE = "Detection stopped"
EXCLUSION_BACKSTOP = (
    "Detection stopped: this database holds {method} {events} detected with "
    "another exclusion set, so TurtleWave did not add to them. Click Run "
    "again to see the choices.")
#: How the backstop recognises check 4 when the library has no
#: RejectSetChangedError: a phrase of its message.
EXCLUSION_CHECK4_PHRASE = 'detected with reject set(s)'

#: ``pac_coupling.reject_types`` of rows whose set is unknown (written before
#: 4.8). Restated from ``turtlewave_hdEEG.dbwrite.PAC_REJECT_NOT_RECORDED`` so
#: this module needs no library import to read a database.
PAC_REJECT_NOT_RECORDED = '<not recorded>'

#: The scope's runs are recorded but none of its events are left (the runs
#: found none, or the events table is missing): no dialog, this line.
EXCLUSION_EMPTY_SCOPE_LOG = (
    "Earlier runs of {method} {events} ({lo:g}–{hi:g} Hz) in this database "
    "left no events, so this run is not held to their exclusion set "
    "({recorded}) and excludes {ticked}.")

#: The pre-run check could not read the database within
#: GATE_BUSY_TIMEOUT_SECONDS (another process holds it): the run is not
#: started. DB_BUSY_STATUS in the status bar, DB_BUSY_LOG (native separators)
#: in the log.
DB_BUSY_STATUS = ("Detection not run: another program is using the database. "
                  "Try Run again when it has finished.")
DB_BUSY_LOG = (
    "Detection not run: {db_path} is locked by another program (for example "
    "another detection run or a script writing to it). Nothing was written. "
    "Try Run again when it has finished; if it stays locked with nothing else "
    "running, the database may be on a network drive, so copy it to a local "
    "disk.")
GATE_BUSY_TIMEOUT_SECONDS = 3.0
#: SQLite's own messages for SQLITE_BUSY and SQLITE_LOCKED. Matched at the
#: start of the error text, so a schema error that merely names a table or
#: column called "locked" or "busy" is not taken for a held database.
SQLITE_BUSY_MESSAGES = ('database is locked', 'database table is locked',
                        'database is busy')


def is_sqlite_busy(exc):
    """True when ``exc`` is SQLite reporting a database another connection
    holds (:data:`SQLITE_BUSY_MESSAGES`), not any other failure."""
    return (isinstance(exc, sqlite3.OperationalError)
            and str(exc).strip().lower().startswith(SQLITE_BUSY_MESSAGES))

#: GUI follow-up lines written to the log panel straight after a library
#: WARNING whose script-user remedy does not apply in this window. Keyed by the
#: library function that logs it (``LogRecord.funcName``); the library text is
#: left as it is.
AROUSAL_THRESHOLD_GUI_HINT = (
    "In this window: to exclude arousals, tick Arousal under Excluded event "
    "types on the Setup tab and run again into a new Output Directory (this "
    "database keeps the exclusion set these events were detected with).")
MIXED_SETS_GUI_HINT = (
    "In this window: these densities mix exclusion sets and should not be "
    "reported. To get comparable densities, detect these events again into a "
    "new Output Directory with one exclusion set ticked.")
LIBRARY_LOG_FOLLOW_UPS = {
    'warn_arousals_in_whole_signal_threshold': AROUSAL_THRESHOLD_GUI_HINT,
    '_warn_mixed_reject_sets': MIXED_SETS_GUI_HINT,
}

#: verify_pac_rows, when the run's set is known and the table records sets.
PAC_CHECK_LOG = (
    "Database check: {total} pac_coupling row(s) for subject '{subject}' "
    "with {ticked} excluded in {db_path}, by scope:")
PAC_OTHER_SETS_LOG = (
    "Also in this database for subject '{subject}': {n} pac_coupling row(s) "
    "under other exclusion sets ({sets}). Do not pool them with this run's "
    "rows.")
#: How PAC_OTHER_SETS_LOG names rows with no recorded set.
PAC_SET_NOT_RECORDED_TEXT = "set not recorded, written before 4.8.0"

#: Databases from before 4.4.0 record no set: no dialog, this line once per
#: scope per session when the set they probably used differs.
EXCLUSION_UNRECORDED_LOG = (
    "Earlier runs of {method} {events} in this database recorded no "
    "exclusion set (made before 4.4.0) and probably excluded {assumed}. This "
    "run excludes {ticked}. Do not pool their counts or densities.")


def is_reject_set_changed_error(err):
    """Whether ``err`` is the library's reject-set refusal (check 4).

    By type when ``turtlewave_hdEEG.dbwrite.RejectSetChangedError`` exists,
    otherwise a ``ValueError`` whose message holds
    :data:`EXCLUSION_CHECK4_PHRASE`.
    """
    try:
        from turtlewave_hdEEG import dbwrite as _dbw
        cls = getattr(_dbw, 'RejectSetChangedError', None)
    except ImportError:
        cls = None
    if cls is not None and isinstance(err, cls):
        return True
    return (isinstance(err, ValueError)
            and EXCLUSION_CHECK4_PHRASE in str(err))


def reject_types_display(reject_types):
    """Render a reject set in canonical order using the researcher-facing words.

    Parameters
    ----------
    reject_types : iterable of str or None
        Stored tokens, in any order.

    Returns
    -------
    str
        e.g. ``'Artefact, Arousal, Movement'``. ``'nothing'`` for an empty set,
        because "excluding " followed by nothing reads as a truncated sentence.
    """
    tokens = order_reject_types(reject_types)
    if not tokens:
        return "nothing"
    return ", ".join(REJECT_TYPE_LABELS.get(t, t) for t in tokens)


def order_reject_types(reject_types):
    """Put a reject set into :data:`REJECT_TYPE_ORDER`, de-duplicated.

    Unknown types keep their relative order and follow the known ones, so a
    scoring vocabulary the GUI does not model is passed through rather than
    dropped.

    Parameters
    ----------
    reject_types : iterable of str or None
        Stored tokens, in any order.

    Returns
    -------
    list of str
        The same set, canonically ordered.
    """
    if not reject_types:
        return []
    if isinstance(reject_types, str):
        reject_types = [reject_types]
    seen = []
    for t in reject_types:
        t = str(t).strip()
        if t and t not in seen:
            seen.append(t)
    known = [t for t in REJECT_TYPE_ORDER if t in seen]
    return known + [t for t in seen if t not in known]


def plan_annotation_actions(process_artifacts, process_arousals, process_stages):
    """Map the annotation tab's checkboxes onto XLAnnotations calls.

    Kept free of Qt so the mapping can be tested without a display.

    Parameters
    ----------
    process_artifacts : bool
        State of the "Process Artifacts" checkbox.
    process_arousals : bool
        State of the "Process Arousals" checkbox.
    process_stages : bool
        State of the "Process Sleep Stages" checkbox.

    Returns
    -------
    list of tuple of (str, str)
        ``(method_name, description)`` pairs to run in order. Every
        ``method_name`` is a real public method of
        ``turtlewave_hdEEG.annotation.XLAnnotations``. The list is empty when
        nothing is selected.

    Notes
    -----
    ``XLAnnotations`` has no per-type entry points, so artefacts and arousals
    both map to ``add_artefacts_from_events``; ticking either one imports
    both. Selecting all three is equivalent to ``process_all()``, but the
    steps are run individually so the caller can see
    ``add_stages_from_header``'s return value, which ``process_all`` discards.
    """
    steps = []
    if process_artifacts or process_arousals:
        steps.append(ANNOTATION_EVENT_STEP)
    if process_stages:
        steps.append(ANNOTATION_STAGE_STEP)
    return steps


#: Tooltip on the read-only duration boxes of Ngo2015 / Staresina2015.
PUBLISHED_DURATION_TIP = ("Published value; the detector does not take a "
                          "custom duration for this method.")

#: Tooltip on DeltaZC's read-only band and duration (not a published method).
FIXED_DELTAZC_TIP = ("Fixed for DeltaZC; the detector does not take a custom "
                     "band or duration for this method.")

#: DeltaZC texts of the slow-wave tab (spec _scratch/delta_events_gui_spec.md
#: section 1). No citation: the method is adapted, not published.
DELTAZC_ITEM_TIP = "Delta waves, 1.25–4.5 Hz. Adapted method."
DELTAZC_DESCRIPTION = (
    "Delta waves: zero-crossing waves of 0.22–0.8 s in a 1.25–4.5 Hz "
    "band-pass. This is an adapted method, not a published one. Waves are "
    "kept by the amplitude rule you choose below. A wave whose trough lies "
    "inside a slow oscillation on the same channel is flagged and left out "
    "of density. For slow oscillations (0.5–1.25 Hz), use Staresina2015.")
DELTAZC_P_TIP = (
    "Keep candidate waves whose peak-to-peak amplitude is at or above this "
    "percentile of all candidates on the same channel. 75 keeps the top 25%. "
    "The cut-off is relative to each channel's own amplitudes, so the count "
    "is a fixed share of candidates and cannot be compared between people or "
    "groups. Amplitudes can.")
DELTAZC_F_TIP = (
    "Keep waves whose peak-to-peak amplitude is at least this many "
    "microvolts (µV), on every channel. Counts then rise and fall with wave "
    "size, which also depends on age, skull, electrode contact and "
    "reference. Compare only runs with the same montage, reference and "
    "value.")
DELTAZC_M_TIP = (
    "Keep waves above the channel's median peak-to-peak plus k times the MAD "
    "(median absolute deviation) of peak-to-peak, computed per channel. The "
    "MAD is scaled by {scale}, so k = 3 is about three standard deviations "
    "for normally spread amplitudes. Counts follow each night's own "
    "amplitude spread, so they are less sensitive to overall signal size "
    "than a fixed value.")
DELTAZC_P_WARNING = (
    "Under a percentile rule the count is a fixed share of all candidate "
    "waves on each channel. Delta counts and densities therefore cannot be "
    "compared between people or groups. Amplitudes can.")
#: Run-time messages (titles and texts).
DELTAZC_NEEDED_TITLE = "Amplitude value needed"
DELTAZC_NEEDED_TEXT = (
    "Enter a fixed amplitude for DeltaZC, in microvolts (µV) peak-to-peak, "
    "between 1 and 300. Or choose the percentile or median + k × MAD rule.")
DELTAZC_RANGE_TITLE = "Amplitude value out of range"
DELTAZC_RANGE_TEXT = (
    "{value} µV is below the 1 µV minimum for a fixed DeltaZC amplitude. "
    "Enter a value between 1 and 300 µV, with at most two decimals.")
DELTAZC_REFUSED_TITLE = "Amplitude value not accepted"
DELTAZC_REFUSED_TEXT = (
    "{value} cannot be stored in the method name. Use at most two decimals, "
    "for example 24.5 or 24.25; values are not rounded for you.")
DELTAZC_ALONE_TITLE = "DeltaZC runs alone"
DELTAZC_ALONE_TEXT = (
    "DeltaZC must be the only method in its run. Run DeltaZC on its own, "
    "then run the other slow-wave methods separately. Nothing was written "
    "to the database.")
#: The GUI's floor and ceiling of a fixed DeltaZC amplitude (µV). The
#: library accepts F0, which keeps every candidate: not offered here.
DELTAZC_F_MIN, DELTAZC_F_MAX = 1.0, 300.0
#: The stored-name label while the fixed amplitude is unset or below 1 µV.
DELTAZC_NO_NAME = "Stored as method: — (enter a fixed amplitude)"
#: PAC tab: delta-wave phase sources are opt-in.
SHOW_DELTA_LABEL = "Show delta-wave methods"
SHOW_DELTA_TIP = ("Delta waves are not slow oscillations. Pick one only if "
                  "you mean to couple to delta waves.")


def is_delta_method(method):
    """True when the library calls ``method`` a delta-wave method."""
    return event_kind('slow_wave', method) == 'delta_wave'


def deltazc_rule_note(method):
    """The run-log / export note of a DeltaZC method's amplitude rule
    (spec section 2), or ``''`` for another method."""
    if not is_delta_method(method):
        return ''
    try:
        rule, value = parse_deltazc_token(method)
    except (ValueError, RuntimeError):
        return ''
    if rule == 'P':
        return (f"Note: {method} keeps the top {100 - int(value)}% of "
                f"candidate waves on each channel, so its counts and "
                f"densities are a fixed share of candidates. Do not compare "
                f"them between people or groups; compare amplitudes instead. "
                f"Waves within 3 s of rejected time are kept but marked "
                f"near_splice, because filtering can carry artefact energy "
                f"into them.")
    if rule == 'F':
        return (f"Note: {method} counts waves of at least {value:g} µV "
                f"peak-to-peak. Counts depend on wave size, which also "
                f"depends on age, skull and reference; compare only runs "
                f"with the same montage, reference and value.")
    return (f"Note: {method} keeps waves above each channel's median + "
            f"{value:g} × MAD of peak-to-peak; counts follow each night's "
            f"own amplitude spread.")


def deltazc_rule_words(method):
    """``top 25% per channel`` / ``at least 25 µV`` / ``median + 3 × MAD``
    for the ``Using method:`` log line."""
    try:
        rule, value = parse_deltazc_token(method)
    except (ValueError, RuntimeError):
        return ''
    if rule == 'P':
        return f"top {100 - int(value)}% per channel"
    if rule == 'F':
        return f"at least {value:g} µV peak-to-peak"
    return f"median + {value:g} × MAD per channel"


def sw_scope_label(method, lo, hi, stage):
    """A slow-wave scope as a picker shows it: ``Delta waves · DeltaZC-P75
    (1.25-4.5Hz), NREM2NREM3`` for a delta method, else as before."""
    text = f"{method} ({lo}-{hi}Hz), {stage}"
    return f"Delta waves · {text}" if is_delta_method(method) else text


class LoggingOutput(QtCore.QObject):
    """Class to capture and redirect logging to the GUI"""
    text_written = QtCore.pyqtSignal(str)
    
    def write(self, text):
        if text.strip():  # Only emit if there's actual text
            self.text_written.emit(text.rstrip())
    
    def flush(self):
        pass

class GUILogHandler(logging.Handler):
    """Redirect library log records into the GUI log pane.

    The formatter deliberately carries no timestamp, logger name or level.
    ``TurtleWaveGUI.write_log`` already stamps every line it receives with
    ``[YYYY-MM-DD HH:MM:SS]``, so the library's own
    ``%(asctime)s - %(name)s - %(levelname)s`` prefix would give the GUI pane
    two timestamps for one message. That prefix is right for a log *file* and
    is left untouched on the library's own handlers; it is only stripped here,
    at the point where records enter the GUI.

    The level is still shown for WARNING and above, because a warning that
    reads like an ordinary progress line is worse than a slightly noisy one.
    """

    def __init__(self, signal_fn):
        """Initialize with a function to emit log messages to"""
        super().__init__()
        self.signal_fn = signal_fn
        self.setFormatter(logging.Formatter('%(message)s'))

    def emit(self, record):
        """Emit a log record to the GUI, then the GUI's own follow-up line
        when the record is a WARNING or above from a library logger
        (``turtlewave_hdEEG`` tree) in a function named in
        :data:`LIBRARY_LOG_FOLLOW_UPS`.

        Any exception (a malformed library log call, or ``signal_fn`` failing
        because the log widget is gone) goes to ``handleError`` as in
        Python's own handlers, so it never propagates into the library code
        that logged and stops a detection run.
        """
        try:
            log_message = self.format(record)
            if record.levelno >= logging.WARNING:
                log_message = f"{record.levelname}: {log_message}"
            # Use the signal function to write to the GUI log
            self.signal_fn(log_message)
            follow_up = (LIBRARY_LOG_FOLLOW_UPS.get(record.funcName)
                         if (record.levelno >= logging.WARNING
                             and (record.name == 'turtlewave_hdEEG'
                                  or record.name.startswith(
                                      'turtlewave_hdEEG.')))
                         else None)
            if follow_up:
                self.signal_fn(follow_up)
        except Exception:
            self.handleError(record)

    def handleError(self, record):
        """Report a failed emit as ``logging.Handler`` does (one traceback on
        stderr while ``logging.raiseExceptions`` is True), but never raise:
        the stdlib version only swallows ``OSError``, so a closed or replaced
        stderr (``ValueError``) would otherwise escape into the library call
        that logged."""
        try:
            super().handleError(record)
        except Exception:
            pass

class TurtleWaveGUI(QMainWindow):

    #: Root of the library's logger tree. Every module and processor logger in
    #: ``turtlewave_hdEEG`` is a child of this name, so one handler here
    #: receives all of them - including modules like ``dataset`` that have no
    #: processor object for the GUI to reach into.
    LIBRARY_LOGGER_NAME = 'turtlewave_hdEEG'

    #: Serialises attach/detach of the log handler. Each detection runs in its
    #: own thread and calls ensure_gui_log_handler on entry, so the check-then-
    #: attach sequence below must not interleave: two threads both finding the
    #: handler absent would attach it twice and double every library log line.
    _log_handler_lock = threading.Lock()

    def __init__(self):
        super().__init__()
        
        # Setup window properties
        self.setWindowTitle("TurtleWave hdEEG - Sleep Event Detection and Coupling Suite")
        self.setGeometry(100, 100, 1200, 800)
        

        # Variables
        self.data_file_path = ""
        self.output_dir = ""
        self.annot_file_path = ""
        self.spindle_method = "Moelle2011"
        self.min_freq = 9.0
        self.max_freq = 12.0
        self.min_duration = 0.5
        self.max_duration = 3.0
        self.selected_channels = []
        self.available_channels = []
        self.dataset = None
        self.annotations = None
        # One "Show non-EEG channels" state shared by the Spindle, Slow Wave,
        # K-Complex and PAC tabs; a view filter only, never written anywhere.
        self.show_non_eeg = False
        self.non_eeg_checks = {}
        
        # slow wave variables
        self.sw_method = "Massimini2004"
        self.sw_min_freq = 0.1
        self.sw_max_freq = 4.0
        self.sw_min_duration = 0.3
        self.sw_max_duration = 1.5
        self.sw_neg_peak_thresh = -80.0
        self.sw_p2p_thresh = 140.0
        self.sw_invert = False


        # Initialize log text area to avoid reference before assignment
        self.log_text = None

        # The single handler that carries library log records into the pane.
        # Created lazily by ensure_gui_log_handler().
        self._gui_log_handler = None

        # How the last run of each detector ended, so the dialog that closes a
        # run can say the same thing the log did. Filled by log_run_outcome.
        self._last_run_outcome = {}

        # Setup UI
        self.setup_ui()

        # Listen to the library's logs from the moment the window exists, not
        # only once a detector is constructed: loading the dataset logs before
        # any processor is created, and those records are the ones that say why
        # a file failed to load.
        self.ensure_gui_log_handler()

        # Redirect stdout for logging
        self.log_output = LoggingOutput()
        self.log_output.text_written.connect(self.write_log)
        sys.stdout = self.log_output
    
    def setup_ui(self):
        # Main widget and layout
        self.central_widget = QWidget()
        self.setCentralWidget(self.central_widget)
        self.main_layout = QVBoxLayout(self.central_widget)
        
        self.setup_menu_bar()
        
        # Create tabs
        self.tabs = QTabWidget()
        self.setup_tab = QWidget()
        self.annotation_tab = QWidget()
        self.spindle_tab = QWidget()
        self.pac_tab = QWidget()  # Add PAC tab
        self.log_tab = QWidget()
        self.sw_tab = QWidget()
        self.kcomplex_tab = QWidget()
        #self.review_tab = EventReviewTab(self) <================

        # Add tabs to widget
        self.tabs.addTab(self.setup_tab, "Setup")
        self.tabs.addTab(self.annotation_tab, "Annotation")
        self.tabs.addTab(self.spindle_tab, "Spindle Detection")
        self.tabs.addTab(self.sw_tab, "Slow Wave Detection")
        self.tabs.addTab(self.kcomplex_tab, "K-Complex Detection")
        self.tabs.addTab(self.pac_tab, "PAC Analysis")
        #self.tabs.addTab(self.review_tab, "Event Review") <================
        self.tabs.addTab(self.log_tab, "Log")
        # Connect tab change signal
        self.tabs.currentChanged.connect(self.handle_tab_change)

        # Setup tab contents
        self.setup_setup_tab()
        self.setup_annotation_tab()
        self.setup_spindle_tab()
        self.setup_sw_tab()
        self.setup_kcomplex_tab()
        self.setup_pac_tab()  # Add setup for PAC tab
        self.setup_log_tab()
        
        # Paint the excluded-event-type echoes now that all four detection
        # tabs exist. The Setup group is built first and cannot reach labels
        # that do not exist yet, so without this every echo stays blank until
        # the user happens to toggle a Setup checkbox - which is exactly the
        # state the echo exists to prevent.
        self.refresh_reject_echoes()

        # Add the tabs to the main layout
        self.main_layout.addWidget(self.tabs)
        
        # Status bar
        self.statusBar().showMessage("Ready")
        
        # Progress bar in status bar
        self.progress = QProgressBar()
        self.progress.setMaximumWidth(200)
        self.progress.setVisible(False)
        self.statusBar().addPermanentWidget(self.progress)

        # Version, rightmost in the status bar (absent when unknown)
        self.version_label = None
        version = turtlewave_version()
        if version:
            self.version_label = QLabel(f"v{version}")
            self.version_label.setToolTip(VERSION_TOOLTIP)
            self.statusBar().addPermanentWidget(self.version_label)
        
        # Disable tabs that require data to be loaded
        self.tabs.setTabEnabled(1, False)  # Annotation tab
        self.tabs.setTabEnabled(2, False)  # Spindle tab
        self.tabs.setTabEnabled(3, False)  # Slow Wave tab
        self.tabs.setTabEnabled(4, False)  # K-Complex tab
        self.tabs.setTabEnabled(5, False)  # PAC tab
        #self.tabs.setTabEnabled(self.tabs.indexOf(self.review_tab), False)<=================

    def setup_menu_bar(self):
        """Setup menu bar with documentation link"""
        menubar = self.menuBar()
        
        # Help menu
        help_menu = menubar.addMenu('Help')
        
        # Documentation action
        doc_action = QtWidgets.QAction('Documentation', self)
        doc_action.setShortcut('F1')
        doc_action.triggered.connect(self.open_documentation)
        help_menu.addAction(doc_action)
        
        # About action
        about_action = QtWidgets.QAction('About', self)
        about_action.triggered.connect(self.show_about)
        help_menu.addAction(about_action)

    def open_documentation(self):
        """Open documentation in web browser"""
        import webbrowser
        webbrowser.open('https://turtlewave-hdeeg.readthedocs.io/en/latest/')
        self.write_log("Opened documentation in web browser")

    def show_about(self):
        """Show about dialog"""
        version = turtlewave_version()
        QMessageBox.about(self, "About TurtleWave hdEEG", 
            "TurtleWave hdEEG - Sleep Event Detection and Coupling Suite\n"
            + (f"Version {version}\n" if version else "") + "\n"
            "Documentation: https://turtlewave-hdeeg.readthedocs.io/en/latest/\n\n"
            "A comprehensive tool for hd-EEG sleep event detection and analysis.")

    def handle_tab_change(self, index):
        """Handle tab changes"""
        # If switching to PAC tab, make sure methods are populated
        if index == 5:  # PAC tab index
            self.populate_detection_methods()

    def setup_setup_tab(self):
        # Main layout
        layout = QVBoxLayout(self.setup_tab)
        
        doc_group = QGroupBox("Documentation & Help")
        doc_layout = QHBoxLayout()
        
        doc_label = QLabel("📖 For detailed instructions and tutorials, visit:")
        doc_layout.addWidget(doc_label)
        
        doc_link = QPushButton("TurtleWave Documentation")
        doc_link.setStyleSheet("QPushButton { color: #2196F3; text-decoration: underline; border: none; background: none; }")
        doc_link.clicked.connect(self.open_documentation)
        doc_layout.addWidget(doc_link)
        
        doc_layout.addStretch(1)
        doc_group.setLayout(doc_layout)
        layout.addWidget(doc_group)

        # File selection group
        file_group = QGroupBox("Data Selection")
        file_layout = QVBoxLayout()
        
        # EEG data file
        data_layout = QHBoxLayout()
        data_layout.addWidget(QLabel("EEG Data File:"))
        self.data_file_edit = QLineEdit()
        data_layout.addWidget(self.data_file_edit)
        self.browse_data_btn = QPushButton("Browse...")
        self.browse_data_btn.clicked.connect(self.browse_data_file)
        data_layout.addWidget(self.browse_data_btn)
        file_layout.addLayout(data_layout)
        
        # Output directory
        output_layout = QHBoxLayout()
        output_layout.addWidget(QLabel("Output Directory:"))
        self.output_dir_edit = QLineEdit()
        self.output_dir_edit.editingFinished.connect(self._on_output_dir_edited)
        output_layout.addWidget(self.output_dir_edit)
        self.browse_output_btn = QPushButton("Browse...")
        self.browse_output_btn.clicked.connect(self.browse_output_dir)
        output_layout.addWidget(self.browse_output_btn)
        file_layout.addLayout(output_layout)
        
        # Annotation file
        annot_layout = QHBoxLayout()
        annot_layout.addWidget(QLabel("Annotation File (Optional):"))
        self.annot_file_edit = QLineEdit()
        annot_layout.addWidget(self.annot_file_edit)
        self.browse_annot_btn = QPushButton("Browse...")
        self.browse_annot_btn.clicked.connect(self.browse_annot_file)
        annot_layout.addWidget(self.browse_annot_btn)
        file_layout.addLayout(annot_layout)
        
        # Load button
        self.load_btn = QPushButton("Load Data")
        self.load_btn.clicked.connect(self.load_data_thread)
        self.load_btn.setStyleSheet("font-weight: bold;")
        file_layout.addWidget(self.load_btn)
        

        # Event Review button
        self.review_btn = QPushButton("Launch Event Review")
        self.review_btn.clicked.connect(self.launch_event_review)
        self.review_btn.setStyleSheet("font-weight: bold; background-color: #2196F3; color: white;")
        self.review_btn.setEnabled(False)  # Enable after data is loaded
        
        # Add this line to temporarily disable the button completely:
        self.review_btn.setVisible(False)  # Hide the button temporarily

        file_layout.addWidget(self.review_btn)
        
        file_group.setLayout(file_layout)
        layout.addWidget(file_group)

        file_group.setLayout(file_layout)
        layout.addWidget(file_group)

        # Excluded event types - ONE set for the whole session.
        #
        # Session scope, not per-tab, on purpose: the reject set is part of a
        # run's identity (it is recorded on every analysed_time and
        # detection_runs row) and SO-spindle coupling pairs slow waves and
        # spindles that came from separate runs, so two tabs that can disagree
        # make an undefined coupling denominator the DEFAULT outcome of normal
        # use. Four detection tabs echo this group read-only.
        layout.addWidget(self.build_reject_types_group())

        # Dataset information group
        info_group = QGroupBox("Dataset Information")
        info_layout = QVBoxLayout()
        self.info_text = QTextEdit()
        self.info_text.setReadOnly(True)
        self.info_text.setText("No dataset loaded. Please select an EEG data file and click 'Load Data'.")
        info_layout.addWidget(self.info_text)
        info_group.setLayout(info_layout)
        layout.addWidget(info_group, 1)  # 1 means this will stretch
    
    # ------------------------------------------------------------------
    # Excluded event types: one widget set, four read-only echoes
    #
    # Everything else in this file reads the state through
    # selected_reject_types() (GUI thread) or ticked_reject_types() (worker
    # threads, from a snapshot). Nothing reads
    # self.reject_type_checks directly, and there is deliberately no per-tab
    # copy of the control: the previous design had one pair of checkboxes per
    # detector, two of those pairs once shared attribute names, and one tab
    # silently drove the other for an entire release.
    # ------------------------------------------------------------------

    def build_reject_types_group(self):
        """Build the Setup tab's "Excluded event types" group.

        Returns
        -------
        QGroupBox
            The group, with :attr:`reject_type_checks`,
            :attr:`reject_type_counts`, :attr:`reject_summary_label` and
            :attr:`restore_reject_defaults_btn` populated.
        """
        group = QGroupBox("Excluded event types")
        outer = QVBoxLayout()

        blurb = QLabel(
            "Time marked with these events is not searched for sleep events, "
            "and is subtracted from the density denominator. Applies to every "
            "detection run in this session.")
        blurb.setWordWrap(True)
        blurb.setStyleSheet("color: #555555;")
        outer.addWidget(blurb)

        # 4.8.0 default change. Shown until Got it is pressed once; after
        # that it stays hidden whenever REJECT_NOTICE_KEY exists, whatever
        # version stored it (the stored value is a record, not a check).
        notice = QtWidgets.QFrame()
        notice.setObjectName('rejectDefaultNotice')
        notice.setStyleSheet(
            "QFrame#rejectDefaultNotice { border: 1px solid #888888; }")
        notice_lay = QVBoxLayout(notice)
        notice_text = QLabel(REJECT_DEFAULT_NOTICE)
        notice_text.setWordWrap(True)
        # dark grey: #888888 reads as disabled text (spec 1, notice)
        notice_text.setStyleSheet("color: #444444;")
        notice_lay.addWidget(notice_text)
        notice_btns = QHBoxLayout()
        notice_btns.addStretch(1)
        self.reject_default_tick_btn = QPushButton(REJECT_DEFAULT_TICK)
        self.reject_default_tick_btn.clicked.connect(
            self.tick_pre_4_8_reject_types)
        notice_btns.addWidget(self.reject_default_tick_btn)
        self.reject_default_got_it_btn = QPushButton(REJECT_DEFAULT_GOT_IT)
        self.reject_default_got_it_btn.clicked.connect(
            self.dismiss_reject_default_notice)
        notice_btns.addWidget(self.reject_default_got_it_btn)
        notice_lay.addLayout(notice_btns)
        notice.setVisible(not _detection_settings().contains(REJECT_NOTICE_KEY))
        self.reject_default_notice = notice
        outer.addWidget(notice)

        grid = QtWidgets.QGridLayout()
        grid.setColumnStretch(0, 0)
        grid.setColumnStretch(1, 1)

        #: token -> QCheckBox. The single source of truth for the reject set.
        self.reject_type_checks = {}
        #: token -> QLabel showing how many such events the annotation holds.
        self.reject_type_counts = {}

        for row, token in enumerate(REJECT_TYPE_ORDER):
            check = QCheckBox(REJECT_TYPE_LABELS.get(token, token))
            check.setChecked(token in DEFAULT_REJECT_TYPES)
            check.setToolTip(REJECT_TYPE_TOOLTIPS.get(token, ""))
            # One handler for all five, so the four tab echoes and the summary
            # can never be refreshed by some but not others.
            check.stateChanged.connect(self.on_reject_types_changed)
            grid.addWidget(check, row, 0)

            count = QLabel("\u2014")
            count.setStyleSheet("color: #888888;")
            count.setToolTip(
                "How many events of this type the loaded annotation file "
                "holds. Excluding a type that never occurs costs nothing and "
                "keeps this recording on the same exclusion set as the rest "
                "of the cohort.")
            grid.addWidget(count, row, 1)

            self.reject_type_checks[token] = check
            self.reject_type_counts[token] = count

        outer.addLayout(grid)

        summary_row = QHBoxLayout()
        self.reject_summary_label = QLabel("")
        self.reject_summary_label.setStyleSheet("font-weight: bold;")
        summary_row.addWidget(self.reject_summary_label, 1)

        self.restore_reject_defaults_btn = QPushButton("Restore defaults")
        self.restore_reject_defaults_btn.setToolTip(RESTORE_DEFAULTS_TIP)
        self.restore_reject_defaults_btn.clicked.connect(
            self.restore_reject_defaults)
        summary_row.addWidget(self.restore_reject_defaults_btn)
        outer.addLayout(summary_row)

        group.setLayout(outer)
        self.reject_types_group = group
        # setChecked above fired stateChanged before the summary label existed,
        # so paint the text once now that the whole group is built.
        self.refresh_reject_echoes()
        return group

    def selected_reject_types(self):
        """The excluded event types, as stored tokens in canonical order.

        Returns
        -------
        list of str
            e.g. ``['Artefact', 'Arousal', 'Move']``. Order is fixed
            (:data:`REJECT_TYPE_ORDER`), so it does not depend on the order the
            boxes were ticked in. Pass this straight to a detector's
            ``reject_types=``.
        """
        checks = getattr(self, 'reject_type_checks', None) or {}
        return order_reject_types(
            [t for t, c in checks.items() if c.isChecked()])

    def ticked_reject_types(self):
        """The ticked set as the GUI thread last saw it, safe off-thread.

        :meth:`selected_reject_types` reads live ``QCheckBox`` state and must
        only be called on the GUI thread. Detection runs in a worker, and its
        closing report compares the run's set against what is ticked now, so
        that comparison reads this snapshot instead - kept up to date by
        :meth:`refresh_reject_echoes`, which only ever runs on the GUI thread.

        Returns
        -------
        list of str
            The excluded event types, canonically ordered.
        """
        cached = getattr(self, '_ticked_reject_types', None)
        if cached is None:
            return self.selected_reject_types()
        return list(cached)

    def reject_types_label(self):
        """The ticked set in researcher-facing words, e.g.
        ``'Artefact, Arousal, Movement'``."""
        return reject_types_display(self.selected_reject_types())

    def on_reject_types_changed(self, _state=None):
        """Slot for every checkbox in the group: refresh all the echoes."""
        self.refresh_reject_echoes()

    def refresh_reject_echoes(self):
        """Repaint the Setup summary and all four tab echoes from one reading.

        Called on every checkbox change. Computing the text once here, rather
        than per tab, is what makes it impossible for one tab to show a set the
        run will not use.
        """
        label = self.reject_types_label()
        # Snapshot for the worker threads (see ticked_reject_types). This is
        # the one place the live widgets are read on a state change, and it is
        # always on the GUI thread.
        self._ticked_reject_types = self.selected_reject_types()
        summary = getattr(self, 'reject_summary_label', None)
        if summary is not None:
            summary.setText(f"Excluding: {label}")

        tooltip = "\n".join(
            f"{REJECT_TYPE_LABELS.get(t, t)}: {REJECT_TYPE_TOOLTIPS.get(t, '')}"
            for t in REJECT_TYPE_ORDER)
        for attr in ('spindle_reject_echo', 'sw_reject_echo',
                     'kc_reject_echo', 'pac_reject_echo'):
            echo = getattr(self, attr, None)
            if echo is not None:
                echo.setText(f"Excluded event types:  {label}")
                echo.setToolTip(tooltip)

        pairing = getattr(self, 'pac_pairing_label', None)
        if pairing is not None:
            self.refresh_pac_pairing_check()

    def restore_reject_defaults(self):
        """Reset the group to the detector defaults and log the set restored."""
        checks = getattr(self, 'reject_type_checks', None) or {}
        for token, check in checks.items():
            check.setChecked(token in DEFAULT_REJECT_TYPES)
        self.refresh_reject_echoes()
        self.write_log(
            "Restored the default excluded event types: "
            + reject_types_display(DEFAULT_REJECT_TYPES))

    def tick_pre_4_8_reject_types(self):
        """The notice's ``Tick Arousal and Movement``: ticks those two, leaves
        the other boxes as they are and keeps the notice visible."""
        checks = getattr(self, 'reject_type_checks', None) or {}
        for token in ('Arousal', 'Move'):
            if token in checks:
                checks[token].setChecked(True)
        self.refresh_reject_echoes()
        self.write_log(REJECT_DEFAULT_TICK_LOG)

    def dismiss_reject_default_notice(self):
        """The notice's ``Got it``: hide it for good. Any later window that
        finds :data:`REJECT_NOTICE_KEY` keeps the notice hidden; the version
        stored under the key records which release it was dismissed in and is
        not compared on startup."""
        self.reject_default_notice.setVisible(False)
        _detection_settings().setValue(REJECT_NOTICE_KEY,
                                       turtlewave_version() or 'unknown')

    def _set_reject_types(self, reject_types):
        """Tick exactly ``reject_types`` and refresh every echo."""
        wanted = set(reject_types or ())
        checks = getattr(self, 'reject_type_checks', None) or {}
        for token, check in checks.items():
            check.setChecked(token in wanted)
        self.refresh_reject_echoes()

    def _log_excluding(self, reject_types):
        """A run's ``Excluding: ...`` line, plus :data:`REJECT_DEFAULT_LOG`
        once per session when the set is the 4.8.0 default."""
        self.write_log("Excluding: " + reject_types_display(reject_types))
        if (reject_key(reject_types) == reject_key(DEFAULT_REJECT_TYPES)
                and not getattr(self, '_reject_default_logged', False)):
            self._reject_default_logged = True
            self.write_log(REJECT_DEFAULT_LOG)

    def _report_db_busy(self, db_path):
        """A pre-run check found the database held by another process:
        :data:`DB_BUSY_STATUS` in the status bar, :data:`DB_BUSY_LOG` in the
        log."""
        self.statusBar().showMessage(DB_BUSY_STATUS)
        self.write_log(DB_BUSY_LOG.format(
            db_path=QtCore.QDir.toNativeSeparators(db_path)))

    def _log_reject_sets_unreadable(self, db_path, exc):
        """The log line of a recorded-exclusion-set read that failed."""
        self.write_log(
            f"Could not read the recorded exclusion sets from {db_path}: "
            f"{type(exc).__name__}: {exc}")

    def _exclusion_gate(self, event_type, method, frequency):
        """Pre-run check (4.8.0 spec 1, Amendment B): one scope (event type,
        method, band) keeps one exclusion set.

        Reads the sets of the runs that still own events of the scope
        (``live_only``). One set equal to the ticked one, or none: no dialog
        (a pre-4.4.0 scope gets :data:`EXCLUSION_UNRECORDED_LOG` once per
        session). Otherwise, when the scope holds no events (its runs found
        none, or there is no events table): no dialog, one
        :data:`EXCLUSION_EMPTY_SCOPE_LOG` line. One differing set: dialog 1,
        ``Use the earlier set`` or ``Cancel``. Two or more sets: dialog 2,
        ``Close`` only. Nothing here deletes anything. Every read shares one
        connection with a :data:`GATE_BUSY_TIMEOUT_SECONDS` busy timeout; a
        database another process holds gives :meth:`_report_db_busy` and no
        run. A database that cannot be opened or read for any other reason
        is logged as the reject-set read logs it, and the ticked set runs.

        Returns
        -------
        list of str or None
            The set to run with: the ticked one, or the recorded one after
            ``Use the earlier set`` (then also ticked); ``None`` when the run
            must not start.
        """
        ticked = self.selected_reject_types()
        db_path = self._events_db_path()
        if not db_path or not os.path.isfile(db_path) or not frequency:
            return ticked
        lo, hi = float(frequency[0]), float(frequency[1])
        # one read connection with a short busy timeout for every read here;
        # a database held by another process stops the run at once instead
        # of freezing the GUI for the 60 s default
        conn = None
        try:
            conn = connect_events_db(db_path,
                                     timeout=GATE_BUSY_TIMEOUT_SECONDS)
            conn.execute("PRAGMA query_only = ON")
            # BEGIN + a first read takes the shared lock for the reads
            conn.execute("BEGIN")
            conn.execute("SELECT COUNT(*) FROM sqlite_master").fetchone()
        except Exception as e:
            if conn is not None:
                conn.close()
            if is_sqlite_busy(e):
                self._report_db_busy(db_path)
                return None
            # unreadable (no permission, not a database, a share that
            # refuses the file): the reject-set read's own path, which logs
            # and lets the run go on with the ticked set
            self._log_reject_sets_unreadable(db_path, e)
            return ticked
        try:
            sets = self.db_run_reject_sets(
                db_path, event_type, method=str(method), frequency=(lo, hi),
                recorded_only=True, live_only=True, conn=conn)
            if not sets:
                self._log_unrecorded_scope(db_path, event_type, method, lo,
                                           hi, ticked, conn=conn)
                return ticked
            if len(sets) == 1 and reject_key(sets[0]) == reject_key(ticked):
                return ticked
            n_events = self._scope_event_count(db_path, event_type, method,
                                               lo, hi, conn=conn)
        finally:
            conn.close()
        events = EVENT_PLURAL.get(event_kind(event_type, method), event_type)
        # Runs recorded, but no event of the scope left (they found none, or
        # the events table is missing): nothing to keep consistent with, and
        # the dialogs' "This database holds ... events" would be false. An
        # unreadable count (None) keeps the dialog.
        if n_events == 0:
            self.write_log(EXCLUSION_EMPTY_SCOPE_LOG.format(
                method=method, events=events, lo=lo, hi=hi,
                recorded='; '.join(reject_types_display(s) for s in sets),
                ticked=reject_types_display(ticked)))
            return ticked
        native = QtCore.QDir.toNativeSeparators(db_path)
        box = QMessageBox(self)
        box.setIcon(QMessageBox.Warning)
        if len(sets) > 1:
            return self._exclusion_mixed(box, sets, events, method, lo, hi,
                                         db_path, native)
        recorded = sets[0]
        rec_txt = reject_types_display(recorded)
        tick_txt = reject_types_display(ticked)
        box.setWindowTitle(EXCLUSION_DIFFERS_TITLE)
        box.setText(EXCLUSION_DIFFERS_TEXT.format(
            events=events, method=method, lo=lo, hi=hi, recorded=rec_txt,
            ticked=tick_txt))
        box.setInformativeText("\n\n".join([
            EXCLUSION_DIFFERS_INFO,
            EXCLUSION_KEEP_INFO.format(recorded=rec_txt),
            EXCLUSION_NEW_FOLDER_INFO.format(ticked=tick_txt)]))
        box.setDetailedText(EXCLUSION_DETAILS.format(db_path=native))
        use = box.addButton(EXCLUSION_USE_EARLIER, QMessageBox.AcceptRole)
        cancel = box.addButton(EXCLUSION_CANCEL, QMessageBox.RejectRole)
        box.setDefaultButton(use)
        box.setEscapeButton(cancel)
        _min_width(box)
        self._exec_box(box)
        if box.clickedButton() is use:
            self._set_reject_types(recorded)
            self.write_log(EXCLUSION_USE_LOG.format(recorded=rec_txt))
            return self.selected_reject_types()
        self.statusBar().showMessage(EXCLUSION_CANCEL_STATUS.format(
            method=method, events=events, recorded=rec_txt))
        self.write_log(EXCLUSION_CANCEL_LOG)
        return None

    def _exclusion_mixed(self, box, sets, events, method, lo, hi, db_path,
                         native):
        """Dialog 2 of :meth:`_exclusion_gate`: the scope already holds
        ``len(sets)`` sets, so no run may add to it. Always ``None``."""
        shown = [reject_types_display(s) for s in sets]
        k = len(sets)
        box.setWindowTitle(EXCLUSION_MIXED_TITLE)
        box.setText(EXCLUSION_MIXED_TEXT.format(
            events=events, method=method, lo=lo, hi=hi, k=k,
            sets='; '.join(shown)))
        box.setInformativeText(EXCLUSION_MIXED_INFO)
        box.setDetailedText(EXCLUSION_MIXED_DETAILS.format(
            db_path=native, sets="\n".join(shown)))
        close = box.addButton(EXCLUSION_CLOSE, QMessageBox.RejectRole)
        box.setDefaultButton(close)
        box.setEscapeButton(close)
        _min_width(box)
        self._exec_box(box)
        self.statusBar().showMessage(EXCLUSION_MIXED_STATUS.format(
            method=method, events=events, k=k))
        self.write_log(EXCLUSION_MIXED_LOG.format(
            method=method, events=events, lo=lo, hi=hi, db_path=db_path, k=k,
            sets='; '.join(shown)))
        return None

    def _log_unrecorded_scope(self, db_path, event_type, method, lo, hi,
                              ticked, conn=None):
        """:data:`EXCLUSION_UNRECORDED_LOG`, once per scope per session, when
        the scope holds events whose runs recorded no set (before 4.4.0) and
        the set they probably used differs from the ticked one."""
        scope = (os.path.abspath(db_path), str(event_type), str(method),
                 lo, hi)
        logged = getattr(self, '_unrecorded_logged', None)
        if logged is None:
            logged = self._unrecorded_logged = set()
        if scope in logged:
            return
        if not self._scope_event_count(db_path, event_type, method, lo, hi,
                                       conn=conn):
            return
        old = self.db_run_reject_sets(db_path, event_type, method=str(method),
                                      frequency=(lo, hi), recorded_only=False,
                                      conn=conn)
        assumed = old[0] if old else list(PRE_4_4_REJECT_TYPES)
        if reject_key(assumed) == reject_key(ticked):
            return
        logged.add(scope)
        self.write_log(EXCLUSION_UNRECORDED_LOG.format(
            method=method,
            events=EVENT_PLURAL.get(event_kind(event_type, method),
                                    event_type),
            assumed=reject_types_display(assumed),
            ticked=reject_types_display(ticked)))

    def _scope_event_count(self, db_path, event_type, method, lo, hi,
                           conn=None):
        """Events of one scope (event type, method, band), read on ``conn``
        when given (left open) or on a connection of its own.

        Returns
        -------
        int or None
            The count; ``0`` when there is no ``events`` table; ``None`` when
            the database cannot be read (locked, corrupt), which callers must
            not take for an empty scope.
        """
        own = conn is None
        try:
            if own:
                conn = connect_events_db(db_path)
            if conn.execute(
                    "SELECT 1 FROM sqlite_master WHERE type = 'table' AND "
                    "name = 'events'").fetchone() is None:
                return 0
            return int(conn.execute(
                "SELECT COUNT(*) FROM events WHERE event_type = ? AND "
                "method = ? AND ABS(freq_lower - ?) < 1e-6 AND "
                "ABS(freq_upper - ?) < 1e-6",
                (str(event_type), str(method), float(lo), float(hi))
            ).fetchone()[0] or 0)
        except Exception:
            return None
        finally:
            if own and conn is not None:
                conn.close()

    def _exclusion_backstop(self, err, event_type, method):
        """Worker-thread error path for the library's reject-set refusal.

        When ``err`` is check 4 (:func:`is_reject_set_changed_error`), log
        :data:`EXCLUSION_BACKSTOP` (never the library text) and queue the
        warning box with the library message under Show Details. Returns
        ``True`` when handled, ``False`` for any other error, which then
        keeps its own path.
        """
        if not is_reject_set_changed_error(err):
            return False
        text = EXCLUSION_BACKSTOP.format(
            method=method,
            events=EVENT_PLURAL.get(event_kind(event_type, method),
                                    event_type))
        self.write_log(text)
        QtCore.QMetaObject.invokeMethod(
            self, "show_exclusion_backstop", QtCore.Qt.QueuedConnection,
            QtCore.Q_ARG(str, text), QtCore.Q_ARG(str, str(err)))
        return True

    @QtCore.pyqtSlot(str, str)
    def show_exclusion_backstop(self, text, details):
        """The backstop box: :data:`EXCLUSION_BACKSTOP_TITLE`, ``text``, and
        the library message only in Show Details."""
        box = QMessageBox(self)
        box.setIcon(QMessageBox.Warning)
        box.setWindowTitle(EXCLUSION_BACKSTOP_TITLE)
        box.setText(text)
        box.setDetailedText(details)
        box.addButton(QMessageBox.Ok)
        _min_width(box)
        self.statusBar().showMessage(EXCLUSION_BACKSTOP_TITLE)
        self._exec_box(box)

    def show_reject_types_group(self):
        """Switch to the Setup tab and focus the excluded-event-types group.

        The target of every tab echo's "Change..." button, so the control is one
        click away from the tab that shows its consequence.
        """
        self.tabs.setCurrentWidget(self.setup_tab)
        group = getattr(self, 'reject_types_group', None)
        if group is not None:
            checks = getattr(self, 'reject_type_checks', None) or {}
            first = next(iter(checks.values()), None)
            if first is not None:
                first.setFocus(QtCore.Qt.OtherFocusReason)

    def build_reject_echo_row(self, attr_name):
        """Build one tab's read-only echo of the Setup group.

        Parameters
        ----------
        attr_name : str
            Attribute to store the label under, one of ``spindle_reject_echo``,
            ``sw_reject_echo``, ``kc_reject_echo``, ``pac_reject_echo``. The
            names are distinct on purpose: an alias is how the last collision
            between two tabs' reject widgets survived review.

        Returns
        -------
        QHBoxLayout
            Row holding the label and a flat "Change..." button.
        """
        row = QHBoxLayout()
        echo = QLabel("")
        echo.setWordWrap(True)
        echo.setStyleSheet("color: #444444;")
        setattr(self, attr_name, echo)
        row.addWidget(echo, 1)

        btn = QPushButton("Change\u2026")
        btn.setFlat(True)
        btn.setStyleSheet(
            "QPushButton { color: #2196F3; text-decoration: underline; "
            "border: none; background: none; }")
        btn.setToolTip(
            "Excluded event types are set once for the whole session, on the "
            "Setup tab, so every detection run in a session shares one "
            "exclusion set.")
        btn.clicked.connect(self.show_reject_types_group)
        setattr(self, attr_name + '_change_btn', btn)
        row.addWidget(btn)
        return row

    def annotations_for_counts(self):
        """The annotation object the count labels read, loaded lazily.

        Returns
        -------
        object or None
            A :class:`CustomAnnotations` for the annotation file currently
            selected, cached on (path, mtime) so switching tabs does not
            re-parse the XML, or ``None`` when there is no readable file. A
            failure here is silent: the panel falls back to em dashes and stays
            usable, because counts are an aid, not a precondition.
        """
        path = getattr(self, 'annot_file_path', None)
        if not path or not os.path.isfile(path):
            return None
        try:
            stamp = (path, os.path.getmtime(path))
        except OSError:
            return None
        cached = getattr(self, '_reject_count_annot', None)
        if cached is not None and cached[0] == stamp:
            return cached[1]
        try:
            annot = CustomAnnotations(path)
        except Exception:
            self._reject_count_annot = (stamp, None)
            return None
        self._reject_count_annot = (stamp, annot)
        return annot

    def refresh_reject_counts(self, annot=None):
        """Show how many events of each type the loaded annotation file holds.

        Parameters
        ----------
        annot : object or None, optional
            Anything with ``get_events(name=...)``. Default ``None`` uses
            ``self.annotations``; with no annotation loaded every count reads
            an em dash and the group stays fully usable.

        Notes
        -----
        A count of zero never unticks or disables its checkbox. The ticked set
        is provenance recorded on every run, so auto-unticking Movement for a
        subject whose file has no movement events would key that subject's rows
        differently from their cohort-mates' and split the cohort's density
        into two buckets for no scientific reason.
        """
        counts_widgets = getattr(self, 'reject_type_counts', None) or {}
        if not counts_widgets:
            return {}
        if annot is None:
            # Only reuse the loaded annotations when they describe the file
            # currently selected: a detection run leaves self.annotations
            # pointing at whatever it loaded, so after browsing to a different
            # file the counts would otherwise describe the previous one.
            loaded = getattr(self, 'annotations', None)
            if loaded is not None:
                loaded_path = (getattr(loaded, 'annot_file', None)
                               or getattr(loaded, 'xml_file', None))
                if (loaded_path is None
                        or os.path.abspath(str(loaded_path))
                        == os.path.abspath(str(
                            getattr(self, 'annot_file_path', '') or ''))):
                    annot = loaded
        if annot is None:
            annot = self.annotations_for_counts()
        # XLAnnotations wraps its Wonambi object without delegating, so reach
        # for the wrapped one when the wrapper cannot answer.
        if annot is not None and not hasattr(annot, 'get_events'):
            annot = getattr(annot, 'annotations', None) \
                or getattr(annot, 'wonb_annot', None)
        if annot is None:
            for label in counts_widgets.values():
                label.setText("\u2014")
                label.setStyleSheet("color: #888888;")
            return {}

        counts = {}
        for token, label in counts_widgets.items():
            try:
                events = annot.get_events(name=token)
                n = len(events) if events is not None else 0
            except Exception:
                # An annotation object that cannot answer is not a reason to
                # break the panel; say nothing rather than claim zero.
                label.setText("\u2014")
                label.setStyleSheet("color: #888888;")
                continue
            counts[token] = n
            if n:
                label.setText(f"{n} in this file")
                label.setStyleSheet("color: #555555;")
            else:
                label.setText("none in this file")
                label.setStyleSheet("color: #888888;")

        empty_ticked = [REJECT_TYPE_LABELS.get(t, t)
                        for t in self.selected_reject_types()
                        if counts.get(t, 0) == 0 and t in counts]
        if empty_ticked:
            self.write_log_once(
                'reject_types_empty',
                "Excluded event types with nothing to exclude in this "
                "recording: " + ", ".join(empty_ticked) + ". Note that "
                "they stay ticked so this run is recorded with the same "
                "exclusion set as the rest of your cohort; leaving them "
                "ticked changes no result here.")
        else:
            self.write_log_once('reject_types_empty', None)
        return counts

    def setup_annotation_tab(self):
        # Main layout
        layout = QVBoxLayout(self.annotation_tab)
        
        # Top area - split into left and right
        top_layout = QHBoxLayout()
        
        # Left side - options
        options_group = QGroupBox("Annotation Options")
        options_layout = QVBoxLayout()
        
        # Checkboxes for annotation types
        self.artifact_check = QCheckBox("Process Artifacts")
        self.artifact_check.setChecked(True)
        self.artifact_check.setToolTip(LINKED_EVENT_TOOLTIP)
        options_layout.addWidget(self.artifact_check)

        self.arousal_check = QCheckBox("Process Arousals")
        self.arousal_check.setChecked(True)
        self.arousal_check.setToolTip(LINKED_EVENT_TOOLTIP)
        options_layout.addWidget(self.arousal_check)

        self.stage_check = QCheckBox("Process Sleep Stages")
        self.stage_check.setChecked(True)
        self.stage_check.setToolTip(
            "Import the sleep staging carried in the recording header.\n"
            "If the header has no staging, the XML is still written but "
            "without stages, and the log says so."
        )
        options_layout.addWidget(self.stage_check)
        
        options_layout.addStretch(1)
        options_group.setLayout(options_layout)
        top_layout.addWidget(options_group)
        
        # Right side - actions
        actions_group = QGroupBox("Actions")
        actions_layout = QVBoxLayout()
        
        self.generate_annot_btn = QPushButton("Generate Annotations")
        self.generate_annot_btn.clicked.connect(self.process_annotations_thread)
        actions_layout.addWidget(self.generate_annot_btn)
        
        self.view_annot_btn = QPushButton("View Annotation File")
        self.view_annot_btn.clicked.connect(self.view_annotation_file)
        self.view_annot_btn.setEnabled(False)
        actions_layout.addWidget(self.view_annot_btn)
        
        info_label = QLabel("Note: Annotation generation may take some time\nfor large datasets.")
        actions_layout.addWidget(info_label)
        
        actions_layout.addStretch(1)
        actions_group.setLayout(actions_layout)
        top_layout.addWidget(actions_group)
        
        layout.addLayout(top_layout)
    
    def clear_layout(self, layout):
        """Remove all widgets and layouts from the given layout"""
        if layout is None:
            return
            
        while layout.count():
            item = layout.takeAt(0)
            widget = item.widget()
            if widget is not None:
                widget.deleteLater()
            else:
                child_layout = item.layout()
                if child_layout is not None:
                    self.clear_layout(child_layout)

    def setup_sw_tab(self):
        """Setup the slow wave detection tab"""
        # Main layout
        layout = QVBoxLayout(self.sw_tab)
        
        # Top section split into two columns
        top_splitter = QSplitter(QtCore.Qt.Horizontal)
        
        # Left column - parameters
        params_widget = QWidget()
        params_layout = QVBoxLayout(params_widget)
        
        # Parameters group
        params_group = QGroupBox("Slow Wave Detection Parameters")
        params_form = QVBoxLayout()
        
        # Method selection
        method_layout = QHBoxLayout()
        method_layout.addWidget(QLabel("Detection Method:"))
        self.sw_method_combo = QComboBox()
        self.sw_method_combo.addItems(["Massimini2004", "AASM/Massimini2004",
                                       "Ngo2015", "Staresina2015",
                                       DELTAZC_METHOD])
        # The combo text is not the stored name for DeltaZC: the stored name
        # is built from the amplitude rule at Run (deltazc_token).
        self.sw_method_combo.setItemData(
            self.sw_method_combo.findText(DELTAZC_METHOD), DELTAZC_ITEM_TIP,
            QtCore.Qt.ToolTipRole)
        # DeltaZC's rule and its three values, kept across method switches
        # for the session (not saved across restarts)
        self._deltazc_rule = {'rule': 'P', 'p': 75, 'uv': 0.0, 'k': 3.0}
        method_layout.addWidget(self.sw_method_combo)
        params_form.addLayout(method_layout)
        
        # Add a container for method-specific parameters ===
        self.method_params_container = QGroupBox("Method-Specific Parameters")
        self.method_params_layout = QVBoxLayout(self.method_params_container)
        params_form.addWidget(self.method_params_container)
        
        # Connect method change to parameter update
        self.sw_method_combo.currentTextChanged.connect(self.update_sw_params_for_method)
        
        
        # Excluded event types: read-only echo of the Setup tab's one group.
        # This tab once owned two checkboxes of its own, named the same as the
        # spindle tab's pair, and silently drove that tab's runs. There is now
        # no per-tab state to collide - only a label.
        params_form.addLayout(self.build_reject_echo_row('sw_reject_echo'))

        params_group.setLayout(params_form)
        params_layout.addWidget(params_group)
        
        # Stage selection group
        stages_group = QGroupBox("Sleep Stage Selection")
        stages_layout = QHBoxLayout()
        
        self.sw_stage_checks = {}
        stages = ["NREM1", "NREM2", "NREM3", "REM", "Wake"]
        default_selected = ["NREM2", "NREM3"]
        
        for stage in stages:
            check = QCheckBox(stage)
            check.setChecked(stage in default_selected)
            stages_layout.addWidget(check)
            self.sw_stage_checks[stage] = check
        
        stages_group.setLayout(stages_layout)
        params_layout.addWidget(stages_group)
        
        params_layout.addStretch(1)
        top_splitter.addWidget(params_widget)
        
        # Right column - channel selection
        channels_widget = QWidget()
        channels_layout = QVBoxLayout(channels_widget)
        
        channels_group = QGroupBox("Channel Selection")
        channels_content = QHBoxLayout()
        
        # Available channels
        avail_layout = QVBoxLayout()
        avail_layout.addWidget(QLabel("Available Channels:"))
        avail_layout.addWidget(self._make_non_eeg_check('sw'))
        self.sw_available_list = QListWidget()
        self.sw_available_list.setSelectionMode(QAbstractItemView.ExtendedSelection)
        avail_layout.addWidget(self.sw_available_list)
        channels_content.addLayout(avail_layout)
        
        # Buttons
        btn_layout = QVBoxLayout()
        btn_layout.addStretch(1)
        
        self.sw_add_btn = QPushButton("Add >")  # Changed from self.add_btn
        self.sw_add_btn.clicked.connect(self.add_sw_channels)  # Need a new method
        btn_layout.addWidget(self.sw_add_btn)
        
        self.sw_remove_btn = QPushButton("< Remove")  # Changed from self.remove_btn
        self.sw_remove_btn.clicked.connect(self.remove_sw_channels)  # Need a new method
        btn_layout.addWidget(self.sw_remove_btn)
        
        self.sw_add_all_btn = QPushButton("Add All >>")  # Changed from self.add_all_btn
        self.sw_add_all_btn.clicked.connect(self.add_all_sw_channels)  # Need a new method
        btn_layout.addWidget(self.sw_add_all_btn)
        
        self.sw_remove_all_btn = QPushButton("<< Remove All")  # Changed from self.remove_all_btn
        self.sw_remove_all_btn.clicked.connect(self.remove_all_sw_channels)  # Need a new method
        btn_layout.addWidget(self.sw_remove_all_btn)
        
        btn_layout.addStretch(1)
        channels_content.addLayout(btn_layout)
        
        # Selected channels
        sel_layout = QVBoxLayout()
        sel_layout.addWidget(QLabel("Selected Channels:"))
        self.sw_selected_list = QListWidget()  # Changed from self.selected_list
        self.sw_selected_list.setSelectionMode(QAbstractItemView.ExtendedSelection)
        sel_layout.addWidget(self.sw_selected_list)
        channels_content.addLayout(sel_layout)
        
        
        channels_group.setLayout(channels_content)
        channels_layout.addWidget(channels_group)
        
        top_splitter.addWidget(channels_widget)
        
        # Add the splitter to the main layout
        layout.addWidget(top_splitter)
        
        # Action buttons
        action_layout = QHBoxLayout()
        self.detect_sw_btn = QPushButton("Detect Slow Waves")
        self.detect_sw_btn.clicked.connect(self.detect_sw_thread)
        self.detect_sw_btn.setStyleSheet("font-weight: bold;")
        action_layout.addWidget(self.detect_sw_btn)
        
        self.view_sw_results_btn = QPushButton("View Results")
        self.view_sw_results_btn.clicked.connect(self.view_sw_results)
        self.view_sw_results_btn.setEnabled(False)
        action_layout.addWidget(self.view_sw_results_btn)

        # Detection writes to neural_events.db and nothing else, so the flat
        # file collaborators ask for is produced here, on demand, from the
        # database as it currently stands.
        self.export_sw_csv_btn = QPushButton("Export CSV")
        self.export_sw_csv_btn.setToolTip(
            "Write the stored slow wave events and their density out as CSV "
            "files, from the database. Detection itself writes no CSV.")
        self.export_sw_csv_btn.clicked.connect(self.export_sw_csv)
        action_layout.addWidget(self.export_sw_csv_btn)

        layout.addLayout(action_layout)
        
        # Initialize method-specific parameters for the default method
        self.update_sw_params_for_method(self.sw_method_combo.currentText())    


    #: Staresina2015 selects on a percentile of peak-to-peak amplitude, not on
    #: an absolute voltage. One constant so the box, its note and the run log
    #: cannot describe it differently.
    STARESINA_PTP_TOOLTIP = (
        "Keep candidate waves whose peak-to-peak amplitude is at or above "
        "this percentile of all candidates on the channel — 75 keeps the top "
        "25%. This method has no absolute microvolt floor; the cut-off is "
        "relative to each channel's own amplitude distribution.\n\n"
        "Read-only: nothing the GUI can send reaches this percentile "
        "(ParalSWA.detect_slow_waves has no parameter for it), so it is held "
        "at Staresina's published 75.")

    def update_sw_params_for_method(self, method_name):
        """Update slow wave detection parameters based on selected method"""
        # Clear previous parameter widgets
        self.clear_layout(self.method_params_layout)
        
        # Import the detector class to access parameters
        try:
            
            if method_name == DELTAZC_METHOD:
                self._build_deltazc_panel()
                return
            # Create a temporary detector with the selected method to access its parameters
            detector = ImprovedDetectSlowWave(method=method_name)
            
            # Display info about the method
            method_descriptions = {
                "Massimini2004": "Detects slow waves via bandpass filtering (0.1 to 4 Hz) and amplitude/duration thresholds, marking negative half-waves and peaks.",
                "AASM/Massimini2004": "Adapts the Massimini method to use AASM-recommended amplitude and duration thresholds for standardized detection.",
                "Ngo2015": "Uses adaptive thresholds based on EEG variance for individualized, real-time slow wave detection, ideal for closed-loop stimulation.",
                "Staresina2015": "Targets very low frequencies (<1.25 Hz) with strict criteria to isolate slow oscillations in the EEG."
            }
            
            # Add description label
            if method_name in method_descriptions:
                desc_label = QLabel(method_descriptions[method_name])
                desc_label.setWordWrap(True)
                desc_label.setStyleSheet("color: #333; font-style: italic; background-color: #f0f4f7; padding: 8px; border-radius: 4px;")
                self.method_params_layout.addWidget(desc_label)
                self.method_params_layout.addSpacing(10)
            
            # Create header
            info_label = QLabel(f"<b>Parameters for {method_name}:</b>")
            info_label.setAlignment(QtCore.Qt.AlignCenter)
            self.method_params_layout.addWidget(info_label)
            
            # Initialize dict to store UI elements
            self.sw_param_widgets = {}
            
            if method_name in ["Massimini2004", "AASM/Massimini2004"]:
                # === Filter settings ===
                filter_group = QGroupBox("Filter Settings")
                filter_layout = QVBoxLayout()
                
                # Filter order
                order_layout = QHBoxLayout()
                order_layout.addWidget(QLabel("Filter Order:"))
                order_spin = QSpinBox()
                order_spin.setRange(1, 10)
                order_spin.setValue(detector.det_filt.get('order', 2))
                order_layout.addWidget(order_spin)
                filter_layout.addLayout(order_layout)
                
                # Frequency range
                freq_layout = QHBoxLayout()
                freq_layout.addWidget(QLabel("Frequency Range (Hz):"))
                
                freq_range = detector.det_filt.get('freq', (0.1, 4.0))
                
                freq_layout.addWidget(QLabel("Min:"))
                min_freq_spin = QDoubleSpinBox()
                min_freq_spin.setRange(0.01, 10.0)
                min_freq_spin.setSingleStep(0.1)
                min_freq_spin.setValue(freq_range[0])
                freq_layout.addWidget(min_freq_spin)
                
                freq_layout.addWidget(QLabel("Max:"))
                max_freq_spin = QDoubleSpinBox()
                max_freq_spin.setRange(0.1, 20.0)
                max_freq_spin.setSingleStep(0.1)
                max_freq_spin.setValue(freq_range[1])
                freq_layout.addWidget(max_freq_spin)
                
                filter_layout.addLayout(freq_layout)
                filter_group.setLayout(filter_layout)
                self.method_params_layout.addWidget(filter_group)
                
                # Store filter widgets
                self.sw_param_widgets["filter"] = {
                    "order": order_spin,
                    "min_freq": min_freq_spin,
                    "max_freq": max_freq_spin
                }
                
                # MODIFIED: Get trough duration from detector
                trough_group = QGroupBox("Trough Duration (Negative Half-Wave)")
                trough_layout = QHBoxLayout()
                
                trough_duration = detector.trough_duration
                
                # Same millisecond resolution as the duration pair below. No
                # current default needs it (0.3/0.25/1.0 all fit in 2
                # decimals), but these are seconds-valued boxes wired to a
                # detection criterion, and 10 ms granularity is not a property
                # anyone chose.
                trough_layout.addWidget(QLabel("Min (s):"))
                min_trough_spin = QDoubleSpinBox()
                min_trough_spin.setDecimals(3)
                min_trough_spin.setRange(0.01, 5.0)
                min_trough_spin.setSingleStep(0.05)
                min_trough_spin.setValue(trough_duration[0])
                trough_layout.addWidget(min_trough_spin)

                trough_layout.addWidget(QLabel("Max (s):"))
                max_trough_spin = QDoubleSpinBox()
                max_trough_spin.setDecimals(3)
                max_trough_spin.setRange(0.1, 10.0)
                max_trough_spin.setSingleStep(0.1)
                max_trough_spin.setValue(trough_duration[1])
                trough_layout.addWidget(max_trough_spin)
                
                trough_group.setLayout(trough_layout)
                self.method_params_layout.addWidget(trough_group)
                
                # Store trough duration widgets
                self.sw_param_widgets["trough_duration"] = {
                    "min": min_trough_spin,
                    "max": max_trough_spin
                }
                
                # MODIFIED: Get amplitude thresholds from detector
                threshold_group = QGroupBox("Amplitude Thresholds")
                threshold_layout = QVBoxLayout()
                
                # Negative peak threshold
                neg_layout = QHBoxLayout()
                neg_layout.addWidget(QLabel("Negative Peak Threshold (μV):"))
                neg_peak_spin = QDoubleSpinBox()
                neg_peak_spin.setRange(-200, 0)
                neg_peak_spin.setValue(detector.max_trough_amp)
                neg_layout.addWidget(neg_peak_spin)
                threshold_layout.addLayout(neg_layout)
                
                # Peak-to-peak threshold
                p2p_layout = QHBoxLayout()
                p2p_layout.addWidget(QLabel("Peak-to-Peak Threshold (μV):"))
                p2p_spin = QDoubleSpinBox()
                p2p_spin.setRange(0, 300)
                p2p_spin.setValue(detector.min_ptp)
                p2p_layout.addWidget(p2p_spin)
                threshold_layout.addLayout(p2p_layout)
                
                threshold_group.setLayout(threshold_layout)
                self.method_params_layout.addWidget(threshold_group)
                
                # Store threshold widgets
                self.sw_param_widgets["max_trough_amp"] = neg_peak_spin
                self.sw_param_widgets["min_ptp"] = p2p_spin
                    
            # MODIFIED: Different parameters for Ngo2015 and Staresina2015
            elif method_name in ["Ngo2015", "Staresina2015"]:
                # MODIFIED: Get lowpass filter settings from detector
                filter_group = QGroupBox("Lowpass Filter")
                filter_layout = QVBoxLayout()
                
                # Filter order
                order_layout = QHBoxLayout()
                order_layout.addWidget(QLabel("Filter Order:"))
                order_spin = QSpinBox()
                order_spin.setRange(1, 10)
                order_spin.setValue(detector.lowpass.get('order', 2))
                order_layout.addWidget(order_spin)
                filter_layout.addLayout(order_layout)
                
                # Cutoff frequency
                freq_layout = QHBoxLayout()
                freq_layout.addWidget(QLabel("Cutoff Frequency (Hz):"))
                freq_spin = QDoubleSpinBox()
                freq_spin.setRange(0.1, 20.0)
                freq_spin.setSingleStep(0.1)
                freq_spin.setValue(detector.lowpass.get('freq', 3.5))
                freq_layout.addWidget(freq_spin)
                filter_layout.addLayout(freq_layout)

                # Read-only: the method's published low-pass. Nothing on
                # this tab ever sent these two boxes, so editing them changed
                # nothing; the detector's low-pass is the upper bound of the
                # published band sent at run time (published_sw_band).
                lowpass_tip = (f"Published {method_name} low-pass, fixed. "
                               f"The duration boxes below do not change it.")
                for w in (order_spin, freq_spin):
                    w.setEnabled(False)
                    w.setToolTip(lowpass_tip)
                
                filter_group.setLayout(filter_layout)
                self.method_params_layout.addWidget(filter_group)
                
                # Store filter widgets
                self.sw_param_widgets["lowpass"] = {
                    "order": order_spin,
                    "freq": freq_spin
                }
                
                # MODIFIED: Get duration from detector
                dur_group = QGroupBox("Slow Wave Duration")
                dur_layout = QHBoxLayout()
                
                # Durations are in seconds and need millisecond resolution:
                # QDoubleSpinBox defaults to 2 decimals, which cannot hold
                # Ngo2015's published min_dur of 0.833 -- setValue(0.833) then
                # value() returned 0.83, so the tab sent a duration the method
                # never specified, and the derived band (1/min_dur) with it,
                # without the user touching anything. setDecimals must precede
                # setValue: it rounds the value already stored.
                dur_layout.addWidget(QLabel("Min (s):"))
                min_dur_spin = QDoubleSpinBox()
                min_dur_spin.setDecimals(3)
                min_dur_spin.setRange(0.01, 5.0)
                min_dur_spin.setSingleStep(0.05)
                dur_layout.addWidget(min_dur_spin)

                dur_layout.addWidget(QLabel("Max (s):"))
                max_dur_spin = QDoubleSpinBox()
                max_dur_spin.setDecimals(3)
                max_dur_spin.setRange(0.1, 10.0)
                max_dur_spin.setSingleStep(0.1)
                dur_layout.addWidget(max_dur_spin)

                # Read-only at the duration the detector really uses: it
                # ignores min_dur / max_dur for these two methods (by design,
                # extensions.py), so an editable box did nothing.
                pub_min, pub_max = published_sw_duration(method_name)
                for spin, val in ((min_dur_spin, pub_min),
                                  (max_dur_spin, pub_max)):
                    spin.setValue(val)
                    spin.setEnabled(False)
                    spin.setToolTip(PUBLISHED_DURATION_TIP)
                dur_group.setToolTip(PUBLISHED_DURATION_TIP)

                dur_group.setLayout(dur_layout)
                self.method_params_layout.addWidget(dur_group)
                
                # Store duration widgets
                self.sw_param_widgets["duration"] = {
                    "min": min_dur_spin,
                    "max": max_dur_spin
                }
                
                # The band the run uses and stores: the method's published
                # one, read-only. It used to be derived from the duration
                # boxes (1/max_dur - 1/min_dur), which moved the detector's
                # low-pass with every duration edit.
                band_lo, band_hi = published_sw_band(method_name)
                freq_group = QGroupBox("Frequency Band (published)")
                freq_layout = QVBoxLayout()
                self.sw_band_label = QLabel(
                    f"{band_lo:g}–{band_hi:g} Hz · low-pass at {band_hi:g} Hz "
                    f"as published; the duration boxes do not change it")
                self.sw_band_label.setAlignment(QtCore.Qt.AlignCenter)
                self.sw_band_label.setWordWrap(True)
                freq_layout.addWidget(self.sw_band_label)
                freq_group.setLayout(freq_layout)
                self.method_params_layout.addWidget(freq_group)
                
                # MODIFIED: Method-specific thresholds
                if method_name == "Ngo2015":
                    # MODIFIED: Get adaptive thresholds from detector
                    thresh_group = QGroupBox("Adaptive Thresholds")
                    thresh_layout = QVBoxLayout()
                    
                    # Peak threshold
                    peak_layout = QHBoxLayout()
                    peak_layout.addWidget(QLabel("Peak Threshold (σ):"))
                    peak_spin = QDoubleSpinBox()
                    peak_spin.setRange(0, 10)
                    peak_spin.setSingleStep(0.05)
                    peak_spin.setValue(detector.peak_thresh)
                    peak_spin.setToolTip("Threshold in standard deviations (σ) above mean")
                    peak_layout.addWidget(peak_spin)
                    thresh_layout.addLayout(peak_layout)
                    
                    # Peak-to-peak threshold
                    ptp_layout = QHBoxLayout()
                    ptp_layout.addWidget(QLabel("Peak-to-Peak Threshold (σ):"))
                    ptp_spin = QDoubleSpinBox()
                    ptp_spin.setRange(0, 10)
                    ptp_spin.setSingleStep(0.05)
                    ptp_spin.setValue(detector.ptp_thresh)
                    ptp_spin.setToolTip("Threshold in standard deviations (σ) above mean")
                    ptp_layout.addWidget(ptp_spin)
                    thresh_layout.addLayout(ptp_layout)
                    
                    thresh_group.setLayout(thresh_layout)
                    self.method_params_layout.addWidget(thresh_group)
                    
                    # Store threshold widgets
                    self.sw_param_widgets["peak_thresh"] = peak_spin
                    self.sw_param_widgets["ptp_thresh"] = ptp_spin
                    
                elif method_name == "Staresina2015":
                    # `detector.ptp_thresh` is a PERCENTILE, not microvolts:
                    # wonambi/detect/slowwave.py:351 does
                    # `ptp_thresh = percentile(ptp, opts.ptp_thresh)` and keeps
                    # `ptp >= ptp_thresh`, so the published 75 keeps the top
                    # 25% of candidates on each channel. The box used to be
                    # labelled "(μV)" while holding this number, and its value
                    # went out as `p2p_thresh` — harmless while that argument
                    # only reached a unit-confused post-hoc filter, but since
                    # 4.3 `p2p_thresh` is a real microvolt floor, so sending
                    # 75 from here would impose a 75 μV peak-to-peak gate this
                    # method never had. It is now logged and never sent; see
                    # the amplitude block in start_sw_detection.
                    #
                    # It is shown read-only at the published 75 rather than
                    # made editable: ParalSWA.detect_slow_waves() exposes no
                    # parameter that reaches `opts.ptp_thresh` (its only
                    # assignment is guarded by `meth == 'Ngo2015'`), so nothing
                    # the GUI can send would change the percentile.
                    ptp_group = QGroupBox("Peak-to-Peak Selection")
                    ptp_layout = QHBoxLayout()
                    ptp_layout.addWidget(QLabel("Peak-to-peak percentile:"))
                    ptp_spin = QDoubleSpinBox()
                    ptp_spin.setRange(0, 100)
                    ptp_spin.setValue(detector.ptp_thresh)
                    ptp_spin.setEnabled(False)
                    ptp_spin.setToolTip(self.STARESINA_PTP_TOOLTIP)
                    ptp_layout.addWidget(ptp_spin)
                    ptp_note = QLabel(
                        "Fixed at the published 75 — relative cut-off, not µV.")
                    ptp_note.setWordWrap(True)
                    ptp_note.setStyleSheet("color: #888888;")
                    ptp_note.setToolTip(self.STARESINA_PTP_TOOLTIP)
                    ptp_layout.addWidget(ptp_note)
                    ptp_group.setLayout(ptp_layout)
                    self.method_params_layout.addWidget(ptp_group)

                    # Store ptp threshold widget
                    self.sw_param_widgets["ptp_thresh"] = ptp_spin
            
            else:
                # If method not recognized
                error_label = QLabel(f"Error: Parameters for method '{method_name}' not available.")
                error_label.setStyleSheet("color: red;")
                self.method_params_layout.addWidget(error_label)
            
            # Add common options
            options_group = QGroupBox("Signal Processing Options")
            options_layout = QHBoxLayout()
            
            
            invert_check = QCheckBox("Invert Signal")
            invert_check.setChecked(False)  # Default is normal polarity
            options_layout.addWidget(invert_check)
            
            options_group.setLayout(options_layout)
            self.method_params_layout.addWidget(options_group)
            
            # Store option widgets
            self.sw_param_widgets["invert"] = invert_check
            
            # Add a spacer at the end
            self.method_params_layout.addStretch(1)
            
        except Exception as e:
            # If we can't import or access the detector
            self.write_log(f"Error loading parameters from ImprovedDetectSlowWave: {str(e)}")
            import traceback
            traceback.print_exc()
            
            error_label = QLabel(f"Error loading parameters: {str(e)}")
            error_label.setStyleSheet("color: red;")
            error_label.setWordWrap(True)
            self.method_params_layout.addWidget(error_label)
            
            # Log the change
            self.write_log(f"Updated parameters for {method_name} slow wave detection method")

    # ------------------------------------------------------------------
    # DeltaZC (delta waves): fixed band and duration, a chosen amplitude rule
    # ------------------------------------------------------------------
    def _build_deltazc_panel(self):
        """The DeltaZC branch of :meth:`update_sw_params_for_method`:
        description, read-only duration and band, the amplitude rule, the
        stored-name label and Invert Signal. Band and duration come from the
        library; the token from :func:`deltazc_token`."""
        lay = self.method_params_layout
        self.sw_param_widgets = {}
        desc = QLabel(DELTAZC_DESCRIPTION)
        desc.setWordWrap(True)
        desc.setStyleSheet("color: #333; font-style: italic; "
                           "background-color: #f0f4f7; padding: 8px; "
                           "border-radius: 4px;")
        lay.addWidget(desc)
        lay.addSpacing(10)
        head = QLabel(f"<b>Parameters for {DELTAZC_METHOD}:</b>")
        head.setAlignment(QtCore.Qt.AlignCenter)
        lay.addWidget(head)

        # --- Wave Duration (read-only, from the library) ---------------
        d_lo, d_hi = fixed_sw_duration(DELTAZC_METHOD)
        dur_group = QGroupBox("Wave Duration")
        dur_lay = QHBoxLayout()
        boxes = {}
        for key, label, val in (('min', "Min (s):", d_lo),
                                ('max', "Max (s):", d_hi)):
            dur_lay.addWidget(QLabel(label))
            spin = QDoubleSpinBox()
            spin.setDecimals(3)          # before setValue: it rounds
            spin.setRange(0.01, 10.0)
            spin.setValue(float(val))
            spin.setEnabled(False)
            spin.setToolTip(FIXED_DELTAZC_TIP)
            dur_lay.addWidget(spin)
            boxes[key] = spin
        dur_group.setToolTip(FIXED_DELTAZC_TIP)
        dur_group.setLayout(dur_lay)
        lay.addWidget(dur_group)
        self.sw_param_widgets["duration"] = boxes

        # --- Frequency Band (fixed) -----------------------------------
        b_lo, b_hi = fixed_sw_band(DELTAZC_METHOD)
        band_group = QGroupBox("Frequency Band (fixed)")
        band_lay = QVBoxLayout()
        self.sw_band_label = QLabel(
            f"{b_lo:g}–{b_hi:g} Hz band-pass · fixed for this method")
        self.sw_band_label.setAlignment(QtCore.Qt.AlignCenter)
        self.sw_band_label.setWordWrap(True)
        self.sw_band_label.setToolTip(FIXED_DELTAZC_TIP)
        band_lay.addWidget(self.sw_band_label)
        if DELTAZC_FILTER_ORDER:
            order_lbl = QLabel(
                f"{self._ordinal(DELTAZC_FILTER_ORDER)}-order Butterworth, "
                f"zero phase")
            order_lbl.setAlignment(QtCore.Qt.AlignCenter)
            order_lbl.setStyleSheet("color: #888888;")
            order_lbl.setToolTip(FIXED_DELTAZC_TIP)
            band_lay.addWidget(order_lbl)
            self.sw_param_widgets["filter_order_label"] = order_lbl
        band_group.setToolTip(FIXED_DELTAZC_TIP)
        band_group.setLayout(band_lay)
        lay.addWidget(band_group)

        # --- Amplitude Rule -------------------------------------------
        st = self._deltazc_rule
        rule_group = QGroupBox("Amplitude Rule")
        grid = QtWidgets.QGridLayout()
        self.deltazc_group = QtWidgets.QButtonGroup(rule_group)
        self.deltazc_group.setExclusive(True)
        r_p = QtWidgets.QRadioButton("Top share per channel")
        r_f = QtWidgets.QRadioButton("Fixed amplitude")
        r_m = QtWidgets.QRadioButton("Median + k × MAD")
        p_spin = QSpinBox()
        p_spin.setRange(1, 99)
        p_spin.setSingleStep(1)
        p_spin.setSuffix("th")
        p_spin.setValue(int(st['p']))
        f_spin = QDoubleSpinBox()
        f_spin.setDecimals(2)            # the method name holds two decimals
        f_spin.setRange(0.0, DELTAZC_F_MAX)
        f_spin.setSingleStep(0.5)
        f_spin.setSuffix(" µV")
        f_spin.setSpecialValueText("not set")   # 0 = not set
        f_spin.setValue(float(st['uv']))
        k_spin = QDoubleSpinBox()
        k_spin.setDecimals(2)
        k_spin.setRange(0.25, 10.0)
        k_spin.setSingleStep(0.5)
        k_spin.setValue(float(st['k']))
        for radio, tip in ((r_p, DELTAZC_P_TIP), (r_f, DELTAZC_F_TIP),
                           (r_m, DELTAZC_M_TIP.format(scale=MAD_SCALE))):
            radio.setToolTip(tip)
        p_spin.setToolTip(DELTAZC_P_TIP)
        f_spin.setToolTip(DELTAZC_F_TIP)
        k_spin.setToolTip(DELTAZC_M_TIP.format(scale=MAD_SCALE))
        for i, r in enumerate((r_p, r_f, r_m)):
            self.deltazc_group.addButton(r, i)
        grid.addWidget(r_p, 0, 0)
        grid.addWidget(QLabel("percentile"), 0, 1)
        grid.addWidget(p_spin, 0, 2)
        hint = QLabel("")
        hint.setStyleSheet("color: #888888;")
        grid.addWidget(hint, 1, 0, 1, 3)
        grid.addWidget(r_f, 2, 0)
        grid.addWidget(QLabel("at least"), 2, 1)
        grid.addWidget(f_spin, 2, 2)
        grid.addWidget(r_m, 3, 0)
        grid.addWidget(QLabel("k ="), 3, 1)
        grid.addWidget(k_spin, 3, 2)
        stored = QLabel("")
        stored.setStyleSheet("font-family: monospace;")
        grid.addWidget(stored, 4, 0, 1, 3)
        warn = QLabel(DELTAZC_P_WARNING)
        warn.setWordWrap(True)
        warn.setStyleSheet("color: #888888;")    # the tab's muted warning
        grid.addWidget(warn, 5, 0, 1, 3)
        rule_group.setLayout(grid)
        lay.addWidget(rule_group)
        {'P': r_p, 'F': r_f, 'M': r_m}[st['rule']].setChecked(True)
        self.sw_param_widgets["deltazc"] = {
            'radios': {'P': r_p, 'F': r_f, 'M': r_m},
            'boxes': {'P': p_spin, 'F': f_spin, 'M': k_spin},
            'hint': hint, 'stored': stored, 'warning': warn}
        self.deltazc_group.buttonToggled.connect(
            lambda *_: self._deltazc_changed())
        for box in (p_spin, f_spin, k_spin):
            box.valueChanged.connect(lambda *_: self._deltazc_changed())
        self._deltazc_changed()

        # --- Signal Processing Options (as for every method) -------------
        options_group = QGroupBox("Signal Processing Options")
        options_layout = QHBoxLayout()
        invert_check = QCheckBox("Invert Signal")
        invert_check.setChecked(False)
        options_layout.addWidget(invert_check)
        options_group.setLayout(options_layout)
        lay.addWidget(options_group)
        self.sw_param_widgets["invert"] = invert_check
        lay.addStretch(1)

    @staticmethod
    def _ordinal(n):
        n = int(n)
        suffix = 'th' if 10 <= n % 100 <= 20 else \
            {1: 'st', 2: 'nd', 3: 'rd'}.get(n % 10, 'th')
        return f"{n}{suffix}"

    def _deltazc_rule_choice(self):
        """``(rule, value)`` of the DeltaZC panel as it stands."""
        w = self.sw_param_widgets["deltazc"]
        rule = next(r for r, b in w['radios'].items() if b.isChecked())
        box = w['boxes'][rule]
        value = int(box.value()) if rule == 'P' else float(box.value())
        return rule, value

    def _deltazc_changed(self):
        """A radio or value changed: enable only the chosen row's box,
        remember the rule, refresh the hint, the stored name and the
        percentile warning."""
        w = (getattr(self, 'sw_param_widgets', None) or {}).get("deltazc")
        if not w:
            return
        rule, value = self._deltazc_rule_choice()
        for r, box in w['boxes'].items():
            box.setEnabled(r == rule)
        self._deltazc_rule = {'rule': rule,
                              'p': int(w['boxes']['P'].value()),
                              'uv': float(w['boxes']['F'].value()),
                              'k': float(w['boxes']['M'].value())}
        p = int(w['boxes']['P'].value())
        w['hint'].setText(
            f"keeps the top {100 - p}% of candidate waves on each channel")
        w['warning'].setVisible(rule == 'P')
        # A fixed value under the 1 µV floor (or not set) is a name Run
        # refuses, so no name is shown for it. k needs no guard: every value
        # the box allows (0.25-10, two decimals) is accepted.
        if rule == 'F' and value < DELTAZC_F_MIN:
            w['stored'].setText(DELTAZC_NO_NAME)
            return
        try:
            name = deltazc_token(rule, value)
        except (ValueError, RuntimeError):
            name = "—"
        w['stored'].setText(f"Stored as method: {name}")

    def _deltazc_method_or_warn(self):
        """The stored DeltaZC name for the panel's rule, or ``None`` after
        telling the user why there is none (the run does not start)."""
        w = self.sw_param_widgets["deltazc"]
        rule, value = self._deltazc_rule_choice()
        f_box = w['boxes']['F']
        if rule == 'F' and value <= 0:
            QMessageBox.warning(self, DELTAZC_NEEDED_TITLE,
                                DELTAZC_NEEDED_TEXT)
            f_box.setFocus()
            return None
        if rule == 'F' and value < DELTAZC_F_MIN:
            QMessageBox.warning(self, DELTAZC_RANGE_TITLE,
                                DELTAZC_RANGE_TEXT.format(value=f"{value:g}"))
            f_box.setFocus()
            return None
        try:
            return deltazc_token(rule, value)
        except ValueError:
            QMessageBox.warning(self, DELTAZC_REFUSED_TITLE,
                                DELTAZC_REFUSED_TEXT.format(
                                    value=f"{value:g}"))
            if rule == 'F':
                f_box.setFocus()
            return None

    def detect_sw_thread(self):
        """Start slow wave detection in a separate thread"""
        if not self.dataset:
            QMessageBox.critical(self, "Error", "No dataset loaded. Please load a dataset first.")
            return
        # this recording's database, or no run (spec 4.7 item 1)
        if not self._db_run_gate():
            return

        
        # Check if annotation file exists
        if not os.path.isfile(self.annot_file_path):
            response = QMessageBox.question(
                self, "Annotation File Missing", 
                "No annotation file found. Would you like to generate annotations first?",
                QMessageBox.Yes | QMessageBox.No
            )
            if response == QMessageBox.Yes:
                self.tabs.setCurrentIndex(1)  # Switch to annotation tab
                return
            else:
                return


        # Get the selected method
        self.sw_method = self.sw_method_combo.currentText()
        
        # Check if channels are selected
        if not self.selected_channels:
            QMessageBox.critical(self, "Error", "No channels selected. Please select at least one channel.")
            return
        self._log_non_eeg_selection(self.selected_channels)
        
        # Get selected sleep stages
        self.selected_stages = [stage for stage, check in self.sw_stage_checks.items() if check.isChecked()]
        if not self.selected_stages:
            QMessageBox.critical(self, "Error", "No sleep stages selected. Please select at least one stage.")
            return

        # DeltaZC: the stored name is built here, once, from the amplitude
        # rule (deltazc_token); every later use takes it, never the combo text
        delta = self.sw_method == DELTAZC_METHOD
        if delta:
            token = self._deltazc_method_or_warn()
            if token is None:
                return
            self.sw_method = token
        


        # ===  Get method-specific parameters depending on the selected method ===
        try:
            # Common parameters for all methods
            polar = 'opposite' if self.sw_param_widgets.get("invert", QCheckBox()).isChecked() else 'normal'
            
            # ===  Method-specific parameters ===
            if delta:
                # Fixed band and duration, and an amplitude rule carried by
                # the method name alone: nothing else is sent. The band is
                # kept here for the scoring gate, counts and density; the
                # detector call sends frequency=None (detect_sw).
                frequency = fixed_sw_band(self.sw_method)
                trough_duration = None
                min_dur = max_dur = None
                neg_peak_thresh = p2p_thresh = None
                peak_thresh_sigma = ptp_thresh_sigma = None
            elif self.sw_method in ["Massimini2004", "AASM/Massimini2004"]:
                # Get filter parameters
                filter_widgets = self.sw_param_widgets["filter"]
                frequency = (filter_widgets["min_freq"].value(), filter_widgets["max_freq"].value())
                
                # For Massimini methods, use trough_duration instead of min_dur/max_dur 
                trough_widgets = self.sw_param_widgets["trough_duration"]
                trough_duration = (trough_widgets["min"].value(), trough_widgets["max"].value())
                
                # Get amplitude thresholds
                neg_peak_thresh = self.sw_param_widgets["max_trough_amp"].value()
                p2p_thresh = self.sw_param_widgets["min_ptp"].value()
 
                # These methods don't use min_dur/max_dur
                min_dur = None
                max_dur = None
                
                
            elif self.sw_method in ["Ngo2015", "Staresina2015"]:
                # None: the detector uses the method's published duration
                # for these two methods whatever it is given, so sending the
                # (read-only) boxes would record values that were not used.
                # ParalSWA records None as "the method's published
                # criterion"; the duration actually used is logged below.
                min_dur = None
                max_dur = None
                
                # The published band, never 1/duration: the detector uses
                # its upper bound as the low-pass and the database stores the
                # pair as the run's band (see published_sw_band).
                frequency = published_sw_band(self.sw_method)
                # These methods don't use trough_duration
                trough_duration = None
                
                # Neither of these methods defines an absolute microvolt
                # amplitude criterion: Ngo thresholds at a multiple of the
                # mean, Staresina at a percentile of peak-to-peak amplitude.
                # None therefore means "run the method as published", which is
                # what this tab offers. An explicit µV floor is still
                # available from the scripting API (pass neg_peak_thresh /
                # p2p_thresh to ParalSWA.detect_slow_waves), where the library
                # logs it as a deliberate deviation from the paper.
                neg_peak_thresh = None
                p2p_thresh = None

                if self.sw_method == "Ngo2015":
                   # Get thresholds - these are in sigma units for adaptive thresholds
                    peak_thresh_sigma = self.sw_param_widgets["peak_thresh"].value()
                    ptp_thresh_sigma = self.sw_param_widgets["ptp_thresh"].value()
                    ptp_percentile = None

                else:  # Staresina2015
                    # The percentile box is read-only, so this is always
                    # Staresina's published 75. It is logged for the record
                    # and deliberately NOT sent as `p2p_thresh`: the detector
                    # reads the percentile from `opts.ptp_thresh`, which is
                    # not settable from here, whereas `p2p_thresh` is now a
                    # real microvolt floor. Sending 75 there would silently
                    # impose a 75 µV peak-to-peak gate this method never had.
                    ptp_percentile = self.sw_param_widgets["ptp_thresh"].value()
                    peak_thresh_sigma = None
                    ptp_thresh_sigma = None
            
            else:
                # Default fallback if method is not recognized
                self.write_log(f"Warning: Unknown method '{self.sw_method}', using default parameters")
                frequency = (0.1, 4.0)
                
                # Default to using trough_duration 
                trough_duration = (0.3, 1.0)
                min_dur = None
                max_dur = None
                
                neg_peak_thresh = -80.0
                p2p_thresh = 140.0
                
            # Log the processed parameters
            if delta:
                self.write_log(
                    f"Using method: {self.sw_method} (delta waves, adapted "
                    f"method; {deltazc_rule_words(self.sw_method)})")
            else:
                self.write_log(f"Using method: {self.sw_method}")
            self.write_log(f"Frequency range: {frequency} Hz")
            
            #  Log the appropriate duration parameter based on method 
            if delta:
                d_lo, d_hi = fixed_sw_duration(self.sw_method)
                self.write_log(f"Duration range: {d_lo:g}-{d_hi:g} s "
                               f"(fixed for DeltaZC)")
            elif self.sw_method in ["Massimini2004", "AASM/Massimini2004"]:
                self.write_log(f"Trough duration: {trough_duration[0]:.2f}-{trough_duration[1]:.2f} s")
            elif self.sw_method in PUBLISHED_BAND_SW_METHODS:
                d_lo, d_hi = published_sw_duration(self.sw_method)
                self.write_log(f"Duration range: {d_lo:g}-{d_hi:g} s "
                               f"(published; not settable for this method)")
            elif min_dur is not None and max_dur is not None:
                self.write_log(f"Duration range: {min_dur:.2f}-{max_dur:.2f} s")
                
            # Only the Massimini family takes microvolt amplitude criteria
            # from this tab. Ngo2015 and Staresina2015 run on their published
            # criteria with no absolute μV floor, so logging a μV number for
            # them would put a false record in the log tab.
            if delta:
                self.write_log(
                    "Amplitude criteria: the rule in the method name only "
                    "(no band, duration or amplitude argument is sent).")
            elif self.sw_method in ["Massimini2004", "AASM/Massimini2004"]:
                self.write_log(f"Negative peak threshold: {neg_peak_thresh} μV")
                self.write_log(f"Peak-to-peak threshold: {p2p_thresh} μV")
            elif self.sw_method == "Staresina2015":
                self.write_log(
                    f"Peak-to-peak percentile: {ptp_percentile:g} "
                    f"(keeps the top {100 - ptp_percentile:g}% by amplitude)")
                self.write_log(
                    "Amplitude criteria: published Staresina2015 criteria "
                    "only (neg_peak_thresh=None, p2p_thresh=None). An "
                    "absolute μV floor is available from the scripting API.")
            elif self.sw_method == "Ngo2015":
                self.write_log(
                    "Amplitude criteria: published Ngo2015 adaptive "
                    "thresholds only (neg_peak_thresh=None, "
                    "p2p_thresh=None). An absolute μV floor is available "
                    "from the scripting API.")
            else:
                self.write_log(
                    f"Amplitude arguments sent to the detector: "
                    f"neg_peak_thresh={neg_peak_thresh}, "
                    f"p2p_thresh={p2p_thresh}")

            if self.sw_method == "Ngo2015":
                self.write_log(f"Adaptive peak threshold: {peak_thresh_sigma} σ")
                self.write_log(f"Adaptive peak-to-peak threshold: {ptp_thresh_sigma} σ")

            self.write_log(f"Signal polarity: {polar}")
            
        except Exception as e:
            self.write_log(f"Error processing parameters: {str(e)}")
            import traceback
            traceback.print_exc()
            QMessageBox.critical(self, "Error", f"Error processing parameters: {str(e)}")
            return
        
        # Store parameters for the detection thread, including method-specific duration params
        self.sw_detection_params = {
            'method': self.sw_method,
            'chan': self.selected_channels,
            'frequency': frequency,
            'neg_peak_thresh': neg_peak_thresh,
            'p2p_thresh': p2p_thresh,
            'polar': polar,
            # Read ONCE, here, into the params the thread copies: the same
            # reading drives detection, the density denominator, the stored
            # scope and the summary, so a checkbox toggled mid-run cannot
            # change the meaning of a run already in flight.
            'reject_types': self.selected_reject_types(),
            'stage': self.selected_stages
        }
        
        # Add the appropriate duration parameter based on the method 
        if self.sw_method in ["Massimini2004", "AASM/Massimini2004"]:
            self.sw_detection_params['trough_duration'] = trough_duration
        else:
            self.sw_detection_params['min_dur'] = min_dur
            self.sw_detection_params['max_dur'] = max_dur
            # Add method-specific parameters
            if self.sw_method == "Ngo2015":
                self.sw_detection_params['peak_thresh_sigma'] = peak_thresh_sigma
                self.sw_detection_params['ptp_thresh_sigma'] = ptp_thresh_sigma
    
        
        # runs of this scope under another exclusion set: ask first
        reject_types = self._exclusion_gate(
            'slow_wave', self.sw_detection_params['method'],
            self.sw_detection_params['frequency'])
        if reject_types is None:
            return
        self.sw_detection_params['reject_types'] = reject_types

        # the scoring as it is on disk now, read once here and used by both
        # the scoring-changed check and the run
        annot = self._fresh_annotations()
        if annot is None:
            return
        # events of this scope detected under another scoring: ask first
        go, replace = self._scoring_gate(
            'slow_wave', self.sw_detection_params['method'],
            self.sw_detection_params['frequency'],
            self.sw_detection_params['stage'],
            self.sw_detection_params['chan'],
            self.sw_detection_params['reject_types'], annotations=annot)
        if not go:
            return
        self._sw_run_annotations = annot
        if replace:
            self.sw_detection_params['replace_channels'] = list(replace)

        # Start detection
        self.statusBar().showMessage(
            self._replace_status('slow_wave', self.sw_detection_params['method'],
                                 replace)
            or (f"Detecting delta waves ({self.sw_method})..." if delta
                else "Detecting slow waves..."))
        self.progress.setVisible(True)
        self.progress.setRange(0, 0)  # Indeterminate progress
        
        # Disable button
        self.detect_sw_btn.setEnabled(False)
        
        # Log
        self.write_log("Starting delta wave detection..." if delta
                       else "Starting slow wave detection...")
        self._log_excluding(self.sw_detection_params['reject_types'])
        
        # Start thread
        self.sw_thread = threading.Thread(target=self.detect_sw)
        self.sw_thread.daemon = True
        self.sw_thread.start()

    def detect_sw(self):
        """Detect slow waves (runs in a thread)"""
        try:
            # Listen on the library logger, not on this processor's logger, so
            # dataset-level messages reach the pane too. Idempotent.
            self.ensure_gui_log_handler()

            data = self.dataset
            annot = self._run_annotations('_sw_run_annotations')

            # Create sw results directory
            json_dir = os.path.join(self.output_dir, "wonambi", "sw_results")
            if not os.path.exists(json_dir):
                os.makedirs(json_dir)
                self.write_log(f"Created directory: {json_dir}")

            # Create ParalSWA instance
            event_processor = ParalSWA(dataset=data, annotations=annot,
                                       log_level=logging.INFO, log_file=None)

            # No per-processor handler: ParalSWA's logger is a child of
            # 'turtlewave_hdEEG' and propagates to the handler attached there.

            # Get parameters from the thread preparation
            params = self.sw_detection_params.copy()

            # Detect slow waves
            self.write_log(f"Calling detect_slow_waves with method={params['method']}")
            self.write_log(f"Using {len(params['chan'])} channels")
            self.write_log(f"Sleep stages: {', '.join(params['stage'])}")

            # Pass the appropriate duration parameters based on the method 
            detect_kwargs = {k: v for k, v in params.items() if k not in ['min_dur', 'max_dur', 
                                                                          'trough_duration', 'peak_thresh_sigma', 
                                                                          'ptp_thresh_sigma']}
            delta = is_delta_method(params['method'])
            label = "Delta wave" if delta else "Slow wave"
            # Method-specific parameters
            if delta:
                # the method name carries the rule; band, duration and
                # amplitude arguments stay None
                for k in ('frequency', 'neg_peak_thresh', 'p2p_thresh'):
                    detect_kwargs[k] = None
            elif params['method'] in ["Massimini2004", "AASM/Massimini2004"]:
                # For Massimini methods, use trough_duration
                self.write_log(f"Using trough_duration: {params['trough_duration']}")
                detect_kwargs['trough_duration'] = params['trough_duration']
            else:
                
                # For Ngo2015 and Staresina2015, use min_dur and max_dur
                self.write_log(f"Using min_dur: {params['min_dur']} and max_dur: {params['max_dur']}")
                detect_kwargs['min_dur'] = params['min_dur']
                detect_kwargs['max_dur'] = params['max_dur']
                if params['method'] == "Ngo2015" and 'peak_thresh_sigma' in params and 'ptp_thresh_sigma' in params:
                    self.write_log(f"Using adaptive thresholds: peak_thresh_sigma={params['peak_thresh_sigma']}, ptp_thresh_sigma={params['ptp_thresh_sigma']}")
                    detect_kwargs['peak_thresh_sigma'] = params['peak_thresh_sigma']
                    detect_kwargs['ptp_thresh_sigma'] = params['ptp_thresh_sigma']
            
            detect_kwargs['cat'] = (1, 1, 1, 0)  # concatenate within and between stages, cycles separate
            self.write_log("Using cat=(1, 1, 1, 0) for event concatenation")

            detect_kwargs['json_dir'] = json_dir  # Added parameter
            detect_kwargs['save_to_annotations'] = False  # Added parameter

            # Resolve the database BEFORE detecting: an unwritable target must
            # cost a dialog, not an hour of detection with nowhere to put the
            # results. write_db is left at its default (None = the database),
            # so no per-channel JSON is written.
            db_path = self.run_db_path()
            subject = self.resolve_subject()
            detect_kwargs['db_path'] = db_path
            detect_kwargs['subject'] = subject
            self.write_log(
                f"Slow wave rows will be keyed under subject '{subject}'")

            # Snapshot the runs already recorded for this scope, so the rows
            # this run writes can be told apart from rows an earlier run left.
            runs_before = self.db_run_ids(db_path, 'slow_wave', params['method'])

            try:
                slow_waves = event_processor.detect_slow_waves(**detect_kwargs)
            except ValueError as e:
                if delta and "only method of its run" in str(e):
                    # DeltaZC refused alongside another method: raised before anything is
                    # written; say so, reset nothing on the tab
                    self.write_log(f"{DELTAZC_ALONE_TITLE}: {e}")
                    QtCore.QMetaObject.invokeMethod(
                        self, "show_deltazc_alone", QtCore.Qt.QueuedConnection)
                    return
                raise
            self.log_review_carryover(event_processor,
                                      params.get('replace_channels'))
            sw_count = self.log_event_count(label, slow_waves)

            # The method is kept UNESCAPED for every database query: that is how
            # the detector stores it, so 'AASM/Massimini2004' must not be
            # flattened to 'AASM_Massimini2004' here.
            runs_after = self.db_run_ids(db_path, 'slow_wave', params['method'])
            new_runs = (None if runs_before is None or runs_after is None
                        else runs_after - runs_before)
            if not new_runs:
                self.write_log(
                    "Could not identify this run's own database run id, so the "
                    "counts below cover every run stored for this method, band "
                    "and stage set - not only this one.")
            sw_rows, sw_channels = self.count_db_events(
                db_path, 'slow_wave', params['method'], params['frequency'],
                params['stage'], run_ids=new_runs)

            sw_coverage = self.verify_db_channels(
                label, db_path, 'slow_wave', params['method'],
                params['chan'], params['frequency'], params['stage'])

            # Density from the database, not from JSON. The denominator is the
            # searched time this run stored in analysed_time, selected by the
            # run's own exclusion set.
            self.report_db_density(
                label, db_path, 'slow_wave', params['method'],
                params['frequency'], params['stage'], subject,
                params['reject_types'])

            self.remember_run_scope(
                "Slow wave", db_path=db_path, event_type='slow_wave',
                method=params['method'], frequency=params['frequency'],
                stage=list(params['stage']), subject=subject,
                reject_types=list(params['reject_types']),
                out_dir=json_dir)

            self.log_run_outcome("Slow wave", db_path, sw_count, sw_rows,
                                 sw_channels, sw_coverage)

            try:
                # Prepare parameters summary
                parameters_summary = {
                    'method': params['method'],
                    'frequency_range': params['frequency'],
                    'channels': params['chan'],
                    'stages': params['stage'],
                    'polar': params['polar'],
                    'reject_types': list(params['reject_types']),
                }
                
                # Add method-specific duration parameters
                if params['method'] in ["Massimini2004", "AASM/Massimini2004"]:
                    parameters_summary['trough_duration'] = params.get('trough_duration')
                else:
                    parameters_summary['min_dur'] = params.get('min_dur')
                    parameters_summary['max_dur'] = params.get('max_dur')
                    if params['method'] in PUBLISHED_BAND_SW_METHODS:
                        # min_dur/max_dur are None (the published criterion);
                        # name the duration the detector actually used
                        parameters_summary['duration'] = list(
                            published_sw_duration(params['method']))
                    elif delta:
                        parameters_summary['duration'] = list(
                            fixed_sw_duration(params['method']))
                    if params['method'] == "Ngo2015":
                        parameters_summary['peak_thresh_sigma'] = params.get('peak_thresh_sigma')
                        parameters_summary['ptp_thresh_sigma'] = params.get('ptp_thresh_sigma')
                
                # Report the database, because that is where the results are.
                # Detection writes no CSV, so naming one here would send a
                # reader to a file that does not exist.
                results_summary = {
                    'total_slow_waves_detected': len(slow_waves) if 'slow_waves' in locals() else 0,
                    'channels_requested': len(params['chan']),
                    'channels_in_database': sw_channels,
                    'events_written_to_database': sw_rows,
                    'database_file': db_path,
                    'subject': subject,
                    'channels_missing_from_database': (
                        (sw_coverage or {}).get('missing') or []),
                }
                
                # Save detection summary
                event_processor.save_detection_summary(
                    output_dir=json_dir,
                    method=params['method'],
                    parameters=parameters_summary,
                    results_summary=results_summary
                )
                
            except Exception as e:
                self.write_log(f"Note: Could not save detection summary: {e}")

            QtCore.QMetaObject.invokeMethod(
                self, "finish_sw_detection", 
                QtCore.Qt.QueuedConnection
            )
            
        except Exception as e:
            # the library's reject-set refusal gets the plain-words box;
            # anything else keeps the generic error path
            if not self._exclusion_backstop(
                    e, 'slow_wave', self.sw_detection_params.get('method')):
                self.write_log(f"Error detecting slow waves: {str(e)}")
                import traceback
                traceback.print_exc()
                QtCore.QMetaObject.invokeMethod(
                    self, "show_error",
                    QtCore.Qt.QueuedConnection,
                    QtCore.Q_ARG(str, f"Failed to detect slow waves: {str(e)}")
                )
            
            # Re-enable button in main thread
            QtCore.QMetaObject.invokeMethod(
                self.detect_sw_btn, "setEnabled", 
                QtCore.Qt.QueuedConnection,
                QtCore.Q_ARG(bool, True)
            )
            
            QtCore.QMetaObject.invokeMethod(
                self.progress, "setVisible",
                QtCore.Qt.QueuedConnection,
                QtCore.Q_ARG(bool, False)
            )

    # ============================================================
    # K-Complex Detection
    # ============================================================
    # KCs share the slow-wave detection pipeline (Wonambi's
    # AASM/Massimini2004 thresholds match AASM KC criteria), with one
    # extra knob: `min_isolation` enforces a gap between successive KCs
    # so a KC can't just be one cycle of an N3 slow-oscillation train.
    # The method combo is restricted to Massimini2004 / AASM/Massimini2004;
    # Ngo2015 and Staresina2015 target slow oscillations and are not
    # appropriate for KC scoring.
    #
    # Starting a K-complex run is gated off for this release, at the user's
    # request. The tab, its parameters and everything that reads
    # already-detected K-complexes out of the database stay available; only
    # launching a new detection is blocked. The switch is GUI-only: nothing
    # here gates ParalKC, so scripted and cluster callers keep working.
    # Setting KC_DETECTION_ENABLED back to True restores every control, so the
    # decision lives in one place.
    #
    # The reason text says nothing about why the release turned it off -- that
    # is a decision, not a defect, and defect-specific wording goes stale. It
    # does state what changed for scripted callers, because "not gated" is not
    # the same as "unchanged": ImprovedDetectKComplex moved the
    # AASM/Massimini2004 defaults to -40/75 uV and now measures the isolation
    # gap between negative peaks, so their counts move.

    KC_DETECTION_ENABLED = False

    KC_DISABLED_REASON = (
        "K-complex detection is turned off in this release.\n\n"
        "K-complexes already stored in the database are unaffected: you can "
        "still view them in the event review GUI and write them out with "
        "Export CSV on this tab.\n\n"
        "This switch gates the GUI only — scripted and cluster code can still "
        "call ParalKC.detect_kcomplexes. What that returns does change in "
        "this release: the AASM/Massimini2004 defaults moved from -37/70 µV "
        "to Wonambi's published -40/75 µV, and the isolation gap is now "
        "measured between negative peaks rather than positive ones. Counts "
        "move on both axes, so do not pool new runs with K-complexes detected "
        "by an earlier version.")

    KC_DISABLED_SHORT = (
        "K-complex detection is turned off in this release. Stored "
        "K-complexes can still be reviewed and exported. Scripted ParalKC "
        "runs are not gated by this switch, but what they detect changes in "
        "this release — hover for detail.")

    def setup_kcomplex_tab(self):
        """Setup the K-complex detection tab"""
        layout = QVBoxLayout(self.kcomplex_tab)

        top_splitter = QSplitter(QtCore.Qt.Horizontal)

        # Left column - parameters
        params_widget = QWidget()
        params_layout = QVBoxLayout(params_widget)

        params_group = QGroupBox("K-Complex Detection Parameters")
        params_form = QVBoxLayout()

        # Method selection (KC-appropriate methods only)
        method_layout = QHBoxLayout()
        method_layout.addWidget(QLabel("Detection Method:"))
        self.kc_method_combo = QComboBox()
        self.kc_method_combo.addItems(["AASM/Massimini2004", "Massimini2004"])
        method_layout.addWidget(self.kc_method_combo)
        params_form.addLayout(method_layout)

        # Method-specific parameter container
        self.kc_method_params_container = QGroupBox("Method-Specific Parameters")
        self.kc_method_params_layout = QVBoxLayout(self.kc_method_params_container)
        params_form.addWidget(self.kc_method_params_container)
        self.kc_method_combo.currentTextChanged.connect(self.update_kc_params_for_method)

        # Isolation criterion (KC-only)
        iso_group = QGroupBox("Isolation")
        iso_layout = QHBoxLayout()
        iso_layout.addWidget(QLabel("Min isolation (s):"))
        self.kc_min_isolation_spin = QDoubleSpinBox()
        self.kc_min_isolation_spin.setDecimals(3)  # seconds; see the SW tab
        self.kc_min_isolation_spin.setRange(0.0, 5.0)
        self.kc_min_isolation_spin.setSingleStep(0.1)
        self.kc_min_isolation_spin.setValue(1.0)
        self.kc_min_isolation_spin.setToolTip(
            "Minimum gap between successive K-complex troughs. KCs closer "
            "than this are dropped — distinguishes a KC from one cycle of "
            "a continuous slow-oscillation train. Set to 0 to disable.")
        iso_layout.addWidget(self.kc_min_isolation_spin)
        iso_group.setLayout(iso_layout)
        params_form.addWidget(iso_group)

        # Excluded event types: read-only echo of the Setup tab's one group.
        params_form.addLayout(self.build_reject_echo_row('kc_reject_echo'))

        params_group.setLayout(params_form)
        params_layout.addWidget(params_group)

        # Stage selection — N2 only by default
        stages_group = QGroupBox("Sleep Stage Selection")
        stages_layout = QHBoxLayout()
        self.kc_stage_checks = {}
        stages = ["NREM1", "NREM2", "NREM3", "REM", "Wake"]
        default_selected = ["NREM2"]
        for stage in stages:
            check = QCheckBox(stage)
            check.setChecked(stage in default_selected)
            stages_layout.addWidget(check)
            self.kc_stage_checks[stage] = check
        stages_group.setLayout(stages_layout)
        params_layout.addWidget(stages_group)

        params_layout.addStretch(1)
        top_splitter.addWidget(params_widget)

        # Right column - channel selection
        channels_widget = QWidget()
        channels_layout = QVBoxLayout(channels_widget)

        channels_group = QGroupBox("Channel Selection")
        channels_content = QHBoxLayout()

        avail_layout = QVBoxLayout()
        avail_layout.addWidget(QLabel("Available Channels:"))
        avail_layout.addWidget(self._make_non_eeg_check('kc'))
        self.kc_available_list = QListWidget()
        self.kc_available_list.setSelectionMode(QAbstractItemView.ExtendedSelection)
        avail_layout.addWidget(self.kc_available_list)
        channels_content.addLayout(avail_layout)

        btn_layout = QVBoxLayout()
        btn_layout.addStretch(1)
        self.kc_add_btn = QPushButton("Add >")
        self.kc_add_btn.clicked.connect(self.add_kc_channels)
        btn_layout.addWidget(self.kc_add_btn)
        self.kc_remove_btn = QPushButton("< Remove")
        self.kc_remove_btn.clicked.connect(self.remove_kc_channels)
        btn_layout.addWidget(self.kc_remove_btn)
        self.kc_add_all_btn = QPushButton("Add All >>")
        self.kc_add_all_btn.clicked.connect(self.add_all_kc_channels)
        btn_layout.addWidget(self.kc_add_all_btn)
        self.kc_remove_all_btn = QPushButton("<< Remove All")
        self.kc_remove_all_btn.clicked.connect(self.remove_all_kc_channels)
        btn_layout.addWidget(self.kc_remove_all_btn)
        btn_layout.addStretch(1)
        channels_content.addLayout(btn_layout)

        sel_layout = QVBoxLayout()
        sel_layout.addWidget(QLabel("Selected Channels:"))
        self.kc_selected_list = QListWidget()
        self.kc_selected_list.setSelectionMode(QAbstractItemView.ExtendedSelection)
        sel_layout.addWidget(self.kc_selected_list)
        channels_content.addLayout(sel_layout)

        channels_group.setLayout(channels_content)
        channels_layout.addWidget(channels_group)
        top_splitter.addWidget(channels_widget)

        layout.addWidget(top_splitter)

        action_layout = QHBoxLayout()
        self.detect_kc_btn = QPushButton("Detect K-Complexes")
        self.detect_kc_btn.clicked.connect(self.detect_kc_thread)
        self.detect_kc_btn.setStyleSheet("font-weight: bold;")
        # Greyed out for this release - see KC_DISABLED_REASON. A disabled
        # button takes no mouse click and no Space/Return from the keyboard,
        # so detect_kc_thread() cannot be reached through it either way.
        if not self.KC_DETECTION_ENABLED:
            self.detect_kc_btn.setEnabled(False)
            self.detect_kc_btn.setToolTip(self.KC_DISABLED_REASON)
        action_layout.addWidget(self.detect_kc_btn)

        self.view_kc_results_btn = QPushButton("View Results")
        self.view_kc_results_btn.clicked.connect(self.view_kc_results)
        # Stays disabled: it reads wonambi/kc_results/*.csv, the legacy
        # per-channel directory that 4.2.0 stopped writing, so enabling it
        # would point at files this version never produces.
        self.view_kc_results_btn.setEnabled(False)
        self.view_kc_results_btn.setToolTip(
            "Unavailable: this reads the legacy kc_results/*.csv directory, "
            "which this version no longer writes. Use Export CSV on this tab "
            "or the event review GUI — both read the database.")
        action_layout.addWidget(self.view_kc_results_btn)

        # See the slow wave tab: the flat file is produced on demand from the
        # database, not as a side effect of detection.
        self.export_kc_csv_btn = QPushButton("Export CSV")
        self.export_kc_csv_btn.setToolTip(
            "Write the stored K-complex events and their density out as CSV "
            "files, from the database. Detection itself writes no CSV.")
        self.export_kc_csv_btn.clicked.connect(self.export_kc_csv)
        action_layout.addWidget(self.export_kc_csv_btn)
        layout.addLayout(action_layout)

        if not self.KC_DETECTION_ENABLED:
            # A disabled button accepts no click, so the reason has to be
            # readable without one: it sits on the page as well as in the
            # button's tooltip.
            self.kc_disabled_notice = QLabel(self.KC_DISABLED_SHORT)
            self.kc_disabled_notice.setWordWrap(True)
            self.kc_disabled_notice.setToolTip(self.KC_DISABLED_REASON)
            self.kc_disabled_notice.setStyleSheet("color: #888888;")
            layout.addWidget(self.kc_disabled_notice)

            # Grey the tab label to match, and carry the explanation there too.
            kc_tab_index = self.tabs.indexOf(self.kcomplex_tab)
            if kc_tab_index != -1:
                self.tabs.setTabToolTip(kc_tab_index, self.KC_DISABLED_REASON)
                self.tabs.tabBar().setTabTextColor(
                    kc_tab_index, QtGui.QColor("#888888"))

        self.update_kc_params_for_method(self.kc_method_combo.currentText())

    def update_kc_params_for_method(self, method_name):
        """Populate KC method-specific parameter widgets."""
        self.clear_layout(self.kc_method_params_layout)
        try:
            detector = ImprovedDetectKComplex(method=method_name)

            method_descriptions = {
                "AASM/Massimini2004":
                    "AASM K-complex criteria applied via the Massimini "
                    "method: ≥75 µV peak-to-peak, 0.25–1.0 s trough "
                    "duration. Recommended default for KC detection.",
                "Massimini2004":
                    "Original Massimini slow-wave thresholds — stricter "
                    "than AASM. Useful if you want to favour high-amplitude "
                    "KCs only.",
            }
            if method_name in method_descriptions:
                desc = QLabel(method_descriptions[method_name])
                desc.setWordWrap(True)
                desc.setStyleSheet(
                    "color: #333; font-style: italic; "
                    "background-color: #f0f4f7; padding: 8px; "
                    "border-radius: 4px;")
                self.kc_method_params_layout.addWidget(desc)
                self.kc_method_params_layout.addSpacing(10)

            info_label = QLabel(f"<b>Parameters for {method_name}:</b>")
            info_label.setAlignment(QtCore.Qt.AlignCenter)
            self.kc_method_params_layout.addWidget(info_label)

            self.kc_param_widgets = {}

            # Filter
            filter_group = QGroupBox("Filter Settings")
            filter_layout = QVBoxLayout()
            order_layout = QHBoxLayout()
            order_layout.addWidget(QLabel("Filter Order:"))
            order_spin = QSpinBox()
            order_spin.setRange(1, 10)
            order_spin.setValue(detector.det_filt.get('order', 2))
            order_layout.addWidget(order_spin)
            filter_layout.addLayout(order_layout)

            freq_range = detector.det_filt.get('freq', (0.1, 4.0))
            freq_layout = QHBoxLayout()
            freq_layout.addWidget(QLabel("Frequency Range (Hz):"))
            freq_layout.addWidget(QLabel("Min:"))
            min_freq_spin = QDoubleSpinBox()
            min_freq_spin.setRange(0.01, 10.0)
            min_freq_spin.setSingleStep(0.1)
            min_freq_spin.setValue(freq_range[0])
            freq_layout.addWidget(min_freq_spin)
            freq_layout.addWidget(QLabel("Max:"))
            max_freq_spin = QDoubleSpinBox()
            max_freq_spin.setRange(0.1, 20.0)
            max_freq_spin.setSingleStep(0.1)
            max_freq_spin.setValue(freq_range[1])
            freq_layout.addWidget(max_freq_spin)
            filter_layout.addLayout(freq_layout)
            filter_group.setLayout(filter_layout)
            self.kc_method_params_layout.addWidget(filter_group)

            self.kc_param_widgets["filter"] = {
                "order": order_spin,
                "min_freq": min_freq_spin,
                "max_freq": max_freq_spin,
            }

            # Trough duration
            trough_group = QGroupBox("Trough Duration (Negative Half-Wave)")
            trough_layout = QHBoxLayout()
            trough_duration = detector.trough_duration
            # Millisecond resolution, as on the slow wave tab.
            trough_layout.addWidget(QLabel("Min (s):"))
            min_trough_spin = QDoubleSpinBox()
            min_trough_spin.setDecimals(3)
            min_trough_spin.setRange(0.01, 5.0)
            min_trough_spin.setSingleStep(0.05)
            min_trough_spin.setValue(trough_duration[0])
            trough_layout.addWidget(min_trough_spin)
            trough_layout.addWidget(QLabel("Max (s):"))
            max_trough_spin = QDoubleSpinBox()
            max_trough_spin.setDecimals(3)
            max_trough_spin.setRange(0.1, 10.0)
            max_trough_spin.setSingleStep(0.1)
            max_trough_spin.setValue(trough_duration[1])
            trough_layout.addWidget(max_trough_spin)
            trough_group.setLayout(trough_layout)
            self.kc_method_params_layout.addWidget(trough_group)

            self.kc_param_widgets["trough_duration"] = {
                "min": min_trough_spin,
                "max": max_trough_spin,
            }

            # Amplitude thresholds
            threshold_group = QGroupBox("Amplitude Thresholds")
            threshold_layout = QVBoxLayout()
            neg_layout = QHBoxLayout()
            neg_layout.addWidget(QLabel("Negative Peak Threshold (μV):"))
            neg_peak_spin = QDoubleSpinBox()
            neg_peak_spin.setRange(-200, 0)
            neg_peak_spin.setValue(detector.max_trough_amp)
            neg_layout.addWidget(neg_peak_spin)
            threshold_layout.addLayout(neg_layout)
            p2p_layout = QHBoxLayout()
            p2p_layout.addWidget(QLabel("Peak-to-Peak Threshold (μV):"))
            p2p_spin = QDoubleSpinBox()
            p2p_spin.setRange(0, 300)
            p2p_spin.setValue(detector.min_ptp)
            p2p_layout.addWidget(p2p_spin)
            threshold_layout.addLayout(p2p_layout)
            threshold_group.setLayout(threshold_layout)
            self.kc_method_params_layout.addWidget(threshold_group)
            self.kc_param_widgets["max_trough_amp"] = neg_peak_spin
            self.kc_param_widgets["min_ptp"] = p2p_spin

            options_group = QGroupBox("Signal Processing Options")
            options_layout = QHBoxLayout()
            invert_check = QCheckBox("Invert Signal")
            invert_check.setChecked(False)
            options_layout.addWidget(invert_check)
            options_group.setLayout(options_layout)
            self.kc_method_params_layout.addWidget(options_group)
            self.kc_param_widgets["invert"] = invert_check

            self.kc_method_params_layout.addStretch(1)
        except Exception as e:
            self.write_log(
                f"Error loading parameters from ImprovedDetectKComplex: {e}")
            import traceback
            traceback.print_exc()
            error_label = QLabel(f"Error loading parameters: {e}")
            error_label.setStyleSheet("color: red;")
            error_label.setWordWrap(True)
            self.kc_method_params_layout.addWidget(error_label)

    def detect_kc_thread(self):
        """Start K-complex detection in a separate thread."""
        # Second gate behind the disabled button: anything that still reaches
        # this slot gets the reason, not a downstream error about parameters or
        # channels that would blame the user for a block the GUI imposed.
        if not self.KC_DETECTION_ENABLED:
            QMessageBox.information(
                self, "K-complex detection unavailable",
                self.KC_DISABLED_REASON)
            self.write_log("K-complex detection is disabled in this release.")
            return

        if not self.dataset:
            QMessageBox.critical(self, "Error", "No dataset loaded. Please load a dataset first.")
            return
        # this recording's database, or no run (spec 4.7 item 1)
        if not self._db_run_gate():
            return

        if not os.path.isfile(self.annot_file_path):
            response = QMessageBox.question(
                self, "Annotation File Missing",
                "No annotation file found. Would you like to generate annotations first?",
                QMessageBox.Yes | QMessageBox.No)
            if response == QMessageBox.Yes:
                self.tabs.setCurrentIndex(1)
                return
            return

        self.kc_method = self.kc_method_combo.currentText()

        if not self.selected_channels:
            QMessageBox.critical(self, "Error", "No channels selected. Please select at least one channel.")
            return
        self._log_non_eeg_selection(self.selected_channels)

        self.kc_selected_stages = [s for s, c in self.kc_stage_checks.items() if c.isChecked()]
        if not self.kc_selected_stages:
            QMessageBox.critical(self, "Error", "No sleep stages selected. Please select at least one stage.")
            return

        try:
            polar = 'opposite' if self.kc_param_widgets.get(
                "invert", QCheckBox()).isChecked() else 'normal'

            filter_widgets = self.kc_param_widgets["filter"]
            frequency = (filter_widgets["min_freq"].value(),
                         filter_widgets["max_freq"].value())
            trough_widgets = self.kc_param_widgets["trough_duration"]
            trough_duration = (trough_widgets["min"].value(),
                               trough_widgets["max"].value())
            neg_peak_thresh = self.kc_param_widgets["max_trough_amp"].value()
            p2p_thresh = self.kc_param_widgets["min_ptp"].value()
            min_isolation = self.kc_min_isolation_spin.value()

            self.write_log(f"Using method: {self.kc_method}")
            self.write_log(f"Frequency range: {frequency} Hz")
            self.write_log(
                f"Trough duration: {trough_duration[0]:.2f}-{trough_duration[1]:.2f} s")
            self.write_log(f"Negative peak threshold: {neg_peak_thresh} μV")
            self.write_log(f"Peak-to-peak threshold: {p2p_thresh} μV")
            self.write_log(f"Min isolation: {min_isolation} s")
            self.write_log(f"Signal polarity: {polar}")
        except Exception as e:
            self.write_log(f"Error processing parameters: {e}")
            import traceback
            traceback.print_exc()
            QMessageBox.critical(self, "Error", f"Error processing parameters: {e}")
            return

        self.kc_detection_params = {
            'method': self.kc_method,
            'chan': self.selected_channels,
            'frequency': frequency,
            'trough_duration': trough_duration,
            'neg_peak_thresh': neg_peak_thresh,
            'p2p_thresh': p2p_thresh,
            'min_isolation': min_isolation,
            'polar': polar,
            # Read once; see the slow wave path for why.
            'reject_types': self.selected_reject_types(),
            'stage': self.kc_selected_stages,
        }

        reject_types = self._exclusion_gate(
            'k_complex', self.kc_detection_params['method'],
            self.kc_detection_params['frequency'])
        if reject_types is None:
            return
        self.kc_detection_params['reject_types'] = reject_types

        annot = self._fresh_annotations()
        if annot is None:
            return
        go, replace = self._scoring_gate(
            'k_complex', self.kc_detection_params['method'],
            self.kc_detection_params['frequency'],
            self.kc_detection_params['stage'],
            self.kc_detection_params['chan'],
            self.kc_detection_params['reject_types'], annotations=annot)
        if not go:
            return
        self._kc_run_annotations = annot
        if replace:
            self.kc_detection_params['replace_channels'] = list(replace)

        self.statusBar().showMessage(
            self._replace_status('k_complex', self.kc_detection_params['method'],
                                 replace) or "Detecting K-complexes...")
        self.progress.setVisible(True)
        self.progress.setRange(0, 0)
        self.detect_kc_btn.setEnabled(False)
        self.write_log("Starting K-complex detection...")
        self._log_excluding(self.kc_detection_params['reject_types'])

        self.kc_thread = threading.Thread(target=self.detect_kc)
        self.kc_thread.daemon = True
        self.kc_thread.start()

    def detect_kc(self):
        """Detect K-complexes (runs in a thread)."""
        try:
            self.ensure_gui_log_handler()
            data = self.dataset
            annot = self._run_annotations('_kc_run_annotations')

            json_dir = os.path.join(self.output_dir, "wonambi", "kc_results")
            if not os.path.exists(json_dir):
                os.makedirs(json_dir)
                self.write_log(f"Created directory: {json_dir}")

            event_processor = ParalKC(dataset=data, annotations=annot,
                                      log_level=logging.INFO, log_file=None)

            params = self.kc_detection_params.copy()

            self.write_log(
                f"Calling detect_kcomplexes with method={params['method']}")
            self.write_log(f"Using {len(params['chan'])} channels")
            self.write_log(f"Sleep stages: {', '.join(params['stage'])}")

            detect_kwargs = dict(params)
            detect_kwargs['cat'] = (1, 1, 1, 0)
            detect_kwargs['json_dir'] = json_dir
            detect_kwargs['save_to_annotations'] = False

            # See the slow wave path for why the database is resolved before
            # detection rather than after it.
            db_path = self.run_db_path()
            subject = self.resolve_subject()
            detect_kwargs['db_path'] = db_path
            detect_kwargs['subject'] = subject
            self.write_log(
                f"K-complex rows will be keyed under subject '{subject}'")

            runs_before = self.db_run_ids(db_path, 'k_complex', params['method'])

            kcomplexes = event_processor.detect_kcomplexes(**detect_kwargs)
            self.log_review_carryover(event_processor,
                                      params.get('replace_channels'))
            kc_count = self.log_event_count("K-complex", kcomplexes)

            # UNESCAPED method throughout: the shipped default is
            # 'AASM/Massimini2004' and that is exactly what is stored.
            runs_after = self.db_run_ids(db_path, 'k_complex', params['method'])
            new_runs = (None if runs_before is None or runs_after is None
                        else runs_after - runs_before)
            if not new_runs:
                self.write_log(
                    "Could not identify this run's own database run id, so the "
                    "counts below cover every run stored for this method, band "
                    "and stage set - not only this one.")
            kc_rows, kc_channels = self.count_db_events(
                db_path, 'k_complex', params['method'], params['frequency'],
                params['stage'], run_ids=new_runs)

            kc_coverage = self.verify_db_channels(
                "K-complex", db_path, 'k_complex', params['method'],
                params['chan'], params['frequency'], params['stage'])

            self.report_db_density(
                "K-complex", db_path, 'k_complex', params['method'],
                params['frequency'], params['stage'], subject,
                params['reject_types'])

            self.remember_run_scope(
                "K-complex", db_path=db_path, event_type='k_complex',
                method=params['method'], frequency=params['frequency'],
                stage=list(params['stage']), subject=subject,
                reject_types=list(params['reject_types']),
                out_dir=json_dir)

            self.log_run_outcome("K-complex", db_path, kc_count, kc_rows,
                                 kc_channels, kc_coverage)

            try:
                parameters_summary = {
                    'method': params['method'],
                    'frequency_range': params['frequency'],
                    'channels': params['chan'],
                    'stages': params['stage'],
                    'polar': params['polar'],
                    'reject_types': list(params['reject_types']),
                    'trough_duration': params.get('trough_duration'),
                    'min_isolation': params.get('min_isolation'),
                }
                # The database is where the results are; detection writes no CSV.
                results_summary = {
                    'total_kcomplexes_detected': len(kcomplexes) if 'kcomplexes' in locals() else 0,
                    'channels_requested': len(params['chan']),
                    'channels_in_database': kc_channels,
                    'events_written_to_database': kc_rows,
                    'database_file': db_path,
                    'subject': subject,
                    'channels_missing_from_database': (
                        (kc_coverage or {}).get('missing') or []),
                }
                event_processor.save_detection_summary(
                    output_dir=json_dir, method=params['method'],
                    parameters=parameters_summary,
                    results_summary=results_summary)
            except Exception as e:
                self.write_log(f"Note: Could not save detection summary: {e}")

            QtCore.QMetaObject.invokeMethod(
                self, "finish_kc_detection",
                QtCore.Qt.QueuedConnection)
        except Exception as e:
            if not self._exclusion_backstop(
                    e, 'k_complex', self.kc_detection_params.get('method')):
                self.write_log(f"Error detecting K-complexes: {e}")
                import traceback
                traceback.print_exc()
                QtCore.QMetaObject.invokeMethod(
                    self, "show_error", QtCore.Qt.QueuedConnection,
                    QtCore.Q_ARG(str, f"Failed to detect K-complexes: {e}"))
            if self.KC_DETECTION_ENABLED:
                QtCore.QMetaObject.invokeMethod(
                    self.detect_kc_btn, "setEnabled",
                    QtCore.Qt.QueuedConnection,
                    QtCore.Q_ARG(bool, True))
            QtCore.QMetaObject.invokeMethod(
                self.progress, "setVisible",
                QtCore.Qt.QueuedConnection,
                QtCore.Q_ARG(bool, False))

    @QtCore.pyqtSlot()
    def finish_kc_detection(self):
        """Finish K-complex detection."""
        # Do not resurrect the run button while detection is gated off.
        if self.KC_DETECTION_ENABLED:
            self.detect_kc_btn.setEnabled(True)
        # `view_kc_results_btn` is NOT enabled here: nothing writes
        # wonambi/kc_results/*.csv any more, so a run produces nothing for it
        # to show. Export CSV and the review GUI read the database instead.
        self.progress.setVisible(False)
        self.statusBar().showMessage("K-complex detection completed")
        self.show_run_finished_dialog("K-complex")
        self.populate_detection_methods()

    def view_kc_results(self):
        """View K-complex detection results."""
        json_dir = os.path.join(self.output_dir, "wonambi", "kc_results")
        if not os.path.isdir(json_dir):
            QMessageBox.critical(
                self, "Error", "K-complex results directory doesn't exist.")
            return

        csv_files = [f for f in os.listdir(json_dir) if f.endswith('.csv')]
        if not csv_files:
            QMessageBox.information(self, "No CSV files", self._no_csv_message())
            return

        viewer = QtWidgets.QDialog(self)
        viewer.setWindowTitle("K-Complex Detection Results")
        viewer.resize(800, 600)
        layout = QVBoxLayout(viewer)

        file_layout = QHBoxLayout()
        file_layout.addWidget(QLabel("Select Result File:"))
        file_combo = QComboBox()
        file_combo.addItems(csv_files)
        file_layout.addWidget(file_combo, 1)
        layout.addLayout(file_layout)

        text_area = QTextEdit()
        text_area.setReadOnly(True)
        layout.addWidget(text_area)

        def load_file():
            selected = file_combo.currentText()
            if selected:
                try:
                    with open(os.path.join(json_dir, selected), 'r') as f:
                        text_area.setText(f.read())
                except Exception as e:
                    QMessageBox.critical(viewer, "Error", f"Failed to load: {e}")

        load_btn = QPushButton("Load")
        load_btn.clicked.connect(load_file)
        file_layout.addWidget(load_btn)

        close_btn = QPushButton("Close")
        close_btn.clicked.connect(viewer.close)
        layout.addWidget(close_btn, alignment=QtCore.Qt.AlignRight)

        file_combo.setCurrentIndex(0)
        load_file()
        viewer.exec_()

    def add_kc_channels(self):
        selected_items = self.kc_available_list.selectedItems()
        if not selected_items:
            return
        for ch in [item.text() for item in selected_items]:
            if ch not in self.selected_channels:
                self.selected_channels.append(ch)
        self.update_channel_lists()

    def remove_kc_channels(self):
        selected_items = self.kc_selected_list.selectedItems()
        if not selected_items:
            return
        selected = [item.text() for item in selected_items]
        self.selected_channels = [c for c in self.selected_channels if c not in selected]
        self.update_channel_lists()

    def add_all_kc_channels(self):
        self._add_all_listed()

    def remove_all_kc_channels(self):
        self.selected_channels = []
        self.update_channel_lists()

    def setup_spindle_tab(self):
        # Main layout
        layout = QVBoxLayout(self.spindle_tab)
        
        # Top section split into two columns
        top_splitter = QSplitter(QtCore.Qt.Horizontal)
        
        # Left column - parameters
        params_widget = QWidget()
        params_layout = QVBoxLayout(params_widget)
        
        # Parameters group
        params_group = QGroupBox("Spindle Detection Parameters")
        self.spindle_params_form = QVBoxLayout()
        
        # Method selection
        method_layout = QHBoxLayout()
        method_layout.addWidget(QLabel("Detection Method:"))
        self.method_combo = QComboBox()
        self.method_combo.addItems(["Moelle2011", "Ferrarelli2007", "Lacourse2018","Ray2015","Martin2013","Wamsley2012","Nir2011","CIRUS"])
        method_layout.addWidget(self.method_combo)
        self.method_combo.currentTextChanged.connect(self.update_spindle_params_for_method)
        self.spindle_params_form.addLayout(method_layout)

        self.spindle_params_container = QGroupBox("Method-Specific Parameters")
        self.spindle_params_layout = QVBoxLayout(self.spindle_params_container)
        # Add it to the form layout right after the method selection
        self.spindle_params_form.addWidget(self.spindle_params_container)
        
        # Frequency range
        freq_layout = QHBoxLayout()
        freq_layout.addWidget(QLabel("Frequency Range (Hz):"))
        freq_layout.addWidget(QLabel("Min:"))
        self.min_freq_spin = QDoubleSpinBox()
        self.min_freq_spin.setRange(5, 20)
        self.min_freq_spin.setSingleStep(0.5)
        self.min_freq_spin.setValue(9.0)
        freq_layout.addWidget(self.min_freq_spin)
        
        freq_layout.addWidget(QLabel("Max:"))
        self.max_freq_spin = QDoubleSpinBox()
        self.max_freq_spin.setRange(5, 20)
        self.max_freq_spin.setSingleStep(0.5)
        self.max_freq_spin.setValue(12.0)
        freq_layout.addWidget(self.max_freq_spin)
        self.spindle_params_form.addLayout(freq_layout)
        
        # Duration range
        dur_layout = QHBoxLayout()
        dur_layout.addWidget(QLabel("Duration Range (s):"))
        dur_layout.addWidget(QLabel("Min:"))
        self.min_dur_spin = QDoubleSpinBox()
        self.min_dur_spin.setRange(0.1, 5)
        self.min_dur_spin.setSingleStep(0.1)
        self.min_dur_spin.setValue(SPINDLE_FALLBACK_DURATION[0])
        dur_layout.addWidget(self.min_dur_spin)

        dur_layout.addWidget(QLabel("Max:"))
        self.max_dur_spin = QDoubleSpinBox()
        self.max_dur_spin.setRange(0.5, 10)
        self.max_dur_spin.setSingleStep(0.1)
        self.max_dur_spin.setValue(SPINDLE_FALLBACK_DURATION[1])
        dur_layout.addWidget(self.max_dur_spin)
        self.spindle_params_form.addLayout(dur_layout)
        
        # Excluded event types: read-only echo of the Setup tab's one group.
        self.spindle_params_form.addLayout(
            self.build_reject_echo_row('spindle_reject_echo'))

       # Signal Processing Options
        options_group = QGroupBox("Signal Processing Options")
        options_layout = QHBoxLayout()
        
        self.invert_signal_check = QCheckBox("Invert Signal")
        self.invert_signal_check.setChecked(False)  # Default is normal polarity
        options_layout.addWidget(self.invert_signal_check)
        
        options_group.setLayout(options_layout)
        self.spindle_params_form.addWidget(options_group)

        params_group.setLayout(self.spindle_params_form)
        params_layout.addWidget(params_group)
                
        # Stage selection group
        stages_group = QGroupBox("Sleep Stage Selection")
        stages_layout = QHBoxLayout()
        
        self.stage_checks = {}
        stages = ["NREM1", "NREM2", "NREM3", "REM", "Wake"]
        default_selected = ["NREM2", "NREM3"]
        
        for stage in stages:
            check = QCheckBox(stage)
            check.setChecked(stage in default_selected)
            stages_layout.addWidget(check)
            self.stage_checks[stage] = check
        
        stages_group.setLayout(stages_layout)
        params_layout.addWidget(stages_group)
        
        params_layout.addStretch(1)
        top_splitter.addWidget(params_widget)
        

        
        # Right column - channel selection
        channels_widget = QWidget()
        channels_layout = QVBoxLayout(channels_widget)
        
        channels_group = QGroupBox("Channel Selection")
        channels_content = QHBoxLayout()
        
        # Available channels
        avail_layout = QVBoxLayout()
        avail_layout.addWidget(QLabel("Available Channels:"))
        avail_layout.addWidget(self._make_non_eeg_check('spindle'))
        self.available_list = QListWidget()
        self.available_list.setSelectionMode(QAbstractItemView.ExtendedSelection)
        avail_layout.addWidget(self.available_list)
        channels_content.addLayout(avail_layout)
        
       
        # Buttons
        btn_layout = QVBoxLayout()
        btn_layout.addStretch(1)
        
        self.add_btn = QPushButton("Add >")
        self.add_btn.clicked.connect(self.add_channels)
        btn_layout.addWidget(self.add_btn)
        
        self.remove_btn = QPushButton("< Remove")
        self.remove_btn.clicked.connect(self.remove_channels)
        btn_layout.addWidget(self.remove_btn)
        
        self.add_all_btn = QPushButton("Add All >>")
        self.add_all_btn.clicked.connect(self.add_all_channels)
        btn_layout.addWidget(self.add_all_btn)
        
        self.remove_all_btn = QPushButton("<< Remove All")
        self.remove_all_btn.clicked.connect(self.remove_all_channels)
        btn_layout.addWidget(self.remove_all_btn)
        
        btn_layout.addStretch(1)
        channels_content.addLayout(btn_layout)
        
        # Selected channels
        sel_layout = QVBoxLayout()
        sel_layout.addWidget(QLabel("Selected Channels:"))
        self.selected_list = QListWidget()
        self.selected_list.setSelectionMode(QAbstractItemView.ExtendedSelection)
        sel_layout.addWidget(self.selected_list)
        channels_content.addLayout(sel_layout)
        
        channels_group.setLayout(channels_content)
        channels_layout.addWidget(channels_group)
        
        top_splitter.addWidget(channels_widget)
        
        # Add the splitter to the main layout
        layout.addWidget(top_splitter)
        
        # Bottom section - action buttons
        action_layout = QHBoxLayout()
        
        self.detect_btn = QPushButton("Detect Spindles")
        self.detect_btn.clicked.connect(self.detect_spindles_thread)
        self.detect_btn.setStyleSheet("font-weight: bold;")
        action_layout.addWidget(self.detect_btn)
        
        self.view_results_btn = QPushButton("View Results")
        self.view_results_btn.clicked.connect(self.view_spindle_results)
        self.view_results_btn.setEnabled(False)
        action_layout.addWidget(self.view_results_btn)

        # See the slow wave tab: the flat file is produced on demand from the
        # database, not as a side effect of detection.
        self.export_spindle_csv_btn = QPushButton("Export CSV")
        self.export_spindle_csv_btn.setToolTip(
            "Write the stored spindle events and their density out as CSV "
            "files, from the database. Detection itself writes no CSV.")
        self.export_spindle_csv_btn.clicked.connect(self.export_spindle_csv)
        action_layout.addWidget(self.export_spindle_csv_btn)

        layout.addLayout(action_layout)
        
        #Initialize method-specific parameters for the default method
        self.update_spindle_params_for_method(self.method_combo.currentText())
       

    def _apply_method_duration_defaults(self, detector):
        """Show the selected spindle method's own duration window.

        Sets the spindle tab's shared min/max duration spinboxes from
        ``detector.duration``. A bound the method leaves unset (Ray2015 has no
        upper limit) falls back to :data:`SPINDLE_FALLBACK_DURATION` rather
        than to the previously selected method's value, so the tab is
        deterministic. ``setValue`` clamps silently, which would quietly
        discard a default that sits outside the spinbox range, so the range is
        widened first when needed.

        Parameters
        ----------
        detector : ImprovedDetectSpindle
            Detector built with the currently selected method.
        """
        # update_spindle_params_for_method can fire from the combo box before
        # the duration widgets exist; nothing to prefill in that case.
        if not hasattr(self, 'min_dur_spin') or not hasattr(self, 'max_dur_spin'):
            return

        duration = getattr(detector, 'duration', None)
        if not isinstance(duration, (tuple, list)) or len(duration) != 2:
            duration = SPINDLE_FALLBACK_DURATION

        for spin, value, fallback in (
                (self.min_dur_spin, duration[0], SPINDLE_FALLBACK_DURATION[0]),
                (self.max_dur_spin, duration[1], SPINDLE_FALLBACK_DURATION[1])):
            value = float(fallback if value is None else value)
            if value < spin.minimum():
                spin.setMinimum(value)
            if value > spin.maximum():
                spin.setMaximum(value)
            spin.setValue(value)

    # update spindle parameters based on selected method
    def update_spindle_params_for_method(self, method_name):
        """Update spindle detection parameters based on selected method"""
        # Clear previous parameter widgets. The registry is emptied here, not
        # after the detector is built: if construction raises, the old method's
        # widgets would otherwise stay registered and leak that method's
        # parameters (e.g. Lacourse's abs_pow_thresh) into the next run.
        self.clear_layout(self.spindle_params_layout)
        self.spindle_param_widgets = {}

        # Import the detector class to access parameters
        try:
            from turtlewave_hdEEG.extensions import ImprovedDetectSpindle
            
            # Create a temporary detector with the selected method to access its parameters
            detector = ImprovedDetectSpindle(method=method_name)

            # The duration spinboxes live outside this method-specific panel
            # (they are built once with the rest of the tab), so unlike every
            # threshold widget below they used to keep a hardcoded 0.5-3 s no
            # matter which method was selected. That silently overrode each
            # method's published duration window -- Lacourse2018 is 0.3-2.5 s,
            # Ferrarelli2007 and Wamsley2012 0.3-3 s, Nir2011 0.5-2 s -- and a
            # GUI run always passes the spinbox values through to the detector.
            # Prefill them from the detector instance instead, the same way the
            # threshold widgets do.
            self._apply_method_duration_defaults(detector)

            # Display info about the method
            method_descriptions = {
                "Moelle2011": "Detects spindles using bandpass filtering (12-15 Hz) with RMS and thresholding.",
                "Ferrarelli2007": "Uses a bandpass filter (11-15 Hz) followed by amplitude threshold detection.",
                "Nir2011": "Employs a bandpass filter with Hilbert transform and multiple thresholds.",
                "Wamsley2012": "Uses wavelet transform for spindle detection in the 12-15 Hz range.",
                "Martin2013": "Applies a remez filter with moving RMS and percentile thresholding.",
                "Ray2015": "Uses complex demodulation for precise spindle frequency targeting.",
                "Lacourse2018": "Multi-metric approach combining absolute power, relative power, covariance and correlation.",
                "CIRUS": "Hilbert-envelope thresholding ported from the qEEG_PSG Java tool. Threshold = median + alpha * std of the envelope. Validated in D'Rozario 2022 / Lam 2021. Designed for C3-M2 in N2/N3."
            }
            
            # Add description label
            if method_name in method_descriptions:
                desc_label = QLabel(method_descriptions[method_name])
                desc_label.setWordWrap(True)
                desc_label.setStyleSheet("color: #333; font-style: italic; background-color: #f0f4f7; padding: 8px; border-radius: 4px;")
                self.spindle_params_layout.addWidget(desc_label)
                self.spindle_params_layout.addSpacing(10)
                
                # Log the change
                self.write_log(f"Selected spindle detection method: {method_name}")

            # Create header
            info_label = QLabel("<b>Detection Parameters:</b>")
            info_label.setAlignment(QtCore.Qt.AlignCenter)
            self.spindle_params_layout.addWidget(info_label)
            
            # Create different parameter groups based on method
            if method_name == "Moelle2011":
                # Detection threshold
                thresh_group = QGroupBox("Detection Threshold")
                thresh_layout = QHBoxLayout()
                thresh_layout.addWidget(QLabel("Threshold (σ):"))
                thresh_spin = QDoubleSpinBox()
                thresh_spin.setRange(0.5, 10.0)
                thresh_spin.setSingleStep(0.1)
                thresh_spin.setValue(detector.det_thresh)
                thresh_layout.addWidget(thresh_spin)
                thresh_group.setLayout(thresh_layout)
                self.spindle_params_layout.addWidget(thresh_group)
                self.spindle_param_widgets["det_thresh"] = thresh_spin
                
                # RMS parameters
                rms_group = QGroupBox("RMS Parameters")
                rms_layout = QHBoxLayout()
                rms_layout.addWidget(QLabel("Window Duration (s):"))
                rms_spin = QDoubleSpinBox()
                rms_spin.setRange(0.05, 1.0)
                rms_spin.setSingleStep(0.05)
                rms_spin.setValue(detector.moving_rms['dur'])
                rms_layout.addWidget(rms_spin)
                rms_group.setLayout(rms_layout)
                self.spindle_params_layout.addWidget(rms_group)
                self.spindle_param_widgets["rms_dur"] = rms_spin
                
            elif method_name == "Ferrarelli2007":
                # Detection threshold
                thresh_group = QGroupBox("Thresholds")
                thresh_layout = QVBoxLayout()
                
                det_layout = QHBoxLayout()
                det_layout.addWidget(QLabel("Detection Threshold:"))
                det_thresh_spin = QDoubleSpinBox()
                det_thresh_spin.setRange(1.0, 20.0)
                det_thresh_spin.setSingleStep(0.5)
                det_thresh_spin.setValue(detector.det_thresh)
                det_layout.addWidget(det_thresh_spin)
                thresh_layout.addLayout(det_layout)
                
                sel_layout = QHBoxLayout()
                sel_layout.addWidget(QLabel("Selection Threshold:"))
                sel_thresh_spin = QDoubleSpinBox()
                sel_thresh_spin.setRange(0.5, 10.0)
                sel_thresh_spin.setSingleStep(0.1)
                sel_thresh_spin.setValue(detector.sel_thresh)
                sel_layout.addWidget(sel_thresh_spin)
                thresh_layout.addLayout(sel_layout)
                
                thresh_group.setLayout(thresh_layout)
                self.spindle_params_layout.addWidget(thresh_group)
                self.spindle_param_widgets["det_thresh"] = det_thresh_spin
                self.spindle_param_widgets["sel_thresh"] = sel_thresh_spin
                
            elif method_name == "Nir2011":
                # Detection threshold
                thresh_group = QGroupBox("Thresholds")
                thresh_layout = QVBoxLayout()
                
                det_layout = QHBoxLayout()
                det_layout.addWidget(QLabel("Detection Threshold (σ):"))
                det_thresh_spin = QDoubleSpinBox()
                det_thresh_spin.setRange(1.0, 10.0)
                det_thresh_spin.setSingleStep(0.1)
                det_thresh_spin.setValue(detector.det_thresh)
                det_layout.addWidget(det_thresh_spin)
                thresh_layout.addLayout(det_layout)
                
                sel_layout = QHBoxLayout()
                sel_layout.addWidget(QLabel("Selection Threshold (σ):"))
                sel_thresh_spin = QDoubleSpinBox()
                sel_thresh_spin.setRange(0.5, 5.0)
                sel_thresh_spin.setSingleStep(0.1)
                sel_thresh_spin.setValue(detector.sel_thresh)
                sel_layout.addWidget(sel_thresh_spin)
                thresh_layout.addLayout(sel_layout)
                
                thresh_group.setLayout(thresh_layout)
                self.spindle_params_layout.addWidget(thresh_group)
                self.spindle_param_widgets["det_thresh"] = det_thresh_spin
                self.spindle_param_widgets["sel_thresh"] = sel_thresh_spin
                
                # Tolerance 
                tol_group = QGroupBox("Signal Processing")
                tol_layout = QHBoxLayout()
                tol_layout.addWidget(QLabel("Tolerance (s):"))
                tol_spin = QDoubleSpinBox()
                tol_spin.setRange(0.0, 5.0)
                tol_spin.setSingleStep(0.1)
                tol_spin.setValue(detector.tolerance)
                tol_layout.addWidget(tol_spin)
                tol_group.setLayout(tol_layout)
                self.spindle_params_layout.addWidget(tol_group)
                self.spindle_param_widgets["tolerance"] = tol_spin
                
            elif method_name == "Wamsley2012":
                # Detection threshold
                thresh_group = QGroupBox("Detection Threshold")
                thresh_layout = QHBoxLayout()
                thresh_layout.addWidget(QLabel("Threshold:"))
                thresh_spin = QDoubleSpinBox()
                thresh_spin.setRange(1.0, 10.0)
                thresh_spin.setSingleStep(0.1)
                thresh_spin.setValue(detector.det_thresh)
                thresh_layout.addWidget(thresh_spin)
                thresh_group.setLayout(thresh_layout)
                self.spindle_params_layout.addWidget(thresh_group)
                self.spindle_param_widgets["det_thresh"] = thresh_spin
                
                # Wavelet parameters
                wav_group = QGroupBox("Wavelet Parameters")
                wav_layout = QVBoxLayout()
                
                sd_layout = QHBoxLayout()
                sd_layout.addWidget(QLabel("Standard Deviation:"))
                sd_spin = QDoubleSpinBox()
                sd_spin.setRange(0.1, 5.0)
                sd_spin.setSingleStep(0.1)
                sd_spin.setValue(detector.det_wavelet['sd'])
                sd_layout.addWidget(sd_spin)
                wav_layout.addLayout(sd_layout)
                
                dur_layout = QHBoxLayout()
                dur_layout.addWidget(QLabel("Duration (s):"))
                dur_spin = QDoubleSpinBox()
                dur_spin.setRange(0.1, 5.0)
                dur_spin.setSingleStep(0.1)
                dur_spin.setValue(detector.det_wavelet['dur'])
                dur_layout.addWidget(dur_spin)
                wav_layout.addLayout(dur_layout)
                
                wav_group.setLayout(wav_layout)
                self.spindle_params_layout.addWidget(wav_group)
                self.spindle_param_widgets["wavelet_sd"] = sd_spin
                self.spindle_param_widgets["wavelet_dur"] = dur_spin
                
            elif method_name == "Martin2013":
                # Percentile threshold
                thresh_group = QGroupBox("Detection Threshold")
                thresh_layout = QHBoxLayout()
                thresh_layout.addWidget(QLabel("Percentile:"))
                thresh_spin = QSpinBox()
                thresh_spin.setRange(50, 99)
                thresh_spin.setValue(detector.det_thresh)
                thresh_layout.addWidget(thresh_spin)
                thresh_group.setLayout(thresh_layout)
                self.spindle_params_layout.addWidget(thresh_group)
                self.spindle_param_widgets["det_thresh"] = thresh_spin
                
                # RMS parameters
                rms_group = QGroupBox("RMS Parameters")
                rms_layout = QHBoxLayout()
                rms_layout.addWidget(QLabel("Window Duration (s):"))
                rms_spin = QDoubleSpinBox()
                rms_spin.setRange(0.05, 1.0)
                rms_spin.setSingleStep(0.05)
                rms_spin.setValue(detector.moving_rms['dur'])
                rms_layout.addWidget(rms_spin)
                rms_group.setLayout(rms_layout)
                self.spindle_params_layout.addWidget(rms_group)
                self.spindle_param_widgets["rms_dur"] = rms_spin
                
            elif method_name == "Ray2015":
                # Z-score threshold
                thresh_group = QGroupBox("Thresholds")
                thresh_layout = QVBoxLayout()
                
                det_layout = QHBoxLayout()
                det_layout.addWidget(QLabel("Detection Threshold (Z):"))
                det_thresh_spin = QDoubleSpinBox()
                det_thresh_spin.setRange(0.5, 5.0)
                det_thresh_spin.setSingleStep(0.01)
                det_thresh_spin.setValue(detector.det_thresh)
                det_layout.addWidget(det_thresh_spin)
                thresh_layout.addLayout(det_layout)
                
                sel_layout = QHBoxLayout()
                sel_layout.addWidget(QLabel("Selection Threshold:"))
                sel_thresh_spin = QDoubleSpinBox()
                sel_thresh_spin.setRange(0.01, 1.0)
                sel_thresh_spin.setSingleStep(0.01)
                sel_thresh_spin.setValue(detector.sel_thresh)
                sel_layout.addWidget(sel_thresh_spin)
                thresh_layout.addLayout(sel_layout)
                
                thresh_group.setLayout(thresh_layout)
                self.spindle_params_layout.addWidget(thresh_group)
                self.spindle_param_widgets["det_thresh"] = det_thresh_spin
                self.spindle_param_widgets["sel_thresh"] = sel_thresh_spin
                
                # Z-score window
                zscore_group = QGroupBox("Z-Score Window")
                zscore_layout = QHBoxLayout()
                zscore_layout.addWidget(QLabel("Window Duration (s):"))
                zscore_spin = QDoubleSpinBox()
                zscore_spin.setRange(10.0, 120.0)
                zscore_spin.setSingleStep(10.0)
                zscore_spin.setValue(detector.zscore['dur'])
                zscore_layout.addWidget(zscore_spin)
                zscore_group.setLayout(zscore_layout)
                self.spindle_params_layout.addWidget(zscore_group)
                self.spindle_param_widgets["zscore_dur"] = zscore_spin
                
            elif method_name == "Lacourse2018":
                # Multi-threshold approach
                thresh_group = QGroupBox("Detection Thresholds")
                thresh_layout = QVBoxLayout()
                
                abs_tip = (
                    "Absolute sigma power floor, log10(uV^2). "
                    "Default 1.25 (published A7). "
                    "Negative values switch to an adaptive threshold: "
                    "mean + |value| x SD of the power signal. "
                    "Adaptive mode is not part of the published A7 "
                    "configuration; validate the value against scored data "
                    "before using it in a study.")
                abs_layout = QHBoxLayout()
                abs_label = QLabel("Absolute Power:")
                abs_label.setToolTip(abs_tip)
                abs_layout.addWidget(abs_label)
                abs_thresh_spin = QDoubleSpinBox()
                # Negatives are meaningful here, not an input error: wonambi
                # reads a negative abs_pow_thresh as "use mean + |value| * SD
                # of the absolute-power signal" instead of a fixed floor, which
                # is the only way low-amplitude recordings yield detections.
                abs_thresh_spin.setRange(-5.0, 5.0)
                abs_thresh_spin.setSingleStep(0.05)
                abs_thresh_spin.setValue(detector.abs_pow_thresh)
                abs_thresh_spin.setToolTip(abs_tip)
                abs_layout.addWidget(abs_thresh_spin)
                thresh_layout.addLayout(abs_layout)
                
                rel_layout = QHBoxLayout()
                rel_layout.addWidget(QLabel("Relative Power:"))
                rel_thresh_spin = QDoubleSpinBox()
                rel_thresh_spin.setRange(0.5, 5.0)
                rel_thresh_spin.setSingleStep(0.05)
                rel_thresh_spin.setValue(detector.rel_pow_thresh)
                rel_layout.addWidget(rel_thresh_spin)
                thresh_layout.addLayout(rel_layout)
                
                covar_layout = QHBoxLayout()
                covar_layout.addWidget(QLabel("Covariance:"))
                covar_thresh_spin = QDoubleSpinBox()
                covar_thresh_spin.setRange(0.5, 5.0)
                covar_thresh_spin.setSingleStep(0.05)
                covar_thresh_spin.setValue(detector.covar_thresh)
                covar_layout.addWidget(covar_thresh_spin)
                thresh_layout.addLayout(covar_layout)
                
                corr_layout = QHBoxLayout()
                corr_layout.addWidget(QLabel("Correlation:"))
                corr_thresh_spin = QDoubleSpinBox()
                corr_thresh_spin.setRange(0.1, 1.0)
                corr_thresh_spin.setSingleStep(0.01)
                corr_thresh_spin.setValue(detector.corr_thresh)
                corr_layout.addWidget(corr_thresh_spin)
                thresh_layout.addLayout(corr_layout)
                
                thresh_group.setLayout(thresh_layout)
                self.spindle_params_layout.addWidget(thresh_group)
                self.spindle_param_widgets["abs_thresh"] = abs_thresh_spin
                self.spindle_param_widgets["rel_thresh"] = rel_thresh_spin
                self.spindle_param_widgets["covar_thresh"] = covar_thresh_spin
                self.spindle_param_widgets["corr_thresh"] = corr_thresh_spin
                
                # Window settings
                window_group = QGroupBox("Window Settings")
                window_layout = QHBoxLayout()
                window_layout.addWidget(QLabel("Window Duration (s):"))
                window_spin = QDoubleSpinBox()
                window_spin.setRange(0.1, 1.0)
                window_spin.setSingleStep(0.05)
                window_spin.setValue(detector.windowing['dur'])
                window_layout.addWidget(window_spin)
                window_group.setLayout(window_layout)
                self.spindle_params_layout.addWidget(window_group)
                self.spindle_param_widgets["window_dur"] = window_spin

            elif method_name == "CIRUS":
                thresh_group = QGroupBox("CIRUS Thresholds")
                thresh_layout = QVBoxLayout()

                # Alpha (det_thresh) — multiplier on envelope std
                alpha_layout = QHBoxLayout()
                alpha_layout.addWidget(QLabel("Alpha (threshold sensitivity):"))
                alpha_spin = QDoubleSpinBox()
                alpha_spin.setRange(0.1, 5.0)
                alpha_spin.setSingleStep(0.1)
                alpha_spin.setValue(detector.det_thresh)
                alpha_spin.setToolTip(
                    "threshold = median + alpha * std of the Hilbert envelope. "
                    "Default 1.0 from D'Rozario 2022 / Lam 2021. "
                    "Use 1.4 for OSA cohorts (better F1 per CIRUS validation).")
                alpha_layout.addWidget(alpha_spin)
                thresh_layout.addLayout(alpha_layout)

                # Background ratio (sel_thresh)
                bg_layout = QHBoxLayout()
                bg_layout.addWidget(QLabel("Background ratio:"))
                bg_spin = QDoubleSpinBox()
                bg_spin.setRange(0.0, 1.0)
                bg_spin.setSingleStep(0.05)
                bg_spin.setValue(detector.sel_thresh)
                bg_spin.setToolTip(
                    "Reject candidate if surrounding-window mean is not below "
                    "this * spindle mean. Set to 0 to disable.")
                bg_layout.addWidget(bg_spin)
                thresh_layout.addLayout(bg_layout)

                thresh_group.setLayout(thresh_layout)
                self.spindle_params_layout.addWidget(thresh_group)
                self.spindle_param_widgets["det_thresh"] = alpha_spin
                self.spindle_param_widgets["sel_thresh"] = bg_spin

                # Filter pipeline mode
                filter_group = QGroupBox("Filter Pipeline")
                filter_layout = QHBoxLayout()
                filter_layout.addWidget(QLabel("Mode:"))
                filter_combo = QComboBox()
                filter_combo.addItems(["java", "wonambi"])
                filter_combo.setCurrentText(detector.filter_mode)
                filter_combo.setToolTip(
                    "'java' reproduces the original CIRUS implementation "
                    "(scipy firwin Hamming + fftconvolve + Hilbert). "
                    "'wonambi' uses Wonambi's remez+filtfilt pipeline.")
                filter_layout.addWidget(filter_combo)
                filter_group.setLayout(filter_layout)
                self.spindle_params_layout.addWidget(filter_group)
                self.spindle_param_widgets["filter_mode"] = filter_combo

            else:
                # If method not recognized
                error_label = QLabel(f"Error: Parameters for method '{method_name}' not available.")
                error_label.setStyleSheet("color: red;")
                self.spindle_params_layout.addWidget(error_label)
            
            # Add a spacer at the end
            self.spindle_params_layout.addStretch(1)
            
        except Exception as e:
            # If we can't import or access the detector
            self.write_log(f"Error loading parameters from ImprovedDetectSpindle: {str(e)}")
            import traceback
            traceback.print_exc()
            
            error_label = QLabel(f"Error loading parameters: {str(e)}")
            error_label.setStyleSheet("color: red;")
            error_label.setWordWrap(True)
            self.spindle_params_layout.addWidget(error_label)
        
        # Log the change
        self.write_log(f"Updated parameters for {method_name} spindle detection method")






    def setup_pac_tab(self):
        """Setup the Phase-Amplitude Coupling (PAC) analysis tab"""
        # Main layout
        layout = QVBoxLayout(self.pac_tab)
        
        # Top section split into two columns
        top_splitter = QSplitter(QtCore.Qt.Horizontal)
        
        # Left column - parameters
        params_widget = QWidget()
        params_layout = QVBoxLayout(params_widget)
        
        # Method selection group
        method_group = QGroupBox("PAC Analysis Method")
        method_layout = QVBoxLayout()
        
        # PAC method selection
        method_select_layout = QHBoxLayout()
        method_select_layout.addWidget(QLabel("PAC Type:"))
        self.pac_method_combo = QComboBox()
        self.pac_method_combo.addItems(["SW-Spindle", "Theta-Gamma"])

        # Theta-Gamma coupling is not implemented yet. Keep the entry visible so
        # the roadmap stays legible, but grey it out: clearing Qt.ItemIsEnabled on
        # the combo's model item makes it unselectable by both mouse and keyboard,
        # so update_pac_params() can never be called with "Theta-Gamma".
        theta_gamma_index = self.pac_method_combo.findText("Theta-Gamma")
        theta_gamma_item = self.pac_method_combo.model().item(theta_gamma_index)
        theta_gamma_item.setFlags(theta_gamma_item.flags() & ~QtCore.Qt.ItemIsEnabled)
        self.pac_method_combo.setItemData(
            theta_gamma_index,
            "Theta-Gamma coupling is not implemented yet; only SW-Spindle "
            "coupling can be run in this version.",
            QtCore.Qt.ToolTipRole)
        # Make sure the enabled entry is the one selected on startup.
        self.pac_method_combo.setCurrentIndex(
            self.pac_method_combo.findText("SW-Spindle"))

        method_select_layout.addWidget(self.pac_method_combo)
        method_layout.addLayout(method_select_layout)

        # Connect method change to update parameters
        self.pac_method_combo.currentTextChanged.connect(self.update_pac_params)
        
        method_group.setLayout(method_layout)
        params_layout.addWidget(method_group)
        
        # Event selection group
        event_group = QGroupBox("Event Selection")
        event_layout = QVBoxLayout()
        
        
        
        # SW method selection (for SW-Spindle coupling)
        sw_method_layout = QHBoxLayout()
        sw_method_layout.addWidget(QLabel("Slow Wave Method:"))
        self.sw_method_pac_combo = QComboBox()
        # Will be populated from database with method, freq range, and stage
        sw_method_layout.addWidget(self.sw_method_pac_combo)
        event_layout.addLayout(sw_method_layout)
        # Delta waves are not slow oscillations: a DeltaZC scope is a phase
        # source only when the user asks for one
        self.pac_show_delta_check = QCheckBox(SHOW_DELTA_LABEL)
        self.pac_show_delta_check.setChecked(False)
        self.pac_show_delta_check.setToolTip(SHOW_DELTA_TIP)
        self.pac_show_delta_check.toggled.connect(
            lambda *_: self.populate_detection_methods())
        event_layout.addWidget(self.pac_show_delta_check)
        
        # Spindle method selection (for SW-Spindle coupling)
        spindle_method_layout = QHBoxLayout()
        spindle_method_layout.addWidget(QLabel("Spindle Method:"))
        self.spindle_method_pac_combo = QComboBox()
        # Will be populated from database with method, freq range, and stage
        spindle_method_layout.addWidget(self.spindle_method_pac_combo)
        event_layout.addLayout(spindle_method_layout)
        
   
        # Time window
        window_layout = QHBoxLayout()
        window_layout.addWidget(QLabel("Time Window (s):"))
        self.time_window_spin = QDoubleSpinBox()
        self.time_window_spin.setRange(0.1, 10)
        self.time_window_spin.setSingleStep(0.1)
        self.time_window_spin.setValue(1.0)  # Default
        window_layout.addWidget(self.time_window_spin)
        event_layout.addLayout(window_layout)

        # Excluded event types: the same read-only echo the three detection
        # tabs carry. PAC has no density, but analyze_pac fetches signal with
        # this mask - and 4.4.0 is the release where it started applying it at
        # all - so the control has to be visible here or the fix is invisible.
        event_layout.addLayout(self.build_reject_echo_row('pac_reject_echo'))
        pac_reject_note = QLabel(
            "Signal inside these events is not used for coupling. Each extra "
            "excluded type cuts the recording into more pieces; pieces shorter "
            "than 1 s are dropped and each new join adds a filter edge, so "
            "exclude only what you excluded when you detected the events.")
        pac_reject_note.setWordWrap(True)
        pac_reject_note.setStyleSheet("color: #777777; font-size: 11px;")
        event_layout.addWidget(pac_reject_note)

        # Pairing check: slow waves and spindles detected under different
        # exclusion sets cover different amounts of sleep, so their coupling
        # denominator is undefined. A label, never a block - the ruling makes
        # this a judgement the researcher records, not an error.
        self.pac_pairing_label = QLabel("")
        self.pac_pairing_label.setWordWrap(True)
        self.pac_pairing_label.setStyleSheet("color: #b8860b;")
        self.pac_pairing_label.setVisible(False)
        event_layout.addWidget(self.pac_pairing_label)

        event_group.setLayout(event_layout)
        params_layout.addWidget(event_group)
        
        # For Theta-Gamma, manual frequency input
        # Create a stacked widget to switch between SW-Spindle and Theta-Gamma parameters
        self.pac_param_stack = QtWidgets.QStackedWidget()
        
        # Theta-Gamma frequency parameters widget
        theta_gamma_widget = QWidget()
        theta_gamma_layout = QVBoxLayout(theta_gamma_widget)
        
        theta_gamma_group = QGroupBox("Theta-Gamma Frequency Parameters")
        theta_gamma_form = QVBoxLayout()
        
        # Phase frequency range (theta)
        theta_layout = QHBoxLayout()
        theta_layout.addWidget(QLabel("Theta Frequency (Hz):"))
        theta_layout.addWidget(QLabel("Min:"))
        self.theta_min_spin = QDoubleSpinBox()
        self.theta_min_spin.setRange(3, 10)
        self.theta_min_spin.setSingleStep(0.5)
        self.theta_min_spin.setValue(4)  # Default for theta
        theta_layout.addWidget(self.theta_min_spin)
        
        theta_layout.addWidget(QLabel("Max:"))
        self.theta_max_spin = QDoubleSpinBox()
        self.theta_max_spin.setRange(3, 10)
        self.theta_max_spin.setSingleStep(0.5)
        self.theta_max_spin.setValue(8)  # Default for theta
        theta_layout.addWidget(self.theta_max_spin)
        theta_gamma_form.addLayout(theta_layout)
        
        # Amplitude frequency range (gamma)
        gamma_layout = QHBoxLayout()
        gamma_layout.addWidget(QLabel("Gamma Frequency (Hz):"))
        gamma_layout.addWidget(QLabel("Min:"))
        self.gamma_min_spin = QDoubleSpinBox()
        self.gamma_min_spin.setRange(30, 150)
        self.gamma_min_spin.setSingleStep(5)
        self.gamma_min_spin.setValue(30)  # Default for gamma
        gamma_layout.addWidget(self.gamma_min_spin)
        
        gamma_layout.addWidget(QLabel("Max:"))
        self.gamma_max_spin = QDoubleSpinBox()
        self.gamma_max_spin.setRange(30, 150)
        self.gamma_max_spin.setSingleStep(5)
        self.gamma_max_spin.setValue(80)  # Default for gamma
        gamma_layout.addWidget(self.gamma_max_spin)
        theta_gamma_form.addLayout(gamma_layout)
        

       # Add sleep stage selection for Theta-Gamma only
        stages_layout = QHBoxLayout()
        stages_layout.addWidget(QLabel("Sleep Stages:"))
        self.pac_stage_checks = {}
        stages = ["NREM1", "NREM2", "NREM3", "REM", "Wake"]
        default_selected = ["NREM2", "NREM3"]
        
        for stage in stages:
            check = QCheckBox(stage)
            check.setChecked(stage in default_selected)
            stages_layout.addWidget(check)
            self.pac_stage_checks[stage] = check
        
        theta_gamma_form.addLayout(stages_layout)


        theta_gamma_group.setLayout(theta_gamma_form)
        theta_gamma_layout.addWidget(theta_gamma_group)
        theta_gamma_layout.addStretch(1)


        # Placeholder widget for SW-Spindle (since we get frequencies from DB)
        sw_spindle_widget = QWidget()
        
        # Add widgets to stacked widget
        self.pac_param_stack.addWidget(sw_spindle_widget)  # Index 0 for SW-Spindle
        self.pac_param_stack.addWidget(theta_gamma_widget)  # Index 1 for Theta-Gamma
        
        params_layout.addWidget(self.pac_param_stack)


        # Advanced options (collapsible)
        advanced_group = QGroupBox("Advanced Options")
        advanced_group.setCheckable(True)
        advanced_group.setChecked(False)  # Start collapsed
        advanced_layout = QVBoxLayout()
        
        # PAC method settings
        idpac_layout = QHBoxLayout()
        idpac_layout.addWidget(QLabel("PAC Method:"))
        self.idpac_method_combo = QComboBox()
        self.idpac_method_combo.addItems(["Mean over time (1)", "Mean over trials (2)", "Direct (3)"])
        self.idpac_method_combo.setCurrentIndex(0)  # Default
        idpac_layout.addWidget(self.idpac_method_combo)
        advanced_layout.addLayout(idpac_layout)
        
        # Surrogate method
        surrogate_layout = QHBoxLayout()
        surrogate_layout.addWidget(QLabel("Surrogate Method:"))
        self.surrogate_method_combo = QComboBox()
        self.surrogate_method_combo.addItems(["No surrogates (0)", "Swap phase/amp (1)", "Time lag (2)", "Blocks (3)"])
        self.surrogate_method_combo.setCurrentIndex(2)  # Default to time lag
        surrogate_layout.addWidget(self.surrogate_method_combo)
        advanced_layout.addLayout(surrogate_layout)
        
        # Correction method
        correction_layout = QHBoxLayout()
        correction_layout.addWidget(QLabel("Correction Method:"))
        self.correction_method_combo = QComboBox()
        self.correction_method_combo.addItems(["No correction (0)", "Substract mean (1)", "Divide by mean (2)", "Substract then divide (3)", "Z-score (4)"])
        self.correction_method_combo.setCurrentIndex(4)  # Default to Z-score
        correction_layout.addWidget(self.correction_method_combo)
        advanced_layout.addLayout(correction_layout)
        
        advanced_group.setLayout(advanced_layout)
        params_layout.addWidget(advanced_group)
        
        params_layout.addStretch(1)
        top_splitter.addWidget(params_widget)
        
        # Right column - channel selection
        channels_widget = QWidget()
        channels_layout = QVBoxLayout(channels_widget)
        
        channels_group = QGroupBox("Channel Selection")
        channels_content = QVBoxLayout()
        
        # Available channels
        avail_layout = QVBoxLayout()
        avail_layout.addWidget(QLabel("Available Channels:"))
        avail_layout.addWidget(self._make_non_eeg_check('pac'))
        self.pac_available_list = QListWidget()
        self.pac_available_list.setSelectionMode(QAbstractItemView.ExtendedSelection)
        avail_layout.addWidget(self.pac_available_list)
        channels_content.addLayout(avail_layout)
        
        # Buttons
        btn_layout = QVBoxLayout()
        btn_layout.addStretch(1)
        
        self.pac_add_btn = QPushButton("Add >")
        self.pac_add_btn.clicked.connect(self.add_pac_channels)
        btn_layout.addWidget(self.pac_add_btn)
        
        self.pac_remove_btn = QPushButton("< Remove")
        self.pac_remove_btn.clicked.connect(self.remove_pac_channels)
        btn_layout.addWidget(self.pac_remove_btn)
        
        self.pac_add_all_btn = QPushButton("Add All >>")
        self.pac_add_all_btn.clicked.connect(self.add_all_pac_channels)
        btn_layout.addWidget(self.pac_add_all_btn)
        
        self.pac_remove_all_btn = QPushButton("<< Remove All")
        self.pac_remove_all_btn.clicked.connect(self.remove_all_pac_channels)
        btn_layout.addWidget(self.pac_remove_all_btn)
        
        btn_layout.addStretch(1)
        channels_content.addLayout(btn_layout)
        
        # Selected channels
        sel_layout = QVBoxLayout()
        sel_layout.addWidget(QLabel("Selected Channels:"))
        self.pac_selected_list = QListWidget()
        self.pac_selected_list.setSelectionMode(QAbstractItemView.ExtendedSelection)
        sel_layout.addWidget(self.pac_selected_list)
        channels_content.addLayout(sel_layout)
        
        channels_group.setLayout(channels_content)
        channels_layout.addWidget(channels_group)
        
        top_splitter.addWidget(channels_widget)
        
        # Add the splitter to the main layout
        layout.addWidget(top_splitter)
        
        # Action buttons
        action_layout = QHBoxLayout()
        
        self.run_pac_btn = QPushButton("Run PAC Analysis")
        self.run_pac_btn.clicked.connect(self.run_pac_analysis_thread)
        self.run_pac_btn.setStyleSheet("font-weight: bold;")
        action_layout.addWidget(self.run_pac_btn)
        
        self.view_pac_results_btn = QPushButton("View Results")
        self.view_pac_results_btn.clicked.connect(self.view_pac_results)
        self.view_pac_results_btn.setEnabled(False)
        action_layout.addWidget(self.view_pac_results_btn)
        
        # self.export_pac_btn = QPushButton("Export Results")
        # self.export_pac_btn.clicked.connect(self.export_pac_results)
        # self.export_pac_btn.setEnabled(False)
        # action_layout.addWidget(self.export_pac_btn)
        
        layout.addLayout(action_layout)

        # Initialize selected channels list
        self.pac_selected_channels = []
    
    def setup_log_tab(self):
        # Main layout
        layout = QVBoxLayout(self.log_tab)
        
        # Log text area
        self.log_text = QTextEdit()
        self.log_text.setReadOnly(True)
        layout.addWidget(self.log_text)
        
        # Flush any buffered log messages
        if hasattr(self, '_log_buffer'):
            for message in self._log_buffer:
                self.log_text.append(message)
            del self._log_buffer

        # Clear button
        clear_layout = QHBoxLayout()
        clear_layout.addStretch(1)
        
        self.clear_log_btn = QPushButton("Clear Log")
        self.clear_log_btn.clicked.connect(self.clear_log)
        clear_layout.addWidget(self.clear_log_btn)
        
        layout.addLayout(clear_layout)
    
    def browse_data_file(self):
        file_path, _ = QFileDialog.getOpenFileName(
            self, "Select EEG Data File", "", 
            "EEG Files (*.set *.edf *.bdf);;All Files (*)"
        )
        if file_path:
            self.data_file_path = file_path
            self.data_file_edit.setText(file_path)
            
            # Set default output directory
            default_output = os.path.dirname(file_path)
            self.output_dir = default_output
            self.output_dir_edit.setText(default_output)
    
    def browse_output_dir(self):
        """Pick the Output Directory. A re-run snapshot is refused (offering
        its recording folder); after a load, the database identity check runs
        again on the new folder.

        Returns
        -------
        bool
            True when the Output Directory was set.
        """
        dir_path = QFileDialog.getExistingDirectory(self, "Select Output Directory")
        if not dir_path:
            return False
        dir_path = self._vet_output_dir(dir_path)
        if not dir_path:
            return False
        self.output_dir = dir_path
        self.output_dir_edit.setText(dir_path)
        if getattr(self, 'dataset', None):
            self.check_db_identity(context='output')
        return True

    def _on_output_dir_edited(self):
        """A typed Output Directory after a load: vet it and re-check the
        database identity at once (before a load, Load Data does both)."""
        text = self.output_dir_edit.text().strip()
        if not getattr(self, 'dataset', None) or not text \
                or text == (self.output_dir or '') or not os.path.isdir(text):
            return
        text = self._vet_output_dir(text)
        if not text:
            return
        self.output_dir = text
        self.check_db_identity(context='output')

    def _exec_box(self, box):
        """``box.exec_()``; separate so tests can drive the dialog."""
        return box.exec_()

    def _vet_output_dir(self, path):
        """Refuse an Output Directory inside a re-run snapshot.

        Returns the folder to use (``path``, or the recording folder the user
        accepted, already set in the attribute and the text box), or ``None``
        when refused or cancelled; the previous Output Directory is then put
        back in the attribute and the box.
        """
        is_snap, rec = snapshot_recording_folder(path)
        if not is_snap:
            return path
        previous = getattr(self, 'output_dir', None) or ''
        box = QMessageBox(self)
        box.setWindowTitle(SNAPSHOT_TITLE)
        box.setText(SNAPSHOT_TEXT)
        if rec is None:
            box.setIcon(QMessageBox.Critical)
            box.setInformativeText(SNAPSHOT_NO_RECORDING_INFO)
            box.setStandardButtons(QMessageBox.Ok)
            _min_width(box)
            self._exec_box(box)
            self.write_log(f"Refused output folder inside a re-run snapshot: "
                           f"{path}")
            return None
        box.setIcon(QMessageBox.Warning)
        box.setInformativeText(SNAPSHOT_INFO.format(
            recording_folder=_native(rec)))
        use = box.addButton(SNAPSHOT_USE, QMessageBox.AcceptRole)
        cancel = box.addButton(SNAPSHOT_CANCEL, QMessageBox.RejectRole)
        box.setDefaultButton(use)
        box.setEscapeButton(cancel)
        _min_width(box)
        self._exec_box(box)
        if box.clickedButton() is use:
            self.output_dir = rec
            self.output_dir_edit.setText(rec)
            self.write_log(f"Output folder set to the recording folder {rec} "
                           f"(not the re-run snapshot {path})")
            return rec
        self.output_dir = previous
        self.output_dir_edit.setText(previous)
        return None
    
    def browse_annot_file(self):
        file_path, _ = QFileDialog.getOpenFileName(
            self, "Select Annotation File", "", 
            "XML Files (*.xml);;All Files (*)"
        )
        if file_path:
            self.annot_file_path = file_path
            self.annot_file_edit.setText(file_path)
            # Different file, different counts, and the cached parse is stale.
            self._reject_count_annot = None
            self.annotations = None
            self.refresh_reject_counts()
    
    def load_data_thread(self):
        """Start data loading in a separate thread"""
        # Read the boxes first: what is validated must be what gets loaded.
        previous_output = self.output_dir
        # a new load: no scoring parse from the previous recording survives
        self.annotations = None
        self.data_file_path = self.data_file_edit.text()
        self.annot_file_path = self.annot_file_edit.text()
        output_dir = self.output_dir_edit.text()

        # Check if file exists
        if not self.data_file_path or not os.path.isfile(self.data_file_path):
            QMessageBox.critical(self, "Error", "Please select a valid EEG data file.")
            return
        
        # Check if output directory exists
        if not output_dir or not os.path.isdir(output_dir):
            QMessageBox.critical(self, "Error", "Please select a valid output directory.")
            return

        # Never into a re-run snapshot (_vet_output_dir restores the
        # previous folder on Cancel)
        self.output_dir = previous_output
        output_dir = self._vet_output_dir(output_dir)
        if not output_dir:
            return
        self.output_dir = output_dir
        
        # Disable load button
        self.load_btn.setEnabled(False)
        self.statusBar().showMessage("Loading data...")
        self.progress.setVisible(True)
        self.progress.setRange(0, 0)  # Indeterminate progress
        
        # Log
        self.write_log("Loading EEG dataset...")
        
        # Start thread
        self.load_thread = threading.Thread(target=self.load_data)
        self.load_thread.daemon = True
        self.load_thread.start()
    
    def load_data(self):
        """Load the EEG dataset (runs in a thread)"""
        try:
            # Open the dataset
            self.dataset = LargeDataset(self.data_file_path, create_memmap=False)
            # the file the loaded dataset came from: runs name and check
            # their database by it, not by the (editable) EEG Data File box
            self.loaded_data_path = self.data_file_path
            
            # Create wonambi dir if it doesn't exist
            wonambi_dir = os.path.join(self.output_dir, "wonambi")
            if not os.path.exists(wonambi_dir):
                os.makedirs(wonambi_dir)
                self.write_log(f"Created directory: {wonambi_dir}")
            
            # Set default annotation file if not provided
            if not self.annot_file_path:
                base_name = os.path.splitext(os.path.basename(self.data_file_path))[0]
                self.annot_file_path = os.path.join(wonambi_dir, base_name + ".xml")
                QtCore.QMetaObject.invokeMethod(
                    self.annot_file_edit, "setText", 
                    QtCore.Qt.QueuedConnection,
                    QtCore.Q_ARG(str, self.annot_file_path)
                )
                self.write_log(f"Set default annotation file: {self.annot_file_path}")
            
            # Get available channels
            self.available_channels = self.dataset.channels
            
            # Update GUI in the main thread
            QtCore.QMetaObject.invokeMethod(
                self, "update_after_load", 
                QtCore.Qt.QueuedConnection
            )
            
            self.write_log(f"Successfully loaded dataset: {os.path.basename(self.data_file_path)}")
        
        except Exception as e:
            # The dialog gets a message written for the researcher; the log
            # keeps the original exception and its traceback.
            import traceback
            self.write_log(f"Error loading dataset: {str(e)}")
            self.write_log(traceback.format_exc().rstrip())
            QtCore.QMetaObject.invokeMethod(
                self, "show_error", 
                QtCore.Qt.QueuedConnection,
                QtCore.Q_ARG(str, load_failure_message(self.data_file_path, e))
            )
        
        # Update UI in main thread
        QtCore.QMetaObject.invokeMethod(
            self, "finish_loading", 
            QtCore.Qt.QueuedConnection
        )
    
    @QtCore.pyqtSlot()
    def update_after_load(self):
        """Update UI after dataset is loaded"""
        # Update dataset info
        self.update_dataset_info()
        
        # Enable tabs
        self.tabs.setTabEnabled(1, True)  # Annotation tab
        self.tabs.setTabEnabled(2, True)  # Spindle tab
        self.tabs.setTabEnabled(3, True)  # SW tab
        self.tabs.setTabEnabled(4, True)  # K-Complex tab
        self.tabs.setTabEnabled(5, True)  # PAC tab

        # Enable review button
        if hasattr(self, 'review_btn'):
            self.review_btn.setEnabled(True)


        # A new file starts with non-EEG channels hidden, then the lists are
        # repainted (update_channel_lists also relabels / hides the checkbox).
        self._set_non_eeg_checks(False)
        self.show_non_eeg = False
        self.update_channel_lists()
        if hasattr(self, 'pac_available_list'):
            self.update_pac_channel_lists()
        
        # Populate detection methods from database if it exists
        self.populate_detection_methods()

        # Update status
        self.statusBar().showMessage("Data loaded successfully")
    
    @QtCore.pyqtSlot()
    def finish_loading(self):
        """Clean up after loading finishes"""
        self.load_btn.setEnabled(True)
        self.progress.setVisible(False)

        # How many of each excluded type this recording actually holds. Cheap,
        # and it is the difference between "Movement is ticked" and "Movement
        # is ticked and there are 31 of them in this file".
        self.refresh_reject_counts()

        # Which database this recording's runs go to, and whether it is
        # this recording's (read-only; detection stamps identity, not the GUI)
        if self.dataset:
            self.check_db_identity(context='load')
         

    
    @QtCore.pyqtSlot()
    def show_deltazc_alone(self):
        """DeltaZC was asked to run with another method. Nothing was
        written; the tab keeps every setting."""
        QMessageBox.warning(self, DELTAZC_ALONE_TITLE, DELTAZC_ALONE_TEXT)
        self.statusBar().showMessage(DELTAZC_ALONE_TITLE)
        self.detect_sw_btn.setEnabled(True)
        self.progress.setVisible(False)

    @QtCore.pyqtSlot(str)
    def show_error(self, message):
        """Show error message"""
        QMessageBox.critical(self, "Error", message)
        self.statusBar().showMessage("Error")
    
    def update_dataset_info(self):
        """Rewrite the Setup tab's Dataset Information text.

        Each line is built in its own guarded step (see
        ``channel_types.format_dataset_info``), so one unreadable header field
        costs that line only and the box never keeps the "No dataset loaded"
        text once a file has loaded.
        """
        if not self.dataset:
            return
        try:
            info = format_dataset_info(self.dataset, self.data_file_path,
                                       self.output_dir, self.annot_file_path,
                                       log=self.write_log)
        except Exception as e:
            self.write_log(f"Error getting dataset info: {str(e)}")
            info = (f"File: {os.path.basename(self.data_file_path)}\n"
                    f"Dataset information could not be read (see log)")
        self.info_text.setText(info)

    # ------------------------------------------------------------------
    # Non-EEG channel filter (shared by the Spindle, SW, K-Complex, PAC tabs)
    # ------------------------------------------------------------------

    def _make_non_eeg_check(self, key):
        """The "Show non-EEG channels" checkbox for one tab; hidden until a
        file with positively non-EEG channels is loaded."""
        check = QCheckBox("Show non-EEG channels")
        check.setChecked(self.show_non_eeg)
        check.setVisible(False)
        check.toggled.connect(self.on_non_eeg_toggled)
        self.non_eeg_checks[key] = check
        return check

    def _set_non_eeg_checks(self, checked):
        for check in self.non_eeg_checks.values():
            check.blockSignals(True)
            check.setChecked(checked)
            check.blockSignals(False)

    def on_non_eeg_toggled(self, checked):
        """Tick on any tab ticks all four, then every list is repainted."""
        self.show_non_eeg = bool(checked)
        self._set_non_eeg_checks(self.show_non_eeg)
        self.update_channel_lists()
        if hasattr(self, 'pac_available_list'):
            self.update_pac_channel_lists()

    def _channel_summary(self):
        """Channel-type split of the loaded file (empty when none is loaded)."""
        return ChannelTypeSummary.from_dataset(self.dataset)

    def _refresh_non_eeg_checks(self, summary):
        """Label, tooltip and visibility of the four checkboxes: shown only
        when the loaded file positively types some channels as non-EEG."""
        show = bool(summary.other)
        label = summary.checkbox_label() if show else "Show non-EEG channels"
        tip = summary.checkbox_tooltip() if show else ""
        for check in self.non_eeg_checks.values():
            check.setText(label)
            check.setToolTip(tip)
            check.setVisible(show)

    def _listed_channels(self, summary=None):
        """File channels the Available lists show under the current filter,
        file order (selected ones included)."""
        summary = summary or self._channel_summary()
        channels = _as_names(self.available_channels)
        if self.show_non_eeg:
            return channels
        return [ch for ch in channels if not summary.is_non_eeg(ch)]

    @staticmethod
    def _selected_item(channel, summary):
        """List item for ``channel``: non-EEG and interpolated channels carry
        a tooltip, interpolated ones are also italic. The text is always the
        bare channel name, because add/remove read it back."""
        item = QListWidgetItem(channel)
        tip = summary.item_tooltip(channel)
        if tip:
            item.setToolTip(tip)
        if summary.is_interpolated(channel):
            font = item.font()
            font.setItalic(True)
            item.setFont(font)
        return item

    def _fill_available(self, lst, channels, summary):
        """Refill an Available list with decorated items, file order."""
        for channel in channels:
            lst.addItem(self._selected_item(channel, summary))

    def _add_all_listed(self):
        """"Add All >>" on the Spindle / SW / K-Complex tabs: add every channel
        the Available list shows. Channels already selected stay selected,
        including non-EEG ones hidden since; result is in file order."""
        listed = set(self._listed_channels())
        keep = set(self.selected_channels)
        in_file = _as_names(self.available_channels)
        chosen = [ch for ch in in_file if ch in listed or ch in keep]
        file_set = set(in_file)
        extra = [ch for ch in self.selected_channels if ch not in file_set]
        self.selected_channels = chosen + extra
        self.update_channel_lists()

    def _log_non_eeg_selection(self, selected):
        """One log line each when a run starts with non-EEG or interpolated
        channels selected."""
        summary = self._channel_summary()
        for note in (summary.run_note(selected or []),
                     summary.interp_run_note(selected or [])):
            if note:
                self.write_log(note)

    def update_channel_lists(self):
        """Repaint the Available / Selected lists of the Spindle, Slow Wave and
        K-Complex tabs from ``self.selected_channels``.

        Available shows the file's channels in file order, minus selected
        ones and, unless "Show non-EEG channels" is ticked, minus channels the
        file types as non-EEG. Selected always shows every selected channel,
        so it is exactly what will run; non-EEG ones carry a tooltip.
        """
        summary = self._channel_summary()
        self._refresh_non_eeg_checks(summary)
        selected = set(self.selected_channels)
        available = [ch for ch in self._listed_channels(summary)
                     if ch not in selected]

        pairs = [(self.available_list, self.selected_list)]
        for avail_name, sel_name in (('sw_available_list', 'sw_selected_list'),
                                     ('kc_available_list', 'kc_selected_list')):
            avail = getattr(self, avail_name, None)
            sel = getattr(self, sel_name, None)
            if avail is not None and sel is not None:
                pairs.append((avail, sel))

        for avail, sel in pairs:
            avail.clear()
            sel.clear()
            self._fill_available(avail, available, summary)
            for channel in self.selected_channels:
                sel.addItem(self._selected_item(channel, summary))
    
    def add_channels(self):
        """Add selected channels to the selected list"""
        selected_items = self.available_list.selectedItems()
        if not selected_items:
            return
        
        # Get selected channels
        selected = [item.text() for item in selected_items]
        
        # Add to selected channels
        for channel in selected:
            if channel not in self.selected_channels:
                self.selected_channels.append(channel)
        
        # Update listboxes
        self.update_channel_lists()
    
    def remove_channels(self):
        """Remove selected channels from the selected list"""
        selected_items = self.selected_list.selectedItems()
        if not selected_items:
            return
        
        # Get selected channels
        selected = [item.text() for item in selected_items]
        
        # Remove from selected channels
        self.selected_channels = [ch for ch in self.selected_channels if ch not in selected]
        
        # Update listboxes
        self.update_channel_lists()
    
    def add_all_channels(self):
        """Add every listed channel to the selected list"""
        self._add_all_listed()
    
    def remove_all_channels(self):
        """Remove all channels from the selected list"""
        self.selected_channels = []
        self.update_channel_lists()
    

    def add_sw_channels(self):
        """Add selected channels to the SW selected list"""
        selected_items = self.sw_available_list.selectedItems()
        if not selected_items:
            return
        
        # Get selected channels
        selected = [item.text() for item in selected_items]
        
        # Add to selected channels
        for channel in selected:
            if channel not in self.selected_channels:
                self.selected_channels.append(channel)
        
        # Update listboxes
        self.update_channel_lists()

    def remove_sw_channels(self):
        """Remove selected channels from the SW selected list"""
        selected_items = self.sw_selected_list.selectedItems()
        if not selected_items:
            return
        
        # Get selected channels
        selected = [item.text() for item in selected_items]
        
        # Remove from selected channels
        self.selected_channels = [ch for ch in self.selected_channels if ch not in selected]
        
        # Update listboxes
        self.update_channel_lists()

    def add_all_sw_channels(self):
        """Add every listed channel to the SW selected list"""
        self._add_all_listed()

    def remove_all_sw_channels(self):
        """Remove all channels from the SW selected list"""
        self.selected_channels = []
        self.update_channel_lists()

    # Add channel selection methods for PAC
    def add_pac_channels(self):
        """Add selected channels to the PAC selected list"""
        selected_items = self.pac_available_list.selectedItems()
        if not selected_items:
            return
        
        # Get selected channels
        selected = [item.text() for item in selected_items]
        
        # Add to selected channels
        for channel in selected:
            if channel not in self.pac_selected_channels:
                self.pac_selected_channels.append(channel)
        
        # Update listboxes
        self.update_pac_channel_lists()

    def remove_pac_channels(self):
        """Remove selected channels from the PAC selected list"""
        selected_items = self.pac_selected_list.selectedItems()
        if not selected_items:
            return
        
        # Get selected channels
        selected = [item.text() for item in selected_items]
        
        # Remove from selected channels
        self.pac_selected_channels = [ch for ch in self.pac_selected_channels if ch not in selected]
        
        # Update listboxes
        self.update_pac_channel_lists()

    def add_all_pac_channels(self):
        """Add every listed PAC channel to the PAC selected list; channels
        already selected stay selected."""
        if hasattr(self, 'pac_available_channels'):
            listed = self._pac_listed_channels(self._channel_summary())
            self.pac_selected_channels = list(self.pac_selected_channels) + [
                ch for ch in listed if ch not in self.pac_selected_channels]
            self.update_pac_channel_lists()

    def remove_all_pac_channels(self):
        """Remove all channels from the PAC selected list"""
        self.pac_selected_channels = []
        self.update_pac_channel_lists()

    def _pac_listed_channels(self, summary):
        """Database channels the PAC Available list shows. The file's non-EEG
        channels are hidden unless ticked; a database channel that is not in
        the loaded file keeps showing (its type is unknown)."""
        channels = list(getattr(self, 'pac_available_channels', None) or [])
        if self.show_non_eeg:
            return channels
        return [ch for ch in channels if not summary.is_non_eeg(ch)]

    def update_pac_channel_lists(self):
        """Update PAC channel selection listboxes"""
        summary = self._channel_summary()
        self._refresh_non_eeg_checks(summary)
        self.pac_available_list.clear()
        self.pac_selected_list.clear()

        selected = set(self.pac_selected_channels)
        self._fill_available(
            self.pac_available_list,
            [ch for ch in self._pac_listed_channels(summary)
             if ch not in selected], summary)
        for channel in self.pac_selected_channels:
            self.pac_selected_list.addItem(self._selected_item(channel, summary))


    
    def update_pac_params(self, method_name):
        """Use stacked widget to switch between different parameter sets"""
        if method_name == "SW-Spindle":
           # Show SW-Spindle parameter page (no manual frequency input)
            self.pac_param_stack.setCurrentIndex(0)
        
            # Enable SW and spindle method selection
            self.sw_method_pac_combo.setEnabled(True)
            self.spindle_method_pac_combo.setEnabled(True)
            
            # Update frequencies from current selections
            if self.sw_method_pac_combo.count() > 0:
                self.update_sw_freq_from_db(self.sw_method_pac_combo.currentText())
            if self.spindle_method_pac_combo.count() > 0:
                self.update_spindle_freq_from_db(self.spindle_method_pac_combo.currentText())
            
            self.update_pac_available_channels()
        
        elif method_name == "Theta-Gamma":
            # Currently unreachable: the "Theta-Gamma" combo entry is disabled in
            # setup_pac_tab() because the analysis is not implemented. Kept so the
            # parameter page wiring is ready for whoever implements it.
            self.pac_param_stack.setCurrentIndex(1)

            # Disable SW and spindle method selection
            self.sw_method_pac_combo.setEnabled(False)
            self.spindle_method_pac_combo.setEnabled(False)

            # Channel population is still to be written: update_pac_available_channels()
            # derives channels from the detected SW/spindle events in the database,
            # which does not apply to a continuous-band analysis.

    # update frequency ranges from database
    def update_sw_freq_from_db(self, display_name):
        """Record the stored band of the selected slow-wave detection run.

        ``display_name`` is a key of ``sw_methods_info``, built from the
        events table by :meth:`populate_detection_methods`. A name that is
        not there has no known band: ``sw_freq_range`` becomes ``None``
        rather than a guessed default, because PAC selects events by exact
        stored band and a guess would select nothing.
        """
        info = (getattr(self, 'sw_methods_info', None) or {}).get(display_name)
        self.sw_freq_range = info['freq_range'] if info else None
        if info:
            self.update_pac_available_channels()

    def update_spindle_freq_from_db(self, display_name):
        """Record the stored band of the selected spindle detection run.

        Same contract as :meth:`update_sw_freq_from_db`, for
        ``spindle_methods_info``.
        """
        info = (getattr(self, 'spindle_methods_info', None) or {}).get(
            display_name)
        self.spindle_freq_range = info['freq_range'] if info else None
        if info:
            self.update_pac_available_channels()

    # Update method to get channels based on selected SW and spindle methods
    def update_pac_available_channels(self):
        """Update available channels for PAC analysis based on selected SW and Spindle methods"""
        if self.pac_method_combo.currentText() != "SW-Spindle":
            return  # Only relevant for SW-Spindle coupling
        
        # Get selected methods
        sw_method = self.sw_method_pac_combo.currentText()
        spindle_method = self.spindle_method_pac_combo.currentText()
        
        if not sw_method or not spindle_method:
            return  # Need both methods selected
        
        try:
            # Extract method info from display names
            sw_info = self.sw_methods_info.get(sw_method, {})
            spindle_info = self.spindle_methods_info.get(spindle_method, {})
            
            if not sw_info or not spindle_info:
                self.write_log_once('pac_channel_lookup',
                                    "Could not find method information")
                return
            
            # Get method parameters
            sw_base_method = sw_info.get('method')
            sw_stage = sw_info.get('stage')
            spindle_base_method = spindle_info.get('method')
            spindle_stage = spindle_info.get('stage')
            
            if not sw_base_method or not spindle_base_method or not sw_stage or not spindle_stage:
                self.write_log_once('pac_channel_lookup',
                                    "Missing method parameters")
                return

            # Check if stages match. Reported once per actual mismatch: this
            # method is re-entered on every combo change and refresh, and the
            # same warning about the same pair of selections says nothing new.
            # Passing None on a match clears the remembered state, so a later
            # mismatch is warned about again.
            self.write_log_once(
                'pac_stage_mismatch',
                (f"Warning: Sleep stages don't match - SW: {sw_stage}, "
                 f"Spindle: {spindle_stage}")
                if sw_stage != spindle_stage else None)

            # Query database for channels that have both slow waves and spindles with these methods and stages
            db_path = self._events_db_path()
            if not db_path or not os.path.exists(db_path):
                self.write_log_once(
                    'pac_channel_lookup',
                    "Database not found. Cannot update available channels.")
                return
            
            # Find channels carrying both slow waves and spindles for the
            # selected methods, as two independent lookups intersected in
            # Python rather than one self-join on ``sw.stage = sp.stage``.
            #
            # The join demanded that both sides carry the *identical* stage
            # string. A database where slow waves stored the per-epoch stage
            # ('NREM2', 'NREM3') and spindles the joined run scope
            # ('NREM2NREM3') can never satisfy that, so it matched zero rows,
            # the channel list came back empty, and the only symptom the user
            # saw was "No channels selected" at run time - with the stage
            # difference, the actual cause, never mentioned. Joint stage tokens
            # remove that particular mismatch, but not the general one:
            # detecting slow waves on N2+N3 and spindles on N2 alone rebuilds
            # exactly the same dead end.
            #
            # Intersecting per-side channel sets keeps a stage difference
            # visible instead of fatal - it is reported here and confirmed by
            # the "Continue anyway?" modal in run_pac_analysis, which the join
            # made unreachable.
            conn = connect_events_db(db_path)
            try:
                cursor = conn.cursor()

                def _channels_for(event_type, method, stage):
                    cursor.execute(
                        "SELECT DISTINCT channel FROM events "
                        "WHERE event_type = ? AND method = ? AND stage = ? "
                        "AND channel IS NOT NULL",
                        (event_type, method, stage))
                    return {row[0] for row in cursor.fetchall()}

                sw_channels = _channels_for('slow_wave', sw_base_method,
                                            sw_stage)
                spindle_channels = _channels_for('spindle',
                                                 spindle_base_method,
                                                 spindle_stage)
            finally:
                conn.close()

            matching_channels = sorted(sw_channels & spindle_channels)

            # The lookup got through, so forget any earlier failure message:
            # if the same problem recurs it should be reported again.
            self.write_log_once('pac_channel_lookup', None)

            if matching_channels:
                # Store and update available channels
                self.pac_available_channels = matching_channels
                self.write_log_once('pac_channel_empty', None)

                # Update UI
                self.update_pac_channel_lists()
            else:
                # Say which side was empty, and whether the two scopes even
                # describe the same stages. Kept under its own log key so the
                # success-path clear above cannot make it repeat on every combo
                # change.
                if not sw_channels and not spindle_channels:
                    reason = (f"no slow-wave rows for method '{sw_base_method}' "
                              f"stage '{sw_stage}', and no spindle rows for "
                              f"method '{spindle_base_method}' stage "
                              f"'{spindle_stage}'")
                elif not sw_channels:
                    reason = (f"no slow-wave rows for method '{sw_base_method}' "
                              f"stage '{sw_stage}' ({len(spindle_channels)} "
                              f"spindle channel(s) found)")
                elif not spindle_channels:
                    reason = (f"no spindle rows for method "
                              f"'{spindle_base_method}' stage "
                              f"'{spindle_stage}' ({len(sw_channels)} "
                              f"slow-wave channel(s) found)")
                else:
                    reason = (f"{len(sw_channels)} slow-wave channel(s) and "
                              f"{len(spindle_channels)} spindle channel(s), "
                              f"but none in common")
                if str(sw_stage) != str(spindle_stage):
                    reason += (f"; the two stage scopes differ (SW '{sw_stage}' "
                               f"vs spindle '{spindle_stage}'), so re-detect "
                               f"both on the same stage set")
                self.write_log_once(
                    'pac_channel_empty',
                    "PAC: no channel has both slow waves and spindles - "
                    + reason)
                self.pac_available_channels = []
                self.update_pac_channel_lists()

        except Exception as e:
            self.write_log_once('pac_channel_lookup',
                                f"Error updating available channels: {str(e)}")
            import traceback
            traceback.print_exc()


    def update_channel_selection_mode(self, mode):
        """Update channel selection UI based on the selected mode"""
        # Clear current selection
        self.pac_channel_list.clear()
        self.pac_selected_channels_label.setText("None")
        
        if mode == "Single Channel":
            self.pac_channel_list.setSelectionMode(QAbstractItemView.SingleSelection)
            # Add all channels from database
            self.populate_pac_channels()
        
        elif mode == "All Channels":
            self.pac_channel_list.setSelectionMode(QAbstractItemView.NoSelection)
            self.pac_selected_channels_label.setText("All Available Channels")
        
        elif mode == "Region Based":
            self.pac_channel_list.setSelectionMode(QAbstractItemView.ExtendedSelection)
            # Add channel regions instead of individual channels
            regions = ["Frontal", "Central", "Parietal", "Temporal", "Occipital"]
            for region in regions:
                self.pac_channel_list.addItem(region)

    def populate_pac_channels(self):
        """Populate channel list for PAC analysis from database with optimized query"""
        if not hasattr(self, 'database_channels'):
            # Get channels from database
            try:
                db_path = self._events_db_path()
                if db_path and os.path.exists(db_path):
                    # write=True: _ensure_database_indexes issues CREATE INDEX.
                    conn = connect_events_db(db_path, write=True)
                    cursor = conn.cursor()

                    # Ensure indexes exist for better performance
                    self._ensure_database_indexes(cursor)
                    
                    # Optimized query with index hint
                    cursor.execute("SELECT DISTINCT channel FROM events ORDER BY channel")
                    self.database_channels = [row[0] for row in cursor.fetchall()]
                    conn.close()
                else:
                    self.database_channels = []
                    self.write_log("Database not found. No channels available for PAC analysis.")
            except Exception as e:
                self.database_channels = []
                self.write_log(f"Error loading channels from database: {str(e)}")
        
        # Apply filter if any
        filter_text = self.channel_filter_edit.text().strip().lower()
        filtered_channels = [ch for ch in self.database_channels if not filter_text or filter_text in ch.lower()]
        
        # Add to list
        self.pac_channel_list.clear()
        for channel in filtered_channels:
            self.pac_channel_list.addItem(channel)

    def filter_pac_channels(self):
        """Filter channel list based on user input"""
        self.populate_pac_channels()

    def _ensure_database_indexes(self, cursor):
        """Create database indexes for improved query performance on large datasets"""
        try:
            # Create composite index for event_type + method + freq + stage queries
            cursor.execute("""
                CREATE INDEX IF NOT EXISTS idx_events_composite
                ON events(event_type, method, freq_lower, freq_upper, stage)
            """)
            
            # Create index for event_type filtering (most selective first)
            cursor.execute("""
                CREATE INDEX IF NOT EXISTS idx_events_type
                ON events(event_type)
            """)
            
            # Create index for method filtering
            cursor.execute("""
                CREATE INDEX IF NOT EXISTS idx_events_method
                ON events(method)
            """)
            
            # Create index for stage filtering
            cursor.execute("""
                CREATE INDEX IF NOT EXISTS idx_events_stage
                ON events(stage)
            """)
            
            # Create index for channel queries (used in PAC analysis)
            cursor.execute("""
                CREATE INDEX IF NOT EXISTS idx_events_channel
                ON events(channel)
            """)
            
            # Create composite index for PAC channel queries
            cursor.execute("""
                CREATE INDEX IF NOT EXISTS idx_events_pac_channels
                ON events(event_type, method, stage, channel)
            """)
            
            # Once per session: the statements are CREATE INDEX IF NOT EXISTS
            # and this runs on every method refresh, so repeating the line adds
            # nothing but noise.
            self.write_log_once(
                'db_indexes',
                "Database indexes created/verified for improved performance")

        except Exception as e:
            self.write_log_once(
                'db_indexes',
                f"Warning: Could not create database indexes: {str(e)}")

    def populate_detection_methods(self):
        """Populate detection method lists from database with optimized queries"""
        db_path = self._events_db_path()
        if not db_path or not os.path.exists(db_path):
            # This runs on every PAC tab switch and after every detection run;
            # only report when the answer changes.
            self.write_log_once(
                'pac_methods_loaded',
                "Database not found. Cannot load detection methods.")
            return

        try:
            # write=True: _ensure_database_indexes issues CREATE INDEX.
            conn = connect_events_db(db_path, write=True)
            cursor = conn.cursor()

            # Create performance indexes if they don't exist
            self._ensure_database_indexes(cursor)
            
            # Optimized single query to get both slow wave and spindle methods
            # Using UNION ALL for better performance than separate queries
            cursor.execute("""
                SELECT event_type, method, freq_lower, freq_upper, stage, COUNT(*) as event_count
                FROM events
                WHERE event_type IN ('slow_wave', 'spindle')
                GROUP BY event_type, method, freq_lower, freq_upper, stage
                ORDER BY event_type, method, freq_lower, freq_upper, stage
            """)
            all_results = cursor.fetchall()
            
            # Separate results by event type
            sw_results = [(method, freq_lower, freq_upper, stage, count)
                         for event_type, method, freq_lower, freq_upper, stage, count in all_results
                         if event_type == 'slow_wave']
            
            spindle_results = [(method, freq_lower, freq_upper, stage, count)
                              for event_type, method, freq_lower, freq_upper, stage, count in all_results
                              if event_type == 'spindle']
                
            conn.close()
            
            # Create display names that include method and frequency range
            sw_display_names = []
            prev_sw = (getattr(self, 'sw_methods_info', None) or {}).get(
                self.sw_method_pac_combo.currentText())
            self.sw_methods_info = {}  # Store complete info for each display name
            show_delta = bool(getattr(self, 'pac_show_delta_check', None)
                              and self.pac_show_delta_check.isChecked())
            
            for method, freq_lower, freq_upper, stage, count in sw_results:
                if is_delta_method(method) and not show_delta:
                    continue        # opt-in only: "Show delta-wave methods"
                display_name = sw_scope_label(method, freq_lower, freq_upper,
                                              stage)
                sw_display_names.append(display_name)
                self.sw_methods_info[display_name] = {
                    'method': method,
                    'freq_range': (freq_lower, freq_upper),
                    'stage': stage,
                    'count': count
              }

            # spindles
            spindle_display_names = []
            self.spindle_methods_info = {}

            for method, freq_lower, freq_upper, stage, count in spindle_results:
                display_name = f"{method} ({freq_lower}-{freq_upper}Hz), {stage}"
                spindle_display_names.append(display_name)
                self.spindle_methods_info[display_name] = {
                    'method': method,
                    'freq_range': (freq_lower, freq_upper),
                    'stage': stage,
                    'count': count
                }



            # Update combo boxes. Signals are blocked across the rebuild: a
            # clear() followed by addItems() fires currentIndexChanged twice
            # per combo, and each of those re-ran the whole channel lookup.
            # The explicit update_*_freq_from_db calls below do that work once.
            for combo, names in ((self.sw_method_pac_combo, sw_display_names),
                                 (self.spindle_method_pac_combo, spindle_display_names)):
                blocked = combo.blockSignals(True)
                try:
                    combo.clear()
                    combo.addItems(names)
                finally:
                    combo.blockSignals(blocked)
            # keep the slow-wave source across a rebuild; a delta source
            # hidden by the opt-in falls back to the first non-delta scope
            if prev_sw:
                keep = next((n for n, i in self.sw_methods_info.items()
                             if (i['method'], i['freq_range'], i['stage'])
                             == (prev_sw['method'], prev_sw['freq_range'],
                                 prev_sw['stage'])), None)
                blocked = self.sw_method_pac_combo.blockSignals(True)
                try:
                    if keep is not None:
                        self.sw_method_pac_combo.setCurrentText(keep)
                    elif is_delta_method(prev_sw['method']):
                        self.sw_method_pac_combo.setCurrentIndex(
                            0 if self.sw_method_pac_combo.count() else -1)
                        self.write_log(
                            f"PAC: delta-wave methods hidden, so the "
                            f"slow-wave phase source changed from "
                            f"{prev_sw['method']} to "
                            f"{self.sw_method_pac_combo.currentText() or 'none'}.")
                finally:
                    self.sw_method_pac_combo.blockSignals(blocked)

            # Connect selection changes to update channels - exactly once per
            # session. This method is re-run after every detection and on every
            # PAC tab switch, and reconnecting each time stacked up duplicate
            # slots, so one combo change fired the handler N times.
            if not getattr(self, '_pac_combo_signals_connected', False):
                self.sw_method_pac_combo.currentIndexChanged.connect(self.update_pac_available_channels)
                self.spindle_method_pac_combo.currentIndexChanged.connect(self.update_pac_available_channels)
                self.sw_method_pac_combo.currentIndexChanged.connect(
                    self.refresh_pac_pairing_check)
                self.spindle_method_pac_combo.currentIndexChanged.connect(
                    self.refresh_pac_pairing_check)
                self._pac_combo_signals_connected = True

            # Update frequency labels if methods are available
            if self.sw_method_pac_combo.count() > 0:
                self.update_sw_freq_from_db(self.sw_method_pac_combo.currentText())
            
            if self.spindle_method_pac_combo.count() > 0:
                self.update_spindle_freq_from_db(self.spindle_method_pac_combo.currentText())
            
            self.refresh_pac_pairing_check()

            self.write_log_once(
                'pac_methods_loaded',
                f"Loaded {len(sw_results)} slow wave methods and "
                f"{len(spindle_results)} spindle methods from database")

        except Exception as e:
            self.write_log_once(
                'pac_methods_loaded',
                f"Error loading detection methods: {str(e)}")
            import traceback
            traceback.print_exc()

    def refresh_pac_pairing_check(self, _index=None):
        """Warn when the two PAC inputs were detected under different masks.

        SO-spindle coupling pairs slow waves and spindles that came from
        SEPARATE detection runs. If one run masked a type the other did not,
        the two event sets sit on different time bases: there are slow waves in
        time the spindle run never searched, so they could not have had a
        spindle partner, and the coupling is computed over a denominator that
        is not defined.

        A label in the warning colour, not a modal and not a block: the ruling
        makes this a judgement the researcher records, and the user may be
        mid-selection.
        """
        pairing = getattr(self, 'pac_pairing_label', None)
        if pairing is None:
            return
        sw_info = (getattr(self, 'sw_methods_info', None) or {}).get(
            self.sw_method_pac_combo.currentText())
        sp_info = (getattr(self, 'spindle_methods_info', None) or {}).get(
            self.spindle_method_pac_combo.currentText())
        if not sw_info or not sp_info:
            pairing.setText("")
            pairing.setVisible(False)
            return

        db_path = self._events_db_path()
        if not db_path:
            pairing.setText("")
            pairing.setVisible(False)
            return
        sw_sets = self.db_run_reject_sets(
            db_path, 'slow_wave', method=sw_info.get('method'),
            frequency=sw_info.get('freq_range'))
        sp_sets = self.db_run_reject_sets(
            db_path, 'spindle', method=sp_info.get('method'),
            frequency=sp_info.get('freq_range'))
        if not sw_sets or not sp_sets:
            # Nothing recorded for one of them: saying "they differ" would be
            # a guess, and saying "they match" would be worse.
            pairing.setText("")
            pairing.setVisible(False)
            return

        sw_types, sp_types = sw_sets[0], sp_sets[0]
        lines = []
        if set(sw_types) != set(sp_types):
            lines.append(
                "These two event sets were detected with different exclusion "
                "sets (slow waves: " + reject_types_display(sw_types)
                + "; spindles: " + reject_types_display(sp_types)
                + "). They cover different amounts of sleep, so the coupling "
                  "is computed over slow waves that could not have had a "
                  "spindle partner in the time the spindle run skipped. "
                  "Re-run one of them with the other's exclusion set before "
                  "interpreting these results.")
        ticked = self.selected_reject_types()
        if set(sw_types) != set(ticked) or set(sp_types) != set(ticked):
            lines.append(
                "The PAC run itself will exclude: "
                + reject_types_display(ticked) + " (Setup tab).")
        pairing.setText("\n".join(lines))
        pairing.setVisible(bool(lines))

    def run_pac_analysis_thread(self):
        """Start PAC analysis in a separate thread"""
        if not self.dataset:
            QMessageBox.critical(self, "Error", "No dataset loaded. Please load a dataset first.")
            return
        
        if not self._db_run_gate():
            return

        # PAC reads self.annotations: the scoring as it is on disk now
        if self.annot_file_path and os.path.isfile(self.annot_file_path):
            if self._fresh_annotations() is None:
                return
        else:
            self.annotations = None

        # Check if database exists
        db_path = self._events_db_path()
        if not db_path or not os.path.exists(db_path):
            QMessageBox.critical(self, "Error", "Database not found. Please run event detection first.")
            return
        
        # Get method and parameters
        pac_method = self.pac_method_combo.currentText()
        
        # Get method-specific parameters
        if pac_method == "SW-Spindle":
            # Check method selection
            if self.sw_method_pac_combo.count() == 0:
                QMessageBox.critical(self, "Error", "No slow wave detection methods available. Please run slow wave detection first.")
                return
            if self.spindle_method_pac_combo.count() == 0:
                QMessageBox.critical(self, "Error", "No spindle detection methods available. Please run spindle detection first.")
                return
            
            sw_method = self.sw_method_pac_combo.currentText()
            spindle_method = self.spindle_method_pac_combo.currentText()
            
            # Get method info from stored data
            sw_info = self.sw_methods_info.get(sw_method, {})
            spindle_info = self.spindle_methods_info.get(spindle_method, {})
            
            if not sw_info or not spindle_info:
                QMessageBox.critical(self, "Error", "Method information not found.")
                return

            # Extract base method names and parameters. Each combo entry is
            # one stored (method, band, stage) group read from the events
            # table, so freq_range is the band those events were stored
            # under. ParalPAC selects events by EXACT band (4.6.3), so a
            # guessed default would select nothing; refuse instead.
            sw_base_method = sw_info.get('method')
            sw_stage = sw_info.get('stage')
            phase_freq = sw_info.get('freq_range')

            spindle_base_method = spindle_info.get('method')
            spindle_stage = spindle_info.get('stage')
            amp_freq = spindle_info.get('freq_range')

            missing = [label for label, band in
                       (("slow wave", phase_freq), ("spindle", amp_freq))
                       if not band or len(band) != 2
                       or any(f is None for f in band)]
            if missing:
                QMessageBox.critical(
                    self, "Detection band unknown",
                    "The selected " + " and ".join(missing)
                    + " detection run has no frequency band stored in the "
                    "database, so its events cannot be selected for PAC. "
                    "Re-run that detection, then refresh the PAC tab.")
                return
            
            # Verify stages match
            if sw_stage != spindle_stage:
                response = QMessageBox.question(
                    self, "Stage Mismatch", 
                    f"Sleep stages don't match: SW: {sw_stage}, Spindle: {spindle_stage}. Continue anyway?",
                    QMessageBox.Yes | QMessageBox.No
                )
                if response == QMessageBox.No:
                    return
            
            # Use the stage from SW for consistency
            selected_stages = [sw_stage]
            
        else:  # Theta-Gamma
            # Get frequency ranges from spinboxes
            phase_freq = (self.theta_min_spin.value(), self.theta_max_spin.value())
            amp_freq = (self.gamma_min_spin.value(), self.gamma_max_spin.value())
            sw_method = None
            spindle_method = None
        
            # Get selected stages
            selected_stages = [stage for stage, check in self.pac_stage_checks.items() if check.isChecked()]
            if not selected_stages:
                QMessageBox.critical(self, "Error", "No sleep stages selected. Please select at least one stage.")
                return
        
        # Get selected channels from the new selection interface
        if not hasattr(self, 'pac_selected_channels') or not self.pac_selected_channels:
            QMessageBox.critical(self, "Error", "No channels selected. Please select at least one channel.")
            return
        selected_channels = self.pac_selected_channels
        self._log_non_eeg_selection(selected_channels)

        # Get time window
        time_window = self.time_window_spin.value()

        
        # Get IDPAC parameters
        idpac_method = self.idpac_method_combo.currentIndex() + 1  # 1-based indexing
        surrogate_method = self.surrogate_method_combo.currentIndex()
        correction_method = self.correction_method_combo.currentIndex()
        
        # Store parameters for analysis thread
        self.pac_analysis_params = {
            'method': pac_method,
            'sw_method': sw_base_method if pac_method == "SW-Spindle" else None,
            'spindle_method': spindle_base_method if pac_method == "SW-Spindle" else None,
            'phase_freq': phase_freq,
            'amp_freq': amp_freq,
            'channels': selected_channels,
            'stages': selected_stages,
            'idpac': (idpac_method, surrogate_method, correction_method),
            'time_window': time_window,
            'db_path': db_path,
            # Read once, on the GUI thread. analyze_pac fetches signal with
            # this mask; before 4.4 it fetched with none at all.
            'reject_types': self.selected_reject_types(),
        }
        
        # Disable button and show progress
        self.run_pac_btn.setEnabled(False)
        self.statusBar().showMessage("Running PAC analysis...")
        self.progress.setVisible(True)
        self.progress.setRange(0, 0)  # Indeterminate progress
        
        # Log
        self.write_log("Starting PAC analysis...")
        self.write_log(f"Method: {pac_method}")
        if pac_method == "SW-Spindle":
            self.write_log(f"SW Method: {sw_base_method}")
            self.write_log(f"Spindle Method: {spindle_base_method}")
            self.write_log(f"Stage: {', '.join(selected_stages)}")
        else:
            self.write_log(f"Stages: {', '.join(selected_stages)}")
        
        self.write_log(f"Phase Frequency: {phase_freq[0]}-{phase_freq[1]} Hz")
        self.write_log(f"Amplitude Frequency: {amp_freq[0]}-{amp_freq[1]} Hz")
        self.write_log(f"Channels: {len(selected_channels)} channels")
        self.write_log(f"IDPAC: {self.pac_analysis_params['idpac']}")
        self._log_excluding(self.pac_analysis_params['reject_types'])
        
        # Start thread
        self.pac_thread = threading.Thread(target=self.run_pac_analysis)
        self.pac_thread.daemon = True
        self.pac_thread.start()

    def map_regions_to_channels(self, regions):
        """Map region names ("Frontal", "Temporal", ...) to database channels
        with ``utils.region_map`` over the whole loaded channel list: 10-20 /
        10-5 labels by name, an EGI HydroCel GSN 256 net by its built-in
        table (the regions the review GUI and the review sample use)."""
        from turtlewave_hdEEG.utils import region_map

        if not hasattr(self, 'database_channels'):
            return []

        by_channel = region_map(self.database_channels)
        mapped_channels = []
        for region in regions:
            wanted = str(region).lower()
            for channel in self.database_channels:
                if by_channel.get(channel) == wanted:
                    mapped_channels.append(channel)

        return mapped_channels

    def run_pac_analysis(self):
        """Run PAC analysis (in a thread)"""
        try:
            self.ensure_gui_log_handler()

            # Get parameters
            params = self.pac_analysis_params
            
            # Import the PAC processor
            from turtlewave_hdEEG import ParalPAC
            
            # Create output directory
            pac_dir = os.path.join(self.output_dir, "wonambi", "pac_results")
            if not os.path.exists(pac_dir):
                os.makedirs(pac_dir)
            
            # Create PAC processor
            pac_processor = ParalPAC(
                dataset=self.dataset,
                annotations=self.annotations,
                rootpath=self.output_dir,
                log_level=logging.INFO
            )


            # Resolve the subject the PAC rows will be keyed under, and say so
            # in the log: without it the results go to CSV only and never
            # reach neural_events.db.
            subject = self.resolve_subject()
            self.write_log(
                f"PAC results will be written to the database at "
                f"{params['db_path']} under subject '{subject}'")

            # Setup event options if using SW-Spindle coupling
            event_opts = {}
            if params['method'] == "SW-Spindle":
                # The stored band of each picked detection run selects its
                # events (exact match). In SW-Spindle mode phase_freq and
                # amp_freq ARE those stored bands (set in
                # run_pac_analysis_thread), so the filter band and the
                # selection band agree.
                # Without these keys ParalPAC applies no band filter and
                # pools every band stored for the method.
                event_opts = {
                    'buffer': params['time_window'],
                    'sw_method': params['sw_method'],
                    'spindle_method': params['spindle_method'],
                    'sw_freq_range': tuple(params['phase_freq']),
                    'spindle_freq_range': tuple(params['amp_freq']),
                }

            # Label for a continuous-data run. There are no detected events to
            # derive a scope from, so analyze_pac would otherwise fall back to
            # event_type='slow_wave', method='unknown' and file a theta-gamma
            # result as slow-wave coupling. Describe what was actually
            # analysed, and derive it from the configured bands so the label
            # stays correct for any continuous band pair, not just Theta-Gamma.
            continuous_method = (
                f"{params['method']}"
                f"_phase{fmt_freq_token(*params['phase_freq'])}"
                f"_amp{fmt_freq_token(*params['amp_freq'])}")

            # Run PAC analysis
            if params['method'] == "SW-Spindle":
                # For SW-Spindle coupling
                self.write_log(f"Running SW-Spindle coupling analysis...")
                results = pac_processor.analyze_pac(
                    chan=params['channels'],
                    stage=params['stages'],
                    phase_freq=params['phase_freq'],
                    amp_freq=params['amp_freq'],
                    idpac=params['idpac'],
                    # reject_types= ONLY; never also the deprecated booleans.
                    reject_types=params['reject_types'],
                    use_detected_events=True,
                    event_type='slow_wave',
                    pair_with_spindles=True,
                    time_window=params['time_window'],
                    db_path=params['db_path'],
                    out_dir=pac_dir,
                    event_opts=event_opts,
                    write_db=True,
                    subject=subject
                )
            else:
                # For other coupling types (e.g., Theta-Gamma)
                self.write_log(f"Running {params['method']} coupling analysis...")
                self.write_log(
                    f"Continuous-data run: rows will be stored as "
                    f"event_type='continuous', method='{continuous_method}'")
                results = pac_processor.analyze_pac(
                    chan=params['channels'],
                    stage=params['stages'],
                    phase_freq=params['phase_freq'],
                    amp_freq=params['amp_freq'],
                    idpac=params['idpac'],
                    reject_types=params['reject_types'],
                    use_detected_events=False,  # Use continuous data
                    time_window=params['time_window'],
                    db_path=params['db_path'],
                    out_dir=pac_dir,
                    write_db=True,
                    subject=subject,
                    stored_event_type='continuous',
                    stored_method=continuous_method
                )
            

            # For the continuous branch the CSV exporter names its output
            # directory after 'spindle_method', so give it the same descriptive
            # label the database row gets instead of letting it write to
            # pac_results/unknown/.
            method_info = {
                'sw_method': event_opts.get('sw_method', 'unknown') if event_opts else 'unknown',
                'spindle_method': (event_opts.get('spindle_method', 'unknown')
                                   if event_opts else continuous_method),
                'event_type': 'slow_wave' if params['method'] == 'SW-Spindle' else 'continuous',
                'stage': params['stages'],
                'pair_with_spindles': True if params['method'] == 'SW-Spindle' else False
            }

            # # Generate method-specific output name
            # method_name = params['method'].lower().replace("-", "_")
            # if params['method'] == "SW-Spindle":
            #     method_name += f"_{params['sw_method']}_{params['spindle_method']}"
            
            # Export results to CSV
            # csv_file = os.path.join(pac_dir, f"{params['method'].lower().replace('-', '_')}_pac_summary.csv")
            self.write_log(f"Exporting PAC results to CSV with method info: {method_info}")
            self.write_log(f"Base directory: {pac_dir}")

            pac_processor.export_pac_parameters_to_csv(
                csv_file= None,
                phase_freq=params['phase_freq'],
                amp_freq=params['amp_freq'],
                out_dir=pac_dir, 
                method_info= method_info
            )
            
            self.write_log(f"PAC analysis completed. Results saved to {pac_dir}")

            # Confirm the rows actually landed under the labels this run
            # should have written, so a database write that silently did
            # nothing cannot look like a successful run. The SW-Spindle scope
            # is derived inside analyze_pac from event_opts, so it is checked
            # by breakdown rather than against a scope rebuilt here.
            expect_scope = (None if params['method'] == "SW-Spindle"
                            else ('continuous', continuous_method))
            self.verify_pac_rows(params['db_path'], subject,
                                 expect_scope=expect_scope,
                                 reject_types=params['reject_types'])

            # Store results for later use
            self.pac_results = {
                'dir': pac_dir,
                'params': params
            }
            
            # Update UI in main thread
            QtCore.QMetaObject.invokeMethod(
                self, "finish_pac_analysis", 
                QtCore.Qt.QueuedConnection
            )
        
        except Exception as e:
            self.write_log(f"Error in PAC analysis: {str(e)}")
            import traceback
            traceback.print_exc()
            QtCore.QMetaObject.invokeMethod(
                self, "show_error", 
                QtCore.Qt.QueuedConnection,
                QtCore.Q_ARG(str, f"PAC analysis failed: {str(e)}")
            )
            
            # Re-enable button in main thread
            QtCore.QMetaObject.invokeMethod(
                self.run_pac_btn, "setEnabled", 
                QtCore.Qt.QueuedConnection,
                QtCore.Q_ARG(bool, True)
            )
            
            QtCore.QMetaObject.invokeMethod(
                self.progress, "setVisible", 
                QtCore.Qt.QueuedConnection,
                QtCore.Q_ARG(bool, False)
            )

    @QtCore.pyqtSlot()
    def finish_pac_analysis(self):
        """Complete PAC analysis and update UI"""
        self.run_pac_btn.setEnabled(True)
        self.view_pac_results_btn.setEnabled(True)
        #self.export_pac_btn.setEnabled(True)
        self.progress.setVisible(False)
        self.statusBar().showMessage("PAC analysis completed")
        QMessageBox.information(self, "Success", "PAC analysis completed successfully.")

    def view_pac_results(self):
        """View PAC analysis results"""
        if not hasattr(self, 'pac_results'):
            QMessageBox.critical(self, "Error", "No PAC results available.")
            return
        
        pac_dir = self.pac_results['dir']
        
    # Find all CSV files recursively in the pac_dir and subdirectories
        import glob
        csv_files = glob.glob(os.path.join(pac_dir, "**", "*.csv"), recursive=True)
        
        if not csv_files:
            QMessageBox.critical(self, "Error", "No CSV result files found.")
            return
        
        # Create file viewer dialog
        viewer = QtWidgets.QDialog(self)
        viewer.setWindowTitle("PAC Analysis Results")
        viewer.resize(800, 600)
        
        layout = QVBoxLayout(viewer)
        
        # File selection
        file_layout = QHBoxLayout()
        file_layout.addWidget(QLabel("Select Result File:"))
        
        # Use relative paths for display
        display_paths = [os.path.relpath(f, pac_dir) for f in csv_files]
        
        file_combo = QComboBox()
        file_combo.addItems(display_paths)
        file_layout.addWidget(file_combo, 1)
        
        layout.addLayout(file_layout)
        
        # Text area
        text_area = QTextEdit()
        text_area.setReadOnly(True)
        layout.addWidget(text_area)
        
        # Load function
        def load_file():
            selected_file = file_combo.currentText()
            if selected_file:
                try:
                    file_path = os.path.join(pac_dir, selected_file)
                    with open(file_path, 'r', encoding='utf-8') as f:
                        content = f.read()
                    
                    text_area.setText(content)
                except Exception as e:
                    QMessageBox.critical(viewer, "Error", f"Failed to load file: {str(e)}")
        
        # Load button
        load_btn = QPushButton("Load")
        load_btn.clicked.connect(load_file)
        file_layout.addWidget(load_btn)
        
        # Close button
        close_btn = QPushButton("Close")
        close_btn.clicked.connect(viewer.close)
        layout.addWidget(close_btn, alignment=QtCore.Qt.AlignRight)
        
        # Load the first file by default
        file_combo.setCurrentIndex(0)
        load_file()
        
        viewer.exec_()

    # def export_pac_results(self):
    #     """Export PAC analysis results to user-selected location"""
    #     if not hasattr(self, 'pac_results'):
    #         QMessageBox.critical(self, "Error", "No PAC results available.")
    #         return
        
    #     # Ask for export directory
    #     export_dir = QFileDialog.getExistingDirectory(self, "Select Export Directory")
    #     if not export_dir:
    #         return
        
    #     try:
    #         # Copy all files from pac_results directory to export directory
    #         import shutil
    #         import glob
            
    #         pac_dir = self.pac_results['dir']
    #         files = glob.glob(os.path.join(pac_dir, "*.*"))
            
    #         for file in files:
    #             shutil.copy2(file, export_dir)
            
    #         QMessageBox.information(self, "Success", f"Results exported to {export_dir}")
        
    #     except Exception as e:
    #         QMessageBox.critical(self, "Error", f"Failed to export results: {str(e)}")
    def process_annotations_thread(self):
        """Start annotation processing in a separate thread"""
        if not self.dataset:
            QMessageBox.critical(self, "Error", "No dataset loaded. Please load a dataset first.")
            return
        
        self.statusBar().showMessage("Generating annotations...")
        self.progress.setVisible(True)
        self.progress.setRange(0, 0)  # Indeterminate progress
        
        # Disable buttons
        self.generate_annot_btn.setEnabled(False)
        
        # Log
        self.write_log("Starting annotation generation...")
        
        # Start thread
        self.annotation_thread = threading.Thread(target=self.process_annotations)
        self.annotation_thread.daemon = True
        self.annotation_thread.start()
    
    def process_annotations(self):
        """Process annotations (runs in a thread)"""
        try:
            want_artifacts = self.artifact_check.isChecked()
            want_arousals = self.arousal_check.isChecked()
            want_stages = self.stage_check.isChecked()

            steps = plan_annotation_actions(want_artifacts, want_arousals,
                                            want_stages)

            if not steps:
                self.write_log("No annotation types selected - nothing to do.")
                QtCore.QMetaObject.invokeMethod(
                    self, "show_error",
                    QtCore.Qt.QueuedConnection,
                    QtCore.Q_ARG(str, "Select at least one annotation type "
                                      "(artefacts, arousals or sleep stages) "
                                      "before generating annotations.")
                )
                self._reset_annotation_controls()
                return

            if want_artifacts != want_arousals:
                self.write_log(
                    "Note: artefacts and arousals come from the same pass over "
                    "the recording's event list, so both are imported."
                )

            # Create annotations
            annotations = XLAnnotations(self.dataset, self.annot_file_path)

            warning = ""
            for method_name, description in steps:
                result = getattr(annotations, method_name)()

                # add_stages_from_header returns False - and prints its reason -
                # when the header carries no staging. process_all() throws that
                # answer away, which is how stage-less XML used to be written
                # without anyone being told, so the steps are run directly here.
                if method_name == ANNOTATION_STAGE_STEP[0] and result is False:
                    warning = ("XML written without sleep stages - staging is "
                               "missing from the EEG header. See the log for "
                               "the reason.")
                    self.write_log(f"WARNING: {warning}")
                else:
                    self.write_log(f"Processed {description}")

            self.write_log(f"Annotations saved to {self.annot_file_path}")

            # Handed to finish_annotations for the excluded-type counts.
            # Not assigned to self.annotations: this object was built for
            # writing; every Run reads the saved file afresh.
            self._annot_for_counts = annotations

            # Update UI in main thread
            QtCore.QMetaObject.invokeMethod(
                self, "finish_annotations",
                QtCore.Qt.QueuedConnection,
                QtCore.Q_ARG(str, warning)
            )

        except Exception as e:
            self.write_log(f"Error generating annotations: {str(e)}")
            QtCore.QMetaObject.invokeMethod(
                self, "show_error",
                QtCore.Qt.QueuedConnection,
                QtCore.Q_ARG(str, f"Failed to generate annotations: {str(e)}")
            )

            self._reset_annotation_controls()

    def _reset_annotation_controls(self):
        """Re-enable the annotation tab from a worker thread after a failure."""
        QtCore.QMetaObject.invokeMethod(
            self.generate_annot_btn, "setEnabled",
            QtCore.Qt.QueuedConnection,
            QtCore.Q_ARG(bool, True)
        )

        QtCore.QMetaObject.invokeMethod(
            self.progress, "setVisible",
            QtCore.Qt.QueuedConnection,
            QtCore.Q_ARG(bool, False)
        )

    @QtCore.pyqtSlot()
    @QtCore.pyqtSlot(str)
    def finish_annotations(self, warning=""):
        """Finish annotation generation.

        Parameters
        ----------
        warning : str, optional
            Non-fatal problem to surface. Empty string means the run was
            clean. The zero-argument overload is kept so existing callers
            (and any queued invocation without an argument) still work.
        """
        self.generate_annot_btn.setEnabled(True)
        self.view_annot_btn.setEnabled(True)
        self.progress.setVisible(False)
        # The file just changed, so the counts did too, and any parse of it
        # held from before is stale.
        self._reject_count_annot = None
        self.annotations = None
        self.refresh_reject_counts(getattr(self, '_annot_for_counts', None))

        if warning:
            self.statusBar().showMessage("Annotations generated with warnings")
            QMessageBox.warning(
                self, "Annotations generated with warnings",
                f"Annotations have been generated, but:\n\n{warning}"
            )
        else:
            self.statusBar().showMessage("Annotations generated successfully")
            QMessageBox.information(self, "Success", "Annotations have been generated successfully.")

    def view_annotation_file(self):
        """View the annotation file"""
        if not os.path.isfile(self.annot_file_path):
            QMessageBox.critical(self, "Error", "Annotation file doesn't exist.")
            return
        
        try:
            # Simple file viewer
            viewer = QtWidgets.QDialog(self)
            viewer.setWindowTitle(f"Annotation File: {os.path.basename(self.annot_file_path)}")
            viewer.resize(800, 600)
            
            layout = QVBoxLayout(viewer)
            
            text_area = QTextEdit()
            text_area.setReadOnly(True)
            layout.addWidget(text_area)
            
            with open(self.annot_file_path, 'r', encoding='utf-8') as f:
                content = f.read()
            
            text_area.setText(content)
            
            close_btn = QPushButton("Close")
            close_btn.clicked.connect(viewer.close)
            layout.addWidget(close_btn, alignment=QtCore.Qt.AlignRight)
            
            viewer.exec_()
        
        except Exception as e:
            QMessageBox.critical(self, "Error", f"Failed to open annotation file: {str(e)}")
    
    def detect_spindles_thread(self):
        """Start spindle detection in a separate thread"""
        if not self.dataset:
            QMessageBox.critical(self, "Error", "No dataset loaded. Please load a dataset first.")
            return
        # this recording's database, or no run (spec 4.7 item 1)
        if not self._db_run_gate():
            return
        
        # Check if annotation file exists
        if not os.path.isfile(self.annot_file_path):
            response = QMessageBox.question(
                self, "Annotation File Missing", 
                "No annotation file found. Would you like to generate annotations first?",
                QMessageBox.Yes | QMessageBox.No
            )
            if response == QMessageBox.Yes:
                self.tabs.setCurrentIndex(1)  # Switch to annotation tab
                return
            else:
                return
        
        # Get current parameter values from UI
        self.spindle_method = self.method_combo.currentText()
        self.min_freq = self.min_freq_spin.value()
        self.max_freq = self.max_freq_spin.value()
        self.min_duration = self.min_dur_spin.value()
        self.max_duration = self.max_dur_spin.value()
        
        # Get method-specific parameters. Spinboxes use .value(); combos
        # (e.g. CIRUS filter_mode) use .currentText().
        method_params = {}
        if hasattr(self, 'spindle_param_widgets'):
            for param, widget in self.spindle_param_widgets.items():
                if isinstance(widget, QComboBox):
                    method_params[param] = widget.currentText()
                else:
                    method_params[param] = widget.value()
        
        # Check if channels are selected
        if not self.selected_channels:
            QMessageBox.critical(self, "Error", "No channels selected. Please select at least one channel.")
            return
        self._log_non_eeg_selection(self.selected_channels)

        
        # Get selected sleep stages
        selected_stages = [stage for stage, check in self.stage_checks.items() if check.isChecked()]
        if not selected_stages:
            QMessageBox.critical(self, "Error", "No sleep stages selected. Please select at least one stage.")
            return

        # runs of this scope under another exclusion set: ask first
        if self._exclusion_gate('spindle', self.spindle_method,
                                (self.min_freq, self.max_freq)) is None:
            return

        annot = self._fresh_annotations()
        if annot is None:
            return
        go, replace = self._scoring_gate(
            'spindle', self.spindle_method, (self.min_freq, self.max_freq),
            selected_stages, self.selected_channels,
            self.selected_reject_types(), annotations=annot)
        if not go:
            return
        self._spindle_run_annotations = annot
        self._spindle_replace_channels = list(replace) if replace else None

        self.statusBar().showMessage(
            self._replace_status('spindle', self.spindle_method, replace)
            or "Detecting spindles...")
        self.progress.setVisible(True)
        self.progress.setRange(0, 0)  # Indeterminate progress
        
        # Disable button
        self.detect_btn.setEnabled(False)
        
        # Log
        self.write_log("Starting spindle detection...")
        self.write_log(f"Method: {self.spindle_method}")
        self.write_log(f"Frequency range: {self.min_freq}-{self.max_freq} Hz")
        self.write_log(f"Duration range: {self.min_duration}-{self.max_duration} seconds")        

        for param, value in method_params.items():
            self.write_log(f"Parameter {param}: {value}")


        # Get signal inversion setting
        invert_signal = self.invert_signal_check.isChecked()
        
        # Log the inversion setting
        self.write_log(f"Signal inversion: {'Enabled' if invert_signal else 'Disabled'}")
    

        # Read the exclusion set here, on the GUI thread, and hand it to the
        # worker: the same reading then drives detection, the density
        # denominator, the stored scope and the summary.
        spindle_reject_types = self.selected_reject_types()
        self._log_excluding(spindle_reject_types)

        # Start thread
        self.spindle_thread = threading.Thread(target=self.detect_spindles, 
                                          args=(selected_stages, method_params,
                                                invert_signal,
                                                spindle_reject_types))
        self.spindle_thread.daemon = True
        self.spindle_thread.start()
    
    def detect_spindles(self, selected_stages, method_params=None,
                        invert_signal=False, reject_types=None):
        """Detect spindles (runs in a thread).

        Parameters
        ----------
        selected_stages : list of str
            Sleep stages to search.
        method_params : dict or None, optional
            Method-specific detector parameters read off the tab.
        invert_signal : bool, optional
            Whether to detect on inverted polarity. Default ``False``.
        reject_types : list of str or None, optional
            The excluded event types, read on the GUI thread by the caller.
            Default ``None`` falls back to :meth:`ticked_reject_types`, the
            GUI-thread snapshot, so even an unused entry point cannot read a
            widget from this thread.
        """
        try:
            self.ensure_gui_log_handler()
            # Open the dataset and annotation for spindle detection
            data = self.dataset
            
            annot = self._run_annotations('_spindle_run_annotations')

            # Create spindle results directory
            json_dir = os.path.join(self.output_dir, "wonambi", "spindle_results")
            if not os.path.exists(json_dir):
                os.makedirs(json_dir)
                self.write_log(f"Created directory: {json_dir}")
            
            event_processor = ParalEvents(dataset=data, annotations=annot,
                                          log_level=logging.INFO, log_file=None)

            # Get frequency range
            freq_range = (self.min_freq, self.max_freq)
            
            # Get duration range
            duration_range = (self.min_duration, self.max_duration)
            
            self.write_log(f"Detecting spindles using {self.spindle_method} method")
            self.write_log(f"Frequency range: {freq_range[0]}-{freq_range[1]} Hz")
            self.write_log(f"Duration range: {duration_range[0]}-{duration_range[1]} seconds")
            self.write_log(f"Selected channels: {len(self.selected_channels)} channels")
            self.write_log(f"Selected stages: {', '.join(selected_stages)}")
            
            # Create custom params to pass to detect_spindles
            custom_params = {}
            if method_params:
                # Map widget parameter names to detector parameter names
                param_mapping = {
                    # Moelle2011
                    "det_thresh": "det_thresh",
                    "rms_dur": "moving_rms",
                    
                    # Ferrarelli2007
                    "sel_thresh": "sel_thresh",
                    
                    # Wamsley2012
                    "wavelet_sd": {"det_wavelet": {"sd": None}},
                    "wavelet_dur": {"det_wavelet": {"dur": None}},
                    
                    # Ray2015
                    "zscore_dur": {"zscore": {"dur": None}},
                    
                    # Lacourse2018
                    "abs_thresh": "abs_pow_thresh",
                    "rel_thresh": "rel_pow_thresh",
                    "covar_thresh": "covar_thresh",
                    "corr_thresh": "corr_thresh",
                    "window_dur": {"windowing": {"dur": None},
                                "moving_ms": {"dur": None},
                                "moving_power_ratio": {"dur": None},
                                "moving_covar": {"dur": None},
                                "moving_sd": {"dur": None}},
                    # CIRUS — det_thresh / sel_thresh already mapped above
                    "filter_mode": "filter_mode",
                }
                
                for param, value in method_params.items():
                    if param in param_mapping:
                        mapping = param_mapping[param]
                        if isinstance(mapping, str):
                            # Simple mapping
                            custom_params[mapping] = value
                        elif isinstance(mapping, dict):
                            # Nested parameter
                            for parent_key, nested in mapping.items():
                                if parent_key not in custom_params:
                                    custom_params[parent_key] = {}
                                if nested is None:
                                    # Direct value assignment
                                    custom_params[parent_key] = value
                                else:
                                    # Nested dictionary
                                    for nested_key, _ in nested.items():
                                        if isinstance(custom_params[parent_key], dict):
                                            custom_params[parent_key][nested_key] = value

             # Add polarity parameter
            polar = 'opposite' if invert_signal else 'normal'

            # Read once, then use that reading for the detection, the density
            # denominator and the summary alike, so the three cannot disagree
            # (and a checkbox toggled mid-run cannot change the meaning of a
            # run that is already going).
            # ticked_reject_types(), never selected_reject_types(): this runs
            # on the worker thread, and the fallback must not read live
            # QCheckBox state off the GUI thread even though no caller uses it
            # today.
            reject_types = (list(reject_types) if reject_types is not None
                            else self.ticked_reject_types())

            # See the slow wave path for why the database is resolved before
            # detection rather than after it.
            db_path = self.run_db_path()
            subject = self.resolve_subject()
            self.write_log(
                f"Spindle rows will be keyed under subject '{subject}'")

            runs_before = self.db_run_ids(db_path, 'spindle',
                                          self.spindle_method)

            # the channels the user agreed to replace (scoring changed)
            replace = getattr(self, '_spindle_replace_channels', None)
            replace_kwargs = ({'replace_channels': list(replace)}
                              if replace else {})

            # Detect spindles. write_db is left at its default (None = the
            # database), so no per-channel JSON is written.
            spindles = event_processor.detect_spindles(
                method=self.spindle_method,
                chan=self.selected_channels,
                frequency=freq_range,
                duration=duration_range,
                stage=selected_stages,
                # reject_types= ONLY. The two deprecated booleans are still
                # accepted by the library; passing both is how they silently
                # disagree.
                reject_types=reject_types,
                cat=(1, 1, 1, 0),  # concatenate within and between stages, cycles separate
                polar=polar,
                save_to_annotations=False,
                json_dir=json_dir,
                db_path=db_path,
                subject=subject,
                **replace_kwargs,
                **custom_params
            )
            self.log_review_carryover(event_processor,
                                      replace_kwargs.get('replace_channels'))
            spindle_count = self.log_event_count("Spindle", spindles)

            # The method is used UNESCAPED for every database query, which is
            # how the detector stores it in events.method.
            runs_after = self.db_run_ids(db_path, 'spindle',
                                         self.spindle_method)
            new_runs = (None if runs_before is None or runs_after is None
                        else runs_after - runs_before)
            if not new_runs:
                self.write_log(
                    "Could not identify this run's own database run id, so the "
                    "counts below cover every run stored for this method, band "
                    "and stage set - not only this one.")
            spindle_rows, spindle_channels = self.count_db_events(
                db_path, 'spindle', self.spindle_method, freq_range,
                selected_stages, run_ids=new_runs)

            spindle_coverage = self.verify_db_channels(
                "Spindle", db_path, 'spindle', self.spindle_method,
                self.selected_channels, freq_range, selected_stages)

            self.report_db_density(
                "Spindle", db_path, 'spindle', self.spindle_method, freq_range,
                selected_stages, subject, reject_types)

            self.remember_run_scope(
                "Spindle", db_path=db_path, event_type='spindle',
                method=self.spindle_method, frequency=freq_range,
                stage=list(selected_stages), subject=subject,
                reject_types=list(reject_types),
                out_dir=json_dir)

            self.log_run_outcome("Spindle", db_path, spindle_count,
                                 spindle_rows, spindle_channels,
                                 spindle_coverage)
            
            # Save detection summary
            try:
                # Prepare parameters summary
                parameters_summary = {
                    'method': self.spindle_method,
                    'frequency_range': freq_range,
                    'duration_range': duration_range,
                    'channels': self.selected_channels,
                    'stages': selected_stages,
                    'polar': polar,
                    'reject_types': list(reject_types),
                    'method_specific_parameters': method_params if 'method_params' in locals() else {}
                }
                
                # The database is where the results are; detection writes no CSV.
                results_summary = {
                    'total_spindles_detected': len(spindles) if 'spindles' in locals() else 0,
                    'channels_requested': len(self.selected_channels),
                    'channels_in_database': spindle_channels,
                    'events_written_to_database': spindle_rows,
                    'database_file': db_path,
                    'subject': subject,
                    'channels_missing_from_database': (
                        (spindle_coverage or {}).get('missing') or []),
                }
                
                # Save detection summary
                event_processor.save_detection_summary(
                    output_dir=json_dir,
                    method=self.spindle_method,
                    parameters=parameters_summary,
                    results_summary=results_summary
                )
                
            except Exception as e:
                self.write_log(f"Note: Could not save detection summary: {e}")    

            # Update UI in main thread
            QtCore.QMetaObject.invokeMethod(
                self, "finish_spindle_detection", 
                QtCore.Qt.QueuedConnection
            )
        
        except Exception as e:
            if not self._exclusion_backstop(e, 'spindle',
                                            self.spindle_method):
                self.write_log(f"Error detecting spindles: {str(e)}")
                QtCore.QMetaObject.invokeMethod(
                    self, "show_error",
                    QtCore.Qt.QueuedConnection,
                    QtCore.Q_ARG(str, f"Failed to detect spindles: {str(e)}")
                )
            
            # Re-enable button in main thread
            QtCore.QMetaObject.invokeMethod(
                self.detect_btn, "setEnabled", 
                QtCore.Qt.QueuedConnection,
                QtCore.Q_ARG(bool, True)
            )
            
            QtCore.QMetaObject.invokeMethod(
                self.progress, "setVisible", 
                QtCore.Qt.QueuedConnection,
                QtCore.Q_ARG(bool, False)
            )
    

    @QtCore.pyqtSlot()
    def finish_sw_detection(self):
        """Finish slow wave detection"""
        self.detect_sw_btn.setEnabled(True)
        self.view_sw_results_btn.setEnabled(True)
        self.progress.setVisible(False)
        self.statusBar().showMessage("Slow wave detection completed")
        self.show_run_finished_dialog("Slow wave")
        # Update PAC detection methods
        self.populate_detection_methods()

    @QtCore.pyqtSlot()
    def finish_spindle_detection(self):
        """Finish spindle detection"""
        self.detect_btn.setEnabled(True)
        self.view_results_btn.setEnabled(True)
        self.progress.setVisible(False)
        self.statusBar().showMessage("Spindle detection completed")
        self.show_run_finished_dialog("Spindle")
        self.populate_detection_methods()

    
    def view_spindle_results(self):
        """View spindle detection results"""
        json_dir = os.path.join(self.output_dir, "wonambi", "spindle_results")
        
        if not os.path.isdir(json_dir):
            QMessageBox.critical(self, "Error", "Spindle results directory doesn't exist.")
            return

        # Get list of CSV files
        csv_files = [f for f in os.listdir(json_dir) if f.endswith('.csv')]

        if not csv_files:
            QMessageBox.information(self, "No CSV files", self._no_csv_message())
            return
        
        # Create file viewer dialog
        viewer = QtWidgets.QDialog(self)
        viewer.setWindowTitle("Spindle Detection Results")
        viewer.resize(800, 600)
        
        layout = QVBoxLayout(viewer)
        
        # File selection
        file_layout = QHBoxLayout()
        file_layout.addWidget(QLabel("Select Result File:"))
        
        file_combo = QComboBox()
        file_combo.addItems(csv_files)
        file_layout.addWidget(file_combo, 1)
        
        layout.addLayout(file_layout)
        
        # Text area
        text_area = QTextEdit()
        text_area.setReadOnly(True)
        layout.addWidget(text_area)
        
        # Load function
        def load_file():
            selected_file = file_combo.currentText()
            if selected_file:
                try:
                    file_path = os.path.join(json_dir, selected_file)
                    with open(file_path, 'r', encoding='utf-8') as f:
                        content = f.read()
                    
                    text_area.setText(content)
                except Exception as e:
                    QMessageBox.critical(viewer, "Error", f"Failed to load file: {str(e)}")
        
        # Load button
        load_btn = QPushButton("Load")
        load_btn.clicked.connect(load_file)
        file_layout.addWidget(load_btn)
        
        # Close button
        close_btn = QPushButton("Close")
        close_btn.clicked.connect(viewer.close)
        layout.addWidget(close_btn, alignment=QtCore.Qt.AlignRight)
        
        # Load the first file by default
        file_combo.setCurrentIndex(0)
        load_file()
        
        viewer.exec_()


    def view_sw_results(self):
        """View slow wave detection results"""
        json_dir = os.path.join(self.output_dir, "wonambi", "sw_results")
        
        if not os.path.isdir(json_dir):
            QMessageBox.critical(self, "Error", "Slow wave results directory doesn't exist.")
            return

        # Get list of CSV files
        csv_files = [f for f in os.listdir(json_dir) if f.endswith('.csv')]

        if not csv_files:
            QMessageBox.information(self, "No CSV files", self._no_csv_message())
            return
        
        # Create file viewer dialog
        viewer = QtWidgets.QDialog(self)
        viewer.setWindowTitle("Slow Wave Detection Results")
        viewer.resize(800, 600)
        
        layout = QVBoxLayout(viewer)
        
        # File selection
        file_layout = QHBoxLayout()
        file_layout.addWidget(QLabel("Select Result File:"))
        
        file_combo = QComboBox()
        file_combo.addItems(csv_files)
        file_layout.addWidget(file_combo, 1)
        
        layout.addLayout(file_layout)
        
        # Text area
        text_area = QTextEdit()
        text_area.setReadOnly(True)
        layout.addWidget(text_area)
        
        # Load function
        def load_file():
            selected_file = file_combo.currentText()
            if selected_file:
                try:
                    file_path = os.path.join(json_dir, selected_file)
                    with open(file_path, 'r', encoding='utf-8') as f:
                        content = f.read()
                    
                    text_area.setText(content)
                except Exception as e:
                    QMessageBox.critical(viewer, "Error", f"Failed to load file: {str(e)}")
        
        # Load button
        load_btn = QPushButton("Load")
        load_btn.clicked.connect(load_file)
        file_layout.addWidget(load_btn)
        
        # Close button
        close_btn = QPushButton("Close")
        close_btn.clicked.connect(viewer.close)
        layout.addWidget(close_btn, alignment=QtCore.Qt.AlignRight)
        
        # Load the first file by default
        file_combo.setCurrentIndex(0)
        load_file()
        
        viewer.exec_()


    def launch_event_review(self):
            """Launch the event review GUI as a separate window"""
            try:
                # Import from the frontend package (using relative import since we're in the same package)
                from .eeg_eventview import EventReviewInterface
                
                # Create and show the event review window
                self.review_window = EventReviewInterface()
                
                # Pre-populate with current data if available
                if self.data_file_path:
                    self.review_window.eeg_file_edit.setText(self.data_file_path)
                if self.annot_file_path:
                    self.review_window.annot_file_edit.setText(self.annot_file_path)
                
                # Look for database files in the output directory
                if self.output_dir:
                    import glob
                    db_files = glob.glob(os.path.join(self.output_dir, "wonambi", "**", "*.db"), recursive=True)
                    if db_files:
                        # Use the most recent database file
                        latest_db = max(db_files, key=os.path.getmtime)
                        self.review_window.db_file_edit.setText(latest_db)
                
                self.review_window.show()
                self.write_log("Launched Event Review GUI")
                
            except ImportError as e:
                QMessageBox.critical(self, "Error", f"Could not launch Event Review: {e}")
                self.write_log(f"Event Review not available: {e}")
            except Exception as e:
                QMessageBox.critical(self, "Error", f"Error launching Event Review: {e}")
                self.write_log(f"Error launching Event Review: {e}")


    # ------------------------------------------------------------------
    # Database-era run plumbing
    #
    # Detection writes straight into neural_events.db and no longer produces
    # per-channel JSON, so there is no CSV to export, no CSV to import, and
    # nothing on the filesystem to fingerprint. What replaces that chain is:
    # resolve the target before detecting, then read the database back
    # afterwards and report what is actually in it.
    # ------------------------------------------------------------------

    DB_FILENAME = "neural_events.db"

    def run_db_path(self):
        """Resolve, and log, the database a detection run will write to.

        ``resolve_db_target`` raises rather than downgrading an unwritable
        target to a no-op, and it is called here - before any channel is
        detected - so an unusable output directory costs a dialog rather than
        an hour of detection whose results have nowhere to go.

        The database is named after the recording (``<stem>_neural_events.db``)
        unless the folder already holds ``neural_events.db``. The identity
        check is repeated here, and a database of another recording raises:
        the Run handlers check first on the GUI thread (``_db_run_gate``) and
        show the dialog, so this raise is only the fallback.

        Returns
        -------
        str
            Absolute path of the database file.

        Raises
        ------
        ValueError
            When no database can be written, or the folder holds another
            recording's database (or two for this one).
        """
        stale = self._unloaded_data_file()
        if stale:
            raise ValueError(
                f"The EEG Data File ({stale}) is not the loaded recording "
                f"({self._loaded_path()}). Click Load Data first.")
        state = self.db_identity_state()
        if state['kind'] in ('mismatch', 'both_names', 'error'):
            raise ValueError(state['message'])
        folder = self._wonambi_dir()
        os.makedirs(folder, exist_ok=True)
        db_path = resolve_db_target(db_path=folder,
                                    recording=self._loaded_path())
        self.write_log(f"Results for this run go to the database: {db_path}")
        return db_path

    # ---- database naming and recording identity (4.7) --------------------
    def _wonambi_dir(self):
        return os.path.join(self.output_dir or "", "wonambi")

    def _loaded_path(self):
        """Path of the recording the loaded dataset came from: captured when
        the load succeeded, else the dataset's ``filename``, else (a dataset
        that names no file) the EEG Data File path. ``None`` with nothing."""
        ds = getattr(self, 'dataset', None)
        p = getattr(self, 'loaded_data_path', None) if ds else None
        if not p and ds is not None:
            fn = getattr(ds, 'filename', None)
            p = str(fn) if isinstance(fn, (str, os.PathLike)) and fn else None
        return p or (getattr(self, 'data_file_path', None) or None)

    def _unloaded_data_file(self):
        """The EEG Data File (attribute or box) when it names another file
        than the loaded recording -- browsed or typed but not loaded --
        else ``None``. Detection would run on the loaded dataset, so its
        events must not go to the other file's database."""
        ds = getattr(self, 'dataset', None)
        if not ds:
            return None
        loaded = getattr(self, 'loaded_data_path', None)
        if not loaded:
            fn = getattr(ds, 'filename', None)
            loaded = str(fn) if isinstance(fn, (str, os.PathLike)) and fn \
                else None
        if not loaded:
            return None

        def norm(x):
            return os.path.normcase(os.path.abspath(os.path.expanduser(
                str(x).strip())))
        edit = getattr(self, 'data_file_edit', None)
        for cand in (getattr(self, 'data_file_path', None),
                     edit.text() if edit is not None else None):
            if cand and str(cand).strip() and norm(cand) != norm(loaded):
                return str(cand).strip()
        return None

    def _current_identity(self):
        """Identity of the loaded recording (dataset header, file name from
        the path), or ``None`` when nothing is loaded or the library is
        older than 4.7."""
        if recording_identity is None or not getattr(self, 'dataset', None):
            return None
        try:
            ident = recording_identity(self.dataset)
        except Exception:
            return None
        loaded = self._loaded_path()
        if loaded:
            ident['recording_file'] = os.path.basename(loaded)
        return ident

    def db_identity_state(self):
        """Which database this recording's runs use, and whether it is this
        recording's. Read-only: never creates a folder or writes ``db_meta``.

        Returns
        -------
        dict
            ``kind``: ``'new'`` (no database yet), ``'legacy'`` (no identity
            stored), ``'ok'``, ``'soft'`` (only name or start time differ),
            ``'mismatch'`` (length or rate differ), ``'both_names'``
            (folder holds two databases for this recording) or ``'error'``.
            Other recordings' named databases in the same folder are not a
            conflict: each recording has its own. ``path``
            (database path or ``None``); ``message`` (plain-text reason for a
            blocked state); plus ``stored`` / ``current`` identities and
            ``mismatches`` or ``existing`` where they apply.
        """
        folder = self._wonambi_dir()
        rec = self._loaded_path()
        out = {'kind': 'new', 'path': None, 'message': ''}
        try:
            if os.path.isdir(folder):
                path = resolve_db_target(db_path=folder, recording=rec)
            elif rec and db_name_for is not None:
                path = os.path.join(os.path.abspath(folder), db_name_for(rec))
            else:
                path = os.path.join(os.path.abspath(folder), self.DB_FILENAME)
        except Exception as e:
            if DatabaseFolderConflict is not None and \
                    isinstance(e, DatabaseFolderConflict):
                # the only conflict left: neural_events.db and this
                # recording's <stem>_neural_events.db in one folder
                # (.reason 'both_names'; absent on an older library)
                if getattr(e, 'reason', 'both_names') == 'both_names':
                    existing = list(getattr(e, 'existing', []) or [])
                    names = sorted(set(existing) | {self.DB_FILENAME})
                    out.update(kind='both_names', existing=names, message=(
                        f"{folder} holds two databases for this recording "
                        f"({', '.join(names)}). Keep one of them."))
                    return out
            out.update(kind='error', message=str(e))
            return out
            out.update(kind='error', message=str(e))
            return out
        out['path'] = path
        if not os.path.isfile(path):
            return out
        out['kind'] = 'legacy'
        if stored_recording_identity is None:
            return out
        try:
            conn = connect_events_db(path)
            try:
                stored = stored_recording_identity(conn)
                current = self._current_identity()
                mism = (check_recording_identity(conn, current)
                        if stored and current else [])
            finally:
                conn.close()
        except Exception as e:
            self.write_log(f"Could not read the recording identity of {path}: {e}")
            return out
        if not stored:
            return out
        out.update(stored=stored, current=current, mismatches=mism)
        if any(m['fatal'] for m in mism):
            out.update(kind='mismatch', message=(
                f"{path} was built from "
                f"{fmt_recording(stored.get('recording_file'), stored.get('recording_n_samples'), stored.get('recording_s_freq'))}"
                f"; this recording is "
                f"{fmt_recording(current.get('recording_file'), current.get('recording_n_samples'), current.get('recording_s_freq'))}"
                f". Its events cannot be added to that database. Choose the "
                f"output folder that belongs to this recording."))
        elif mism:
            out['kind'] = 'soft'
        else:
            out['kind'] = 'ok'
        return out

    def check_db_identity(self, context='load'):
        """Run the identity check and tell the user.

        ``context`` is ``'load'`` (after the dataset loaded), ``'output'``
        (the Output Directory changed) or ``'run'`` (a Run button). Sets
        ``self.db_blocked``. Returns True when runs are blocked.
        """
        stale = self._unloaded_data_file()
        if stale:
            self.db_blocked = True
            loaded = self._loaded_path() or ''
            self.statusBar().showMessage(DATA_NOT_LOADED_STATUS)
            self.write_log(DATA_NOT_LOADED_LOG.format(box_path=stale,
                                                      loaded_path=loaded))
            if context == 'run':
                box = QMessageBox(self)
                box.setIcon(QMessageBox.Warning)
                box.setWindowTitle(DATA_NOT_LOADED_TITLE)
                box.setText(DATA_NOT_LOADED_TEXT)
                box.setInformativeText(DATA_NOT_LOADED_INFO.format(
                    loaded_basename=os.path.basename(loaded),
                    box_basename=os.path.basename(stale)))
                box.setDetailedText(f"Loaded: {_native(loaded)}\n"
                                    f"EEG Data File: {_native(stale)}")
                close = box.addButton(DB_CLOSE, QMessageBox.RejectRole)
                box.setDefaultButton(close)
                box.setEscapeButton(close)
                _min_width(box)
                self._exec_box(box)
            return True
        state = self.db_identity_state()
        kind = state['kind']
        blocked = kind in ('mismatch', 'both_names')
        self.db_blocked = blocked
        path = state.get('path')
        if blocked:
            status = DB_BOTH_STATUS if kind == 'both_names' else DB_BLOCKED_STATUS
            self.statusBar().showMessage(status)
            if kind == 'both_names':
                self.write_log(DB_BOTH_LOG.format(
                    wonambi_dir=_native(os.path.abspath(self._wonambi_dir())),
                    set_path=_native(self._loaded_path() or ''),
                    names=', '.join(state.get('existing') or [])))
            else:
                self.write_log(
                    f"Blocked: database {path or self._wonambi_dir()} does not "
                    f"belong to the recording {self._loaded_path()}. "
                    f"{state['message']}")
            self._show_db_identity_dialog(state)
            # a Run never starts from here, even when a new folder was just
            # chosen: the user clicks Run again on the folder they now see
            return True if context == 'run' else bool(self.db_blocked)
        if kind == 'soft':
            stored, cur = state['stored'], state['current']
            keys = {m['key'] for m in state['mismatches']}
            start_diff = 'recording_start_time' in keys
            note = DB_SOFT_NOTE.format(
                stored_name=stored.get('recording_file') or 'unknown file',
                stored_start=(f", start time {stored.get('recording_start_time')}"
                              if start_diff else ''),
                set_basename=os.path.basename(self._loaded_path() or '')
                or 'unknown file',
                start=(f", start time {cur.get('recording_start_time')}"
                       if start_diff else ''))
            self.write_log_once('db_identity', note)
            self.statusBar().showMessage(note, 10000)
        elif kind == 'new' and path:
            self.write_log_once('db_identity', DB_NEW_LOG.format(path=path))
        elif kind in ('legacy', 'ok') and context == 'load':
            self.write_log(DB_FOUND_LOG.format(path=path))
        elif kind == 'error' and context != 'load':
            self.write_log(state['message'])
        return False

    def _show_db_identity_dialog(self, state):
        """Spec 1a dialog (another recording's database) or the
        two-databases dialog. ``Choose output folder…`` re-runs the check on
        the new folder (the EEG stays loaded); ``Show folder`` opens it."""
        kind = state['kind']
        box = QMessageBox(self)
        box.setIcon(QMessageBox.Warning)
        path = state.get('path')
        set_path = self._loaded_path() or ''
        set_base = os.path.basename(set_path) or 'unknown file'
        if kind == 'mismatch':
            stored, cur = state['stored'], state['current']
            box.setWindowTitle(DB_OTHER_TITLE)
            box.setText(DB_MISMATCH_TEXT)
            box.setInformativeText(DB_MISMATCH_INFO.format(
                db_basename=os.path.basename(path),
                stored=fmt_recording(stored.get('recording_file'),
                                     stored.get('recording_n_samples'),
                                     stored.get('recording_s_freq')),
                current=fmt_recording(set_base,
                                      cur.get('recording_n_samples'),
                                      cur.get('recording_s_freq'))))
            box.setDetailedText(f"Database: {_native(path)}\n"
                                f"Recording: {_native(set_path)}")
        else:
            box.setWindowTitle(DB_BOTH_TITLE)
            box.setText(DB_BOTH_TEXT)
            box.setInformativeText(DB_BOTH_INFO.format(
                names=', '.join(state.get('existing') or [])))
            box.setDetailedText(
                "Folder: " + _native(os.path.abspath(self._wonambi_dir()))
                + f"\nRecording: {_native(set_path)}")
        if kind == 'both_names':
            # the folder is this recording's: the fix is inside it
            choose = box.addButton(DB_SHOW_FOLDER, QMessageBox.AcceptRole)
        else:
            choose = box.addButton(DB_CHOOSE_FOLDER, QMessageBox.AcceptRole)
        close = box.addButton(DB_CLOSE, QMessageBox.RejectRole)
        box.setDefaultButton(choose)
        box.setEscapeButton(close)
        _min_width(box)
        self._exec_box(box)
        if box.clickedButton() is not choose:
            return
        if kind == 'both_names':
            self._show_folder(os.path.abspath(self._wonambi_dir()))
        else:
            # browse_output_dir re-runs check_db_identity on a new folder
            self.browse_output_dir()

    def _show_folder(self, folder):
        """Open ``folder`` in Finder / Explorer; separate so tests can
        replace it."""
        QtGui.QDesktopServices.openUrl(QtCore.QUrl.fromLocalFile(folder))

    def _db_run_gate(self):
        """GUI-thread check every Run handler makes before starting its
        thread. Returns True when the run may start."""
        if not getattr(self, 'dataset', None):
            return True
        return not self.check_db_identity(context='run')

    # ---- scoring changed since a scope's events were detected (4.7) ------
    def _fresh_annotations(self):
        """Read the annotation file now, on the GUI thread, as the scoring
        for one run. Also kept as ``self.annotations`` (PAC and the
        excluded-type counts read it). ``None``, after an error dialog, when
        the file cannot be read.

        Read on every Run, never reused from an earlier one: a cached parse
        would detect a newly loaded recording with the previous one's
        staging, ignore a re-score or Generate Annotations, and hide a
        changed scoring from the scoring-changed check.
        """
        path = self.annot_file_path
        try:
            annot = CustomAnnotations(path)
        except Exception as e:
            self.write_log(f"Could not read the annotation file {path}: {e}")
            QMessageBox.critical(
                self, "Error",
                f"Could not read the annotation file "
                f"{os.path.basename(str(path or ''))}: {e}")
            return None
        self.annotations = annot
        self.write_log(f"Loaded annotation file: {path}")
        return annot

    def _run_annotations(self, attr):
        """The scoring the Run handler read for this run (worker thread);
        read from the file only when the worker is entered directly."""
        annot = getattr(self, attr, None)
        setattr(self, attr, None)
        if annot is None:
            annot = CustomAnnotations(self.annot_file_path)
            self.write_log(f"Loaded annotation file: {self.annot_file_path}")
        return annot

    def _stale_channels(self, event_type, method, frequency, stages,
                        channels, reject_types, annotations=None):
        """``(db_path, stale in this run, stale anywhere)`` for the scope, read
        on a read-only connection; ``(None, [], [])`` when there is nothing
        to compare (no database, no scoring file, an older library);
        ``(db_path, None, None)`` when another process holds the database
        (:meth:`_report_db_busy`, the run must not start)."""
        if stale_scoring_channels is None:
            return None, [], []
        annot = getattr(self, 'annot_file_path', None)
        if not annot or not os.path.isfile(annot):
            return None, [], []
        db_path = self._events_db_path()
        if not db_path or not os.path.isfile(db_path):
            return None, [], []
        lo, hi = (frequency or (None, None))[:2]
        try:
            # short busy timeout, as in _exclusion_gate: a held database
            # stops the run instead of freezing the GUI for 60 s per read
            conn = connect_events_db(db_path,
                                     timeout=GATE_BUSY_TIMEOUT_SECONDS)
            try:
                # the same scoring object the run will get (its active
                # rater), so both hash one rater; the file only when the
                # caller has none
                kw = (dict(annotations=annotations) if annotations is not None
                      else dict(annotation_file=annot))
                kw['reject_types'] = (list(reject_types)
                                      if reject_types is not None else None)
                run = stale_scoring_channels(conn, event_type, method, lo, hi,
                                             list(stages or []),
                                             channels=list(channels or []),
                                             **kw)
                everywhere = stale_scoring_channels(conn, event_type, method,
                                                    lo, hi, list(stages or []),
                                                    **kw)
            finally:
                conn.close()
        except sqlite3.OperationalError as e:
            if not is_sqlite_busy(e):
                self.write_log(f"Could not check whether the scoring changed "
                               f"since earlier runs ({e}).")
                return None, [], []
            self._report_db_busy(db_path)
            return db_path, None, None
        except Exception as e:
            # the library refuses the run itself if this check cannot run
            self.write_log(f"Could not check whether the scoring changed "
                           f"since earlier runs ({e}).")
            return None, [], []
        return db_path, list(run), list(everywhere)

    def _scoring_gate(self, event_type, method, frequency, stages, channels,
                      reject_types, annotations=None):
        """GUI-thread check before a run thread starts (spec R3.2).

        Returns
        -------
        tuple
            ``(go, replace_channels)``: ``(True, None)`` when no channel of
            the run holds events from another scoring; ``(True, channels)``
            when the user chose Replace and re-run; ``(False, None)`` on
            Cancel (nothing starts).
        """
        db_path, stale, everywhere = self._stale_channels(
            event_type, method, frequency, stages, channels, reject_types,
            annotations=annotations)
        if stale is None:               # database busy: already reported
            return False, None
        if not stale:
            return True, None
        n = len(stale)
        plural = EVENT_PLURAL.get(event_type, event_type)
        lo, hi = (frequency or (None, None))[:2]
        band = (f"{float(lo):g}\u2013{float(hi):g} Hz"
                if lo is not None and hi is not None else 'no band')
        stage_txt = '+'.join(str(x) for x in (stages or [])) or 'all'
        listed = stale[:SCORING_CHANGED_MAX_LISTED]
        chan_txt = ', '.join(listed)
        if n > len(listed):
            chan_txt += f" and {n - len(listed)} more"
        others = [c for c in everywhere if c not in set(stale)]
        others_line = ('' if not others else SCORING_CHANGED_OTHER_ONE
                       if len(others) == 1
                       else SCORING_CHANGED_OTHERS.format(k=len(others)))
        box = QMessageBox(self)
        box.setIcon(QMessageBox.Warning)
        box.setWindowTitle(SCORING_CHANGED_TITLE)
        box.setText(SCORING_CHANGED_TEXT.format(
            method=method, event_plural=plural, n_channels=n_channels(n)))
        box.setInformativeText(SCORING_CHANGED_INFO.format(
            event_plural=plural, method=method, band=band, stages=stage_txt,
            channels=chan_txt, others_line=others_line,
            these_channels=these_channels(n),
            db_basename=os.path.basename(db_path)))
        box.setDetailedText(f"Channels: {', '.join(stale)}\n"
                            f"Database: {_native(db_path)}")
        replace = box.addButton(SCORING_CHANGED_REPLACE,
                                QMessageBox.DestructiveRole)
        cancel = box.addButton(SCORING_CHANGED_CANCEL, QMessageBox.RejectRole)
        box.setDefaultButton(cancel)
        box.setEscapeButton(cancel)
        _min_width(box)
        self._exec_box(box)
        go = box.clickedButton() is replace
        self.write_log(SCORING_CHANGED_LOG.format(
            event_type=event_type, method=method, band=band, stages=stage_txt,
            n_channels=n_channels(n), channels_all=', '.join(stale),
            db_path=db_path,
            outcome='replacing them' if go else 'run cancelled'))
        if not go:
            self.statusBar().showMessage(SCORING_CHANGED_CANCEL_STATUS.format(
                n_channels=n_channels(n), method=method,
                event_plural=plural))
            return False, None
        return True, list(stale)

    def _replace_status(self, event_type, method, replace):
        """Status-bar text of a replace run, or ``None`` for a plain run."""
        if not replace:
            return None
        return SCORING_CHANGED_REPLACE_STATUS.format(
            method=method, event_plural=EVENT_PLURAL.get(event_type, event_type),
            n_channels=n_channels(len(replace)))

    def log_review_carryover(self, processor, replace):
        """After a replace run: how many review decisions moved to new
        events. Nothing when the run replaced nothing or the library gives
        no counts."""
        if not replace:
            return
        info = getattr(processor, 'last_review_carryover', None)
        if not isinstance(info, dict) or 'carried' not in info:
            return
        self.write_log(REVIEW_CARRYOVER_LOG.format(
            moved=info.get('carried', 0), kept=info.get('unmatched', 0)))

    def _events_db_path(self):
        """The database to read for this output folder, or ``None`` when the
        folder's database belongs to another recording (nothing is read from
        it). Read-only; may name a file that does not exist yet."""
        state = self.db_identity_state()
        if state['kind'] in ('mismatch', 'both_names', 'error'):
            return None
        return state['path']

    def db_run_ids(self, db_path, event_type, method):
        """The ``detection_runs`` ids already recorded for one scope.

        Snapshotted before detection and again after, so the difference names
        exactly the run that just happened. That matters for the closing
        report: ``events`` rows are upserted on a deterministic uuid5, so a
        scope-wide count cannot tell "this run wrote 12000 events" from "an
        earlier run left 12000 events and this one wrote none". Rows carry the
        run_id of whichever run last wrote them, so counting by the new run_id
        is the honest question.

        Parameters
        ----------
        db_path : str
            Database the run writes to. Need not exist yet.
        event_type : str
            ``'spindle'``, ``'slow_wave'`` or ``'k_complex'``.
        method : str
            Detection method as stored, UNESCAPED.

        Returns
        -------
        set of str or None
            The known run ids, and ``None`` when the database could not be read.
            A database file that does not exist yet returns an empty set, not
            ``None``: there are demonstrably no earlier runs, so the first run
            against a fresh output directory is identified exactly rather than
            warned about. ``None`` is reserved for "cannot tell" - an
            unreadable file, or one with no ``detection_runs`` table (a
            database predating the direct-write path) - and the caller then
            degrades to a scope-wide count and says so.
        """
        if not db_path:
            return None
        if not os.path.exists(db_path):
            return set()
        conn = None
        try:
            conn = connect_events_db(db_path)
            cur = conn.cursor()
            cur.execute("SELECT name FROM sqlite_master WHERE type='table' "
                        "AND name='detection_runs'")
            if cur.fetchone() is None:
                return None
            cur.execute("SELECT run_id FROM detection_runs "
                        "WHERE event_type = ? AND method = ?",
                        (str(event_type), str(method)))
            return {str(r[0]) for r in cur.fetchall()}
        except Exception:
            return None
        finally:
            if conn is not None:
                conn.close()

    def count_db_events(self, db_path, event_type, method, frequency,
                        stage_list, run_ids=None, so_overlap_only=False):
        """Count the rows a detection run left in ``events``.

        Parameters
        ----------
        db_path : str
            Database to read.
        event_type, method : str
            Scope of the run; `method` UNESCAPED, as stored.
        frequency : tuple of float
            Band ``(lo, hi)`` of the run.
        stage_list : list of str
            Stages the run was scoped to, as single stage labels.
            ``events.stage`` holds the *run's* stage set - a joint token such
            as ``'NREM2NREM3'`` for a two-stage run - so this list is resolved
            against the tokens actually stored rather than used as a literal
            ``IN`` filter. Filtering literally would match zero joint-token
            rows and report "0 events written" after a run that succeeded.
            Older databases holding one row per epoch stage still read
            correctly, because a per-epoch label is a one-component token.
        run_ids : set of str or None
            When given, restrict to these ``run_id`` values - the rows this run
            wrote. ``None`` counts the whole scope regardless of run, which
            over-reports after a re-run with a narrower channel set; callers
            pass ``None`` only when the run ids could not be determined, and
            say so in the log.

        Returns
        -------
        tuple of (int, int) or (None, None)
            ``(n_events, n_channels)``, or ``(None, None)`` when the database
            could not be read - which is reported as "cannot tell", never as
            zero.
        """
        if not db_path or not os.path.exists(db_path):
            return (None, None)
        where = ["event_type = ?", "method = ?"]
        params = [str(event_type), str(method)]
        if frequency is not None:
            where += ["freq_lower = ?", "freq_upper = ?"]
            params += [float(frequency[0]), float(frequency[1])]
        conn = None
        try:
            conn = connect_events_db(db_path)
            if stage_list:
                # Resolve against the tokens the database actually holds. An
                # empty result means nothing stored is inside the requested
                # set, which must match no rows - dropping the predicate here
                # would count the whole method/band scope instead.
                tokens = resolve_stage_tokens(conn, list(stage_list),
                                              where=list(where),
                                              params=list(params))
                if tokens:
                    where.append("stage IN (%s)"
                                 % ",".join("?" * len(tokens)))
                    params += [str(t) for t in tokens]
                else:
                    where.append("1 = 0")
            if run_ids:
                run_ids = sorted(run_ids)
                where.append("run_id IN (%s)" % ",".join("?" * len(run_ids)))
                params += run_ids
            if so_overlap_only:
                # DeltaZC waves inside a slow oscillation; a database without
                # the column holds none
                if 'so_overlap' not in {r[1] for r in conn.execute(
                        "PRAGMA table_info(events)")}:
                    return (0, 0)
                where.append("so_overlap = 1")
            cur = conn.cursor()
            cur.execute(
                "SELECT COUNT(*), COUNT(DISTINCT channel) FROM events "
                "WHERE " + " AND ".join(where), params)
            row = cur.fetchone()
        except Exception as e:
            self.write_log(
                f"Could not count events in {db_path}: {type(e).__name__}: {e}")
            return (None, None)
        finally:
            if conn is not None:
                conn.close()
        if row is None:
            return (0, 0)
        return (int(row[0] or 0), int(row[1] or 0))

    def verify_db_channels(self, label, db_path, event_type, method, channels,
                           frequency, stage_list):
        """Check every requested channel is accounted for in the database.

        Delegates to :func:`turtlewave_hdEEG.dbwrite.verify_channel_coverage`,
        which counts a channel as covered when it has events for the scope OR a
        ``processing_status`` row recording ``success = 1`` - so a channel that
        legitimately found nothing is not mistaken for one that crashed. The
        failures it reports are the partial-run case that a bare event count
        cannot see: 200 channels of 257 returning results still yields a large,
        healthy-looking total.

        Parameters
        ----------
        label : str
            Event name for the log lines, e.g. ``"Spindle"``.
        db_path : str
            Database the run wrote to.
        event_type, method : str
            Scope of the run; `method` UNESCAPED.
        channels : list of str
            Channels the run was asked to process.
        frequency : tuple of float
            Band ``(lo, hi)`` of the run.
        stage_list : list of str
            Stages of the run. Joined into the scope token the detectors write
            to ``processing_status`` (``"".join(stage)``), which is how all
            three processors key it.

        Returns
        -------
        dict or None
            The ``verify_channel_coverage`` result, or ``None`` when the check
            itself failed (reported, and treated by the caller as "unknown"
            rather than as success).
        """
        stage_key = "".join(str(s) for s in stage_list) if stage_list else "all"
        try:
            coverage = verify_channel_coverage(
                db_path, event_type, method, list(channels or []),
                frequency[0], frequency[1], stage_key)
        except Exception as e:
            self.write_log(
                f"Could not verify {label} channel coverage in {db_path}: "
                f"{type(e).__name__}: {e}. Treat the channel counts below as "
                f"unknown.")
            return None

        if not coverage.get('scoped_status', True):
            self.write_log(
                f"{label} coverage check ran against an unmigrated "
                f"processing_status table, so a status row from another method "
                f"or band cannot be told apart from this run's.")

        failed = coverage.get('failed') or []
        missing = coverage.get('missing') or []
        events_only = coverage.get('events_only') or []

        if failed:
            self.write_log(
                f"{label} channels that FAILED during detection "
                f"({len(failed)} of {coverage['requested']}): "
                f"{self._abbrev_channels(failed)}")
        silent = [c for c in missing if c not in set(failed)]
        if silent:
            self.write_log(
                f"{label} channels with neither events nor a completion record "
                f"({len(silent)} of {coverage['requested']}): "
                f"{self._abbrev_channels(silent)}")
        if events_only:
            self.write_log(
                f"{label}: {len(events_only)} channel(s) are counted as done on "
                f"the strength of stored events alone, with no completion "
                f"record for this exact stage scope. Those events may predate "
                f"this run.")
        return coverage

    @staticmethod
    def _abbrev_channels(channels, limit=12):
        """Join channel names for a log line, truncating a long list."""
        names = [str(c) for c in channels]
        if len(names) <= limit:
            return ", ".join(names)
        return ", ".join(names[:limit]) + f", ... (+{len(names) - limit} more)"

    def report_db_density(self, label, db_path, event_type, method, frequency,
                          stage_list, subject, reject_types):
        """Log per-stage density read back from the database.

        Replaces the JSON-reading ``export_*_density_to_csv`` exporters, which
        can no longer work: their input was the per-channel JSON detection no
        longer writes. :func:`turtlewave_hdEEG.density.event_density` is the
        single definition of density now - its denominator is the
        ``analysed_time`` row the run itself stored, i.e. the time the detector
        actually searched, not raw hypnogram time.

        ``missing='nan'`` is deliberate: a denominator that could not be stored
        is a reporting problem, and taking down the closing report of a
        detection run that otherwise succeeded would hide the more important
        news. The library warns, the density reads ``nan``, and the run is still
        reported.

        Parameters
        ----------
        label : str
            Event name for the log lines.
        db_path : str
            Database to read.
        event_type, method : str
            Scope of the run; `method` UNESCAPED.
        frequency : tuple of float
            Band ``(lo, hi)`` of the run.
        stage_list : list of str
            Stages of the run.
        subject : str
            Subject the ``analysed_time`` denominator is keyed under.
        reject_types : list of str
            The exclusion set of the run whose density this is. It selects the
            denominator row, so passing the run's own set is what keeps
            numerator and denominator on the same time base. A density is
            meaningless without it, so it is named in the header line.

        Returns
        -------
        pandas.DataFrame or None
            The density table, or ``None`` when it could not be computed.
        """
        reject_types = order_reject_types(reject_types)
        mask_text = reject_types_display(reject_types)

        # One note, above the block, when the number being reported was
        # computed over a different amount of sleep than a new run would be.
        # The number itself is correct for what it describes; the risk is only
        # in comparing it with something else - so this is never a block.
        ticked = self.ticked_reject_types()
        if set(reject_types) != set(ticked):
            self.write_log(
                f"Note: this density uses the exclusion set recorded for the "
                f"stored run ({mask_text}), not the set currently ticked on "
                f"the Setup tab ({reject_types_display(ticked)}). To compare "
                f"it with a new run, match the two sets.")

        try:
            df = event_density(
                db_path, event_type=event_type, method=method,
                stage=list(stage_list) if stage_list else None,
                freq_lower=frequency[0], freq_upper=frequency[1],
                subject=subject,
                reject_types=list(reject_types),
                missing='nan')
        except Exception as e:
            self.write_log(
                f"{label} density could not be computed from {db_path}: "
                f"{type(e).__name__}: {e}. The detected events are unaffected.")
            return None

        if df is None or not len(df):
            self.write_log(
                f"No {label} density to report: no stored events matched this "
                f"run's scope.")
            return df

        delta = is_delta_method(method)
        if delta:
            n_so, _ = self.count_db_events(db_path, event_type, method,
                                           frequency, stage_list,
                                           so_overlap_only=True)
            self.write_log(
                f"{label} density (events per minute of searched time, "
                f"excluding {mask_text}, and excluding {n_so or 0} waves "
                f"inside slow oscillations, from {db_path}):")
        else:
            self.write_log(
                f"{label} density (events per minute of searched time, "
                f"excluding {mask_text}, from {db_path}):")
        for stage_name, grp in df.groupby('stage', dropna=False):
            dens = grp['density_per_min'].dropna()
            minutes = grp['analysed_minutes'].dropna()
            if not len(dens):
                self.write_log(
                    f"    {stage_name}: {len(grp)} channel(s), "
                    f"{int(grp['n_events'].sum())} events, but no "
                    f"searched-time record for the exclusion set {mask_text}, "
                    f"so density is undefined for this stage. A run stored "
                    f"under a different exclusion set will not match; see the "
                    f"Log for the sets recorded in this database.")
                continue
            self.write_log(
                f"    {stage_name}: {len(grp)} channel(s), "
                f"{int(grp['n_events'].sum())} events over "
                f"{minutes.iloc[0]:.1f} searched min, "
                f"median {dens.median():.2f}/min "
                f"(range {dens.min():.2f}-{dens.max():.2f})")
        if delta:
            # the rule's own note; the library logs its P-rule line itself
            self.write_log(deltazc_rule_note(method))
        return df

    def remember_run_scope(self, label, **scope):
        """Store the scope of the last run so the CSV export can reuse it."""
        if getattr(self, '_last_run_scope', None) is None:
            self._last_run_scope = {}
        self._last_run_scope[label] = dict(scope)
        return self._last_run_scope[label]

    # ------------------------------------------------------------------
    # Explicit database -> CSV export
    #
    # Deliberately a button, not a side effect of detection. A CSV written
    # automatically after every run is a second copy of the results that goes
    # stale the moment anything is re-detected or a channel is dropped in
    # review, and the whole point of moving to one store of record was to stop
    # having two. Collaborators who need a flat file still get one, on request,
    # and it is dated from the database as it stands when they ask.
    # ------------------------------------------------------------------

    def _no_csv_message(self):
        """Explain an empty results directory instead of calling it an error.

        A results directory with no CSV in it used to mean detection had gone
        wrong. Since the database became the store of record it is the normal
        state, and reporting it as an error sends the reader looking for a
        failure that did not happen.
        """
        db_path = (self._events_db_path()
                   or os.path.join(self._wonambi_dir(), self.DB_FILENAME))
        return (
            "No CSV files here - and that is expected. Detection writes its "
            "results to the database:\n\n"
            f"{db_path}\n\n"
            "Use \"Export CSV\" on this tab to write a flat file from it, or "
            "open the Event Review GUI to inspect the events.")

    def db_scopes_for(self, db_path, event_type):
        """List the (method, band, stages) scopes stored for one event type.

        Parameters
        ----------
        db_path : str
            Database to read.
        event_type : str
            Event type to list scopes for.

        Returns
        -------
        list of dict
            One dict per scope with keys ``method``, ``frequency``, ``stage``
            and ``n_events``, ordered by method then band. Empty when there is
            nothing stored (or nothing readable).
        """
        if not db_path or not os.path.exists(db_path):
            return []
        conn = None
        try:
            conn = connect_events_db(db_path)
            cur = conn.cursor()
            cur.execute(
                "SELECT method, freq_lower, freq_upper, "
                "       GROUP_CONCAT(DISTINCT stage), COUNT(*) "
                "FROM events WHERE event_type = ? "
                "GROUP BY method, freq_lower, freq_upper "
                "ORDER BY method, freq_lower, freq_upper", (str(event_type),))
            rows = cur.fetchall()
        except Exception as e:
            self.write_log(
                f"Could not list stored scopes in {db_path}: "
                f"{type(e).__name__}: {e}")
            return []
        finally:
            if conn is not None:
                conn.close()

        scopes = []
        for method, lo, hi, stages, count in rows:
            stage_list = sorted(s for s in str(stages or '').split(',') if s)
            scopes.append({
                'method': str(method),
                'frequency': (float(lo), float(hi)),
                'stage': stage_list,
                'n_events': int(count or 0),
                # The exclusion set(s) detection_runs recorded for this scope.
                # Empty list = nothing recorded (a pre-4.4.0 database).
                'reject_sets': self.db_run_reject_sets(
                    db_path, event_type, method=str(method),
                    frequency=(float(lo), float(hi))),
            })
        return scopes

    def db_run_reject_sets(self, db_path, event_type, method=None,
                           frequency=None, recorded_only=False,
                           live_only=False, conn=None):
        """The exclusion set(s) ``detection_runs`` recorded for a scope.

        The reject set is part of a run's identity: a density computed under
        one set cannot be compared with a density computed under another,
        because the two cover different amounts of sleep. Reading it back is
        what lets the GUI stop assuming.

        Parameters
        ----------
        db_path : str
            Database to read.
        event_type : str
            Event type as stored.
        method : str or None, optional
            Method as stored, UNESCAPED. Default ``None`` (any).
        frequency : tuple of float or None, optional
            Band ``(lo, hi)`` to disambiguate a method run at two bands,
            matched against the band in ``params_json``. Runs whose params do
            not record a band are kept, since excluding them would lose the
            only record there is. Default ``None`` (no band filter).
        recorded_only : bool, optional
            Read only the ``reject_types`` column, the set the library's
            reject-set check compares (pre-4.4.0 booleans and a set kept only
            in ``params_json`` are skipped). Default ``False``.
        live_only : bool, optional
            Keep only runs whose ``run_id`` still appears on at least one
            event of the scope (``events`` matched on event type, method and,
            when given, band), so a run whose events were all replaced since
            no longer counts. Falls back to every run (the ``False``
            behaviour) when ``events`` has no ``run_id`` column or no event of
            the scope links to a run that yields a set. Default ``False``.
        conn : sqlite3.Connection or None, optional
            Read on this connection and leave it open. Default ``None`` opens
            and closes one.

        Returns
        -------
        list of list of str
            Distinct sets, each canonically ordered, ordered most-recent-run
            first. Empty when nothing is recorded, ``detection_runs`` is absent,
            or the database is unreadable - which the caller must treat as "not
            recorded", never as "rejected nothing".
        """
        if not db_path or not os.path.exists(db_path):
            return []
        own = conn is None
        try:
            if own:
                conn = connect_events_db(db_path)
            cur = conn.cursor()
            cur.execute("PRAGMA table_info(detection_runs)")
            columns = {r[1] for r in cur.fetchall()}
            if not columns:
                return []
            rt_col = ('reject_types' if 'reject_types' in columns else 'NULL')
            where = ["event_type = ?"]
            params = [str(event_type)]
            if method is not None:
                where.append("method = ?")
                params.append(str(method))
            id_col = 'run_id' if 'run_id' in columns else 'NULL'
            cur.execute(
                f"SELECT {rt_col}, reject_artifacts, reject_arousals, "
                f"       params_json, {id_col} "
                f"FROM detection_runs WHERE {' AND '.join(where)} "
                f"ORDER BY timestamp DESC", params)
            rows = cur.fetchall()
            live = (self._live_run_ids(cur, event_type, method, frequency)
                    if live_only else None)
        except Exception as e:
            self._log_reject_sets_unreadable(db_path, e)
            return []
        finally:
            if own and conn is not None:
                conn.close()

        found, found_live = [], []
        for rj_types, rj_a, rj_r, params_json, run_id in rows:
            params = {}
            if params_json:
                try:
                    params = json.loads(params_json)
                except Exception:
                    params = {}
            if frequency is not None:
                band = params.get('frequency')
                if band is not None and len(band) == 2:
                    try:
                        if (abs(float(band[0]) - float(frequency[0])) > 1e-6 or
                                abs(float(band[1]) - float(frequency[1])) > 1e-6):
                            continue
                    except (TypeError, ValueError):
                        pass
            if rj_types is not None and (rj_types or recorded_only):
                types = [t for t in str(rj_types).split(',') if t]
            elif recorded_only:
                continue
            elif isinstance(params.get('reject_types'), (list, tuple)):
                types = [str(t) for t in params['reject_types']]
            elif rj_a is not None or rj_r is not None:
                # Exact for a pre-4.4 run: those runs had two booleans and no
                # way to exclude anything else.
                types = ((['Artefact'] if rj_a else [])
                         + (['Arousal'] if rj_r else []))
            else:
                continue
            types = order_reject_types(types)
            if types not in found:
                found.append(types)
            if live and run_id in live and types not in found_live:
                found_live.append(types)
        return found_live or found

    @staticmethod
    def _live_run_ids(cur, event_type, method=None, frequency=None):
        """``run_id`` values still carried by events of the scope, or
        ``None`` when ``events`` has no ``run_id`` column."""
        cur.execute("PRAGMA table_info(events)")
        if 'run_id' not in {r[1] for r in cur.fetchall()}:
            return None
        where = ["event_type = ?", "run_id IS NOT NULL"]
        params = [str(event_type)]
        if method is not None:
            where.append("method = ?")
            params.append(str(method))
        if frequency is not None:
            where.append("ABS(freq_lower - ?) < 1e-6 AND "
                         "ABS(freq_upper - ?) < 1e-6")
            params += [float(frequency[0]), float(frequency[1])]
        cur.execute(f"SELECT DISTINCT run_id FROM events "
                    f"WHERE {' AND '.join(where)}", params)
        return {r[0] for r in cur.fetchall()}

    def export_scope_csv(self, label, event_type):
        """Write the events and density of one stored scope out as CSV.

        Uses this session's last run for `label` when there was one, and
        otherwise offers whatever scopes the database already holds - so the
        button works after restarting the GUI, or on a database somebody else
        produced.

        Two files are written: the events table
        (:func:`turtlewave_hdEEG.dbwrite.export_events_to_csv`, the same column
        shape the old parameters CSV had) and the per-channel density
        (:func:`turtlewave_hdEEG.density.event_density`). Both are named after
        the scope, and both paths are reported.

        Parameters
        ----------
        label : str
            The run label, e.g. ``"Spindle"``.
        event_type : str
            Event type as stored: ``'spindle'``, ``'slow_wave'``,
            ``'k_complex'``.
        """
        if not self.output_dir:
            QMessageBox.warning(self, "No output directory",
                                "Set an output directory first.")
            return

        scope = (getattr(self, '_last_run_scope', None) or {}).get(label)
        if scope is None:
            if not self._db_run_gate():
                return
            try:
                db_path = self.run_db_path()
            except ValueError as e:
                QMessageBox.critical(self, "No database", str(e))
                return
            scope = self._choose_db_scope(label, db_path, event_type)
            if scope is None:
                return

        db_path = scope['db_path']
        out_dir = scope.get('out_dir') or os.path.dirname(db_path)
        try:
            os.makedirs(out_dir, exist_ok=True)
        except OSError as e:
            QMessageBox.critical(self, "Export failed",
                                 f"Could not create {out_dir}: {e}")
            return

        method_str = str(scope['method']).replace('/', '_')
        freq_str = fmt_freq_token(scope['frequency'][0], scope['frequency'][1])
        # join_stage_token, not a raw ''.join: the canonical order is what the
        # detectors wrote into events.stage, so the exported filename cannot
        # drift from the token it describes when the stages arrive out of order.
        stages_str = join_stage_token(scope['stage']) if scope['stage'] else "all"
        base = f"{event_type}_{method_str}_{freq_str}_{stages_str}"
        events_csv = os.path.join(out_dir, f"{base}_events.csv")
        density_csv = os.path.join(out_dir, f"{base}_density.csv")

        # The exclusion set of the run being exported, NOT the ticked one: the
        # density in this file is that run's, and it is only comparable with
        # another run that excluded the same types.
        scope_reject_types = order_reject_types(
            scope.get('reject_types')
            if scope.get('reject_types') is not None
            else PRE_4_4_REJECT_TYPES)
        ticked = self.selected_reject_types()
        mismatch_note = ""
        if set(scope_reject_types) != set(ticked):
            mismatch_note = (
                f"Note: this density uses the exclusion set recorded for the "
                f"stored run ({reject_types_display(scope_reject_types)}), not "
                f"the set currently ticked on the Setup tab "
                f"({reject_types_display(ticked)}). To compare it with a new "
                f"run, match the two sets.")

        written = []
        QApplication.setOverrideCursor(QtCore.Qt.WaitCursor)
        try:
            self.write_log(
                f"Exporting {label} scope method={scope['method']!r}, "
                f"{freq_str}, stages={stages_str}, excluding "
                f"{reject_types_display(scope_reject_types)} from {db_path} "
                f"to CSV")
            if mismatch_note:
                self.write_log(mismatch_note)
            path = export_events_to_csv(
                db_path, event_type, scope['method'], scope['frequency'],
                scope['stage'] or None, csv_file=events_csv)
            if path:
                written.append(path)
                self.write_log(f"{label} events CSV written: {path}")
            else:
                self.write_log(
                    f"No {label} events matched that scope, so no events CSV "
                    f"was written.")

            df = event_density(
                db_path, event_type=event_type, method=scope['method'],
                stage=scope['stage'] or None,
                freq_lower=scope['frequency'][0],
                freq_upper=scope['frequency'][1],
                subject=scope.get('subject'),
                reject_types=list(scope_reject_types),
                missing='nan')
            if df is not None and len(df):
                df.to_csv(density_csv, index=False)
                written.append(density_csv)
                self.write_log(f"{label} density CSV written: {density_csv}")
            else:
                self.write_log(
                    f"No {label} density to export for that scope, so no "
                    f"density CSV was written.")
        except Exception as e:
            import traceback
            self.write_log("!" * 60)
            self.write_log(f"!!! {label} CSV export FAILED: "
                           f"{type(e).__name__}: {e}")
            for line in traceback.format_exc().rstrip().splitlines():
                self.write_log(f"!!!   {line}")
            self.write_log("!" * 60)
            QMessageBox.critical(
                self, "Export failed",
                f"Could not export {label} results to CSV:\n\n"
                f"{type(e).__name__}: {e}\n\nSee the Log tab.")
            return
        finally:
            QApplication.restoreOverrideCursor()

        rule_note = deltazc_rule_note(scope['method'])
        if written:
            QMessageBox.information(
                self, "Export complete",
                f"{label} results exported from the database:\n\n"
                + "\n".join(written)
                + "\n\nThe database remains the store of record; these files "
                  "are a snapshot of it."
                + (f"\n\n{mismatch_note}" if mismatch_note else "")
                + (f"\n\n{rule_note}" if rule_note else ""))
        else:
            QMessageBox.warning(
                self, "Nothing exported",
                f"No {label} events matched that scope in\n{db_path}\n\n"
                f"Nothing was written. See the Log tab.")

    def _choose_db_scope(self, label, db_path, event_type):
        """Ask which stored scope to export when this session has no run.

        The exclusion set is read back from ``detection_runs`` rather than
        assumed. One entry is offered per (scope, recorded exclusion set) pair,
        so a scope whose rows came from runs with different sets cannot be
        exported as though it were one run's worth of data.

        Returns
        -------
        dict or None
            A scope dict in the shape `remember_run_scope` stores, carrying a
            ``reject_types`` list, or ``None`` when the user cancelled or there
            is nothing to export.
        """
        scopes = self.db_scopes_for(db_path, event_type)
        if not scopes:
            QMessageBox.information(
                self, "Nothing to export",
                f"No {label.lower()} events are stored in\n{db_path}\n\n"
                f"Run detection first.")
            return None

        # One choice per (scope, recorded set). A scope with nothing recorded
        # contributes one choice carrying the pre-4.4.0 set, flagged so the
        # disclosure below fires only for that case.
        choices = []
        for scope in scopes:
            sets = scope.get('reject_sets') or []
            if len(sets) > 1:
                self.write_log(
                    f"This database holds {label.lower()} runs stored under "
                    f"different exclusion sets ("
                    + " and ".join(reject_types_display(t) for t in sets)
                    + "). Densities from different sets are computed over "
                      "different amounts of sleep and must not be pooled.")
            if sets:
                for types in sets:
                    choices.append((scope, list(types), True))
            else:
                choices.append((scope, list(PRE_4_4_REJECT_TYPES), False))

        entries = []
        for scope, types, recorded in choices:
            entries.append(
                ("Delta waves · " if is_delta_method(scope['method']) else "")
                + f"{scope['method']}  ·  "
                f"{fmt_freq_token(scope['frequency'][0], scope['frequency'][1])}"
                f"  ·  "
                f"{'+'.join(scope['stage']) if scope['stage'] else 'all stages'}"
                f"  ·  excl. {reject_types_display(types)}"
                f"{'' if recorded else ' (not recorded)'}"
                f"  ·  {scope['n_events']} events")
        choice, ok = QtWidgets.QInputDialog.getItem(
            self, f"Export {label} results",
            "This session has not run a detection, so choose which stored "
            "result to export:", entries, 0, False)
        if not ok:
            return None
        selected, reject_types, recorded = choices[entries.index(choice)]

        if recorded:
            self.write_log(
                f"Using the exclusion set recorded for this run: "
                f"{reject_types_display(reject_types)}. Density is computed on "
                f"the time that run actually searched.")
        else:
            # Not a guess at today's default: every run before 4.4.0 had two
            # booleans and no way to exclude anything else, so this IS what
            # those runs did. A wrong assumption here makes event_density
            # report no stored searched-time, which is visible, rather than a
            # silently biased number.
            self.write_log(
                f"No exclusion set is recorded for this {label.lower()} "
                f"scope, which is how every result stored before version "
                f"4.4.0 looks. Density is looked up assuming it excluded "
                f"Artefact and Arousal only, which is what every run before "
                f"4.4.0 did. If that is wrong, the density columns will "
                f"report no stored searched-time rather than a wrong number.")
        return {
            'db_path': db_path,
            'event_type': event_type,
            'method': selected['method'],
            'frequency': selected['frequency'],
            'stage': selected['stage'],
            'subject': None,
            'reject_types': order_reject_types(reject_types),
            'reject_types_recorded': recorded,
            'out_dir': os.path.dirname(db_path),
        }

    def export_spindle_csv(self):
        """Export the spindle results from the database as CSV."""
        self.export_scope_csv("Spindle", 'spindle')

    def export_sw_csv(self):
        """Export the slow wave results from the database as CSV."""
        self.export_scope_csv("Slow wave", 'slow_wave')

    def export_kc_csv(self):
        """Export the K-complex results from the database as CSV."""
        self.export_scope_csv("K-complex", 'k_complex')

    def verify_pac_rows(self, db_path, subject, expect_scope=None,
                        reject_types=None):
        """Report the PAC rows the run left in the database, per scope.

        Read-only. A PAC run that writes CSV files but no database rows is
        the failure this check exists to surface, so zero rows (or a missing
        ``pac_coupling`` table) is reported prominently rather than passing
        for success. The breakdown is per ``(event_type, method)`` rather than
        a single count for the subject, because a bare count cannot tell a
        correctly labelled row from one filed under the wrong scope.

        From 4.8 ``pac_coupling.reject_types`` is part of a row's key, so rows
        of the same scope can sit under several exclusion sets. When
        ``reject_types`` is given and the column exists, only rows of that set
        are counted as landed (header :data:`PAC_CHECK_LOG`), and one
        :data:`PAC_OTHER_SETS_LOG` line says how many rows of other sets are
        also present.

        Parameters
        ----------
        db_path : str
            Path to the SQLite database that was written to.
        subject : str
            Subject identifier the rows were keyed under.
        expect_scope : tuple of (str, str) or None
            The ``(event_type, method)`` this run should have written. When
            given, that scope is required to be present and non-empty.
        reject_types : iterable of str or None
            The exclusion set this run used. ``None``, or a database without
            the ``reject_types`` column (before 4.8), counts every set.

        Returns
        -------
        int or None
            Rows for `subject` in `expect_scope` (under `reject_types` when
            it applies), or across all scopes when no scope is given. None
            when the database could not be read.
        """
        conn = None
        try:
            conn = connect_events_db(db_path)
            cur = conn.cursor()
            cur.execute("SELECT name FROM sqlite_master "
                        "WHERE type='table' AND name='pac_coupling'")
            if cur.fetchone() is None:
                self.write_log("!" * 60)
                self.write_log(
                    f"!!! No 'pac_coupling' table exists in {db_path}. The PAC "
                    f"results were NOT stored in the database; only the CSV "
                    f"files under the results directory were written.")
                self.write_log("!" * 60)
                return 0
            cur.execute("PRAGMA table_info(pac_coupling)")
            by_set = (reject_types is not None
                      and 'reject_types' in {r[1] for r in cur.fetchall()})
            run_key = reject_key(reject_types) if by_set else None
            if by_set:
                cur.execute(
                    "SELECT event_type, method, "
                    "       SUM(CASE WHEN reject_types = ? THEN 1 ELSE 0 END), "
                    "       SUM(CASE WHEN reject_types = ? THEN 0 ELSE 1 END) "
                    "FROM pac_coupling WHERE subject = ? "
                    "GROUP BY event_type, method ORDER BY event_type, method",
                    (run_key, run_key, subject))
                rows = cur.fetchall()
                scopes = [(e, m, int(n or 0)) for e, m, n, _ in rows]
                other = {(e, m): int(o or 0) for e, m, _, o in rows}
                cur.execute(
                    "SELECT DISTINCT reject_types FROM pac_coupling "
                    "WHERE subject = ? AND (reject_types IS NULL OR "
                    "reject_types != ?) ORDER BY reject_types",
                    (subject, run_key))
                other_sets = [r[0] for r in cur.fetchall()]
            else:
                cur.execute(
                    "SELECT event_type, method, COUNT(*) FROM pac_coupling "
                    "WHERE subject = ? GROUP BY event_type, method "
                    "ORDER BY event_type, method", (subject,))
                scopes = cur.fetchall()
                other, other_sets = {}, []
        except Exception as e:
            self.write_log(
                f"Could not verify PAC rows in {db_path}: "
                f"{type(e).__name__}: {e}")
            return None
        finally:
            if conn is not None:
                conn.close()

        def _set_name(key):
            # '' is a real set (nothing excluded); the library's sentinel and
            # NULL are rows whose set is unknown
            if key is None or key == PAC_REJECT_NOT_RECORDED:
                return PAC_SET_NOT_RECORDED_TEXT
            return reject_types_display(key.split(',') if key else [])

        ticked = _set_name(run_key) if by_set else None
        with_set = f" with {ticked} excluded" if by_set else ""
        # recorded sets first, in reject_key order; the unknown set last
        # (SQLite sorts NULL first), named once even when both NULL and the
        # sentinel are present
        names = []
        for k in sorted(other_sets, key=lambda k: (
                k is None or k == PAC_REJECT_NOT_RECORDED, k or '')):
            if _set_name(k) not in names:
                names.append(_set_name(k))
        also = (PAC_OTHER_SETS_LOG.format(
            subject=subject, n=sum(other.values()), sets="; ".join(names))
            if other_sets else None)
        if by_set:
            scopes = [s for s in scopes if s[2]]
        total = sum(count for _, _, count in scopes)
        n_rows = (None if expect_scope is None else
                  next((count for event_type, method, count in scopes
                        if (event_type, method) == tuple(expect_scope)), 0))
        if scopes:
            self.write_log(
                PAC_CHECK_LOG.format(total=total, subject=subject,
                                     ticked=ticked, db_path=db_path)
                if by_set else
                f"Database check: {total} pac_coupling row(s) for subject "
                f"'{subject}' in {db_path}, by scope:")
            for event_type, method, count in scopes:
                self.write_log(
                    f"    event_type={event_type!r}, method={method!r}: "
                    f"{count} row(s)")
            # once per check: when the expected-scope warning follows, the
            # line goes inside its banner instead
            if also and n_rows != 0:
                self.write_log(also)

        if expect_scope is None:
            if not scopes:
                self.write_log("!" * 60)
                self.write_log(
                    f"!!! Database check: 0 pac_coupling rows for subject "
                    f"'{subject}'{with_set} in {db_path}. The PAC results "
                    f"did NOT reach the database; only the CSV files were "
                    f"written.")
                if also:
                    self.write_log("!!! " + also)
                self.write_log("!" * 60)
            return total

        if not n_rows:
            self.write_log("!" * 60)
            self.write_log(
                f"!!! Database check: 0 pac_coupling rows for subject "
                f"'{subject}'{with_set} under the scope this run should have "
                f"written, event_type={expect_scope[0]!r}, "
                f"method={expect_scope[1]!r}.")
            self.write_log(
                "!!! The results did not reach the database under the "
                "expected labels; only the CSV files were written.")
            if also:
                self.write_log("!!! " + also)
            self.write_log("!" * 60)
        return n_rows

    def resolve_subject(self, explicit=None):
        """Resolve the subject identifier used to key database rows.

        Uses ``turtlewave_hdEEG.utils.derive_subject``, whose precedence is
        an explicit value, then a BIDS ``sub-XXXX`` token in the annotation
        XML filename, then the basename of the output directory (prefixed
        with ``sub-`` when it lacks one). There is deliberately no
        whole-filename-stem fallback, so two annotation XMLs in the same
        output directory resolve to the same subject. It never raises; if
        nothing resolves it returns ``'unknown_subject'``.

        Parameters
        ----------
        explicit : str or None
            A subject id supplied by the caller, which wins over anything
            derived from paths.

        Returns
        -------
        str
            The resolved subject identifier.
        """
        from turtlewave_hdEEG.utils import derive_subject
        return derive_subject(
            explicit=explicit,
            annotation_path=self.annot_file_path,
            root_dir=self.output_dir,
        )

    @classmethod
    def _library_loggers(cls):
        """Return ``(name, logger)`` for the library logger and its children.

        Only loggers that already exist are returned; one created later by a
        module import is still covered, because it inherits the parent's
        handler by propagation rather than needing its own.
        """
        prefix = cls.LIBRARY_LOGGER_NAME + '.'
        names = [cls.LIBRARY_LOGGER_NAME] + sorted(
            name for name in list(logging.Logger.manager.loggerDict)
            if isinstance(name, str) and name.startswith(prefix))
        return [(name, logging.getLogger(name)) for name in names]

    def ensure_gui_log_handler(self):
        """Route the library's log records into the GUI log pane, exactly once.

        The handler is attached to the ``turtlewave_hdEEG`` logger rather than
        to each processor's own logger. Every library logger is a child of that
        name and propagates to it, so one attachment covers the processors *and*
        the module-level loggers - ``turtlewave_hdEEG.dataset`` above all - that
        no processor object exposes. Attaching per processor meant a dataset
        loading error had nowhere to go and fell through to stderr, invisible
        behind the window.

        Two levels are in play and both matter:

        * the handler is capped at INFO, so a processor constructed with
          ``log_level=logging.DEBUG`` still cannot flood the pane with debug
          chatter (the per-field EEGLAB metadata extraction messages, in
          particular, are DEBUG by design and must stay out);
        * the parent logger is raised to INFO, because module loggers such as
          ``dataset`` set no level of their own. Left at NOTSET the effective
          level would be inherited from the root logger's default WARNING and
          their INFO notices - "skipping large dataset", and the like - would
          never be created at all, let alone handled.

        The subtree is swept for stray ``GUILogHandler`` instances first, and
        only for those. A ``GUILogHandler`` on a child as well as on the parent
        would put every library line in the pane twice, because the child both
        handles the record and propagates it. Handlers of other kinds are left
        exactly as they are - which is a decision, not an oversight:

        * each ``Paral*`` processor gives its own logger a ``StreamHandler``
          in ``_setup_logger`` and leaves propagation on, so a GUI launched
          from a terminal writes every library line to that terminal as well as
          to the pane. That is the library's console output for command-line
          users, the example scripts rely on it, and it is a different sink
          from the pane, so it does not duplicate anything *in* the pane. It is
          left alone deliberately;
        * a child logger that has had propagation switched off cannot reach the
          parent's handler at all, so it is given the same handler directly.
          Its records stop there, so this cannot double-deliver either. Nothing
          in the library does this today; the branch means a later decision to
          isolate a module logger cannot quietly empty the pane.

        Returns
        -------
        GUILogHandler
            The handler now attached to the library logger.
        """
        parent = logging.getLogger(self.LIBRARY_LOGGER_NAME)

        with self._log_handler_lock:
            handler = getattr(self, '_gui_log_handler', None)
            if handler is None:
                handler = GUILogHandler(self.write_log)
                handler.setLevel(logging.INFO)
                self._gui_log_handler = handler

            for _, lg in self._library_loggers():
                if lg is parent:
                    continue
                for existing in list(lg.handlers):
                    if isinstance(existing, GUILogHandler) and existing is not handler:
                        lg.removeHandler(existing)
                        try:
                            existing.close()
                        except Exception:
                            pass
                # A child that propagates is served by the parent's handler;
                # one on the child as well would deliver the same record twice.
                # A child that does not propagate never reaches the parent, so
                # it needs the handler itself - and cannot double-deliver,
                # because its records stop there.
                if lg.propagate:
                    if handler in lg.handlers:
                        lg.removeHandler(handler)
                elif handler not in lg.handlers:
                    lg.addHandler(handler)

            for existing in list(parent.handlers):
                if isinstance(existing, GUILogHandler) and existing is not handler:
                    parent.removeHandler(existing)
                    try:
                        existing.close()
                    except Exception:
                        pass
            if handler not in parent.handlers:
                parent.addHandler(handler)

            if parent.level == logging.NOTSET or parent.level > logging.INFO:
                parent.setLevel(logging.INFO)

        return handler

    def detach_gui_log_handler(self):
        """Remove the GUI handler from the library logger tree.

        Called when the window closes: the handler writes into a Qt widget, and
        a background thread that logs after the window is gone would otherwise
        be writing to a deleted object.
        """
        with self._log_handler_lock:
            for _, lg in self._library_loggers():
                for existing in list(lg.handlers):
                    if isinstance(existing, GUILogHandler):
                        lg.removeHandler(existing)
                        try:
                            existing.close()
                        except Exception:
                            pass
            self._gui_log_handler = None

    def log_event_count(self, label, events):
        """Log how many events a detector returned, when that is knowable.

        Zero events is a legitimate result, not an error, and it is the single
        most important line in the log when it happens - everything downstream
        follows from it. The line states the finding and stops there: what the
        CSV export and the database then did is reported by those steps
        themselves, from what actually happened, so predicting it here would
        only be confirmed a line or two later.
        """
        try:
            count = len(events)
        except TypeError:
            self.write_log(f"{label} detection finished.")
            return None
        self.write_log(f"{label} detection finished: {count} events detected.")
        return count

    def _record_run_outcome(self, label, outcome):
        """Remember how the last `label` run ended, and return `outcome`.

        The detection threads finish by invoking a slot on the GUI thread that
        closes the run with a dialog. That slot has no other way to know what
        happened, which is why it used to announce success unconditionally.
        """
        if getattr(self, '_last_run_outcome', None) is None:
            self._last_run_outcome = {}
        self._last_run_outcome[label] = outcome
        return outcome

    def show_run_finished_dialog(self, label):
        """Close a detection run with a dialog that matches its outcome.

        The thread reaches its finish slot whenever it did not raise, which
        includes every run that detected events but failed to export or import
        them. A modal "Success" over one of those is the same false claim the
        log was cleaned up to stop making, in the more prominent place, so the
        dialog now reports the outcome the run actually had.

        A run that finished but wrote nothing is a warning rather than a
        notification: it needs the user to go and look at the log, and a
        warning icon says so before the text is read.

        Parameters
        ----------
        label : str
            The label the run reported under, e.g. ``"Spindle"``.
        """
        outcome = (getattr(self, '_last_run_outcome', None) or {}).get(label)
        scope = (getattr(self, '_last_run_scope', None) or {}).get(label) or {}
        db_path = scope.get('db_path')
        # The one thing this dialog must not leave unsaid. Detection no longer
        # writes a CSV anywhere, so a researcher who is only told "finished"
        # goes looking in the results folder and finds nothing.
        where = (f"\n\nResults are in the database:\n{db_path}\n\nNo CSV is "
                 f"written by detection. Use \"Export CSV\" on this tab if you "
                 f"need a flat file." if db_path else "")
        if outcome == 'written':
            QMessageBox.information(
                self, "Detection finished",
                f"{label} detection finished. Its events were written to the "
                f"database.{where}\n\nSee the Log tab for the per-stage counts "
                f"and density.")
        elif outcome == 'partial':
            QMessageBox.warning(
                self, "Detection finished with missing channels",
                f"{label} detection finished, but some channels produced no "
                f"result and are missing from the database.{where}\n\nSee the "
                f"Log tab for which channels, and re-run them before using "
                f"per-channel or topographic results.")
        elif outcome == 'no_events':
            QMessageBox.information(
                self, "Detection finished",
                f"{label} detection finished. Every channel ran and no events "
                f"were detected, so nothing was written to the database.")
        elif outcome == 'write_failed':
            QMessageBox.warning(
                self, "Detection finished with errors",
                f"{label} detection finished, but nothing reached the "
                f"database.{where}\n\nSee the Log tab: the errors are recorded "
                f"there.")
        elif outcome == 'unknown':
            QMessageBox.warning(
                self, "Detection finished, result unverified",
                f"{label} detection finished, but the database could not be "
                f"read back, so what reached it is unknown.{where}\n\nSee the "
                f"Log tab, and check the database before using these results.")
        else:
            # No outcome recorded: the run ended before the reporting step.
            QMessageBox.information(
                self, "Detection finished",
                f"{label} detection finished. See the Log tab for what was "
                f"written.")

    def log_run_outcome(self, label, db_path, event_count, rows_written,
                        channels_written, coverage):
        """Say how the run ended, in terms of what is actually in the database.

        The closing lines of a detection run are the ones a researcher reads,
        so they must not conflate outcomes that look alike from the inside.
        "No events were detected" and "every channel raised" both come back
        from the detector as an empty list; "12000 events written" and "12000
        events written but 57 channels never ran" both come back as a large,
        healthy-looking number. Only the database can tell those apart, so this
        reports from the database rather than from the return value.

        Now that detection writes straight to ``neural_events.db``, the closing
        report also has one job it did not have before: saying plainly where
        the results are. No CSV appears in the results directory any more, and a
        researcher who is not told will go looking for one.

        Parameters
        ----------
        label : str
            Event name for the log lines, e.g. ``"Spindle"``.
        db_path : str
            The database the run wrote to, named in every branch so the log
            always says which file is or is not affected.
        event_count : int or None
            What `log_event_count` returned: the number of events the detector
            collected, or None when its return value could not be counted.
        rows_written : int or None
            Rows this run left in ``events`` (`count_db_events`). ``None`` means
            the database could not be read, which is reported as unknown - never
            as zero.
        channels_written : int or None
            Distinct channels those rows cover.
        coverage : dict or None
            The `verify_db_channels` result, or ``None`` when that check could
            not run.

        Returns
        -------
        str
            One of ``'written'``, ``'partial'``, ``'no_events'``,
            ``'write_failed'`` or ``'unknown'`` - the outcome that was reported.
        """
        requested = (coverage or {}).get('requested')
        incomplete = bool(coverage) and not coverage.get('complete', True)

        if rows_written is None:
            self.write_log("!" * 60)
            self.write_log(
                f"!!! {label} detection finished, but the database at {db_path} "
                f"could not be read back, so what reached it is UNKNOWN. The "
                f"detector reported "
                f"{'an unknown number of' if event_count is None else event_count} "
                f"events. Open the database and check before using these "
                f"results.")
            self.write_log("!" * 60)
            return self._record_run_outcome(label, 'unknown')

        if rows_written > 0:
            where = (f"{rows_written} events across {channels_written} channel(s) "
                     f"written to {db_path}")
            if incomplete:
                n_missing = len(coverage.get('missing') or [])
                self.write_log("!" * 60)
                self.write_log(f"!!! {label} detection finished PARTIALLY: {where}.")
                self.write_log(
                    f"!!! {n_missing} of {requested} requested channels produced "
                    f"no result and are NOT in the database. The events that are "
                    f"there are valid, but this run does not cover the montage "
                    f"you asked for - see the channel errors earlier in this log, "
                    f"and re-run the missing channels before using per-channel or "
                    f"topographic results.")
                self.write_log("!" * 60)
                return self._record_run_outcome(label, 'partial')
            covered = (f" covering all {requested} requested channels"
                       if requested else "")
            self.write_log(
                f"{label} detection finished. {where}{covered}.")
            self.write_log(
                f"There is no results CSV: the database is the store of record. "
                f"Use \"Export CSV\" on this tab to write a flat file for "
                f"collaborators, or open the Event Review GUI to inspect the "
                f"events.")
            return self._record_run_outcome(label, 'written')

        # No rows. Distinguish an empty night from a run that fell over.
        if event_count == 0 and coverage is not None and coverage.get('complete'):
            self.write_log(
                f"{label} detection completed: 0 events detected. All "
                f"{requested} channels ran and reported nothing, so the "
                f"database at {db_path} holds no events for this scope. That is "
                f"a result, not a failure.")
            return self._record_run_outcome(label, 'no_events')

        self.write_log("!" * 60)
        counted = ("an unknown number of" if event_count is None
                   else str(event_count))
        self.write_log(
            f"!!! {label} detection wrote NO rows to {db_path}. The detector "
            f"reported {counted} events.")
        if coverage is None:
            self.write_log(
                "!!! The channel coverage check could not run either, so why "
                "is unknown. Check the errors earlier in this log.")
        elif incomplete:
            self.write_log(
                f"!!! {len(coverage.get('missing') or [])} of {requested} "
                f"channels produced no result. Treat this as a failed run, not "
                f"an empty night: a night with no events still records every "
                f"channel as completed.")
        else:
            self.write_log(
                "!!! Every channel is recorded as completed, yet no rows are "
                "stored for this scope. That combination points at the scope "
                "itself - method, band or stage set - not matching what was "
                "written. Check the detection parameters against the database.")
        self.write_log("!" * 60)
        return self._record_run_outcome(label, 'write_failed')

    def write_log_once(self, key, message):
        """Log `message` only when it differs from the last one under `key`.

        Several GUI paths are re-entered on every combo-box change, tab switch
        and detection run, and were logging the same line each time. Keying on
        the message means a real state change still gets reported.

        Parameters
        ----------
        key : str
            Identifies the piece of state being reported.
        message : str or None
            The line to log. None records "nothing to say about this state"
            without logging, so that when the condition recurs it is reported
            again.

        Returns
        -------
        bool
            True if the state changed (and the message, if any, was logged).
        """
        if getattr(self, '_log_once_state', None) is None:
            self._log_once_state = {}
        if key in self._log_once_state and self._log_once_state[key] == message:
            return False
        self._log_once_state[key] = message
        if message is not None:
            self.write_log(message)
        return True

    def write_log(self, message):
        """Add message to log"""
        timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        log_message = f"[{timestamp}] {message}"
        
        # Store messages in a buffer if log_text isn't initialized yet
        if self.log_text is None:
            if not hasattr(self, '_log_buffer'):
                self._log_buffer = []
            self._log_buffer.append(log_message)
            print(log_message)  # Print to console as fallback
            return

        # Use invokeMethod to ensure thread safety
        QtCore.QMetaObject.invokeMethod(
            self.log_text, "append", 
            QtCore.Qt.QueuedConnection,
            QtCore.Q_ARG(str, log_message)
        )

    def clear_log(self):
        """Clear the log"""
        self.log_text.clear()

    # method to save the log
    def save_log_on_exit(self):
        """Save log to file on program exit """

        if not self.output_dir or not os.path.isdir(self.output_dir):
            print("Cannot save log: No valid output directory set")
            return
        
        try:
            # Create a timestamp for the filename
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            log_filename = f"turtlewave_log_{timestamp}.txt"
            log_filepath = os.path.join(self.output_dir, "wonambi", log_filename)
            
            # Get the content from the log text area
            log_content = self.log_text.toPlainText()
            
            # Save to file
            with open(log_filepath, 'w', encoding='utf-8') as f:
                f.write(log_content)
            
            print(f"Log saved to {log_filepath}")
        except Exception as e:
            print(f"Error saving log: {str(e)}")
    
    # Add the closeEvent method here
    def closeEvent(self, event):
        """Handle window close event"""
        reply = QMessageBox.question(self, 'Exit', 
            "Are you sure you want to exit?\nThe log will be saved automatically.",
            QMessageBox.Yes | QMessageBox.No,
            QMessageBox.Yes  # Default button)
        )
        if reply == QMessageBox.Yes:
            # User wants to exit and save log
            self.save_log_on_exit()
        # Stop feeding library log records into a widget that is going away.
        self.detach_gui_log_handler()
        event.accept()
 

def main():
    app = QApplication(sys.argv)
    
    # Set application style
    app.setStyle("Fusion")
    
    # Create light palette with custom background color (RGB 247, 252, 253)
    light_palette = QtGui.QPalette()
    background_color = QtGui.QColor(247, 252, 253)
    light_palette.setColor(QtGui.QPalette.Window, background_color)
    light_palette.setColor(QtGui.QPalette.WindowText, QtGui.QColor(0, 0, 0))
    light_palette.setColor(QtGui.QPalette.Base, QtGui.QColor(255, 255, 255))
    light_palette.setColor(QtGui.QPalette.AlternateBase, QtGui.QColor(240, 245, 250))
    light_palette.setColor(QtGui.QPalette.ToolTipBase, QtGui.QColor(255, 255, 255))
    light_palette.setColor(QtGui.QPalette.ToolTipText, QtGui.QColor(0, 0, 0))
    light_palette.setColor(QtGui.QPalette.Text, QtGui.QColor(0, 0, 0))
    light_palette.setColor(QtGui.QPalette.Button, QtGui.QColor(230, 240, 245))
    light_palette.setColor(QtGui.QPalette.ButtonText, QtGui.QColor(0, 0, 0))
    light_palette.setColor(QtGui.QPalette.BrightText, QtGui.QColor(255, 0, 0))
    light_palette.setColor(QtGui.QPalette.Link, QtGui.QColor(42, 130, 218))
    light_palette.setColor(QtGui.QPalette.Highlight, QtGui.QColor(42, 130, 218))
    light_palette.setColor(QtGui.QPalette.HighlightedText, QtGui.QColor(255, 255, 255))
    
    # Apply the palette
    app.setPalette(light_palette)
    
    # Apply stylesheet for nicer buttons with a light theme
    app.setStyleSheet("""
        QPushButton {
            background-color: #E6F0F5;
            border: 1px solid #C0D0E0;
            padding: 5px;
            border-radius: 3px;
        }
        QPushButton:hover {
            background-color: #D0E0F0;
        }
        QPushButton:pressed {
            background-color: #B0C0D0;
        }
        QPushButton:disabled {
            background-color: #F0F0F0;
            color: #A0A0A0;
        }
        QGroupBox {
            border: 1px solid #C0D0E0;
            border-radius: 5px;
            margin-top: 1ex;
            font-weight: bold;
            background-color: rgba(247, 252, 253, 180);
        }
        QGroupBox::title {
            subcontrol-origin: margin;
            subcontrol-position: top center;
            padding: 0 3px;
            color: #305070;
        }
        QTabWidget::pane {
            border: 1px solid #C0D0E0;
            background-color: rgb(247, 252, 253);
        }
        QTabBar::tab {
            background-color: #E6F0F5;
            border: 1px solid #C0D0E0;
            border-bottom-color: #C0D0E0;
            border-top-left-radius: 4px;
            border-top-right-radius: 4px;
            min-width: 8ex;
            padding: 5px 10px;
        }
        QTabBar::tab:selected, QTabBar::tab:hover {
            background-color: rgb(247, 252, 253);
        }
        QTabBar::tab:selected {
            border-color: #C0D0E0;
            border-bottom-color: rgb(247, 252, 253);
        }
        QLineEdit, QTextEdit, QListWidget, QComboBox, QSpinBox, QDoubleSpinBox {
            border: 1px solid #C0D0E0;
            border-radius: 2px;
            padding: 2px;
            background-color: white;
            selection-background-color: #D0E0F0;
        }
        QProgressBar {
            border: 1px solid #C0D0E0;
            border-radius: 2px;
            background-color: white;
            text-align: center;
        }
        QProgressBar::chunk {
            background-color: #6090C0;
            width: 10px;
        }
        QCheckBox {
            spacing: 5px;
        }
        QCheckBox::indicator {
            width: 15px;
            height: 15px;
        }
        QCheckBox::indicator:unchecked {
            border: 1px solid #C0D0E0;
            background-color: white;
        }
        QCheckBox::indicator:checked {
            border: 1px solid #C0D0E0;
            background-color: #6090C0;
        }
    """)
    
    try:
        window = TurtleWaveGUI()
        window.show()
        sys.exit(app.exec_())
    except Exception as e:
        print(f"Error starting application: {str(e)}")
        QMessageBox.critical(None, "Error", f"Failed to start application: {str(e)}")

if __name__ == "__main__":
    main()