"""Direct-to-database event write path (P2, stage 1).

Shared primitives used by :class:`~turtlewave_hdEEG.eventprocessor.ParalEvents`,
:class:`~turtlewave_hdEEG.swprocessor.ParalSWA` and
:class:`~turtlewave_hdEEG.kcomplexprocessor.ParalKC` to write detected events
straight into ``neural_events.db``, bypassing the JSON -> CSV -> import
round-trip.

The design goals of this path are:

* **Deterministic identity.** Each event row's ``uuid`` is a :func:`uuid.uuid5`
  of its detection scope (:func:`event_uuid5`), so re-detecting an unchanged
  channel is a true row-level no-op under ``INSERT OR REPLACE``.
* **One batched morphology re-measurement per channel.** The five spectral/RMS
  columns and the three re-measured amplitude columns are computed with a
  single :func:`wonambi.trans.analyze.event_params` call over in-memory event
  windows (:func:`compute_batched_params`), rather than one raw-file re-read per
  event.
* **Provenance.** Every invocation writes one row into ``detection_runs``
  (:func:`record_run`) capturing method, citation, the full parameter dict,
  reference/polarity, artifact rejection settings and library versions + git
  SHA. ``events.run_id`` links each row back to its run.
* **Resumability.** ``processing_status`` is keyed by the full detection scope
  so a resume skips only channels already completed for the *same* method,
  band and stage set (:func:`resume_skip_channels`).

All schema changes are additive and idempotent (:func:`ensure_direct_write_schema`);
existing databases upgrade in place without touching existing rows.

Notes
-----
This module never writes on import and never mutates a database unless a
processor is explicitly invoked with ``write_db=True``. The legacy
JSON + CSV pipeline is unaffected.
"""

import os
import re
import ast
import csv
import uuid
import logging
import sqlite3
import urllib.parse
import subprocess
import datetime
from collections import namedtuple
from weakref import WeakKeyDictionary

import numpy as np

from wonambi.trans import select
from wonambi.trans.analyze import event_params


# Fixed namespace so uuid5 identities are stable across processes and releases.
# Do NOT change this value: doing so re-keys every event written by this path.
NAMESPACE = uuid.UUID('b9d0f1a2-3c4d-5e6f-8a9b-0c1d2e3f4a5b')


# Detector-own morphology columns added to ``events``. These hold the values the
# detector itself decided on (trough/peak/peak-to-peak), as distinct from the
# re-measured ``min_amp``/``max_amp``/``peak2peak_amp`` columns which are
# computed post-hoc by ``event_params``.
_DET_MORPH_COLUMNS = (
    ('det_trough', 'REAL'),       # detector's own negative-peak amplitude (uV)
    ('det_peak', 'REAL'),         # detector's own positive-peak amplitude (uV)
    # uV from 4.3 on; Wonambi's sample COUNT before that. db_meta.det_ptp_units
    # (PTP_UNITS_KEY) records which, because the two ranges overlap.
    ('det_ptp', 'REAL'),          # detector's own peak-to-peak amplitude (uV)
    ('det_trough_time', 'REAL'),  # time of detector trough (s from rec start)
    ('det_peak_time', 'REAL'),    # time of detector peak (s from rec start)
)

# ``run_id`` foreign-key-ish link from an event to its detection_runs row.
_RUN_ID_COLUMN = ('run_id', 'TEXT')

# Per-event scored epoch stage, additive and nullable. ``events.stage`` holds
# the RUN's canonical stage token ('NREM2NREM3'); this holds the stage of the
# single scored epoch the event actually fell in ('NREM3'). It is in no key and
# no index, so adding it re-keys nothing -- its only job is to keep an
# N2-vs-N3 split recoverable with a plain GROUP BY, without depending on the
# annotation XML still existing and being unedited.
_EPOCH_STAGE_COLUMN = ('epoch_stage', 'TEXT')

# DeltaZC slow-oscillation flag (Method Spec 3.1, R9-R11): 1 when the delta
# wave's trough lies inside a Staresina2015 slow oscillation on the same
# channel, 0 otherwise. DeltaZC never writes NULL; NULL means another method
# or an older row. Density counts COALESCE(so_overlap, 0) = 0 only. Additive,
# nullable, in no key and no index.
_SO_OVERLAP_COLUMN = ('so_overlap', 'INTEGER')

#: SQL predicate that keeps the rows density counts: everything except
#: DeltaZC events flagged inside a slow oscillation.
SO_OVERLAP_COUNTED_SQL = 'COALESCE({col}so_overlap, 0) = 0'

# Detector-own per-event values added in 4.6, additive and nullable, in no key
# and no index. Spindles: Wonambi's make_spindles fields. peak_val_det and
# rms_det are in the units of the method's DETECTION signal (see
# extensions.THRESHOLD_UNITS[method]['det_signal']), not microvolts in
# general; peak_freq is Wonambi's first-difference periodogram argmax over
# 0-50 Hz and power_orig its in-band mean power of the first difference.
# Slow waves / K-complexes: det_zero_time, the detector's zero crossing inside
# the wave (Massimini family: the down-going crossing, so the negative
# half-wave is end_time - det_zero_time; Ngo2015/Staresina2015: the up-going
# crossing, so it is det_zero_time - start_time). NULL when the detector does
# not produce the field (CIRUS, pre-4.6 rows).
_DET_VALUE_COLUMNS = (
    ('peak_freq', 'REAL'),
    ('peak_val_det', 'REAL'),
    ('rms_det', 'REAL'),
    ('rms_orig', 'REAL'),
    ('power_orig', 'REAL'),
    ('det_zero_time', 'REAL'),
)

# Per-event review figures added in 4.6 (event_metrics, Method Spec "v2"),
# computed at detection time on the detector's own segment and stored
# additively, nullable, in no key and no index. Booleans are 0/1; near_bound
# is -1 (floor) / 0 / +1 (ceiling). near_splice = 1 means the event sits
# within the edge guard of a splice (or spans one) and its signal figures are
# NULL by design. Spindle-only: halfwaves_above_bg, cycles_nominal,
# peak_freq_ap, prominence_db, low_prominence. Slow wave / K-complex only:
# wave_freq. The settings are in detection_runs.params_json['event_figures'].
_EVENT_FIGURE_COLUMNS = (
    ('halfwaves_above_bg', 'INTEGER'),
    ('cycles_nominal', 'REAL'),
    ('peak_freq_ap', 'REAL'),
    ('prominence_db', 'REAL'),
    ('in_band', 'INTEGER'),
    ('low_prominence', 'INTEGER'),
    ('bg_rms', 'REAL'),
    ('bg_n_windows', 'INTEGER'),
    ('bg_stage_mixed', 'INTEGER'),
    ('amp_ratio', 'REAL'),
    ('thresh_ratio', 'REAL'),
    ('near_bound', 'INTEGER'),
    ('near_splice', 'INTEGER'),
    ('wave_freq', 'REAL'),
)

# Column order used by the direct-write INSERT. Kept in one place so the SQL and
# the value tuple never drift.
EVENT_INSERT_COLUMNS = (
    'uuid', 'event_type', 'channel',
    'start_time', 'end_time', 'duration', 'start_time_hms',
    'stage', 'cycle', 'method',
    'freq_band', 'freq_lower', 'freq_upper',
    'min_amp', 'max_amp', 'peak2peak_amp',
    'rms', 'power', 'peak_power_freq', 'energy', 'peak_energy_freq',
    'det_trough', 'det_peak', 'det_ptp', 'det_trough_time', 'det_peak_time',
    'processing_timestamp', 'n_fft_sec', 'run_id',
)


def _fmt_num(value):
    """Format a numeric scope component stably for the uuid5 key.

    Parameters
    ----------
    value : float or int or None
        Value to format.

    Returns
    -------
    str
        Fixed 6-decimal representation, or ``'None'`` for ``None`` so that a
        missing band bound still hashes deterministically.
    """
    if value is None:
        return 'None'
    return format(float(value), '.6f')


def event_uuid5(event_type, channel, start_time, method, freq_lo, freq_hi, stage):
    """Deterministic per-event UUID from its detection scope.

    Two runs that detect the *same* event (same type, channel, start time,
    method, band and stage) produce the *same* UUID, so ``INSERT OR REPLACE``
    is idempotent and a re-run is a net-zero row change.

    Parameters
    ----------
    event_type : str
        Event type (e.g. ``'spindle'``, ``'slow_wave'``, ``'k_complex'``).
    channel : str
        Channel label.
    start_time : float
        Event start time in seconds from recording start.
    method : str
        Detection method name.
    freq_lo, freq_hi : float or None
        Lower/upper detection band bounds in Hz.
    stage : str or None
        Stage scope label of the event, as stored in ``events.stage``. From
        4.3 this is the run's canonical joint token
        (:func:`join_stage_token`, e.g. ``'NREM2NREM3'``); earlier releases
        passed the event's own epoch stage.

    Returns
    -------
    str
        String form of the uuid5.

    Warnings
    --------
    Because the stage is part of the key, re-detecting a scope whose rows were
    written under the *other* stage convention yields a different uuid AND a
    different stage, so ``INSERT OR REPLACE`` appends instead of replacing.
    :func:`assert_stage_format_compatible` is the guard that catches this
    before the first write; do not bypass it.
    """
    key = "|".join([
        str(event_type), str(channel), _fmt_num(start_time), str(method),
        _fmt_num(freq_lo), _fmt_num(freq_hi), str(stage),
    ])
    return str(uuid.uuid5(NAMESPACE, key))


# Literature citations per detection method, for the detection_runs provenance
# row. Keyed by the method token as passed to the detector.
_CITATIONS = {
    # Spindles
    'Ferrarelli2007': 'Ferrarelli et al. 2007, Am J Psychiatry 164(3):483-492',
    'Moelle2011': 'Moelle et al. 2011, Sleep 34(10):1411-1421',
    'Nir2011': 'Nir et al. 2011, Neuron 70(1):153-169',
    'Wamsley2012': 'Wamsley et al. 2012, Biol Psychiatry 71(2):154-161',
    'Martin2013': 'Martin et al. 2013, Neurobiol Aging 34(2):468-476',
    'Ray2015': 'Ray et al. 2015, Front Hum Neurosci 9:16',
    'Lacourse2018': 'Lacourse et al. 2018, J Neurosci Methods 316:3-11 (A7)',
    'FASST': 'FASST toolbox',
    'FASST2': 'FASST toolbox',
    'concordia': 'Concordia CIRUS method',
    'UCSD': 'UCSD method',
    # Slow waves / slow oscillations
    'Massimini2004': 'Massimini et al. 2004, J Neurosci 24(31):6862-6870',
    'AASM/Massimini2004': 'AASM 2007 / Massimini et al. 2004',
    'Ngo2015': 'Ngo et al. 2015, J Neurosci 35(17):6630-6638',
    'Staresina2015': 'Staresina et al. 2015, Nat Neurosci 18(11):1679-1686',
    # Delta waves: an adapted method, not a published one.
    'DeltaZC': ("DeltaZC: TurtleWave's zero-crossing delta-wave detector "
                '(1.25-4.5 Hz band-pass, waves of 0.22-0.8 s), adapted from '
                'established methods; not a published method. See the '
                'documentation page "Delta wave events".'),
}


def method_spellings(method):
    """Every spelling a method may be stored under in ``events.method``.

    One method has two spellings in the wild. ``AASM/Massimini2004`` contains
    a ``/``, which is illegal in a filename, so the pipeline also carries an
    ESCAPED form, ``AASM_Massimini2004``. Up to and including 4.0.2 the
    slow-wave processor passed that escaped form to the direct-write path, so
    a 4.0.x database stores ``'AASM_Massimini2004'`` in ``events.method``;
    from 4.3 the unescaped ``'AASM/Massimini2004'`` is stored and the escaped
    form is used for filenames only.

    :func:`event_uuid5` hashes the method, and the method is part of the
    ``event_chan_time`` UNIQUE constraint, so the two spellings are two
    different rows for the same event. Any lookup that asks "does this scope
    already hold rows?" must therefore ask under both spellings, or it finds
    nothing and lets ``INSERT OR REPLACE`` append a complete duplicate set.

    The expansion is deliberately asymmetric and vocabulary-checked:

    * forward (``/`` -> ``_``) is always safe, because no method name
      contains a ``/`` other than as the separator being escaped;
    * backward (``_`` -> ``/``) is ambiguous in general -- a joined
      multi-method label like ``'Moelle2011_Wamsley2012'`` would become
      nonsense -- so it is applied only when the result is a method this
      package actually knows (:data:`_CITATIONS`).

    Parameters
    ----------
    method : str
        A method as passed to a detector or stored in a row.

    Returns
    -------
    list of str
        The given spelling first, then any alternate spelling. Order matters:
        callers that write use element 0.

    Examples
    --------
    >>> method_spellings('AASM/Massimini2004')
    ['AASM/Massimini2004', 'AASM_Massimini2004']
    >>> method_spellings('AASM_Massimini2004')
    ['AASM_Massimini2004', 'AASM/Massimini2004']
    >>> method_spellings('Moelle2011')
    ['Moelle2011']
    >>> method_spellings('Moelle2011_Wamsley2012')
    ['Moelle2011_Wamsley2012']
    """
    given = str(method)
    out = [given]
    escaped = given.replace('/', '_')
    if escaped != given:
        out.append(escaped)
    else:
        for known in _CITATIONS:
            if ('/' in known and known.replace('/', '_') == given
                    and known not in out):
                out.append(known)
    return out


def method_citation(method):
    """Return a literature citation for a detection method token.

    Parameters
    ----------
    method : str
        Method name (possibly a ``'_'``-joined multi-method string).

    Returns
    -------
    str
        Semicolon-joined citations for the constituent methods, or a generic
        placeholder when unknown.
    """
    parts = str(method).split('_')
    cites = []
    # Recombine escaped slash-methods (e.g. 'AASM_Massimini2004') when possible.
    for token in [str(method)] + parts:
        if str(token).startswith('DeltaZC-'):
            token = 'DeltaZC'
        if token in _CITATIONS and _CITATIONS[token] not in cites:
            cites.append(_CITATIONS[token])
    if not cites:
        return f"Unknown method '{method}' (no citation on record)"
    return '; '.join(cites)


def git_sha(cwd=None):
    """Return the current git commit SHA, or ``None`` outside a checkout.

    Parameters
    ----------
    cwd : str or None
        Directory to resolve the SHA in. Defaults to this module's directory.

    Returns
    -------
    str or None
        40-character SHA, or ``None`` when git is unavailable or the path is
        not a git working tree.
    """
    if cwd is None:
        cwd = os.path.dirname(os.path.abspath(__file__))
    try:
        out = subprocess.check_output(
            ['git', 'rev-parse', 'HEAD'], cwd=cwd,
            stderr=subprocess.DEVNULL)
        return out.decode('utf-8', 'replace').strip() or None
    except Exception:
        return None


def provenance():
    """Collect library versions for a ``detection_runs`` row.

    Returns
    -------
    dict
        Keys ``turtlewave_version``, ``wonambi_version``, ``numpy_version``.
        The turtlewave version is read from the package ``__version__`` (never a
        hard-coded literal).
    """
    versions = {'turtlewave_version': None, 'wonambi_version': None,
                'numpy_version': None}
    try:
        import turtlewave_hdEEG
        versions['turtlewave_version'] = getattr(
            turtlewave_hdEEG, '__version__', None)
    except Exception:
        pass
    try:
        import wonambi
        versions['wonambi_version'] = getattr(wonambi, '__version__', None)
    except Exception:
        pass
    try:
        import numpy
        versions['numpy_version'] = numpy.__version__
    except Exception:
        pass
    return versions


# Environment variable overriding the SQLite journal mode for every database
# this process opens. Exists because WAL cannot work on a network filesystem.
_JOURNAL_ENV = 'TURTLEWAVE_SQLITE_JOURNAL'

# Journal modes SQLite accepts. A value outside this set is a user typo and is
# rejected loudly rather than silently leaving the database in the wrong mode.
# Public so CLIs (turtlewave_set_journal_mode) can validate up front against the
# same list instead of keeping their own copy.
VALID_JOURNAL_MODES = ('DELETE', 'TRUNCATE', 'PERSIST', 'MEMORY', 'WAL', 'OFF')

# Journal mode given to a database this package CREATES when neither the caller
# nor the environment asked for one. DELETE, not WAL: WAL needs a memory-mapped
# -shm sidecar that SMB/NFS/mapped drives and cloud-sync clients (Dropbox,
# OneDrive) cannot provide, and a database born in WAL on such a share is broken
# from its first write ('disk I/O error', or a sync client corrupting the
# sidecars into 'database disk image is malformed'). DELETE works everywhere at
# the cost of readers and the writer blocking each other; that is the right
# trade for a pipeline that runs one writer per subject. Set
# TURTLEWAVE_SQLITE_JOURNAL=WAL to get WAL back on fast local disk.
DEFAULT_NEW_DB_JOURNAL_MODE = 'DELETE'


def _is_blank(value):
    """Return True for ``None`` or a string that is empty/whitespace-only.

    Parameters
    ----------
    value : str or None
        Candidate journal-mode value from an argument or the environment.

    Returns
    -------
    bool
        ``True`` when the value expresses no preference at all.
    """
    return value is None or not str(value).strip()


def _resolve_journal_mode(requested=None):
    """Resolve an explicitly *requested* journal mode, or ``None`` if unstated.

    Precedence is the explicit argument, then the ``TURTLEWAVE_SQLITE_JOURNAL``
    environment variable. This function itself applies no default: ``None``
    means "the caller expressed no preference", which lets
    :func:`open_write_connection` preserve whatever mode an existing database is
    already in instead of imposing one on it, and fall back to
    :data:`DEFAULT_NEW_DB_JOURNAL_MODE` only for a database it creates.

    An empty or whitespace-only value counts as *unset*, at either level. This
    matters because blanking a variable rather than unsetting it is ordinary
    POSIX practice -- a PBS/bash job template that does
    ``export TURTLEWAVE_SQLITE_JOURNAL="$SOMETHING_UNSET"`` exports an empty
    string, and treating that as a mode would make every database open in the
    job fail with a ``ValueError`` about an unrecognised mode ``''``.

    Parameters
    ----------
    requested : str or None, optional
        Explicit mode. When ``None`` (or blank) the environment variable is
        consulted.

    Returns
    -------
    str or None
        Upper-case journal mode (one of :data:`VALID_JOURNAL_MODES`), or
        ``None`` when neither the argument nor the environment variable named
        one (including when either is set but blank).

    Raises
    ------
    ValueError
        If a non-blank value *was* given but is not a recognised SQLite journal
        mode. This is deliberately fatal: a typo that fell through to a default
        would leave the user in WAL believing they had left it.
    """
    mode = requested
    if _is_blank(mode):
        mode = os.environ.get(_JOURNAL_ENV)
    if _is_blank(mode):
        # Nothing (or nothing but whitespace) requested at either level.
        return None
    mode = str(mode).strip().upper()
    if mode not in VALID_JOURNAL_MODES:
        raise ValueError(
            f"Unrecognised SQLite journal mode {mode!r}. Valid modes are "
            f"{', '.join(VALID_JOURNAL_MODES)}. Check the value of the "
            f"{_JOURNAL_ENV} environment variable (or the 'journal' argument).")
    return mode


def _explain_io_error(exc, db_path):
    """Attach the network-drive diagnosis to a SQLite ``disk I/O error``.

    ``SQLITE_IOERR`` reaches the user as a bare
    ``sqlite3.OperationalError: disk I/O error`` that names neither the file nor
    the cause, and the overwhelmingly common cause in this pipeline is a
    WAL-mode database on a network filesystem. This rewrites the message to say
    so and to point at the fix.

    Deliberately fail-open: anything that is not the I/O error is returned
    unchanged, so a lock, a missing table or a corrupt file is never
    mis-diagnosed as a network problem.

    Parameters
    ----------
    exc : sqlite3.Error
        The original exception. Any SQLite error is accepted, not only
        ``OperationalError``: ``open_write_connection`` also routes
        ``DatabaseError`` ("file is not a database") through here, and the
        fail-open rule below returns it untouched.
    db_path : str
        Database the operation was against, named in the new message.

    Returns
    -------
    Exception
        Either ``exc`` unchanged, or a new ``sqlite3.OperationalError`` (same
        class, so existing ``except`` clauses still match) chained to ``exc``.
    """
    if 'disk i/o error' not in str(exc).lower():
        return exc
    explained = sqlite3.OperationalError(
        f"disk I/O error on {db_path}. The usual cause is a database on a "
        f"network/mapped drive or a synced folder (Dropbox, OneDrive) while in "
        f"WAL journal mode: WAL needs a shared-memory (-shm) file that such "
        f"filesystems cannot provide. Fix: close every GUI, then convert the "
        f"database once with "
        f"turtlewave_hdEEG.set_journal_mode(r'{db_path}') -- or run "
        f"turtlewave_set_journal_mode \"{db_path}\" from the command line "
        f"(it also takes a directory or --glob to convert a whole tree). If "
        f"that write also "
        f"fails, copy the database WITH its -wal/-shm sidecars to local disk, "
        f"convert it there and copy it back. See "
        f"docs/how-to/run-with-database-on-a-network-drive.md.")
    # Chained by hand: 'raise X from Y' is only valid on a raise statement, and
    # this helper returns the exception for the caller to raise.
    explained.__cause__ = exc
    return explained


def open_write_connection(db_path, journal=None, logger=None):
    """Open a connection that preserves an existing database's journal mode.

    A database this call *creates* is set to
    :data:`DEFAULT_NEW_DB_JOURNAL_MODE` (``'DELETE'``, the only mode that works
    on a network or cloud-synced drive); an existing database keeps whatever
    mode it is already in, unless ``journal`` or
    ``TURTLEWAVE_SQLITE_JOURNAL`` explicitly names one. Every connection also
    gets a 60 s busy timeout, which is what lets a per-subject writer coexist
    with concurrent readers (e.g. the review GUI) without ``database is
    locked`` errors; it does not make concurrent *writers* safe -- the
    pipeline runs one writer per subject.

    See ``docs/explanation/database-concurrency-and-journalling.md`` for why a
    new database is created in DELETE rather than WAL, why journal mode is a
    persistent on-disk property, and why that makes an unconditional default
    dangerous; see ``docs/how-to/run-with-database-on-a-network-drive.md`` for
    the task-oriented fix.

    Parameters
    ----------
    db_path : str
        Path to the SQLite database file.
    journal : str or None, optional
        Journal mode to impose. ``None`` (the default) falls back to the
        ``TURTLEWAVE_SQLITE_JOURNAL`` environment variable and, failing that, to
        preserving an existing database's mode /
        :data:`DEFAULT_NEW_DB_JOURNAL_MODE` for a new one.
    logger : logging.Logger or None, optional
        Logger for the mode-in-force INFO line and the not-applied warning.
        Defaults to this module's logger.

    Returns
    -------
    sqlite3.Connection
        Open connection with a 60 s busy timeout and, when SQLite accepted
        it, the requested journal mode.

    Raises
    ------
    ValueError
        If ``journal`` or ``TURTLEWAVE_SQLITE_JOURNAL`` names a mode SQLite
        does not recognise.

    Notes
    -----
    The contract a caller needs:

    * An existing database's mode is read and left alone unless ``journal``
      or ``TURTLEWAVE_SQLITE_JOURNAL`` names one explicitly -- an explicit
      request always overrides, in either direction (including converting a
      ``DELETE``-mode database back to ``WAL``). To convert a database once
      and have it stick, use :func:`set_journal_mode` instead of relying on
      an env var on every run.
    * A database this call creates gets :data:`DEFAULT_NEW_DB_JOURNAL_MODE`
      (``'DELETE'``) when nothing else is requested, so a database created
      straight onto a share or a synced folder is usable from its first write.
      ``TURTLEWAVE_SQLITE_JOURNAL=WAL`` opts back into WAL on local disk.
    * Existence is checked with :func:`os.path.exists` *before* connecting
      (connecting would otherwise create the file). A zero-byte placeholder
      file therefore counts as existing and is left in SQLite's reported
      ``delete`` mode.
    * The 60 s ``timeout`` passed to :func:`sqlite3.connect` is the busy
      timeout, already in force before any pragma runs -- leaving WAL takes
      an exclusive lock and would otherwise fail instantly with
      ``database is locked``.
    * When a mode *is* imposed and SQLite does not honour it, this **warns,
      not raises** -- so a detection run survives another process
      legitimately holding the database. :func:`set_journal_mode` is the
      version of this check that raises, for callers whose only job is the
      conversion.
    * A ``disk I/O error`` raised while opening is re-raised with the
      network-filesystem diagnosis and the fix attached; see
      :func:`_explain_io_error`. ``WAL`` needs a memory-mapped shared-memory
      file that SMB/NFS/mapped-drive/cloud-synced filesystems generally
      cannot provide, which is what SQLite reports as this error.
    * ``OFF`` disables the rollback journal entirely -- a crash or power
      loss mid-transaction leaves the database corrupt, with no atomicity.
      Do not use it on data you cannot regenerate.
    """
    mode = _resolve_journal_mode(journal)
    log = logger if logger is not None else logging.getLogger(__name__)
    # Tested before connect(): connecting creates the file.
    existed = os.path.exists(db_path)
    conn = None
    try:
        # timeout= IS the busy timeout: sqlite3.connect passes it to
        # sqlite3_busy_timeout, so it is already in force before any pragma
        # below. That ordering matters because leaving WAL takes an exclusive
        # lock and would otherwise fail instantly with 'database is locked'.
        conn = sqlite3.connect(db_path, timeout=60.0)

        if mode is None:
            if existed:
                # No mode requested and the database is not ours to re-mode.
                # Read (never set) the current mode and report it, so a run
                # against a DELETE-mode database is visible in the log rather
                # than silent.
                current = str(conn.execute(
                    'PRAGMA journal_mode').fetchone()[0]).lower()
                log.info(
                    f"SQLite journal_mode={current} in force for {db_path} "
                    f"(existing database; mode preserved, not overridden). "
                    f"Set {_JOURNAL_ENV} or pass journal= to impose one.")
                return conn
            # This call is creating the database, so the choice is ours, and it
            # is DELETE: a database born in WAL on a share or a synced folder is
            # unusable (see DEFAULT_NEW_DB_JOURNAL_MODE). Logged, because it is
            # the one place this package decides a persistent on-disk property.
            mode = DEFAULT_NEW_DB_JOURNAL_MODE
            log.info(
                f"Creating {db_path} with SQLite journal_mode={mode.lower()} "
                f"(default for a new database; network- and sync-safe). Set "
                f"{_JOURNAL_ENV}=WAL for WAL on local disk.")

        actual = conn.execute(f'PRAGMA journal_mode={mode}').fetchone()[0]
        if str(actual).upper() != mode:
            log.warning(
                f"Requested SQLite journal_mode={mode} for {db_path} but the "
                f"database is in {str(actual).upper()}. Another connection is "
                f"probably holding it. Set {_JOURNAL_ENV} and/or run "
                f"set_journal_mode() with every other process closed.")
        return conn
    except sqlite3.Error as e:
        # sqlite3.Error, not OperationalError: 'file is not a database' -- the
        # single most likely failure when a path points at an EDF, an XML or a
        # half-copied file -- is a DatabaseError, i.e. a SIBLING of
        # OperationalError, not a subclass. Catching only OperationalError
        # leaked it with the open connection still held and without the
        # network-filesystem diagnosis attached.
        if conn is not None:
            conn.close()
        raise _explain_io_error(e, db_path)


def set_journal_mode(db_path, mode='DELETE', logger=None):
    """Convert an existing database to a different journal mode, permanently.

    The repair for a ``neural_events.db`` stuck in WAL on a network drive: WAL
    is a persistent on-disk property, so a database created by an earlier run
    stays in WAL for every later connection until it is explicitly converted.
    The conversion sticks: :func:`open_write_connection` preserves an existing
    database's mode, so a later detection run will not silently undo this.

    Parameters
    ----------
    db_path : str
        Path to the SQLite database file.
    mode : str, optional
        Target journal mode (default ``'DELETE'``, the network-safe choice).
        Passing ``None`` falls back to ``TURTLEWAVE_SQLITE_JOURNAL`` and raises
        if that is unset too -- unlike :func:`open_write_connection` there is
        nothing sensible to preserve here.
    logger : logging.Logger or None, optional
        Logger for the blocked-checkpoint warning. Defaults to this module's
        logger.

    Returns
    -------
    str
        The journal mode SQLite reports after the change, lower-case as SQLite
        spells it (e.g. ``'delete'``).

    Raises
    ------
    ValueError
        If ``mode`` is not a recognised SQLite journal mode, or resolves to
        nothing at all.
    RuntimeError
        If the mode did not change. Leaving WAL requires an exclusive lock, so
        another open connection blocks the conversion. SQLite signals this two
        different ways -- ``SQLITE_BUSY`` ("database is locked"), or returning
        the *current* mode, i.e. output shaped like success for what was a
        no-op. Both become this one error, because converting is this
        function's only job. Close every review GUI and other process first.
        A ``sqlite3.OperationalError`` that is *not* a lock (notably
        ``disk I/O error``) keeps its class and propagates, so the
        network-filesystem failure is never mis-reported as a lock; only its
        message is rewritten, with the diagnosis and fix, by
        :func:`_explain_io_error`. That applies to the pre-conversion
        checkpoint as much as to the conversion itself -- on a failing share
        the checkpoint is the first write and so usually fails first.

    Notes
    -----
    Checkpointing is not optional here. When the database is in WAL, committed
    data can live in the ``-wal`` sidecar rather than the ``.db`` file, so this
    runs ``PRAGMA wal_checkpoint(TRUNCATE)`` first and checks the returned
    ``(busy, log, checkpointed)`` row. A non-zero ``busy`` means the checkpoint
    was blocked, the ``-wal`` file still holds committed transactions, and a
    later copy of ``neural_events.db`` alone would silently discard them; that
    case is warned about explicitly.

    On a share that is *already* failing, this conversion is itself a write and
    may fail with the same ``disk I/O error``. The reliable recipe is then:
    copy the database to local disk **together with its ``-wal``/``-shm``
    sidecars** (or checkpoint it first), convert it locally, and copy it back.
    Never copy a WAL database without its sidecars.
    """
    mode = _resolve_journal_mode(mode)
    if mode is None:
        # Only reachable via an explicit mode=None with no environment
        # variable. Unlike open_write_connection there is no sane "preserve"
        # fallback here: converting is the entire job.
        raise ValueError(
            f"set_journal_mode needs a target mode: pass mode= (one of "
            f"{', '.join(VALID_JOURNAL_MODES)}) or set {_JOURNAL_ENV}.")
    log = logger if logger is not None else logging.getLogger(__name__)
    # timeout= is the busy timeout; no separate PRAGMA busy_timeout needed.
    conn = sqlite3.connect(db_path, timeout=60.0)
    try:
        # The mode probe and the checkpoint both run BEFORE the journal_mode
        # pragma below, and on a failing share the checkpoint is the first
        # *write* attempted -- so it, not the conversion, is where 'disk I/O
        # error' usually surfaces. Translate it here too, or the user gets the
        # bare error with none of the network-drive guidance. _explain_io_error
        # fails open, so a lock here still propagates unchanged as before.
        try:
            before = str(conn.execute(
                'PRAGMA journal_mode').fetchone()[0]).lower()
            if before == 'wal':
                row = conn.execute('PRAGMA wal_checkpoint(TRUNCATE)').fetchone()
                if row is not None and row[0]:
                    log.warning(
                        f"wal_checkpoint(TRUNCATE) was blocked on {db_path} "
                        f"(busy={row[0]}): committed data may still sit in the "
                        f"-wal sidecar. Copying the .db file alone would lose "
                        f"it.")
        except sqlite3.OperationalError as e:
            raise _explain_io_error(e, db_path)
        try:
            after = str(conn.execute(
                f'PRAGMA journal_mode={mode}').fetchone()[0]).lower()
        except sqlite3.OperationalError as e:
            # A held lock is the expected "another process has it open" case and
            # becomes a RuntimeError with the same actionable message as the
            # silent-no-op case. Anything else -- notably 'disk I/O error', the
            # network-share failure this whole feature exists for -- must
            # propagate unchanged rather than be mis-diagnosed as a lock.
            msg = str(e).lower()
            if 'lock' not in msg and 'busy' not in msg:
                # Still an OperationalError, but with the network-drive
                # diagnosis attached when it is the disk I/O error.
                raise _explain_io_error(e, db_path)
            raise RuntimeError(
                f"Failed to set journal_mode={mode} on {db_path}: {e}. "
                f"Another connection is holding the database. Close every "
                f"GUI/process using it and retry.") from e
        if after != mode.lower():
            raise RuntimeError(
                f"Failed to set journal_mode={mode} on {db_path}: still in "
                f"{after!r}. Another connection is holding the database "
                f"(SQLite reports the current mode instead of erroring). "
                f"Close every GUI/process using it and retry.")
        return after
    finally:
        conn.close()


#: Default basename of the store of record. One database per recording/subject.
#: Kept for folders that already hold one; a new database for a known
#: recording is named by :func:`db_name_for` instead.
DEFAULT_DB_NAME = 'neural_events.db'

#: Suffix of a database named after its recording (4.7):
#: ``<recording stem>_neural_events.db``.
DB_NAME_SUFFIX = '_neural_events.db'


class DatabaseFolderConflict(ValueError):
    """A folder holds two databases that could both be this recording's.

    Raised by :func:`resolve_db_target` when a folder holds both
    ``neural_events.db`` and this recording's ``<stem>_neural_events.db``,
    so it cannot tell which one the run belongs to. Other recordings'
    ``<stem>_neural_events.db`` files are not a conflict: named databases of
    several recordings may sit side by side in one folder.

    Attributes
    ----------
    reason : {'both_names'}
        Always ``'both_names'`` since 4.7.0. (A draft of 4.7 also used
        ``'other_recording'`` for a folder holding only other recordings'
        databases; that case now creates this recording's own database.)
    folder : str
        The folder searched.
    existing : list of str
        Base names of the two conflicting database files.
    recording : str
        Base name of the recording the run is for.
    """

    def __init__(self, message, folder, existing, recording, reason):
        super().__init__(message)
        self.reason = reason
        self.folder = folder
        self.existing = list(existing)
        self.recording = recording


def _recording_path(recording):
    """File path of ``recording``: a path, a Dataset/LargeDataset or MNE Raw.

    Returns ``None`` when no path can be found.
    """
    if recording is None:
        return None
    if isinstance(recording, (str, os.PathLike)):
        text = str(recording).strip()
        return text or None
    fname = getattr(recording, 'filename', None)
    if fname:
        return str(fname)
    fnames = getattr(recording, 'filenames', None)   # mne.io.Raw
    if fnames:
        first = fnames[0]
        return None if first is None else str(first)
    return None


def _recording_stem(recording):
    """File name of ``recording`` without its extension; ``None`` if empty.

    A name starting with a dot (``'.set'``) has no usable stem: naming a
    database after it would create a hidden ``.set_neural_events.db``.
    """
    path = _recording_path(recording)
    if not path:
        return None
    base = os.path.basename(path.rstrip('/\\'))
    if not base or base.startswith('.'):
        return None
    return os.path.splitext(base)[0] or None


def db_name_for(recording):
    """Database file name for a recording: ``<stem>_neural_events.db``.

    Parameters
    ----------
    recording : str, path-like, Dataset or mne.io.Raw
        The recording, or its path. Only the file name is used.

    Returns
    -------
    str
        For ``/data/sub-01/MCI042_BL.set``, ``'MCI042_BL_neural_events.db'``.

    Raises
    ------
    ValueError
        If no file name can be taken from ``recording``, or it starts with a
        dot (``'.set'`` would name a hidden ``.set_neural_events.db``).
    """
    stem = _recording_stem(recording)
    if not stem:
        raise ValueError(f"Cannot name a database after {recording!r}: it has "
                         f"no usable file name (empty, or starting with a "
                         f"dot). Nothing was renamed or created.")
    return stem + DB_NAME_SUFFIX


def is_database_name(name):
    """True for ``neural_events.db`` and ``<stem>_neural_events.db``."""
    base = os.path.basename(str(name))
    return base == DEFAULT_DB_NAME or (base.endswith(DB_NAME_SUFFIX)
                                       and len(base) > len(DB_NAME_SUFFIX))


def _stored_recording_file(db_path):
    """``db_meta['recording_file']`` of a database, read-only; ``None`` when
    absent or unreadable."""
    try:
        uri = 'file:' + urllib.parse.quote(os.path.abspath(db_path)) + '?mode=ro'
        conn = sqlite3.connect(uri, uri=True, timeout=5)
    except sqlite3.Error:
        return None
    try:
        row = conn.execute("SELECT value FROM db_meta WHERE key = "
                           "'recording_file'").fetchone()
        return None if row is None or row[0] is None else str(row[0])
    except sqlite3.Error:
        return None
    finally:
        conn.close()


def _db_in_folder(folder, recording=None):
    """The database a run for ``recording`` uses in ``folder``.

    Order: an existing ``neural_events.db`` (unless its stored
    ``recording_file`` names a recording with another stem that still exists
    beside this one, i.e. another recording in the same folder); an existing
    ``<stem>_neural_events.db``; a new ``<stem>_neural_events.db`` when
    ``recording`` is given; else ``neural_events.db``. Other recordings'
    ``<other stem>_neural_events.db`` files in the folder are ignored, so a
    folder holding several recordings gets one database per recording.
    Raises :class:`DatabaseFolderConflict` when the folder holds both a
    legacy and a named database for this recording.
    """
    legacy = os.path.join(folder, DEFAULT_DB_NAME)
    stem = _recording_stem(recording)
    if stem is None:
        return legacy
    own = os.path.join(folder, stem + DB_NAME_SUFFIX)
    have_legacy, have_own = os.path.isfile(legacy), os.path.isfile(own)
    if have_legacy:
        # A legacy database stamped with another recording that still sits
        # beside this one belongs to that recording (several recordings flat
        # in one folder): leave it alone and give this recording its own.
        # If the stamped recording is gone, this one is most likely it,
        # renamed: keep using the legacy database (the identity check warns,
        # and refuses another length or rate). An unstamped one is used too.
        stored = _stored_recording_file(legacy)
        if stored is not None:
            stored_base = os.path.basename(stored)
            # abspath: a bare 'B.set' means the current directory; strip a
            # trailing separator first so an .mff folder's parent is used.
            rec_path = (_recording_path(recording) or '').rstrip('/\\')
            rec_dir = (os.path.dirname(os.path.abspath(rec_path))
                       if rec_path else '')
            if (os.path.splitext(stored_base)[0] != stem and rec_dir
                    and os.path.exists(os.path.join(rec_dir, stored_base))):
                have_legacy = False
    if have_legacy and have_own:
        raise DatabaseFolderConflict(
            f"{folder!r} holds both {DEFAULT_DB_NAME} and "
            f"{os.path.basename(own)}. Refusing to guess which one this run "
            f"belongs to -- remove or move one, or pass db_path explicitly.",
            folder, sorted([DEFAULT_DB_NAME, os.path.basename(own)]),
            os.path.basename(_recording_path(recording)), 'both_names')
    if have_legacy:
        return legacy
    return own


def existing_db_in(folder):
    """The one existing database in ``folder``, for callers with no recording.

    Parameters
    ----------
    folder : str

    Returns
    -------
    str or None
        ``<folder>/neural_events.db`` when it exists, else the single
        ``<folder>/*_neural_events.db``, else ``None``.

    Raises
    ------
    ValueError
        When the folder holds several databases (one database per
        recording is the rule; which one is meant cannot be guessed).
    """
    if not folder or not os.path.isdir(folder):
        return None
    found = sorted(f for f in os.listdir(folder) if is_database_name(f)
                   and os.path.isfile(os.path.join(folder, f)))
    if len(found) > 1:
        raise ValueError(f"{folder!r} holds several databases ({', '.join(found)}); "
                         f"name the one you mean.")
    return os.path.join(folder, found[0]) if found else None


def resolve_db_target(db_path=None, output_dir=None, logger=None,
                      recording=None):
    """Resolve the SQLite file a detection run writes its events to.

    Single source of truth for "which database?", shared by every detector so
    the spindle, slow-wave, K-complex and PAC paths cannot drift apart. The
    resolution order is:

    1. an explicit ``db_path`` -- a file path is used as given; a path that is
       an existing *directory* becomes a database in that directory (below);
    2. ``output_dir`` -- a database in the parent of ``output_dir``, which is
       the deployment shape in use (``.../<subject>/wonambi/<db>`` beside
       ``.../<subject>/wonambi/<results dir>/``). If ``output_dir`` itself
       already holds a database this run could mean (``neural_events.db``,
       or this recording's ``<stem>_neural_events.db``), the target is
       ambiguous and a ``ValueError`` is raised; that database is never used
       and nothing is created in the parent. Other recordings' databases
       inside ``output_dir`` are ignored;
    3. a database in the current working directory.

    Within a folder the file is, in order: an existing ``neural_events.db``
    (folders from before 4.7 keep it), unless its stored ``recording_file``
    names another recording that still exists beside this one, in which
    case it is that recording's and is skipped (if that file is gone, this
    recording is taken to be it renamed, and the identity check decides);
    an existing
    ``<stem>_neural_events.db``; a new ``<stem>_neural_events.db`` when
    ``recording`` is given; otherwise ``neural_events.db``. One database per
    recording: other recordings' ``<other stem>_neural_events.db`` files in
    the same folder are left alone and this recording gets its own, so
    several recordings kept flat in one folder each get a database. A folder
    holding both ``neural_events.db`` and this recording's named database
    raises :class:`DatabaseFolderConflict`.

    Unlike the code this replaces, an unresolvable target **raises**. The old
    behaviour -- log an error, set ``write_db = False`` and carry on -- turned
    a demanded database write into a silently discarded run, the same class of
    data loss as a ``file_pattern`` that matches nothing.

    Parameters
    ----------
    db_path : str or None, optional
        Explicit database file, or a directory to place the database in.
        Default ``None``.
    output_dir : str or None, optional
        Results directory of the run, used to locate the database when
        ``db_path`` is not given. Default ``None``.
    logger : logging.Logger or None, optional
        Logger for the one-line resolution message. Default ``None``.
    recording : str, path-like, Dataset or mne.io.Raw, optional
        The recording the run is for. Names a new database after it
        (:func:`db_name_for`). ``None`` (default) keeps the pre-4.7 name
        ``neural_events.db``.

    Returns
    -------
    str
        Absolute path of the database file to write. Its parent directory
        exists on return.

    Raises
    ------
    DatabaseFolderConflict
        If the folder holds both ``neural_events.db`` and this recording's
        ``<stem>_neural_events.db`` (a ``ValueError``).
    ValueError
        If ``db_path`` is given but blank, if ``output_dir`` already holds
        ``neural_events.db`` or this recording's database, if the resolved path is an existing directory, or if the
        parent directory does not exist and cannot be created. Every one of
        these means "a database write was asked for and
        no database can be written", which must never be downgraded to a
        no-op.

    Examples
    --------
    >>> resolve_db_target(db_path='/data/sub-01/wonambi/neural_events.db')
    '/data/sub-01/wonambi/neural_events.db'
    >>> resolve_db_target(output_dir='/data/sub-01/wonambi/results',
    ...                   recording='/data/sub-01/S01.set')   # doctest: +SKIP
    '/data/sub-01/wonambi/S01_neural_events.db'
    """
    source = None
    resolved = None

    if db_path is not None:
        if not str(db_path).strip():
            raise ValueError(
                "A database write was requested but db_path is an empty "
                "string. Pass a database file, a directory to create "
                f"the database in, or None to resolve one automatically.")
        candidate = os.path.abspath(os.path.expanduser(str(db_path).strip()))
        if os.path.isdir(candidate):
            resolved = _db_in_folder(candidate, recording)
            source = 'explicit db_path (directory)'
        else:
            resolved = candidate
            source = 'explicit db_path'
    elif output_dir is not None and str(output_dir).strip():
        out = os.path.abspath(os.path.expanduser(str(output_dir).strip()))
        parent = os.path.dirname(out) or out
        # The rule is fixed, never "whichever file happens to exist": the
        # database is the sibling (in the parent of the output directory), so
        # two invocations of one command resolve to one database. A database
        # INSIDE the output directory that this run could mean --
        # neural_events.db, or this recording's <stem>_neural_events.db --
        # makes the target ambiguous, so it is refused before the sibling is
        # resolved rather than silently ignored. Other recordings' databases
        # inside it are not this run's and do not block it.
        stem = _recording_stem(recording)
        candidates = {DEFAULT_DB_NAME}
        if stem:
            candidates.add(stem + DB_NAME_SUFFIX)
        inside = sorted(
            f for f in (os.listdir(out) if os.path.isdir(out) else [])
            if f in candidates and os.path.isfile(os.path.join(out, f)))
        if inside:
            raise ValueError(
                f"Output directory {out!r} already holds a database "
                f"({', '.join(inside)}), but the rule puts the database in "
                f"its parent {parent!r}. Refusing to guess which one this run "
                f"belongs to -- pass db_path explicitly, or move the database "
                f"to the parent folder.")
        resolved = _db_in_folder(parent, recording)
        source = 'sibling of the output directory'
    else:
        resolved = os.path.abspath(_db_in_folder(os.getcwd(), recording))
        source = 'current working directory'

    if os.path.isdir(resolved):
        raise ValueError(
            f"A database write was requested but the resolved target "
            f"{resolved!r} is a directory, not a file ({source}). Pass an "
            f"explicit db_path.")

    parent = os.path.dirname(resolved)
    if parent and not os.path.isdir(parent):
        try:
            os.makedirs(parent, exist_ok=True)
        except OSError as e:
            raise ValueError(
                f"A database write was requested but its directory {parent!r} "
                f"does not exist and could not be created ({e}). Pass an "
                f"explicit db_path to an existing directory, or pass "
                f"write_db=False to run without a database.") from e

    if logger is not None:
        logger.info(f"Database target resolved to {resolved} ({source})")
    return resolved


#: ``db_meta`` keys holding the identity of the recording a database was
#: built from. Stamped by detection (:func:`stamp_recording_identity`), read
#: by :func:`check_recording_identity`.
RECORDING_IDENTITY_KEYS = ('recording_file', 'recording_n_samples',
                           'recording_s_freq', 'recording_start_time')

#: Identity keys whose mismatch means "another recording" (fatal for a write).
#: A different file name or start time alone is a renamed or re-exported
#: file and only warrants a warning.
_FATAL_IDENTITY_KEYS = ('recording_n_samples', 'recording_s_freq')


class RecordingIdentityError(ValueError):
    """The database was built from a recording of another length or rate.

    Attributes
    ----------
    mismatches : list of dict
        As returned by :func:`check_recording_identity`.
    """

    def __init__(self, message, mismatches):
        super().__init__(message)
        self.mismatches = list(mismatches)


def recording_identity(recording):
    """Identity values of a recording, as stored in ``db_meta``.

    Parameters
    ----------
    recording : Dataset, LargeDataset, mne.io.Raw or dict
        A Wonambi ``Dataset`` / :class:`turtlewave_hdEEG.LargeDataset`
        (``filename`` and ``header['n_samples' | 's_freq' | 'start_time']``),
        an MNE ``Raw`` (``filenames[0]``, ``n_times``, ``info['sfreq']``,
        ``info['meas_date']``), or a dict already keyed by
        :data:`RECORDING_IDENTITY_KEYS` (returned normalised).

    Returns
    -------
    dict
        ``{'recording_file': str or None,      # base name, e.g. 'S01.set'
        'recording_n_samples': int or None,
        'recording_s_freq': float or None,
        'recording_start_time': str or None}``  -- ISO 8601; ``None`` when
        unknown or when it is EEGLAB's ``2000-01-01`` placeholder
        (``wonambi.ioeeg.utils.DEFAULT_DATETIME``), which says nothing.
    """
    if isinstance(recording, dict):
        raw = {k: recording.get(k) for k in RECORDING_IDENTITY_KEYS}
    else:
        header = getattr(recording, 'header', None)
        n = s_freq = start = None
        if isinstance(header, dict):
            n, s_freq, start = (header.get('n_samples'), header.get('s_freq'),
                                header.get('start_time'))
        elif hasattr(recording, 'n_times'):              # mne.io.Raw
            info = getattr(recording, 'info', None) or {}
            n, s_freq, start = (recording.n_times, info.get('sfreq'),
                                info.get('meas_date'))
        path = _recording_path(recording)
        raw = {'recording_file': path, 'recording_n_samples': n,
               'recording_s_freq': s_freq, 'recording_start_time': start}

    out = dict.fromkeys(RECORDING_IDENTITY_KEYS)
    f = raw.get('recording_file')
    if f not in (None, ''):
        out['recording_file'] = os.path.basename(str(f).rstrip('/\\'))
    try:
        if raw.get('recording_n_samples') not in (None, ''):
            out['recording_n_samples'] = int(float(raw['recording_n_samples']))
    except (TypeError, ValueError):
        pass
    try:
        if raw.get('recording_s_freq') not in (None, ''):
            out['recording_s_freq'] = float(raw['recording_s_freq'])
    except (TypeError, ValueError):
        pass
    out['recording_start_time'] = _identity_start_text(
        raw.get('recording_start_time'))
    return out


def _identity_start_text(value):
    """ISO text of a start time; ``None`` for absent or the EEGLAB placeholder."""
    if value in (None, ''):
        return None
    try:
        from wonambi.ioeeg.utils import DEFAULT_DATETIME
    except Exception:          # pragma: no cover - wonambi is a hard dependency
        DEFAULT_DATETIME = datetime.datetime(2000, 1, 1)
    if isinstance(value, datetime.datetime):
        if value.replace(tzinfo=None) == DEFAULT_DATETIME:
            return None
        return value.isoformat()
    text = str(value)
    if text.startswith(DEFAULT_DATETIME.isoformat()):
        return None
    return text


def stored_recording_identity(conn):
    """The recording identity stamped in ``db_meta``, or ``None``.

    Read-only: safe on a connection a GUI opened for reading, and on a
    database with no ``db_meta`` table.

    Parameters
    ----------
    conn : sqlite3.Connection

    Returns
    -------
    dict or None
        Same shape as :func:`recording_identity`, or ``None`` when the
        database carries no identity (written before 4.7, or never by
        detection).
    """
    stored = {k: get_db_meta(conn, k) for k in RECORDING_IDENTITY_KEYS}
    if all(v is None for v in stored.values()):
        return None
    return recording_identity(stored)


def check_recording_identity(conn, recording):
    """Compare a recording with the identity stamped in the database.

    Read-only, so the GUIs may call it on any connection. Keys missing on
    either side are not compared.

    Parameters
    ----------
    conn : sqlite3.Connection
    recording : Dataset, LargeDataset, mne.io.Raw or dict
        Anything :func:`recording_identity` accepts.

    Returns
    -------
    list of dict
        One dict per differing key, empty when everything compared matches
        or the database has no identity (use
        :func:`stored_recording_identity` to tell those apart)::

            {'key': 'recording_n_samples',   # a RECORDING_IDENTITY_KEYS name
             'stored': 14155500,             # value in the database
             'current': 14155501,            # value of `recording`
             'fatal': True}                  # n_samples / s_freq differ

        ``fatal`` is True for ``recording_n_samples`` and
        ``recording_s_freq`` (another recording: never write into it, unload
        it), False for ``recording_file`` and ``recording_start_time`` (a
        renamed or re-exported file).
    """
    stored = stored_recording_identity(conn)
    if stored is None:
        return []
    current = recording_identity(recording)
    out = []
    for key in RECORDING_IDENTITY_KEYS:
        a, b = stored[key], current[key]
        if a is None or b is None:
            continue
        if key == 'recording_s_freq':
            same = abs(a - b) <= 1e-6 * max(abs(a), abs(b), 1.0)
        else:
            same = a == b
        if not same:
            out.append({'key': key, 'stored': a, 'current': b,
                        'fatal': key in _FATAL_IDENTITY_KEYS})
    return out


def stamp_recording_identity(conn, recording):
    """Write the recording's identity keys that the database lacks.

    Never overwrites a stored key; call :func:`check_recording_identity`
    first. Detection only -- the GUIs never stamp.

    Parameters
    ----------
    conn : sqlite3.Connection
        Open write connection. Commits.
    recording : Dataset, LargeDataset, mne.io.Raw or dict

    Returns
    -------
    list of str
        The keys written.
    """
    ensure_db_meta_schema(conn)
    current = recording_identity(recording)
    written = []
    for key in RECORDING_IDENTITY_KEYS:
        if current[key] is not None and get_db_meta(conn, key) is None:
            set_db_meta(conn, key, current[key])
            written.append(key)
    return written


def enforce_recording_identity(conn, recording, db_path=None, logger=None,
                               stamp=True):
    """Refuse a write into another recording's database; stamp a new one.

    Called by every detector after the subject guard and before the first
    row is written. A different length or sampling rate raises; a different
    file name or start time only warns (a renamed file). Absent keys are
    then stamped.

    Parameters
    ----------
    conn : sqlite3.Connection
        Open write connection.
    recording : Dataset, LargeDataset, mne.io.Raw or dict
    db_path : str or None, optional
        For the messages.
    logger : logging.Logger or None, optional
    stamp : bool, optional
        Write the absent identity keys afterwards. Default True; False makes
        this a pure check (PAC, which reads events detection wrote).

    Returns
    -------
    list of dict
        The non-fatal mismatches (see :func:`check_recording_identity`).

    Raises
    ------
    RecordingIdentityError
        On an ``n_samples`` or ``s_freq`` mismatch. Nothing is written.
    """
    mism = check_recording_identity(conn, recording)
    where = db_path or 'this database'
    fatal = [m for m in mism if m['fatal']]
    if fatal:
        stored = stored_recording_identity(conn) or {}
        cur = recording_identity(recording)
        raise RecordingIdentityError(
            f"{where} was built from {stored.get('recording_file')} "
            f"({stored.get('recording_n_samples')} samples at "
            f"{stored.get('recording_s_freq')} Hz); this recording is "
            f"{cur.get('recording_file')} ({cur.get('recording_n_samples')} "
            f"samples at {cur.get('recording_s_freq')} Hz). Its events cannot "
            f"be added to that database. Choose the output folder that "
            f"belongs to this recording.", mism)
    if mism and logger is not None:
        logger.warning(
            "%s was built from a recording with %s; this recording has %s. "
            "Length and sampling rate match, so it is treated as the same "
            "recording.", where,
            ", ".join(f"{m['key']}={m['stored']}" for m in mism),
            ", ".join(f"{m['key']}={m['current']}" for m in mism))
    if stamp:
        stamp_recording_identity(conn, recording)
    return mism


class DatabaseInUseError(PermissionError):
    """Another program holds the database (raised by
    :func:`rename_db_to_recording`). A ``PermissionError`` raised by the file
    system itself is NOT this class."""


#: SQLite files that travel with a database.
_DB_SIDECAR_SUFFIXES = ('-journal', '-wal', '-shm')


def rename_db_to_recording(db_path, recording):
    """Rename a database to ``<stem>_neural_events.db`` beside it.

    Moves the ``-journal``, ``-wal`` and ``-shm`` files with it.

    **Close every GUI and script that has the database open first.** This
    function cannot detect every open connection. It refuses when the
    database is locked (a write in progress) and when ``-wal``/``-shm``
    files outlive its own probe connection (a WAL database another program
    holds open), but an idle connection to a database in DELETE (the
    default), TRUNCATE or PERSIST journal mode leaves no trace: the rename
    then succeeds and that program's next write fails (SQLite reports
    "attempt to write a readonly database"); it has to reopen the database
    under its new name. A ``-journal`` file is moved, not taken as a sign of another
    connection: TRUNCATE and PERSIST keep it between transactions.

    Parameters
    ----------
    db_path : str
        The database to rename.
    recording : str, path-like, Dataset or mne.io.Raw
        The recording it belongs to; only its file name is used.

    Returns
    -------
    dict
        ``{'old': str, 'new': str, 'moved': list of str (sidecar base names
        moved), 'skipped': bool}``. ``skipped`` is True, and nothing is
        moved, when the database already has the target name.

    Raises
    ------
    FileNotFoundError
        ``db_path`` does not exist.
    IsADirectoryError
        ``db_path`` is a folder.
    FileExistsError
        The target name already exists in the folder.
    ValueError
        No database name can be made from ``recording`` (empty, or a name
        starting with a dot such as ``'.set'``), or the database's stored
        ``recording_file`` names a recording with another stem.
    DatabaseInUseError
        (a ``PermissionError``) The database is locked, or its
        ``-wal``/``-shm`` files outlived this function's own connection.
    sqlite3.DatabaseError
        ``db_path`` is not a SQLite database (an empty file included).
    OSError
        The file system refused a move. If it refused the database itself,
        nothing moved; if it refused a sidecar, the database is under its new
        name and that sidecar under the old one (after the clean close above a
        leftover ``-journal`` holds no pending transaction).
    """
    db_path = os.path.abspath(str(db_path))
    if os.path.isdir(db_path):
        raise IsADirectoryError(f"{db_path} is a folder, not a database file.")
    if not os.path.isfile(db_path):
        raise FileNotFoundError(f"No such file: {db_path}")
    new = os.path.join(os.path.dirname(db_path), db_name_for(recording))
    if os.path.getsize(db_path) == 0:
        # SQLite would open an empty file as a new, empty database.
        raise sqlite3.DatabaseError(f"{db_path} is empty, not a database.")
    if os.path.abspath(new) == db_path:
        return {'old': db_path, 'new': new, 'moved': [], 'skipped': True}
    if os.path.exists(new):
        raise FileExistsError(
            f"{os.path.basename(new)} already exists in this folder. Nothing "
            f"was renamed.")
    locked = DatabaseInUseError(
        "The database is open in another program (a GUI or a running "
        "detection). Close it and try again.")
    conn = sqlite3.connect(db_path, timeout=0)
    try:
        # Reads the header: raises sqlite3.DatabaseError on a non-database.
        conn.execute("SELECT name FROM sqlite_master LIMIT 1").fetchall()
        stored = get_db_meta(conn, 'recording_file')
        if (stored is not None and os.path.splitext(stored)[0]
                != _recording_stem(recording)):
            raise ValueError(
                f"This database was built from {stored}, not "
                f"{os.path.basename(_recording_path(recording))}. Nothing was "
                f"renamed.")
        try:
            conn.execute('BEGIN EXCLUSIVE')
            conn.rollback()
        except sqlite3.OperationalError as e:
            raise locked from e
    finally:
        conn.close()
    # Closing the last connection to a WAL database checkpoints it and
    # removes -wal/-shm, so if they survive our probe another program holds
    # the database open (an idle WAL reader that BEGIN EXCLUSIVE cannot see).
    if any(os.path.exists(db_path + suf) for suf in ('-wal', '-shm')):
        raise locked
    os.rename(db_path, new)
    moved = []
    for suf in _DB_SIDECAR_SUFFIXES:
        if os.path.exists(db_path + suf):
            os.rename(db_path + suf, new + suf)
            moved.append(os.path.basename(new + suf))
    return {'old': db_path, 'new': new, 'moved': moved, 'skipped': False}


#: Subject-bearing tables consulted by :func:`assert_single_subject`.
#: ``events`` is deliberately absent -- it has no subject column, which is
#: precisely why the guard is needed.
_SUBJECT_TABLES = ('analysed_time', 'detection_runs', 'pac_coupling',
                   'sleep_cycles', 'stage_durations')


def subjects_in_database(conn):
    """Return every subject id already present in a database.

    Parameters
    ----------
    conn : sqlite3.Connection
        Open connection.

    Returns
    -------
    set of str
        Subject ids found across ``analysed_time``, ``detection_runs``,
        ``pac_coupling``, ``sleep_cycles`` and ``stage_durations``, each put
        into the canonical ``sub-`` form by
        :func:`turtlewave_hdEEG.utils.normalize_subject`. NULL and empty ids
        are ignored (rows written before the column existed).

    Notes
    -----
    Normalising here is what makes the comparison in
    :func:`assert_single_subject` an identity test rather than a string test.
    ``ParalCycles`` historically stored whatever it was handed, and the cycle
    how-to tells users to pass the bare folder name, so one recording can
    genuinely carry ``'10sd'`` in ``stage_durations`` and ``'sub-10sd'`` in
    ``analysed_time``. Those are one subject, and comparing the raw strings
    would refuse the recording's own next run.
    """
    from .utils import normalize_subject
    found = set()
    for table in _SUBJECT_TABLES:
        cols = _table_columns(conn, table)
        if not cols or 'subject' not in cols:
            continue
        for (subj,) in conn.execute(
                f"SELECT DISTINCT subject FROM {table} "
                f"WHERE subject IS NOT NULL AND subject != ''"):
            canonical = normalize_subject(str(subj))
            if canonical:
                found.add(canonical)
    return found


def assert_single_subject(conn, subject, db_path=None, logger=None):
    """Refuse to write a second recording's events into another's database.

    One database per recording is the deployment shape, and the schema
    depends on it: ``events`` has **no subject column**, and
    :func:`event_uuid5` keys a row on
    ``(event_type, channel, start_time, method, band, stage)`` only. Two
    subjects sharing a database therefore collide -- identical channel labels
    at identical times produce identical uuids, so the second subject's
    ``INSERT OR REPLACE`` overwrites the first's rows, and a scoped
    re-detection ``DELETE`` (which is also subject-blind) removes the other
    subject's channel outright. ``verify_channel_coverage`` then reports full
    coverage over the wrong data. None of that raises, and none of it is
    recoverable.

    This is the one cheap check that catches it: if the database already
    carries a *different* subject, stop before the first write.

    **Databases written before 4.2 carry no subject at all** -- there was no
    ``analysed_time`` table and ``detection_runs`` had no ``subject`` column.
    Such a database is *unattributed*: it cannot be proved to belong to this
    recording. It is claimed rather than refused -- the subject is stamped on
    and a WARNING names the database, its event count and the subject being
    claimed. Refusing it would cost a manual step on every irreplaceable
    database that already exists while buying very little, because the
    overwrite risk lives in the *second* recording written to a database, and
    once stamped that second recording is refused.

    Parameters
    ----------
    conn : sqlite3.Connection
        Open write connection (schema already ensured).
    subject : str
        Subject this run belongs to, already normalised
        (:func:`turtlewave_hdEEG.utils.normalize_subject`).
    db_path : str or None, optional
        Path used in the message. Default ``None``.
    logger : logging.Logger or None, optional
        Logger for the claim warning and the confirmation line. Default
        ``None``.

    Returns
    -------
    set of str
        The subjects already present (empty for a fresh or unattributed
        database).

    Raises
    ------
    ValueError
        If the database already holds rows for a subject other than
        ``subject``. Both sides of that comparison are normalised, so one
        recording spelled two ways is one subject, not two.
    """
    from .utils import normalize_subject
    subject = normalize_subject(str(subject))
    existing = subjects_in_database(conn)
    others = {s for s in existing if s != subject}
    if others:
        raise ValueError(
            f"{db_path or 'This database'} already holds data for subject(s) "
            f"{sorted(others)}, and this run is subject '{subject}'. One "
            f"database per recording is required: the events table has no "
            f"subject column and event ids are keyed on "
            f"(event_type, channel, start_time, method, band, stage), so a "
            f"second subject's identical channel labels would overwrite the "
            f"first's rows and a scoped re-run would delete them. Point "
            f"db_path at this recording's own neural_events.db.")

    if not existing:
        # No subject named anywhere. If the database already holds events it
        # was written before 4.2 (or by the CSV importers): claim it for this
        # recording and say so loudly, so that from here on a *different*
        # recording is refused.
        n_events = 0
        if _table_columns(conn, 'events'):
            n_events = conn.execute("SELECT COUNT(*) FROM events").fetchone()[0]
        if n_events:
            stamped = 0
            if _table_columns(conn, 'detection_runs'):
                cur = conn.execute(
                    "UPDATE detection_runs SET subject = ? "
                    "WHERE subject IS NULL", (subject,))
                stamped = cur.rowcount if cur.rowcount and cur.rowcount > 0 else 0
                conn.commit()
            if logger is not None:
                if stamped:
                    logger.warning(
                        "%s holds %d event(s) but named no subject (written "
                        "before 4.2). Claiming it for '%s' and stamping %d "
                        "existing detection_runs row(s). From now on a "
                        "different subject is refused. If those events belong "
                        "to another recording, stop and point db_path at this "
                        "recording's own neural_events.db.",
                        db_path or 'This database', n_events, subject, stamped)
                else:
                    # Be honest: nothing was stamped. This run's own
                    # detection_runs row (written moments later by record_run)
                    # is what will attribute the database.
                    logger.warning(
                        "%s holds %d event(s) but named no subject (written "
                        "before 4.2). Claiming it for '%s'. No existing "
                        "detection_runs row could be stamped -- there are "
                        "none with a NULL subject -- so the attribution comes "
                        "from this run's own provenance row. From now on a "
                        "different subject is refused. If those events belong "
                        "to another recording, stop and point db_path at this "
                        "recording's own neural_events.db.",
                        db_path or 'This database', n_events, subject)

    if logger is not None and existing:
        logger.debug(f"Database subject check passed: only '{subject}' present")
    return existing


def recording_root_from_db(db_path):
    """Recording root directory implied by a database path.

    ``neural_events.db`` lives in the recording's ``wonambi`` working
    directory, so the directory that *names* the recording is one level up in
    that layout. Used only as the ``root_dir`` hint for
    :func:`turtlewave_hdEEG.utils.derive_subject`; the subject id it produces
    keys ``analysed_time``, never ``events``.

    Parameters
    ----------
    db_path : str or None
        Path to the database file.

    Returns
    -------
    str or None
        The directory holding the database, with a trailing ``wonambi``
        component stripped, or ``None`` when ``db_path`` is ``None``.

    Examples
    --------
    >>> recording_root_from_db('/data/10sd/wonambi/neural_events.db')
    '/data/10sd'
    >>> recording_root_from_db('/data/10sd/neural_events.db')
    '/data/10sd'
    """
    if not db_path:
        return None
    parent = os.path.dirname(os.path.abspath(str(db_path)))
    if os.path.basename(parent).lower() == 'wonambi':
        return os.path.dirname(parent)
    return parent


def _table_columns(conn, table):
    cur = conn.execute(f"PRAGMA table_info({table})")
    return {row[1] for row in cur.fetchall()}


def verify_channel_coverage(db_path, event_type, method, requested_channels,
                            freq_lower, freq_upper, stage_key, logger=None):
    """Check that every requested channel is accounted for in the database.

    A detection run is complete only if each requested channel either has
    events stored for the run's scope, or carries a ``processing_status`` row
    for that same scope recording ``success = 1``. Counting events alone would
    flag a genuinely event-free channel as a failure; counting status alone
    would miss a channel whose events never reached ``events``. The union of
    the two is the honest check, and it is what lets a batch driver exit
    non-zero instead of printing "All done" over an empty database.

    Two properties are load-bearing, and getting either wrong reproduces the
    silent-success bug this function exists to catch:

    * **``success = 1``, not ``processed = 1``.** ``upsert_processing_status``
      hardcodes ``processed = 1`` and encodes the outcome in ``success``, so
      :func:`record_channel_failure` writes ``processed = 1, success = 0``.
      Filtering on ``processed`` would count a channel that crashed
      mid-detection as covered.
    * **The full scope, not just the event type.** Without the
      method/band/stage columns, a status row left by an earlier run of a
      different method or band masks a channel that never ran in the current
      one.

    The ``events`` half is deliberately NOT scoped by stage. From 4.3 on
    ``events.stage`` holds the run's joined stage token and filtering on it
    would work -- but a database may still hold rows written per-epoch by an
    earlier release, and filtering those out would report a fully-covered
    channel as missing. Two things limit the resulting blind spot. A channel with an in-scope ``success = 0`` row is excluded
    whatever events exist for it, which closes the case where a re-run over a
    narrower stage set crashes on a channel an earlier run had populated. And
    channels vouched for by events alone are returned in ``events_only`` so a
    caller can report how much of its "complete" rests on the weaker
    evidence. A channel killed outright (no status row written at all) whose
    events predate the run is the residual case ``events_only`` exists to
    surface.

    The unscoped fallback fires only on ``sqlite3.OperationalError``, i.e. a
    ``processing_status`` table not yet widened to the per-scope primary key
    by :func:`ensure_direct_write_schema` — the same condition and the same
    handling as :func:`resume_skip_channels`. It still requires
    ``success = 1``.

    Parameters
    ----------
    db_path : str
        Path to the SQLite database.
    event_type : str
        Event type of the run (``'spindle'``, ``'slow_wave'``, ...).
    method : str
        Detection method as stored in ``events.method`` (the unescaped string,
        e.g. ``'AASM/Massimini2004'``).
    requested_channels : list of str
        Channels the run was asked to process.
    freq_lower, freq_upper : float
        Band bounds of the run. Required: they are part of the scope.
    stage_key : str
        Joined stage set of the run (e.g. ``'NREM2NREM3'``). Required: it is
        part of the scope.
    logger : logging.Logger or None, optional
        Logger used to report when the unscoped fallback was taken.

    Returns
    -------
    dict
        ``{'requested': int, 'with_events': int, 'covered': int,
        'missing': list of str, 'complete': bool, 'scoped_status': bool,
        'failed': list of str, 'events_only': list of str}``.
        ``scoped_status`` is False when the unscoped fallback was used;
        ``failed`` lists channels with an in-scope failure; ``events_only``
        lists channels credited by event rows alone, whose evidence cannot be
        stage-scoped. A caller reporting success should report
        ``events_only`` too.
    """
    requested = [str(c) for c in (requested_channels or [])]
    # EVERY key is initialised here, in one place. The early returns below are
    # the "nothing was written" cases -- a missing database, a database with no
    # events table -- and they are exactly the cases a driver is trying to
    # diagnose, so a partial dict turned the intended error message into a
    # KeyError on 'failed'/'events_only' (both cluster drivers dereference them
    # unconditionally). Adding a key to the update at the end of this function
    # means adding it here too.
    result = {'requested': len(requested), 'with_events': 0, 'covered': 0,
              'missing': list(requested), 'complete': not requested,
              'scoped_status': True, 'failed': [], 'events_only': []}

    if not os.path.exists(db_path):
        if logger is not None:
            logger.error(
                "Coverage check: %s does not exist, so none of the %d "
                "requested channel(s) can be accounted for. Check the path "
                "the run was given.", db_path, len(requested))
        return result

    # Read-only, but with the writers' 60 s busy timeout: under DELETE journal
    # mode a writer blocks readers, so Python's 5 s default would fail this
    # coverage check whenever a detection run is mid-write.
    conn = sqlite3.connect(db_path, timeout=60.0)
    try:
        # A file that exists but holds no events table is the other shape of
        # "nothing was written" -- a database created by an aborted run, or a
        # path that is not this pipeline's database. Reported like the missing
        # file rather than raised as a bare 'no such table: events'.
        if not _table_columns(conn, 'events'):
            if logger is not None:
                logger.error(
                    "Coverage check: %s has no 'events' table, so none of the "
                    "%d requested channel(s) can be accounted for. The run "
                    "wrote nothing, or this is not the pipeline's database.",
                    db_path, len(requested))
            return result
        # NOTE: the events half is not scoped by stage. events.stage holds the
        # run's joined token ('NREM2NREM3') from 4.3 on, but rows written by
        # an earlier release hold the per-epoch stage ('NREM2') and filtering
        # on either spelling alone would reject the other's valid rows. Two
        # mitigations below: an in-scope FAILURE always wins over event
        # evidence, and channels credited by events alone are counted and
        # reported.
        with_events = {str(r[0]) for r in conn.execute('''
            SELECT DISTINCT channel FROM events
            WHERE event_type = ? AND method = ?
              AND freq_lower = ? AND freq_upper = ?
            ''', (event_type, method, float(freq_lower),
                  float(freq_upper))).fetchall()}

        if not _table_columns(conn, 'processing_status'):
            # Events but no status table at all (a database built purely by an
            # old CSV import). Nothing to add to the event evidence; the
            # fallback query below would raise 'no such table' from inside the
            # except handler and escape this function.
            succeeded, failed = set(), set()
            if logger is not None:
                logger.warning(
                    "processing_status table absent from %s; coverage rests "
                    "on event rows alone, so a channel that legitimately "
                    "detected nothing cannot be distinguished from a lost "
                    "one.", db_path)
            return _finish_coverage(result, requested, with_events,
                                    succeeded, failed)

        try:
            succeeded = {str(r[0]) for r in conn.execute('''
                SELECT channel FROM processing_status
                WHERE event_type = ? AND method = ? AND freq_lower = ?
                  AND freq_upper = ? AND stage = ? AND success = 1
                ''', (event_type, method, float(freq_lower), float(freq_upper),
                      stage_key)).fetchall()}
            # A channel that FAILED in exactly this scope is never covered,
            # whatever events an earlier run over a different stage set left
            # behind. This is what closes the stage-scope leak: run A over
            # NREM2+NREM3 leaves Cz events; run B over NREM3 only crashes on
            # Cz; run B must not be credited by run A's rows.
            failed = {str(r[0]) for r in conn.execute('''
                SELECT channel FROM processing_status
                WHERE event_type = ? AND method = ? AND freq_lower = ?
                  AND freq_upper = ? AND stage = ? AND success = 0
                ''', (event_type, method, float(freq_lower), float(freq_upper),
                      stage_key)).fetchall()}
        except sqlite3.OperationalError:
            # processing_status not yet migrated to the wide schema; the scope
            # columns do not exist. Same fallback as resume_skip_channels.
            result['scoped_status'] = False
            if logger is not None:
                logger.warning(
                    "processing_status has no per-scope columns (unmigrated "
                    "database); falling back to an event_type-only status "
                    "check. A status row from a different method or band "
                    "cannot be distinguished.")
            succeeded = {str(r[0]) for r in conn.execute(
                "SELECT channel FROM processing_status "
                "WHERE event_type = ? AND success = 1",
                (event_type,)).fetchall()}
            failed = {str(r[0]) for r in conn.execute(
                "SELECT channel FROM processing_status "
                "WHERE event_type = ? AND success = 0",
                (event_type,)).fetchall()} - succeeded
    finally:
        conn.close()

    return _finish_coverage(result, requested, with_events, succeeded, failed)


def _finish_coverage(result, requested, with_events, succeeded, failed):
    """Fold the three channel sets into the coverage dict.

    Shared by :func:`verify_channel_coverage`'s normal path and its
    "status table absent" path so both produce a dict with the same keys.

    Parameters
    ----------
    result : dict
        The pre-initialised coverage dict, updated in place.
    requested : list of str
        Channels the run asked for, in order.
    with_events : set of str
        Channels holding event rows for the scope.
    succeeded : set of str
        Channels with an in-scope ``success = 1`` status row.
    failed : set of str
        Channels with an in-scope ``success = 0`` status row.

    Returns
    -------
    dict
        ``result``, updated.
    """
    covered = (with_events | succeeded) - failed
    missing = [c for c in requested if c not in covered]
    # Channels vouched for by events alone, with no status row for this exact
    # scope. Their events may predate this run (they cannot be stage-scoped),
    # so this is the weaker half of the evidence and the caller should say so.
    events_only = [c for c in requested
                   if c in covered and c not in succeeded]
    result.update({
        'with_events': len(with_events & set(requested)),
        'covered': len(requested) - len(missing),
        'missing': missing,
        'complete': not missing,
        'failed': sorted(failed & set(requested)),
        'events_only': events_only,
    })
    return result


def guard_run_id(conn, event_type, method, freq_lower=None, freq_upper=None,
                 force=False, logger=None):
    """Refuse a CSV import that would blank direct-written provenance.

    The CSV importers write with ``INSERT OR REPLACE`` keyed on a
    deterministic event UUID, and their column list has no ``run_id``. So
    re-importing a CSV over rows that the direct-to-database path wrote
    replaces those rows with ``run_id = NULL``, severing them from their
    ``detection_runs`` provenance without any error. This guard detects that
    situation before the write loop starts.

    A database with no ``run_id`` column at all (one built entirely by the
    legacy CSV path) has nothing to protect: the function returns 0 rather
    than raising an ``OperationalError`` on the missing column.

    Parameters
    ----------
    conn : sqlite3.Connection
        Open connection to the target database.
    event_type : str
        Event type being imported (``'spindle'``, ``'slow_wave'``, ...).
    method : str
        Detection method being imported.
    freq_lower, freq_upper : float or None, optional
        Band bounds narrowing the scope. Omitted from the check when None.
    force : bool, optional
        Proceed (with a warning) instead of raising.
    logger : logging.Logger or None, optional
        Logger for the warning emitted when ``force`` is True.

    Returns
    -------
    int
        Number of direct-written rows found in the scope (0 when the column
        is absent or nothing matches).

    Raises
    ------
    RuntimeError
        If direct-written rows exist in the scope and ``force`` is False.
    """
    if 'run_id' not in _table_columns(conn, 'events'):
        return 0

    sql = ("SELECT COUNT(*) FROM events "
           "WHERE run_id IS NOT NULL AND event_type = ? AND method = ?")
    params = [event_type, method]
    if freq_lower is not None:
        sql += " AND freq_lower = ?"
        params.append(float(freq_lower))
    if freq_upper is not None:
        sql += " AND freq_upper = ?"
        params.append(float(freq_upper))

    n_rows = conn.execute(sql, params).fetchone()[0]
    if not n_rows:
        return 0

    band = ''
    if freq_lower is not None and freq_upper is not None:
        band = f" {fmt_freq_token(freq_lower, freq_upper)}"
    scope = f"event_type={event_type!r}, method={method!r}{band}"

    if force:
        if logger is not None:
            logger.warning(
                f"force=True: importing over {n_rows} direct-written row(s) "
                f"({scope}); their run_id provenance will be cleared.")
        return n_rows

    raise RuntimeError(
        f"Refusing to import: {n_rows} row(s) in this scope ({scope}) were "
        f"written by the direct-to-database path and carry a run_id linking "
        f"them to detection_runs. A CSV import is INSERT OR REPLACE and would "
        f"blank that run_id. Re-run detection with write_db=True to update "
        f"them, or pass force=True to overwrite and lose the provenance link.")


#: ``pac_coupling.reject_types`` of a row whose reject set is unknown: every
#: row written before 4.8 (migrated by :func:`ensure_pac_schema`), a CSV
#: back-fill that was not told the set, and a row an older TurtleWave writes
#: into a migrated database (the column default). Not a valid reject key, so
#: it can never be mistaken for a set, including ``''`` (rejected nothing).
PAC_REJECT_NOT_RECORDED = '<not recorded>'

_PAC_COLUMNS_SQL = """
        -- Natural key
        subject TEXT NOT NULL,
        channel TEXT NOT NULL,
        event_type TEXT NOT NULL,       -- 'slow_wave', 'spindle', 'sw_spindle'
        method TEXT NOT NULL,           -- detector / pairing method token
        stage TEXT NOT NULL,            -- combined stage string (e.g. 'NREM2NREM3')
        phase_freq_lower REAL NOT NULL,
        phase_freq_upper REAL NOT NULL,
        amp_freq_lower REAL NOT NULL,
        amp_freq_upper REAL NOT NULL,
        -- reject_key of the annotation types excluded (4.8); see
        -- PAC_REJECT_NOT_RECORDED for rows whose set is unknown.
        reject_types TEXT NOT NULL DEFAULT '<not recorded>',

        -- Coupling metrics (NaN stored as NULL)
        mi_raw REAL,
        mi_norm REAL,
        median_mi_pval REAL,
        preferred_phase_rad REAL,
        preferred_phase_deg REAL,
        mean_vector_length REAL,
        rho REAL,
        rayleigh_z REAL,
        rayleigh_p REAL,

        -- Number of artefact-free segments/events actually coupled.
        -- NOT NULL by design: a row with an unrecoverable event count is
        -- rejected upstream and flagged for re-run, never stored as 0/NULL.
        n_events INTEGER NOT NULL,

        -- Provenance
        idpac TEXT,                     -- str(tuple) of (method, surrogate, correction)
        ref_chan TEXT,
        invert INTEGER,                 -- 0/1 polarity flag actually used
        turtlewave_version TEXT,
        processing_timestamp TEXT,
        source_path TEXT,

        PRIMARY KEY (subject, channel, event_type, method, stage,
                     phase_freq_lower, phase_freq_upper,
                     amp_freq_lower, amp_freq_upper, reject_types)
"""


def ensure_pac_schema(conn, logger=None):
    """Create the ``pac_coupling`` table and its indexes if absent.

    Purely additive: it never touches ``events``, ``processing_status``,
    ``sleep_cycles`` or ``stage_durations``. The primary key is the natural
    key of a PAC result (subject, channel, event type, method, stage, the
    phase/amplitude frequency bounds and, from 4.8, the reject set), so a
    re-run with identical parameters replaces its own row rather than
    inserting a duplicate, and a run under another reject set adds rows
    beside the stored ones instead of replacing them, as ``analysed_time``
    does.

    A table made before 4.8 has no ``reject_types`` column. It is migrated in
    place in one transaction (SQLite cannot alter a primary key, so it is a
    create/copy/drop/rename): the rows are kept and labelled
    :data:`PAC_REJECT_NOT_RECORDED`, because the set they were computed under
    was never stored and cannot be recovered (any caller could pass any
    set).

    What the migration keeps, skips and loses:

    * **Kept.** Every row, with the values of every column the 4.8 table
      has. Views whose SQL mentions ``pac_coupling``, and the indexes and
      triggers defined on the table or on those views (including
      user-created ones), are dropped for the rename and recreated from
      their stored SQL.
    * **Skipped, with a warning that quotes the SQL.** Any such view, index
      or trigger whose SQL names a column the old table had and the new one
      does not (a user-added column), matched as a whole word anywhere in
      its SQL, so one that only mentions the name in a string literal or on
      another table is skipped too. SQLite does not check column names in a
      trigger or view body when it creates one, so recreating such a trigger
      would make every later PAC insert fail with "no such column". A
      recreated view is also read with a zero-row ``SELECT``; one that fails
      is dropped again and logged the same way. Recreate a skipped object by
      hand from the logged SQL if it still means something.
    * **Lost.** The data in user-added columns (the new table does not have
      them). A trigger on another table that writes to or reads such a
      column is not looked at and will fail when it fires.

    If SQLite rolls the transaction back part-way (it ends the transaction
    itself on some errors), the function raises ``sqlite3.OperationalError``
    instead of committing and reporting a migration. ``PRAGMA
    legacy_alter_table`` is switched on for the rename and then put back to
    the value it had. The migration does not VACUUM, so the database file
    does not shrink. Idempotent; the journal mode is not touched.

    This lives in ``dbwrite`` rather than ``pacprocessor`` so that
    :func:`ensure_direct_write_schema` can create the table on every detection
    run. A reader (review GUI, analysis notebook) then never hits
    ``OperationalError: no such table: pac_coupling`` on a database where PAC
    has not been run yet — it sees an empty table, which is the truth.

    Parameters
    ----------
    conn : sqlite3.Connection
        Open write connection. The caller owns the connection lifecycle;
        this function commits but does not close.
    logger : logging.Logger or None, optional
        Logger for the one-line migration notice. Default ``None``.

    Returns
    -------
    None
    """
    conn.execute("CREATE TABLE IF NOT EXISTS pac_coupling (%s)"
                 % _PAC_COLUMNS_SQL)
    old_cols = _table_columns(conn, 'pac_coupling')
    if 'reject_types' not in old_cols:
        conn.commit()
        views = conn.execute(
            "SELECT name, sql FROM sqlite_master WHERE type = 'view' "
            "AND sql LIKE '%pac_coupling%'").fetchall()
        # Indexes and triggers on the table go with DROP TABLE, and INSTEAD
        # OF triggers on a view go with DROP VIEW. Automatic indexes (the
        # primary key's) have NULL sql and are rebuilt by the CREATE TABLE.
        owners = ['pac_coupling'] + [v[0] for v in views]
        attached = conn.execute(
            "SELECT type, name, sql FROM sqlite_master "
            "WHERE type IN ('index', 'trigger') AND tbl_name IN (%s) "
            "AND sql IS NOT NULL ORDER BY type, name"
            % ",".join("?" * len(owners)), owners).fetchall()
        legacy = conn.execute("PRAGMA legacy_alter_table").fetchone()
        legacy = int(legacy[0]) if legacy else 0
        skipped = []
        try:
            conn.execute("BEGIN")
            for name, _sql in views:
                conn.execute(f'DROP VIEW "{name}"')
            conn.execute("DROP TABLE IF EXISTS pac_coupling_new")
            conn.execute("CREATE TABLE pac_coupling_new (%s)"
                         % _PAC_COLUMNS_SQL)
            new_cols = _table_columns(conn, 'pac_coupling_new')
            keep = [c for c in old_cols if c in new_cols]
            # Columns of the old table the new one lacks (user-added ones).
            dropped = sorted(set(old_cols) - set(new_cols))
            dropped_re = (re.compile(r'(?<![\w$])(%s)(?![\w$])' % "|".join(
                re.escape(c) for c in dropped), re.IGNORECASE)
                if dropped else None)
            n = conn.execute(
                "INSERT INTO pac_coupling_new (%s, reject_types) "
                "SELECT %s, ? FROM pac_coupling"
                % (", ".join(keep), ", ".join(keep)),
                (PAC_REJECT_NOT_RECORDED,)).rowcount
            conn.execute("DROP TABLE pac_coupling")
            # Legacy rename: do not re-parse every other view in the schema
            # (one that names a missing table would abort the rename).
            conn.execute("PRAGMA legacy_alter_table = ON")
            conn.execute(
                "ALTER TABLE pac_coupling_new RENAME TO pac_coupling")
            for kind, name, sql in ([('view', v[0], v[1]) for v in views]
                                    + list(attached)):
                hit = dropped_re.search(sql) if dropped_re else None
                if hit:
                    # SQLite would accept it (it does not check names in a
                    # trigger or view body) and fail on every later use.
                    skipped.append((kind, name, sql, (
                        "it names %r, a column the migrated table does not "
                        "have" % hit.group(1))))
                    continue
                try:
                    conn.execute(sql)
                    if kind == 'view':
                        conn.execute(
                            'SELECT * FROM "%s" LIMIT 0'
                            % name.replace('"', '""')).fetchall()
                except sqlite3.Error as exc:
                    # A failed statement rolls back only itself; the
                    # transaction and the migrated rows stay.
                    if kind == 'view':
                        conn.execute('DROP VIEW IF EXISTS "%s"'
                                     % name.replace('"', '""'))
                    skipped.append((kind, name, sql, str(exc)))
            if not conn.in_transaction:
                raise sqlite3.OperationalError(
                    "pac_coupling migration: SQLite ended the transaction "
                    "part-way, so the migration did not complete; nothing "
                    "was committed by this call. Check the database and "
                    "retry.")
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.execute("PRAGMA legacy_alter_table = %d" % legacy)
        if logger is not None:
            logger.info(
                "Migrated pac_coupling: added reject_types to the key; %d "
                "stored row(s) labelled %r (their reject set was never "
                "stored).", n, PAC_REJECT_NOT_RECORDED)
        for kind, name, sql, why in skipped:
            msg = ("pac_coupling migration: %s %r no longer applies to the "
                   "migrated table and was NOT recreated (%s). Its SQL was: "
                   "%s")
            if logger is not None:
                logger.warning(msg, kind, name, why, sql)
            else:
                logging.getLogger('turtlewave_hdEEG.dbwrite').warning(
                    msg, kind, name, why, sql)

    conn.execute('CREATE INDEX IF NOT EXISTS idx_pac_subject ON pac_coupling(subject)')
    conn.execute('CREATE INDEX IF NOT EXISTS idx_pac_channel ON pac_coupling(channel)')
    conn.execute('CREATE INDEX IF NOT EXISTS idx_pac_method_stage ON pac_coupling(method, stage)')
    conn.commit()


def scoring_hash(source):
    """SHA-1 of the scoring content that drives the density denominator.

    Stored in ``analysed_time.annotation_hash`` and
    ``detection_runs.annotation_hash`` so a re-scored XML is visible: the
    density denominator and the events of a run must come from one scoring.

    The hash covers only what the denominator depends on, for ONE rater:

    * every epoch as ``(start, end, stage, quality)``, sorted;
    * every event of a rejection type
      (:data:`turtlewave_hdEEG.utils.KNOWN_REJECT_TYPES`) as
      ``(type, name, start, end, chan)``, sorted.

    XML formatting, the rater's ``created``/``modified`` stamps, cycle
    markers, bookmarks, other raters and detector events (spindles, slow
    waves written back into the file) do not change it, so a Wonambi
    ``save()`` or ``clear_cycles()`` is not mistaken for a re-score. Reject
    events under a custom name outside ``KNOWN_REJECT_TYPES`` are not
    covered.

    Parameters
    ----------
    source : Annotations, CustomAnnotations, str or None
        An annotations object (its current rater, as the detector used it) or
        an XML path (its first rater, which is what Wonambi opens as
        current).

    Returns
    -------
    str or None
        40-character hex digest; ``None`` when nothing can be read.
    """
    import hashlib
    import json as _json
    import xml.etree.ElementTree as ET
    from .utils import KNOWN_REJECT_TYPES

    if source is None:
        return None
    rater = None
    if not isinstance(source, (str, os.PathLike)):
        try:
            rater = source.rater
        except Exception:
            rater = None
        if rater is None or not hasattr(rater, 'find'):
            rater = None
            source = (getattr(source, 'xml_file', None)
                      or getattr(source, 'annot_file', None))
            if source is None:
                return None
    if rater is None:
        try:
            rater = ET.parse(str(source)).getroot().find('rater')
        except (OSError, ET.ParseError):
            return None
        if rater is None:
            return None

    def _txt(el, tag):
        child = el.find(tag)
        return '' if child is None or child.text is None else child.text.strip()

    def _num(text):
        try:
            return repr(round(float(text), 6))
        except ValueError:
            return text

    epochs = []
    stages = rater.find('stages')
    if stages is not None:
        for ep in stages.iter('epoch'):
            epochs.append((_num(_txt(ep, 'epoch_start')),
                           _num(_txt(ep, 'epoch_end')),
                           _txt(ep, 'stage'), _txt(ep, 'quality')))
    events = []
    ev_root = rater.find('events')
    if ev_root is not None:
        for et in ev_root.iter('event_type'):
            etype = et.get('type')
            if etype not in KNOWN_REJECT_TYPES:
                continue
            for ev in et.iter('event'):
                events.append((etype, _txt(ev, 'event_name'),
                               _num(_txt(ev, 'event_start')),
                               _num(_txt(ev, 'event_end')),
                               _txt(ev, 'event_chan')))
    payload = _json.dumps({'epochs': sorted(epochs), 'events': sorted(events)},
                          separators=(',', ':'))
    return hashlib.sha1(payload.encode('utf-8')).hexdigest()


def ensure_analysed_time_schema(conn, logger=None):
    """Create the ``analysed_time`` table if absent, and migrate a pre-4.4 one.

    ``analysed_time`` holds the **density denominator**: the artefact-free
    in-stage seconds actually fed to the detector, per sleep stage. It is the
    one quantity a density cannot be derived from ``events`` alone, so it is
    stored once at detection time and every density is computed on read from
    it (see :mod:`turtlewave_hdEEG.density`).

    It is keyed on ``(subject, stage, reject_types)`` because the reject set
    *defines* the denominator: a run that kept arousal epochs analysed more
    seconds than one that dropped them, and the two must never be mixed.
    ``stage_durations`` is deliberately NOT a fallback -- that table holds raw
    hypnogram time with no artefact subtraction, and dividing an artefact-free
    numerator by it re-introduces the artefact-scaled under-estimation of
    density that 4.0 removed.

    Before 4.4 the key carried only ``(reject_artifacts, reject_arousals)``, so
    a run that also excluded ``Move`` (the 4.4 default) or ``Resp``/``Snore``
    wrote a row with the SAME key as a run that did not, silently replacing a
    denominator computed over different time. This function migrates such a
    table in place: the ``reject_types`` column is added, back-filled from the
    two booleans (which is what those rows actually used -- no pre-4.4 run
    could reject anything else), and the primary key is rebuilt. SQLite cannot
    alter a primary key, so the migration is a create/copy/drop/rename inside
    one transaction; it is idempotent and a no-op on a current database.

    The ``reject_artifacts``/``reject_arousals`` integer columns are KEPT and
    populated as membership of ``reject_types``, so a reader written against
    the old schema keeps working (it just cannot see the other types).

    Parameters
    ----------
    conn : sqlite3.Connection
        Open write connection. Commits, does not close.
    logger : logging.Logger or None, optional
        Logger for the one-line migration notice. Default ``None``.

    Returns
    -------
    None
    """
    conn.execute('''
    CREATE TABLE IF NOT EXISTS analysed_time (
        subject TEXT NOT NULL,
        stage TEXT NOT NULL,              -- single scored stage, e.g. 'NREM2'
        reject_types TEXT NOT NULL,       -- sorted key, e.g. 'Arousal,Artefact,Move'
        reject_artifacts INTEGER NOT NULL, -- kept: membership, for old readers
        reject_arousals INTEGER NOT NULL,  -- kept: membership, for old readers

        analysed_seconds REAL NOT NULL,   -- artefact-free in-stage seconds
        artefact_seconds_excluded REAL,   -- in-stage seconds removed
        epoch_length REAL,                -- 30, or median epoch on a cut file
        source TEXT,                      -- 'detection' | 'backfill' | ...
        annotation_file TEXT,
        turtlewave_version TEXT,
        processing_timestamp TEXT,
        annotation_hash TEXT,             -- scoring_hash of the scoring (4.7)

        PRIMARY KEY (subject, stage, reject_types)
    )''')

    # Pre-4.4 table: add the column and rebuild the primary key around it.
    cols = _table_columns(conn, 'analysed_time')
    if cols and 'reject_types' not in cols:
        if logger is not None:
            logger.info(
                "Migrating analysed_time to the reject_types key: the stored "
                "denominators are re-keyed from (reject_artifacts, "
                "reject_arousals) to the explicit reject set those two "
                "booleans imply.")
        # Python's sqlite3 runs DDL in autocommit mode, so a CREATE TABLE is
        # NOT undone by the rollback that follows a failure here. Without this
        # drop, one failed migration would leave analysed_time_new behind and
        # every retry would fail on "table already exists" -- locking the
        # database out of the migration permanently. The stored denominators
        # themselves are safe either way: they live in rows, which the rollback
        # does undo.
        conn.execute('DROP TABLE IF EXISTS analysed_time_new')

        # v_event_density SELECTs from analysed_time, and SQLite >= 3.25
        # reparses every view when a table is renamed: with the view in place
        # the ALTER below fails with "error in view v_event_density: no such
        # table: main.analysed_time" -- which would be EVERY database written
        # since 4.2, aborting the detector at connection time. Drop it for the
        # duration and rebuild it from this release's definition afterwards
        # (the view is derived, so nothing is lost; ensure_direct_write_schema
        # recreates it unconditionally too, but this function is also called
        # on its own by store_analysed_time).
        # The same holds for its reviewed twin (v_event_density_reviewed),
        # which also reads analysed_time.
        had_views = [src for src, view in _DENSITY_VIEW_SOURCES.items()
                     if conn.execute(
                         "SELECT name FROM sqlite_master WHERE type='view' "
                         "AND name=?", (view,)).fetchall()]
        for src in had_views:
            conn.execute(f'DROP VIEW IF EXISTS {_DENSITY_VIEW_SOURCES[src]}')
        conn.execute('''
        CREATE TABLE analysed_time_new (
            subject TEXT NOT NULL,
            stage TEXT NOT NULL,
            reject_types TEXT NOT NULL,
            reject_artifacts INTEGER NOT NULL,
            reject_arousals INTEGER NOT NULL,
            analysed_seconds REAL NOT NULL,
            artefact_seconds_excluded REAL,
            epoch_length REAL,
            source TEXT,
            annotation_file TEXT,
            turtlewave_version TEXT,
            processing_timestamp TEXT,
            PRIMARY KEY (subject, stage, reject_types)
        )''')
        # The derivation is the only one that can be true of a pre-4.4 row:
        # those runs could reject Artefact and/or Arousal and nothing else, and
        # the key is sorted, so 'Arousal' precedes 'Artefact'.
        conn.execute('''
        INSERT OR REPLACE INTO analysed_time_new
            (subject, stage, reject_types, reject_artifacts, reject_arousals,
             analysed_seconds, artefact_seconds_excluded, epoch_length,
             source, annotation_file, turtlewave_version, processing_timestamp)
        SELECT subject, stage,
               CASE
                 WHEN reject_artifacts AND reject_arousals THEN 'Arousal,Artefact'
                 WHEN reject_artifacts THEN 'Artefact'
                 WHEN reject_arousals THEN 'Arousal'
                 ELSE ''
               END,
               reject_artifacts, reject_arousals,
               analysed_seconds, artefact_seconds_excluded, epoch_length,
               source, annotation_file, turtlewave_version, processing_timestamp
        FROM analysed_time''')
        try:
            conn.execute('DROP TABLE analysed_time')
            conn.execute('ALTER TABLE analysed_time_new RENAME TO analysed_time')
        except Exception:
            # Undo the copied rows and remove the half-built table, so the
            # database is exactly as it was and the next call can retry. The
            # view is derived from the tables, so putting it back restores the
            # database completely.
            for stmt in ('ROLLBACK', 'DROP TABLE IF EXISTS analysed_time_new'):
                try:
                    conn.execute(stmt)
                except Exception:
                    pass
            for src in had_views:
                ensure_density_view(conn, source=src)
            raise
        for src in had_views:
            ensure_density_view(conn, source=src)

    # 4.7: which scoring the denominator came from. Additive; older rows
    # stay NULL and are never compared.
    if 'annotation_hash' not in _table_columns(conn, 'analysed_time'):
        conn.execute("ALTER TABLE analysed_time ADD COLUMN annotation_hash TEXT")
        if logger is not None:
            logger.info("Migrated analysed_time table: added column "
                        "annotation_hash")

    conn.execute('CREATE INDEX IF NOT EXISTS idx_analysed_time_subject '
                 'ON analysed_time(subject)')

    # Per-cycle coverage on cut recordings (4.5). Separate from analysed_time
    # so the whole-night denominator and v_event_density are untouched.
    conn.execute('''
    CREATE TABLE IF NOT EXISTS analysed_time_cycles (
        subject TEXT NOT NULL,
        method TEXT NOT NULL,             -- cycle definition, '2022' | '1979'
        cycle_number INTEGER NOT NULL,
        stage TEXT NOT NULL,              -- single scored stage, e.g. 'NREM2'
        reject_types TEXT NOT NULL,       -- sorted key, as in analysed_time

        fullnight_seconds REAL,           -- 30 s x full-night epochs of stage
        removed_seconds REAL,             -- of those, cut out of the file
        masked_seconds REAL,              -- in the file but Poor or rejected
        analysed_seconds REAL,            -- artefact-free, fed to detectors
        coverage REAL,                    -- analysed / fullnight; NULL if 0
        low_coverage INTEGER,             -- analysed < coverage floor
        coverage_floor_seconds REAL,

        annotation_file TEXT,
        turtlewave_version TEXT,
        processing_timestamp TEXT,

        PRIMARY KEY (subject, method, cycle_number, stage, reject_types)
    )''')
    conn.commit()


def record_analysed_time(conn, subject, stage, analysed_seconds,
                         artefact_seconds_excluded=None, reject_artifacts=None,
                         reject_arousals=None, epoch_length=30,
                         source='detection', annotation_file=None,
                         reject_types=None, annotation_hash=None):
    """Insert-or-replace one ``analysed_time`` row (one stage).

    Parameters
    ----------
    conn : sqlite3.Connection
        Open write connection (schema already ensured).
    subject : str
        Subject identifier, as resolved by
        :func:`turtlewave_hdEEG.utils.derive_subject`.
    stage : str
        A single scored stage label (e.g. ``'NREM2'``). Never a joined set --
        a combined denominator is the sum of its stage rows, computed on read.
    analysed_seconds : float
        Artefact-free in-stage seconds fed to the detector.
    artefact_seconds_excluded : float or None, optional
        In-stage seconds removed by artefact/arousal rejection. Default
        ``None``.
    reject_artifacts, reject_arousals : bool or None, optional
        Deprecated shims resolved through
        :func:`turtlewave_hdEEG.utils.resolve_reject_types`. Default ``None``.
    epoch_length : float, optional
        Nominal scoring epoch length in seconds. Default ``30``.
    source : str, optional
        Provenance tag: ``'detection'`` when written by a detection run.
        Default ``'detection'``.
    annotation_file : str or None, optional
        Scoring file the denominator was computed from. Default ``None``.
    reject_types : str or iterable of str or None, optional
        The reject set this denominator was computed under. Part of the primary
        key, stored as :func:`turtlewave_hdEEG.utils.reject_key`. ``None`` with
        both booleans ``None`` resolves to
        :data:`turtlewave_hdEEG.utils.DEFAULT_REJECT_TYPES`. Default ``None``.
    annotation_hash : str or None, optional
        :func:`scoring_hash` of the scoring. Default ``None``.

    Returns
    -------
    None

    Notes
    -----
    ``subject`` is normalised through
    :func:`turtlewave_hdEEG.utils.normalize_subject` here as well as at
    resolution time, so a caller reaching this function directly cannot key
    one recording under two spellings.
    """
    from .utils import normalize_subject, reject_key, resolve_reject_types
    resolved = resolve_reject_types(reject_types, reject_artifacts,
                                    reject_arousals)
    conn.execute('''
    INSERT OR REPLACE INTO analysed_time
        (subject, stage, reject_types, reject_artifacts, reject_arousals,
         analysed_seconds, artefact_seconds_excluded, epoch_length, source,
         annotation_file, turtlewave_version, processing_timestamp,
         annotation_hash)
    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
    ''', (
        str(normalize_subject(subject)), str(stage), reject_key(resolved),
        1 if 'Artefact' in resolved else 0, 1 if 'Arousal' in resolved else 0,
        float(analysed_seconds),
        None if artefact_seconds_excluded is None else float(artefact_seconds_excluded),
        None if epoch_length is None else float(epoch_length),
        source, annotation_file,
        provenance()['turtlewave_version'],
        datetime.datetime.now().isoformat(),
        annotation_hash,
    ))


def store_analysed_time(conn, subject, annotations, dataset, stages,
                        reject_artifacts=None, reject_arousals=None,
                        epoch_length=30,
                        source='detection', annotation_file=None, logger=None,
                        strict=False, reject_types=None):
    """Compute and store the density denominators for a detection run.

    Wraps :func:`turtlewave_hdEEG.utils.build_density_denominators` -- the same
    artefact-free-time computation the (now deprecated) CSV density exporters
    used -- and writes one ``analysed_time`` row per requested stage, so
    density can be derived from the database alone afterwards.

    Failures are logged and swallowed **by default**: a denominator that
    cannot be computed must not lose a detection run that already succeeded,
    and the consequence stays visible because
    :func:`density.event_density` refuses to invent a denominator and reports
    the missing rows.

    That contract is right for a detector and wrong for a caller whose whole
    job is this write -- a back-fill has nothing else to lose and needs to
    know. Such a caller passes ``strict=True`` and gets the exception. The
    default is unchanged, so the three detectors keep behaving exactly as
    before.

    Parameters
    ----------
    conn : sqlite3.Connection
        Open write connection (schema already ensured).
    subject : str
        Subject identifier keying the rows.
    annotations : instance of Annotations
        Scoring handed to the detector.
    dataset : instance of Dataset
        Used only for ``header['s_freq']``.
    stages : list of str or None
        The stages the run detected on. ``None`` or empty stores nothing (an
        all-stage run has no defined per-stage denominator here).
    reject_artifacts, reject_arousals : bool or None, optional
        Deprecated shims for ``reject_types``. Default ``None``.
    epoch_length : float, optional
        Nominal scoring epoch length in seconds, stored as given for a
        uniform grid. Default ``30``. When ``annotations`` has variable-length
        epochs (a cut recording's exact epochs) the median epoch duration is
        stored instead (:func:`turtlewave_hdEEG.timeline.nominal_epoch_length`);
        it describes the file and is never a multiplier for epoch counts.
    source : str, optional
        Provenance tag. Default ``'detection'``.
    annotation_file : str or None, optional
        Scoring file path for provenance. Default ``None``.
    logger : logging.Logger or None, optional
        Logger for the per-stage summary. Default ``None``.
    strict : bool, optional
        Re-raise instead of swallowing; treat an empty ``stages``, and a
        denominator that comes out as zero seconds for every requested stage,
        as errors rather than as a warning and a stored row. For callers whose
        only purpose is this write (the migration back-fill). Default
        ``False``.
    reject_types : str or iterable of str or None, optional
        The run's reject set; stored as the key of every row written. ``None``
        with both booleans ``None`` resolves to
        :data:`turtlewave_hdEEG.utils.DEFAULT_REJECT_TYPES`. Default ``None``.

    Returns
    -------
    dict
        ``{stage: analysed_seconds}`` for the rows written (empty on failure
        when ``strict`` is False).

    Raises
    ------
    Exception
        Only when ``strict`` is True: whatever the denominator computation
        raised, or ``ValueError`` for an empty ``stages`` or an all-zero
        denominator.
    """
    if not stages:
        msg = ("No stage list for this run, so no density denominator was "
               "stored. Density for this scope will be unavailable until a "
               "stage-scoped run or a back-fill writes analysed_time.")
        if strict:
            raise ValueError(msg)
        if logger is not None:
            logger.warning(msg)
        return {}

    from .utils import build_density_denominators, resolve_reject_types
    from .timeline import nominal_epoch_length
    epoch_length = nominal_epoch_length(annotations, epoch_length)

    # Resolve ONCE, so the set the denominator is computed with and the set it
    # is keyed under cannot differ.
    resolved = resolve_reject_types(reject_types, reject_artifacts,
                                    reject_arousals, logger_=logger)

    written = {}
    ensure_analysed_time_schema(conn, logger=logger)

    # A re-scored XML replaces the denominator rows of this key, but the
    # events of channels detected under the old scoring stay. Say so.
    from .utils import normalize_subject, reject_key
    ann_hash = scoring_hash(annotations if annotations is not None
                            else annotation_file)
    if ann_hash is not None:
        old = {r[0] for r in conn.execute(
            "SELECT DISTINCT annotation_hash FROM analysed_time WHERE "
            "subject = ? AND reject_types = ? AND annotation_hash IS NOT NULL",
            (str(normalize_subject(subject)), reject_key(resolved)))}
        if old - {ann_hash}:
            (logger or logging.getLogger('turtlewave_hdEEG.dbwrite')).warning(
                "The scoring file %s changed since earlier runs on subject "
                "'%s' (its staging or rejection events differ from the ones "
                "their density denominator was computed from). The "
                "denominator is replaced with this scoring's. Events other "
                "methods or channels detected under the old scoring stay, and "
                "their densities mix two scorings (density column "
                "scoring_changed). %s", annotation_file, subject,
                SCORING_CHANGED_ADVICE)
    # All-or-nothing: a partial denominator is worse than none, because a
    # stage whose row was written before the failure looks complete on read.
    # A plain `return {}` would leave those rows pending in the connection's
    # open transaction, and the next write_channel_events commit would commit
    # them. The savepoint makes the rollback real.
    conn.execute("SAVEPOINT tw_analysed_time")
    try:
        dd = build_density_denominators(
            annotations, dataset, reject_types=list(resolved),
            stage_list=list(stages), stages_present=(), logger=logger)
        for stg in sorted({str(s) for s in stages}):
            clean_sec, artefact_sec = dd.analysed_seconds(stg)
            record_analysed_time(
                conn, subject, stg, clean_sec,
                artefact_seconds_excluded=artefact_sec,
                reject_types=list(resolved),
                epoch_length=epoch_length, source=source,
                annotation_file=annotation_file, annotation_hash=ann_hash)
            written[stg] = clean_sec
    except Exception as e:
        try:
            conn.execute("ROLLBACK TO SAVEPOINT tw_analysed_time")
            conn.execute("RELEASE SAVEPOINT tw_analysed_time")
        except Exception:
            pass
        if logger is not None:
            logger.error(
                f"Could not store the density denominator (analysed_time) for "
                f"subject '{subject}': {e}. No partial rows were kept; "
                f"detection results are unaffected, but density will be "
                f"unavailable for this scope until it is back-filled.",
                exc_info=True)
        if strict:
            raise
        return {}

    # A denominator of zero seconds across EVERY requested stage means the
    # scoring produced nothing usable -- an unreadable or epoch-less
    # annotation file yields this rather than an exception, because
    # build_density_denominators is deliberately tolerant. For a detector that
    # is survivable (the row is written, and density reports a zero
    # denominator as NaN with a warning rather than as a density of 0). For a
    # caller whose only job is this write it is a failure with a
    # success-shaped return, so strict must not let it pass.
    if strict and not sum(written.values()):
        conn.execute("ROLLBACK TO SAVEPOINT tw_analysed_time")
        conn.execute("RELEASE SAVEPOINT tw_analysed_time")
        raise ValueError(
            f"The density denominator for subject '{subject}' came out as "
            f"0 seconds for every requested stage ({sorted(written)}). The "
            f"scoring could not be read, contains no scored epochs, or has "
            f"none of these stages -- build_density_denominators reports that "
            f"as zero time rather than raising. No row was kept: a "
            f"zero-second denominator is not a denominator, and storing it "
            f"would make every density in this scope NaN with no explanation "
            f"of why. Check the annotation file.")

    conn.execute("RELEASE SAVEPOINT tw_analysed_time")
    conn.commit()
    if logger is not None:
        summary = ", ".join(f"{k}={v / 60.0:.2f} min"
                            for k, v in sorted(written.items()))
        logger.info(
            f"Stored density denominators for subject '{subject}' "
            f"(analysed time free of {', '.join(resolved) or 'nothing'}): "
            f"{summary}")
    return written


def store_cycle_analysed_time(conn, subject, method, cycles, timeline,
                              annotations, stages, reject_types=None,
                              coverage_floor_min=5.0, annotation_file=None,
                              logger=None):
    """Replace the ``analysed_time_cycles`` rows of one subject and method.

    For each cycle and stage: how much of the cycle's full-night stage time
    is in the cut file, how much of that the detectors analysed, and whether
    that is enough to use.

    Parameters
    ----------
    conn : sqlite3.Connection
        Open write connection. Commits, does not close.
    subject : str
        Subject id (normalised here).
    method : str
        Cycle definition the cycles came from.
    cycles : list of dict
        Cut-file cycles: ``cycle_number``, cut seconds in ``nrem_start_sec``
        / ``rem_end_sec`` (on exact-epoch edges) and the original-night
        ``nrem_start_orig`` / ``rem_end_orig``, which give the cycle's
        full-night epoch range. Cycles from ``cycleprocessor._cycles_to_cut``
        and cycles rebuilt from stored ``sleep_cycles`` rows both qualify;
        without ``*_orig`` the full-night epoch indices
        (``nrem_start_epoch`` ... ``rem_end_epoch``) are used. An empty list
        deletes this scope's rows and writes none.
    timeline : RecordingTimeline
        The cut file's map with its full-night ``stages``.
    annotations : object
        The cut file's annotations (``get_stage_intervals()`` and the Wonambi
        reading API used by
        :func:`turtlewave_hdEEG.utils.compute_analysed_seconds`).
    stages : sequence of str
        Wonambi stage names to report, e.g. ``['NREM2', 'NREM3']``.
    reject_types : sequence of str or None, optional
        Reject set (resolved through
        :func:`turtlewave_hdEEG.utils.resolve_reject_types`; part of the key).
    coverage_floor_min : float, optional
        ``low_coverage`` is 1 when analysed time is under this many minutes.
        Default 5.0.
    annotation_file : str or None, optional
        Provenance.
    logger : logging.Logger or None, optional

    Returns
    -------
    int
        Rows written.

    Notes
    -----
    Per cycle ``[lo, hi)`` on the cut file and stage ``s``:

    * ``fullnight_seconds`` = ``timeline.epoch_length`` x full-night epochs
      of ``s`` in ``[nrem_start_orig, rem_end_orig)``;
    * ``in_cut`` = summed duration of the XML epochs of ``s`` wholly inside
      ``[lo, hi]``; ``removed_seconds = fullnight - in_cut``;
    * ``analysed_seconds`` = :func:`compute_analysed_seconds` with
      ``cycle=(lo, hi)``; ``masked_seconds = in_cut - analysed``;
    * ``coverage = analysed / fullnight`` (NULL when ``fullnight`` is 0).

    Exact-epoch edges are rounded to whole seconds (at most 0.5 s per splice
    edge), so ``in_cut`` can exceed ``fullnight`` by a few seconds; the
    differences are floored at 0 and ``coverage`` capped at 1.
    """
    from .timeline import stage_name_for_code
    from .utils import (compute_analysed_seconds, normalize_subject,
                        reject_key, resolve_reject_types)
    log = logger if logger is not None else logging.getLogger(__name__)
    subject = normalize_subject(str(subject))
    resolved = resolve_reject_types(reject_types)
    key = reject_key(resolved)
    stages = [str(s) for s in stages]
    floor = 60.0 * float(coverage_floor_min)
    full_names = [stage_name_for_code(c) for c in timeline.fullnight_hypnogram()]
    L = float(timeline.epoch_length)
    ivals = annotations.get_stage_intervals()
    prov = provenance()
    now = datetime.datetime.now().isoformat()

    ensure_analysed_time_schema(conn, logger=logger)
    placeholders = ",".join("?" * len(stages))
    conn.execute(
        f"DELETE FROM analysed_time_cycles WHERE subject = ? AND method = ? "
        f"AND reject_types = ? AND stage IN ({placeholders})",
        (subject, str(method), key, *stages))
    rows = []
    for cyc in cycles:
        lo, hi = float(cyc['nrem_start_sec']), float(cyc['rem_end_sec'])
        # The cycle's full-night epochs, from its original-night bounds
        # (which sit on the 30 s grid); epoch indices only as a fallback.
        if cyc.get('nrem_start_orig') is not None and \
                cyc.get('rem_end_orig') is not None:
            first = int(round(float(cyc['nrem_start_orig']) / L))
            stop = int(round(float(cyc['rem_end_orig']) / L))
        else:
            first = int(cyc['nrem_start_epoch'])
            stop = 1 + (int(cyc['rem_end_epoch'])
                        if cyc['rem_end_epoch'] >= cyc['rem_start_epoch']
                        else int(cyc['nrem_end_epoch']))
        for stg in stages:
            fullnight = L * sum(1 for n in full_names[first:stop] if n == stg)
            in_cut = sum(e - s for s, e, st in ivals
                         if st == stg and s >= lo and e <= hi) \
                if hi > lo else 0.0
            analysed = 0.0
            if in_cut > 0:
                analysed, _ = compute_analysed_seconds(
                    annotations, stg, reject_types=list(resolved),
                    s_freq=timeline.s_freq, cycle=(lo, hi), logger_=log)
            coverage = (min(analysed / fullnight, 1.0) if fullnight > 0
                        else None)
            rows.append((
                subject, str(method), int(cyc['cycle_number']), stg, key,
                float(fullnight), max(float(fullnight) - in_cut, 0.0),
                max(in_cut - analysed, 0.0), float(analysed), coverage,
                1 if analysed < floor else 0, floor,
                None if annotation_file is None else str(annotation_file),
                prov['turtlewave_version'], now))
    conn.executemany('''
        INSERT OR REPLACE INTO analysed_time_cycles
            (subject, method, cycle_number, stage, reject_types,
             fullnight_seconds, removed_seconds, masked_seconds,
             analysed_seconds, coverage, low_coverage, coverage_floor_seconds,
             annotation_file, turtlewave_version, processing_timestamp)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)''', rows)
    conn.commit()
    n_low = sum(r[10] for r in rows)
    log.info(
        "Stored %d analysed_time_cycles row(s) for subject '%s', method '%s' "
        "(%d cycle(s) x %d stage(s); %d under the %.1f min coverage floor).",
        len(rows), subject, method, len(cycles), len(stages), n_low,
        float(coverage_floor_min))
    return len(rows)


def subject_has_cycles(conn, subject, methods=('2022', '1979')):
    """Report whether a subject's cycles and stage durations are already stored.

    Parameters
    ----------
    conn : sqlite3.Connection
        Open connection.
    subject : str
        Subject id, in any spelling (normalised here).
    methods : sequence of str, optional
        Cycle definitions that must ALL be present for the answer to be True.
        Default ``('2022', '1979')``.

    Returns
    -------
    bool
        True when ``sleep_cycles`` holds at least one row for this subject
        under every method in ``methods`` **and** ``stage_durations`` holds
        its row. Anything less is False, so a partially-populated database is
        completed rather than left half-done.

    Notes
    -----
    Matches every stored spelling of the subject id, not just the canonical
    one: ``ParalCycles`` historically stored whatever it was handed, so one
    recording can carry ``'10sd'`` in one table and ``'sub-10sd'`` in another.
    """
    from .utils import normalize_subject
    subject = normalize_subject(str(subject))

    def _matches(table):
        cols = _table_columns(conn, table)
        if not cols or 'subject' not in cols:
            return []
        return [str(r[0]) for r in conn.execute(
            f"SELECT DISTINCT subject FROM {table} "
            f"WHERE subject IS NOT NULL AND subject != ''")
            if normalize_subject(str(r[0])) == subject]

    cyc_spellings = _matches('sleep_cycles')
    if not cyc_spellings:
        return False
    placeholders = ",".join("?" * len(cyc_spellings))
    stored_methods = {str(r[0]) for r in conn.execute(
        f"SELECT DISTINCT method FROM sleep_cycles "
        f"WHERE subject IN ({placeholders})", cyc_spellings)}
    if not set(str(m) for m in methods).issubset(stored_methods):
        return False
    return bool(_matches('stage_durations'))


class _StageIntervalHypnogram:
    """Cycle-detection view of an object that only has ``get_stage_intervals``.

    Supplies ``get_hypnogram``, ``epochs``, ``epoch_durations`` and
    ``has_uniform_epochs`` from the ``(start, end, stage)`` list and passes
    every other attribute (``annot_file``, cycle-marker methods) through.

    Parameters
    ----------
    source : object
        Object exposing ``get_stage_intervals()``.
    """

    def __init__(self, source):
        self._source = source

    def __getattr__(self, name):
        return getattr(self._source, name)

    def get_stage_intervals(self):
        return sorted(((float(s), float(e), str(st)) for s, e, st
                       in self._source.get_stage_intervals()),
                      key=lambda x: x[0])

    @property
    def epochs(self):
        return [{'start': s, 'end': e, 'stage': st}
                for s, e, st in self.get_stage_intervals()]

    def get_hypnogram(self):
        from .annotation import HYPNOGRAM_CODES
        return [HYPNOGRAM_CODES.get(st, -1)
                for _, _, st in self.get_stage_intervals()]

    def epoch_durations(self):
        return [e - s for s, e, _ in self.get_stage_intervals()]

    def has_uniform_epochs(self, tol=1e-6):
        d = self.epoch_durations()
        return not d or (max(d) - min(d)) <= tol


def _subject_rows_spellings(conn, table, subject):
    """Stored spellings of ``subject`` in ``table`` (normalised match)."""
    from .utils import normalize_subject
    canonical = normalize_subject(str(subject))
    if 'subject' not in (_table_columns(conn, table) or ()):
        return []
    return [str(r[0]) for r in conn.execute(
        f"SELECT DISTINCT subject FROM {table} "
        f"WHERE subject IS NOT NULL AND subject != ''")
        if normalize_subject(str(r[0])) == canonical]


def subject_cycles_unavailable(conn, subject):
    """Whether a subject is stored as having no computable sleep cycles.

    A cut recording staged from its stage events has no full-night
    hypnogram, so no cycles are ever stored for it; what is stored is a
    ``stage_durations`` row with ``time_base='cut'``. That row is the record
    of "cycles unavailable", so later detection runs can skip the step.

    Parameters
    ----------
    conn : sqlite3.Connection
    subject : str
        Subject id, any spelling.

    Returns
    -------
    bool
        True when ``stage_durations`` holds a ``time_base='cut'`` row for the
        subject and ``sleep_cycles`` holds none.
    """
    if 'time_base' not in (_table_columns(conn, 'stage_durations') or ()):
        return False
    sd = _subject_rows_spellings(conn, 'stage_durations', subject)
    if not sd:
        return False
    placeholders = ",".join("?" * len(sd))
    n_cut = conn.execute(
        f"SELECT COUNT(*) FROM stage_durations WHERE subject IN "
        f"({placeholders}) AND time_base = 'cut'", sd).fetchone()[0]
    return bool(n_cut) and not _subject_rows_spellings(conn, 'sleep_cycles',
                                                       subject)


def fill_cycle_coverage_from_stored(conn, annotations, subject, methods,
                                    stages, reject_types=None, logger=None):
    """Write missing ``analysed_time_cycles`` rows from the stored cycles.

    Used when a cut recording's cycles are already in ``sleep_cycles`` and a
    detection run brings a stage or reject set with no coverage rows. The
    stored cycles (whatever thresholds produced them) are kept; only the
    coverage of that scope is computed, from their cut-file bounds and their
    ``*_orig`` full-night bounds.

    Parameters
    ----------
    conn : sqlite3.Connection
    annotations : object
        The cut file's annotations; its sidecar supplies the full-night
        hypnogram (:func:`turtlewave_hdEEG.timeline.load_sidecar_for`).
    subject : str
    methods : sequence of str
        Cycle definitions whose stored cycles get rows.
    stages : sequence of str
    reject_types : sequence of str or None, optional
    logger : logging.Logger or None, optional

    Returns
    -------
    int
        Rows written; 0 when there is no full-night sidecar.

    Raises
    ------
    timeline.SidecarMismatchError
        The sidecar no longer matches the annotation file.
    """
    from .timeline import load_sidecar_for
    annot_file = getattr(annotations, 'annot_file', None)
    tl = (load_sidecar_for(annot_file, annotations, require=False)
          if annot_file else None)
    if tl is None or not tl.stages or not stages:
        return 0
    spellings = _subject_rows_spellings(conn, 'sleep_cycles', subject)
    if not spellings:
        return 0
    placeholders = ",".join("?" * len(spellings))
    floor_rows = conn.execute(
        "SELECT coverage_floor_seconds FROM analysed_time_cycles "
        "WHERE subject = ? AND coverage_floor_seconds IS NOT NULL LIMIT 1",
        (spellings[0],)).fetchall() \
        if _table_columns(conn, 'analysed_time_cycles') else []
    floor_min = floor_rows[0][0] / 60.0 if floor_rows else 5.0
    total = 0
    for m in methods:
        rows = conn.execute(
            f"SELECT cycle_number, nrem_start, rem_end, nrem_start_orig, "
            f"rem_end_orig FROM sleep_cycles WHERE subject IN ({placeholders}) "
            f"AND method = ? AND time_base = 'cut' ORDER BY cycle_number",
            (*spellings, str(m))).fetchall()
        if not rows:
            continue
        cycles = [{'cycle_number': r[0], 'nrem_start_sec': r[1],
                   'rem_end_sec': r[2], 'nrem_start_orig': r[3],
                   'rem_end_orig': r[4]} for r in rows]
        total += store_cycle_analysed_time(
            conn, subject, m, cycles, tl, annotations, stages,
            reject_types=reject_types, coverage_floor_min=floor_min,
            annotation_file=annot_file, logger=logger)
    return total


def _cycle_coverage_missing(conn, subject, stages, reject_types):
    """Whether a cut recording's stored cycles lack coverage rows for a scope.

    Parameters
    ----------
    conn : sqlite3.Connection
    subject : str
        Canonical subject id.
    stages : sequence of str or None
        The run's stages; ``None`` checks nothing.
    reject_types : sequence of str or None
        The run's reject set.

    Returns
    -------
    bool
        True when ``sleep_cycles`` holds cut-time-base cycles for the subject
        and ``analysed_time_cycles`` has no row for at least one of
        ``stages`` under this reject set.
    """
    if not stages:
        return False
    from .utils import reject_key, resolve_reject_types
    if 'time_base' not in (_table_columns(conn, 'sleep_cycles') or ()):
        return False
    n_cut = conn.execute(
        "SELECT COUNT(*) FROM sleep_cycles WHERE subject = ? AND "
        "time_base = 'cut'", (subject,)).fetchone()[0]
    if not n_cut:
        return False
    if not _table_columns(conn, 'analysed_time_cycles'):
        return True
    key = reject_key(resolve_reject_types(reject_types))
    have = {r[0] for r in conn.execute(
        "SELECT DISTINCT stage FROM analysed_time_cycles WHERE subject = ? "
        "AND reject_types = ?", (subject, key))}
    return any(str(s) not in have for s in stages)


def ensure_cycles_populated(conn, annotations, subject, db_path=None,
                            methods=('2022', '1979'), tag_method='2022',
                            epoch_length=30, force=False, logger=None,
                            stages=None, reject_types=None):
    """Fill ``sleep_cycles`` and ``stage_durations`` during a detection run.

    Before this existed both tables were created by every run and filled by
    none: only the standalone cycle script ever populated them, so a database
    produced entirely through the GUI had two empty tables and
    ``events.cycle`` NULL on every row.

    Two properties are load-bearing:

    * **The annotation XML is never written.** ``write_xml=False`` and
      ``plot=False`` are passed unconditionally and are not exposed as
      arguments. A detection run reads the scoring; it must not modify the
      file a human rater owns, and a marker write is a silent modification of
      the input.
    * **The caller's connection is reused.** Opening a second write connection
      while a detector holds one is a writer-vs-writer collision under DELETE
      journal mode -- the network-drive failure mode 4.0.2 was cut for.

    ``events.cycle`` is deliberately NOT tagged here: this runs before the
    channel loop, when the run's rows do not exist yet, and a table-wide
    tagging pass would renumber an earlier run's events. Tagging is
    :func:`tag_run_cycles`, called after the loop with the run's own id.

    Every failure is caught and logged: a completed detection must never be
    lost to a cycle-detection problem, and the two tables are recoverable
    afterwards with ``examples/`` cycle backfill.

    Parameters
    ----------
    conn : sqlite3.Connection
        The detector's open write connection.
    annotations : object
        Annotation wrapper exposing ``get_hypnogram()`` and ``epochs``
        (:class:`turtlewave_hdEEG.annotation.CustomAnnotations`), or any
        object with ``get_stage_intervals()`` returning ``(start, end,
        stage)`` per epoch, which is read through that. A plain Wonambi
        ``Annotations`` has none of these; that is detected and skipped with
        a warning rather than raising.
    subject : str
        Subject id keying the two tables.
    db_path : str or None, optional
        Path of the database ``conn`` is on, for messages. Default ``None``.
    methods : sequence of str, optional
        Cycle definitions to store. Default ``('2022', '1979')`` -- both are
        stored, keyed by ``(subject, method)``, so neither definition is lost.
    tag_method : str, optional
        The definition that will own ``events.cycle`` (used by
        :func:`tag_run_cycles`). Default ``'2022'``.
    epoch_length : float, optional
        Scoring epoch length in seconds. Default ``30``.
    force : bool, optional
        Recompute even when the subject already has cycles stored. Default
        ``False`` (a no-op on the second and later detectors of a run).
    logger : logging.Logger or None, optional
        Logger for the summary and any failure. Default ``None``.
    stages : sequence of str or None, optional
        The detection run's stages, given ``analysed_time_cycles`` rows on a
        cut recording. When the subject's cycles are already stored but lack
        rows for one of these stages (under ``reject_types``), the rows are
        computed from the STORED cycles (:func:`fill_cycle_coverage_from_stored`);
        stored cycles are never re-detected here unless ``force``. Default
        ``None`` (the cycle module's default stages).
    reject_types : sequence of str or None, optional
        The detection run's reject set, keying ``analysed_time_cycles``.
        Default ``None`` (library default).

    Returns
    -------
    dict or None
        ``{method: [cycle dicts]}`` when cycles were computed, ``{}`` when the
        subject already had them (no-op), or ``None`` when the step was
        skipped or failed.
    """
    log = logger if logger is not None else logging.getLogger(__name__)
    if annotations is None:
        log.warning(
            "No annotations available, so sleep cycles and stage durations "
            "were not stored. events.cycle will stay NULL.")
        return None
    if not hasattr(annotations, 'get_hypnogram'):
        if hasattr(annotations, 'get_stage_intervals'):
            annotations = _StageIntervalHypnogram(annotations)
        else:
            log.warning(
                "The annotation object (%s) has neither get_hypnogram() nor "
                "get_stage_intervals(), so sleep cycles and stage durations "
                "were not stored. Pass a turtlewave_hdEEG.CustomAnnotations "
                "to have them filled automatically.",
                type(annotations).__name__)
            return None

    try:
        from .utils import normalize_subject
        if not force and subject_has_cycles(conn, subject, methods=methods):
            # Stored cycles are never re-detected here: they may come from
            # user-chosen thresholds (a backfill with wake_thresh=2, say), and
            # a detection run only ever knows the library defaults. A cut
            # recording missing coverage rows for this run's scope gets them
            # computed from the stored cycles instead.
            if _cycle_coverage_missing(conn, normalize_subject(str(subject)),
                                       stages, reject_types):
                n = fill_cycle_coverage_from_stored(
                    conn, annotations, subject, methods, stages,
                    reject_types=reject_types, logger=log)
                log.info(
                    "Sleep cycles already stored for '%s' (not re-detected); "
                    "added %d analysed_time_cycles row(s) for stages %s.",
                    subject, n, list(stages))
            else:
                log.debug(
                    "Sleep cycles and stage durations are already stored for "
                    "'%s'; not recomputing.", subject)
            return {}
        if not force and subject_cycles_unavailable(conn, subject):
            log.info(
                "Sleep cycles are unavailable for '%s' (staged from stage "
                "events, so there is no full-night hypnogram); stage "
                "durations are already stored. Not recomputing.", subject)
            return {}

        # Lazy import: keeps dbwrite free of an import edge on cycleprocessor
        # (which imports dbwrite) at module load.
        from .cycleprocessor import finalize_cycles_and_durations
        cycles = finalize_cycles_and_durations(
            annotations, db_path, subject=subject, methods=tuple(methods),
            tag_method=tag_method,
            # Not arguments: a detection run must never touch the rater's XML
            # and must never block on plotting.
            write_xml=False, plot=False,
            epoch_length=epoch_length, conn=conn,
            tag_events=False, log_level=log.level or logging.INFO,
            stages=stages, reject_types=reject_types)
        log.info(
            "Stored sleep cycles for subject '%s': %s (annotation XML NOT "
            "modified). events.cycle is tagged after detection, from '%s'.",
            subject,
            ", ".join(f"{m}={len(c)}" for m, c in cycles.items()) or 'none',
            tag_method)
        return cycles
    except ValueError as e:
        # A ValueError here is bad input rather than a transient failure --
        # almost always an unusable annotation file (an empty or entirely
        # unscored hypnogram). Back-filling re-runs the same call on the same
        # inputs, so it would fail identically; telling the user to back-fill
        # (as the generic handler below does) would just waste their time.
        log.error(
            "Could not store sleep cycles / stage durations for subject "
            "'%s': %s. Detection results are unaffected, but back-filling "
            "would fail the same way: fix the cause first -- usually the "
            "annotation file, so check that this is the right XML for the "
            "recording and that its sleep scoring has been saved -- and only "
            "then re-run turtlewave_hdEEG.finalize_cycles_and_durations.",
            subject, e, exc_info=True)
        return None
    except Exception as e:
        log.error(
            "Could not store sleep cycles / stage durations for subject "
            "'%s': %s. Detection results are unaffected; back-fill them with "
            "turtlewave_hdEEG.finalize_cycles_and_durations.", subject, e,
            exc_info=True)
        return None


def tag_run_cycles(conn, subject, run_id=None, method='2022', logger=None):
    """Write ``events.cycle`` for one detection run from the stored cycles.

    Reads ``sleep_cycles`` rather than re-detecting, so the numbering in
    ``events.cycle`` is by construction the same one the table holds, and the
    hypnogram is read once per run instead of once per detector.

    Scoped to ``run_id`` by default so a detection annotates the rows it just
    wrote and leaves every other run's ``cycle`` alone.

    When ``sleep_cycles`` holds nothing for this subject and method, the scope
    is *cleared* rather than left alone: an empty table is the stored answer
    "this recording has no cycles", and a surviving tag from an earlier run
    would contradict it. This mirrors
    :meth:`~turtlewave_hdEEG.cycleprocessor.ParalCycles.tag_events_with_cycles`
    being a replacement, not an append.

    Parameters
    ----------
    conn : sqlite3.Connection
        The detector's open write connection.
    subject : str
        Subject whose cycles to apply, in any spelling.
    run_id : str or None, optional
        Restrict the update to this run's rows. ``None`` tags every row (the
        backfill case). Default ``None``.
    method : str, optional
        Which stored cycle definition owns ``events.cycle``. Default
        ``'2022'``.
    logger : logging.Logger or None, optional
        Logger for the count and any failure. Default ``None``.

    Returns
    -------
    int
        Number of event rows tagged. 0 when no cycles are stored -- in which
        case the scope was cleared, not skipped -- and 0 on failure, which is
        logged, never raised, so a completed detection is never lost to a
        tagging problem.
    """
    log = logger if logger is not None else logging.getLogger(__name__)
    try:
        from .utils import normalize_subject
        from .cycleprocessor import ParalCycles

        pc = ParalCycles(log_level=log.level or logging.INFO)
        canonical = normalize_subject(str(subject))
        spellings = [str(r[0]) for r in conn.execute(
            "SELECT DISTINCT subject FROM sleep_cycles "
            "WHERE subject IS NOT NULL AND subject != ''")
            if normalize_subject(str(r[0])) == canonical]
        rows = []
        if spellings:
            placeholders = ",".join("?" * len(spellings))
            rows = conn.execute(
                f"SELECT cycle_number, nrem_start, rem_end FROM sleep_cycles "
                f"WHERE subject IN ({placeholders}) AND method = ? "
                f"ORDER BY cycle_number", (*spellings, str(method))).fetchall()
        if not rows:
            # Clear rather than skip: with no stored cycles the stored answer
            # is "no cycles", and a tag surviving from an earlier run would
            # contradict sleep_cycles. Clearing is a no-op on a fresh run's
            # own rows (they are inserted with cycle NULL); it matters on a
            # re-run and on a whole-table backfill.
            log.warning(
                "No '%s' sleep cycles stored for subject '%s', so "
                "events.cycle was cleared to NULL for this scope (%s) instead "
                "of being tagged.", method, subject,
                f"run_id={run_id}" if run_id is not None else "whole table")
            pc.tag_events_with_cycles([], conn=conn, run_id=run_id)
            return 0
        # Only the three fields tag_events_with_cycles reads.
        cycles = [{'cycle_number': r[0], 'nrem_start_sec': r[1],
                   'rem_end_sec': r[2]} for r in rows]
        return pc.tag_events_with_cycles(cycles, conn=conn, run_id=run_id)
    except Exception as e:
        # Roll back first: tagging clears events.cycle across the scope before
        # it re-tags, so a failure part-way leaves an uncommitted clear (and
        # any partial re-tag) open on this connection. Without the rollback
        # the next commit on this connection would persist it, and the message
        # below -- "results are unaffected" -- would be false.
        try:
            conn.rollback()
        except Exception as rb:
            log.error("Rollback after the failed cycle tagging also failed: "
                      "%s. events.cycle may be partially written.", rb)
        log.error(
            "Could not tag events with cycle numbers for subject '%s': %s. "
            "Detection results are unaffected; events.cycle stays NULL and "
            "can be back-filled.", subject, e, exc_info=True)
        return 0


def stored_reject_keys(conn, subject=None):
    """List the reject sets ``analysed_time`` holds denominators for.

    Parameters
    ----------
    conn : sqlite3.Connection
        Open connection (read is enough).
    subject : str or None, optional
        Restrict to one already-normalised subject. Default ``None`` (all).

    Returns
    -------
    list of str
        Sorted, distinct :func:`turtlewave_hdEEG.utils.reject_key` values.
        Empty when the table is absent or empty. A pre-4.4 table (no
        ``reject_types`` column) is read from its two booleans, which is all
        those rows can name: ``Artefact`` and/or ``Arousal``.
    """
    from .utils import reject_key
    cols = _table_columns(conn, 'analysed_time') or ()
    if 'reject_types' in cols:
        sql = "SELECT DISTINCT reject_types FROM analysed_time"
    elif {'reject_artifacts', 'reject_arousals'} <= set(cols):
        sql = ("SELECT DISTINCT reject_artifacts, reject_arousals "
               "FROM analysed_time")
    else:
        return []
    params = []
    if subject is not None:
        sql += " WHERE subject = ?"
        params.append(str(subject))
    try:
        rows = conn.execute(sql, params).fetchall()
    except sqlite3.Error:
        return []
    if 'reject_types' in cols:
        return sorted(str(r[0]) for r in rows)
    return sorted({reject_key((['Artefact'] if a else [])
                              + (['Arousal'] if r else [])) for a, r in rows})


def resolve_stored_reject_key(conn, subject=None, reject_types=None,
                              reject_artifacts=None, reject_arousals=None,
                              logger=None):
    """Pick which stored reject set a density/denominator read should use.

    A reader that silently assumes the library default would answer "no
    denominator" for every database written before that default changed (4.4
    added ``Move``; 4.8 reduced it to ``Artefact``), and a reader that ignores
    the key would divide one run's count by another run's time. Neither is
    acceptable, and the reader does not guess which run a count came from, so:

    * ``reject_types`` given -> that set, exactly. It is the only argument that
      can name a whole set, so it is taken as an assertion.
    * nothing given and the database (for ``subject``) stores exactly ONE
      reject set -> that set, logged at INFO;
    * nothing given and it stores SEVERAL -> ``ValueError`` naming every set
      and the ``reject_types=`` argument to pass;
    * nothing given and it stores NONE -> the library default (the read then
      finds no row and the caller reports the denominator missing).
    * only the deprecated booleans given -> they constrain ``Artefact`` and
      ``Arousal`` membership and say NOTHING about any other type, so the
      stored sets are filtered by that membership: a unique match wins,
      several matches raise ``ValueError`` as above, and no match falls back
      to the set the booleans imply on today's default.

    Parameters
    ----------
    conn : sqlite3.Connection
        Open connection.
    subject : str or None, optional
        Already-normalised subject to scope the lookup to. Default ``None``.
    reject_types : str or iterable of str or None, optional
        Explicit reject set. Default ``None`` (unspecified).
    reject_artifacts, reject_arousals : bool or None, optional
        Deprecated shims. Default ``None`` (unspecified).
    logger : logging.Logger or None, optional
        Logger for the notices. Default ``None`` (module logger).

    Returns
    -------
    key : str
        The :func:`turtlewave_hdEEG.utils.reject_key` to filter on.
    resolved : tuple of str
        The same set as a tuple, for messages and provenance.

    Raises
    ------
    ValueError
        When no ``reject_types`` is given and more than one stored set fits.
    """
    from .utils import reject_key, resolve_reject_types
    log = logger or logging.getLogger('turtlewave_hdEEG.dbwrite')

    if reject_types is not None:
        resolved = resolve_reject_types(reject_types, reject_artifacts,
                                        reject_arousals, logger_=log)
        return reject_key(resolved), resolved

    def _fits(key):
        # The booleans, when given, constrain membership only (see above).
        types = key.split(',')
        return all(want is None or bool(want) == (name in types)
                   for want, name in ((reject_artifacts, 'Artefact'),
                                      (reject_arousals, 'Arousal')))

    candidates = [k for k in stored_reject_keys(conn, subject)
                  if k is not None and _fits(k)]
    if len(candidates) > 1:
        raise ValueError(
            "This database stores density denominators for %d different "
            "reject sets (%s) and the read did not say which one to use. Their "
            "analysed time covers different seconds, so choosing one would "
            "divide one run's event count by another run's time. Pass "
            "reject_types= naming the set the counted events were detected "
            "under, e.g. reject_types=%r." % (
                len(candidates),
                "; ".join(repr(k or '<nothing rejected>') for k in candidates),
                [t for t in candidates[0].split(',') if t]))
    if len(candidates) == 1:
        only = candidates[0]
        log.info(
            "No reject_types requested; this database stores denominators for "
            "one reject set (%r) that fits the request, so that one is used.",
            only or '<nothing rejected>')
        return only, tuple(t for t in only.split(',') if t)
    resolved = resolve_reject_types(None, reject_artifacts, reject_arousals,
                                    logger_=log)
    return reject_key(resolved), resolved


def read_analysed_time(db_path, subject=None, reject_artifacts=None,
                       reject_arousals=None, reject_types=None):
    """Read stored density denominators.

    Parameters
    ----------
    db_path : str
        Path to ``neural_events.db``.
    subject : str or None, optional
        Restrict to one subject. Normalised through
        :func:`turtlewave_hdEEG.utils.normalize_subject`, so a bare ``'10sd'``
        finds the rows detection stored as ``'sub-10sd'``. ``None`` (default)
        returns every subject.
    reject_artifacts, reject_arousals : bool or None, optional
        Deprecated shims for ``reject_types``. Default ``None``.
    reject_types : str or iterable of str or None, optional
        The reject set whose denominator is wanted; it is part of the key, so
        asking for a set the run did not use returns nothing rather than a
        mismatched number. ``None`` with both booleans ``None`` (the default)
        defers to :func:`resolve_stored_reject_key`.

    Returns
    -------
    dict
        ``{(subject, stage): {'analysed_seconds': float,
        'artefact_seconds_excluded': float or None, 'source': str,
        'reject_types': str}}``.
        Empty when the table is absent or holds no matching row.

    Raises
    ------
    ValueError
        When no reject set is given and the table holds more than one.
    """
    out = {}
    conn = sqlite3.connect(db_path, timeout=60.0)
    try:
        cur = conn.execute(
            "SELECT name FROM sqlite_master WHERE type='table' "
            "AND name='analysed_time'")
        if cur.fetchone() is None:
            return out
        norm_subject = None
        if subject is not None:
            from .utils import normalize_subject
            norm_subject = str(normalize_subject(subject))
        key, resolved = resolve_stored_reject_key(
            conn, norm_subject, reject_types, reject_artifacts,
            reject_arousals)
        if 'reject_types' in (_table_columns(conn, 'analysed_time') or ()):
            sql = ("SELECT subject, stage, analysed_seconds, "
                   "artefact_seconds_excluded, source, reject_types "
                   "FROM analysed_time WHERE reject_types = ?")
            params = [key]
        else:
            # Pre-4.4 table, opened read-only by a reader that never migrates
            # it: fall back to the two booleans, which is all those rows have.
            sql = ("SELECT subject, stage, analysed_seconds, "
                   "artefact_seconds_excluded, source, "
                   "CASE WHEN reject_artifacts AND reject_arousals "
                   "THEN 'Arousal,Artefact' WHEN reject_artifacts "
                   "THEN 'Artefact' WHEN reject_arousals THEN 'Arousal' "
                   "ELSE '' END "
                   "FROM analysed_time "
                   "WHERE reject_artifacts = ? AND reject_arousals = ?")
            params = [1 if 'Artefact' in resolved else 0,
                      1 if 'Arousal' in resolved else 0]
        if norm_subject is not None:
            sql += " AND subject = ?"
            params.append(norm_subject)
        for row in conn.execute(sql, params):
            out[(row[0], row[1])] = {
                'analysed_seconds': row[2],
                'artefact_seconds_excluded': row[3],
                'source': row[4],
                'reject_types': row[5],
            }
    finally:
        conn.close()
    return out


def ensure_direct_write_schema(conn, logger=None):
    """Additively migrate a database for the direct-write path.

    Idempotent and safe on an already-current database. Every step below is
    guarded, and none touches existing rows or unrelated tables:

    1. Add detector-own morphology columns (``det_trough`` etc.), ``run_id``,
       ``epoch_stage`` and the 4.6 detector values (``peak_freq``,
       ``peak_val_det``, ``rms_det``, ``rms_orig``, ``power_orig``,
       ``det_zero_time``) to ``events`` (only the absent ones, via
       ``PRAGMA table_info``), and create ``idx_events_run`` on ``run_id`` so
       cycle tagging visits one run's rows rather than every run's events in
       the same time span.
    2. Create the ``detection_runs`` provenance table if missing.
    3. Widen the ``processing_status`` primary key from
       ``(channel, event_type)`` to
       ``(channel, event_type, method, freq_lower, freq_upper, stage)`` via a
       create-new / copy / drop / rename migration, run once (detected by the
       absence of the ``method`` column). Legacy rows copy across with the new
       scope columns defaulted to ``''`` / ``0`` so the coarse CSV-import
       markers remain idempotent.
    4. Create the ``pac_coupling`` table via :func:`ensure_pac_schema`, so a
       reader never hits a missing table on a database where PAC has not run.
    5. Create the ``analysed_time`` table via
       :func:`ensure_analysed_time_schema`, which holds the density
       denominator (artefact-free analysed seconds per stage), and the
       ``detection_thresholds`` table via
       :func:`ensure_detection_thresholds_schema`.
    6. Create ``db_meta`` and the ``v_event_density`` view, and stamp
       ``stage_format='joint'`` only on a database holding no events — an
       existing one keeps its unmarked state, which is the only evidence that
       it predates 4.3 and must be migrated before it is re-detected into.
    7. Create the ``event_reviews`` table (:func:`ensure_event_reviews_schema`)
       and the ``events_reviewed`` / ``v_event_density_reviewed`` views
       (:func:`ensure_reviewed_view`).

    Parameters
    ----------
    conn : sqlite3.Connection
        Open write connection. The caller need not have created the base
        ``events`` table; this only augments it when present.
    logger : logging.Logger or None
        Optional logger for migration messages.
    """
    cur = conn.cursor()

    # (1) events: det_* morphology + run_id + epoch_stage ------------------
    existing = _table_columns(conn, 'events')
    if existing:  # events table exists (fresh DBs get it via initialize_*)
        added = []
        for col, col_type in (_DET_MORPH_COLUMNS
                              + (_RUN_ID_COLUMN, _EPOCH_STAGE_COLUMN,
                                 _SO_OVERLAP_COLUMN)
                              + _DET_VALUE_COLUMNS
                              + _EVENT_FIGURE_COLUMNS):
            if col not in existing:
                cur.execute(f"ALTER TABLE events ADD COLUMN {col} {col_type}")
                added.append(col)
        if added and logger is not None:
            logger.info(f"Migrated events table: added columns {added}")

        # (1a) events.run_id index. cycleprocessor.tag_run_cycles updates
        # `start_time BETWEEN ... AND run_id = ?` once per cycle; without this
        # index the only usable index is idx_timerange(start_time, end_time),
        # so run_id is a residual and every OTHER run's events in the cycle's
        # time span are read and discarded. Purely a lookup path -- it changes
        # which rows are visited, never which rows match.
        conn.execute(
            'CREATE INDEX IF NOT EXISTS idx_events_run ON events(run_id)')

    # (2) detection_runs provenance table ---------------------------------
    conn.execute('''
    CREATE TABLE IF NOT EXISTS detection_runs (
        run_id TEXT PRIMARY KEY,
        subject TEXT,              -- recording this run belongs to
        event_type TEXT,
        method TEXT,
        citation TEXT,
        params_json TEXT,          -- full threshold/band/duration dict
        ref_chan TEXT,
        polar TEXT,
        stages TEXT,
        reject_types TEXT,         -- sorted key, e.g. 'Arousal,Artefact,Move'
        reject_artifacts INTEGER,  -- kept: membership, for old readers
        reject_arousals INTEGER,   -- kept: membership, for old readers
        turtlewave_version TEXT,
        wonambi_version TEXT,
        numpy_version TEXT,
        git_sha TEXT,
        timestamp TEXT,
        interpolated_channels TEXT, -- JSON list; NULL = run predates 4.5
        annotation_hash TEXT       -- scoring_hash of the scoring; NULL pre-4.7
    )''')

    # (2a) detection_runs.subject: added so a run is attributable to a
    # recording. events has no subject column, so this (with analysed_time) is
    # what assert_single_subject reads to refuse a second recording's writes.
    dr_cols = _table_columns(conn, 'detection_runs')
    if dr_cols and 'subject' not in dr_cols:
        cur.execute("ALTER TABLE detection_runs ADD COLUMN subject TEXT")
        if logger is not None:
            logger.info("Migrated detection_runs table: added column subject")

    # (2a2) detection_runs.reject_types: the actual reject set. The two
    # booleans could only ever describe Artefact/Arousal, so a pre-4.4 run's
    # set IS what they imply and the back-fill below is exact.
    if dr_cols and 'reject_types' not in dr_cols:
        cur.execute("ALTER TABLE detection_runs ADD COLUMN reject_types TEXT")
        if logger is not None:
            logger.info("Migrated detection_runs table: added column "
                        "reject_types")

    # (2a3) detection_runs.interpolated_channels: the run's selected channels
    # that the recording marks as interpolated, as a JSON list ('[]' = none).
    # Left NULL on older rows: whether they included one is unknown, not "no".
    if dr_cols and 'interpolated_channels' not in dr_cols:
        cur.execute("ALTER TABLE detection_runs "
                    "ADD COLUMN interpolated_channels TEXT")
        if logger is not None:
            logger.info("Migrated detection_runs table: added column "
                        "interpolated_channels")
    # (2a4) detection_runs.annotation_hash: the scoring the run used, so
    # density can tell when its events and the denominator disagree.
    if dr_cols and 'annotation_hash' not in dr_cols:
        cur.execute("ALTER TABLE detection_runs ADD COLUMN annotation_hash TEXT")
        if logger is not None:
            logger.info("Migrated detection_runs table: added column "
                        "annotation_hash")
    if dr_cols:
        conn.execute('''
        UPDATE detection_runs SET reject_types = CASE
            WHEN reject_artifacts AND reject_arousals THEN 'Arousal,Artefact'
            WHEN reject_artifacts THEN 'Artefact'
            WHEN reject_arousals THEN 'Arousal'
            ELSE '' END
        WHERE reject_types IS NULL
          AND reject_artifacts IS NOT NULL AND reject_arousals IS NOT NULL''')

    # (2b) rerun_log: one row per scoped channel re-detection (P3) ---------
    conn.execute('''
    CREATE TABLE IF NOT EXISTS rerun_log (
        rerun_id TEXT PRIMARY KEY,
        run_id TEXT,               -- detection_runs row of THIS re-run
        event_type TEXT,
        method TEXT,
        freq_lower REAL,
        freq_upper REAL,
        stages TEXT,
        replace_channels TEXT,     -- JSON list: channels handed to the re-run
        redetected_channels TEXT,  -- JSON list: actually re-detected
        dropped_channels TEXT,     -- JSON list: forced-drop by the clean gate
        sidecar_path TEXT,         -- reviewer artefact sidecar XML
        backup_path TEXT,          -- qc_backup snapshot dir (the rollback)
        requested_by TEXT,
        timestamp TEXT
    )''')

    # (3) widen processing_status PK --------------------------------------
    ps_cols = _table_columns(conn, 'processing_status')
    if ps_cols and 'method' not in ps_cols:
        if logger is not None:
            logger.info(
                "Migrating processing_status to per-scope primary key "
                "(channel, event_type, method, freq_lower, freq_upper, stage)")
        conn.execute('''
        CREATE TABLE processing_status_new (
            channel TEXT NOT NULL,
            event_type TEXT NOT NULL,
            method TEXT NOT NULL DEFAULT '',
            freq_lower REAL NOT NULL DEFAULT 0,
            freq_upper REAL NOT NULL DEFAULT 0,
            stage TEXT NOT NULL DEFAULT '',
            json_file TEXT,
            processed BOOLEAN DEFAULT 0,
            attempts INTEGER DEFAULT 0,
            last_attempt_time TEXT,
            success BOOLEAN DEFAULT 0,
            error_message TEXT,
            PRIMARY KEY (channel, event_type, method, freq_lower, freq_upper, stage)
        )''')
        conn.execute('''
        INSERT INTO processing_status_new
            (channel, event_type, json_file, processed, attempts,
             last_attempt_time, success, error_message)
        SELECT channel, event_type, json_file, processed, attempts,
               last_attempt_time, success, error_message
        FROM processing_status''')
        conn.execute('DROP TABLE processing_status')
        conn.execute('ALTER TABLE processing_status_new RENAME TO processing_status')

    # (4) pac_coupling: created eagerly so a reader never faces a missing
    # table on a database where PAC has not (yet) been run. Also migrates a
    # pre-4.8 table to the reject_types key.
    ensure_pac_schema(conn, logger=logger)

    # (5) analysed_time: the density denominator. Created eagerly for the same
    # reason -- density.event_density must be able to tell "no denominator
    # stored" from "table does not exist". Also migrates a pre-4.4 table to the
    # reject_types key.
    ensure_analysed_time_schema(conn, logger=logger)

    # (5a) detection_thresholds: each run's resolved detector thresholds,
    # written by write_channel_events from 4.6 on. A run without rows
    # predates 4.6 (or used CIRUS, which returns none).
    ensure_detection_thresholds_schema(conn)

    # (6) db_meta + the stage_format marker -------------------------------
    # Seeded 'joint' ONLY for a database with no events yet. An existing
    # database full of per-epoch rows must stay UNMARKED: the absence of the
    # marker is the evidence assert_stage_format_compatible reads to refuse a
    # duplicating re-detection, and stamping it here would destroy that
    # evidence on the very databases the guard exists to protect.
    ensure_db_meta_schema(conn)
    n_events = 0
    if _table_columns(conn, 'events'):
        try:
            n_events = conn.execute(
                "SELECT COUNT(*) FROM events").fetchone()[0]
        except sqlite3.OperationalError:
            n_events = 0

    # (7) det_ptp units ---------------------------------------------------
    # Same rule and the same reason as stage_format: seed the marker ONLY on
    # a database with no events. An existing database's slow-wave and
    # K-complex rows hold Wonambi's sample count, and the microvolt values
    # this release writes overlap that range numerically (102-113 samples vs
    # 125-171 uV on the same recordings), so stamping 'microvolts' over
    # pre-4.3 rows would assert something false about them and destroy the
    # only evidence that they are a different quantity. An unmarked database
    # that already holds events stays unmarked and is reported once.
    if ptp_units(conn) is None:
        if not n_events:
            set_db_meta(conn, PTP_UNITS_KEY, PTP_UNITS_MICROVOLTS)
        elif logger is not None:
            logger.info(
                "This database holds %d event row(s) and carries no "
                "db_meta.%s marker, so its slow-wave and K-complex det_ptp "
                "values are Wonambi's SAMPLE COUNT, not microvolts. Rows "
                "written from 4.3 on are microvolts. Do not pool det_ptp "
                "across the two; peak2peak_amp is microvolts throughout and "
                "is unaffected.", n_events, PTP_UNITS_KEY)

    if stage_format(conn) is None:
        if not n_events:
            set_db_meta(conn, STAGE_FORMAT_KEY, STAGE_FORMAT_JOINT)
        elif logger is not None:
            logger.info(
                "This database holds %d event row(s) and carries no "
                "db_meta.%s marker, so it is treated as pre-4.3 (per-epoch "
                "events.stage). Detection into a scope that already has rows "
                "will be refused rather than silently duplicated; see "
                "examples/migrate_stage_to_joint.py.", n_events,
                STAGE_FORMAT_KEY)

    # (8) v_event_density: density in plain SQL, for R and sqlite3 callers.
    ensure_density_view(conn, logger=logger)

    # (8b) event_reviews + events_reviewed + v_event_density_reviewed. Its
    # own table, never columns on events: write_channel_events' scoped DELETE
    # and INSERT OR REPLACE rewrite events rows and would erase a decision.
    ensure_event_reviews_schema(conn, logger=logger)
    ensure_reviewed_view(conn, logger=logger)

    # (9) Which library version last touched this database. Overwritten on
    # every call by design: the question it answers is "what wrote the rows I
    # am looking at now", and a database opened by several releases is
    # described by the newest one that could have changed it. Per-row
    # provenance (detection_runs.turtlewave_version,
    # analysed_time.turtlewave_version) is where a single run's version lives.
    version = provenance()['turtlewave_version']
    if version:
        set_db_meta(conn, TURTLEWAVE_VERSION_KEY, str(version))

    conn.commit()


# SQL fragment counting how many stage components a token spans. Built from
# string lengths because SQLite has no split(): each removal of a known label
# shortens the token by that label's length, so the number of removals is the
# length difference divided by the label length. Written once here and reused
# in both halves of the view so the "all components present" test cannot drift
# from the pooling it guards.
#
# Order matters exactly as it does in split_stage_token: the NREM labels are
# removed FIRST, because 'NREM1' contains 'REM' and a naive REM test would
# count NREM epochs as REM. `_SQL_STAGE_REST` is the token with every NREM
# label already removed, which is what makes the REM test safe.
_SQL_STAGE_REST = ("replace(replace(replace({col}, 'NREM1', ''), "
                   "'NREM2', ''), 'NREM3', '')")

_SQL_STAGE_N_COMPONENTS = (
    "((length({col}) - length(" + _SQL_STAGE_REST + ")) / 5"
    " + (length(" + _SQL_STAGE_REST + ") - length(replace("
    + _SQL_STAGE_REST + ", 'REM', ''))) / 3"
    " + (length(" + _SQL_STAGE_REST + ") - length(replace("
    + _SQL_STAGE_REST + ", 'Wake', ''))) / 4)")


# Event sources a density view may read, and the view each one produces. A
# closed map rather than free text: the name is interpolated into DDL.
_DENSITY_VIEW_SOURCES = {
    'events': 'v_event_density',
    'events_reviewed': 'v_event_density_reviewed',
}


def ensure_density_view(conn, logger=None, source='events'):
    """(Re)create the ``v_event_density`` SQL view (or its reviewed twin).

    Density without Python: joins ``events`` to ``analysed_time`` and does the
    joint-token component pooling in SQL, so R, ``sqlite3`` and any BI tool can
    read the same numbers :func:`turtlewave_hdEEG.density.event_density`
    computes.

    A **view**, never a table: it recomputes at query time, so a scoped channel
    re-detection (which deletes and re-inserts that channel's rows) can never
    leave it holding pre-correction numbers. A materialised density table would
    go stale exactly when the pipeline corrects itself.

    Dropped and recreated on every call rather than
    ``CREATE VIEW IF NOT EXISTS``, so a database opened by a newer release
    always carries that release's definition instead of a stale one.

    Columns
    -------
    ``subject``, ``channel``, ``event_type``, ``method``, ``stage`` (the
    stored token), ``freq_lower``, ``freq_upper``, ``n_events``,
    ``analysed_minutes``, ``density_per_min``, ``artefact_minutes_excluded``,
    ``mean_duration_sec``, ``reject_types``, ``reject_artifacts``,
    ``reject_arousals``, ``denominator_complete``.

    One row per ``(scope, reject_types)``: a database holding denominators for
    two reject sets shows the same events twice, once against each set's
    analysed time. That is the honest answer -- the two denominators cover
    different seconds -- so always filter on ``reject_types`` when reading this
    view, exactly as :func:`turtlewave_hdEEG.density.event_density` does.

    Parameters
    ----------
    conn : sqlite3.Connection
        Open write connection. Commits, does not close.
    logger : logging.Logger or None, optional
        Logger for a failure to create the view. Default ``None``.
    source : {'events', 'events_reviewed'}, optional
        Event rows the counts are taken from. ``'events'`` (default) builds
        ``v_event_density`` over every detected event. ``'events_reviewed'``
        builds ``v_event_density_reviewed`` over the ``events_reviewed`` view
        (:func:`ensure_reviewed_view`), so any event a reviewer rejected is
        left out of the count. The denominator is the same ``analysed_time``
        in both: a rejection removes an event, not analysed time.

    Returns
    -------
    bool
        True when the view exists on return.

    Raises
    ------
    ValueError
        If ``source`` is not one of the two names above.

    Notes
    -----
    Two behaviours differ from :func:`turtlewave_hdEEG.density.event_density`
    and are deliberate, because SQL cannot express them without inventing rows:

    * **No honest zeros.** A channel that ran and detected nothing has no row
      in ``events`` and therefore none here. The Python API cross-joins
      ``processing_status`` to add it. A montage summary taken from this view
      alone is computed over the channels that fired.
    * **No per-identity stage scope.** Rows appear for whatever
      ``(event_type, method, stage)`` combinations exist in ``events``;
      nothing is fabricated, but nothing is filtered by which run searched
      what either.

    ``density_per_min`` is NULL, never 0, when a component of the stage token
    has no ``analysed_time`` row (``denominator_complete = 0``). Rows with a
    NULL ``stage`` are excluded: they have no denominator at all.
    """
    if source not in _DENSITY_VIEW_SOURCES:
        raise ValueError(
            f"source must be one of {sorted(_DENSITY_VIEW_SOURCES)}, "
            f"got {source!r}")
    view = _DENSITY_VIEW_SOURCES[source]
    n_comp = _SQL_STAGE_N_COMPONENTS.format(col='e.stage')
    # DeltaZC events flagged inside a slow oscillation stay stored for audit
    # but are not counted (R11). Gated on the column so a database that
    # predates it (and therefore holds no DeltaZC row) still gets its view.
    so_filter = ''
    if _SO_OVERLAP_COLUMN[0] in _table_columns(conn, 'events'):
        so_filter = ' AND ' + SO_OVERLAP_COUNTED_SQL.format(col='e.')
    try:
        conn.execute(f"DROP VIEW IF EXISTS {view}")
        conn.execute(f'''
        CREATE VIEW {view} AS
        SELECT
            d.subject                                   AS subject,
            e.channel                                   AS channel,
            e.event_type                                AS event_type,
            e.method                                    AS method,
            e.stage                                     AS stage,
            e.freq_lower                                AS freq_lower,
            e.freq_upper                                AS freq_upper,
            COUNT(*)                                    AS n_events,
            -- NULL, not a partial sum, when a component of the token has no
            -- analysed_time row: an incomplete denominator divided into a
            -- complete count inflates density silently.
            CASE WHEN d.n_components = d.n_expected
                 THEN d.analysed_seconds / 60.0
                 ELSE NULL END                          AS analysed_minutes,
            CASE WHEN d.n_components = d.n_expected AND d.analysed_seconds > 0
                 THEN COUNT(*) / (d.analysed_seconds / 60.0)
                 ELSE NULL END                          AS density_per_min,
            CASE WHEN d.n_components = d.n_expected
                 THEN d.artefact_seconds / 60.0
                 ELSE NULL END                          AS artefact_minutes_excluded,
            AVG(e.duration)                             AS mean_duration_sec,
            d.reject_types                              AS reject_types,
            d.reject_artifacts                          AS reject_artifacts,
            d.reject_arousals                           AS reject_arousals,
            CASE WHEN d.n_components = d.n_expected THEN 1 ELSE 0 END
                                                        AS denominator_complete
        FROM {source} e
        JOIN (
            SELECT
                t.stage       AS token,
                a.subject     AS subject,
                a.reject_types AS reject_types,
                MAX(a.reject_artifacts) AS reject_artifacts,
                MAX(a.reject_arousals)  AS reject_arousals,
                SUM(a.analysed_seconds) AS analysed_seconds,
                SUM(COALESCE(a.artefact_seconds_excluded, 0)) AS artefact_seconds,
                COUNT(*)      AS n_components,
                t.n_expected  AS n_expected
            FROM (
                SELECT DISTINCT e.stage AS stage,
                       {n_comp} AS n_expected
                FROM {source} e WHERE e.stage IS NOT NULL
            ) t
            JOIN analysed_time a
              ON (CASE a.stage
                    WHEN 'REM' THEN instr(
                        replace(replace(replace(t.stage, 'NREM1', ''),
                                'NREM2', ''), 'NREM3', ''), 'REM')
                    ELSE instr(t.stage, a.stage)
                  END) > 0
            GROUP BY t.stage, a.subject, a.reject_types
        ) d ON d.token = e.stage
        WHERE e.stage IS NOT NULL{so_filter}
        GROUP BY d.subject, e.channel, e.event_type, e.method, e.stage,
                 e.freq_lower, e.freq_upper, d.reject_types
        ''')
        conn.commit()
        return True
    except sqlite3.Error as e:
        # A view is a convenience: never lose a detection run over one.
        if logger is not None:
            logger.warning(
                "Could not create the %s SQL view (%s). Density "
                "from Python (turtlewave_hdEEG.density.event_density) is "
                "unaffected.", view, e)
        return False


# ---------------------------------------------------------------------------
# Per-event review decisions
# ---------------------------------------------------------------------------
#
# A reviewer's accept / reject / unsure call on one detected event. Kept in its
# own table, keyed by the event's uuid5, and never in ``events`` itself: the
# scoped DELETE in write_channel_events and every INSERT OR REPLACE rewrite
# ``events`` rows wholesale, and would erase a decision stored on the row. A
# same-parameter re-detection reproduces the same uuid5 (event_uuid5), so a
# review stays attached to the event it was made on.

REVIEW_DECISIONS = ('accept', 'reject', 'unsure')
"""tuple of str : The values ``event_reviews.decision`` accepts."""

REVIEW_REASONS = ('artefact', 'eye-movement', 'not-in-raw', 'filter-ringing',
                  'off-band', 'too-short', 'arousal', 'single-channel',
                  'not-isolated', 'wrong-morphology', 'other')
"""tuple of str : The values ``event_reviews.reason`` accepts (or NULL).
``'other'`` requires a non-empty comment."""

REVIEW_REASON_CATEGORY = {
    reason: ('FP-artifact' if reason in ('artefact', 'eye-movement')
             else 'FP-other')
    for reason in REVIEW_REASONS
}
"""dict : RA-protocol category of a REJECT, by reason. A reject with no
reason is ``'FP-other'``; accept is ``'TP'`` and unsure ``'Ambiguous'``
whatever the reason (:func:`review_category`)."""


def review_category(decision, reason=None):
    """RA-protocol category of one review decision.

    Parameters
    ----------
    decision : {'accept', 'reject', 'unsure'}
        The stored decision.
    reason : str or None, optional
        The stored reason. Read only for a reject. Default ``None``.

    Returns
    -------
    str
        ``'TP'`` (accept), ``'Ambiguous'`` (unsure), ``'FP-artifact'``
        (reject for ``artefact`` or ``eye-movement``) or ``'FP-other'``
        (reject for any other reason, or none).

    Raises
    ------
    ValueError
        For a decision not in :data:`REVIEW_DECISIONS` or a reason not in
        :data:`REVIEW_REASONS`.
    """
    if decision not in REVIEW_DECISIONS:
        raise ValueError(f"decision must be one of {REVIEW_DECISIONS}, "
                         f"got {decision!r}")
    if reason is not None and reason not in REVIEW_REASONS:
        raise ValueError(f"reason must be None or one of {REVIEW_REASONS}, "
                         f"got {reason!r}")
    if decision == 'accept':
        return 'TP'
    if decision == 'unsure':
        return 'Ambiguous'
    return REVIEW_REASON_CATEGORY.get(reason, 'FP-other')

# Columns of event_reviews, in DDL order. One place, so the INSERT and the
# readers cannot drift from the table.
REVIEW_COLUMNS = (
    'uuid', 'reviewer', 'run_id', 'subject', 'event_type', 'channel',
    'start_time', 'method', 'freq_lower', 'freq_upper',
    'decision', 'reason', 'comment', 'reviewed_at', 'turtlewave_version',
    'sample_id', 'blind',
)

# Columns added after event_reviews first existed (pre-release 4.6 tables;
# sample_id and blind in 4.7), with their types, for the additive ALTER in
# ensure_event_reviews_schema.
_REVIEW_ADDED_COLUMNS = (
    ('method', 'TEXT'), ('freq_lower', 'REAL'), ('freq_upper', 'REAL'),
    ('sample_id', 'TEXT'), ('blind', 'INTEGER'),
)

#: ``db_meta`` key: when ``event_reviews`` gained ``sample_id`` and ``blind``
#: (ISO 8601 with UTC offset). A decision with NULL ``sample_id`` reviewed
#: before this time is a legacy row whose context was never recorded; one
#: reviewed after it was made outside sample mode.
REVIEW_CONTEXT_SINCE_KEY = 'review_context_since'


def _sql_in_list(values):
    """Quoted SQL literal list for a CHECK constraint (closed vocabulary)."""
    return ', '.join("'" + v.replace("'", "''") + "'" for v in values)


def ensure_event_reviews_schema(conn, logger=None):
    """Create or bring up to date ``event_reviews`` and the views over it.

    One row per (event, reviewer). The event columns (``run_id``, ``subject``,
    ``event_type``, ``channel``, ``start_time``, ``method``, ``freq_lower``,
    ``freq_upper``) are copied from ``events`` at review time, so a review
    whose event later disappears -- a re-detection with a different band or
    method yields a different uuid5 -- can still be reported and matched to
    its successor (:func:`rematch_orphaned_reviews`).

    When the database also has ``events``, the ``events_reviewed`` and
    ``v_event_density_reviewed`` views are created here too, so a database a
    review GUI touched carries them before the next detection run.

    Idempotent, additive, and touches no other table. Unlike
    :func:`ensure_direct_write_schema` it does not stamp
    ``db_meta.turtlewave_version``, so a review GUI may call it on its own
    write connection without claiming to have written the events.

    Parameters
    ----------
    conn : sqlite3.Connection
        Open write connection. Does not close.
    logger : logging.Logger or None, optional
        Logger for migration messages. Default ``None``.

    Returns
    -------
    bool
        True when the table was created by this call, False when it already
        existed.

    Notes
    -----
    **No write and no commit when everything is current** (the check reads
    ``sqlite_master`` and ``PRAGMA table_info`` only), so calling it inside a
    caller's open transaction -- :func:`store_event_review` with
    ``commit=False`` -- does not commit that transaction. Creating or
    migrating anything does commit.

    ``decision`` and ``reason`` carry CHECK constraints built from
    :data:`REVIEW_DECISIONS` and :data:`REVIEW_REASONS`, so a raw SQL writer
    that bypasses :func:`store_event_review` still cannot store a value the
    readers do not know. SQLite cannot alter a CHECK in place, so a table
    whose CHECK predates the current vocabulary is rebuilt here
    (:func:`_rebuild_event_reviews_if_stale`); that step never raises.
    """
    cols = _table_columns(conn, 'event_reviews')
    if cols and _event_reviews_current(conn, cols):
        return False

    existed = bool(cols)
    if existed:
        _rebuild_event_reviews_if_stale(conn, logger=logger)
    conn.execute(_event_reviews_ddl('event_reviews'))
    if not existed or 'sample_id' not in cols:
        # From now on a decision's sample context is recorded. Only the
        # first time: a later call must not move the boundary.
        ensure_db_meta_schema(conn)
        if get_db_meta(conn, REVIEW_CONTEXT_SINCE_KEY) is None:
            set_db_meta(conn, REVIEW_CONTEXT_SINCE_KEY, _reviewed_at_now())
    present = _table_columns(conn, 'event_reviews')
    added = []
    for col, col_type in _REVIEW_ADDED_COLUMNS:
        if col not in present:
            conn.execute(f"ALTER TABLE event_reviews ADD COLUMN {col} {col_type}")
            added.append(col)
    conn.execute(_EVENT_REVIEWS_INDEX_SQL)
    conn.commit()
    if logger is not None:
        if not existed:
            logger.info("Created table event_reviews")
        elif added:
            logger.info("Migrated event_reviews: added columns %s", added)
    if _table_columns(conn, 'events'):
        _create_reviewed_views(conn, logger=logger)
    return not existed


def _event_reviews_current(conn, cols):
    """True when ``event_reviews`` needs nothing: columns, CHECK, index and
    (when ``events`` exists) both views are in place. Reads only."""
    if any(c not in cols for c in REVIEW_COLUMNS):
        return False
    names = {}
    for name, sql in conn.execute(
            "SELECT name, sql FROM sqlite_master WHERE name IN "
            "('event_reviews', 'idx_event_reviews_reviewer', 'events', "
            "'events_reviewed', 'v_event_density_reviewed')"):
        names[name] = sql or ''
    ddl = names.get('event_reviews', '')
    if (_sql_in_list(REVIEW_REASONS) not in ddl
            or _sql_in_list(REVIEW_DECISIONS) not in ddl):
        return False
    if 'idx_event_reviews_reviewer' not in names:
        return False
    if 'events' in names and not ('events_reviewed' in names
                                  and 'v_event_density_reviewed' in names):
        return False
    return True


# The primary key serves lookups by uuid. A GUI showing one reviewer's
# decisions only (the blind view) filters by reviewer, which the key cannot
# serve; this index does.
_EVENT_REVIEWS_INDEX_SQL = ('CREATE INDEX IF NOT EXISTS '
                            'idx_event_reviews_reviewer '
                            'ON event_reviews(reviewer, uuid)')

# Reasons renamed between a table's CHECK and the current vocabulary. Applied
# to stored rows when a stale table is rebuilt.
_REVIEW_REASON_RENAMES = {'arousal-alpha': 'arousal'}


def _event_reviews_ddl(name):
    """CREATE TABLE statement for ``event_reviews`` under ``name``."""
    return f'''
    CREATE TABLE IF NOT EXISTS {name} (
        uuid TEXT NOT NULL,          -- events.uuid (uuid5 of the detection scope)
        reviewer TEXT NOT NULL,
        run_id TEXT,                 -- detection_runs row the event came from
        subject TEXT,                -- detection_runs.subject of that run
        event_type TEXT,
        channel TEXT,
        start_time REAL,             -- s from recording start, as in events
        method TEXT,                 -- the event's OWN method (events.method)
        freq_lower REAL,             -- the event's detection band
        freq_upper REAL,
        decision TEXT NOT NULL
            CHECK (decision IN ({_sql_in_list(REVIEW_DECISIONS)})),
        reason TEXT
            CHECK (reason IS NULL OR reason IN ({_sql_in_list(REVIEW_REASONS)})),
        comment TEXT,
        reviewed_at TEXT,            -- ISO 8601 with UTC offset
        turtlewave_version TEXT,
        sample_id TEXT,              -- review sample decided in; NULL = not
        blind INTEGER,               -- 1 others' decisions hidden, 0 shown
        PRIMARY KEY (uuid, reviewer)
    )'''


def _rebuild_event_reviews_if_stale(conn, logger=None):
    """Rebuild ``event_reviews`` when its CHECK predates the vocabulary.

    SQLite cannot alter a CHECK in place, so a table created under an older
    :data:`REVIEW_REASONS` is copied into a fresh one inside one transaction.
    Every row is kept:

    * a renamed reason is mapped (:data:`_REVIEW_REASON_RENAMES`);
    * any other reason outside the vocabulary becomes NULL, and its old value
      is appended to ``comment`` as ``[former reason '<value>']``;
    * a decision outside :data:`REVIEW_DECISIONS` becomes ``'unsure'`` with
      ``[former decision '<value>']`` appended, because the column is
      NOT NULL and keeping the reviewer's row beats dropping it.

    Every unmapped value is logged at WARNING. The two views that read the
    table are dropped for the swap (a table rename re-parses every view);
    the caller recreates them.

    Never raises: this runs inside :func:`ensure_direct_write_schema`, and a
    failure here must not stop a detection run. A failed rebuild is rolled
    back, logged at ERROR, and leaves the table exactly as it was.

    Returns
    -------
    bool
        True when the table was rebuilt.
    """
    log = logger or logging.getLogger('turtlewave_hdEEG.dbwrite')
    ddl = conn.execute("SELECT sql FROM sqlite_master WHERE type='table' "
                       "AND name='event_reviews'").fetchone()
    if not ddl or (_sql_in_list(REVIEW_REASONS) in ddl[0]
                   and _sql_in_list(REVIEW_DECISIONS) in ddl[0]):
        return False
    old_cols = _table_columns(conn, 'event_reviews')
    vocab = _sql_in_list(REVIEW_REASONS)
    decisions = _sql_in_list(REVIEW_DECISIONS)
    mapped = 'reason'
    for old, new in _REVIEW_REASON_RENAMES.items():
        mapped = (f"CASE WHEN {mapped} = '{old}' THEN '{new}' "
                  f"ELSE {mapped} END")
    reason_sql = (f"CASE WHEN ({mapped}) IN ({vocab}) THEN ({mapped}) "
                  f"ELSE NULL END")
    reason_lost = f"(reason IS NOT NULL AND ({mapped}) NOT IN ({vocab}))"
    decision_lost = f"(decision IS NULL OR decision NOT IN ({decisions}))"
    comment_sql = (
        "CASE WHEN " + reason_lost + " OR " + decision_lost + " THEN "
        "trim(COALESCE(comment, '') "
        "|| CASE WHEN " + reason_lost + " THEN ' [former reason ''' "
        "|| reason || ''']' ELSE '' END "
        "|| CASE WHEN " + decision_lost + " THEN ' [former decision ''' "
        "|| COALESCE(decision, 'NULL') || ''']' ELSE '' END) "
        "ELSE comment END")
    decision_sql = f"CASE WHEN {decision_lost} THEN 'unsure' ELSE decision END"
    exprs = {'reason': reason_sql, 'comment': comment_sql,
             'decision': decision_sql}
    copy_cols = [c for c in REVIEW_COLUMNS if c in old_cols]
    select = ', '.join(exprs.get(c, c) for c in copy_cols)
    try:
        n_before = conn.execute(
            "SELECT COUNT(*) FROM event_reviews").fetchone()[0]
        lost = conn.execute(
            f"SELECT reason, decision, COUNT(*) FROM event_reviews WHERE "
            f"{reason_lost} OR {decision_lost} GROUP BY reason, decision"
        ).fetchall()
        conn.commit()
        conn.execute('BEGIN')
        conn.execute('DROP VIEW IF EXISTS v_event_density_reviewed')
        conn.execute('DROP VIEW IF EXISTS events_reviewed')
        conn.execute('DROP TABLE IF EXISTS event_reviews_new')
        conn.execute(_event_reviews_ddl('event_reviews_new'))
        conn.execute(f"INSERT INTO event_reviews_new ({', '.join(copy_cols)}) "
                     f"SELECT {select} FROM event_reviews")
        conn.execute('DROP TABLE event_reviews')
        conn.execute('ALTER TABLE event_reviews_new RENAME TO event_reviews')
        conn.commit()
    except Exception as err:
        try:
            conn.rollback()
        except Exception:
            pass
        log.error("Could not rebuild event_reviews for the current reason "
                  "vocabulary (%s); the table is unchanged and decisions "
                  "using a new reason will be refused by its old CHECK.", err)
        return False
    log.info("Rebuilt event_reviews for the current reason vocabulary "
             "(%d row(s) kept; renamed %s)", n_before, _REVIEW_REASON_RENAMES)
    for reason, decision, n in lost:
        log.warning("event_reviews rebuild: %d row(s) with reason=%r, "
                    "decision=%r are outside the current vocabulary; kept with "
                    "the unknown value moved into comment (reason -> NULL, "
                    "decision -> 'unsure').", n, reason, decision)
    return True


def review_exclusion_clause(conn, uuid_col='events.uuid', reviewer=None):
    """SQL predicate that keeps only events no reviewer rejected.

    Parameters
    ----------
    conn : sqlite3.Connection
        Connection to the database being queried.
    uuid_col : str, optional
        Qualified uuid column of the outer query. Default ``'events.uuid'``.
    reviewer : str or None, optional
        Count only this reviewer's rejections. ``None`` (default) excludes an
        event that ANY reviewer rejected.

    Returns
    -------
    tuple of (str or None, list)
        ``(sql, params)`` to AND into a WHERE clause, or ``(None, [])`` when
        the database has no ``event_reviews`` table (nothing can be rejected).
    """
    if not _table_columns(conn, 'event_reviews'):
        return None, []
    sql = ("NOT EXISTS (SELECT 1 FROM event_reviews r "
           f"WHERE r.uuid = {uuid_col} AND r.decision = 'reject'")
    params = []
    if reviewer is not None:
        sql += " AND r.reviewer = ?"
        params.append(str(reviewer))
    return sql + ")", params


def _reviewed_at_now():
    """Current local time, ISO 8601 to the second, with its UTC offset."""
    return datetime.datetime.now().astimezone().isoformat(timespec='seconds')


def store_event_review(conn, uuid, decision, reviewer, reason=None,
                       comment=None, event_type=None, channel=None,
                       start_time=None, run_id=None, subject=None,
                       reviewed_at=None, commit=True, method=None,
                       freq_lower=None, freq_upper=None, sample_id=None,
                       blind=None):
    """Store one reviewer's decision on one event.

    Writes with ``INSERT OR REPLACE`` on ``(uuid, reviewer)``: a reviewer who
    changes their mind overwrites their own row, and never another
    reviewer's. Creates the table first when it is missing.

    Parameters
    ----------
    conn : sqlite3.Connection
        Open write connection.
    uuid : str
        ``events.uuid`` of the event reviewed.
    decision : {'accept', 'reject', 'unsure'}
        The call (:data:`REVIEW_DECISIONS`).
    reviewer : str
        Who made it. Must be non-empty after stripping whitespace.
    reason : str or None, optional
        One of :data:`REVIEW_REASONS`, or ``None``. Not required by the
        library for any decision; whether a reject must carry one is a GUI
        policy. Default ``None``.
    comment : str or None, optional
        Free text. Required (non-empty) when ``reason`` is ``'other'``.
        Default ``None``.
    event_type, channel, start_time, run_id, subject : optional
        Event identity. Each one not given is copied from the ``events`` row
        (``subject`` from that row's ``detection_runs`` entry, when that
        table has the column). ``event_type``, ``channel`` and ``start_time``
        are required only when the uuid is not in ``events``.
    reviewed_at : str or None, optional
        ISO 8601 timestamp to store. ``None`` (default) stamps the current
        time. Pass the original value to restore a decision exactly (undo).
    commit : bool, optional
        Commit after the write. Default True. With False nothing is
        committed (unless the table had to be created or migrated first), so
        the caller can batch decisions or roll them back.
    method, freq_lower, freq_upper : optional
        The event's own detecting method (``events.method``, never a run's
        joined method set) and band, copied from ``events`` when not given.
        :func:`rematch_orphaned_reviews` matches only on these.
    sample_id : str or None, optional
        The review sample the decision was made in (sample mode, event in
        the sample). ``None`` (default) for a decision made while browsing;
        such a decision does not count toward a sample's precision.
    blind : bool or None, optional
        True when other reviewers' decisions were hidden, False when shown.
        Stored as 1/0; ``None`` (default) stores NULL (not recorded).

    Returns
    -------
    dict
        The stored row, keyed by :data:`REVIEW_COLUMNS`.

    Raises
    ------
    ValueError
        For an unknown decision or reason, ``reason='other'`` without a
        comment, an empty reviewer, or a uuid that
        is not in ``events`` when ``event_type``, ``channel`` and
        ``start_time`` are not all given (such a review could never be
        re-matched to an event).
    """
    if decision not in REVIEW_DECISIONS:
        raise ValueError(f"decision must be one of {REVIEW_DECISIONS}, "
                         f"got {decision!r}")
    if reason is not None and reason not in REVIEW_REASONS:
        raise ValueError(f"reason must be None or one of {REVIEW_REASONS}, "
                         f"got {reason!r}")
    if reason == 'other' and (comment is None or not str(comment).strip()):
        raise ValueError("reason 'other' requires a non-empty comment saying "
                         "what the other reason is")
    if reviewer is None or not str(reviewer).strip():
        raise ValueError("reviewer must be a non-empty name")
    if not uuid:
        raise ValueError("uuid must be given")
    reviewer = str(reviewer).strip()

    ensure_event_reviews_schema(conn)

    event = None
    ev_cols = _table_columns(conn, 'events')
    if ev_cols:
        has_run = 'run_id' in ev_cols
        # detection_runs.subject only arrives through ensure_direct_write_schema,
        # which a review GUI must not call; a database written before it has
        # the table without the column, and the subject is then left NULL.
        has_runs_subject = 'subject' in _table_columns(conn, 'detection_runs')
        sel = ', '.join(
            f"e.{c}" if c in ev_cols else 'NULL'
            for c in ('event_type', 'channel', 'start_time', 'run_id',
                      'method', 'freq_lower', 'freq_upper'))
        if has_run and has_runs_subject:
            sql = (f"SELECT {sel}, d.subject FROM events e "
                   f"LEFT JOIN detection_runs d ON d.run_id = e.run_id "
                   f"WHERE e.uuid = ?")
        else:
            sql = f"SELECT {sel}, NULL FROM events e WHERE e.uuid = ?"
        event = conn.execute(sql, (str(uuid),)).fetchone()

    if event is None and (event_type is None or channel is None
                          or start_time is None):
        raise ValueError(
            f"Event {uuid} is not in the events table, and event_type, "
            f"channel and start_time were not all given, so the review could "
            f"never be matched back to an event.")
    if event is not None:
        (ev_type, ev_chan, ev_start, ev_run, ev_meth, ev_lo, ev_hi,
         ev_subj) = event
        event_type = ev_type if event_type is None else event_type
        channel = ev_chan if channel is None else channel
        start_time = ev_start if start_time is None else start_time
        run_id = ev_run if run_id is None else run_id
        subject = ev_subj if subject is None else subject
        method = ev_meth if method is None else method
        freq_lower = ev_lo if freq_lower is None else freq_lower
        freq_upper = ev_hi if freq_upper is None else freq_upper

    row = {
        'uuid': str(uuid), 'reviewer': reviewer, 'run_id': run_id,
        'subject': subject, 'event_type': event_type, 'channel': channel,
        'start_time': None if start_time is None else float(start_time),
        'method': None if method is None else str(method),
        'freq_lower': None if freq_lower is None else float(freq_lower),
        'freq_upper': None if freq_upper is None else float(freq_upper),
        'decision': decision, 'reason': reason, 'comment': comment,
        'reviewed_at': reviewed_at or _reviewed_at_now(),
        'turtlewave_version': provenance()['turtlewave_version'],
        'sample_id': None if sample_id is None else str(sample_id),
        'blind': None if blind is None else int(bool(blind)),
    }
    conn.execute(
        f"INSERT OR REPLACE INTO event_reviews ({', '.join(REVIEW_COLUMNS)}) "
        f"VALUES ({', '.join(['?'] * len(REVIEW_COLUMNS))})",
        [row[c] for c in REVIEW_COLUMNS])
    if commit:
        conn.commit()
    return row


def delete_event_review(conn, uuid, reviewer, commit=True):
    """Remove one reviewer's decision on one event.

    Other reviewers' rows on the same event are untouched. Used to clear a
    decision and to undo a first decision; to undo a changed decision,
    re-store the previous row with :func:`store_event_review`, passing its
    original ``reviewed_at``.

    Parameters
    ----------
    conn : sqlite3.Connection
        Open write connection.
    uuid : str
        ``event_reviews.uuid`` of the decision.
    reviewer : str
        Whose decision to remove (stripped, as :func:`store_event_review`
        stores it).
    commit : bool, optional
        Commit after the delete. Default True.

    Returns
    -------
    bool
        True when a row was removed, False when there was none (including a
        database without the ``event_reviews`` table).
    """
    if not _table_columns(conn, 'event_reviews'):
        return False
    cur = conn.execute(
        "DELETE FROM event_reviews WHERE uuid = ? AND reviewer = ?",
        (str(uuid), str(reviewer).strip()))
    if commit:
        conn.commit()
    return cur.rowcount > 0


def _review_filter_values(value):
    """``None`` -> None; a scalar -> [str]; an iterable -> [str, ...]."""
    if value is None:
        return None
    if isinstance(value, (list, tuple, set)):
        return [str(v) for v in value]
    return [str(value)]


def read_event_reviews(db, uuid=None, reviewer=None, decision=None,
                       include_orphaned=False):
    """Read stored review decisions.

    Parameters
    ----------
    db : str or sqlite3.Connection
        Database path (opened, read, and closed again) or an open
        connection (left open).
    uuid, reviewer, decision : str or list of str or None, optional
        Filters; each accepts one value or a list. Default ``None`` (all).
        ``reviewer=name`` alone is the blind view (one reviewer's own
        decisions) and is served by an index on ``reviewer``.
    include_orphaned : bool, optional
        Also return reviews whose uuid is no longer in ``events`` -- the
        event was re-detected under a different band, method or stage set,
        or deleted. Default False, which returns only reviews of events
        that exist.

    Returns
    -------
    pandas.DataFrame
        Columns :data:`REVIEW_COLUMNS` plus ``orphaned`` (bool), ordered by
        ``channel, start_time, reviewer``. Empty, with those columns, when the
        database has no ``event_reviews`` table.
    """
    import pandas as pd

    columns = list(REVIEW_COLUMNS) + ['orphaned']
    own = not isinstance(db, sqlite3.Connection)
    if own:
        if not db or not os.path.exists(db):
            raise FileNotFoundError(f"No database at {db!r}")
        # Plain connect, as the other readers here: a file: URI would
        # misread a path holding '?' or '#'. Nothing below writes.
        conn = sqlite3.connect(db, timeout=60.0)
    else:
        conn = db
    try:
        if not _table_columns(conn, 'event_reviews'):
            return pd.DataFrame(columns=columns)
        has_events = bool(_table_columns(conn, 'events'))
        orphan_sql = ("(NOT EXISTS (SELECT 1 FROM events e "
                      "WHERE e.uuid = r.uuid))" if has_events else "1")
        where, params = [], []
        for col, val in (('uuid', uuid), ('reviewer', reviewer),
                         ('decision', decision)):
            vals = _review_filter_values(val)
            if vals is not None:
                where.append(f"r.{col} IN ({', '.join(['?'] * len(vals))})")
                params.extend(vals)
        if not include_orphaned:
            where.append(f"NOT {orphan_sql}")
        clause = (" WHERE " + " AND ".join(where)) if where else ""
        # A database a read-only GUI opened may predate a column; read it
        # as NULL rather than fail.
        have = _table_columns(conn, 'event_reviews')
        cols_sql = ', '.join(f"r.{c}" if c in have else f"NULL AS {c}"
                             for c in REVIEW_COLUMNS)
        sql = (f"SELECT {cols_sql}, "
               f"{orphan_sql} AS orphaned FROM event_reviews r{clause} "
               f"ORDER BY r.channel, r.start_time, r.reviewer")
        df = pd.read_sql_query(sql, conn, params=params)
        df['orphaned'] = df['orphaned'].astype(bool)
        return df
    finally:
        if own:
            conn.close()


def ensure_reviewed_view(conn, logger=None):
    """(Re)create the ``events_reviewed`` view and its density twin.

    ``events_reviewed`` is every ``events`` column plus a per-event review
    summary (``n_reviews``, ``n_accept``, ``n_reject``, ``n_unsure``, all 0
    for an unreviewed event), keeping only events that NO reviewer rejected.
    Unreviewed and ``unsure`` events stay in. ``v_event_density_reviewed`` is
    :func:`ensure_density_view` over this view.

    Creates ``event_reviews`` first when it is missing. Dropped and recreated
    on every call, like ``v_event_density``.

    Parameters
    ----------
    conn : sqlite3.Connection
        Open write connection. Commits, does not close.
    logger : logging.Logger or None, optional
        Logger for a failure to create a view. Default ``None``.

    Returns
    -------
    bool
        True when both views exist on return. False when the database has no
        ``events`` table yet or a view could not be created (logged).

    Notes
    -----
    The rule is "any reviewer rejected". For one reviewer's view of the data
    use ``event_density(..., exclude_rejected=True, reviewer=name)`` or
    :func:`review_exclusion_clause` directly.
    """
    ensure_event_reviews_schema(conn, logger=logger)
    return _create_reviewed_views(conn, logger=logger)


def _create_reviewed_views(conn, logger=None):
    """Drop and recreate ``events_reviewed`` and ``v_event_density_reviewed``.

    Assumes ``event_reviews`` exists. Returns False (logged) when ``events``
    is missing or a view cannot be created.
    """
    if not _table_columns(conn, 'events'):
        return False
    try:
        conn.execute("DROP VIEW IF EXISTS events_reviewed")
        conn.execute('''
        CREATE VIEW events_reviewed AS
        SELECT e.*,
               COALESCE(s.n_reviews, 0) AS n_reviews,
               COALESCE(s.n_accept, 0)  AS n_accept,
               COALESCE(s.n_reject, 0)  AS n_reject,
               COALESCE(s.n_unsure, 0)  AS n_unsure
        FROM events e
        LEFT JOIN (
            SELECT uuid,
                   COUNT(*)                                       AS n_reviews,
                   SUM(CASE WHEN decision = 'accept' THEN 1 ELSE 0 END) AS n_accept,
                   SUM(CASE WHEN decision = 'reject' THEN 1 ELSE 0 END) AS n_reject,
                   SUM(CASE WHEN decision = 'unsure' THEN 1 ELSE 0 END) AS n_unsure
            FROM event_reviews
            GROUP BY uuid
        ) s ON s.uuid = e.uuid
        WHERE COALESCE(s.n_reject, 0) = 0
        ''')
        conn.commit()
    except sqlite3.Error as e:
        if logger is not None:
            logger.warning(
                "Could not create the events_reviewed SQL view (%s). "
                "exclude_rejected in density and CSV export is unaffected.", e)
        return False
    return ensure_density_view(conn, logger=logger, source='events_reviewed')


def rematch_orphaned_reviews(conn, tolerance_s=0.1, dry_run=True,
                             logger=None, channels=None, event_type=None):
    """Propose (or apply) a new event for each orphaned review.

    A detection run that replaces channels (``replace_channels=``) calls this
    itself, scoped to the channels it replaced, through
    :func:`carry_over_reviews`; call it directly to inspect or re-key the
    orphans of other channels, or after changing ``tolerance_s``.

    A review is orphaned when its uuid is no longer in ``events``. Its
    successor must be the SAME detection: an event of the same
    ``event_type``, on the same ``channel``, detected by the review's own
    method (any of its :func:`method_spellings`, so ``AASM/Massimini2004``
    and ``AASM_Massimini2004`` match, but plain ``Massimini2004`` does not),
    in the same band, starting within ``tolerance_s``. Events that are near
    in time but differ in method or band are REPORTED, never applied: a
    decision made on a Massimini2004 wave says nothing about an Ngo2015
    detection at the same time, and a band change changes what the detector
    found.

    Parameters
    ----------
    conn : sqlite3.Connection
        Open connection (a write connection when ``dry_run`` is False).
    tolerance_s : float, optional
        Largest start-time difference accepted, in seconds. Default 0.1.
    dry_run : bool, optional
        True (default) only reports. False re-keys every review whose status
        is ``'proposed'`` onto its candidate: ``uuid``, ``run_id`` and
        ``start_time`` take the new event's values, ``reviewed_at``, the
        decision, method and band are kept, and ``comment`` gains a
        ``[rematched from <old uuid>, dt=<s>]`` note. A review-sample event
        (``review_samples``) whose uuid is the old one takes the new uuid
        too, keeping its draw-time ``end_time``, so the carried decision
        still counts for that sample event and the sample's 0.05 s end-time
        rule still voids it when the re-detected event ends elsewhere.
        Nothing else is written, and nothing is ever deleted.
    logger : logging.Logger or None, optional
        Logger for the summary. Default ``None``.
    channels : str or sequence of str or None, optional
        Only consider orphaned reviews of these channels. Default ``None``
        (every channel).
    event_type : str or None, optional
        Only consider orphaned reviews of this event type. Default ``None``
        (every type).

    Returns
    -------
    pandas.DataFrame
        One row per orphaned review: ``old_uuid``, ``reviewer``, ``decision``,
        ``event_type``, ``channel``, ``old_start_time``, ``old_method``,
        ``old_freq_lower``, ``old_freq_upper``, ``new_uuid``,
        ``new_start_time``, ``new_method``, ``new_freq_lower``,
        ``new_freq_upper``, ``dt`` (new minus old start, s),
        ``n_candidates`` (same method and band, within tolerance),
        ``status`` and ``applied``. ``status`` is one of:

        * ``'proposed'`` -- exactly one same-method, same-band candidate,
          not yet reviewed by this reviewer and not claimed by another of
          their orphans. The only status ever applied.
        * ``'ambiguous'`` -- several such candidates; the nearest is shown.
        * ``'conflict'`` -- the reviewer already reviewed the candidate, or
          two of their orphans point at it.
        * ``'band_changed'`` -- same method within tolerance, other band.
        * ``'method_changed'`` -- only other methods within tolerance.
        * ``'method_unknown'`` -- the review predates the stored method and
          band, so no successor can be verified.
        * ``'no_match'`` -- nothing within tolerance.

        For the three non-matching statuses the nearest event is shown in
        the ``new_*`` columns for information.

    Notes
    -----
    A start-time match is evidence, not proof, that two detections are the
    same event. Read the dry run before applying, and keep ``tolerance_s``
    well under a typical event duration.
    """
    import pandas as pd

    cols = ['old_uuid', 'reviewer', 'decision', 'event_type', 'channel',
            'old_start_time', 'old_method', 'old_freq_lower',
            'old_freq_upper', 'new_uuid', 'new_start_time', 'new_method',
            'new_freq_lower', 'new_freq_upper', 'dt', 'n_candidates',
            'status', 'applied']
    orphans = read_event_reviews(conn, include_orphaned=True)
    orphans = orphans[orphans['orphaned']]
    chan_scope = _review_filter_values(channels)
    if chan_scope is not None:
        orphans = orphans[orphans['channel'].astype(str).isin(chan_scope)]
    if event_type is not None:
        orphans = orphans[orphans['event_type'] == str(event_type)]
    if orphans.empty or not _table_columns(conn, 'events'):
        return pd.DataFrame(columns=cols)

    def _missing(value):
        return value is None or (isinstance(value, float) and np.isnan(value))

    def _same_band(a_lo, a_hi, b_lo, b_hi):
        for a, b in ((a_lo, b_lo), (a_hi, b_hi)):
            if _missing(a) != _missing(b):
                return False
            if not _missing(a) and abs(float(a) - float(b)) > 1e-6:
                return False
        return True

    out = []
    for rv in orphans.itertuples(index=False):
        rec = dict.fromkeys(cols)
        rec.update(old_uuid=rv.uuid, reviewer=rv.reviewer,
                   decision=rv.decision, event_type=rv.event_type,
                   channel=rv.channel, old_start_time=rv.start_time,
                   old_method=None if _missing(rv.method) else rv.method,
                   old_freq_lower=rv.freq_lower, old_freq_upper=rv.freq_upper,
                   n_candidates=0, status='no_match', applied=False)
        if _missing(rv.start_time):
            out.append(rec)
            continue
        near = conn.execute(
            "SELECT uuid, start_time, method, freq_lower, freq_upper "
            "FROM events WHERE event_type IS ? AND channel IS ? "
            "AND start_time BETWEEN ? AND ? ORDER BY ABS(start_time - ?)",
            (rv.event_type, rv.channel, float(rv.start_time) - tolerance_s,
             float(rv.start_time) + tolerance_s,
             float(rv.start_time))).fetchall()
        if near:
            best = near[0]
        if rec['old_method'] is None:
            rec['status'] = 'method_unknown' if near else 'no_match'
            cands = []
        else:
            spellings = method_spellings(rec['old_method'])
            same_m = [c for c in near if c[2] in spellings]
            cands = [c for c in same_m if _same_band(
                c[3], c[4], rv.freq_lower, rv.freq_upper)]
            if cands:
                best = cands[0]
            elif same_m:
                rec['status'] = 'band_changed'
                best = same_m[0]
            elif near:
                rec['status'] = 'method_changed'
        rec['n_candidates'] = len(cands)
        if near:
            rec.update(new_uuid=best[0], new_start_time=best[1],
                       new_method=best[2], new_freq_lower=best[3],
                       new_freq_upper=best[4],
                       dt=float(best[1]) - float(rv.start_time))
        if cands:
            taken = conn.execute(
                "SELECT 1 FROM event_reviews WHERE uuid = ? AND reviewer = ?",
                (best[0], rv.reviewer)).fetchone()
            if taken:
                rec['status'] = 'conflict'
            elif len(cands) > 1:
                rec['status'] = 'ambiguous'
            else:
                rec['status'] = 'proposed'
        out.append(rec)

    result = pd.DataFrame(out, columns=cols)
    # Two orphans of one reviewer pointing at the same new event cannot both
    # move there ((uuid, reviewer) is the key), and which one is right is not
    # decidable here: demote both.
    prop = result['status'] == 'proposed'
    dup = result.loc[prop].duplicated(['new_uuid', 'reviewer'], keep=False)
    result.loc[dup.index[dup.values], 'status'] = 'conflict'
    if not dry_run and (result['status'] == 'proposed').any():
        has_run = 'run_id' in _table_columns(conn, 'events')
        moved = {}
        try:
            for i, rec in result.iterrows():
                if rec['status'] != 'proposed':
                    continue
                new_run = None
                if has_run:
                    new_run = conn.execute(
                        "SELECT run_id FROM events WHERE uuid = ?",
                        (rec['new_uuid'],)).fetchone()[0]
                note = (f"[rematched from {rec['old_uuid']}, "
                        f"dt={rec['dt']:.3f}s]")
                conn.execute(
                    "UPDATE event_reviews SET uuid = ?, run_id = ?, "
                    "start_time = ?, comment = CASE WHEN comment IS NULL OR "
                    "comment = '' THEN ? ELSE comment || ' ' || ? END "
                    "WHERE uuid = ? AND reviewer = ?",
                    (rec['new_uuid'], new_run, float(rec['new_start_time']),
                     note, note, rec['old_uuid'], rec['reviewer']))
                result.at[i, 'applied'] = True
                moved.setdefault(rec['old_uuid'], set()).add(rec['new_uuid'])
            n_samples = _rekey_review_samples(conn, moved, logger=logger)
            conn.commit()
        except Exception:
            conn.rollback()
            result['applied'] = False
            raise
        if logger is not None and n_samples:
            logger.info("Re-keyed %d review-sample event(s) onto their "
                        "rematched successor", n_samples)
    if logger is not None:
        counts = result['status'].value_counts().to_dict()
        logger.info("Orphaned reviews: %d (%s); %s", len(result), counts,
                    'dry run, nothing written' if dry_run else
                    f"{int(result['applied'].sum())} re-keyed")
    return result


def _rekey_review_samples(conn, moved, logger=None):
    """Point review-sample events at the successor their reviews moved to.

    ``moved`` maps an old uuid to the set of new uuids its applied reviews
    were re-keyed onto (one, unless something is badly wrong). Only
    ``review_samples.uuid`` changes: ``end_time`` stays the value stored at
    the draw, so ``review_sampling``'s end-time rule still judges whether
    the successor is the event that was sampled, and ``sort_key`` /
    ``prn`` stay the draw-time keys that selected it. A sample that already
    holds the new uuid is left alone (warned). Does not commit.

    Returns
    -------
    int
        Sample rows re-keyed.
    """
    if not moved or not _table_columns(conn, 'review_samples'):
        return 0
    log = logger if logger is not None else logging.getLogger(__name__)
    n = 0
    for old, news in moved.items():
        if len(news) != 1:
            log.warning("Review-sample event %s: reviews moved to %d "
                        "different events %s; sample left on the old uuid",
                        old, len(news), sorted(news))
            continue
        new = next(iter(news))
        for (sid,) in conn.execute(
                "SELECT sample_id FROM review_samples WHERE uuid = ?",
                (old,)).fetchall():
            if conn.execute(
                    "SELECT 1 FROM review_samples WHERE sample_id = ? "
                    "AND uuid = ?", (sid, new)).fetchone():
                log.warning("Review sample %s already holds event %s; its "
                            "old event %s stays in the sample as missing",
                            sid, new, old)
                continue
            conn.execute("UPDATE review_samples SET uuid = ? "
                         "WHERE sample_id = ? AND uuid = ?", (new, sid, old))
            n += 1
    return n


def carry_over_reviews(conn, event_type, channels, tolerance_s=0.1,
                       logger=None):
    """Re-attach earlier review decisions after a channel was re-detected.

    Runs :func:`rematch_orphaned_reviews` with ``dry_run=False``, limited
    to the orphaned reviews of ``event_type`` on ``channels``. A decision
    moves only onto the SAME detection (same method, band and channel,
    start within ``tolerance_s``); everything else stays orphaned, as it
    was. Called by :func:`write_channel_events` after every successful
    replace, so a detection run with ``replace_channels=`` does this
    without being asked.

    The rematch is scoped by channel and event type, not by run, so it
    also re-attaches OLDER orphaned reviews of that channel and event type
    (left by an earlier re-detect that had no successor then) whenever an
    exact same-method, same-band successor now exists.

    Never raises: a database without ``event_reviews`` (written before
    4.6), an empty one, or a failure inside the rematch (rolled back,
    logged as a warning) all return. The replaced events are already
    committed by then and are not affected.

    Parameters
    ----------
    conn : sqlite3.Connection
        Open write connection with no transaction pending.
    event_type : str
        Event type of the run that replaced the channels.
    channels : str or sequence of str
        The replaced channels.
    tolerance_s : float, optional
        Largest start-time difference accepted, in seconds. Default 0.1,
        as :func:`rematch_orphaned_reviews`.
    logger : logging.Logger or None, optional
        Logger for the one-line summary (INFO when any orphaned review was
        in scope). Defaults to this module's logger.

    Returns
    -------
    dict or None
        ``{'carried': n, 'unmatched': n, 'near_miss': n}``: decisions
        re-keyed; decisions left orphaned because nothing (or nothing
        unambiguous) matched (``no_match``, ``ambiguous``, ``conflict``,
        ``method_unknown``); and decisions left orphaned whose nearest event
        differs only in method or band (``method_changed``,
        ``band_changed``, reported but never applied). ``None`` when the
        rematch failed.
    """
    log = logger if logger is not None else logging.getLogger(__name__)
    chans = _review_filter_values(channels) or []
    counts = {'carried': 0, 'unmatched': 0, 'near_miss': 0}
    if not chans or not _table_columns(conn, 'event_reviews'):
        return counts
    try:
        res = rematch_orphaned_reviews(conn, tolerance_s=tolerance_s,
                                       dry_run=False, logger=None,
                                       channels=chans, event_type=event_type)
    except Exception as e:
        try:
            conn.rollback()
        except Exception:
            pass
        log.warning("Could not carry review decisions over to the re-detected "
                    "%s events on %s (%s). The decisions are kept, orphaned; "
                    "rematch_orphaned_reviews can re-attach them later.",
                    event_type, ', '.join(chans), e)
        return None
    if res.empty:
        log.debug("Review carry-over (%s on %s): no orphaned decisions",
                  event_type, ', '.join(chans))
        return counts
    near = res['status'].isin(['method_changed', 'band_changed'])
    counts['carried'] = int(res['applied'].sum())
    counts['near_miss'] = int((near & ~res['applied']).sum())
    counts['unmatched'] = len(res) - counts['carried'] - counts['near_miss']
    log.info("Review carry-over (%s on %s): %d decision(s) carried over, "
             "%d left unmatched, %d near miss(es) with a different method or "
             "band not applied (see rematch_orphaned_reviews)",
             event_type, ', '.join(chans), counts['carried'],
             counts['unmatched'], counts['near_miss'])
    return counts


def record_run(conn, run_id, event_type, method, citation, params_json,
               ref_chan, polar, stages, reject_artifacts=None,
               reject_arousals=None, subject=None, reject_types=None,
               interpolated_channels=None, annotation_file=None,
               annotations=None):
    """Write one ``detection_runs`` provenance row for an invocation.

    Parameters
    ----------
    conn : sqlite3.Connection
        Open write connection (schema already ensured).
    run_id : str
        Unique id for this invocation (a fresh ``uuid4`` per call).
    event_type : str
        Event type detected.
    method : str
        Method name(s), joined for multi-method runs.
    citation : str
        Literature citation for the method.
    params_json : str
        JSON string of the full parameter dict (thresholds/band/durations).
    ref_chan : str
        Reference channel(s), serialized.
    polar : str
        Polarity flag (``'normal'`` / ``'opposite'``).
    stages : str
        Requested stage set, serialized.
    reject_artifacts, reject_arousals : bool or None, optional
        Deprecated shims for ``reject_types``. Default ``None``.
    subject : str or None, optional
        Recording this run belongs to. Stored so a run is attributable and so
        :func:`assert_single_subject` can see it even on a run that stored no
        ``analysed_time`` row. Default ``None``.
    reject_types : str or iterable of str or None, optional
        The run's reject set. Stored as
        :func:`turtlewave_hdEEG.utils.reject_key`; the two boolean columns are
        written as membership of it so a pre-4.4 reader still sees something
        true. Default ``None`` (resolves to the library default).
    interpolated_channels : iterable of str or None, optional
        The run's selected channels that the recording marks as interpolated
        (:func:`turtlewave_hdEEG.utils.interpolated_channels`). Stored as a
        JSON list, ``'[]'`` when there are none. ``None`` (default) stores
        NULL, meaning "not checked", which is how pre-4.5 rows read.
    annotation_file : str or None, optional
        Scoring file of the run, used for ``annotation_hash`` when
        ``annotations`` is not given. Default ``None``.
    annotations : Annotations or None, optional
        The scoring object the run used; its :func:`scoring_hash` (current
        rater) is stored in ``annotation_hash``. Default ``None``; with
        neither given the column is NULL.
    """
    import json
    from .utils import reject_key, resolve_reject_types
    resolved = resolve_reject_types(reject_types, reject_artifacts,
                                    reject_arousals)
    prov = provenance()
    conn.execute('''
    INSERT OR REPLACE INTO detection_runs
        (run_id, subject, event_type, method, citation, params_json, ref_chan,
         polar, stages, reject_types, reject_artifacts, reject_arousals,
         turtlewave_version, wonambi_version, numpy_version, git_sha, timestamp,
         interpolated_channels, annotation_hash)
    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
    ''', (
        run_id, (None if subject is None else str(subject)),
        event_type, method, citation, params_json,
        str(ref_chan), str(polar), str(stages), reject_key(resolved),
        1 if 'Artefact' in resolved else 0, 1 if 'Arousal' in resolved else 0,
        prov['turtlewave_version'], prov['wonambi_version'],
        prov['numpy_version'], git_sha(), datetime.datetime.now().isoformat(),
        (None if interpolated_channels is None
         else json.dumps([str(c) for c in interpolated_channels])),
        scoring_hash(annotations if annotations is not None
                     else annotation_file),
    ))
    conn.commit()


def record_rerun(conn, rerun_id, run_id, event_type, method, freq_lower,
                 freq_upper, stages, replace_channels, redetected_channels,
                 dropped_channels, sidecar_path, backup_path, requested_by):
    """Write one ``rerun_log`` provenance row for a scoped channel re-detection.

    Makes a scoped re-run self-describing: which channels were requested, which
    were actually re-detected vs forced-drop by the clean gate, and the sidecar
    and ``qc_backup`` snapshot paths that constitute the rollback.

    Parameters
    ----------
    conn : sqlite3.Connection
        Open write connection (schema already ensured).
    rerun_id : str
        Unique id for this re-run invocation (a fresh ``uuid4``).
    run_id : str
        The ``detection_runs`` row id written for this re-run's detection.
    event_type, method : str
        Detection scope.
    freq_lower, freq_upper : float
        Band bounds.
    stages : str
        Requested stage set, serialized.
    replace_channels : sequence of str
        Channels handed to the re-run as the replace scope.
    redetected_channels : sequence of str
        Channels actually re-detected (passed the clean gate).
    dropped_channels : sequence of str
        Channels the clean gate forced to drop (not re-detected).
    sidecar_path : str or None
        Path to the reviewer artefact sidecar XML.
    backup_path : str or None
        Path to the ``qc_backup`` snapshot directory (the rollback point).
    requested_by : str or None
        Reviewer name, for provenance.
    """
    import json as _json
    conn.execute('''
    INSERT OR REPLACE INTO rerun_log
        (rerun_id, run_id, event_type, method, freq_lower, freq_upper, stages,
         replace_channels, redetected_channels, dropped_channels,
         sidecar_path, backup_path, requested_by, timestamp)
    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
    ''', (
        rerun_id, run_id, event_type, method,
        float(freq_lower) if freq_lower is not None else None,
        float(freq_upper) if freq_upper is not None else None,
        str(stages),
        _json.dumps(sorted(str(c) for c in (replace_channels or []))),
        _json.dumps(sorted(str(c) for c in (redetected_channels or []))),
        _json.dumps(sorted(str(c) for c in (dropped_channels or []))),
        sidecar_path, backup_path, requested_by,
        datetime.datetime.now().isoformat(),
    ))
    conn.commit()


def recover_run_scope(db_path, event_type, method, freq_lower=None,
                      freq_upper=None):
    """Read the reference/polarity/cat of the most recent matching run.

    Used by the re-run guard to reuse the ORIGINAL run's invariant parameters
    (``ref_chan``, ``polar``, ``cat``) rather than a driver/GUI default -- a
    wrong ``polar`` inverts trough polarity (the same failure axis as the PAC
    180 degree bug), and a different ``ref_chan`` makes every amplitude
    threshold incomparable. Returns ``None`` when no matching run is on record,
    so the caller can REFUSE to re-detect rather than guess.

    Parameters
    ----------
    db_path : str
        Path to the SQLite database.
    event_type : str
        Event type of the scope to recover (e.g. ``'spindle'``).
    method : str
        Method string to match against ``detection_runs.method``.
    freq_lower, freq_upper : float or None, optional
        Band bounds. When both are given the params dict is checked for a
        matching band before accepting the row, so a same-method run at a
        different band is not mistaken for this scope. When ``None`` the band is
        not used to disambiguate.

    Returns
    -------
    dict or None
        ``{'ref_chan', 'polar', 'cat', 'cat_recorded', 'reject_types',
        'reject_artifacts', 'reject_arousals', 'stages', 'run_id', 'params',
        'turtlewave_version'}`` from the most recent matching
        ``detection_runs`` row, or ``None`` if no such row exists.
        ``params`` is the full recorded parameter dict (thresholds/band/
        durations) so a re-run can reuse the original detector thresholds, not
        just the invariants.

        ``reject_types`` is a **list** of the run's actual reject set,
        preferred from the ``reject_types`` column, falling back to
        ``params_json`` and finally to what the two booleans imply (which is
        exact for a pre-4.4 run, since those runs could reject nothing else).
        An empty list is a recorded "reject nothing"; ``None`` means the run
        recorded no set at all (no column, no ``params_json`` entry, both
        booleans NULL), so test it with ``is not None``, not truthiness.
        The two booleans are still returned, derived as membership (``None``
        when the set is ``None``).

        ``ref_chan`` and ``polar`` are returned as real Python objects: preferred
        from the typed ``params_json`` when present (P3+ runs), otherwise parsed
        back from the ``detection_runs`` column, which ``record_run`` stored as
        ``str(...)``. The column is parsed with :func:`ast.literal_eval` so
        ``"['M1', 'M2']"`` becomes the list ``['M1', 'M2']`` and ``'[]'`` becomes
        ``[]`` (NOT the repr strings) and ``polar`` ``'None'`` maps to ``None``.
        This matters because the primary re-run target -- databases written by the
        committed P2 path -- has NO ``ref_chan``/``cat`` in ``params_json`` and
        would otherwise recover a string that ``read_data`` cannot use.

        ``cat`` is read only from ``params_json`` (it was never stored in a
        column). ``cat_recorded`` is ``True`` only when the ``cat`` key was
        actually present, so the caller can tell a genuine ``cat=None`` (no
        concatenation) apart from a pre-P3 run that simply never recorded it and
        REFUSE in the latter case (production runs use ``cat=(1, 1, 1, 0)``, so a
        silently-assumed ``None`` would pool differently and shift thresholds).
    """
    import ast as _ast
    import json as _json

    def _parse_ref_col(col):
        """Parse a ``str(ref_chan)`` column back to a Python object."""
        if col is None:
            return None
        s = str(col)
        try:
            return _ast.literal_eval(s)  # "['M1','M2']"->list, '[]'->[], 'None'->None
        except (ValueError, SyntaxError):
            return col  # a bare channel label stored as a plain string

    def _parse_polar_col(col):
        """Parse a ``str(polar)`` column: 'None'->None, else the string."""
        if col is None:
            return None
        s = str(col)
        return None if s == 'None' else s

    # Read-only; 60 s busy timeout for the same reason as the writers (a
    # DELETE-mode database lets a writer block this read).
    conn = sqlite3.connect(db_path, timeout=60.0)
    try:
        has_rt = 'reject_types' in (_table_columns(conn, 'detection_runs') or ())
        rt_col = 'reject_types' if has_rt else 'NULL'
        try:
            cur = conn.execute(f'''
            SELECT run_id, params_json, ref_chan, polar, stages,
                   reject_artifacts, reject_arousals, turtlewave_version,
                   {rt_col}
            FROM detection_runs
            WHERE event_type = ? AND method = ?
            ORDER BY timestamp DESC
            ''', (str(event_type), str(method)))
        except sqlite3.OperationalError:
            return None
        for row in cur.fetchall():
            (run_id, params_json, ref_chan, polar, stages, rj_a, rj_r,
             tw_version, rj_types) = row
            params = {}
            if params_json:
                try:
                    params = _json.loads(params_json)
                except Exception:
                    params = {}
            if freq_lower is not None and freq_upper is not None:
                band = params.get('frequency')
                if band is not None and len(band) == 2:
                    if (abs(float(band[0]) - float(freq_lower)) > 1e-6 or
                            abs(float(band[1]) - float(freq_upper)) > 1e-6):
                        continue  # same method, different band -- keep looking
            # The run's actual reject set: column first, then params_json, then
            # the booleans (exact for a pre-4.4 run -- it could reject nothing
            # else). NOT the library default: a re-run must repeat what the
            # original run did, not what today's default would do.
            if rj_types is not None:
                rejects = [t for t in str(rj_types).split(',') if t]
            elif isinstance(params.get('reject_types'), (list, tuple)):
                rejects = [str(t) for t in params['reject_types']]
            elif rj_a is None and rj_r is None:
                rejects = None   # nothing recorded; NOT "rejected nothing"
            else:
                rejects = (['Artefact'] if rj_a else []) + (['Arousal'] if rj_r
                                                            else [])
            return {
                'run_id': run_id,
                # Prefer the typed params_json value; else parse the stringified
                # column back to a real object (P2 runs lack it in params_json).
                'ref_chan': (params['ref_chan'] if 'ref_chan' in params
                             else _parse_ref_col(ref_chan)),
                'polar': (params['polar'] if 'polar' in params
                          else _parse_polar_col(polar)),
                'cat': params.get('cat'),
                'cat_recorded': 'cat' in params,
                'reject_types': rejects,
                'reject_artifacts': (None if rejects is None
                                     else 'Artefact' in rejects),
                'reject_arousals': (None if rejects is None
                                    else 'Arousal' in rejects),
                'stages': stages,
                'params': params,
                # The library version that WROTE the run. Needed to read a
                # recorded parameter in the semantics it had at the time:
                # before 4.3.0 the slow-wave amplitude thresholds were
                # compared against a sample count for Ngo2015/Staresina2015,
                # so replaying one as a microvolt floor would impose a
                # criterion the original run never applied. ``None`` for a run
                # whose provenance predates the column.
                'turtlewave_version': tw_version,
            }
        return None
    finally:
        conn.close()


def resume_skip_channels(conn, event_type, method, freq_lower, freq_upper,
                         stage_key):
    """Return channels already completed for this exact detection scope.

    A channel is skippable on resume only when a ``processing_status`` row
    matches the full scope (type, method, band, stage set) *and* recorded
    ``success = 1``. Failed channels (``success = 0``) are re-run.

    Parameters
    ----------
    conn : sqlite3.Connection
        Open write connection.
    event_type : str
        Event type.
    method : str
        Method string of the current run.
    freq_lower, freq_upper : float
        Band bounds of the current run.
    stage_key : str
        Joined stage set of the current run (e.g. ``'NREM2NREM3'``).

    Returns
    -------
    set of str
        Channels to skip.
    """
    try:
        cur = conn.execute('''
        SELECT channel FROM processing_status
        WHERE event_type = ? AND method = ? AND freq_lower = ?
          AND freq_upper = ? AND stage = ? AND success = 1
        ''', (event_type, method, freq_lower, freq_upper, stage_key))
        return {row[0] for row in cur.fetchall()}
    except sqlite3.OperationalError:
        # Table not yet migrated to the wide schema (no rows to skip).
        return set()


def _get(ev, *keys):
    """Return the first present, non-``None`` value among ``keys``, else ``None``.

    Deliberately maps a missing morphology field to ``None`` (SQL ``NULL``),
    never ``0.0`` -- the known 0.0-vs-NaN trap where an absent trough becomes a
    real zero-amplitude row.
    """
    for k in keys:
        if k in ev and ev[k] is not None:
            try:
                return float(ev[k])
            except (TypeError, ValueError):
                return None
    return None


def event_det_morphology(ev):
    """Extract the detector's own morphology from a raw event dict.

    Slow-wave and K-complex events carry ``trough_val`` / ``peak_val`` / ``ptp``
    directly. Spindle events generally do not (they are oscillatory, not
    trough-based); absent fields resolve to ``None`` (NULL), not ``0.0``.

    Parameters
    ----------
    ev : dict
        Raw event dict from the Wonambi detector.

    Returns
    -------
    dict
        Keys ``det_trough``, ``det_peak``, ``det_ptp``, ``det_trough_time``,
        ``det_peak_time`` (each ``float`` or ``None``), plus the 4.6 detector
        values ``peak_freq``, ``peak_val_det``, ``rms_det``, ``rms_orig``,
        ``power_orig`` (spindles) and ``det_zero_time`` (slow waves and
        K-complexes), each ``float`` or ``None``. A non-finite value (Wonambi
        returns NaN ``peak_freq`` for an event at the edge of the data) is
        ``None`` too, so it lands as NULL rather than as a number.
    """
    def _finite(*keys):
        value = _get(ev, *keys)
        return value if value is not None and np.isfinite(value) else None

    return {
        'det_trough': _get(ev, 'trough_val'),
        'det_peak': _get(ev, 'peak_val'),
        'det_ptp': _get(ev, 'ptp', 'ptp_det'),
        'det_trough_time': _get(ev, 'trough_time'),
        'det_peak_time': _get(ev, 'peak_time'),
        'peak_freq': _finite('peak_freq'),
        'peak_val_det': _finite('peak_val_det'),
        'rms_det': _finite('rms_det'),
        'rms_orig': _finite('rms_orig'),
        'power_orig': _finite('power_orig'),
        'det_zero_time': _finite('zero_time'),
    }


def sec_to_hms(start_sec, recording_start_time=None):
    """Format an event start time as ``HH:MM:SS.mmm``.

    Parameters
    ----------
    start_sec : float
        Start time in seconds from recording start.
    recording_start_time : datetime.datetime or None
        Absolute recording start. When ``None`` (the common case, since the
        real pipeline bypasses ``LargeDataset``), a relative wall-clock is used.

    Returns
    -------
    str
        Formatted time string.
    """
    try:
        start_sec = float(start_sec)
    except (TypeError, ValueError):
        return ''
    if recording_start_time is not None:
        try:
            evt = recording_start_time + datetime.timedelta(seconds=start_sec)
            return evt.strftime('%H:%M:%S.%f')[:-3]
        except Exception:
            pass
    hours = int(start_sec // 3600)
    minutes = int((start_sec % 3600) // 60)
    sec = start_sec % 60
    return f"{hours:02d}:{minutes:02d}:{sec:06.3f}"


def compute_batched_params(param_segments, frequency, s_freq, n_fft_sec,
                           logger=None):
    """Re-measure amplitude/spectral parameters for a channel in one call.

    Runs :func:`wonambi.trans.analyze.event_params` once over all of a channel's
    in-memory event windows, instead of re-reading the raw file per event. The
    windows are slices of the data the detector actually saw (post
    re-reference / detrend), so with a non-empty reference or detrend enabled
    these values can differ slightly from the legacy per-event raw re-read --
    that difference is intentional (the in-memory values reflect the detector's
    input).

    Parameters
    ----------
    param_segments : list of dict
        Wonambi-style segment dicts (each with a single-channel ``'data'``
        Data object), one per event, in event order.
    frequency : tuple
        Detection band ``(lo, hi)`` used for band power.
    s_freq : float
        Sampling frequency (Hz), for the FFT length.
    n_fft_sec : float or None
        FFT window in seconds; ``None`` disables an explicit ``n_fft``.
    logger : logging.Logger or None
        Optional logger.

    Returns
    -------
    list of dict
        One dict per input segment (aligned by order) with keys ``min_amp``,
        ``max_amp``, ``peak2peak_amp``, ``rms``, ``power``, ``peak_power_freq``,
        ``energy``, ``peak_energy_freq``. Values are ``None`` for windows that
        were empty or failed measurement.
    """
    empty = {'min_amp': None, 'max_amp': None, 'peak2peak_amp': None,
             'rms': None, 'power': None, 'peak_power_freq': None,
             'energy': None, 'peak_energy_freq': None}
    results = [dict(empty) for _ in param_segments]
    if not param_segments:
        return results

    # Drop windows with no samples so a single bad slice can't fail the batch.
    non_empty = []
    for idx, seg in enumerate(param_segments):
        try:
            n = seg['data'].axis['time'][0].size
        except Exception:
            n = 0
        if n > 0:
            non_empty.append((idx, seg))

    if not non_empty:
        return results

    n_fft = int(n_fft_sec * s_freq) if (n_fft_sec and s_freq) else None
    try:
        params = event_params(
            [seg for _, seg in non_empty], 'all',
            band=frequency, n_fft=n_fft)
    except Exception as e:
        if logger is not None:
            logger.warning(f"Batched event_params failed for channel: {e}")
        return results

    if not params:
        return results

    for (orig_idx, _), p in zip(non_empty, params):
        try:
            chan = p['data'].axis['chan'][0][0]
            results[orig_idx] = {
                'min_amp': float(p['minamp'](chan=chan)[0]),
                'max_amp': float(p['maxamp'](chan=chan)[0]),
                'peak2peak_amp': float(p['ptp'](chan=chan)[0]),
                'rms': float(p['rms'](chan=chan)[0]),
                'power': float(p['power'][chan]),
                'peak_power_freq': float(p['peakpf'][chan]),
                'energy': float(p['energy'][chan]),
                'peak_energy_freq': float(p['peakef'][chan]),
            }
        except Exception as e:
            if logger is not None:
                logger.warning(f"Could not read batched params for one event: {e}")
    return results


# Per-``Data``-object memo of "is this trial's time axis strictly increasing?".
#
# ``fast_time_slice`` needs that verdict on EVERY event, but establishing it
# costs O(n_samples); on a whole-night concatenated segment (~2 x 10^6 samples)
# paying it per event would reintroduce a large part of the cost the index-based
# slice exists to remove. The verdict is therefore computed once per (Data,
# time-array) pair and memoised here.
#
# Keys are weak, so caching never keeps a night-length segment alive. The value
# holds a strong reference to the time array it was computed from and the fast
# path re-validates with ``is``, so replacing ``data.axis['time'][trial]`` (as
# ``select``/``math`` do, by building a new Data) invalidates the entry rather
# than silently reusing a verdict about a different array.
_MONOTONIC_TIME_CACHE = WeakKeyDictionary()


def _time_axis_is_strictly_increasing(data, trial=0):
    """Whether a trial's time axis increases strictly, memoised per object.

    Strict increase (no duplicated timestamps) is what makes an index range from
    :func:`numpy.searchsorted` equivalent to Wonambi's value-based selection: a
    repeated timestamp would make ``_get_indices`` resolve every copy to its
    FIRST occurrence, which a contiguous slice does not reproduce.

    Parameters
    ----------
    data : wonambi Data
        Segment whose time axis is tested.
    trial : int, optional
        Trial index. Default 0.

    Returns
    -------
    bool
        True when the trial's time axis is non-empty and strictly increasing.
    """
    try:
        time_values = data.axis['time'][trial]
    except Exception:
        return False
    if not isinstance(time_values, np.ndarray) or time_values.ndim != 1:
        return False

    try:
        cached = _MONOTONIC_TIME_CACHE.get(data)
    except TypeError:  # unhashable / non-weakref-able Data subclass
        cached = None
        cacheable = False
    else:
        cacheable = True
    if cached is not None:
        cached_trial, cached_values, cached_ok = cached
        if cached_trial == trial and cached_values is time_values:
            return cached_ok

    ok = bool(time_values.size > 0 and np.all(np.diff(time_values) > 0))
    if cacheable:
        try:
            _MONOTONIC_TIME_CACHE[data] = (trial, time_values, ok)
        except TypeError:
            pass
    return ok


def fast_time_slice(data, t0, t1):
    """Index-based equivalent of ``select(data, time=(t0, t1))``.

    Wonambi's :func:`wonambi.trans.select.select` resolves a time range by
    building the boolean mask ``(t0 <= values) & (values < t1)`` and then handing
    the selected VALUES to ``Data.__call__``, which calls
    ``wonambi.datatype._get_indices`` -- a Python loop that rescans the whole
    trial's time axis once per requested timestamp ("probably not very fast, but
    it's pretty robust"). On a whole-night concatenated segment that is
    ``O(window_samples x night_samples)`` per event, which dominated the
    direct-to-database detection path.

    Because the time axis within a trial is monotonic, the same window is found
    with two binary searches and taken as a contiguous slice:
    ``O(log night + window)``.

    Boundary convention
    -------------------
    HALF-OPEN, ``[t0, t1)`` -- start inclusive, end exclusive -- reproducing
    ``wonambi/trans/select.py`` exactly. ``searchsorted(..., side='left')`` gives
    the first index with ``value >= t0`` (the first sample the mask keeps) and
    the first index with ``value >= t1`` (one past the last sample it keeps).
    An off-by-one here shifts every measured window, so it is pinned by
    ``test_fast_time_slice_boundary_is_half_open``.

    Why the two agree exactly
    -------------------------
    ``searchsorted`` and Wonambi's mask perform the SAME float64 comparison on
    the SAME values, so on a sorted axis they cannot disagree -- the equality is
    structural, not a numerical coincidence. Every condition below exists to
    establish one of the two premises (sortedness; a common float64 comparison
    domain), and the function declines rather than approximating when it cannot:

    * **strictly increasing** -- duplicated timestamps make
      ``_get_indices`` resolve every copy to its FIRST occurrence, which a
      contiguous slice does not reproduce (on ``t = [1, 2, 2, 3, 4]`` the two
      genuinely return different data).
    * **float64 time axis** -- with a float32 axis NumPy's value-based casting
      evaluates ``t0 <= values`` in float32 while ``searchsorted`` compares in
      float64, and the two disagree by one sample on roughly half of all
      windows. No shipped reader produces one (``wonambi/dataset.py:409`` and
      ``turtlewave_hdEEG/dataset.py:642`` both build float64), so this is a
      guard, not a live case.
    * **finite bounds** -- ``searchsorted`` sorts NaN LAST, so ``t1 = nan``
      would return the whole remainder of the night where the mask
      ``(values < nan)`` selects nothing. That is the one input where an
      unguarded index slice yields a plausible-looking but physically wrong
      measurement window instead of an empty one. Infinities happen to agree,
      but are declined with NaN for one simple predicate.

    Parameters
    ----------
    data : wonambi Data
        Segment to slice. Only single-trial segments with a strictly increasing
        float64 time axis take the fast path; anything else returns ``None`` so
        the caller can fall back to :func:`select`.
    t0, t1 : float
        Window bounds in seconds from recording start. Must both be finite;
        non-finite bounds are declined.

    Returns
    -------
    wonambi Data or None
        A new Data of the same class holding the sliced window, byte-identical
        to ``select(data, time=(t0, t1))``; or ``None`` when the fast path does
        not apply (multi-trial, no time axis, non-monotonic or duplicated
        timestamps, a non-float64 time axis, a non-finite bound, or a data array
        whose shape disagrees with its axes).
    """
    # Non-finite bounds: see "finite bounds" above. Checked FIRST because it is
    # the only condition whose failure would otherwise produce a WRONG window
    # rather than an exception or a mere inefficiency. A non-numeric bound
    # (None, as in Wonambi's open-ended ``time=(None, t1)`` idiom) is declined
    # here too rather than crashing in searchsorted.
    try:
        if not (np.isfinite(t0) and np.isfinite(t1)):
            return None
    except (TypeError, ValueError):
        return None

    # Multi-trial is not handled: ``select`` slices every trial and each trial
    # carries its own time axis. Segments from wonambi's ``fetch(...).read_data``
    # are always single-trial (one ChanTime per segment dict, whatever ``cat``
    # is -- ``cat`` changes the NUMBER of segment dicts, not the trials inside
    # one), so this is a safety net rather than an expected case.
    try:
        if data.number_of('trial') != 1:
            return None
    except Exception:
        return None
    if 'time' not in data.axis:
        return None

    time_values = data.axis['time'][0]
    # float64 only: see "float64 time axis" above. Checked BEFORE the O(n)
    # monotonicity scan so a declined axis costs nothing.
    if (not isinstance(time_values, np.ndarray)
            or time_values.dtype != np.float64):
        return None
    if not _time_axis_is_strictly_increasing(data, 0):
        return None

    array = data.data[0]
    if not isinstance(array, np.ndarray):
        return None
    time_pos = data.index_of('time')
    # An axis/data shape mismatch (e.g. the channel-concatenated segment that
    # ``read_data(concat_chan=True)`` ravels, whose time axis no longer
    # describes the data) must not be sliced by index.
    if array.ndim != len(data.axis) or array.shape[time_pos] != time_values.size:
        return None

    lo = int(np.searchsorted(time_values, t0, side='left'))
    hi = int(np.searchsorted(time_values, t1, side='left'))
    if hi < lo:  # t1 < t0: the mask would be empty, so is the slice
        hi = lo

    # Rebuild the container the way ``select`` does: same class, same s_freq /
    # start_time / attr, one trial, non-selected axes passed through by
    # reference and the time axis replaced by a fresh (copied) array.
    output = data._copy(axis=False)
    for axis_name in data.axis:
        output.axis[axis_name] = np.empty(1, dtype='O')
        output.axis[axis_name][0] = data.axis[axis_name][0]
    output.axis['time'][0] = time_values[lo:hi].copy()
    output.data = np.empty(1, dtype='O')
    index = [slice(None)] * array.ndim
    index[time_pos] = slice(lo, hi)
    output.data[0] = array[tuple(index)].copy()
    return output


def make_param_segment(data, start_time, end_time, event_type, stage,
                       chan, buffer=0.1):
    """Slice an in-memory Data window for one event, for batched measurement.

    Uses :func:`fast_time_slice` (two binary searches + a contiguous slice) and
    falls back to Wonambi's :func:`select` when the fast path does not apply.
    The two produce byte-identical windows; see ``fast_time_slice`` for the
    conditions and the half-open ``[t0, t1)`` boundary convention.

    Parameters
    ----------
    data : wonambi Data
        The (single- or multi-channel) segment the detector ran on.
    start_time, end_time : float
        Event bounds in seconds from recording start.
    event_type : str
        Placed in the segment ``'name'``.
    stage : str or None
        Resolved single stage (metadata only).
    chan : str
        Channel label (metadata; the actual label is taken from the sliced
        data when reading parameters).
    buffer : float
        Symmetric flank in seconds added before/after the event, matching the
        legacy exporter's 100 ms buffer so measured values stay comparable.

    Returns
    -------
    dict or None
        A Wonambi-style segment dict, or ``None`` if slicing failed.
    """
    try:
        t0 = max(0.0, float(start_time) - buffer)
        t1 = float(end_time) + buffer
        sub = fast_time_slice(data, t0, t1)
        if sub is None:
            sub = select(data, time=(t0, t1))
        return {'data': sub, 'name': event_type, 'start': float(start_time),
                'end': float(end_time), 'n_stitch': 0, 'stage': stage,
                'cycle': None, 'chan': chan}
    except Exception:
        return None


def upsert_processing_status(conn, event_type, channel, method, freq_lower,
                             freq_upper, stage_key, success, error_message=None,
                             json_file=None):
    """Insert-or-replace a per-scope ``processing_status`` row.

    Parameters
    ----------
    conn : sqlite3.Connection
        Open write connection.
    event_type, channel, method : str
        Scope identity.
    freq_lower, freq_upper : float
        Band bounds of the run.
    stage_key : str
        Joined stage set of the run.
    success : bool
        Whether the channel completed. ``error_message`` is set to
        ``'No events detected'`` by the caller for a successful-but-empty
        channel to preserve the empty-vs-failed distinction.
    error_message : str or None
        Failure detail (truncated to 500 chars).
    json_file : str or None
        Associated JSON path, if any.
    """
    conn.execute('''
    INSERT OR REPLACE INTO processing_status
        (channel, event_type, method, freq_lower, freq_upper, stage,
         json_file, processed, attempts, last_attempt_time, success,
         error_message)
    VALUES (?, ?, ?, ?, ?, ?, ?, 1, 1, datetime('now'), ?, ?)
    ''', (
        channel, event_type, method, freq_lower, freq_upper, stage_key,
        json_file, 1 if success else 0,
        (error_message[:500] if error_message else None),
    ))


def write_channel_events(conn, run_id, event_type, channel, method,
                         freq_lower, freq_upper, stage_key, events, batched,
                         recording_start_time, n_fft_sec, logger=None,
                         replace=False, replace_methods=None,
                         thresholds=None, carry_reviews=True,
                         review_counts=None):
    """Write one channel's events + status in a single transaction.

    Opens an explicit transaction, ``INSERT OR REPLACE`` s every event row
    (deterministic uuid5, detector-own ``det_*`` morphology, batched re-measured
    and spectral columns) and upserts the channel's ``processing_status`` to
    ``success = 1``, then commits. An empty channel still commits a status row
    with ``error_message = 'No events detected'`` to preserve the
    empty-vs-failed distinction. On any error the transaction is rolled back and
    the exception re-raised for the caller to record as a failure.

    Scoped channel re-detection (P3)
    --------------------------------
    When ``replace`` is True, a scoped ``DELETE`` runs FIRST, inside the same
    transaction as the inserts, so this channel's stale rows for the run scope
    are cleared before the fresh set is written. This is required because a clean
    re-run (with more artefact epochs excluded) generally yields *fewer* events
    than the original: a blind ``INSERT OR REPLACE`` would leave the surplus
    original rows behind. The delete is scoped to
    ``(event_type, channel, freq_lower, freq_upper, method IN replace_methods)``
    and is deliberately NOT scoped by stage -- a re-run may re-resolve an event's
    epoch stage, so a stage-scoped delete could orphan a row that moved stages.
    ``freq_lower``/``freq_upper`` are matched with ``IS`` (NULL-safe) so a NULL
    band still deletes. Only channels the caller flags are ever touched; every
    other channel's rows are untouched. Because delete + insert share one
    ``BEGIN``/``commit``, a concurrent reader never sees the channel with zero
    rows.

    Parameters
    ----------
    conn : sqlite3.Connection
        Open write connection (schema already ensured).
    run_id : str
        Detection run id linking these rows to ``detection_runs``.
    event_type, channel, method : str
        Run scope identity. ``method`` is the run's (possibly joined) method-set
        used for ``processing_status``; it is the fallback for an event's
        ``method`` column only when the event dict omits its own.
    freq_lower, freq_upper : float
        Band bounds.
    stage_key : str
        Joined stage set of the run (used for ``processing_status``).
    events : list of dict
        Normalized event dicts with keys ``uuid``, ``start_time``, ``end_time``,
        ``duration``, ``stage`` (the run's canonical joint stage token, the
        same value hashed into the event's uuid5 -- see
        :func:`join_stage_token`), the optional ``epoch_stage`` (the event's
        own scored epoch stage, stored in the additive ``epoch_stage`` column
        when the database has it), ``method`` (the per-event detecting method,
        stored in the ``method`` column so it agrees with the event's uuid5 and
        the events UNIQUE constraint), plus ``det_trough`` / ``det_peak`` /
        ``det_ptp`` / ``det_trough_time`` / ``det_peak_time``.
    batched : list of dict
        Output of :func:`compute_batched_params`, aligned to ``events``.
    recording_start_time : datetime.datetime or None
        For ``start_time_hms`` formatting.
    n_fft_sec : float or None
        Stored in the ``n_fft_sec`` column for provenance.
    logger : logging.Logger or None
        Optional logger.
    replace : bool, optional
        When True, delete this channel's existing rows for the run scope before
        inserting (scoped channel re-detection). Default False, which is the P2
        append/upsert behaviour (no delete). See the class-level note above.
    replace_methods : sequence of str or None, optional
        The constituent per-event methods to delete when ``replace`` is True.
        Pass the run's method *list* (e.g. ``['Wamsley2012']`` or
        ``['AASM/Massimini2004']``), NOT the ``'_'``-joined ``method`` string,
        because events store their per-event method and a joined string would
        never match them (leaving stale rows). Defaults to ``[method]`` when
        ``None``. Ignored unless ``replace`` is True.
    thresholds : list of dict or None, optional
        The run's resolved detector thresholds for this channel, written to
        ``detection_thresholds`` inside the same transaction as the events
        (so a channel never has events without its thresholds or the
        reverse). Each dict holds the keyword arguments of
        :func:`store_detection_thresholds` other than ``conn`` and
        ``run_id``: ``channel`` (this channel, or ``'*'`` for a run-wide
        criterion), ``method``, ``values``, ``units`` and optionally
        ``segment_idx``, ``seg_start``, ``seg_end``. ``None`` or empty writes
        nothing (CIRUS, or a caller that has none).
    carry_reviews : bool, optional
        When ``replace`` is True and the write committed, re-attach this
        channel's orphaned review decisions of ``event_type`` to the same
        detections in the new rows (:func:`carry_over_reviews`), in a second
        transaction. Default True; False leaves them orphaned for a later
        :func:`rematch_orphaned_reviews`. Ignored unless ``replace`` is True.
        A failure there is logged, never raised.
    review_counts : dict or None, optional
        When given, the carry-over counts of this channel are added to it:
        keys ``'carried'``, ``'unmatched'``, ``'near_miss'`` (see
        :func:`carry_over_reviews`), and the channel is appended to
        ``'failed_channels'`` when the carry-over failed. Default ``None``.

    Returns
    -------
    int
        Number of event rows written.
    """
    now = datetime.datetime.now().isoformat()
    # Same helper the detectors use for the JSON filename token, so this is
    # the last place the two spellings could drift apart.
    freq_band = fmt_freq_token(freq_lower, freq_upper)
    # epoch_stage is presence-gated rather than assumed: it is additive and a
    # database whose schema was never ensured (a direct call on a legacy file)
    # must still take the write, minus the column it does not have.
    insert_columns = list(EVENT_INSERT_COLUMNS)
    present_columns = _table_columns(conn, 'events')
    has_epoch_stage = _EPOCH_STAGE_COLUMN[0] in present_columns
    if has_epoch_stage:
        insert_columns.append(_EPOCH_STAGE_COLUMN[0])
    has_so_overlap = _SO_OVERLAP_COLUMN[0] in present_columns
    if has_so_overlap:
        insert_columns.append(_SO_OVERLAP_COLUMN[0])
    elif any(ev.get('so_overlap') is not None for ev in events):
        # A DeltaZC flag must never be dropped silently: density would then
        # count the flagged waves.
        raise ValueError(
            "events table has no so_overlap column but this channel carries "
            "DeltaZC slow-oscillation flags; open the database through "
            "ensure_direct_write_schema first.")
    # The 4.6 detector values, gated the same way and for the same reason.
    det_value_columns = [col for col, _ in _DET_VALUE_COLUMNS
                         if col in present_columns]
    insert_columns.extend(det_value_columns)
    # The 4.6 per-event review figures, gated the same way. An event without
    # figures (figures disabled, or the figures pass failed) writes NULLs.
    figure_columns = [col for col, _ in _EVENT_FIGURE_COLUMNS
                      if col in present_columns]
    insert_columns.extend(figure_columns)
    placeholders = ', '.join(['?'] * len(insert_columns))
    sql = (f"INSERT OR REPLACE INTO events ({', '.join(insert_columns)}) "
           f"VALUES ({placeholders})")

    conn.execute('BEGIN')
    try:
        if replace:
            # Scoped DELETE-then-INSERT for channel re-detection. Delete by the
            # constituent per-event methods so a multi-method run clears every
            # method's rows (the joined method_str never matches a stored
            # per-event method). NOT stage-scoped; freq matched NULL-safe.
            # Every spelling, not just the one this run writes: a <= 4.0.2
            # database stores 'AASM_Massimini2004' where this release stores
            # 'AASM/Massimini2004', and a replace that missed the old spelling
            # would leave the stale rows in place -- turning the "use
            # replace_channels" advice from assert_stage_format_compatible
            # into the very duplication it refuses.
            del_methods = []
            for m in (replace_methods or [method]):
                for spelling in method_spellings(m):
                    if spelling not in del_methods:
                        del_methods.append(spelling)
            m_placeholders = ', '.join(['?'] * len(del_methods))
            del_sql = (
                f"DELETE FROM events WHERE event_type = ? AND channel = ? "
                f"AND freq_lower IS ? AND freq_upper IS ? "
                f"AND method IN ({m_placeholders})")
            cur = conn.execute(
                del_sql,
                [event_type, channel, freq_lower, freq_upper] + del_methods)
            if logger is not None:
                logger.info(
                    f"Scoped replace: deleted {cur.rowcount} existing "
                    f"{event_type} rows for channel {channel} "
                    f"(methods={del_methods}, band={freq_lower}-{freq_upper}Hz) "
                    f"before re-insert")

        for i, ev in enumerate(events):
            b = batched[i] if i < len(batched) else {}
            # Store the PER-EVENT detecting method (the same value hashed into
            # the event's uuid5), NOT the run's joined method-set. Otherwise two
            # methods detecting an event at the same start_time/stage in a
            # channel get distinct uuid5s but share method_str, colliding on the
            # events UNIQUE constraint and silently dropping one row.
            ev_method = ev.get('method', method)
            row = (
                ev['uuid'], event_type, channel,
                ev['start_time'], ev['end_time'], ev['duration'],
                sec_to_hms(ev['start_time'], recording_start_time),
                ev['stage'], None, ev_method,
                freq_band, freq_lower, freq_upper,
                b.get('min_amp'), b.get('max_amp'), b.get('peak2peak_amp'),
                b.get('rms'), b.get('power'), b.get('peak_power_freq'),
                b.get('energy'), b.get('peak_energy_freq'),
                ev.get('det_trough'), ev.get('det_peak'), ev.get('det_ptp'),
                ev.get('det_trough_time'), ev.get('det_peak_time'),
                now, n_fft_sec, run_id,
            )
            if has_epoch_stage:
                # The event's OWN scored epoch stage, kept beside the run's
                # joint token in `stage`. None when no scored epoch contains
                # the event (the detectors count and report those).
                row = row + (ev.get('epoch_stage'),)
            if has_so_overlap:
                flag = ev.get('so_overlap')
                row = row + (None if flag is None else int(flag),)
            row = row + tuple(ev.get(col) for col in det_value_columns)
            row = row + tuple(ev.get(col) for col in figure_columns)
            conn.execute(sql, row)

        if thresholds:
            # Created on demand so a database whose schema was never ensured
            # still takes the write (CREATE TABLE IF NOT EXISTS is a no-op on
            # a current one and runs inside this transaction).
            ensure_detection_thresholds_schema(conn)
            for spec in thresholds:
                store_detection_thresholds(conn, run_id, **spec)

        upsert_processing_status(
            conn, event_type, channel, method, freq_lower, freq_upper,
            stage_key, success=True,
            error_message=None if events else 'No events detected')
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    if replace and carry_reviews:
        # After the commit, never inside it: a failure here must not undo
        # the channel's events (carry_over_reviews rolls back only its own
        # updates and does not raise).
        counts = carry_over_reviews(conn, event_type, [channel],
                                    logger=logger)
        if review_counts is not None:
            if counts is None:
                review_counts.setdefault('failed_channels', []).append(
                    str(channel))
            else:
                for key, val in counts.items():
                    review_counts[key] = review_counts.get(key, 0) + val
    return len(events)


def record_channel_failure(conn, event_type, channel, method, freq_lower,
                           freq_upper, stage_key, error):
    """Roll back and record a failed channel in ``processing_status``.

    Called from a processor's per-channel ``except`` block when ``write_db`` is
    on, in place of writing an error-sentinel JSON.

    Parameters
    ----------
    conn : sqlite3.Connection
        Open write connection.
    event_type, channel, method : str
        Scope identity.
    freq_lower, freq_upper : float
        Band bounds.
    stage_key : str
        Joined stage set of the run.
    error : str
        Failure detail.
    """
    try:
        conn.rollback()
    except Exception:
        pass
    try:
        upsert_processing_status(
            conn, event_type, channel, method, freq_lower, freq_upper,
            stage_key, success=False, error_message=str(error))
        conn.commit()
    except Exception:
        pass


# ---------------------------------------------------------------------------
# Detection thresholds (4.6)
# ---------------------------------------------------------------------------

#: Column order of ``detection_thresholds`` as returned by
#: :func:`read_detection_thresholds`.
THRESHOLD_COLUMNS = ('run_id', 'channel', 'method', 'segment_idx', 'name',
                     'value', 'units', 'seg_start', 'seg_end')

#: ``channel`` value of a run-wide criterion (the Massimini family's absolute
#: µV/s criteria, the Ngo2015/Staresina2015 factors), stored once per run
#: rather than once per channel.
RUN_WIDE_CHANNEL = '*'


def ensure_detection_thresholds_schema(conn):
    """Create the ``detection_thresholds`` table if it is missing.

    One row per resolved threshold of one detection call. Spindle thresholds
    are per channel AND per segment: Wonambi resolves them from the data it is
    handed, and with ``cat`` other than ``(1, 1, 1, 0)`` every contiguous bout
    is its own segment with its own threshold, so ``segment_idx`` is in the
    key and ``seg_start`` / ``seg_end`` (first and last sample time of that
    segment, seconds from recording start) let an event find its own
    segment's row. Run-wide criteria use ``channel = '*'`` and
    ``segment_idx = 0`` with NULL segment bounds.

    Idempotent; touches no other table.

    Parameters
    ----------
    conn : sqlite3.Connection
        Open write connection.
    """
    conn.execute('''
    CREATE TABLE IF NOT EXISTS detection_thresholds (
        run_id TEXT NOT NULL,      -- detection_runs.run_id
        channel TEXT NOT NULL,     -- channel, or '*' for a run-wide criterion
        method TEXT NOT NULL,      -- per-event method, as in events.method
        segment_idx INTEGER NOT NULL DEFAULT 0,
        name TEXT NOT NULL,        -- e.g. det_value_lo, abs_pow_thresh, min_ptp
        value REAL,
        units TEXT,                -- extensions.THRESHOLD_UNITS[method]
        seg_start REAL,            -- first sample time of the segment (s)
        seg_end REAL,              -- last sample time of the segment (s)
        PRIMARY KEY (run_id, channel, method, segment_idx, name)
    )''')


def store_detection_thresholds(conn, run_id, channel, method, values, units,
                               segment_idx=0, seg_start=None, seg_end=None):
    """Store one detection call's resolved thresholds.

    Does NOT commit: :func:`write_channel_events` calls it inside the
    per-channel transaction. A standalone caller commits itself. Rows are
    ``INSERT OR REPLACE`` d on the primary key, so writing the same run-wide
    criteria once per channel is idempotent.

    Parameters
    ----------
    conn : sqlite3.Connection
        Open write connection; the table must exist
        (:func:`ensure_detection_thresholds_schema`).
    run_id : str
        The run the thresholds belong to.
    channel : str
        Channel name, or ``'*'`` (:data:`RUN_WIDE_CHANNEL`) for a run-wide
        criterion.
    method : str
        Per-event detection method, the same string stored in
        ``events.method``.
    values : dict
        ``{name: value}``. ``None`` and non-finite values are skipped (for
        example Moelle2011's NaN ``sel_value``), so a stored row is always a
        real number.
    units : dict or str or None
        ``{name: units}``, one string applied to every name, or ``None``.
    segment_idx : int, optional
        Index of the detection segment within the channel. Default ``0``.
    seg_start, seg_end : float or None, optional
        First and last sample time of that segment, seconds from recording
        start.

    Returns
    -------
    int
        Number of rows written.
    """
    rows = []
    for name, value in (values or {}).items():
        try:
            v = float(value)
        except (TypeError, ValueError):
            continue
        if not np.isfinite(v):
            continue
        u = units.get(name) if isinstance(units, dict) else units
        rows.append((str(run_id), str(channel), str(method), int(segment_idx),
                     str(name), v, u,
                     None if seg_start is None else float(seg_start),
                     None if seg_end is None else float(seg_end)))
    conn.executemany(
        f"INSERT OR REPLACE INTO detection_thresholds "
        f"({', '.join(THRESHOLD_COLUMNS)}) "
        f"VALUES ({', '.join(['?'] * len(THRESHOLD_COLUMNS))})", rows)
    return len(rows)


def detection_threshold_spec(detector, result, channel, segment_idx=0,
                             data=None):
    """Build one ``thresholds=`` entry for :func:`write_channel_events`.

    Parameters
    ----------
    detector : ImprovedDetectSpindle or ImprovedDetectSlowWave
        The detector that produced ``result``.
    result : object
        What the detector returned (``Spindles`` or ``SlowWaves``).
    channel : str
        The channel detected on. Replaced by ``'*'`` for run-wide criteria.
    segment_idx : int, optional
        Segment index within the channel. Default ``0``.
    data : wonambi.datatype.ChanTime or None, optional
        The segment's data, for ``seg_start`` / ``seg_end``. Ignored for
        run-wide criteria.

    Returns
    -------
    dict or None
        Keyword arguments for :func:`store_detection_thresholds` (without
        ``conn`` / ``run_id``), or ``None`` when the detector resolved no
        thresholds (CIRUS).
    """
    from .extensions import detection_threshold_values

    values, units, run_wide = detection_threshold_values(detector, result)
    if not values:
        return None
    if run_wide:
        return {'channel': RUN_WIDE_CHANNEL, 'method': detector.method,
                'values': values, 'units': units, 'segment_idx': 0}
    seg_start = seg_end = None
    if data is not None:
        try:
            times = [np.asarray(t) for t in data.axis['time'] if len(t)]
            if times:
                seg_start = float(min(t[0] for t in times))
                seg_end = float(max(t[-1] for t in times))
        except (AttributeError, KeyError, TypeError, IndexError):
            seg_start = seg_end = None
    return {'channel': str(channel), 'method': detector.method,
            'values': values, 'units': units, 'segment_idx': int(segment_idx),
            'seg_start': seg_start, 'seg_end': seg_end}


def read_detection_thresholds(db_or_conn, run_id, channel=None, method=None,
                              at_time=None):
    """Read one run's stored detector thresholds.

    Parameters
    ----------
    db_or_conn : str or sqlite3.Connection
        Database path or an open connection (not closed).
    run_id : str
        The run to read. Thresholds must be looked up by an event's OWN
        ``events.run_id``: two runs on one scope have different thresholds.
    channel : str or None, optional
        When given, rows for this channel AND the run-wide ``'*'`` rows.
    method : str or None, optional
        When given, rows for this method under any of its spellings
        (:func:`method_spellings`).
    at_time : float or None, optional
        An event time in seconds. When given, per-segment rows are kept only
        if ``seg_start <= at_time <= seg_end`` (rows without bounds, and
        run-wide rows, are always kept), which selects the segment the event
        was detected in.

    Returns
    -------
    pandas.DataFrame
        Columns :data:`THRESHOLD_COLUMNS`, ordered by ``method, channel,
        segment_idx, name``. Empty, with those columns, for a run detected
        before 4.6, a CIRUS run, or a database without the table.
    """
    import pandas as pd

    columns = list(THRESHOLD_COLUMNS)
    own = not isinstance(db_or_conn, sqlite3.Connection)
    if own:
        if not db_or_conn or not os.path.exists(db_or_conn):
            raise FileNotFoundError(f"No database at {db_or_conn!r}")
        # Plain connect, as the other readers here; nothing below writes.
        conn = sqlite3.connect(db_or_conn, timeout=60.0)
    else:
        conn = db_or_conn
    try:
        if not _table_columns(conn, 'detection_thresholds'):
            return pd.DataFrame(columns=columns)
        where, params = ['run_id = ?'], [str(run_id)]
        if channel is not None:
            where.append('channel IN (?, ?)')
            params.extend([str(channel), RUN_WIDE_CHANNEL])
        if method is not None:
            spellings = method_spellings(method)
            where.append(f"method IN ({', '.join(['?'] * len(spellings))})")
            params.extend(spellings)
        if at_time is not None:
            where.append('(channel = ? OR seg_start IS NULL OR seg_end IS NULL '
                         'OR (seg_start <= ? AND ? <= seg_end))')
            params.extend([RUN_WIDE_CHANNEL, float(at_time), float(at_time)])
        sql = (f"SELECT {', '.join(columns)} FROM detection_thresholds "
               f"WHERE {' AND '.join(where)} "
               f"ORDER BY method, channel, segment_idx, name")
        return pd.read_sql_query(sql, conn, params=params)
    finally:
        if own:
            conn.close()


#: Columns of :func:`event_population_summary`, in order. The first 18 are
#: the 4.6 pre-release set and keep their order; later columns are appended.
POPULATION_SUMMARY_COLUMNS = (
    'channel', 'stage', 'n', 'n_near_splice',
    'n_freq', 'share_off_band', 'n_prom', 'share_low_prom',
    'n_bound', 'share_at_floor',
    'n_amp', 'amp_ratio_median', 'amp_ratio_q25', 'amp_ratio_q75',
    'n_thresh', 'thresh_ratio_median', 'thresh_ratio_q25', 'thresh_ratio_q75',
    'share_at_ceiling',
    'n_off_band', 'off_band_below_share', 'off_band_above_share',
    'off_band_mode_lo', 'off_band_mode_hi', 'off_band_mode_share',
)

#: Fewest off-band events for which the modal 1 Hz bin is reported.
OFF_BAND_MODE_MIN_N = 5


def event_population_summary(db_or_conn, run_id, event_type, pooled=False,
                             stages=None):
    """Per-channel x stage population of the per-event review figures.

    The Channels (QC) tab's diagnostic: how many of a channel's events are
    off-band (and where their peaks lie), low-prominence or at a duration
    bound, and how far they stand above background and above the detector
    threshold. Scoped to ONE run (two runs on one scope have different
    thresholds and figures) and grouped by the event's own scored epoch stage
    (``events.epoch_stage``; NULL is reported as ``'unscored'``), not by the
    run's joint stage token.

    Every share is over the events for which that figure was computed, and
    its denominator is an ``n_*`` column: ``n_freq`` for ``share_off_band``
    (``in_band`` not NULL; for spindles a peak was found and the event is not
    near a splice, for slow waves a half-wave was measured), ``n_prom`` for
    ``share_low_prom``, ``n_bound`` for ``share_at_floor`` (``near_bound =
    -1``) and ``share_at_ceiling`` (``near_bound = +1``), and ``n_off_band``
    (events with ``in_band = 0``) for ``off_band_below_share`` /
    ``off_band_above_share`` (peak frequency below the event's
    ``freq_lower`` / above its ``freq_upper``) and ``off_band_mode_share``.
    The peak frequency is ``peak_freq_ap`` for spindles and ``wave_freq`` for
    slow waves / K-complexes. ``off_band_mode_lo`` / ``off_band_mode_hi`` is
    the integer-aligned 1 Hz bin ``[k, k + 1)`` holding the most off-band
    peaks (lowest bin on a tie), NULL when ``n_off_band`` is under
    :data:`OFF_BAND_MODE_MIN_N`. ``amp_ratio`` and ``thresh_ratio`` are
    skewed, so they are summarised by median and interquartile range over
    ``n_amp`` / ``n_thresh`` events. Lead with ``share_off_band``:
    ``share_low_prom`` mostly tracks a channel's signal-to-noise (Method
    Spec M2).

    Parameters
    ----------
    db_or_conn : str or sqlite3.Connection
        Database path or an open connection (not closed).
    run_id : str
        The run to summarise.
    event_type : str
        ``'spindle'``, ``'slow_wave'`` or ``'k_complex'``.
    pooled : bool, optional
        One row per channel over all its stages (``stage = 'all'``), every
        share, median and quartile recomputed on the pooled events. Default
        False (one row per channel x stage).
    stages : sequence of str or None, optional
        Keep only events whose own epoch stage is one of these (``'unscored'``
        selects NULL ``epoch_stage``) before aggregating; with ``pooled=True``
        this pools only those stages (e.g. the run's ``['NREM2', 'NREM3']``,
        leaving out unscored and out-of-run-stage events). ``None`` (default)
        keeps every event; an empty sequence returns an empty frame.

    Returns
    -------
    pandas.DataFrame
        Columns :data:`POPULATION_SUMMARY_COLUMNS`, ordered by channel and
        stage. Empty (with those columns) for a run without events or a
        database without the figure columns.
    """
    import pandas as pd

    columns = list(POPULATION_SUMMARY_COLUMNS)
    own = not isinstance(db_or_conn, sqlite3.Connection)
    if own:
        if not db_or_conn or not os.path.exists(db_or_conn):
            raise FileNotFoundError(f"No database at {db_or_conn!r}")
        conn = sqlite3.connect(db_or_conn, timeout=60.0)
    else:
        conn = db_or_conn
    try:
        present = _table_columns(conn, 'events')
        needed = ({c for c, _ in _EVENT_FIGURE_COLUMNS}
                  | {'epoch_stage', 'run_id', 'freq_lower', 'freq_upper'})
        if not present or not needed <= set(present):
            return pd.DataFrame(columns=columns)
        ev = pd.read_sql_query(
            "SELECT channel, COALESCE(epoch_stage, 'unscored') AS stage, "
            "near_splice, in_band, low_prominence, near_bound, amp_ratio, "
            "thresh_ratio, COALESCE(peak_freq_ap, wave_freq) AS peak, "
            "freq_lower, freq_upper FROM events "
            "WHERE run_id = ? AND event_type = ?",
            conn, params=[str(run_id), str(event_type)])
        if stages is not None:
            ev = ev[ev['stage'].isin([str(st) for st in stages])].copy()
        if ev.empty:
            return pd.DataFrame(columns=columns)
        if pooled:
            ev['stage'] = 'all'
        num = ['near_splice', 'in_band', 'low_prominence', 'near_bound',
               'amp_ratio', 'thresh_ratio', 'peak', 'freq_lower', 'freq_upper']
        ev[num] = ev[num].apply(pd.to_numeric, errors='coerce')
        nb = ev['near_bound']
        ev['_splice'] = (ev['near_splice'] == 1).astype(int)
        ev['_off'] = 1.0 - ev['in_band']
        ev['_floor'] = (nb == -1).astype(float).where(nb.notna())
        ev['_ceil'] = (nb == 1).astype(float).where(nb.notna())
        off = ev['in_band'] == 0
        ev['_ob'] = off.astype(int)
        ev['_below'] = (off & (ev['peak'] < ev['freq_lower'])).astype(int)
        ev['_above'] = (off & (ev['peak'] > ev['freq_upper'])).astype(int)

        keys = ['channel', 'stage']
        g = ev.groupby(keys)
        out = pd.DataFrame({
            'n': g.size(),
            'n_near_splice': g['_splice'].sum(),
            'n_freq': g['in_band'].count(),
            'share_off_band': g['_off'].mean(),
            'n_prom': g['low_prominence'].count(),
            'share_low_prom': g['low_prominence'].mean(),
            'n_bound': g['near_bound'].count(),
            'share_at_floor': g['_floor'].mean(),
            'n_amp': g['amp_ratio'].count(),
            'n_thresh': g['thresh_ratio'].count(),
            'share_at_ceiling': g['_ceil'].mean(),
            'n_off_band': g['_ob'].sum(),
        })
        for col in ('amp_ratio', 'thresh_ratio'):
            for name, q in (('median', 0.5), ('q25', 0.25), ('q75', 0.75)):
                out[f'{col}_{name}'] = g[col].quantile(q)
        n_ob = out['n_off_band'].where(out['n_off_band'] > 0)
        out['off_band_below_share'] = g['_below'].sum() / n_ob
        out['off_band_above_share'] = g['_above'].sum() / n_ob

        out['off_band_mode_lo'] = np.nan
        out['off_band_mode_hi'] = np.nan
        out['off_band_mode_share'] = np.nan
        peaks = ev.loc[off & ev['peak'].notna(), keys + ['peak']].copy()
        if not peaks.empty:
            peaks['bin'] = np.floor(peaks['peak']).astype(int)
            counts = (peaks.groupby(keys + ['bin']).size()
                      .rename('k').reset_index()
                      .sort_values(keys + ['k', 'bin'],
                                   ascending=[True, True, False, True])
                      .drop_duplicates(keys).set_index(keys))
            idx = counts.index.intersection(out.index)
            ok = out.loc[idx, 'n_off_band'] >= OFF_BAND_MODE_MIN_N
            idx = idx[ok.to_numpy()]
            out.loc[idx, 'off_band_mode_lo'] = counts.loc[idx, 'bin'].astype(float)
            out.loc[idx, 'off_band_mode_hi'] = counts.loc[idx, 'bin'] + 1.0
            out.loc[idx, 'off_band_mode_share'] = (
                counts.loc[idx, 'k'] / out.loc[idx, 'n_off_band'])
        out = out.reset_index()
        return (out[columns].sort_values(keys).reset_index(drop=True))
    finally:
        if own:
            conn.close()


# ---------------------------------------------------------------------------
# DB -> CSV export (P2, stage 2)
# ---------------------------------------------------------------------------

# CSV filename prefix per event type. These MATCH the prefixes the example
# driver scripts pass to ``export_*_parameters_to_csv`` / ``import_parameters_
# csv_to_database`` so a DB-exported CSV re-imports through the *existing*
# importer without a naming mismatch. The importer parses ``method`` from
# ``filename.split('_')[2]``, so the prefix must occupy exactly ``parts[0:2]``.
_CSV_PREFIX = {
    'spindle': 'spindle_parameters',
    'slow_wave': 'sw_parameters',
    'k_complex': 'kc_parameters',
}

# Single source of truth for the DB -> CSV column layout. Header order, the
# SELECT column list and per-row emission are ALL driven from this one list so
# they can never drift out of alignment. Each entry is
# ``(csv_header, source)`` where ``source`` is one of:
#
# * ``('seq',)``                 -- synthesised 1-based segment index.
# * ``('const', value)``         -- a literal constant (e.g. Stitches = 0).
# * ``('db', db_column, gated)`` -- value from the ``events`` row; ``gated``
#   columns are only selected when present in the table (older DBs may predate
#   ``det_*``) and export '' when absent. NULL always exports '' (blank cell ->
#   pandas NaN -> importer NULL).
#
# The first block (through 'UUID') reproduces the legacy JSON->CSV header
# byte-for-byte EXCEPT for the added 'Method' column, which carries the truthful
# ``events.method`` (incl. slash-methods) so a re-import never has to fall back
# to the lossy ``filename.split('_')[2]`` parse. The importer reads 'Method' by
# name; legacy JSON-exported CSVs (which lack it) are unaffected. The trailing
# ``det_*`` columns are additive detector-own morphology, ignored by the
# importer.
_EXPORT_COLUMNS = [
    ('Segment index', ('seq',)),
    ('Start time', ('db', 'start_time', False)),
    ('Start time (HH:MM:SS)', ('db', 'start_time_hms', False)),
    ('End time', ('db', 'end_time', False)),
    ('Stitches', ('const', 0)),
    ('Stage', ('db', 'stage', False)),
    ('Cycle', ('db', 'cycle', False)),
    ('Event type', ('db', 'event_type', False)),
    ('Method', ('db', 'method', False)),
    ('Channel', ('db', 'channel', False)),
    ('Duration (s)', ('db', 'duration', False)),
    ('Min. amplitude (uV)', ('db', 'min_amp', False)),
    ('Max. amplitude (uV)', ('db', 'max_amp', False)),
    ('Peak-to-peak amplitude (uV)', ('db', 'peak2peak_amp', False)),
    ('RMS (uV)', ('db', 'rms', False)),
    ('Power (uV^2)', ('db', 'power', False)),
    ('Peak power frequency (Hz)', ('db', 'peak_power_freq', False)),
    ('Energy (uV^2s)', ('db', 'energy', False)),
    ('Peak energy frequency (Hz)', ('db', 'peak_energy_freq', False)),
    ('UUID', ('db', 'uuid', False)),
    ('det_trough (uV)', ('db', 'det_trough', True)),
    ('det_peak (uV)', ('db', 'det_peak', True)),
    ('det_ptp (uV)', ('db', 'det_ptp', True)),
    ('det_trough_time (s)', ('db', 'det_trough_time', True)),
    ('det_peak_time (s)', ('db', 'det_peak_time', True)),
    # 4.6 detector values. peak_val_det / rms_det are in the units of the
    # method's detection signal (extensions.THRESHOLD_UNITS), hence no unit in
    # the header; power_orig is Wonambi's in-band power of the first
    # difference. All ignored by the importer.
    ('peak_freq (Hz)', ('db', 'peak_freq', True)),
    ('peak_val_det', ('db', 'peak_val_det', True)),
    ('rms_det', ('db', 'rms_det', True)),
    ('rms_orig (uV)', ('db', 'rms_orig', True)),
    ('power_orig', ('db', 'power_orig', True)),
    ('det_zero_time (s)', ('db', 'det_zero_time', True)),
    # 4.6 per-event review figures (event_metrics). Booleans 0/1; near_bound
    # -1/0/+1. All ignored by the importer.
    ('halfwaves_above_bg', ('db', 'halfwaves_above_bg', True)),
    ('cycles_nominal', ('db', 'cycles_nominal', True)),
    ('peak_freq_ap (Hz)', ('db', 'peak_freq_ap', True)),
    ('prominence_db (dB)', ('db', 'prominence_db', True)),
    ('in_band', ('db', 'in_band', True)),
    ('low_prominence', ('db', 'low_prominence', True)),
    ('bg_rms (uV)', ('db', 'bg_rms', True)),
    ('bg_n_windows', ('db', 'bg_n_windows', True)),
    ('bg_stage_mixed', ('db', 'bg_stage_mixed', True)),
    ('amp_ratio', ('db', 'amp_ratio', True)),
    ('thresh_ratio', ('db', 'thresh_ratio', True)),
    ('near_bound', ('db', 'near_bound', True)),
    ('near_splice', ('db', 'near_splice', True)),
    ('wave_freq (Hz)', ('db', 'wave_freq', True)),
]

# Canonical sleep-stage vocabulary, matching the rest of the codebase
# (eventprocessor / swprocessor density counts). Longest-first so a greedy split
# of a joined scope token is unambiguous (all NREM* start with 'N', 'REM' with
# 'R', 'Wake' with 'W' -- no stage is a prefix of another under this order).
_STAGE_VOCAB = ['NREM1', 'NREM2', 'NREM3', 'Wake', 'REM']

#: Canonical ORDER of the stage vocabulary, used by :func:`join_stage_token`.
#: Distinct from :data:`_STAGE_VOCAB`, whose order exists only to make the
#: greedy decomposition in :func:`split_stage_token` unambiguous. This one is
#: the order a joined token is written in, sleep-depth then REM then Wake, so
#: that one stage SET has exactly one spelling.
_STAGE_CANONICAL_ORDER = ['NREM1', 'NREM2', 'NREM3', 'REM', 'Wake']


def split_stage_token(stage):
    """Normalise a stage scope argument into a list of constituent stages.

    Accepts the three forms the pipeline uses for a run's stage set:

    * a list/tuple (returned as a list of strings),
    * a single stage string (e.g. ``'NREM2'``),
    * a joined scope token (e.g. ``'NREM2NREM3'``, the ``''.join(stages)`` form
      used in filenames and ``processing_status``), which is greedily split
      against :data:`_STAGE_VOCAB`.

    Parameters
    ----------
    stage : list or tuple or str or None
        Stage set in any of the accepted forms. ``None`` returns ``None``.

    Returns
    -------
    list of str or None
        Constituent stage labels, or ``None`` when ``stage`` is ``None``.

    Raises
    ------
    ValueError
        When a string cannot be fully decomposed into known stages (so a
        malformed token fails loudly rather than silently matching nothing).
    """
    if stage is None:
        return None
    if isinstance(stage, (list, tuple)):
        return [str(s) for s in stage]
    s = str(stage)
    if s in _STAGE_VOCAB:
        return [s]
    # Greedy longest-first decomposition of a joined token.
    remaining = s
    out = []
    while remaining:
        for tok in _STAGE_VOCAB:
            if remaining.startswith(tok):
                out.append(tok)
                remaining = remaining[len(tok):]
                break
        else:
            raise ValueError(
                f"Cannot split stage token {s!r} into known stages "
                f"{_STAGE_VOCAB}; pass an explicit list of stages instead.")
    return out


def stage_components(stage):
    """Split a stage token, treating an unrecognised token as one component.

    The forgiving counterpart of :func:`split_stage_token`, for the read side.
    A reader that raises on an unfamiliar label (``'Undefined'``,
    ``'Movement'``, or anything a future scoring vocabulary adds) turns a
    curiosity in one row into a failed query over the whole table, so an
    unsplittable token is returned whole and compared as an opaque unit.

    Parameters
    ----------
    stage : list or tuple or str or None
        Stage set in any of the forms :func:`split_stage_token` accepts.

    Returns
    -------
    list of str
        Constituent stage labels. ``[]`` for ``None``; ``[stage]`` when the
        string cannot be decomposed into the known vocabulary.

    Examples
    --------
    >>> stage_components('NREM2NREM3')
    ['NREM2', 'NREM3']
    >>> stage_components('Undefined')
    ['Undefined']
    """
    if stage is None:
        return []
    try:
        return list(split_stage_token(stage) or [])
    except ValueError:
        return [str(stage)]


def join_stage_token(stages):
    """Join a stage set into its single canonical token.

    The one spelling of a run's stage scope, used for ``events.stage``, the
    :func:`event_uuid5` stage argument, ``processing_status.stage`` and the
    filename token. Replaces every raw ``''.join(stage)`` in the codebase.

    **Order is load-bearing.** A caller passing ``['NREM3', 'NREM2']`` under a
    raw join writes ``'NREM3NREM2'``, which never equality-matches the
    ``'NREM2NREM3'`` a differently-ordered caller wrote -- the same scope is
    then two tokens, the table fragments, and every reader that filters on one
    silently misses the other. Sorting into a fixed order removes that failure
    mode entirely: one stage SET has exactly one token.

    Round-trips with :func:`split_stage_token`:
    ``split_stage_token(join_stage_token(s))`` is ``s`` deduplicated and
    reordered.

    Parameters
    ----------
    stages : list or tuple or set or str or None
        Stage set in any form the pipeline uses: a list/tuple/set of labels, a
        single label, or an already-joined token (which is re-split and
        re-joined, so passing one through is idempotent).

    Returns
    -------
    str
        The canonical joined token, e.g. ``'NREM2NREM3'``. ``''`` for ``None``
        or an empty set -- callers that need a scope label for an all-stage run
        supply their own (``'all'``).

    Notes
    -----
    Labels outside the known vocabulary (``'Undefined'``, ``'Movement'``, ...)
    are not an error: they are kept and appended after the known stages in
    alphabetical order, so the token stays deterministic and order-insensitive.
    Such a token is not splittable by :func:`split_stage_token`, exactly as
    before this function existed.

    Examples
    --------
    >>> join_stage_token(['NREM3', 'NREM2'])
    'NREM2NREM3'
    >>> join_stage_token(['NREM2', 'NREM3']) == join_stage_token(['NREM3', 'NREM2'])
    True
    >>> join_stage_token('NREM2NREM3')
    'NREM2NREM3'
    >>> join_stage_token(None)
    ''
    """
    if stages is None:
        return ''
    if isinstance(stages, (list, tuple, set, frozenset)):
        parts = []
        for s in stages:
            parts.extend(stage_components(s))
    else:
        parts = stage_components(stages)

    seen = set()
    unique = []
    for p in (str(x) for x in parts):
        if p and p not in seen:
            seen.add(p)
            unique.append(p)

    known = [s for s in _STAGE_CANONICAL_ORDER if s in seen]
    unknown = sorted(p for p in unique if p not in _STAGE_CANONICAL_ORDER)
    return "".join(known + unknown)


def stage_tokens_covering(tokens, requested):
    """Select the stored stage tokens that fall inside a requested stage set.

    The single read-side primitive of the joint-token scheme, and what keeps
    every reader working against **both** database shapes at once:

    * a database written per-epoch (before 4.3) stores one-component tokens
      (``'NREM2'``, ``'NREM3'``), and a request for ``['NREM2', 'NREM3']``
      covers both;
    * a database written jointly stores ``'NREM2NREM3'``, and the same request
      covers that one token.

    A request for ``['NREM2']`` alone covers the first database's ``'NREM2'``
    rows but **not** the second's ``'NREM2NREM3'`` rows -- correctly, because a
    joint row cannot be attributed to one of its components. That is a missing
    answer, not a wrong one, and callers should report it as such rather than
    dividing a joint count by an N2-only denominator.

    Parameters
    ----------
    tokens : iterable of str or None
        Stage tokens present in the data (typically
        ``SELECT DISTINCT stage FROM events``). ``None`` entries are dropped;
        the caller handles NULL-stage rows separately.
    requested : list or tuple or str or None
        The stage set asked for, in any accepted form. ``None`` means "no
        restriction" and returns every token unchanged.

    Returns
    -------
    list of str
        The covered tokens, de-duplicated, in the order first seen.

    Examples
    --------
    >>> stage_tokens_covering(['NREM2', 'NREM3', 'REM'], ['NREM2', 'NREM3'])
    ['NREM2', 'NREM3']
    >>> stage_tokens_covering(['NREM2NREM3'], ['NREM2', 'NREM3'])
    ['NREM2NREM3']
    >>> stage_tokens_covering(['NREM2NREM3'], ['NREM2'])
    []
    """
    present = []
    seen = set()
    for tok in (tokens or []):
        if tok is None:
            continue
        tok = str(tok)
        if tok and tok not in seen:
            seen.add(tok)
            present.append(tok)
    if requested is None:
        return present
    wanted = set(stage_components(requested) if not isinstance(
        requested, (list, tuple, set, frozenset))
        else [c for s in requested for c in stage_components(s)])
    if not wanted:
        return present
    return [tok for tok in present
            if set(stage_components(tok)).issubset(wanted)]


def resolve_stage_tokens(conn, requested, where=None, params=None,
                         table='events', column='stage'):
    """Resolve a requested stage set to the tokens actually stored.

    The query-building half of :func:`stage_tokens_covering`: reads the
    distinct stage tokens a scope holds and returns the ones a caller should
    put in ``stage IN (...)``. Use it in place of interpolating the requested
    stage list directly -- that list matches a per-epoch database and misses
    every joint-token row, which is a silent zero-result, not an error.

    Parameters
    ----------
    conn : sqlite3.Connection
        Open connection.
    requested : list or tuple or str or None
        Stage set asked for, in any accepted form. ``None`` returns every
        stored token (no restriction).
    where : list of str or None, optional
        Additional SQL predicates (``'event_type = ?'`` ...) narrowing which
        rows' tokens are considered. Default ``None``.
    params : list or None, optional
        Bound parameters for ``where``. Default ``None``.
    table, column : str, optional
        Table and column to read tokens from. Defaults ``'events'`` /
        ``'stage'``. **Interpolated into the SQL, so never pass user input.**

    Returns
    -------
    list of str
        Tokens to filter on. An **empty list means "no stored token is inside
        the requested set"**, which callers must render as a matched-nothing
        filter (``1 = 0``), never as "no filter" -- dropping the predicate
        would return the whole table.

    Examples
    --------
    >>> resolve_stage_tokens(conn, ['NREM2', 'NREM3'],      # doctest: +SKIP
    ...                      where=['event_type = ?'], params=['spindle'])
    ['NREM2NREM3']
    """
    clause = (" WHERE " + " AND ".join(where)) if where else ""
    try:
        rows = conn.execute(
            f"SELECT DISTINCT {column} FROM {table}{clause}",
            list(params or [])).fetchall()
    except sqlite3.OperationalError:
        return [] if requested is None else stage_tokens_covering([], requested)
    return stage_tokens_covering([r[0] for r in rows], requested)


#: Result of :func:`pooled_denominator`.
#:
#: ``analysed_seconds`` and ``artefact_seconds_excluded`` are ``nan`` when
#: ``missing`` is non-empty, so an incomplete denominator can never be divided
#: into a count by accident.
PooledDenominator = namedtuple(
    'PooledDenominator',
    'analysed_seconds artefact_seconds_excluded source missing components')


def pooled_denominator(token, denom):
    """Sum the per-stage density denominators a stage token spans.

    ``analysed_time`` is keyed per **single** scored stage -- artefact-free
    analysed time is a physical quantity of a stage, whereas a joint token is a
    label for a run's scope. So a joint token's denominator is assembled on
    read, here, by summing its components.

    All-or-nothing by design: if any component has no stored row the pooled
    value is ``nan``, never a partial sum. A partial denominator is worse than
    none, because dividing a full joint count by part of the time inflates
    density silently.

    Parameters
    ----------
    token : str
        Stage token as stored in ``events.stage`` -- one component
        (``'NREM2'``) or several (``'NREM2NREM3'``).
    denom : dict
        ``{stage: {'analysed_seconds': float,
        'artefact_seconds_excluded': float or None, 'source': str}}``, as read
        from ``analysed_time`` for one subject and one pair of rejection
        settings.

    Returns
    -------
    PooledDenominator
        ``(analysed_seconds, artefact_seconds_excluded, source, missing,
        components)``. ``source`` is the ``'+'``-joined distinct sources of the
        contributing rows, or ``'missing'`` when incomplete. ``missing`` lists
        the components with no stored row.

    Examples
    --------
    >>> d = {'NREM2': {'analysed_seconds': 1800.0,
    ...                'artefact_seconds_excluded': 60.0, 'source': 'detection'},
    ...      'NREM3': {'analysed_seconds': 1200.0,
    ...                'artefact_seconds_excluded': 0.0, 'source': 'detection'}}
    >>> pooled_denominator('NREM2NREM3', d).analysed_seconds
    3000.0
    >>> pooled_denominator('NREM2REM', d).missing
    ['REM']
    """
    components = stage_components(token)
    missing = [c for c in components if c not in (denom or {})]
    if not components or missing:
        return PooledDenominator(float('nan'), float('nan'), 'missing',
                                 missing, components)
    seconds = sum(float(denom[c]['analysed_seconds']) for c in components)
    # An artefact total is NaN, not 0, when any component never recorded one:
    # "no artefact time was excluded" and "nobody wrote it down" are different
    # claims and only the first is a zero.
    raw_artefact = [denom[c].get('artefact_seconds_excluded')
                    for c in components]
    artefact = (float('nan') if any(a is None for a in raw_artefact)
                else sum(float(a) for a in raw_artefact))
    source = "+".join(sorted({str(denom[c].get('source')) for c in components}))
    return PooledDenominator(seconds, artefact, source, [], components)


# ---------------------------------------------------------------------------
# db_meta: schema-shape markers
# ---------------------------------------------------------------------------

#: ``db_meta`` key recording how ``events.stage`` is populated in a database.
#: ``'joint'`` = the run's canonical stage token (4.3+); absent or
#: ``'per_epoch'`` = each event's own epoch stage (4.2 and earlier).
STAGE_FORMAT_KEY = 'stage_format'

#: Value written by :func:`ensure_direct_write_schema` for databases this
#: release's detectors populate.
STAGE_FORMAT_JOINT = 'joint'

#: Value a migration stamps (or a reader infers) for pre-4.3 databases.
STAGE_FORMAT_PER_EPOCH = 'per_epoch'

#: ``db_meta`` key recording what ``events.det_ptp`` holds. Before 4.3 every
#: slow-wave method stored Wonambi's ``abs(ev[3] - ev[1])`` on sample INDICES
#: -- a sampling-rate-dependent count, in a column named for microvolts. From
#: 4.3 it is the real peak-to-peak amplitude, ``det_peak - det_trough``.
#:
#: The two ranges OVERLAP (observed: sample counts 102-113 against microvolt
#: values 125-171 on the same recordings), so nothing in the numbers
#: themselves tells a query which it is holding. This marker is that
#: evidence, in the same spirit as :data:`STAGE_FORMAT_KEY`.
PTP_UNITS_KEY = 'det_ptp_units'

#: Value written for databases this release's detectors populate.
PTP_UNITS_MICROVOLTS = 'microvolts'

#: Value a reader infers for a pre-4.3 database (absent marker + rows).
PTP_UNITS_SAMPLES = 'samples'

#: ``db_meta`` key recording which ``turtlewave_hdEEG`` version last opened
#: this database for writing. Stamped by
#: :func:`ensure_direct_write_schema` on EVERY call, so it answers "what could
#: have written or migrated the rows I am reading", not "what created the
#: file". Per-run provenance lives in ``detection_runs.turtlewave_version`` and
#: ``analysed_time.turtlewave_version`` and is never overwritten.
TURTLEWAVE_VERSION_KEY = 'turtlewave_version'


def ensure_db_meta_schema(conn):
    """Create the ``db_meta`` key/value table if absent.

    Holds markers describing the *shape* of a database rather than its data --
    currently only :data:`STAGE_FORMAT_KEY`. Purely additive.

    Parameters
    ----------
    conn : sqlite3.Connection
        Open write connection. Commits, does not close.

    Returns
    -------
    None
    """
    conn.execute('''
    CREATE TABLE IF NOT EXISTS db_meta (
        key TEXT PRIMARY KEY,
        value TEXT,
        updated TEXT
    )''')
    conn.commit()


def get_db_meta(conn, key, default=None):
    """Read one ``db_meta`` value.

    Parameters
    ----------
    conn : sqlite3.Connection
        Open connection.
    key : str
        Marker name.
    default : object, optional
        Returned when the table or the key is absent. Default ``None``.

    Returns
    -------
    str or object
        The stored value, else ``default``.
    """
    try:
        row = conn.execute("SELECT value FROM db_meta WHERE key = ?",
                           (str(key),)).fetchone()
    except sqlite3.OperationalError:
        return default
    return default if row is None or row[0] is None else str(row[0])


def set_db_meta(conn, key, value):
    """Write one ``db_meta`` value (insert or replace).

    Parameters
    ----------
    conn : sqlite3.Connection
        Open write connection (``db_meta`` already created).
    key : str
        Marker name.
    value : str
        Marker value.

    Returns
    -------
    None
    """
    conn.execute(
        "INSERT OR REPLACE INTO db_meta (key, value, updated) VALUES (?, ?, ?)",
        (str(key), str(value), datetime.datetime.now().isoformat()))
    conn.commit()


def stage_format(conn):
    """Report how ``events.stage`` is populated in this database.

    Parameters
    ----------
    conn : sqlite3.Connection
        Open connection.

    Returns
    -------
    str or None
        :data:`STAGE_FORMAT_JOINT`, :data:`STAGE_FORMAT_PER_EPOCH`, or ``None``
        when the database carries no marker. ``None`` is *not* the same as
        ``'per_epoch'``: it means the shape was never recorded, which is true
        of every database written before 4.3 **and** of one whose events came
        entirely from the CSV importers.
    """
    return get_db_meta(conn, STAGE_FORMAT_KEY, None)


def ptp_units(conn):
    """Report what ``events.det_ptp`` holds in this database.

    Parameters
    ----------
    conn : sqlite3.Connection
        Open connection.

    Returns
    -------
    str or None
        :data:`PTP_UNITS_MICROVOLTS`, or ``None`` when the database carries
        no marker. ``None`` means the units were never recorded, which is
        true of every database written before 4.3: those hold Wonambi's
        sample count (:data:`PTP_UNITS_SAMPLES`) for slow waves and
        K-complexes. A database can also be MIXED -- rows written before and
        after 4.3 under one marker-less history -- which is exactly what the
        marker exists to make visible.

    Notes
    -----
    ``peak2peak_amp`` is unaffected and has always been microvolts: it is
    re-measured from the signal by ``compute_batched_params`` rather than
    taken from the detector.
    """
    return get_db_meta(conn, PTP_UNITS_KEY, None)


class RejectSetChangedError(ValueError):
    """Channels already hold events of this scope under another reject set.

    Raised by check 4 of :func:`assert_stage_format_compatible` before a
    detection run writes anything. Writing those channels under a different
    reject set without replacing them would leave the events only the old
    search could find beside the new ones, and divide the union by one set's
    analysed time. A subclass of ``ValueError``, so callers that caught the
    ``ValueError`` this check raised before 4.8 still catch it.

    Attributes
    ----------
    event_type : str
        Event type of the refused scope.
    method : str
        Method label(s) of the refused scope (``'_'``-joined for a
        multi-method run).
    channels : list of str
        Every channel of the scope that holds rows the run would write over,
        sorted (the message names only the first 10). Re-run them with
        ``replace_channels``.
    recorded : list of str
        The recorded reject sets that differ from ``requested``, as sorted
        :func:`turtlewave_hdEEG.utils.reject_key` strings (``''`` is the
        empty set, "reject nothing").
    requested : str
        The reject key of the refused run.
    db_path : str or None
        The database.
    """

    def __init__(self, message, event_type, method, channels, recorded,
                 requested, db_path):
        super().__init__(message)
        self.event_type = event_type
        self.method = method
        self.channels = list(channels)
        self.recorded = list(recorded)
        self.requested = requested
        self.db_path = db_path


def _recorded_reject_keys(conn, event_type, methods, freq_lower, freq_upper):
    """Reject sets ``detection_runs`` records for one detection scope.

    Parameters
    ----------
    conn : sqlite3.Connection
        Open connection.
    event_type : str
        Event type of the scope.
    methods : sequence of str
        Method spellings to match (every spelling, as
        :func:`method_spellings` produces them).
    freq_lower, freq_upper : float or None
        Band of the scope. A recorded run whose ``params_json`` names a
        DIFFERENT band is skipped; one that names no band is kept, because a
        run that did not record its band cannot be proven to be another scope.

    Returns
    -------
    set of str
        Distinct :func:`turtlewave_hdEEG.utils.reject_key` values. Rows whose
        ``reject_types`` is NULL are omitted: a run that recorded no reject set
        cannot be shown to differ from anything, and guessing one would refuse
        valid work.

    Notes
    -----
    The runs are narrowed in this order:

    1. **Band.** Runs whose ``params_json`` names another band are dropped
       first, so a run in another band can never decide which runs of this
       band count.
    2. **Live runs.** ``detection_runs`` keeps the row of a run whose events
       were all replaced since, so when at least one remaining run still owns
       an event row (``events.run_id``) only those runs count.

    Step 2 is skipped, and every run of the band counts, when the scope
    (event type, any spelling of the method, band; every channel) holds any
    event row with a NULL ``run_id``. Such rows (a CSV import, including
    ``import_parameters_csv_to_database(force=True)`` over a detected scope,
    or pre-P3 rows) belong to no run, so no run can be shown to be stale: a
    run whose events were re-imported without their ``run_id`` would
    otherwise drop out, and its reject set with it, as soon as another run
    of the band owned a row.
    """
    import json as _json
    if 'reject_types' not in (_table_columns(conn, 'detection_runs') or ()):
        return set()
    try:
        rows = conn.execute(
            "SELECT reject_types, params_json, run_id FROM detection_runs "
            "WHERE event_type = ? AND method IN (%s) "
            "AND reject_types IS NOT NULL" % ",".join("?" * len(methods)),
            [str(event_type)] + list(methods)).fetchall()
    except sqlite3.Error:
        return set()

    def _same_band(params_json):
        """False only when params_json names a band other than this one."""
        if freq_lower is None or freq_upper is None or not params_json:
            return True
        try:
            band = (_json.loads(params_json) or {}).get('frequency')
        except Exception:
            return True
        if band is None or len(band) != 2:
            return True
        try:
            return (abs(float(band[0]) - float(freq_lower)) <= 1e-6 and
                    abs(float(band[1]) - float(freq_upper)) <= 1e-6)
        except (TypeError, ValueError):
            return True

    rows = [r for r in rows if _same_band(r[1])]
    if rows and 'run_id' in (_table_columns(conn, 'events') or ()):
        # Any row with no run_id (forced CSV re-import, pre-P3) means no run
        # can be shown stale, so every run of the band counts. Accepted
        # over-refusal: a run replaced since counts again, so a same-set run
        # over a scope later fully replaced can be refused; the remedy is
        # replace_channels (see assert_stage_format_compatible, check 4).
        try:
            unowned = conn.execute(
                "SELECT 1 FROM events WHERE event_type = ? AND method IN (%s) "
                "AND freq_lower IS ? AND freq_upper IS ? AND run_id IS NULL "
                "LIMIT 1" % ",".join("?" * len(methods)),
                [str(event_type)] + list(methods) + [
                    None if freq_lower is None else float(freq_lower),
                    None if freq_upper is None else float(freq_upper)],
            ).fetchone() is not None
            live = set()
            if not unowned:
                ids = sorted({str(r[2]) for r in rows})
                live = {str(r[0]) for r in conn.execute(
                    "SELECT DISTINCT run_id FROM events WHERE run_id IN (%s)"
                    % ",".join("?" * len(ids)), ids)}
        except sqlite3.Error:
            return set()
        if live:
            rows = [r for r in rows if str(r[2]) in live]
    return {str(r[0]) for r in rows}


def assert_stage_format_compatible(conn, event_type, methods, freq_lower,
                                   freq_upper, *, stage_token,
                                   channels=None, replace_channels=None,
                                   db_path=None, logger=None,
                                   reject_types=None,
                                   reject_types_defaulted=False):
    """Refuse a run that would append a duplicate set instead of replacing.

    :func:`event_uuid5` hashes the stage, and the stage is also the last
    component of the ``event_chan_time`` UNIQUE constraint. So re-detecting a
    scope whose stored rows carry a **different** stage value produces a new
    primary key AND a new unique key: ``INSERT OR REPLACE`` inserts, and the
    run appends a complete duplicate set beside the old one. Every count and
    every density in that scope doubles, and nothing raises.

    A fourth situation duplicates nothing but corrupts the scope just as
    quietly: **a re-detection under a different REJECT SET**. The reject set is
    not part of ``event_uuid5``, so the events both runs find are replaced
    normally -- but an event only the first run could find (its reject set left
    that window in the search space) survives untouched beside the second run's
    rows, and ``analysed_time`` now holds a denominator for each set. The
    scope becomes the union of two searches with no column saying so. The 4.4
    default change makes this the ordinary case: re-detecting a 4.3 scope adds
    ``Move`` to the reject set. Checked as check 4 below, and only when the
    caller passes ``reject_types``.

    Check 4 is narrower than "one reject set per scope". It refuses only when
    the channels this run will write (minus ``replace_channels``; every
    channel when ``channels`` is ``None``) already hold rows of this event
    type, method and band, AND a run recorded in ``detection_runs`` for that
    event type, method and band (any stage set, any channel; runs in another
    band are set aside first, then runs that still own an event row are
    preferred unless the scope holds rows with no ``run_id``, see
    :func:`_recorded_reject_keys`) used a different set. So it does NOT stop
    a run on channels with no rows yet from using another set than the
    scope's other channels: one scope can hold two reject sets across
    channels, and density readers then need ``reject_types=``. It can also
    refuse a run because of a run over another stage set in the same band.

    Accepted over-refusal: once the scope holds any event row with no
    ``run_id`` (a forced CSV re-import with
    ``import_parameters_csv_to_database(force=True)``, a pre-P3 row, any
    unlinked row), every recorded run of the band counts, including a run
    whose events were all replaced since. So in a scope that was later
    fully re-detected under set B, the replaced run's set A counts again,
    and a run under B on channels that hold rows can be refused although
    every live row is B. This is kept on purpose: an unlinked row cannot be
    shown to belong to any run, and guessing would let a real mixed scope
    through. The remedy is to re-run those channels with
    ``replace_channels``, which skips the check for them.

    Two different situations produce the duplication, and both are checked
    here:

    1. **A pre-4.3 (per-epoch) database.** Its rows carry ``'NREM2'`` and
       ``'NREM3'``; a 4.3 run over both writes ``'NREM2NREM3'``. Fixed by
       ``examples/migrate_stage_to_joint.py``.
    2. **A joint database re-detected under a DIFFERENT stage set.** Run 1 over
       ``['NREM2']`` stores ``'NREM2'``; run 2 over ``['NREM2', 'NREM3']``
       stores ``'NREM2NREM3'`` and every event of run 1 survives as a
       duplicate. The ``stage_format`` marker cannot see this one -- both runs
       are joint -- so the check is on the token itself, not on the marker.

    A NULL stage counts as "different": such a row was keyed on ``'None'`` and
    would be duplicated in exactly the same way.

    Loud by design, matching :func:`resolve_db_target`: a run that would
    silently double a database is stopped before its first write.

    Parameters
    ----------
    conn : sqlite3.Connection
        Open write connection (schema already ensured).
    event_type : str
        Event type about to be written (``'spindle'``, ...).
    methods : str or sequence of str
        The run's constituent per-event method(s), as they are stored in
        ``events.method`` -- **not** the ``'_'``-joined run label, which never
        matches a stored row.
    freq_lower, freq_upper : float or None
        Band bounds of the run. Matched NULL-safe.
    stage_token : str, keyword-only, REQUIRED
        The canonical stage token this run will write
        (:func:`join_stage_token`), or ``'all'`` for an unscoped run.
        Keyword-only and without a default **on purpose**: it is the whole of
        check (2), and a caller that omitted it would keep only the
        marker-based check (1) and lose duplicate protection against a
        same-format, different-stage-set re-run -- silently, since the
        remaining check still runs and still passes. A missing or ``None``
        value therefore fails loudly (``TypeError`` / ``ValueError``) rather
        than degrading the guard.
    channels : sequence of str or None, optional
        Channels this run will write. ``None`` (default) checks every channel
        in the scope, which is the conservative reading.
    replace_channels : sequence of str or None, optional
        Channels whose existing rows this run deletes first (scoped
        re-detection). Their rows cannot duplicate, so they are excluded from
        the check. Default ``None``.
    db_path : str or None, optional
        Path named in the error message. Default ``None``.
    logger : logging.Logger or None, optional
        Logger for the one-line all-clear. Default ``None``.
    reject_types : str or iterable of str or None, optional
        The reject set this run resolved, enabling check 4. ``None`` (the
        default) SKIPS that check: it is what a caller that has no reject set
        to compare (a test, a CSV import) must pass, and it is not the same as
        an empty set, which is a real set meaning "reject nothing". Every
        detector passes its resolved tuple; a new detector that forgets to
        loses check 4 only, and keeps checks 1-3.
    reject_types_defaulted : bool, optional
        True when the caller passed no reject set at all (``reject_types``
        and both deprecated booleans ``None``), so ``reject_types`` is the
        library default. Only then does a check-4 refusal add the note that
        4.8 changed that default; a caller who named a set did not inherit
        it. Default False.

    Returns
    -------
    int
        Number of at-risk rows found (always 0 when this returns).

    Raises
    ------
    TypeError
        If ``stage_token`` is not passed at all.
    RejectSetChangedError
        When ``reject_types`` is given and the scope about to be written
        already holds rows detected under a different reject set (check 4).
        A ``ValueError`` subclass; its ``channels``, ``recorded`` and
        ``requested`` attributes carry the details.
    ValueError
        If ``stage_token`` is ``None``, or if the scope about to be written
        already holds rows under a different stage token or under a different
        method spelling, or if the database is unmarked / marked
        ``'per_epoch'`` and the scope already holds rows.
    """
    if stage_token is None:
        raise ValueError(
            "assert_stage_format_compatible needs the stage token this run "
            "will write (dbwrite.join_stage_token(stage), or 'all' for an "
            "unscoped run). Passing None would skip the check that a "
            "re-detection under a DIFFERENT stage set appends a duplicate "
            "set instead of replacing, and that failure is silent.")
    if not _table_columns(conn, 'events'):
        return 0

    def _as_list(value):
        """One-or-many to a list, without iterating a bare string's letters."""
        if value is None:
            return []
        if isinstance(value, (list, tuple, set, frozenset)):
            return [str(v) for v in value]
        return [str(value)]

    method_list = [m for m in _as_list(methods) if m.strip()]
    if not method_list:
        # An empty list renders `method IN ()`, which SQLite accepts and
        # evaluates as always-false: the guard would find nothing, return 0
        # and let the write proceed unchecked. Exactly the silent downgrade
        # stage_token is keyword-required to prevent, so it fails the same way.
        raise ValueError(
            f"assert_stage_format_compatible needs at least one non-blank "
            f"method (got {methods!r}). An empty method list would render "
            f"'method IN ()', which SQLite treats as always-false, so the "
            f"guard would match no rows and silently allow a write that "
            f"appends a duplicate set. Pass the run's constituent per-event "
            f"method(s), as stored in events.method.")
    at_risk = set()
    if channels is not None:
        at_risk = set(_as_list(channels)) - set(_as_list(replace_channels))
        if not at_risk:
            return 0

    # Match every spelling the stored rows may carry, not just the one this
    # run will write. A 4.0.x database holds 'AASM_Massimini2004' where this
    # release writes 'AASM/Massimini2004'; querying only the latter matched
    # nothing, the guard returned "all clear", and the run appended a complete
    # duplicate set keyed on a different uuid5. See method_spellings.
    written_spellings = [m for m in method_list]
    lookup_methods = []
    for m in method_list:
        for spelling in method_spellings(m):
            if spelling not in lookup_methods:
                lookup_methods.append(spelling)

    where = ["event_type = ?",
             "method IN (%s)" % ",".join("?" * len(lookup_methods)),
             "freq_lower IS ?", "freq_upper IS ?"]
    params = [str(event_type)] + lookup_methods + [
        None if freq_lower is None else float(freq_lower),
        None if freq_upper is None else float(freq_upper)]
    if at_risk:
        chans = sorted(at_risk)
        where.append("channel IN (%s)" % ",".join("?" * len(chans)))
        params.extend(chans)
    elif replace_channels:
        reps = sorted(set(_as_list(replace_channels)))
        where.append("channel NOT IN (%s)" % ",".join("?" * len(reps)))
        params.extend(reps)
    clause = " AND ".join(where)

    scope = (f"{event_type} / method(s) {method_list} / "
             f"{fmt_freq_token(freq_lower, freq_upper)}")
    how_to_proceed = (
        "To proceed: re-detect with replace_channels=<the channels above> so "
        "the stale rows are DELETEd in the same transaction; or delete that "
        "scope's rows first; or write this run to a different database. "
        "Keeping both is not an option -- they overlap, so every count and "
        "density over this scope would be inflated.")

    # --- check 3: the same method under a DIFFERENT SPELLING --------------
    # Runs first because it is the one case the other two can miss entirely: a
    # database whose stage marker is already 'joint' and whose stage token
    # matches this run's passes both of them, and still duplicates, because
    # events.method holds the escaped spelling a <= 4.0.2 slow-wave run wrote
    # ('AASM_Massimini2004') while this run writes 'AASM/Massimini2004'. The
    # method is hashed into event_uuid5 AND is part of event_chan_time, so
    # those rows are not replaced -- they are joined by a second, identical
    # set. Reported separately from the stage cases because the remedy is
    # different: there is no stage to migrate.
    if len(lookup_methods) > len(written_spellings):
        spelling_where = clause + " AND method NOT IN (%s)" % ",".join(
            "?" * len(written_spellings))
        spelling_params = params + written_spellings
        n_rows, n_chans = conn.execute(
            "SELECT COUNT(*), COUNT(DISTINCT channel) FROM events WHERE "
            + spelling_where, spelling_params).fetchone()
        n_rows = int(n_rows or 0)
        if n_rows:
            stored_spellings = sorted({str(r[0]) for r in conn.execute(
                "SELECT DISTINCT method FROM events WHERE " + spelling_where,
                spelling_params)})
            chans_hit = [str(r[0]) for r in conn.execute(
                "SELECT DISTINCT channel FROM events WHERE " + spelling_where
                + " ORDER BY channel LIMIT 10", spelling_params)]
            raise ValueError(
                f"{db_path or 'This database'} already holds {n_rows} "
                f"{event_type} row(s) across {int(n_chans or 0)} channel(s) "
                f"under method spelling(s) {stored_spellings}, and this run "
                f"would write {written_spellings}. These are the SAME method: "
                f"releases up to 4.0.2 stored the filename-escaped form. The "
                f"method is part of both the event uuid5 and the "
                f"event_chan_time UNIQUE constraint, so those rows would NOT "
                f"be replaced: INSERT OR REPLACE would APPEND A COMPLETE "
                f"DUPLICATE SET beside them. Channels affected (first 10): "
                f"{chans_hit}. To proceed: re-detect with "
                f"replace_channels=<those channels>, which deletes every "
                f"spelling of the method in the same transaction; or delete "
                f"that scope's rows first; or write this run to a different "
                f"database.")

    # --- check 2: a different stage token in the same scope ---------------
    # Unconditional, and independent of the marker: both sides can be 'joint',
    # so the marker cannot see this case. stage_token is keyword-required
    # precisely so this check cannot be skipped by omission.
    tok_where = clause + " AND (stage IS NULL OR stage != ?)"
    tok_params = params + [str(stage_token)]
    n_rows, n_chans = conn.execute(
        "SELECT COUNT(*), COUNT(DISTINCT channel) FROM events WHERE "
        + tok_where, tok_params).fetchone()
    n_rows = int(n_rows or 0)
    if n_rows:
        raw = [r[0] for r in conn.execute(
            "SELECT DISTINCT stage FROM events WHERE " + tok_where,
            tok_params)]
        has_null = any(r is None for r in raw)
        named = sorted(str(r) for r in raw if r is not None)
        stored = (named + ['NULL (no stage at all)']) if has_null else named
        chans_hit = [str(r[0]) for r in conn.execute(
            "SELECT DISTINCT channel FROM events WHERE " + tok_where
            + " ORDER BY channel LIMIT 10", tok_params)]
        # The advice differs by what is actually stored, so that it is
        # applicable rather than merely reassuring. A NULL stage is not a
        # stale per-epoch label the migration can collapse by inference: the
        # row records no stage at all.
        advice = []
        if named:
            advice.append(
                "The named token(s) are a different stage SET than this run's "
                "-- either a pre-4.3 per-epoch stage, or an earlier run over "
                "a different stage selection. "
                "examples/migrate_stage_to_joint.py rewrites a pre-4.3 "
                "per-epoch stage to the run's token; for an earlier run over "
                "a genuinely different stage set, no migration can merge the "
                "two and you must choose one.")
        if has_null:
            advice.append(
                "The NULL-stage row(s) carry no stage at all -- a 4.2 event "
                "whose scored epoch could not be resolved, or a CSV import "
                "with no Stage column. Nothing can infer their stage set from "
                "the row itself. examples/migrate_stage_to_joint.py labels "
                "them with the run's own recorded stage token (which is what "
                "events.stage means from 4.3: the run's scope, with the "
                "per-epoch uncertainty kept in events.epoch_stage) when that "
                "token is on record for their channel; otherwise re-detect "
                "those channels with replace_channels, or delete them.")
        raise ValueError(
            f"{db_path or 'This database'} already holds {n_rows} "
            f"{scope} row(s) across {int(n_chans or 0)} channel(s) under "
            f"stage token(s) {stored}, and this run would write "
            f"'{stage_token}'. The stage is part of both the event uuid5 "
            f"and the event_chan_time UNIQUE constraint, so those rows "
            f"would NOT be replaced: INSERT OR REPLACE would APPEND A "
            f"COMPLETE DUPLICATE SET beside them. Channels affected "
            f"(first 10): {chans_hit}. {how_to_proceed} "
            + " ".join(advice))

    # --- check 4: the same scope under a DIFFERENT REJECT SET -------------
    # Nothing duplicates here -- the reject set is not in event_uuid5, so the
    # events both runs find ARE replaced. What survives is every event only
    # the FIRST run could find, because its reject set left that window in the
    # search space. The scope silently becomes the union of two different
    # searches, and analysed_time (which IS keyed on the reject set) holds a
    # denominator for each, so a density over the union divides one search's
    # count by the other's time.
    if reject_types is not None:
        from .utils import reject_key
        requested = reject_key(reject_types)
        n_rows, n_chans = conn.execute(
            "SELECT COUNT(*), COUNT(DISTINCT channel) FROM events WHERE "
            + clause, params).fetchone()
        n_rows = int(n_rows or 0)
        recorded = _recorded_reject_keys(
            conn, event_type, lookup_methods, freq_lower, freq_upper)
        differing = sorted(k for k in recorded if k != requested)
        if n_rows and differing:
            all_hit = [str(r[0]) for r in conn.execute(
                "SELECT DISTINCT channel FROM events WHERE " + clause
                + " ORDER BY channel", params)]
            chans_hit = all_hit[:10]
            raise RejectSetChangedError(
                f"{db_path or 'This database'} already holds {n_rows} "
                f"{scope} row(s) across {int(n_chans or 0)} channel(s) "
                f"detected with reject set(s) "
                f"{[k or '<nothing rejected>' for k in differing]}, and this "
                f"run rejects '{requested or '<nothing>'}'. The reject set is "
                f"NOT part of the event uuid5, so this run would replace only "
                f"the events it finds again and LEAVE THE REST STANDING: the "
                f"scope would become the union of two different searches, "
                f"with no column recording which row came from which. The "
                f"density denominator (analysed_time) IS keyed on the reject "
                f"set, so that union would then be divided by one set's "
                f"analysed time. Channels affected (first 10): {chans_hit}. "
                f"{how_to_proceed} To keep this scope's reject set, pass "
                f"reject_types={[t for t in differing[0].split(',') if t]!r}"
                + (" (4.8 changed the default from Artefact, Arousal, Move to "
                   "Artefact only, so a run that passes nothing now differs "
                   "from a 4.4-4.7 run)" if reject_types_defaulted else "")
                + f". If you meant to change the reject set, "
                f"re-detect the whole montage with replace_channels=<all "
                f"channels> so the old rows are deleted in the same "
                f"transaction.",
                event_type=str(event_type), method="_".join(method_list),
                channels=all_hit, recorded=differing, requested=requested,
                db_path=db_path)
        if logger is not None and n_rows:
            logger.debug(
                "Reject-set check passed: this scope's recorded run(s) used "
                "%s, the same set this run resolved.",
                sorted(recorded) or 'nothing on record')

    # --- check 1: a pre-4.3 database, even when the tokens agree ----------
    fmt = stage_format(conn)
    if fmt == STAGE_FORMAT_JOINT:
        return 0

    n_rows, n_chans = conn.execute(
        "SELECT COUNT(*), COUNT(DISTINCT channel) FROM events WHERE " + clause,
        params).fetchone()
    n_rows = int(n_rows or 0)
    if not n_rows:
        if logger is not None:
            logger.debug(
                "Stage-format check passed: this database carries no "
                "'%s' marker but holds no %s rows, so a joint-token write "
                "cannot duplicate anything.", STAGE_FORMAT_KEY, scope)
        return 0

    tokens = sorted({str(r[0]) for r in conn.execute(
        "SELECT DISTINCT stage FROM events WHERE " + clause, params)
        if r[0] is not None})
    raise ValueError(
        f"{db_path or 'This database'} was written before the joint stage "
        f"token (db_meta.{STAGE_FORMAT_KEY} is {fmt!r}) and already holds "
        f"{n_rows} {scope} row(s) across {int(n_chans or 0)} channel(s), "
        f"stored under stage token(s) {tokens}. Those rows carry uuids "
        f"computed under the old convention, so a re-detection cannot be "
        f"proven to replace rather than duplicate them. Convert the database "
        f"first with examples/migrate_stage_to_joint.py -- it rewrites the "
        f"stored stages to the run's token where needed and stamps "
        f"db_meta.{STAGE_FORMAT_KEY}='{STAGE_FORMAT_JOINT}', and is a "
        f"near-no-op on a database whose rows already carry that token. "
        f"{how_to_proceed}")


#: Closing sentence of every "scoring changed" message (detection refusal,
#: store_analysed_time and density warnings). Message spec 4.7.0, section 3.
SCORING_CHANGED_ADVICE = (
    "To fix this, re-detect the affected channels with "
    "replace_channels=<those channels> (or run examples/rerun_detection.py "
    "from the source repository); their old events are replaced and review "
    "decisions carry over to matching new events.")


class ScoringChangedError(ValueError):
    """Channels already hold events detected under a different scoring.

    Raised by :func:`assert_scoring_unchanged` before a detection run writes
    anything. Re-detecting those channels without replacing them would keep
    the old rows the new scoring no longer finds (events in a newly rejected
    window, or in a re-staged epoch) beside the new ones, and the density
    numerator would then count both scorings.

    Attributes
    ----------
    event_type : str
        Event type of the refused scope.
    method : str
        Method label(s) of the refused scope (``'_'``-joined for a
        multi-method run).
    channels : list of str
        Channels to re-run with ``replace_channels``, sorted.
    db_path : str or None
        The database.
    """

    def __init__(self, message, event_type, method, channels, db_path):
        super().__init__(message)
        self.event_type = event_type
        self.method = method
        self.channels = list(channels)
        self.db_path = db_path


def stale_scoring_channels(conn, event_type, methods, freq_lower, freq_upper,
                           stages, annotations=None, annotation_file=None,
                           reject_types=None, channels=None):
    """Channels holding events of a scope detected under another scoring.

    Read-only: safe on a GUI thread before a run starts, and on a database
    opened read-only. A channel is listed when the database holds events of
    ``event_type``, one of ``methods`` (any spelling), the band and the stage
    scope on it, whose run's ``annotation_hash`` differs from the
    :func:`scoring_hash` of the scoring given. A NULL stored hash (a run from
    before 4.7) is never compared.

    Parameters
    ----------
    conn : sqlite3.Connection
        Open connection.
    event_type : str
        ``'spindle'``, ``'slow_wave'`` or ``'k_complex'``.
    methods : str or sequence of str
        Per-event method(s) as stored in ``events.method``, e.g.
        ``'Moelle2011'`` or ``['Moelle2011', 'Wamsley2012']``. Not the
        ``'_'``-joined run label.
    freq_lower, freq_upper : float or None
        Band. Matched NULL-safe.
    stages : str or sequence of str or None
        The run's stage list or its joined token; ``None`` or empty is the
        unscoped token ``'all'``.
    annotations : Annotations or None, optional
        The scoring to compare with (its current rater).
    annotation_file : str or None, optional
        Scoring XML, used when ``annotations`` is ``None``.
    reject_types : iterable of str or None, optional
        The run's resolved reject set. ``None`` (default) matches runs under
        any reject set.
    channels : sequence of str or None, optional
        Only these channels. ``None`` (default) checks every channel, which
        also lists stale channels outside a planned run.

    Returns
    -------
    list of str
        Sorted channel names; empty when nothing is stale, when the scoring
        cannot be read, or when the database predates the hash columns.
    """
    current = scoring_hash(annotations if annotations is not None
                           else annotation_file)
    if current is None:
        return []
    if 'annotation_hash' not in (_table_columns(conn, 'detection_runs') or ()) \
            or 'run_id' not in (_table_columns(conn, 'events') or ()):
        return []

    def _as_list(value):
        if value is None:
            return []
        if isinstance(value, (list, tuple, set, frozenset)):
            return [str(v) for v in value]
        return [str(value)]

    method_list = [m for m in _as_list(methods) if m.strip()]
    if not method_list:
        return []
    token = join_stage_token(stages) if stages else ''
    token = token or 'all'
    lookup = []
    for m in method_list:
        for spelling in method_spellings(m):
            if spelling not in lookup:
                lookup.append(spelling)
    where = ["e.event_type = ?",
             "e.method IN (%s)" % ",".join("?" * len(lookup)),
             "e.freq_lower IS ?", "e.freq_upper IS ?", "e.stage = ?",
             "d.annotation_hash IS NOT NULL", "d.annotation_hash != ?"]
    params = [str(event_type)] + lookup + [
        None if freq_lower is None else float(freq_lower),
        None if freq_upper is None else float(freq_upper),
        token, current]
    if reject_types is not None and 'reject_types' in (
            _table_columns(conn, 'detection_runs') or ()):
        from .utils import reject_key
        where.append("d.reject_types = ?")
        params.append(reject_key(reject_types))
    sql = ("SELECT DISTINCT e.channel FROM events e JOIN detection_runs d "
           "ON d.run_id = e.run_id WHERE " + " AND ".join(where))
    if channels is None:
        return sorted(str(r[0]) for r in conn.execute(sql, params))
    check = sorted(set(_as_list(channels)))
    hit = set()
    for i in range(0, len(check), 500):
        chunk = check[i:i + 500]
        hit.update(str(r[0]) for r in conn.execute(
            sql + " AND e.channel IN (%s)" % ",".join("?" * len(chunk)),
            params + chunk))
    return sorted(hit)


def assert_scoring_unchanged(conn, event_type, methods, freq_lower,
                             freq_upper, *, stage_token, channels,
                             annotations=None, annotation_file=None,
                             replace_channels=None, reject_types=None,
                             db_path=None, logger=None):
    """Refuse a run onto channels detected under a different scoring.

    The channels of the run that are not in ``replace_channels`` are checked
    with :func:`stale_scoring_channels`; any hit refuses the run. Call it
    before the run's first write (``record_run``, ``store_analysed_time``)
    so a refusal writes nothing.

    Parameters
    ----------
    conn : sqlite3.Connection
        Open connection.
    event_type : str
        Event type about to be written.
    methods : str or sequence of str
        The run's per-event method(s), as stored in ``events.method``.
    freq_lower, freq_upper : float or None
        Band of the run.
    stage_token : str, keyword-only
        The stage token this run writes (:func:`join_stage_token`, or
        ``'all'``).
    channels : sequence of str, keyword-only
        Channels this run will detect.
    annotations : Annotations or None, optional
        The scoring the run uses.
    annotation_file : str or None, optional
        Used when ``annotations`` is ``None``.
    replace_channels : sequence of str or None, optional
        Channels whose rows this run deletes first; never refused.
    reject_types : iterable of str or None, optional
        The run's resolved reject set.
    db_path : str or None, optional
        Named in the message.
    logger : logging.Logger or None, optional

    Returns
    -------
    None

    Raises
    ------
    ScoringChangedError
        Some channels hold events of this scope detected under a different
        scoring. Re-run them with ``replace_channels=err.channels``.
    """
    reps = {str(c) for c in (replace_channels or ())}
    check = [str(c) for c in (channels or ()) if str(c) not in reps]
    if not check:
        return
    chans = stale_scoring_channels(
        conn, event_type, methods, freq_lower, freq_upper, stage_token,
        annotations=annotations, annotation_file=annotation_file,
        reject_types=reject_types, channels=check)
    label = "_".join(str(m) for m in (
        methods if isinstance(methods, (list, tuple)) else [methods]))
    if not chans:
        if logger is not None:
            logger.debug("Scoring check passed for %s / %s: no channel holds "
                         "events detected under another scoring.",
                         event_type, label)
        return
    shown = ", ".join(chans[:12]) + (
        f", ... ({len(chans)} channels)" if len(chans) > 12 else "")
    band = f"{freq_lower}-{freq_upper} Hz"
    raise ScoringChangedError(
        f"The scoring changed since {len(chans)} channel(s) were detected for "
        f"{event_type} / {label} / {band} / {stage_token}: {shown}. Its "
        f"staging or rejection events differ from the ones those events were "
        f"detected under, so running them again without replacing would keep "
        f"the old events beside the new ones. Nothing was written to "
        f"{db_path or 'the database'}. {SCORING_CHANGED_ADVICE}",
        event_type, label, chans, db_path)


def _fmt_freq_component(value):
    """Format one band bound for a CSV filename (integral floats drop ``.0``).

    Parameters
    ----------
    value : float or int
        Band bound in Hz.

    Returns
    -------
    str
        ``'11'`` for ``11.0``, ``'0.5'`` for ``0.5``.
    """
    v = float(value)
    return str(int(v)) if v.is_integer() else repr(v)


def fmt_freq_token(lo, hi):
    """Format a detection band as the ``{freq_lo}-{freq_hi}Hz`` filename token.

    This is the single source of truth for the frequency component of the
    project naming convention
    ``{event_type}_{method}_{freq_lo}-{freq_hi}Hz_{stages_joined}``. It must
    be used on *both* sides of the filename round-trip: where a detector
    writes its per-channel JSON, and where a caller rebuilds the
    ``file_pattern`` to find those files again.

    It is deliberately the plain historical expression ``f"{lo}-{hi}Hz"`` and
    applies no normalisation, so existing result directories keep matching.
    The bug it fixes was never the format but the *divergence*: a driver that
    re-derived the token with a different formatter (``f"{lo:.1f}"``, which
    turns a 1.25 Hz bound into ``1.2``) matched zero files and produced an
    empty run that still reported success. Feeding one function the same
    ``frequency`` tuple the detector used removes that failure mode whatever
    the format is.

    Parameters
    ----------
    lo : float or int
        Lower band bound in Hz.
    hi : float or int
        Upper band bound in Hz.

    Returns
    -------
    str
        The band token, e.g. ``'0.5-1.25Hz'``, ``'11-16Hz'``, ``'9.0-12.0Hz'``.

    Examples
    --------
    >>> fmt_freq_token(0.5, 1.25)
    '0.5-1.25Hz'
    >>> fmt_freq_token(11, 16)
    '11-16Hz'
    >>> fmt_freq_token(9.0, 12.0)
    '9.0-12.0Hz'
    """
    return f"{lo}-{hi}Hz"


def stage_token_from_filename(path):
    """Recover the ``{stages_joined}`` component of a pipeline filename.

    The project naming convention is
    ``{event_type}_{method}_{freq_lo}-{freq_hi}Hz_{stages_joined}``, and the
    parameter CSVs follow it
    (``sw_parameters_AASM_Massimini2004_0.5-4Hz_NREM2NREM3.csv``). The band
    token is the only component with a fixed marker (``Hz``), so the stage set
    is everything after it.

    This exists because the CSV import path has to write a
    ``processing_status`` row for a channel that detected NOTHING -- there is
    no data row to read a stage from, and without the run's stage the row does
    not match :func:`verify_channel_coverage`'s scoped query, so a legitimately
    empty channel is reported as a lost one.

    Parameters
    ----------
    path : str
        File path or basename to parse.

    Returns
    -------
    str or None
        The stage token, or ``None`` when the name does not follow the
        convention (no ``Hz`` component, or nothing after it).

    Examples
    --------
    >>> stage_token_from_filename('sw_parameters_Ngo2015_0.5-1.25Hz_NREM3.csv')
    'NREM3'
    >>> stage_token_from_filename('spindle_parameters_Moelle2011_11-16Hz_NREM2NREM3.csv')
    'NREM2NREM3'
    >>> stage_token_from_filename('whatever.csv') is None
    True
    """
    stem = os.path.splitext(os.path.basename(str(path)))[0]
    parts = stem.split('_')
    for i, part in enumerate(parts):
        if part.endswith('Hz') and '-' in part:
            tail = [p for p in parts[i + 1:] if p]
            return '_'.join(tail) if tail else None
    return None


def resolve_status_stage_token(csv_file, stage_values=None, logger=None):
    """The stage token a CSV import should stamp on ``processing_status``.

    ``processing_status`` records "this channel ran, in THIS scope", and the
    scope includes the stage set. A CSV import has two possible sources for
    it and they are tried in this order:

    1. the filename's ``{stages_joined}`` component
       (:func:`stage_token_from_filename`), which is the run's own scope and
       is available even when the CSV holds no rows at all;
    2. a single distinct ``Stage`` value across the imported rows, for a CSV
       whose name does not follow the convention.

    A CSV whose rows carry SEVERAL different stage values and whose name is
    unparseable has no single run token; that returns ``''`` (the schema
    default) with a warning, which is the pre-existing behaviour.

    Parameters
    ----------
    csv_file : str
        Path of the CSV being imported.
    stage_values : iterable or None, optional
        The raw ``Stage`` cells of the imported rows. A cell may be a list or
        its string repr (``"['NREM2', 'NREM3']"``); both are joined the same
        way the event rows are.
    logger : logging.Logger or None, optional
        Logger for the "no single token" warning.

    Returns
    -------
    str
        The stage token, or ``''`` when none can be determined.
    """
    token = stage_token_from_filename(csv_file)
    if token:
        return token

    normalised = set()
    for raw in (stage_values if stage_values is not None else []):
        if raw is None:
            continue
        if isinstance(raw, (list, tuple)):
            normalised.add("".join(str(s) for s in raw))
            continue
        text = str(raw)
        if '[' in text:
            try:
                parsed = ast.literal_eval(text)
                if isinstance(parsed, (list, tuple)):
                    normalised.add("".join(str(s) for s in parsed))
                    continue
            except (ValueError, SyntaxError):
                pass
        normalised.add(text)

    if len(normalised) == 1:
        return normalised.pop()

    if logger is not None:
        logger.warning(
            "Cannot determine the stage set of %s: its name does not follow "
            "{event_type}_{method}_{lo}-{hi}Hz_{stages} and its rows carry "
            "%d distinct stage value(s). processing_status rows will be "
            "written without a stage, so a coverage check scoped by stage "
            "will not count them.",
            os.path.basename(str(csv_file)), len(normalised))
    return ''


def default_csv_path(output_dir, event_type, method, frequency, stage):
    """Build the standard parameter-CSV path for a detection scope.

    Reproduces the exact filename the example driver scripts pass to the legacy
    exporter, so the file re-imports through
    ``import_parameters_csv_to_database`` unchanged:
    ``{prefix}_{method}_{lo}-{hi}Hz_{stages_joined}.csv``.

    Parameters
    ----------
    output_dir : str
        Directory to place the CSV in.
    event_type : str
        Event type (``'spindle'`` / ``'slow_wave'`` / ``'k_complex'``); selects
        the filename prefix.
    method : str
        Detection method (``'/'`` is replaced with ``'_'`` for filesystem
        safety, matching the driver scripts).
    frequency : tuple of float
        Detection band ``(lo, hi)`` in Hz.
    stage : list of str or str
        Stage set of the run; joined with no separator (``['NREM2','NREM3']``
        -> ``'NREM2NREM3'``).

    Returns
    -------
    str
        Absolute or relative path following the naming convention.
    """
    prefix = _CSV_PREFIX.get(str(event_type), f"{event_type}_parameters")
    method_token = str(method).replace('/', '_')
    lo, hi = frequency
    # NOTE: this deliberately keeps _fmt_freq_component's normalisation
    # (9.0 -> '9'), which DIVERGES from fmt_freq_token ('9.0-12.0Hz'). The
    # divergence predates the Stage A work and is left alone here because
    # changing it would rename CSVs users already have on disk. Closing it is
    # scheduled for Stage B, when the file round-trip goes away entirely.
    freq_token = f"{_fmt_freq_component(lo)}-{_fmt_freq_component(hi)}Hz"
    # Normalise any accepted stage form (list, single, or joined token) to the
    # canonical joined token, so the filename is identical whichever form the
    # caller passes AND identical to the token the same run stored in
    # events.stage -- one function, so the filename and the database cannot
    # drift into two spellings of one scope.
    stage_token = join_stage_token(stage)
    fname = f"{prefix}_{method_token}_{freq_token}_{stage_token}.csv"
    return os.path.join(output_dir, fname)


def export_events_to_csv(db_path, event_type, method, frequency, stage,
                         csv_file=None, output_dir=None, append=False,
                         logger=None, exclude_rejected=False, reviewer=None):
    """Export events for one detection scope from the DB to a parameter CSV.

    On-demand DB -> CSV export for the direct-write path (``write_db=True``).
    SELECTs the rows for one run scope (``event_type`` / ``method`` / band /
    ``stage`` set) and writes them in the SAME shape and column names the legacy
    JSON -> CSV exporters produce, so downstream stats keep a flat-file option
    and the file round-trips back through
    ``import_parameters_csv_to_database`` with ``added = 0`` when the DB was
    populated by the direct path.

    The legacy amplitude/spectral columns (``Min. amplitude (uV)`` ...
    ``Peak energy frequency (Hz)``) carry the **re-measured** values
    (``events.min_amp`` etc., computed once per channel by
    :func:`compute_batched_params`) -- the same quantity the legacy exporter's
    ``event_params`` re-read produced, so column semantics are unchanged. The
    detector's OWN morphology is exported additionally in the trailing
    ``det_*`` columns; those are ignored by the importer and never overwrite the
    legacy columns.

    Parameters
    ----------
    db_path : str
        Path to the SQLite database populated by the direct-write path.
    event_type : str
        Event type to export (``'spindle'`` / ``'slow_wave'`` / ``'k_complex'``).
    method : str
        Detection method of the run scope. Matched against ``events.method``
        (the per-event method stored by the direct path). ``'/'`` is preserved
        for the DB match but replaced with ``'_'`` in the default filename.
    frequency : tuple of float or None
        Band ``(lo, hi)`` in Hz used to filter and to name the file. When
        ``None`` the band filter is skipped and the band is inferred from the
        matched rows for the filename.
    stage : list of str or str or None
        Stage set of the run, used both to filter and to name the file.
        Accepts a list (``['NREM2','NREM3']``), a single stage (``'NREM2'``)
        or the joined scope token (``'NREM2NREM3'``); all three are equivalent.
        The filter is resolved through :func:`resolve_stage_tokens`, so it
        matches a joint-token database and a per-epoch one alike. A request
        for a strict subset of a stored joint token matches nothing and
        raises, rather than exporting a slice that does not exist. When
        ``None`` no stage filter is applied.
    csv_file : str or None
        Explicit output path. When ``None`` a path is built with
        :func:`default_csv_path` under ``output_dir``.
    output_dir : str or None
        Directory for the default filename when ``csv_file`` is ``None``.
        Defaults to the directory of ``db_path``.
    append : bool
        When ``True`` and ``csv_file`` already exists, append data rows without
        rewriting the header (for accumulating multiple scopes into one file).
        Default ``False`` (overwrite).
    logger : logging.Logger or None
        Optional logger for progress/warnings.
    exclude_rejected : bool, optional
        Leave out every event a reviewer rejected in ``event_reviews``.
        Default False, which exports every detected event as before. The
        default filename is the same either way, so pass ``csv_file`` when
        keeping both exports side by side.
    reviewer : str or None, optional
        With ``exclude_rejected``, count only this reviewer's rejections.
        ``None`` (default) excludes an event any reviewer rejected.

    Returns
    -------
    str or None
        Path to the written CSV, or ``None`` when the scope is genuinely empty
        (no events of this type/method/band exist at all), or when
        ``exclude_rejected`` left no row. No file is written in that case.

    Raises
    ------
    ValueError
        When the stage filter excludes every row but the same type/method/band
        DOES have events under other stages -- i.e. a stage-token mismatch,
        surfaced loudly instead of silently writing nothing. Also propagates
        :func:`split_stage_token`'s error for a malformed stage token. Also
        when ``reviewer`` is given without ``exclude_rejected``.

    Notes
    -----
    This is an ADDITION to, not a replacement for, the JSON-based
    ``export_*_parameters_to_csv`` methods, which remain the path for
    ``write_db=False`` runs. A density export from the DB is intentionally out
    of scope here; density stays on its dedicated path.

    Header order, the SELECT column list and per-row values are all driven from
    the single :data:`_EXPORT_COLUMNS` layout, so they cannot drift apart.
    """
    stage_list = split_stage_token(stage)  # may raise on a malformed token
    if reviewer is not None and not exclude_rejected:
        raise ValueError("reviewer only applies with exclude_rejected=True")

    # Read-only, 60 s busy timeout. This is the reader most likely to meet a
    # writer: it runs straight after detection, and under DELETE journal mode
    # a writer blocks readers (under WAL it would not).
    conn = sqlite3.connect(db_path, timeout=60.0)
    try:
        present = _table_columns(conn, 'events')
        if not present:
            if logger is not None:
                logger.warning(f"No events table in {db_path}; nothing to export")
            return None

        # Resolve which DB columns to SELECT from the single-source layout,
        # dropping presence-gated columns an older DB predates.
        db_columns = []
        for _header, source in _EXPORT_COLUMNS:
            if source[0] != 'db':
                continue
            db_col, gated = source[1], source[2]
            if (not gated) or (db_col in present):
                if db_col not in db_columns:
                    db_columns.append(db_col)

        where = ["event_type = ?", "method = ?"]
        params = [str(event_type), str(method)]
        if frequency is not None:
            where.append("freq_lower = ? AND freq_upper = ?")
            params.extend([float(frequency[0]), float(frequency[1])])
        if stage_list is not None:
            # Resolve to the tokens actually stored, so this works against a
            # joint-token database ('NREM2NREM3') and a per-epoch one
            # ('NREM2','NREM3') alike. Interpolating the requested stage list
            # directly matched only the latter and returned nothing -- silently
            # -- against everything written from 4.3 on.
            stage_tokens = resolve_stage_tokens(
                conn, stage_list, where=list(where), params=list(params))
            if stage_tokens:
                placeholders = ", ".join(["?"] * len(stage_tokens))
                where.append(f"stage IN ({placeholders})")
                params.extend(stage_tokens)
            else:
                # No stored token lies inside the requested set. This must
                # match nothing -- dropping the predicate would export the
                # whole scope under a filename claiming a narrower one.
                where.append("1 = 0")

        # Reviewer rejections, applied last so the stage resolution above and
        # the mismatch diagnosis below still see every detected row.
        n_rejected = 0
        if exclude_rejected:
            rej_sql, rej_params = review_exclusion_clause(
                conn, 'events.uuid', reviewer)
            if rej_sql is not None:
                n_scope = conn.execute(
                    f"SELECT COUNT(*) FROM events WHERE {' AND '.join(where)}",
                    params).fetchone()[0]
                where = where + [rej_sql]
                params = params + rej_params
            else:
                n_scope = None

        sql = (f"SELECT {', '.join(db_columns)} FROM events "
               f"WHERE {' AND '.join(where)} ORDER BY channel, start_time")
        col_index = {name: i for i, name in enumerate(db_columns)}
        rows = conn.execute(sql, params).fetchall()
        if exclude_rejected and n_scope is not None:
            n_rejected = n_scope - len(rows)
            if logger is not None:
                logger.info(
                    f"exclude_rejected: left out {n_rejected} of {n_scope} "
                    f"{event_type} rows rejected by "
                    f"{'reviewer ' + repr(reviewer) if reviewer else 'any reviewer'}")

        # Distinguish a genuinely-empty scope (return None) from a stage-token
        # mismatch that would otherwise write nothing silently (raise). A
        # scope emptied by review rejections is neither.
        if not rows and stage_list is not None and not n_rejected:
            noscope_where = ["event_type = ?", "method = ?"]
            noscope_params = [str(event_type), str(method)]
            if frequency is not None:
                noscope_where.append("freq_lower = ? AND freq_upper = ?")
                noscope_params.extend([float(frequency[0]), float(frequency[1])])
            n_without_stage = conn.execute(
                f"SELECT COUNT(*) FROM events WHERE {' AND '.join(noscope_where)}",
                noscope_params).fetchone()[0]
            if n_without_stage > 0:
                avail = [r[0] for r in conn.execute(
                    f"SELECT DISTINCT stage FROM events "
                    f"WHERE {' AND '.join(noscope_where)}", noscope_params)]
                raise ValueError(
                    f"Stage filter {stage_list} matched 0 of {n_without_stage} "
                    f"{event_type}/{method} events; the stage token(s) stored "
                    f"in this scope are {sorted(str(s) for s in avail)}. A "
                    f"stored token is only exported when ALL of its stages "
                    f"were asked for, because a joint token like 'NREM2NREM3' "
                    f"labels a run that searched both stages as one segment "
                    f"and its events cannot be attributed to one of them. Ask "
                    f"for the full set (a list is accepted).")
    finally:
        conn.close()

    if not rows:
        if n_rejected and logger is not None:
            logger.warning(
                f"Every one of the {n_rejected} {event_type} rows in this "
                f"scope was rejected by review; no CSV written")
        elif logger is not None:
            logger.info(
                f"No {event_type} rows for method={method}, freq={frequency}, "
                f"stage={stage} in {db_path}; scope is empty, no CSV written")
        return None

    # Resolve the output path.
    if csv_file is None:
        out_dir = output_dir or os.path.dirname(os.path.abspath(db_path))
        freq_for_name = frequency
        if freq_for_name is None:
            # Infer band from the first row for the filename.
            fl = rows[0][col_index['freq_lower']] if 'freq_lower' in col_index else None
            fu = rows[0][col_index['freq_upper']] if 'freq_upper' in col_index else None
            freq_for_name = (fl if fl is not None else 0,
                             fu if fu is not None else 0)
        csv_file = default_csv_path(out_dir, event_type, method,
                                    freq_for_name, stage_list)

    csv_dir = os.path.dirname(csv_file)
    if csv_dir and not os.path.exists(csv_dir):
        os.makedirs(csv_dir, exist_ok=True)

    write_header = not (append and os.path.exists(csv_file))
    mode = 'a' if (append and os.path.exists(csv_file)) else 'w'

    def _value(source, row, seq):
        """Resolve one column's value from its single-source spec."""
        kind = source[0]
        if kind == 'seq':
            return seq
        if kind == 'const':
            return source[1]
        # ('db', db_col, gated): '' for absent (old DB) or NULL.
        db_col = source[1]
        if db_col not in col_index:
            return ''
        val = row[col_index[db_col]]
        return '' if val is None else val

    header = [h for h, _ in _EXPORT_COLUMNS]
    with open(csv_file, mode, newline='', encoding='utf-8') as f:
        writer = csv.writer(f)
        if write_header:
            # Single provenance prefix line, mirroring the legacy 'Wonambi vX'
            # line. Skipped by the importer (which locates the header by the
            # 'Start time' cell) and must not itself contain 'Start time'.
            prov = provenance()
            writer.writerow([
                f"turtlewave_hdEEG DB export v{prov['turtlewave_version']}"])
            writer.writerow(header)
        for i, row in enumerate(rows, start=1):
            writer.writerow([_value(source, row, i)
                             for _header, source in _EXPORT_COLUMNS])

    if logger is not None:
        logger.info(f"Exported {len(rows)} {event_type} rows to {csv_file}")
    return csv_file
