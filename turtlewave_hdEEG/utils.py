import numpy as np
from concurrent.futures import ProcessPoolExecutor
import json
import csv
import logging
import os
import re

logger = logging.getLogger('turtlewave_hdEEG.utils')

#: Matches a BIDS-style subject token anywhere in a filename stem, e.g.
#: ``sub-10sd`` in ``sub-10sd_ses-1_task-psg_run-1_desc-inspect_eeg.xml``.
SUBJECT_RE = re.compile(r"sub-[A-Za-z0-9]+")

#: Event types every detector excludes unless told otherwise.
#:
#: From 4.8 the default is ``Artefact`` only. ``Arousal``, ``Move`` (which
#: includes leg movements), ``Resp`` and ``Snore`` are excluded only when the
#: caller names them in ``reject_types``. EEGLAB boundary joins stay excluded
#: by default because they are written as ``Artefact``.
#:
#: A caller adding ``Move`` has precedent: the largest published spindle
#: study excludes it by name (Purcell et al. 2017, *Nat Commun* 8:15930), and
#: a movement deflection is what amplitude-threshold slow-wave and K-complex
#: detectors cannot tell from a slow wave. ``Resp`` and ``Snore`` masks scale
#: with disease severity, so masking them makes the surviving sleep a
#: severity-dependent subsample (Mohammadi et al. 2021, *Front Neurol*
#: 12:598632).
#:
#: 4.4 to 4.7 used :data:`PRE_4_8_DEFAULT_REJECT_TYPES`; 4.3 and earlier used
#: ``Artefact`` and ``Arousal``. Rows those runs stored keep their own reject
#: key (``'Arousal,Artefact,Move'``, ``'Arousal,Artefact'``), and readers
#: resolve it from what the database holds rather than from this constant
#: (:func:`turtlewave_hdEEG.dbwrite.resolve_stored_reject_key`).
DEFAULT_REJECT_TYPES = ('Artefact',)

#: The default reject set of releases 4.4 to 4.7, kept for code and messages
#: that must keep meaning that set after the 4.8 default changed.
PRE_4_8_DEFAULT_REJECT_TYPES = ('Artefact', 'Arousal', 'Move')

#: Every event type :meth:`XLAnnotations.add_artefacts_from_events` can write,
#: i.e. the names that are meaningful to pass in ``reject_types``. Other names
#: are still accepted (Wonambi matches annotation names literally, so a custom
#: scoring vocabulary must work), but they are warned about once because a
#: misspelled type rejects nothing and says nothing.
KNOWN_REJECT_TYPES = ('Artefact', 'Arousal', 'Resp', 'Move', 'Snore')

#: Reject-type names already warned about, so the warning is once per process
#: rather than once per channel.
_WARNED_REJECT_TYPES = set()


def resolve_reject_types(reject_types=None, reject_artifacts=None,
                         reject_arousals=None, logger_=None):
    """Resolve the one reject set a run/denominator/density query uses.

    Single source of truth for "what did this run exclude". Every detector,
    the density denominator, the density reader and the batch drivers call
    this, so the set recorded in ``analysed_time``/``detection_runs`` is
    necessarily the set that was applied.

    Parameters
    ----------
    reject_types : str or iterable of str or None, optional
        The reject set. A bare string is one type (``'Artefact'``, not five
        characters). ``None`` (default) starts from
        :data:`DEFAULT_REJECT_TYPES`. An empty list/tuple is honoured as "reject
        nothing" -- it is not treated as unset.
    reject_artifacts : bool or None, optional
        Deprecated shim. ``True`` adds ``'Artefact'`` to the resolved set,
        ``False`` removes it, ``None`` (default) leaves it as ``reject_types``
        determined.
    reject_arousals : bool or None, optional
        Deprecated shim for ``'Arousal'``; same semantics.
    logger_ : logging.Logger or None, optional
        Logger for the unknown-name warning. Default ``None`` (module logger).

    Returns
    -------
    tuple of str
        The resolved types, de-duplicated, in first-appearance order. Pass
        ``list(...)`` of it to Wonambi's ``fetch(reject_artf=...)``; use
        :func:`reject_key` for the stored/compared form.

    Raises
    ------
    ValueError
        If a reject type is empty or only whitespace -- an empty name matches
        no annotation and would silently reject nothing.

    Notes
    -----
    The booleans are applied *after* ``reject_types``, so
    ``resolve_reject_types(reject_artifacts=True, reject_arousals=True)``
    returns the default set plus ``'Arousal'``. That is intentional: the
    booleans say "also/never exclude this one type", they have never been able
    to express the whole set, and a caller that wants an exact set says so with
    ``reject_types``.

    Examples
    --------
    >>> resolve_reject_types()
    ('Artefact',)
    >>> resolve_reject_types(reject_arousals=True)
    ('Artefact', 'Arousal')
    >>> resolve_reject_types(['Artefact', 'Resp'])
    ('Artefact', 'Resp')
    >>> resolve_reject_types('Artefact')
    ('Artefact',)
    """
    log = logger_ or logger

    if reject_types is None:
        candidates = list(DEFAULT_REJECT_TYPES)
    elif isinstance(reject_types, str):
        candidates = [reject_types]
    else:
        candidates = list(reject_types)

    resolved = []
    for raw in candidates:
        name = str(raw).strip()
        if not name:
            raise ValueError(
                "An empty reject type was requested. An empty name matches no "
                "annotation, so it would silently reject nothing; drop it or "
                f"name a real event type (known types: "
                f"{', '.join(KNOWN_REJECT_TYPES)}).")
        if name not in resolved:
            resolved.append(name)

    # The booleans are a narrow override on two named types, applied last.
    for flag, name in ((reject_artifacts, 'Artefact'),
                       (reject_arousals, 'Arousal')):
        if flag is None:
            continue
        if flag:
            if name not in resolved:
                resolved.append(name)
        elif name in resolved:
            resolved.remove(name)

    unknown = [t for t in resolved
               if t not in KNOWN_REJECT_TYPES and t not in _WARNED_REJECT_TYPES]
    if unknown:
        _WARNED_REJECT_TYPES.update(unknown)
        log.warning(
            "Reject type(s) %s are not among the types this toolkit writes "
            "(%s). They are passed to Wonambi unchanged, which matches "
            "annotation names LITERALLY -- if your scoring does not contain "
            "that exact name, nothing is rejected and no error is raised. "
            "Check the spelling against your annotation file.",
            ", ".join(repr(t) for t in unknown),
            ", ".join(KNOWN_REJECT_TYPES))

    return tuple(resolved)


def reject_key(reject_types):
    """Normalise a reject set to the text key stored and compared in the database.

    Sorted and comma-joined, so ``['Arousal', 'Artefact']`` and
    ``('Artefact', 'Arousal')`` produce the same key and a run cannot be
    recorded twice under two spellings of one set.

    Parameters
    ----------
    reject_types : str or iterable of str or None
        The reject set. ``None`` is treated as the empty set, NOT as the
        default set: this function normalises an already-resolved set and must
        never invent one (call :func:`resolve_reject_types` first).

    Returns
    -------
    str
        e.g. ``'Arousal,Artefact,Move'``. ``''`` for an empty set (a run that
        rejected nothing), which is a real key, not a missing one.

    Examples
    --------
    >>> reject_key(('Artefact', 'Arousal', 'Move'))
    'Arousal,Artefact,Move'
    >>> reject_key([])
    ''
    """
    if reject_types is None:
        return ''
    if isinstance(reject_types, str):
        reject_types = [reject_types]
    return ','.join(sorted({str(t).strip() for t in reject_types
                            if str(t).strip()}))


#: Detection methods whose amplitude threshold is a statistic (mean, SD,
#: median, percentile, MAD) of the analysed signal as a whole, mapped to what
#: the threshold is computed from. With the default ``cat=(1, 1, 1, 0)`` that
#: is the channel's whole analysed signal; with another ``cat`` it is each
#: fetched segment. Scored arousals left in the analysed signal therefore move
#: the threshold for every event of the channel, not only near the arousal:
#: on one real night (347 arousals, 4.8 % of N2+N3 time), Moelle2011 on one
#: channel found 7 spindles with arousals left in and 122 with ``Arousal``
#: rejected.
#: Detectors in this list get one WARNING per detection call when the
#: annotations hold arousals in the analysed stages and ``Arousal`` is not
#: rejected (:func:`warn_arousals_in_whole_signal_threshold`).
#:
#: Keys are method names; ``'DeltaZC-P'`` and ``'DeltaZC-M'`` match every
#: DeltaZC token of that rule (``'DeltaZC-P75'``, ``'DeltaZC-M3'``).
#: ``'Lacourse2018'`` counts only when its ``abs_pow_thresh`` is negative
#: (the adaptive form). Not listed, because their threshold does not come
#: from the whole signal: ``Massimini2004``, ``AASM/Massimini2004`` and
#: ``DeltaZC-F`` (fixed microvolts), ``Ray2015`` (z-score in a 60 s moving
#: window), and ``Lacourse2018`` with its default fixed ``abs_pow_thresh``
#: (the other three A7 thresholds are a 30 s moving z-score and a
#: correlation). The K-complex detector uses the slow-wave entries of its
#: method.
WHOLE_SIGNAL_THRESHOLD_METHODS = {
    'Ferrarelli2007': 'det_thresh x mean of the band-passed amplitude',
    'Moelle2011': 'mean + det_thresh x SD of the sigma moving RMS',
    'Nir2011': 'mean + det_thresh x SD of the smoothed Hilbert envelope',
    'Wamsley2012': 'det_thresh x mean of the wavelet power',
    'Martin2013': 'det_thresh percentile of the sigma moving RMS',
    'CIRUS': 'median + alpha x SD of the Hilbert envelope of all epochs',
    'Lacourse2018': ('mean + |abs_pow_thresh| x SD of log sigma power, only '
                     'when abs_pow_thresh is negative'),
    'Ngo2015': ('1.25 x mean trough and 1.25 x mean peak-to-peak of all '
                'candidate waves'),
    'Staresina2015': 'percentile of the peak-to-peak of all candidate waves',
    'DeltaZC-P': 'percentile of the peak-to-peak of all candidate waves',
    'DeltaZC-M': ('median + k x 1.4826 x MAD of the peak-to-peak of all '
                  'candidate waves'),
}


def threshold_from_whole_signal(method, detector_params=None):
    """Whether ``method`` sets its threshold from the whole analysed signal.

    Parameters
    ----------
    method : str
        Method name or DeltaZC token.
    detector_params : dict or None, optional
        The run's detector parameters; read only for ``Lacourse2018``
        (``abs_pow_thresh``). Default ``None``.

    Returns
    -------
    bool
        True when the method is covered by
        :data:`WHOLE_SIGNAL_THRESHOLD_METHODS`.
    """
    method = str(method)
    if method == 'DeltaZC':
        method = 'DeltaZC-P'  # the bare name is DeltaZC-P75
    elif method.startswith('DeltaZC-'):
        method = method[:len('DeltaZC-') + 1]
    if method not in WHOLE_SIGNAL_THRESHOLD_METHODS:
        return False
    if method == 'Lacourse2018':
        try:
            return float((detector_params or {}).get(
                'abs_pow_thresh', 1.25)) < 0
        except (TypeError, ValueError):
            return False
    return True


def _scored_arousals_in_stages(annotations, stages):
    """Count and seconds of ``Arousal`` events inside the analysed stages.

    Seconds are the overlap with epochs of a stage in ``stages`` (every
    scored epoch when ``stages`` is empty); an arousal is counted when any
    part of it overlaps such an epoch.
    """
    events = annotations.get_events(name='Arousal') or []
    if not events:
        return 0, 0.0
    wanted = {str(s) for s in (stages or [])}
    spans = sorted(
        (float(e['start']), float(e['end']))
        for e in (annotations.get_epochs() or [])
        if not wanted or str(e.get('stage')) in wanted)
    n, seconds = 0, 0.0
    for ev in events:
        a, b = float(ev['start']), float(ev['end'])
        overlap = sum(max(0.0, min(b, e1) - max(a, e0)) for e0, e1 in spans
                      if e0 < b and e1 > a)
        if overlap > 0:
            n += 1
            seconds += overlap
    return n, seconds


def warn_arousals_in_whole_signal_threshold(methods, reject_types,
                                            annotations, stages, event_label,
                                            logger_=None,
                                            detector_params=None):
    """Warn once when arousals left in the signal can move a threshold.

    Logs one WARNING when all three hold: a method of the run is in
    :data:`WHOLE_SIGNAL_THRESHOLD_METHODS` (see
    :func:`threshold_from_whole_signal`), ``'Arousal'`` is not in the
    resolved reject set, and the annotations hold at least one ``Arousal``
    event inside the analysed stages. Call it once per detection call, not
    per channel. It changes no result.

    Parameters
    ----------
    methods : str or list of str
        The run's method(s).
    reject_types : sequence of str
        The resolved reject set (:func:`resolve_reject_types`).
    annotations : Annotations or None
        The scoring the run uses. ``None`` logs nothing.
    stages : list of str or None
        The analysed stages; ``None`` or empty means every scored epoch.
    event_label : str
        Plural event name for the message, e.g. ``'spindles'``.
    logger_ : logging.Logger or None, optional
        Where to log; ``None`` uses this module's logger.
    detector_params : dict or None, optional
        Passed to :func:`threshold_from_whole_signal`.

    Returns
    -------
    bool
        True when the warning was logged.
    """
    log = logger_ or logger
    if isinstance(methods, str):
        methods = [methods]
    reject_types = list(reject_types or [])
    if annotations is None or 'Arousal' in reject_types:
        return False
    hit = [str(m) for m in methods
           if threshold_from_whole_signal(m, detector_params)]
    if not hit:
        return False
    try:
        n, seconds = _scored_arousals_in_stages(annotations, stages)
    except Exception as exc:  # the check must never stop a run
        log.debug("Arousal check for the threshold warning skipped: %s", exc)
        return False
    if n == 0:
        return False
    if len(hit) == 1:
        who = f"{hit[0]} sets its threshold"
    else:
        who = (", ".join(hit[:-1]) + f" and {hit[-1]} set their thresholds")
    log.warning(
        "%s from the whole analysed signal, and this recording has %d scored "
        "arousals (%.0f s) in the analysed stages that are not excluded. "
        "Arousals can raise the threshold and hide %s. To exclude them pass "
        "reject_types=%r.", who, n, seconds, event_label,
        reject_types + ['Arousal'])
    return True


#: Default concatenation for detection: concatenate cycles, stages and
#: discontinuous signal, keep event types separate. What the GUI and the batch
#: drivers pass, and the only value under which a channel gets ONE threshold.
DEFAULT_CAT = (1, 1, 1, 0)


def resolve_cat(cat):
    """Validate Wonambi's ``cat`` argument, filling in the default.

    ``wonambi.trans.fetch`` indexes ``cat`` and raises a bare ``TypeError``
    on ``None``, which the processors used to catch per channel and record as
    a failure on every channel.

    Parameters
    ----------
    cat : tuple or list or None
        Four 0/1 flags ``(cycle, stage, discontinuous, evt_type)``. ``None``
        means :data:`DEFAULT_CAT`.

    Returns
    -------
    tuple of int
        Four ints, each 0 or 1.

    Raises
    ------
    ValueError
        If ``cat`` is not ``None`` and not a length-4 tuple/list of 0/1.
    """
    if cat is None:
        return DEFAULT_CAT
    if not isinstance(cat, (tuple, list)) or len(cat) != 4:
        raise ValueError(
            f"cat must be a tuple of four 0/1 flags (cycle, stage, "
            f"discontinuous, evt_type), e.g. {DEFAULT_CAT}; got {cat!r}")
    # `c in (0, 1)` accepts 0/1 ints, floats and bools and rejects strings.
    if not all(isinstance(c, (int, float, np.integer)) and c in (0, 1)
               for c in cat):
        raise ValueError(
            f"cat must hold only 0/1 flags (cycle, stage, discontinuous, "
            f"evt_type); got {cat!r}")
    return tuple(int(c) for c in cat)


#: Slow-wave methods whose filter is a published low-pass, not a band the
#: user sets: Ngo et al. 2015 (3.5 Hz) and Staresina et al. 2015 (1.25 Hz).
PUBLISHED_BAND_SW_METHODS = ('Ngo2015', 'Staresina2015')

#: Detection band of the Massimini family (Massimini2004 and
#: AASM/Massimini2004) when the caller gives none: Wonambi's own
#: ``det_filt`` for both methods. The upper bound is the INT 4 on purpose:
#: ``dbwrite.fmt_freq_token`` renders ``(0.1, 4)`` as ``0.1-4Hz`` but
#: ``(0.1, 4.0)`` as ``0.1-4.0Hz``, and ``0.1-4Hz`` is the token every
#: default ``ParalSWA`` run has always stored.
DEFAULT_MASSIMINI_SW_BAND = (0.1, 4)


def published_sw_band(method):
    """``(lower, upper)`` Hz of a slow-wave method whose filter is published.

    Read from Wonambi's own defaults for the method: the lower edge of its
    ``det_filt`` and the cut-off of its ``lowpass``, which is the filter the
    method actually applies (for these two methods ``det_filt`` is only a
    label). Ngo2015 -> ``(0.5, 3.5)``, Staresina2015 -> ``(0.5, 1.25)``.

    ``ImprovedDetectSlowWave`` uses the upper bound as the low-pass, and
    ``ParalSWA`` stores the pair as the run's band token, so the filter and
    the stored band are both the published ones.

    Parameters
    ----------
    method : str
        One of :data:`PUBLISHED_BAND_SW_METHODS`.

    Returns
    -------
    tuple of float
        ``(lower, upper)`` in Hz.

    Raises
    ------
    ValueError
        If ``method`` has no published band.
    """
    if method not in PUBLISHED_BAND_SW_METHODS:
        raise ValueError(f"{method!r} has no published band; "
                         f"expected one of {PUBLISHED_BAND_SW_METHODS}")
    # Lazy: utils must stay importable without pulling in Wonambi.
    from wonambi.detect import DetectSlowWave
    det = DetectSlowWave(method)
    return (float(det.det_filt['freq'][0]), float(det.lowpass['freq']))


def published_sw_duration(method):
    """Whole-wave duration a published-band slow-wave method is detected with.

    Wonambi's ``DetectSlowWave(method).duration``: Ngo2015 ->
    ``(0.833, 2.0)``, Staresina2015 -> ``(0.8, 2.0)``.
    ``ImprovedDetectSlowWave`` keeps this for these two methods whatever
    ``min_dur`` / ``max_dur`` it is given (by design; see ``extensions.py``).

    Parameters
    ----------
    method : str
        One of :data:`PUBLISHED_BAND_SW_METHODS`.

    Returns
    -------
    tuple of float
        ``(min_s, max_s)``.

    Raises
    ------
    ValueError
        If ``method`` has no published duration.
    """
    if method not in PUBLISHED_BAND_SW_METHODS:
        raise ValueError(f"{method!r} has no published duration; "
                         f"expected one of {PUBLISHED_BAND_SW_METHODS}")
    from wonambi.detect import DetectSlowWave
    lo, hi = DetectSlowWave(method).duration
    return (float(lo), float(hi))


# ---------------------------------------------------------------------------
# DeltaZC: delta-wave events (docs/explanation/delta-wave-events.md;
# rules R1-R16 of the Method Spec)
# ---------------------------------------------------------------------------

#: Base name of the delta-wave method. Never stored on its own: every stored
#: method is a full token from :func:`deltazc_token` (``'DeltaZC-P75'``).
DELTAZC_METHOD = 'DeltaZC'

#: Fixed detection band (Hz) of DeltaZC. Its band token is
#: ``fmt_freq_token(1.25, 4.5) == '1.25-4.5Hz'``.
DELTAZC_BAND = (1.25, 4.5)

#: Fixed whole-wave duration gate (s) of DeltaZC, both ends inclusive.
DELTAZC_DURATION = (0.22, 0.8)

#: Butterworth order handed to ``scipy.signal.butter``. A 3rd-order
#: band-pass design is a 6th-order filter, applied forward and backward.
DELTAZC_FILTER_ORDER = 3

#: Plain description of the DeltaZC filter, for read-only labels and
#: provenance.
DELTAZC_FILTER_DESCRIPTION = (
    "3rd-order Butterworth band-pass 1.25-4.5 Hz, zero phase "
    "(scipy.signal.butter(3, [1.25, 4.5], btype='bandpass', output='sos') "
    "applied with scipy.signal.sosfiltfilt)")

#: Scale from the median absolute deviation to a standard deviation for
#: normal data, used by the DeltaZC ``M<k>`` rule.
MAD_SCALE = 1.4826

#: Default DeltaZC amplitude rule: the per-channel 75th percentile.
DELTAZC_DEFAULT_RULE = ('P', 75)

#: Fewest candidate waves a channel needs under the P and M rules.
DELTAZC_MIN_CANDIDATES = 20

#: The line the density exports print for every P-rule DeltaZC token.
DELTAZC_P_RULE_WARNING = (
    "DeltaZC-P counts are a fixed share of candidate waves per channel; not "
    "comparable between subjects or groups as incidence.")

_DELTAZC_RULES = ('P', 'F', 'M')


def is_deltazc(method):
    """Whether ``method`` names the DeltaZC delta-wave detector.

    Parameters
    ----------
    method : object
        A method name as passed to a detector or stored in ``events.method``.

    Returns
    -------
    bool
        True for ``'DeltaZC'`` and for any string starting ``'DeltaZC-'``
        (valid or not; :func:`parse_deltazc_token` validates).
    """
    if not isinstance(method, str):
        return False
    return method == DELTAZC_METHOD or method.startswith(DELTAZC_METHOD + '-')


def _deltazc_decimal(value, what):
    """Canonical fixed-point text of a DeltaZC F or M value."""
    import decimal

    if isinstance(value, bool):
        raise ValueError(f"DeltaZC {what} must be a number, got {value!r}")
    try:
        v = float(value)
    except (TypeError, ValueError):
        raise ValueError(
            f"DeltaZC {what} must be a number, got {value!r}") from None
    if not np.isfinite(v):
        raise ValueError(f"DeltaZC {what} must be finite, got {value!r}")
    d = decimal.Decimal(repr(v))
    if d.as_tuple().exponent < -2:
        raise ValueError(
            f"DeltaZC {what} {value!r} has more than two decimal places; "
            f"it is refused, not rounded.")
    text = format(d.normalize(), 'f')
    if text in ('-0', '-0.0'):
        text = '0'
    return v, text


def deltazc_token(rule='P', value=75):
    """Canonical stored method name of a DeltaZC amplitude rule.

    The only place a DeltaZC token is built; the GUI and scripts call it and
    never format the token themselves, so a rule and its stored name cannot
    disagree.

    Parameters
    ----------
    rule : {'P', 'F', 'M'}, optional
        ``'P'``: per-channel percentile of candidate peak-to-peak amplitude;
        ``'F'``: a fixed peak-to-peak value in microvolts; ``'M'``: median +
        k x 1.4826 x MAD of candidate peak-to-peak. Default ``'P'``.
    value : int or float, optional
        ``P``: an integer percentile from 1 to 99 (an integral float such as
        ``75.0`` is accepted); ``F``: microvolts, ``>= 0``; ``M``: k,
        ``> 0``. F and M values may have at most two decimal places and are
        refused, not rounded, otherwise. Default ``75``.

    Returns
    -------
    str
        ``'DeltaZC-P<q>'``, ``'DeltaZC-F<v>'`` or ``'DeltaZC-M<k>'``, with
        no sign, no exponent, no trailing zeros and no trailing point
        (``'DeltaZC-F24.5'``, ``'DeltaZC-F0'``, ``'DeltaZC-M2.5'``).

    Raises
    ------
    ValueError
        For an unknown rule or a value outside the rule's range or with more
        than two decimal places.

    Examples
    --------
    >>> deltazc_token('P', 75)
    'DeltaZC-P75'
    >>> deltazc_token('F', 40.0)
    'DeltaZC-F40'
    """
    rule = str(rule).upper() if isinstance(rule, str) else rule
    if rule not in _DELTAZC_RULES:
        raise ValueError(f"DeltaZC rule must be one of {_DELTAZC_RULES}, "
                         f"got {rule!r}")
    if rule == 'P':
        if isinstance(value, bool):
            raise ValueError(f"DeltaZC percentile must be an integer, got "
                             f"{value!r}")
        try:
            q = float(value)
        except (TypeError, ValueError):
            raise ValueError(f"DeltaZC percentile must be an integer, got "
                             f"{value!r}") from None
        if not np.isfinite(q) or not q.is_integer():
            raise ValueError(f"DeltaZC percentile must be an integer, got "
                             f"{value!r}")
        q = int(q)
        if not 1 <= q <= 99:
            raise ValueError(f"DeltaZC percentile must lie in 1-99, got {q}")
        return f"{DELTAZC_METHOD}-P{q}"
    what = 'fixed amplitude' if rule == 'F' else 'MAD factor k'
    v, text = _deltazc_decimal(value, what)
    if rule == 'F' and v < 0:
        raise ValueError(f"DeltaZC fixed amplitude must be >= 0 uV, got "
                         f"{value!r}")
    if rule == 'M' and v <= 0:
        raise ValueError(f"DeltaZC MAD factor k must be > 0, got {value!r}")
    return f"{DELTAZC_METHOD}-{rule}{text}"


def parse_deltazc_token(token):
    """Rule and value of a DeltaZC method token.

    A token is accepted only if it is exactly what :func:`deltazc_token`
    writes for its own rule and value, so non-canonical spellings
    (``'DeltaZC-F24.50'``, ``'DeltaZC-P075'``, ``'DeltaZC-M3.0'``,
    ``'DeltaZC-F1e2'``) are refused rather than silently stored as a second
    name for one rule. The bare name ``'DeltaZC'`` is accepted and means the
    default rule, ``P75``.

    Parameters
    ----------
    token : str
        ``'DeltaZC'`` or ``'DeltaZC-<rule><value>'``.

    Returns
    -------
    tuple
        ``(rule, value)``: ``rule`` is ``'P'``, ``'F'`` or ``'M'``;
        ``value`` is an int for P and a float for F and M.

    Raises
    ------
    ValueError
        If ``token`` is not a canonical DeltaZC token.
    """
    import re

    if not isinstance(token, str):
        raise ValueError(f"Not a DeltaZC token: {token!r}")
    if token == DELTAZC_METHOD:
        return DELTAZC_DEFAULT_RULE
    m = re.fullmatch(r'DeltaZC-([PFM])([0-9.]+)', token)
    if m is None:
        raise ValueError(
            f"Not a DeltaZC token: {token!r}; expected DeltaZC-P<q>, "
            f"DeltaZC-F<uV> or DeltaZC-M<k> (e.g. DeltaZC-P75).")
    rule, text = m.group(1), m.group(2)
    try:
        value = int(text) if rule == 'P' else float(text)
    except ValueError:
        raise ValueError(f"Not a DeltaZC token: {token!r}") from None
    try:
        canonical = deltazc_token(rule, value)
    except ValueError as exc:
        raise ValueError(f"Not a valid DeltaZC token: {token!r} ({exc})") \
            from None
    if canonical != token:
        raise ValueError(
            f"Non-canonical DeltaZC token {token!r}; the canonical spelling "
            f"of this rule is {canonical!r}.")
    return rule, value


def canonical_deltazc_token(method):
    """Validate a DeltaZC method name and return the name that is stored.

    Parameters
    ----------
    method : str
        ``'DeltaZC'`` or a canonical token.

    Returns
    -------
    str
        The canonical token; ``'DeltaZC'`` becomes ``'DeltaZC-P75'``.

    Raises
    ------
    ValueError
        As :func:`parse_deltazc_token`.
    """
    return deltazc_token(*parse_deltazc_token(method))


def check_deltazc_arguments(frequency=None, **fixed):
    """Refuse every DeltaZC criterion except the token's amplitude rule.

    The one place the rule lives, shared by
    :class:`~turtlewave_hdEEG.extensions.ImprovedDetectSlowWave`,
    :func:`resolve_sw_frequency` and ``ParalSWA.detect_slow_waves``.

    Parameters
    ----------
    frequency : tuple of float or None, optional
        Must be ``None`` or numerically ``(1.25, 4.5)``.
    **fixed
        Named criteria (``min_dur=...``, ``p2p_thresh=...``); each must be
        ``None``.

    Raises
    ------
    ValueError
        If any named criterion is not ``None``, or ``frequency`` is another
        band.
    """
    given = sorted(k for k, v in fixed.items() if v is not None)
    if given:
        raise ValueError(
            f"DeltaZC has fixed criteria; {', '.join(given)} cannot be set "
            f"(pass None). The amplitude rule is set by the method token, "
            f"e.g. DeltaZC-P75, DeltaZC-F24.5 or DeltaZC-M3.")
    if frequency is not None and not (
            len(frequency) == 2
            and float(frequency[0]) == DELTAZC_BAND[0]
            and float(frequency[1]) == DELTAZC_BAND[1]):
        raise ValueError(
            f"DeltaZC detects in the fixed band {DELTAZC_BAND[0]}-"
            f"{DELTAZC_BAND[1]} Hz; frequency={frequency!r} cannot be "
            f"honoured. Pass frequency=None.")


def fixed_sw_band(method):
    """``(lower, upper)`` Hz of a slow-wave method whose band is fixed.

    Unlike :func:`published_sw_band` this needs no Wonambi detector, and it
    is not called "published": DeltaZC is an adapted method.

    Parameters
    ----------
    method : str
        ``'DeltaZC'`` or a DeltaZC token.

    Returns
    -------
    tuple of float
        :data:`DELTAZC_BAND`.

    Raises
    ------
    ValueError
        If ``method`` has no fixed band.
    """
    if not is_deltazc(method):
        raise ValueError(f"{method!r} has no fixed band; only DeltaZC does")
    return DELTAZC_BAND


def fixed_sw_duration(method):
    """Whole-wave duration gate ``(min_s, max_s)`` of a fixed-band method.

    Parameters
    ----------
    method : str
        ``'DeltaZC'`` or a DeltaZC token.

    Returns
    -------
    tuple of float
        :data:`DELTAZC_DURATION`, both ends inclusive.

    Raises
    ------
    ValueError
        If ``method`` has no fixed duration.
    """
    if not is_deltazc(method):
        raise ValueError(f"{method!r} has no fixed duration; only DeltaZC "
                         f"does")
    return DELTAZC_DURATION


def event_kind(event_type, method):
    """The kind of wave a stored row is, for labels and per-kind rules.

    Delta waves are stored with event type ``'slow_wave'`` and told apart
    only by their method. This is the one place that test lives; nothing
    else restates the ``'DeltaZC-'`` prefix check.

    Channel exclusions in review are shared between slow oscillations and
    delta waves, so the verdict stays keyed on the stored event type, not on
    the kind: excluding a channel for slow waves also excludes it for delta
    waves.

    Parameters
    ----------
    event_type : str or None
        ``events.event_type``.
    method : str or None
        ``events.method``.

    Returns
    -------
    str or None
        ``'delta_wave'`` for a slow-wave row of a DeltaZC method, otherwise
        ``event_type`` unchanged.
    """
    if event_type == 'slow_wave' and is_deltazc(method):
        return 'delta_wave'
    return event_type


def deltazc_density_note(method):
    """The density-export note for a method, or None.

    Parameters
    ----------
    method : str or None
        A stored method name.

    Returns
    -------
    str or None
        :data:`DELTAZC_P_RULE_WARNING` for a P-rule DeltaZC token (or the
        bare name, which means P75), else ``None``.
    """
    if not is_deltazc(method):
        return None
    try:
        rule, _ = parse_deltazc_token(method)
    except ValueError:
        return None
    return DELTAZC_P_RULE_WARNING if rule == 'P' else None


def resolve_sw_frequency(method, frequency=None):
    """Detection band for a slow-wave run, filling in the method's default.

    Parameters
    ----------
    method : str or sequence of str
        Slow-wave method(s) of the run. A run stores ONE band token, so with
        several methods they must all resolve to the same band.
    frequency : tuple of float or None
        Explicit ``(lower, upper)`` Hz; honoured as given, except for a
        DeltaZC run (see Returns).

    Returns
    -------
    tuple of float
        For a DeltaZC run, always :data:`DELTAZC_BAND`. Otherwise
        ``frequency`` when given, returned unchanged (its exact values feed
        the band token, so ``4`` and ``4.0`` are not coerced). Otherwise :func:`published_sw_band` for
        Ngo2015 / Staresina2015 and :data:`DEFAULT_MASSIMINI_SW_BAND` for
        Massimini2004 and AASM/Massimini2004 (and any other method).

    Raises
    ------
    ValueError
        If ``frequency`` is ``None`` and no method is given, or the methods
        resolve to different bands -- one run cannot store two band tokens,
        so the caller must choose. For a DeltaZC run, if ``frequency`` is
        given and is not numerically ``(1.25, 4.5)``.
    """
    methods = [method] if isinstance(method, str) else list(method or [])
    if any(is_deltazc(m) for m in methods):
        # DeltaZC has ONE band, so its band token is always '1.25-4.5Hz'
        # whatever spelling of the same numbers a caller passes.
        check_deltazc_arguments(frequency)
        return DELTAZC_BAND
    if frequency is not None:
        return frequency
    if not methods:
        raise ValueError("No slow-wave method given; cannot resolve a "
                         "detection band.")
    bands = {m: (published_sw_band(m) if m in PUBLISHED_BAND_SW_METHODS
                 else DEFAULT_MASSIMINI_SW_BAND)
             for m in methods}
    distinct = set(bands.values())
    if len(distinct) != 1:
        raise ValueError(
            f"frequency=None resolves to different bands for {bands}; one "
            f"run stores one band, so pass frequency= explicitly or run the "
            f"methods separately.")
    return distinct.pop()


def missing_json_message(json_dir, file_pattern, max_listed=25):
    """Build the error text for a ``file_pattern`` that matched no JSON file.

    A zero-match export is nearly always a filename round-trip bug: the band
    or method token in the pattern does not match what the detector wrote.
    Diagnosing it needs the pattern, the directory, and what is actually in
    that directory, so all three go in the message.

    Parameters
    ----------
    json_dir : str
        Directory that was searched.
    file_pattern : str
        The pattern that matched nothing.
    max_listed : int, optional
        Maximum number of filenames to list before truncating.

    Returns
    -------
    str
        Multi-line, human-readable diagnostic message.
    """
    import glob as _glob

    try:
        present = sorted(os.path.basename(p)
                         for p in _glob.glob(os.path.join(str(json_dir), "*.json")))
    except Exception:
        present = []

    if present:
        shown = present[:max_listed]
        listing = "\n  ".join(shown)
        if len(present) > max_listed:
            listing += f"\n  ... and {len(present) - max_listed} more"
        found = (f"{len(present)} JSON file(s) are present:\n  {listing}")
    else:
        found = "the directory contains no .json files at all."

    return (
        f"No JSON files matched file_pattern {file_pattern!r} in {json_dir!r}; "
        f"{found}\n"
        "The pattern must reproduce exactly what the detector wrote: "
        "{event_type}_{method}_{freq_lo}-{freq_hi}Hz_{stages_joined}. "
        "Build the band token with turtlewave_hdEEG.fmt_freq_token(lo, hi) on "
        "both sides, and escape '/' in method names as '_'. "
        "Pass strict=False to fall back to the old placeholder-CSV behaviour.")


#: Canonical column order of a parameters CSV, matching what the export path
#: produces (Wonambi's ``export_event_params`` columns, plus the clock-time and
#: UUID columns the processors add). Used to write a header-only CSV when a run
#: detected no events, so the file is still a valid, machine-readable
#: parameters CSV with zero data rows.
PARAMS_CSV_COLUMNS = [
    'Start time',
    'Start time (HH:MM:SS)',
    'End time',
    'Stage',
    'Cycle',
    'Event type',
    'Channel',
    'Duration (s)',
    'Min. amplitude (uV)',
    'Max. amplitude (uV)',
    'Peak-to-peak amplitude (uV)',
    'RMS (uV)',
    'Power (uV^2)',
    'Peak power frequency (Hz)',
    'Energy (uV^2s)',
    'Peak energy frequency (Hz)',
    'UUID',
]


def write_empty_params_csv(csv_file, event_type, channels=None, logger=None):
    """Write a header-only parameters CSV for a run that detected no events.

    A detector legitimately finding zero events is a valid result, not a
    failure, but it used to leave no CSV at all: the import step was then
    handed a path that did not exist and raised ``FileNotFoundError``, which is
    indistinguishable from the export having failed. Writing the header row
    keeps the file present and parseable, so the importer can read it, see zero
    data rows and report a clean no-op. It also makes the parameters export
    behave like the density export, which already writes a file in this case.

    The file is deliberately a real CSV table rather than a prose placeholder:
    ``pandas.read_csv`` on it yields an empty DataFrame with the expected
    columns, so every downstream consumer keeps working.

    Parameters
    ----------
    csv_file : str
        Path of the CSV to write. Overwritten if it exists.
    event_type : str
        Event type the run was detecting, e.g. ``'spindle'``, ``'slow_wave'``
        or ``'k_complex'``. Used only in the log message.
    channels : list of str or None, optional
        Channels whose JSON held no events, for the log message. Default
        ``None``.
    logger : logging.Logger or None, optional
        Logger for the confirmation message. ``None`` writes the file silently.
        Default ``None``.

    Returns
    -------
    bool
        True if the file was written, False if writing failed (the failure is
        logged, never raised, so a zero-event run cannot turn into a crash).
    """
    try:
        with open(csv_file, 'w', newline='', encoding='utf-8') as outfile:
            writer = csv.writer(outfile)
            writer.writerow(PARAMS_CSV_COLUMNS)
    except Exception as e:
        if logger is not None:
            logger.error(f"Could not write the empty parameters CSV "
                         f"{csv_file}: {e}")
        return False

    if logger is not None:
        n_chan = len(channels) if channels else 0
        where = f" across {n_chan} channel(s)" if n_chan else ""
        logger.info(
            f"No {event_type} events were detected{where}, so there are no "
            f"parameters to measure. Wrote a header-only CSV at {csv_file}; "
            f"the import step will read it and add no rows.")
        if channels:
            logger.debug(f"Channels with no {event_type} events: "
                         f"{', '.join(str(c) for c in channels)}")
    return True


def normalize_subject(subject):
    """Put a subject identifier into the one canonical ``sub-`` form.

    Every subject-keyed table in ``neural_events.db`` (``analysed_time``,
    ``pac_coupling``, ``sleep_cycles``, ``stage_durations``) is joined on this
    string, so two spellings of one recording are two recordings as far as
    SQL is concerned. The directory-name and annotation-filename branches of
    :func:`derive_subject` have always produced the ``sub-`` form; a caller
    passing ``--subject 10sd`` on the command line produced a bare ``10sd``,
    and the two ended up in the same database as separate subjects. That made
    ``event_density(db)`` (which refuses to pick between subjects) raise
    forever, and silently broke every join to the PAC and cycle tables.

    Normalising here, at the single point every caller already goes through,
    is what keeps them identical.

    Parameters
    ----------
    subject : str or None
        Subject identifier in any spelling.

    Returns
    -------
    str or None
        ``subject`` with a ``sub-`` prefix added when absent, whitespace
        stripped. ``None`` and the empty string pass through unchanged, and
        the ``'unknown_subject'`` placeholder is left alone so it stays
        recognisable.

    Examples
    --------
    >>> normalize_subject('10sd')
    'sub-10sd'
    >>> normalize_subject('sub-10sd')
    'sub-10sd'
    >>> normalize_subject('unknown_subject')
    'unknown_subject'
    """
    if subject is None:
        return None
    s = str(subject).strip()
    if not s or s == 'unknown_subject' or s.startswith('sub-'):
        return s
    logger.info(
        "Subject '%s' normalised to 'sub-%s' so it matches the id every other "
        "entry point writes (derive_subject's directory/annotation branches "
        "and the PAC, cycle and stage-duration tables all use the 'sub-' "
        "form).", s, s)
    return f"sub-{s}"


def derive_subject(annotation_path=None, root_dir=None, explicit=None):
    """Resolve the subject identifier for a recording.

    A single, shared implementation of subject resolution so that every
    caller (detectors, PAC, the back-fill scripts, the GUI) keys the database
    the same way. Resolution order is: an explicit value, then a BIDS
    ``sub-XXXX`` token in the annotation XML filename, then the name of the
    recording's root directory.

    There is deliberately **no** whole-filename-stem fallback. Falling back to
    the stem makes the subject id a function of which XML the caller happened
    to point at, and a subject directory routinely holds more than one --
    e.g. ``MCI042_BL_clean_rebuilt.xml`` and
    ``MCI042_BL_clean_rebuilt_review-qc.xml`` would key one recording as two
    different subjects. Since ``subject`` is the primary key of
    ``sleep_cycles``, ``stage_durations`` and ``pac_coupling``, that silently
    splits one recording's rows in two. The directory name is stable across
    such variants, so a non-BIDS filename falls through to it.

    This function never raises. If nothing resolves it returns
    ``'unknown_subject'``, because losing a run to an exception in an id
    helper is worse than storing a placeholder that a human can spot.

    Parameters
    ----------
    annotation_path : str or None, optional
        Path to the Wonambi annotation XML. Only its basename is inspected,
        and only for a ``sub-XXXX`` token; the file need not exist. A filename
        without that token contributes nothing and resolution moves on to
        ``root_dir``.
    root_dir : str or None, optional
        Recording/subject root directory. Its basename is used when the
        annotation filename carries no ``sub-`` token; a ``sub-`` prefix is
        added when absent.
    explicit : str or None, optional
        Caller-supplied subject id. Any truthy value short-circuits the
        search. It is returned stripped and normalised through
        :func:`normalize_subject`, so ``'10sd'`` and ``'sub-10sd'`` both key
        the database as ``'sub-10sd'`` -- a command-line ``--subject 10sd``
        and the GUI's derived id must not become two subjects.

    Returns
    -------
    str
        The resolved subject identifier, e.g. ``'sub-10sd'``.

    Examples
    --------
    >>> derive_subject(explicit='sub-10sd')
    'sub-10sd'
    >>> derive_subject(explicit='10sd')     # normalised, not two subjects
    'sub-10sd'
    >>> derive_subject(annotation_path='/data/w/sub-10sd_ses-1_eeg.xml')
    'sub-10sd'
    >>> derive_subject(root_dir='/data/10sd/')
    'sub-10sd'
    >>> # Non-BIDS filename: the directory decides, so both XMLs in one
    >>> # subject folder resolve to the same id.
    >>> derive_subject(annotation_path='/d/MCI042_BL/MCI042_BL_review-qc.xml',
    ...                root_dir='/d/MCI042_BL')
    'sub-MCI042_BL'
    """
    try:
        if explicit is not None and str(explicit).strip():
            subject = normalize_subject(str(explicit).strip())
            logger.info(f"Subject '{subject}' resolved from: explicit argument")
            return subject

        if annotation_path:
            stem = os.path.basename(str(annotation_path))
            match = SUBJECT_RE.search(stem)
            if match:
                subject = match.group(0)
                logger.info(
                    f"Subject '{subject}' resolved from: annotation filename "
                    f"({stem})")
                return subject
            logger.debug(
                f"No 'sub-' token in annotation filename ({stem}); falling "
                f"back to the root directory name")

        if root_dir:
            folder = os.path.basename(str(root_dir).rstrip(os.sep))
            if folder:
                subject = folder if folder.startswith("sub-") else f"sub-{folder}"
                logger.info(
                    f"Subject '{subject}' resolved from: root directory name "
                    f"({folder})")
                return subject
    except Exception as e:  # never let an id helper break a detection run
        logger.warning(f"derive_subject failed ({e}); using 'unknown_subject'")
        return 'unknown_subject'

    logger.warning(
        "derive_subject: no explicit id, annotation path or root directory "
        "given; using 'unknown_subject'")
    return 'unknown_subject'



def process_events_parallel(events, data_source, window_size=5, n_workers=4, func=None):
    """
    Process EEG events in parallel
    
    Parameters
    ----------
    events : list of dict
        List of events with at least 'start_time' key
    data_source : LargeDataset or str
        Large dataset object or path to data file
    window_size : float
        Window size around event in seconds
    n_workers : int
        Number of parallel workers
    func : callable or None
        Function to apply to each event data, if None just return the data
        
    Returns
    -------
    results : list
        List of processed event data
    """
    from .dataset import LargeDataset
    
    # Initialize data source if needed
    if isinstance(data_source, str):
        data = LargeDataset(data_source)
    else:
        data = data_source
    
    def process_single_event(event):
        # Load data around event
        start = max(0, event['start_time'] - window_size/2)
        end = start + window_size
        event_data = data.read_data(begtime=start, endtime=end)
        
        # Apply custom function if provided
        result = {
            'event_id': event.get('id', None),
            'start_time': event['start_time'],
            'data': event_data,
        }
        
        if func is not None:
            result['analysis'] = func(event_data, event)
            
        return result
    
    # Process events in parallel
    with ProcessPoolExecutor(max_workers=n_workers) as executor:
        results = list(executor.map(process_single_event, events))
    
    return results



def explore_eeglab_structure(filename):
    """
    Utility to explore the structure of an EEGLAB file
    
    Parameters
    ----------
    filename : str
        Path to EEGLAB .set file
    
    Returns
    -------
    structure : dict
        Dictionary representation of EEGLAB file structure
    """
    import scipy.io
    import numpy as np
    
    try:
        # Load the EEGLAB file
        eeglab_data = scipy.io.loadmat(filename, struct_as_record=False, squeeze_me=True)
        
        # Helper function to convert MATLAB structs to dictionaries
        def struct_to_dict(struct):
            if isinstance(struct, np.ndarray):
                return [struct_to_dict(s) for s in struct]
            
            if not hasattr(struct, '_fieldnames'):
                return struct
            
            result = {}
            for field in struct._fieldnames:
                value = getattr(struct, field)
                if hasattr(value, '_fieldnames'):
                    result[field] = struct_to_dict(value)
                elif isinstance(value, np.ndarray) and value.dtype.kind == 'O':
                    result[field] = struct_to_dict(value)
                else:
                    result[field] = value
            return result
        
        # Get the EEG structure: an 'EEG' variable, or top-level fields
        from .eeglab_io import find_eeg_struct
        eeg = find_eeg_struct(eeglab_data)
        if eeg is None:
            logger.warning("EEG structure not found in file")
            return eeglab_data
        if eeg is eeglab_data:
            return {k: struct_to_dict(v) for k, v in eeglab_data.items()
                    if not k.startswith('__')}
        return struct_to_dict(eeg)
    
    except Exception as e:
        logger.error(f"Error exploring EEGLAB file: {e}")
        return None

#: 10-5 row prefix -> scalp region, for prefixes that do not contain ``T``
#: (every prefix containing ``T`` is temporal). Rows run front to back
#: Fp, AF, F, FC, C, CP, P, PO, O, I with quarter rows between them; a label
#: goes to the nearest main row, and a label halfway between two rows (FC,
#: CP, PO) goes to the row nearer the vertex.
_REGION_BY_PREFIX = {
    'FP': 'frontal', 'AFP': 'frontal', 'AF': 'frontal', 'AFF': 'frontal',
    'F': 'frontal', 'NFP': 'frontal', 'FFC': 'frontal',
    'FC': 'central', 'FCC': 'central', 'C': 'central', 'CCP': 'central',
    'CP': 'central',
    'CPP': 'parietal', 'P': 'parietal', 'PPO': 'parietal', 'PO': 'parietal',
    'POO': 'occipital', 'O': 'occipital', 'OI': 'occipital', 'I': 'occipital',
    'OCB': 'occipital',
    'CB': 'neck',
}

_LABEL_10_5 = re.compile(r'^([A-Z]+?)(Z|\d+)H?$')


def region_from_label(label):
    """Coarse scalp region of a 10-20 / 10-5 electrode label.

    Parameters
    ----------
    label : str or None
        Channel label as loaded, e.g. ``'FC3'``, ``'FFt9h'``, ``'EEG C3-M2'``.

    Returns
    -------
    str
        One of ``'frontal'``, ``'central'``, ``'parietal'``, ``'temporal'``,
        ``'occipital'``, ``'neck'`` or ``'other'``.

    Notes
    -----
    A leading ``'EEG '`` is dropped and only the part before the first ``-``
    is used, so EDF-style bipolar names read as their first electrode. The
    label is upper-cased and matched against ``<row prefix><number or Z>``
    with an optional trailing ``h`` (10-5 half positions). Any prefix
    containing ``T`` is temporal; the others are looked up in the row table
    (cerebellar ``Cb`` is ``'neck'``, ``OCb`` is occipital). Mastoid and
    earlobe sites (``M1``, ``A2``), ``Nz``, EGI ``E<n>`` labels, non-EEG
    channels and anything unparseable give ``'other'``. For EGI nets use
    :func:`region_map`, which sees the whole channel set and applies the
    HydroCel GSN 256 table when the set shows that net.
    """
    if label is None:
        return 'other'
    text = str(label).strip()
    if text[:4].upper() == 'EEG ':
        text = text[4:].strip()
    text = text.split('-', 1)[0].strip().upper()
    match = _LABEL_10_5.match(text)
    if not match:
        return 'other'
    prefix = match.group(1)
    if 'T' in prefix:
        return 'temporal'
    return _REGION_BY_PREFIX.get(prefix, 'other')


_EGI_LABEL = re.compile(r'^E(\d+)$')

#: Montage names :func:`region_map` accepts besides ``'auto'``.
REGION_MONTAGES = ('10-20', 'egi256')


def _clean_label(label):
    """Label as :func:`region_from_label` reads it (upper case, no ``EEG ``)."""
    text = str(label).strip()
    if text[:4].upper() == 'EEG ':
        text = text[4:].strip()
    return text.split('-', 1)[0].strip().upper()


def _egi_number(label):
    """Electrode number of an EGI ``E<n>`` label, else ``None``."""
    if label is None:
        return None
    match = _EGI_LABEL.match(_clean_label(label))
    return int(match.group(1)) if match else None


def detect_montage(channels, recording_channels=None):
    """Name the electrode net a channel set comes from, as far as regions go.

    Parameters
    ----------
    channels : iterable of str
        Every channel label of the recording (or of the detection scope).
        Pass the whole set: one EGI label alone does not tell the net.
    recording_channels : iterable of str or None, optional
        Every channel label of the whole recording, when ``channels`` is
        only part of it (a run on E85, E110 and E111 of a 256 net does not
        tell the net by itself). When given and it names the HydroCel GSN
        256 net, that decides; otherwise (``None``, 10-20 names, or another
        EGI net) the result is that of ``channels`` alone, as before.

    Returns
    -------
    str or None
        ``'egi256'`` when the set holds an ``E<n>`` label with
        ``129 < n <= 257`` and none above 257 (EGI HydroCel GSN 256);
        ``'egi_unknown'`` when it holds ``E<n>`` labels of another net
        (64/128 nets number E1..E65 / E1..E129, which the 256 table does not
        fit); ``None`` when there are no ``E<n>`` labels (10-20 / 10-5 names).
    """
    if recording_channels is not None and detect_montage(
            list(recording_channels)) == 'egi256':
        return 'egi256'
    numbers = [n for n in (_egi_number(c) for c in channels) if n is not None]
    if not numbers:
        return None
    top = max(numbers)
    if 129 < top <= 257:
        return 'egi256'
    return 'egi_unknown'


def region_map(channels, montage='auto', recording_channels=None):
    """Scalp region of every channel of a recording.

    Parameters
    ----------
    channels : iterable of str
        Every channel label of the recording, or at least of the detection
        scope. The whole set decides the net (see :func:`detect_montage`).
    montage : {'auto', '10-20', 'egi256'}, optional
        ``'auto'`` (default) uses :func:`detect_montage`; ``'egi256'`` forces
        the HydroCel GSN 256 table; ``'10-20'`` uses
        :func:`region_from_label` for every label.
    recording_channels : iterable of str or None, optional
        Every channel label of the whole recording, passed to
        :func:`detect_montage` under ``montage='auto'`` so that part of a
        HydroCel GSN 256 net maps with the 256 table. Only ``channels`` are
        mapped. Ignored when ``montage`` is given explicitly. Default
        ``None`` decides from ``channels`` alone.

    Returns
    -------
    dict
        ``{channel: region}`` for each distinct channel as given, with region
        one of ``'frontal'``, ``'central'``, ``'parietal'``, ``'temporal'``,
        ``'occipital'``, ``'neck'`` or ``'other'``.

    Raises
    ------
    ValueError
        Unknown ``montage``.

    Notes
    -----
    On a HydroCel GSN 256 net, ``E1``..``E257`` take the fixed table in
    :mod:`turtlewave_hdEEG._egi256_regions`: named 10-10 sites by their name,
    other sites by the nearest named site, and the face, cheek and neck
    sites below the T9/T10/P9/P10 ring (83 of E1..E256, plus Nz) as
    ``'other'``. Labels that are not ``E<n>`` (``Cz``, ``VREF``, ``ECG``) and
    numbers outside the table fall back to :func:`region_from_label`.
    Every other set (including ``'egi_unknown'`` nets) uses
    :func:`region_from_label`, so EGI 64/128 labels stay ``'other'``.
    """
    channels = list(dict.fromkeys(channels))
    if montage == 'auto':
        montage = detect_montage(channels,
                                 recording_channels=recording_channels)
    elif montage not in REGION_MONTAGES:
        raise ValueError(f"montage must be 'auto' or one of {REGION_MONTAGES}, "
                         f"got {montage!r}")
    table = {}
    if montage == 'egi256':
        from ._egi256_regions import EGI256_REGIONS as table
    out = {}
    for chan in channels:
        number = _egi_number(chan)
        out[chan] = (table[number] if number in table
                     else region_from_label(chan))
    return out

def interpolated_channels(header, channels=None):
    """The selected channels the recording marks as interpolated.

    Parameters
    ----------
    header : dict or None
        A dataset header, as set by
        :func:`turtlewave_hdEEG.eeglab_io.open_dataset`. Its
        ``interp_channels`` key (list of str) names the channels whose signal
        the cleaning pipeline reconstructed from neighbours; a missing key,
        ``None`` or a header without it means none.
    channels : iterable of str or None, optional
        The selected channels. ``None`` (default) selects every channel.

    Returns
    -------
    list of str
        The interpolated channels among ``channels``, each once, in file
        order (the order of ``header['chan_name']``); a selected name absent
        from ``chan_name`` follows in selection order. ``[]`` when none.
    """
    if not header:
        return []
    interp = set(str(c) for c in (header.get('interp_channels') or []))
    if not interp:
        return []
    file_order = [str(c) for c in (header.get('chan_name') or [])]
    if channels is None:
        selected = list(file_order) or sorted(interp)
    else:
        selected = [str(channels)] if isinstance(channels, str) else \
            [str(c) for c in channels]
    wanted = set(selected) & interp
    ordered = [c for c in file_order if c in wanted]
    seen = set(ordered)
    for c in selected:
        if c in wanted and c not in seen:
            ordered.append(c)
            seen.add(c)
    return ordered


def warn_interpolated_channels(dataset, channels, logger_=None):
    """Log one WARNING naming the selected channels that are interpolated.

    Called once per run by each detector and by PAC, right after the channel
    list is resolved, so a density or coupling value computed on a channel
    whose signal was reconstructed from its neighbours is never silent.

    Parameters
    ----------
    dataset : object or None
        Anything with a ``header`` dict (a Wonambi ``Dataset``).
    channels : iterable of str or None
        The run's selected channels. ``None`` logs nothing.
    logger_ : logging.Logger or None, optional
        Where to log; default this module's logger.

    Returns
    -------
    list of str
        :func:`interpolated_channels` for the selection (``[]`` when none,
        when ``channels`` is ``None`` or when the dataset has no header).
    """
    if channels is None:
        return []
    if isinstance(channels, str):
        channels = [channels]
    channels = list(channels)
    header = getattr(dataset, 'header', None)
    found = interpolated_channels(header if isinstance(header, dict) else None,
                                  channels)
    if found:
        (logger_ or logger).warning(
            "%d of %d selected channels are interpolated in the file "
            "(signal reconstructed from neighbours): %s",
            len(found), len(channels), ', '.join(found))
    return found


def _merge_intervals(intervals):
    """Merge overlapping/adjacent ``(start, end)`` spans into disjoint sorted spans.

    Parameters
    ----------
    intervals : iterable of (float, float)
        Spans in seconds. Zero-length or inverted spans (``end <= start``) are
        dropped.

    Returns
    -------
    list of (float, float)
        Sorted, non-overlapping spans. Touching spans (``start == prev_end``)
        are merged so adjacent reviewer marks are never double-counted.
    """
    spans = []
    for s, e in intervals:
        s = float(s)
        e = float(e)
        if e > s:
            spans.append((s, e))
    if not spans:
        return []
    spans.sort()
    merged = [spans[0]]
    for s, e in spans[1:]:
        ls, le = merged[-1]
        if s <= le:
            merged[-1] = (ls, max(le, e))
        else:
            merged.append((s, e))
    return merged


def _subtract_spans(segments, cut_spans, min_dur):
    """Remove ``cut_spans`` from ``segments``, dropping sub-``min_dur`` remnants.

    Interval difference that mirrors :func:`wonambi.trans.reject.remove_artf_evts`:
    a fragment surviving a cut is kept only if it is at least ``min_dur`` long, so
    the extra-interval denominator obeys the same minimum-segment floor as the
    detector's own artefact subtraction.

    Parameters
    ----------
    segments : list of (float, float)
        Clean sub-spans (already in-stage, in-epoch, annotation-artefact-free).
    cut_spans : list of (float, float)
        Merged, sorted spans to remove (from :func:`_merge_intervals`).
    min_dur : float
        Minimum surviving fragment length in seconds; shorter fragments are
        dropped, matching ``remove_artf_evts``.

    Returns
    -------
    list of (float, float)
        Segments with ``cut_spans`` removed. Portions of a cut span lying
        outside every segment (e.g. outside the stage/epoch) subtract nothing,
        because only the overlap with a segment is ever removed.
    """
    if not cut_spans:
        return segments
    result = []
    for s, e in segments:
        s = float(s)
        e = float(e)
        cursor = s
        for cs, ce in cut_spans:
            if ce <= cursor or cs >= e:
                continue
            lo = max(cs, cursor)
            if lo - cursor >= min_dur:
                result.append((cursor, lo))
            cursor = min(ce, e)
            if cursor >= e:
                break
        if e - cursor >= min_dur:
            result.append((cursor, e))
    return result


def _drop_inverted_spans(times):
    """Drop spans that end at or before they start, reporting how many.

    Guards the denominator against Wonambi's
    :func:`wonambi.trans.select.get_times`, which clips every epoch end to
    ``annot.last_second`` (``min(e['end'], last)``). An epoch scored *past* the
    annotation's declared ``last_second`` therefore comes back as
    ``(start, last)`` with ``last < start``: a span with a negative length. Summed
    naively it *subtracts* time from the analysed total, which has no defensible
    interpretation.

    Parameters
    ----------
    times : iterable of (float, float)
        Spans in seconds, as returned in a ``get_times`` bundle's ``'times'``.

    Returns
    -------
    kept : list of (float, float)
        Spans with ``end > start``, order preserved.
    n_inverted : int
        Number of spans dropped with ``end < start`` (genuinely negative
        length; these are the data-integrity signal). Zero-length spans
        (``end == start``) are dropped too but not counted, since they
        contribute nothing either way and are not evidence of a defect.
    worst_gap : float
        Largest ``start - end`` among the inverted spans, in seconds. A lower
        bound on how far the annotation's epochs overrun ``last_second`` (it
        misses the epoch's own length, which the clipping destroyed); used only
        as a fallback when the annotation's epoch list cannot be read.
    """
    kept = []
    n_inverted = 0
    worst_gap = 0.0
    for s, e in times:
        s = float(s)
        e = float(e)
        if e > s:
            kept.append((s, e))
        elif e < s:
            n_inverted += 1
            worst_gap = max(worst_gap, s - e)
    return kept, n_inverted, worst_gap


def _annotation_overrun(annotations, fallback=0.0):
    """How far the scored epochs overrun the annotation's ``last_second``.

    Parameters
    ----------
    annotations : instance of wonambi Annotations (or wrapper)
        Scoring source; must expose ``last_second`` and ``get_epochs``.
    fallback : float, optional
        Overshoot to report when the epoch list or ``last_second`` cannot be
        read (e.g. a stub annotation object). Default ``0.0``.

    Returns
    -------
    last_second : float or None
        The annotation's declared recording end, or ``None`` if unreadable.
    overshoot : float
        ``max(epoch_end) - last_second`` over epochs ending after
        ``last_second``, or ``fallback`` if none do / the lookup fails.
    """
    try:
        last = float(annotations.last_second)
    except Exception:
        return None, fallback
    try:
        ends = [float(ep['end']) for ep in annotations.get_epochs()]
    except Exception:
        return last, fallback
    over = [e - last for e in ends if e > last]
    return last, (max(over) if over else fallback)


def compute_analysed_seconds(annotations, stage, chan=None,
                             reject_types=DEFAULT_REJECT_TYPES,
                             s_freq=None, epoch_len=30,
                             extra_artefact_intervals=None, logger_=None,
                             cycle=None):
    """Compute the artefact-free in-stage time actually fed to a detector.

    This reproduces the segmentation that Wonambi's :func:`wonambi.trans.select.fetch`
    performs during detection, so that an event-density denominator equals the
    exact clean time the detector pooled rather than the (larger) sum of all
    scored epochs of the stage.

    The computation is two steps, mirroring ``fetch`` with
    ``reject_epoch=True, reject_artf=reject_types``:

    1. Select the in-stage epoch spans, dropping epochs whose quality is not
       ``'Good'`` (i.e. ``'Poor'`` / staged ``'Artefact'``). This uses
       :func:`wonambi.trans.select.get_times` with ``exclude=True``.
    2. Subtract, at sample resolution, the seconds overlapped by any event whose
       type is in ``reject_types`` (default :data:`DEFAULT_REJECT_TYPES`), using
       :func:`wonambi.trans.reject.remove_artf_evts`. A 2 s artefact inside a
       30 s epoch removes 2 s, not the whole epoch.

    Epoch spans that ``get_times`` clipped into negative length (see Notes) are
    dropped before either step and reported once per call at WARNING level.

    Parameters
    ----------
    annotations : instance of wonambi Annotations (or XLAnnotations/CustomAnnotations)
        Scoring source. Must expose ``get_epochs``, ``get_events`` and
        ``last_second`` (the same object handed to ``fetch`` during detection).
    stage : str
        A single sleep stage label (e.g. ``'NREM2'``). For combined stages,
        call this helper once per stage and sum the returned clean seconds;
        summing per-stage clean time avoids double-counting shared spans.
    chan : str or None, optional
        Channel scope for artefact subtraction, passed straight to
        ``remove_artf_evts``. **Leave this ``None`` (the default) to match the
        detector**, which calls ``fetch`` with no ``chan_full`` and therefore
        subtracts artefacts marked on any channel. Passing a channel name does
        NOT give a clean per-channel denominator with Wonambi's current
        matching (see Notes) and will silently under-subtract, so it is exposed
        only for a future per-channel detection path.
    reject_types : sequence of str or None, optional
        Event types to subtract. Must match what the detection run excluded
        (resolve both through :func:`resolve_reject_types`). Default
        :data:`DEFAULT_REJECT_TYPES` (``Artefact`` only from 4.8). If
        ``None`` or empty, no artefact seconds
        are subtracted (only epoch-quality exclusion is applied).
    s_freq : float or None, optional
        Sampling frequency, used only to set the two-sample minimum-segment
        floor (``2 / s_freq``) exactly as ``fetch`` does, so sub-segments too
        short to yield a valid window are dropped identically. If ``None``,
        Wonambi's ``remove_artf_evts`` default floor of ``0.1`` s is used
        (matching the function's own default) rather than 0, so parity holds
        when the sampling rate is unavailable.
    epoch_len : float, optional
        Nominal epoch length in seconds. Accepted for signature symmetry with
        callers/GUI; epoch spans are taken from the annotations directly, so
        this value is not used to fabricate durations. Default ``30``.
    extra_artefact_intervals : iterable of (float, float) or None, optional
        Additional artefact spans in seconds (``(start_sec, end_sec)``) to treat
        as artefact on top of the annotation's ``reject_types`` events. Intended
        for the review GUI, which must subtract the reviewer's LIVE artefact
        marks (held in the ``qc_artefact_intervals`` DB table, not yet exported
        to the annotation) so marking an epoch immediately shrinks that stage's
        analysed time. The spans are unioned with the annotation's reject spans
        before subtraction (overlaps with an existing annotation artefact are NOT
        double-subtracted), clipped to the in-stage, in-epoch time (a span
        straddling an epoch boundary removes only its in-stage portion; a span
        outside every scored epoch of ``stage`` removes nothing), and merged with
        one another so overlapping/adjacent marks are not double-counted. The
        same ``min_dur`` floor as the annotation subtraction is applied to
        surviving fragments. ``None`` or empty reproduces the export-path
        behaviour exactly (no extra subtraction). Default ``None``.
    logger_ : logging.Logger or None, optional
        Logger for the annotation-inconsistency warning (see Notes), so it
        lands in the calling processor's log file alongside the density
        messages. ``None`` (default) uses this module's
        ``turtlewave_hdEEG.utils`` logger. Passing ``None`` never silences the
        warning: a data-integrity condition is always reported somewhere.
    cycle : (float, float) or None, optional
        Restrict to epochs wholly inside ``[start, end]`` seconds (Wonambi
        ``get_times(cycle=...)`` containment), e.g. one sleep cycle's span on
        the file's time base. Bounds should sit on epoch edges, otherwise the
        epoch they cut is left out. Artefact spans, including
        ``extra_artefact_intervals``, are subtracted only from the kept
        epochs, so they are clipped to the cycle. ``None`` (default) is the
        whole recording.

    Returns
    -------
    analysed_seconds : float
        Artefact-free in-stage time in seconds (the density denominator, ×60
        for minutes). ``0.0`` when the stage has no Good epochs or is fully
        covered by artefact.
    artefact_seconds_excluded : float
        In-stage Good seconds removed by artefact/arousal subtraction
        (``in_stage_good_seconds - analysed_seconds``). Emitted for provenance.

    Notes
    -----
    **Epochs scored past ``last_second``.** ``get_times`` clips every epoch end
    to ``annot.last_second`` (``min(e['end'], last)``), so an epoch scored
    beyond the annotation's declared recording end comes back as
    ``(start, last)`` with ``last < start`` -- a span of negative length.
    Such spans are dropped here (they contribute zero), and the condition is
    logged once per call at WARNING with the count and the worst overrun in
    seconds, because it means the annotation's ``last_second`` disagrees with
    its own scored epochs.

    Not guarding this is not a small systematic offset. Downstream,
    ``remove_artf_evts`` returns ``times`` untouched when the file contains no
    matching reject event in range, but rebuilds the span list under a
    ``min_dur`` floor (which discards negative-length spans) when it does. So
    the pre-guard denominator was computed by a different rule depending on
    whether the file happened to contain a matching artefact/arousal event --
    silent, per-file, and invisible in the exported numbers.

    With ``chan=None`` this returns exactly the seconds the detector pooled
    (verified against :func:`wonambi.trans.select.fetch` with
    ``reject_epoch=True, reject_artf=reject_types``), because detection also
    passes no ``chan_full`` and so removes artefacts channel-globally. The
    resulting density is per-channel only through its numerator (per-channel
    event counts); the denominator is shared across channels, which is correct
    since the detector fed every channel the same channel-global clean time.

    A true per-channel denominator is not available from Wonambi's
    ``remove_artf_evts`` as-is: it joins ``(chan, '')`` into the string
    ``'chan, '`` and matches only events whose ``event_chan`` equals that
    literal string, so a channel-global (``''``) artefact is skipped and a
    single-channel mark (``'chan'``) does not match either. Making per-channel
    denominators meaningful requires detection to fetch per channel
    (``chan_full=[chan]``) and a matching artefact-marking convention; that is
    out of scope here and tracked as a follow-up.

    This never raises on empty input and never divides; callers guard the
    division (``analysed_seconds == 0`` -> density 0).
    """
    from wonambi.trans.select import get_times
    from wonambi.trans.reject import remove_artf_evts

    # Step 1: in-stage Good epochs (exclude=True mirrors reject_epoch=True).
    try:
        bundles = get_times(annotations, evt_type=None, stage=[stage],
                            cycle=None if cycle is None
                            else [(float(cycle[0]), float(cycle[1]))],
                            chan=None, exclude=True)
    except Exception:
        return 0.0, 0.0

    if not bundles:
        return 0.0, 0.0

    # Two-sample floor, identical to fetch()'s two_sample_dur. When s_freq is
    # unknown, fall back to remove_artf_evts's own default (0.1 s), not 0, so
    # byte-parity with a fetch()/remove_artf_evts run using that default holds.
    if s_freq and s_freq > 0:
        min_dur = 2.0 / float(s_freq)
    else:
        min_dur = 0.1

    reject_list = [str(r) for r in reject_types] if reject_types else None

    # Reviewer's LIVE artefact marks: merge into disjoint spans once, then remove
    # from each bundle's already-artefact-free segments. Subtracting from the
    # post-`remove_artf_evts` segments (rather than the raw epoch times) makes the
    # union with annotation artefacts implicit: a region an annotation artefact
    # already removed is absent from `kept`, so an overlapping extra span removes
    # nothing there -- no double subtraction.
    extra_spans = _merge_intervals(extra_artefact_intervals) \
        if extra_artefact_intervals else []

    in_stage_seconds = 0.0
    clean_seconds = 0.0
    n_inverted = 0
    worst_gap = 0.0
    for bund in bundles:
        times = bund.get('times') or []
        # Drop epoch spans that get_times clipped into negative length before
        # any arithmetic: a negative duration must contribute zero, never
        # subtract from the analysed total. Must precede remove_artf_evts,
        # which drops them only when the file happens to contain a matching
        # reject event (its rebuild path applies a min_dur floor) and passes
        # them straight through when it does not -- so without this guard the
        # denominator is computed by a different rule per file.
        times, n_bad, gap = _drop_inverted_spans(times)
        n_inverted += n_bad
        worst_gap = max(worst_gap, gap)
        if not times:
            continue
        in_stage_seconds += sum(float(e) - float(s) for s, e in times)

        if reject_list:
            kept = remove_artf_evts(times, annotations, chan=chan,
                                    name=reject_list, min_dur=min_dur)
        else:
            kept = times
        if extra_spans:
            kept = _subtract_spans(kept, extra_spans, min_dur)
        clean_seconds += sum(float(e) - float(s) for s, e in kept)

    if n_inverted:
        # One line per call, not per span: the count and the worst overshoot
        # say everything a user needs to go and fix the annotation.
        last_second, overshoot = _annotation_overrun(annotations,
                                                     fallback=worst_gap)
        (logger_ or logger).warning(
            "Annotation is inconsistent: %d scored %s epoch span(s) lie past "
            "the annotation's declared recording end (last_second=%s), which "
            "the scored epochs overrun by up to %.1f s. Those spans are "
            "counted as zero analysed time (they cannot be analysed -- there "
            "is no signal declared there), so this stage's density "
            "denominator covers only the epochs inside last_second. Check "
            "that last_second matches the recording length and that the "
            "trailing epochs are really scored data.",
            n_inverted, stage,
            'unknown' if last_second is None else f"{last_second:g}",
            overshoot)

    artefact_seconds_excluded = max(in_stage_seconds - clean_seconds, 0.0)
    return clean_seconds, artefact_seconds_excluded


class DensityDenominators:
    """Artefact-free density denominators shared by the event-density exporters.

    Bundles everything the spindle and slow-wave density exporters need to turn
    artefact-free time into density, so the computation lives in one place and
    cannot drift between processors:

    * per-stage artefact-free seconds/minutes (cached, channel-global);
    * the set of stages actually detected on (the density time base);
    * the whole-night artefact-free minutes summed over those detected stages
      (Wake excluded unless Wake was itself a detection stage);
    * a per-channel whole-night event count restricted to the detected stages.

    The denominator is channel-global (``chan=None``) on purpose: detection's
    ``fetch`` passes no ``chan_full`` and removes artefacts channel-globally, so
    this equals the exact clean time the detector pooled. Density is per-channel
    only through its numerator (per-channel event counts). See
    :func:`compute_analysed_seconds` for the parity details.

    Prefer :func:`build_density_denominators` to construct instances; it also
    resolves ``s_freq`` and emits the reject-type assumption warning.

    Parameters
    ----------
    annotations : instance of wonambi Annotations (or XLAnnotations/CustomAnnotations)
        Scoring source handed to the detector.
    s_freq : float or None
        Sampling frequency for the two-sample minimum-segment floor.
    reject_types : list of str
        Event types subtracted from the denominator (e.g. ``['Artefact', 'Arousal']``).
        Must mirror what the detection run excluded.
    stage_list : list of str or None
        The requested detection stage(s). When ``None``, the detected stages are
        taken from ``stages_present`` instead.
    stages_present : iterable of str
        Stages present in the loaded events; used as the detected-stage fallback
        when ``stage_list`` is ``None``.
    epoch_len : float, optional
        Nominal epoch length in seconds, forwarded to
        :func:`compute_analysed_seconds`. Default ``30``.
    extra_artefact_intervals : iterable of (float, float) or None, optional
        Extra artefact spans in seconds forwarded unchanged to
        :func:`compute_analysed_seconds` for every stage (per-stage and
        whole-night), so the review GUI's live artefact marks shrink both the
        per-stage and whole-night denominators consistently. ``None`` (the
        export-path default) reproduces the annotation-only denominators.
        Default ``None``.
    logger_ : logging.Logger or None, optional
        Logger forwarded to :func:`compute_analysed_seconds` for its
        annotation-inconsistency warning, so that warning reaches the calling
        processor's log file rather than only stderr. ``None`` (default) uses
        the ``turtlewave_hdEEG.utils`` module logger. Default ``None``.

    Attributes
    ----------
    reject_types : list of str
        The reject types used (for provenance).
    detected_stage_set : set of str
        Individual stages that define the whole-night time base.
    whole_night_analysed_min : float
        Artefact-free minutes summed over ``detected_stage_set``.
    """

    def __init__(self, annotations, s_freq, reject_types, stage_list,
                 stages_present, epoch_len=30, extra_artefact_intervals=None,
                 logger_=None):
        self._annot = annotations
        self._s_freq = s_freq
        self._epoch_len = epoch_len
        self._logger = logger_
        self.reject_types = list(reject_types) if reject_types else []
        # Fixed for this instance, so the per-stage cache stays valid.
        self._extra_artefact_intervals = (list(extra_artefact_intervals)
                                          if extra_artefact_intervals else None)
        self._cache = {}

        # Detected stages define the density time base. Prefer the requested
        # stage(s); else fall back to the stages present in the events. Wake
        # appears here only if it was itself a detection stage, so it is
        # excluded from whole-night unless detected (no special-casing needed).
        if stage_list is None:
            self.detected_stage_set = set(str(s) for s in stages_present)
        else:
            self.detected_stage_set = set(str(s) for s in stage_list)

        wn_sec = 0.0
        for stg in self.detected_stage_set:
            wn_sec += self.analysed_seconds(stg)[0]
        self.whole_night_analysed_min = wn_sec / 60.0

    def analysed_seconds(self, stage):
        """Return ``(clean_seconds, artefact_seconds_excluded)`` for one stage.

        Cached per stage; the denominator is channel-global by design.

        Parameters
        ----------
        stage : str
            A single sleep stage label.

        Returns
        -------
        tuple of float
            ``(clean_seconds, artefact_seconds_excluded)``.
        """
        key = str(stage)
        if key not in self._cache:
            self._cache[key] = compute_analysed_seconds(
                self._annot, key, chan=None, reject_types=self.reject_types,
                s_freq=self._s_freq, epoch_len=self._epoch_len,
                extra_artefact_intervals=self._extra_artefact_intervals,
                logger_=self._logger)
        return self._cache[key]

    def whole_night_count(self, chan_events):
        """Count a channel's events that fall in the detected stages.

        Restricting to the detected stages keeps the whole-night numerator on
        the same time base as :attr:`whole_night_analysed_min`.

        Parameters
        ----------
        chan_events : list of dict
            Detected events for one channel. Each has a ``'stage'``, which may
            be a single label, a list of labels, or -- from 4.3 -- the run's
            joint stage token (``'NREM2NREM3'``). The token is split into its
            components before the comparison; comparing it whole would
            intersect nothing and report every channel's whole-night count as
            zero.

        Returns
        -------
        int
            Number of events whose stage(s) intersect the detected stages.
        """
        from .dbwrite import stage_components
        n = 0
        for ev in chan_events:
            st = ev.get('stage')
            st = st if isinstance(st, (list, tuple)) else [st]
            components = [c for value in st if value is not None
                          for c in stage_components(str(value))]
            if self.detected_stage_set.intersection(components):
                n += 1
        return n


def build_density_denominators(annotations, dataset, reject_artifacts=None,
                               reject_arousals=None, stage_list=None,
                               stages_present=(),
                               logger=None, epoch_len=30,
                               extra_artefact_intervals=None,
                               reject_types=None):
    """Build a :class:`DensityDenominators` for the artefact-free denominator.

    Factors the shared setup out of the density exporters: it resolves the
    reject set through :func:`resolve_reject_types`, resolves ``s_freq`` from
    the dataset header, and records which event types are subtracted from the
    denominator so that choice is never silent.

    All three rejection arguments accept ``None`` meaning "not specified by the
    caller". When none of them is given, :data:`DEFAULT_REJECT_TYPES` is assumed
    and a warning is logged, because an unspecified set that does not match the
    detection run gives a denominator covering the wrong amount of time.
    Passing ``reject_types`` (or either boolean) states that it matches the run
    and downgrades the message to an informational line.

    Parameters
    ----------
    annotations : instance of wonambi Annotations (or wrapper)
        Scoring source handed to the detector.
    dataset : instance of Dataset
        Used only to read ``header['s_freq']``; missing/failed lookups fall back
        to Wonambi's default minimum-segment floor.
    reject_artifacts : bool or None, optional
        Deprecated shim: add/remove ``'Artefact'`` from ``reject_types``. Must
        match the detection run. Default ``None`` (leave as ``reject_types``
        determined).
    reject_arousals : bool or None, optional
        Deprecated shim for ``'Arousal'``; same semantics. Default ``None``.
    stage_list : list of str or None
        Requested detection stage(s); ``None`` means "use stages_present".
    stages_present : iterable of str
        Stages present in the loaded events (detected-stage fallback).
    logger : logging.Logger or None, optional
        Logger for the reject-type message, also forwarded to
        :func:`compute_analysed_seconds` so its annotation-inconsistency
        warning lands in the same log. If ``None``, the reject-type message is
        not emitted (the choice is still recorded in the returned object's
        ``reject_types``); the annotation-inconsistency warning is *not*
        suppressed, it falls back to the ``turtlewave_hdEEG.utils`` logger.
    epoch_len : float, optional
        Nominal epoch length in seconds. Default ``30``.
    extra_artefact_intervals : iterable of (float, float) or None, optional
        Extra artefact spans in seconds forwarded to the
        :class:`DensityDenominators`, so the review GUI's live artefact marks
        subtract from every per-stage and whole-night denominator. ``None`` (the
        export-path default) leaves the denominators annotation-only. Default
        ``None``.
    reject_types : str or iterable of str or None, optional
        The run's reject set, resolved through :func:`resolve_reject_types`.
        ``None`` (default) means unspecified; see above.

    Returns
    -------
    DensityDenominators
        Configured denominator helper.

    Notes
    -----
    The rejection settings are taken from this call, not read back from the
    detection run's stored settings, so they are only as correct as what the
    caller passes. If the run used a different ``reject_types``, pass the
    matching set here; otherwise the denominator subtracts a different amount
    of time from the one the detector actually analysed, and every density
    derived from it is biased.
    """
    assumed = (reject_types is None and reject_artifacts is None
               and reject_arousals is None)
    resolved = resolve_reject_types(reject_types, reject_artifacts,
                                    reject_arousals, logger_=logger)
    reject_types = list(resolved)

    s_freq = None
    try:
        s_freq = dataset.header['s_freq']
    except Exception:
        if logger is not None:
            logger.debug("Could not read s_freq from dataset header; artefact-free "
                         "time uses Wonambi's default 0.1 s min-segment floor.")

    if logger is not None:
        subtracted = " and ".join(reject_types) if reject_types else "nothing"
        if assumed:
            logger.warning(
                "Density denominator: no reject_types given, so the default "
                "set is assumed (%s) and that time is subtracted from the "
                "recording time each density is divided by. If your detection "
                "run used a different set, pass reject_types= to match it, "
                "otherwise the densities will be biased. The default changed "
                "in 4.8: runs made with 4.4 to 4.7 defaults excluded %s.",
                subtracted, ", ".join(PRE_4_8_DEFAULT_REJECT_TYPES))
        else:
            logger.info(
                "Density denominator: subtracting %s time from the recording "
                "time (reject_types as specified by the caller).", subtracted)

    return DensityDenominators(annotations, s_freq, reject_types, stage_list,
                               stages_present, epoch_len=epoch_len,
                               extra_artefact_intervals=extra_artefact_intervals,
                               logger_=logger)


def warn_csv_import_deprecated(what, logger_=None):
    """Emit the deprecation notice for the CSV -> database importers.

    Detection writes straight into ``neural_events.db``, so the
    JSON -> CSV -> import round-trip only exists for the legacy
    ``write_db=False`` path and for recovering historical files. Every
    filename round-trip in this pipeline has cost data at least once (the band
    token, the slashed method), which is why the route is going away.

    Both a :class:`DeprecationWarning` **and** a ``logger.warning`` are
    emitted: deprecation warnings are invisible by default and these users run
    scripts, not test suites.

    Parameters
    ----------
    what : str
        Name of the deprecated method, used in the message.
    logger_ : logging.Logger or None, optional
        Logger to warn on. ``None`` (default) uses the
        ``turtlewave_hdEEG.utils`` module logger.

    Returns
    -------
    None
    """
    import warnings
    msg = (
        f"{what} is deprecated and will be removed in 5.0. Detection writes "
        f"events straight into neural_events.db since 4.2, so this CSV import "
        f"step is only needed for the legacy write_db=False path and for "
        f"recovering historical CSV files. Run detection without "
        f"write_db=False (or without --legacy-json) and the events are already "
        f"in the database.")
    warnings.warn(msg, DeprecationWarning, stacklevel=3)
    (logger_ or logger).warning(msg)


def warn_density_csv_deprecated(what, logger_=None):
    """Emit the deprecation notice for the JSON-backed density exporters.

    Density now comes from the database
    (:func:`turtlewave_hdEEG.density.event_density`), whose denominator is the
    ``analysed_time`` row the detection run stored. The
    ``export_*_density_to_csv`` methods read per-channel JSON, which detection
    no longer writes unless it is run on the legacy ``write_db=False`` path.

    Both a :class:`DeprecationWarning` **and** a ``logger.warning`` are
    emitted: deprecation warnings are invisible by default, and these users
    run scripts rather than test suites, so a warnings-only notice would never
    be seen.

    Parameters
    ----------
    what : str
        Name of the deprecated method, used in the message.
    logger_ : logging.Logger or None, optional
        Logger to warn on. ``None`` (default) uses the
        ``turtlewave_hdEEG.utils`` module logger.

    Returns
    -------
    None
    """
    import warnings
    msg = (
        f"{what} is deprecated and will be removed in 5.0. It reads the "
        f"per-channel JSON files that detection no longer writes (the "
        f"database is the store of record since 4.2). Use "
        f"turtlewave_hdEEG.density.event_density(db_path, ...) instead, which "
        f"derives density from neural_events.db using the artefact-free "
        f"analysed_time denominator the detection run stored. This method "
        f"still works against a legacy JSON directory produced with "
        f"write_db=False.")
    warnings.warn(msg, DeprecationWarning, stacklevel=3)
    (logger_ or logger).warning(msg)


# Function to read channels from CSV file
def read_channels_from_csv(csv_file_path):
    channels = []
    try:
        with open(csv_file_path, 'r', encoding='utf-8') as csvfile:
            csv_reader = csv.reader(csvfile)
            for row in csv_reader:
                # Check if the first cell contains a channel name
                if row and row[0].strip():  # Only add non-empty values
                    channels.append(row[0].strip())
        
        logger.info(f"Found {len(channels)} channels in {csv_file_path}")
        logger.debug(f"Channels read from CSV: {channels}")

        return channels
    except Exception as e:
        logger.error(f"Error reading channel CSV {csv_file_path}: {e}")
        return None


#: Environment variable that makes ``import turtlewave_hdEEG`` call
#: :func:`quiet_wonambi_warnings` before it imports Wonambi (opt-in).
QUIET_WONAMBI_ENV = 'TURTLEWAVE_QUIET_WONAMBI'

_FOOOF_DEPRECATION = r'\s*The `fooof` package is being deprecated'
_NDIM_SCALAR_DEPRECATION = (r'Conversion of an array with ndim > 0 to a '
                            r'scalar is deprecated')


def quiet_wonambi_warnings():
    """Silence two harmless DeprecationWarnings of the pinned Wonambi 7.15.

    Neither can be fixed at source while ``wonambi==7.15`` and
    ``numpy==1.26.4`` stay pinned, and both are noise in a batch log:

    * ``fooof`` 1.1 announces its replacement by ``specparam`` when
      ``wonambi/widgets/analysis.py`` imports it, which happens on any
      ``import wonambi``. turtlewave never uses ``fooof``.
    * NumPy >= 1.25 warns "Conversion of an array with ndim > 0 to a scalar
      is deprecated" from ``wonambi/trans/analyze.py`` (``float(...)`` of a
      one-element array in ``event_params``), once per call site.

    Nothing else is silenced: the second filter matches that message in
    module ``wonambi.trans.analyze`` only, and warnings other than the
    ``fooof`` notice raised while ``fooof`` is imported here are re-issued.

    Returns
    -------
    None

    Notes
    -----
    ``fooof/__init__.py`` calls ``warnings.simplefilter('always')``
    immediately before it warns, so no filter installed beforehand (this
    function's, ``-W`` or ``PYTHONWARNINGS``) can stop that notice. The only
    way is to import ``fooof`` first inside ``warnings.catch_warnings``,
    which this function does when ``fooof`` is installed and not yet
    imported. That also undoes ``fooof``'s process-wide ``'always'`` filter,
    so Python's default warning policy stays in force (it is that blanket
    filter which makes the NumPy warning above print on every event).

    It therefore only prevents the ``fooof`` notice when called BEFORE the
    first ``import wonambi`` -- and ``import turtlewave_hdEEG`` imports
    Wonambi. A script gets that order by setting the environment variable
    :data:`QUIET_WONAMBI_ENV` to ``1`` before importing the package::

        import os
        os.environ.setdefault('TURTLEWAVE_QUIET_WONAMBI', '1')
        from turtlewave_hdEEG import ParalEvents

    Called after Wonambi is imported it still silences the NumPy warning
    (its filter is inserted in front of ``fooof``'s) but cannot take back a
    notice already printed. The library never calls it unless that variable
    is set, so a user's own warnings stay visible by default. Idempotent:
    repeated calls leave one copy of each filter.
    """
    import importlib.util
    import sys
    import warnings

    if 'fooof' not in sys.modules:
        try:
            installed = importlib.util.find_spec('fooof') is not None
        except (ImportError, ValueError):
            installed = False
        if installed:
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter('always')
                try:
                    import fooof  # noqa: F401
                except Exception:
                    # Wonambi guards the same import with ImportError; a
                    # broken fooof must not stop a detection script here.
                    pass
            for w in caught:
                if (issubclass(w.category, DeprecationWarning)
                        and re.match(_FOOOF_DEPRECATION, str(w.message))):
                    continue
                warnings.warn_explicit(w.message, w.category, w.filename,
                                       w.lineno)
    warnings.filterwarnings('ignore', message=_FOOOF_DEPRECATION,
                            category=DeprecationWarning)
    warnings.filterwarnings('ignore', message=_NDIM_SCALAR_DEPRECATION,
                            category=DeprecationWarning,
                            module=r'wonambi\.trans\.analyze')
