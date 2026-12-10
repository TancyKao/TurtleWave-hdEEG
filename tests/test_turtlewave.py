## test_turtlewave_updates.py

import os
import sys
import shutil
import sqlite3
import importlib
import tempfile
import pandas as pd
import numpy as np
from turtlewave_hdEEG.utils import read_channels_from_csv

# Force reload to ensure you're using the latest code
import turtlewave_hdEEG
importlib.reload(turtlewave_hdEEG)

# Failure counter for the try/except-wrapped tests below, which print
# "[FAIL] ..." instead of letting the AssertionError/Exception propagate.
# Without this the suite always exits 0 -- a printed [FAIL] was invisible to
# CI. Tests written without a try/except (the majority) already fail loudly:
# an uncaught AssertionError aborts the process with a non-zero exit code.
_FAILURES = 0


def _fail(msg):
    """Print a [FAIL] line and record it so __main__ can exit non-zero."""
    global _FAILURES
    _FAILURES += 1
    print(f"[FAIL] {msg}")


def test_utils_functions():
    """Test the utilities like read_channels_from_csv"""
    print("\n1. Testing utility functions:")
    
    # read_channels_from_csv's established convention (frontend/eeg_review_gui.py's
    # channels.csv writer, the example scripts) is a HEADERLESS CSV, one
    # channel name per row -- no 'channel'/'name' header token is skipped.
    with tempfile.NamedTemporaryFile(mode='w', suffix='.csv', delete=False) as temp_file:
        temp_file.write("E101\nE102\nE103\n")
        temp_csv_path = temp_file.name

    try:
        # Test read_channels_from_csv function
        channels = read_channels_from_csv(temp_csv_path)
        print(f"[ok] read_channels_from_csv returned {len(channels)} channels: {channels}")
        assert len(channels) == 3, "Should read 3 channels"
        assert "E101" in channels, "Should include E101"
    except Exception as e:
        _fail(f"Error in read_channels_from_csv: {e}")
    finally:
        # Clean up
        os.remove(temp_csv_path)

def test_custom_annotations():
    """Test the CustomAnnotations class functionality.

    ``CustomAnnotations.__init__`` requires an ``annot_file`` (it wraps
    ``wonambi.attr.Annotations``, which has no argument-less constructor), so
    this builds a real scored annotation XML via ``_synthetic_recording``
    rather than calling the class with no arguments.
    """
    print("\n2. Testing CustomAnnotations class:")

    tmp = tempfile.mkdtemp(prefix='tw_customannot_')
    try:
        _, wonb_annot = _synthetic_recording(tmp, ('NREM2', 'NREM2'))
        annot = turtlewave_hdEEG.CustomAnnotations(wonb_annot.xml_file)
        print("[ok] CustomAnnotations class can be instantiated with an "
              "annot_file")

        # List available methods to show what can be tested
        methods = [m for m in dir(annot) if not m.startswith('_') and callable(getattr(annot, m))]
        print(f"Available methods: {methods}")
    except Exception as e:
        _fail(f"Error initializing CustomAnnotations: {e}")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)

def test_paralevents_class():
    """Test the ParalEvents class functionality.

    ``ParalEvents.__init__`` requires a ``dataset`` (only ``annotations`` is
    optional), so this builds a real synthetic dataset via
    ``_synthetic_recording`` rather than calling the class with no arguments.
    """
    print("\n3. Testing ParalEvents class:")

    tmp = tempfile.mkdtemp(prefix='tw_paralevents_')
    try:
        dataset, annot = _synthetic_recording(tmp, ('NREM2', 'NREM2'))
        event_processor = turtlewave_hdEEG.ParalEvents(dataset, annot)
        print("[ok] ParalEvents class can be instantiated with dataset + "
              "annotations")

        # List the methods available in ParalEvents
        methods = [m for m in dir(event_processor) if not m.startswith('_') and callable(getattr(event_processor, m))]
        print(f"Available methods: {', '.join(methods)}")

        # Verify the presence of specific methods
        assert 'detect_spindles' in methods, "detect_spindles method should be available"
        assert 'export_spindle_parameters_to_csv' in methods, "export_spindle_parameters_to_csv should be available"
        assert 'export_spindle_density_to_csv' in methods, "export_spindle_density_to_csv should be available"
        print("[ok] All expected methods are available")
    except Exception as e:
        _fail(f"Error testing ParalEvents: {e}")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)

def test_largedataset_class():
    """Test the LargeDataset class functionality"""
    print("\n4. Testing LargeDataset class:")
    
    try:
        # Just check if the class exists and can be initialized
        dataset_class = getattr(turtlewave_hdEEG, 'LargeDataset')
        print("[ok] LargeDataset class exists")
        
        # Check initialization parameters
        import inspect
        params = inspect.signature(dataset_class.__init__).parameters
        print(f"LargeDataset init parameters: {list(params.keys())}")
        assert 'create_memmap' in params, "create_memmap parameter should exist"
        print("[ok] create_memmap parameter exists")
    except Exception as e:
        _fail(f"Error testing LargeDataset: {e}")

def test_xlannotations_class():
    """Test the XLAnnotations class functionality"""
    print("\n5. Testing XLAnnotations class:")
    
    try:
        # Just check if the class exists
        annotations_class = getattr(turtlewave_hdEEG, 'XLAnnotations')
        print("[ok] XLAnnotations class exists")
        
        # Check if it has a process_all method
        assert hasattr(annotations_class, 'process_all'), "process_all method should exist"
        print("[ok] process_all method exists")
    except Exception as e:
        _fail(f"Error testing XLAnnotations: {e}")


def test_improved_detect_spindle():
    """Test the ImprovedDetectSpindle class"""
    print("\n7. Testing ImprovedDetectSpindle class:")
    
    try:
        # Check if the class exists
        spindle_detector = turtlewave_hdEEG.ImprovedDetectSpindle
        print(f"[ok] ImprovedDetectSpindle class exists")
        
        # List methods to see what can be tested
        methods = [m for m in dir(spindle_detector) if not m.startswith('_') and callable(getattr(spindle_detector, m))]
        print(f"Available methods: {methods}")
    except Exception as e:
        _fail(f"Error testing ImprovedDetectSpindle: {e}")
        

def _make_chantime(sig, s_freq):
    """Wrap a 1-D signal in a single-trial, single-channel ChanTime.

    Parameters
    ----------
    sig : ndarray
        Signal for one channel, shape (n_samples,).
    s_freq : float
        Sampling frequency in Hz.

    Returns
    -------
    instance of wonambi.datatype.ChanTime
        One trial, one channel named 'Cz'.
    """
    from wonambi.datatype import ChanTime

    data = ChanTime()
    data.s_freq = s_freq
    data.axis['chan'] = np.empty(1, dtype='O')
    data.axis['time'] = np.empty(1, dtype='O')
    data.data = np.empty(1, dtype='O')
    data.axis['chan'][0] = np.array(['Cz'])
    data.axis['time'][0] = np.arange(len(sig)) / s_freq
    data.data[0] = np.asarray(sig, dtype='f')[None, :]
    return data


def _synthetic_slow_oscillation(s_freq=256.0, duration=600.0, freq=0.8,
                                jitter=0.7, seed=0):
    """Build an asymmetric slow oscillation for polarity testing.

    The wave has a sharp, large negative half-cycle and a broad, smaller
    positive half-cycle, so it is *not* symmetric under negation — a detector
    that genuinely inverts must return different events for the signal and
    its negation. Per-cycle amplitude jitter gives the relative-threshold
    methods (Ngo2015) a spread to threshold against.

    Parameters
    ----------
    s_freq : float
        Sampling frequency in Hz.
    duration : float
        Length of the signal in seconds.
    freq : float
        Slow-oscillation frequency in Hz.
    jitter : float
        Standard deviation of the per-cycle multiplicative amplitude jitter.
    seed : int
        Seed for the amplitude jitter and the additive noise.

    Returns
    -------
    ndarray
        Signal in microvolts, shape (n_samples,).
    """
    rng = np.random.default_rng(seed)
    n = int(duration * s_freq)
    phase = 2 * np.pi * freq * np.arange(n) / s_freq
    sine = np.sin(phase)
    base = (-np.abs(sine) ** 0.6 * (sine < 0) * 110.0
            + (sine > 0) * sine ** 2 * 60.0)
    cycle = (phase // (2 * np.pi)).astype(int)
    gain = 1.0 + jitter * rng.standard_normal(cycle.max() + 2)[cycle]
    return base * gain + rng.standard_normal(n) * 2.0


def test_slow_wave_polarity():
    """Polarity regression: polar='opposite' must invert exactly once.

    `ImprovedDetectSlowWave.invert` is Wonambi's own `DetectSlowWave.invert`,
    and every slow-wave method negates the signal itself
    (wonambi/detect/slowwave.py:192, :256, :322). If turtlewave inverts as
    well — in the detector's `__call__` or in the processor loop — the two
    cancel and polar='opposite' silently becomes polar='normal', producing
    confidently wrong events with no error. This asserts the two invariants
    that catch that:

    1. ``opposite(x)`` returns exactly the events of ``normal(-x)``.
    2. ``opposite(x)`` differs from ``normal(x)`` — i.e. inverting is not a
       no-op on a signal that is genuinely asymmetric.
    """
    print("\n8. Testing slow-wave / K-complex polarity handling:")

    from turtlewave_hdEEG.extensions import (ImprovedDetectSlowWave,
                                             ImprovedDetectKComplex)

    s_freq = 256.0
    sig = _synthetic_slow_oscillation(s_freq=s_freq)

    def starts(events):
        return [round(float(evt['start']), 6) for evt in events]

    cases = [(ImprovedDetectSlowWave, method, {}) for method in
             ('Massimini2004', 'AASM/Massimini2004', 'Ngo2015',
              'Staresina2015')]
    cases.append((ImprovedDetectKComplex, 'AASM/Massimini2004',
                  {'min_isolation': 1.0}))

    # Ngo2015 thresholds are relative to the mean event amplitude, so its
    # yield on a synthetic stimulus is not stable enough to assert a floor on;
    # its round-trip equality is still checked.
    needs_events = {'Massimini2004', 'AASM/Massimini2004', 'Staresina2015'}

    for cls, method, kwargs in cases:
        opposite = starts(cls(method=method, polar='opposite',
                              **kwargs)(_make_chantime(sig, s_freq)))
        negated = starts(cls(method=method, polar='normal',
                             **kwargs)(_make_chantime(-sig, s_freq)))
        normal = starts(cls(method=method, polar='normal',
                            **kwargs)(_make_chantime(sig, s_freq)))

        label = f"{cls.__name__.replace('ImprovedDetect', '')}/{method}"
        print(f"   {label:<28} opposite(x)={len(opposite):>4}  "
              f"normal(-x)={len(negated):>4}  normal(x)={len(normal):>4}")

        assert opposite == negated, (
            f"{label}: polar='opposite' on x must equal polar='normal' on -x, "
            f"got {len(opposite)} vs {len(negated)} events")

        if method in needs_events:
            assert opposite, (
                f"{label}: no events detected, so the polarity round-trip "
                f"assertion above is vacuous")
            assert opposite != normal, (
                f"{label}: polar='opposite' is identical to polar='normal' — "
                f"the inversion is being applied twice and cancelling")

    print("[ok] polar='opposite' inverts exactly once for all slow-wave "
          "methods and K-complexes")


def test_ngo2015_adaptive_thresholds_are_attributes():
    """Ngo2015's adaptive thresholds are ATTRIBUTES, not constructor arguments.

    ``ImprovedDetectSlowWave._set_method_params`` assigns ``self.peak_thresh``
    and ``self.ptp_thresh`` (both 1.25) for Ngo2015, and Wonambi's
    ``detect_Ngo2015`` reads them back off the instance as ``opts.peak_thresh``
    / ``opts.ptp_thresh``. ``ParalSWA`` used to forward the user's sigma values
    as ``__init__`` kwargs, which raised ``TypeError`` and lost the whole
    channel -- and because the GUI prefills those spin boxes from the detector's
    own 1.25 default, the values were never ``None`` and the failure fired on
    EVERY Ngo2015 run. Adaptive Ngo2015 has therefore never worked in any
    released version.

    This is the project's recurring failure mode (custom configuration not
    surviving ``super().__init__``), so it is pinned on three levels:

    1. The constructor REJECTS the thresholds as kwargs -- the fact that made
       the old call site fail.
    2. Post-construction assignment survives and is not silently reset to 1.25
       by ``_set_method_params``.
    3. The override materially changes detection, so 1. and 2. are not vacuous.
    """
    print("\nTesting Ngo2015 adaptive thresholds survive construction:")

    from turtlewave_hdEEG.extensions import ImprovedDetectSlowWave

    # (1) the thresholds are NOT constructor arguments
    raised = None
    try:
        ImprovedDetectSlowWave('Ngo2015', frequency=(0.5, 2.0),
                               peak_thresh=0.2, ptp_thresh=0.2)
    except TypeError as e:
        raised = str(e)
    assert raised is not None, (
        "peak_thresh/ptp_thresh became constructor arguments: the "
        "set-after-construction workaround in ParalSWA is now wrong")
    assert 'peak_thresh' in raised, raised
    print(f"   [ok] __init__ still rejects them: {raised.split(':')[-1].strip()}")

    # (2) the default, then an override that must survive
    det = ImprovedDetectSlowWave('Ngo2015', frequency=(0.5, 2.0))
    assert det.peak_thresh == 1.25 and det.ptp_thresh == 1.25, (
        f"Ngo2015 default changed: {det.peak_thresh}, {det.ptp_thresh}")
    det.peak_thresh = 0.2
    det.ptp_thresh = 0.2
    assert det.peak_thresh == 0.2 and det.ptp_thresh == 0.2, (
        "post-construction override did not survive")
    print("   [ok] default is 1.25/1.25; post-construction override survives")

    # (3) the override must actually change what is detected
    s_freq = 256.0
    sig = _synthetic_slow_oscillation(s_freq=s_freq, duration=300.0, seed=3)

    def n_events(peak, ptp):
        d = ImprovedDetectSlowWave('Ngo2015', frequency=(0.5, 2.0),
                                   polar='opposite')
        d.peak_thresh = peak
        d.ptp_thresh = ptp
        return len(d(_make_chantime(sig, s_freq)))

    lenient = n_events(0.2, 0.2)
    default = n_events(1.25, 1.25)
    assert lenient != default, (
        f"the threshold override changes nothing ({lenient} vs {default}), so "
        f"the assertions above cannot detect it being dropped")
    print(f"   [ok] override is load-bearing: 0.2/0.2 -> {lenient} slow waves, "
          f"1.25/1.25 -> {default}")


def _biphasic_wave(s_freq=256.0, duration=300.0, freq=0.7, amp=100.0):
    """A clean negative-going-first slow wave with known amplitude and period.

    At ``freq`` Hz each half-wave lasts ``1 / (2 * freq)`` s and the whole
    wave ``1 / freq`` s, so the negative half-wave window and the whole-wave
    window are numerically distinguishable — which is the point: Massimini's
    0.3-1.0 s criterion is on the half-wave, and applying it to the whole
    wave rejects everything below 1 Hz.

    Parameters
    ----------
    s_freq : float
        Sampling frequency in Hz.
    duration : float
        Length of the signal in seconds.
    freq : float
        Slow-wave frequency in Hz. 0.7 Hz gives a 0.71 s half-wave and a
        1.43 s whole wave.
    amp : float
        Peak amplitude in µV, so the trough is -amp, the peak +amp and the
        peak-to-peak amplitude 2 * amp.

    Returns
    -------
    ndarray
        Signal in microvolts, shape (int(duration * s_freq),).
    """
    t = np.arange(int(duration * s_freq)) / s_freq
    return -amp * np.sin(2 * np.pi * freq * t)


def test_massimini_criteria_are_the_published_ones():
    """The three Massimini criteria must reach the detector, in their units.

    Massimini et al. 2004 (J Neurosci 24(31):6862-70), Methods: *"(1) a
    negative zero crossing and a subsequent positive zero crossing separated
    by 0.3-1.0 sec, (2) a negative peak between the two zero crossings with
    voltage less than -80 µV, and (3) a negative-to-positive peak-to-peak
    amplitude >=140 µV."*

    Wonambi keeps these in ``trough_duration`` / ``max_trough_amp`` /
    ``min_ptp`` and hardcodes all three in its constructor. turtlewave used
    to forward the caller's trough window as Wonambi's ``duration`` instead,
    which bounds the WHOLE wave, and to store the caller's amplitudes under
    names Wonambi never reads. The consequences, both silent:

    * the AASM window (0.25, 1.0) rejected every wave slower than 1 Hz, i.e.
      most slow waves, and the method returned zero events;
    * a user "tightening the threshold" changed nothing.

    Each criterion is asserted twice — once accepting the known wave, once
    rejecting it — so no assertion can pass because the gate is inert.
    """
    print("\nTesting the Massimini criteria reach the detector in their units:")

    from turtlewave_hdEEG.extensions import ImprovedDetectSlowWave

    s_freq = 256.0
    # 0.7 Hz, +/-100 uV: half-wave 0.71 s, whole wave 1.43 s, ptp 200 uV.
    sig = _biphasic_wave(s_freq=s_freq)

    def n_events(**kw):
        det = ImprovedDetectSlowWave(method='Massimini2004',
                                     frequency=(0.1, 4), **kw)
        return len(det(_make_chantime(sig, s_freq)))

    published = n_events()
    assert published > 0, (
        "the published Massimini criteria find nothing on a 0.7 Hz, 200 uV "
        "peak-to-peak wave, so every assertion below is vacuous")
    print(f"   published criteria (-80 uV, 140 uV, 0.3-1.0 s) -> "
          f"{published} events")

    # --- (1) the trough window bounds the HALF-wave -----------------------
    # 0.71 s half-wave: inside (0.3, 1.0), outside (0.3, 0.5) and (0.75, 1.0).
    # The whole wave is 1.43 s, so a window of (0.3, 1.0) read as a
    # whole-wave bound would reject everything -- which is the old bug.
    assert n_events(trough_duration=(0.3, 1.0)) == published, (
        "the paper's own 0.3-1.0 s window rejects a 0.71 s half-wave: it is "
        "still being applied to the whole 1.43 s wave")
    assert n_events(trough_duration=(0.25, 1.0)) == published, \
        "the AASM 0.25-1.0 s window rejects a 0.71 s half-wave"
    assert n_events(trough_duration=(0.3, 0.5)) == 0, \
        "a window ending before the 0.71 s half-wave still accepted it"
    assert n_events(trough_duration=(0.75, 1.0)) == 0, \
        "a window starting after the 0.71 s half-wave still accepted it"
    print("   [ok] trough_duration bounds the 0.71 s half-wave, not the "
          "1.43 s wave: (0.3,1.0) and (0.25,1.0) keep all "
          f"{published}, (0.3,0.5) and (0.75,1.0) keep 0")

    # --- (2) the amplitude-depth criterion --------------------------------
    # Swept rather than asserted at one point: the yield must fall smoothly
    # from "all" to "none" as the criterion crosses the wave's own 100 uV
    # amplitude. A single equality could pass on an inert gate that happened
    # to keep everything; a graded response cannot.
    depth_sweep = [-50.0, -90.0, -99.0, -104.0, -110.0, -150.0]
    depth_counts = [n_events(neg_peak_thresh=t) for t in depth_sweep]
    assert depth_counts[0] == published, (
        f"a -50 uV criterion on a 100 uV wave dropped events: "
        f"{depth_counts[0]} vs {published}")
    assert depth_counts[-1] == 0, (
        f"a -150 uV criterion on a 100 uV wave kept {depth_counts[-1]} "
        f"events: neg_peak_thresh never reaches Wonambi's max_trough_amp")
    assert depth_counts == sorted(depth_counts, reverse=True), \
        f"yield is not monotone in the depth criterion: {depth_counts}"
    assert any(0 < c < published for c in depth_counts), \
        f"the depth criterion is on/off, not graded: {depth_counts}"
    # The sign is a depth, not a direction: +150 must gate like -150.
    assert n_events(neg_peak_thresh=150.0) == 0, \
        "a positive neg_peak_thresh silently inverted the criterion"
    print(f"   [ok] neg_peak_thresh gates amplitude depth in uV: "
          f"{list(zip(depth_sweep, depth_counts))}; +150 keeps 0 too")

    # --- (3) the peak-to-peak criterion -----------------------------------
    ptp_sweep = [100.0, 180.0, 199.0, 205.0, 215.0, 250.0]
    ptp_counts = [n_events(p2p_thresh=t) for t in ptp_sweep]
    assert ptp_counts[0] == published, (
        f"a 100 uV peak-to-peak criterion on a 200 uV wave dropped events: "
        f"{ptp_counts[0]} vs {published}")
    assert ptp_counts[-1] == 0, (
        f"a 250 uV peak-to-peak criterion on a 200 uV wave kept "
        f"{ptp_counts[-1]} events: p2p_thresh never reaches Wonambi's "
        f"min_ptp")
    assert ptp_counts == sorted(ptp_counts, reverse=True), \
        f"yield is not monotone in the peak-to-peak criterion: {ptp_counts}"
    assert any(0 < c < published for c in ptp_counts), \
        f"the peak-to-peak criterion is on/off, not graded: {ptp_counts}"
    print(f"   [ok] p2p_thresh gates peak-to-peak in uV: "
          f"{list(zip(ptp_sweep, ptp_counts))}")

    # --- the published defaults are the published numbers ------------------
    defaults = {
        'Massimini2004': ((0.3, 1.0), -80, 140),
        'AASM/Massimini2004': ((0.25, 1.0), -40, 75),
    }
    for method, (window, trough, ptp) in defaults.items():
        det = ImprovedDetectSlowWave(method=method)
        assert det.trough_duration == window, \
            f"{method}: trough_duration {det.trough_duration} != {window}"
        assert det.max_trough_amp == trough, \
            f"{method}: max_trough_amp {det.max_trough_amp} != {trough}"
        assert det.min_ptp == ptp, \
            f"{method}: min_ptp {det.min_ptp} != {ptp}"
        # Wonambi's separate whole-wave bound must NOT pick up the trough
        # window: it stays at (min_dur, max_dur) unless a caller sets it.
        assert det.duration == (0, None), \
            f"{method}: duration {det.duration} is not the whole-wave default"
    print("   [ok] published defaults survive super().__init__: "
          "Massimini2004 (0.3,1.0)/-80/140, AASM (0.25,1.0)/-40/75, "
          "whole-wave duration left at (0, None)")

    # --- the two duration bounds are independent --------------------------
    # The whole wave is 1.43 s. min_dur/max_dur bound THAT, and must not be
    # confused with the 0.71 s half-wave window; both have to be reachable
    # separately or the next caller will pass one as the other again.
    assert n_events(max_dur=2.0) == published, \
        "a 2.0 s whole-wave ceiling rejected a 1.43 s wave"
    assert n_events(max_dur=1.0) == 0, \
        "a 1.0 s whole-wave ceiling accepted a 1.43 s wave: min_dur/max_dur " \
        "never reach Wonambi's duration"
    assert n_events(min_dur=2.0) == 0, \
        "a 2.0 s whole-wave floor accepted a 1.43 s wave"
    assert n_events(trough_duration=(0.3, 1.0), max_dur=2.0) == published, (
        "the published half-wave window plus a 2.0 s whole-wave ceiling "
        "rejects a 0.71 s / 1.43 s wave: the two bounds are still conflated")
    print("   [ok] whole-wave min_dur/max_dur are separate from the trough "
          "window: max_dur=2.0 keeps all 209, max_dur=1.0 keeps 0, and "
          "(0.3,1.0) + max_dur=2.0 keeps all 209")


def _lopsided_wave(s_freq=256.0, duration=600.0, period=2.0,
                   neg_fraction=0.68, amp=150.0):
    """Biphasic wave whose two half-waves have DIFFERENT durations.

    A half-sine of ``neg_fraction * period`` going negative, then a half-sine
    of the remainder going positive; both are smooth and meet at zero, so the
    zero crossings sit exactly where the fractions say. The amplitude-
    asymmetric generator :func:`_synthetic_slow_oscillation` cannot be used
    for duration tests because its half-waves are the same length.

    Note the 0.1-4 Hz detection band pulls the two halves back towards each
    other — a raw 0.72/0.28 split at a 1.6 s period measures 0.95/0.65 after
    filtering — so the ratio here is chosen from the FILTERED durations, not
    the nominal ones. At the defaults the negative half-wave measures ~1.16 s
    (outside a 0.3-1.0 s window) while the positive measures ~0.83 s (inside
    it), which is exactly the case Massimini's criterion separates and
    Wonambi's cannot.

    Parameters
    ----------
    s_freq : float
        Sampling frequency in Hz.
    duration : float
        Length of the signal in seconds.
    period : float
        Cycle length in seconds.
    neg_fraction : float
        Fraction of each cycle spent below zero, before filtering.
    amp : float
        Peak amplitude in µV before filtering.

    Returns
    -------
    ndarray
        Signal in microvolts.
    """
    t = np.arange(int(duration * s_freq)) / s_freq
    ph = (t % period) / period
    neg = -amp * np.sin(np.pi * ph / neg_fraction)
    pos = amp * np.sin(np.pi * (ph - neg_fraction) / (1.0 - neg_fraction))
    return np.where(ph < neg_fraction, neg, pos)


def test_trough_duration_criterion_gates_the_negative_half_wave():
    """``trough_duration`` must bound the NEGATIVE half-wave, per the paper.

    Massimini: *"a negative zero crossing and a subsequent positive zero
    crossing separated by 0.3-1.0 sec"*. Wonambi applies that window with
    ``within_duration`` to the ABOVE-zero run, because
    ``detect_Massimini2004`` searches for the positive excursion first, so
    the published criterion lands on the positive half-wave.

    The negative half-wave is readable straight off the event dict:
    ``_add_halfwave`` sets ``ev[4]`` to the first zero crossing after
    ``ev[2]`` and puts the trough between them, and ``make_slow_waves``
    exposes those as ``zero_time`` and ``end``. So its duration is
    ``end - zero_time`` — one sample short, by the same convention
    ``within_duration`` already uses on the other half-wave.

    Asserted on a wave whose half-waves differ in length (where it must
    bite), on one where they match (where it must not), and across two
    windows (so it follows the criterion rather than being a fixed cutoff).
    """
    print("\nTesting trough_duration bounds the negative half-wave:")

    from turtlewave_hdEEG.extensions import ImprovedDetectSlowWave

    class _NoDurationRegate(ImprovedDetectSlowWave):
        """The behaviour before this gate: depth re-gated, duration not."""

        def _meets_trough_duration(self, evt):
            return True

    s_freq = 256.0
    # neg ~1.16 s / pos ~0.83 s after filtering: the negative half-wave is
    # outside a 0.3-1.0 s window while the positive one is inside it.
    lopsided = _lopsided_wave(s_freq=s_freq)
    # Half-waves of equal length: nothing may be removed.
    balanced = _synthetic_slow_oscillation(s_freq=s_freq)

    for method in ('Massimini2004', 'AASM/Massimini2004'):
        def run(sig, window):
            kw = dict(method=method, frequency=(0.1, 4),
                      trough_duration=window)
            before = _NoDurationRegate(**kw)(
                _make_chantime(sig, s_freq)).events
            after = ImprovedDetectSlowWave(**kw)(
                _make_chantime(sig, s_freq)).events
            return before, after

        # --- the window is honoured -----------------------------------
        for sig, name in ((lopsided, 'lopsided'), (balanced, 'balanced')):
            for window in ((0.3, 1.0), (0.25, 1.0), (0.3, 1.5)):
                before, after = run(sig, window)
                assert before, f"{method}/{name}/{window}: no candidates"
                outside = [e for e in after
                           if not (window[0]
                                   <= e['end'] - e['zero_time']
                                   <= window[1])]
                assert not outside, (
                    f"{method}/{name}/{window}: {len(outside)} accepted "
                    f"events have a negative half-wave outside the window, "
                    f"worst {max(e['end'] - e['zero_time'] for e in outside):.3f} s")
                kept = {round(float(e['start']), 6) for e in after}
                assert kept <= {round(float(e['start']), 6) for e in before}, \
                    f"{method}/{name}/{window}: the gate invented an event"

        # --- it bites where the paper says it should ------------------
        before, after = run(lopsided, (0.3, 1.0))
        neg = np.median([e['end'] - e['zero_time'] for e in before])
        pos = np.median([e['zero_time'] - e['start'] for e in before])
        assert neg > 1.0 > pos, (
            f"{method}: the lopsided wave is not lopsided after filtering "
            f"(neg {neg:.3f} s, pos {pos:.3f} s), so this test is vacuous")
        assert len(after) < len(before), (
            f"{method}: the gate removed nothing from a wave whose negative "
            f"half-wave is {neg:.3f} s under a 0.3-1.0 s criterion, so it "
            f"is inert")
        print(f"   [ok] {method:<21} lopsided (neg {neg:.3f} s / pos "
              f"{pos:.3f} s) window (0.3,1.0): {len(before)} -> "
              f"{len(after)} ({len(before) - len(after)} removed, "
              f"{100 * (len(before) - len(after)) / len(before):.0f}%)")

        # --- widening the window keeps them, so it tracks the criterion
        before_w, after_w = run(lopsided, (0.3, 1.5))
        assert len(after_w) == len(before_w), (
            f"{method}: a 0.3-1.5 s window still rejected a {neg:.3f} s "
            f"negative half-wave, so the gate is a fixed cutoff")
        print(f"   [ok] {method:<21} same wave, window (0.3,1.5): "
              f"{len(before_w)} -> {len(after_w)} (none removed, so the "
              f"gate follows the window)")

        # --- it removes exactly the events outside the window, no others ---
        # Necessary AND sufficient, so the gate cannot be either over- or
        # under-inclusive. Asserted on the balanced signal, where the vast
        # majority of half-waves are inside the window and a spurious
        # rejection would show up immediately.
        before_b, after_b = run(balanced, (0.3, 1.0))
        kept_b = {round(float(e['start']), 6) for e in after_b}
        removed_b = [e for e in before_b
                     if round(float(e['start']), 6) not in kept_b]
        wrongly_removed = [e for e in removed_b
                           if 0.3 <= e['end'] - e['zero_time'] <= 1.0]
        assert not wrongly_removed, (
            f"{method}: the gate removed {len(wrongly_removed)} events whose "
            f"negative half-wave IS inside 0.3-1.0 s, e.g. "
            f"{wrongly_removed[0]['end'] - wrongly_removed[0]['zero_time']:.3f} s")
        assert len(removed_b) / len(before_b) < 0.05, (
            f"{method}: the gate removed "
            f"{100 * len(removed_b) / len(before_b):.0f}% of a signal whose "
            f"half-waves are the same length, which is not a stray candidate")
        print(f"   [ok] {method:<21} balanced half-waves: {len(before_b)} -> "
              f"{len(after_b)}; the {len(removed_b)} removed are exactly "
              f"those outside the window, none inside it")

    # The span must be the same number before and after _as_negative_first,
    # which swaps trough/peak but not zero_time/end. Checked, not assumed.
    det = ImprovedDetectSlowWave(method='Massimini2004', frequency=(0.1, 4))
    raw = ImprovedDetectSlowWave.__mro__[1].__call__(
        det, _make_chantime(balanced, s_freq)).events
    pre = [round(e['end'] - e['zero_time'], 9) for e in raw]
    post = [round(ImprovedDetectSlowWave._as_negative_first(dict(e))['end']
                  - e['zero_time'], 9) for e in raw]
    assert pre == post and pre, (
        "the negative half-wave span changed across the relabel, so the "
        "gate depends on where in __call__ it runs")
    print(f"   [ok] end - zero_time is identical before and after the "
          f"relabel ({len(pre)} events)")


def _eeg_with_injected_slow_waves(s_freq=256.0, duration=600.0, seed=1):
    """Synthetic EEG with slow waves at KNOWN times, widths and amplitudes.

    Ground truth is constructed rather than assumed: a 1/f background (which
    is what makes the up-state irregular, and therefore what the pre-4.3
    detector was implicitly selecting on), plus sigma-band bursts, plus
    biphasic slow waves injected at recorded positions. Deterministic for a
    given seed.

    Each injected wave is a full cycle of a sine of width ``w`` starting
    negative, so its negative half-wave is the first ``w / 2`` seconds and
    its peak-to-peak amplitude is ``2 * amp``.

    Parameters
    ----------
    s_freq : float, optional
        Sampling frequency in Hz. Default ``256.0``.
    duration : float, optional
        Length of the signal in seconds. Default ``600.0``.
    seed : int, optional
        Seed for the background, the wave parameters and the spindle times.
        Default ``1``.

    Returns
    -------
    sig : ndarray
        Signal in microvolts, shape ``(int(duration * s_freq),)``.
    truth : list of dict
        One entry per injected wave with ``start``, ``end``, ``neg_dur``
        (negative half-wave duration, s) and ``amp`` (peak amplitude, µV,
        BEFORE band-pass filtering).
    """
    rng = np.random.default_rng(seed)
    n = int(duration * s_freq)
    t = np.arange(n) / s_freq

    # 1/f background at 25 uV RMS.
    white = rng.standard_normal(n)
    spec = np.fft.rfft(white)
    freqs = np.fft.rfftfreq(n, 1 / s_freq)
    spec[1:] /= np.sqrt(freqs[1:])
    bg = np.fft.irfft(spec, n)
    sig = bg / bg.std() * 25.0

    truth = []
    tt = 1.0
    while tt < duration - 3.0:
        w = rng.uniform(0.9, 1.8)
        amp = rng.uniform(50.0, 180.0)
        m = (t >= tt) & (t < tt + w)
        sig[m] += -amp * np.sin(2 * np.pi * (t[m] - tt) / w)
        truth.append({'start': tt, 'end': tt + w, 'neg_dur': w / 2.0,
                      'amp': amp})
        tt += w + rng.uniform(0.3, 2.5)

    for _ in range(200):
        t0 = rng.uniform(0.0, duration - 1.0)
        m = (t >= t0) & (t < t0 + 0.8)
        sig[m] += 20.0 * np.sin(2 * np.pi * 13.5 * (t[m] - t0))

    return sig, truth


def _score_events(detected, truth, min_frac=0.2):
    """Event-wise precision / recall / F1 against a ground-truth list.

    A detected event counts as a true positive when it overlaps an unclaimed
    truth event by at least ``min_frac`` of the DETECTED event's duration —
    the ≥20% temporal-overlap rule commonly used for MODA-style spindle
    scoring. Each truth event can be claimed once, so two detections over one
    wave give one true positive and one false positive.

    This is by-EVENT, not by-sample; the two give different numbers.

    Parameters
    ----------
    detected : sequence of dict
        Detector output; each entry needs ``start`` and ``end``.
    truth : sequence of dict
        Ground truth; each entry needs ``start`` and ``end``.
    min_frac : float, optional
        Minimum fraction of the detected event that must overlap. Default
        ``0.2``.

    Returns
    -------
    dict
        ``tp``, ``fp``, ``fn``, ``precision``, ``recall``, ``f1``.
    """
    claimed = set()
    tp = 0
    for d in detected:
        d0, d1 = float(d['start']), float(d['end'])
        best, best_ov = None, 0.0
        for i, g in enumerate(truth):
            if i in claimed:
                continue
            ov = max(0.0, min(d1, g['end']) - max(d0, g['start']))
            if ov > best_ov:
                best, best_ov = i, ov
        if best is not None and best_ov >= min_frac * max(d1 - d0, 1e-9):
            claimed.add(best)
            tp += 1
    fp = len(detected) - tp
    fn = len(truth) - tp
    precision = tp / max(tp + fp, 1)
    recall = tp / max(tp + fn, 1)
    f1 = 2 * precision * recall / max(precision + recall, 1e-9)
    return {'tp': tp, 'fp': fp, 'fn': fn, 'precision': precision,
            'recall': recall, 'f1': f1}


def test_permissive_search_recall_against_injected_ground_truth():
    """The recall the permissive search buys, and the precision it must keep.

    This is the evidence for the most consequential change in the release,
    and it belongs in the repository rather than in a report: a future edit
    that quietly loosens the detector has to fail here.

    ``detect_Massimini2004`` used to pre-reject candidates by applying the
    paper's trough-duration window and depth criterion to the ABOVE-zero run
    — the up-state — before any post-detection re-gate could see them. On
    clean synthetics that barely shows, because their up-states are regular.
    On a 1/f background it is devastating: the up-state's duration and peak
    vary enough that almost every genuine slow wave was discarded on a
    quantity Massimini does not constrain at all.

    Scored against waves injected at known times, the strict path reached
    recall 0.02-0.05. The permissive one reaches 0.5-0.8 at essentially
    unchanged precision, so this is recovery of genuine waves and not a
    looser detector inventing them.

    Floors, not exact figures, so the test is not brittle:

    * precision >= 0.95 — the property that must never degrade;
    * recall >= 0.40 and at least 5x the strict path — the recovery claim;
    * plus the character properties: a strict superset of the old output,
      zero criterion violations measured from each event's own dict, and no
      overlapping negative half-waves.

    Recall is well under 1.0 by construction: the ground truth records each
    wave's amplitude BEFORE the 0.1-4 Hz detection band attenuates it, so
    some waves counted as "meeting the criteria" no longer do by the time the
    detector sees them. The floor is set with that in mind.
    """
    print("\nTesting slow-wave recall against injected ground truth:")

    from turtlewave_hdEEG.extensions import ImprovedDetectSlowWave

    class _Strict(ImprovedDetectSlowWave):
        """Pre-4.3 behaviour: Wonambi still pre-rejects on the up-state."""

        def _permissive_search(self):
            return self

    s_freq = 256.0
    sig, truth = _eeg_with_injected_slow_waves(s_freq=s_freq)
    print(f"   {len(truth)} slow waves injected into 600 s of 1/f background")

    for method, depth, min_ptp, window in (
            ('Massimini2004', -80.0, 140.0, (0.3, 1.0)),
            ('AASM/Massimini2004', -40.0, 75.0, (0.25, 1.0))):
        # Score only against waves that meet the criteria being ASKED for.
        # Penalising a detector for missing waves its own criteria exclude
        # would measure the wrong thing.
        gt = [g for g in truth
              if g['amp'] >= abs(depth)
              and window[0] <= g['neg_dur'] <= window[1]]
        assert len(gt) >= 50, (
            f"{method}: only {len(gt)} injected waves meet the criteria, too "
            f"few to score against")

        kw = dict(method=method, frequency=(0.1, 4))
        strict = _Strict(**kw)(_make_chantime(sig, s_freq)).events
        new = ImprovedDetectSlowWave(**kw)(_make_chantime(sig, s_freq)).events

        s_score = _score_events(strict, gt)
        n_score = _score_events(new, gt)
        print(f"   {method:<21} strict     n={len(strict):>4}  "
              f"precision={s_score['precision']:.3f} "
              f"recall={s_score['recall']:.3f} F1={s_score['f1']:.3f}")
        print(f"   {method:<21} permissive n={len(new):>4}  "
              f"precision={n_score['precision']:.3f} "
              f"recall={n_score['recall']:.3f} F1={n_score['f1']:.3f}   "
              f"(ground truth: {len(gt)})")

        # --- precision must not degrade -----------------------------------
        assert n_score['precision'] >= 0.95, (
            f"{method}: precision fell to {n_score['precision']:.3f} "
            f"({n_score['fp']} false positives out of {len(new)} events). "
            f"The looser search is inventing events, not recovering them")

        # --- recall must improve substantially ----------------------------
        assert n_score['recall'] >= 0.40, (
            f"{method}: recall is only {n_score['recall']:.3f}; the "
            f"up-state pre-rejection appears to be back")
        assert n_score['recall'] >= 5 * s_score['recall'], (
            f"{method}: recall {n_score['recall']:.3f} is not a substantial "
            f"gain over the strict path's {s_score['recall']:.3f}, so this "
            f"test is no longer measuring the change it exists for")

        # --- character: superset, criteria, non-overlapping half-waves ----
        s_starts = {round(float(e['start']), 6) for e in strict}
        n_starts = {round(float(e['start']), 6) for e in new}
        assert s_starts <= n_starts, (
            f"{method}: the permissive search LOST "
            f"{len(s_starts - n_starts)} events the strict one found")

        for e in new:
            neg_dur = e['end'] - e['zero_time']
            assert window[0] <= neg_dur <= window[1], (
                f"{method}: negative half-wave {neg_dur:.3f} s outside "
                f"{window}")
            assert e['trough_val'] <= depth, (
                f"{method}: trough {e['trough_val']:.1f} uV does not reach "
                f"{depth} uV")
            assert e['ptp'] >= min_ptp - 1e-6, (
                f"{method}: peak-to-peak {e['ptp']:.1f} uV is under "
                f"{min_ptp} uV")

        spans = sorted((float(e['zero_time']), float(e['end'])) for e in new)
        for (a0, a1), (b0, b1) in zip(spans, spans[1:]):
            assert a1 <= b0, (
                f"{method}: negative half-waves [{a0:.3f}, {a1:.3f}] and "
                f"[{b0:.3f}, {b1:.3f}] overlap, so one wave is being counted "
                f"twice")
        print(f"   [ok] {method:<21} precision >= 0.95, recall >= 0.40 and "
              f">= 5x strict, strict superset, {len(new)} events with 0 "
              f"criterion violations and 0 overlapping half-waves")


def test_permissive_search_recovers_paper_valid_waves():
    """Wonambi must not pre-reject a wave on its UP-state.

    ``detect_Massimini2004`` applies two of the paper's criteria to the
    ABOVE-zero run before any post-detection re-gate can see the candidate:
    ``within_duration`` requires the POSITIVE half-wave to fall inside
    ``trough_duration``, and ``select_peaks`` requires the POSITIVE peak to
    reach ``max_trough_amp``. A re-gate can only remove, never recover, so
    those two silently biased which slow waves survived by their up-state
    duration and amplitude — quantities Massimini does not constrain at all.
    A wave with a 0.45 s negative half-wave (valid under any window) and a
    1.15 s positive one returned zero events.

    ``_permissive_search`` hands Wonambi a copy that pre-rejects on neither,
    leaving the published criteria to be enforced on the negative half-wave
    where they belong. ``min_ptp`` is deliberately NOT widened: it is already
    applied in genuine microvolts to the true negative-to-positive excursion.

    Asserts the recovery, that it is a strict superset (nothing is lost),
    that every survivor still satisfies all three published criteria, that no
    two events claim the same negative half-wave, and that the search copy
    leaves the user-facing attributes alone.
    """
    print("\nTesting the search no longer pre-rejects on the up-state:")

    from turtlewave_hdEEG.extensions import ImprovedDetectSlowWave

    class _Strict(ImprovedDetectSlowWave):
        """The previous state: Wonambi still pre-rejects on the up-state."""

        def _permissive_search(self):
            return self

    s_freq = 256.0
    # 0.45 s negative half-wave, 1.15 s positive one: paper-valid, but the
    # up-state is outside the very window the paper applies to the down-state.
    up_state_too_long = _lopsided_wave(s_freq=s_freq, period=2.0,
                                       neg_fraction=0.28, amp=150.0)
    balanced = _synthetic_slow_oscillation(s_freq=s_freq)

    for method, depth, ptp, window in (
            ('Massimini2004', -80.0, 140.0, (0.3, 1.0)),
            ('AASM/Massimini2004', -40.0, 75.0, (0.25, 1.0))):
        kw = dict(method=method, frequency=(0.1, 4))

        # --- the recovery -------------------------------------------------
        strict = _Strict(**kw)(_make_chantime(up_state_too_long, s_freq)).events
        new = ImprovedDetectSlowWave(**kw)(
            _make_chantime(up_state_too_long, s_freq)).events
        assert not strict, (
            f"{method}: the strict search already found {len(strict)} events "
            f"on a wave with a 1.15 s up-state, so this test no longer "
            f"demonstrates the pre-rejection")
        assert new, (
            f"{method}: a wave with a paper-valid 0.45 s negative half-wave "
            f"is still undetected because its up-state is 1.15 s long")
        neg = np.median([e['end'] - e['zero_time'] for e in new])
        print(f"   [ok] {method:<21} up-state 1.15 s, down-state "
              f"{neg:.3f} s: {len(strict)} -> {len(new)} events")

        # --- nothing is lost, on a signal both can handle -----------------
        s_bal = _Strict(**kw)(_make_chantime(balanced, s_freq)).events
        n_bal = ImprovedDetectSlowWave(**kw)(
            _make_chantime(balanced, s_freq)).events
        s_starts = {round(float(e['start']), 6) for e in s_bal}
        n_starts = {round(float(e['start']), 6) for e in n_bal}
        assert s_bal, f"{method}: the strict search found nothing to compare"
        assert s_starts <= n_starts, (
            f"{method}: the permissive search LOST "
            f"{len(s_starts - n_starts)} events the strict one found; it must "
            f"only ever add")
        print(f"   [ok] {method:<21} balanced wave: {len(s_bal)} -> "
              f"{len(n_bal)}, a strict superset")

        # --- and what it adds still satisfies the paper -------------------
        for sig, name in ((up_state_too_long, 'up-state too long'),
                          (balanced, 'balanced')):
            events = ImprovedDetectSlowWave(**kw)(
                _make_chantime(sig, s_freq)).events
            for e in events:
                neg_dur = e['end'] - e['zero_time']
                assert window[0] <= neg_dur <= window[1], (
                    f"{method}/{name}: negative half-wave {neg_dur:.3f} s "
                    f"outside {window}")
                assert e['trough_val'] <= depth, (
                    f"{method}/{name}: trough {e['trough_val']:.1f} uV does "
                    f"not reach {depth} uV")
                assert e['ptp'] >= ptp - 1e-6, (
                    f"{method}/{name}: peak-to-peak {e['ptp']:.1f} uV is "
                    f"under {ptp} uV -- min_ptp must NOT be widened")
            spans = [(round(e['zero_time'], 6), round(e['end'], 6))
                     for e in events]
            assert len(spans) == len(set(spans)), (
                f"{method}/{name}: two events claim the same negative "
                f"half-wave, so the looser search is double-counting")
        print(f"   [ok] {method:<21} every survivor meets the window "
              f"{window}, {depth} uV trough and {ptp} uV peak-to-peak; no "
              f"duplicate half-waves")

    # --- the search copy must not disturb the real detector ---------------
    det = ImprovedDetectSlowWave(method='Massimini2004', frequency=(0.1, 4))
    before = (det.trough_duration, det.max_trough_amp, det.min_ptp,
              det.duration)
    search = det._permissive_search()
    after = (det.trough_duration, det.max_trough_amp, det.min_ptp,
             det.duration)
    assert before == after, (
        f"_permissive_search mutated the detector: {before} -> {after}. The "
        f"GUI prefills its spin boxes from these attributes and the re-gates "
        f"read them back")
    assert search is not det, "_permissive_search returned the detector itself"
    assert search.trough_duration == (None, None), search.trough_duration
    assert search.max_trough_amp == 0, search.max_trough_amp
    # min_ptp is correct in uV inside _add_halfwave and must survive intact,
    # as must the separate whole-wave bound.
    assert search.min_ptp == det.min_ptp == 140, search.min_ptp
    assert search.duration == det.duration == (0, None), search.duration
    print("   [ok] the search copy relaxes only trough_duration and "
          "max_trough_amp; min_ptp (140 uV) and the whole-wave duration are "
          "untouched, and the detector itself is unchanged")


def test_trough_depth_criterion_gates_the_negative_peak():
    """The depth criterion must gate the NEGATIVE trough, per the paper.

    Massimini: *"a negative peak between the two zero crossings with voltage
    less than -80 µV"*. Wonambi enforces it with ``select_peaks``, which
    tests the extremum of the FIRST half-wave; because
    ``detect_Massimini2004`` searches for the above-zero run first, that is
    the POSITIVE peak. On a symmetric wave the two numbers are equal and
    nothing shows. On a physiological slow wave — sharp deep negative half,
    broad shallow positive half — they are not: events were accepted whose
    negative trough was 1.1 µV against a -40 µV criterion.

    ``ImprovedDetectSlowWave._meets_trough_depth`` re-gates after detection
    rather than inverting the signal, so Wonambi's search order and its
    candidate set are untouched and only the published criterion is added.

    Asserted on the asymmetric signal, where it bites, and on a symmetric one,
    where it must not.
    """
    print("\nTesting the depth criterion gates the negative trough:")

    from turtlewave_hdEEG.extensions import ImprovedDetectSlowWave

    class _NoRegate(ImprovedDetectSlowWave):
        """The behaviour before the re-gate: relabelled but not re-gated."""

        def _meets_trough_depth(self, evt):
            return True

    s_freq = 256.0
    signals = {
        'asymmetric': _synthetic_slow_oscillation(s_freq=s_freq),
        'symmetric': _biphasic_wave(s_freq=s_freq),
    }

    for method, thresh in (('Massimini2004', -80.0),
                           ('AASM/Massimini2004', -40.0)):
        for name, sig in signals.items():
            kw = dict(method=method, frequency=(0.1, 4),
                      neg_peak_thresh=thresh)
            before = _NoRegate(**kw)(_make_chantime(sig, s_freq)).events
            after = ImprovedDetectSlowWave(**kw)(
                _make_chantime(sig, s_freq)).events
            assert before, f"{method}/{name}: nothing detected at all"

            # Every survivor meets the criterion. This is the whole point.
            shallow = [e for e in after if e['trough_val'] > thresh]
            assert not shallow, (
                f"{method}/{name}: {len(shallow)} accepted events have a "
                f"trough shallower than {thresh} uV, worst "
                f"{max(e['trough_val'] for e in shallow):+.1f} uV")

            # The re-gate only ever removes: it cannot invent an event, and
            # it must not perturb the ones it keeps.
            kept = {round(float(e['start']), 6) for e in after}
            candidates = {round(float(e['start']), 6) for e in before}
            assert kept <= candidates, \
                f"{method}/{name}: the re-gate produced an unseen event"

            dropped = len(before) - len(after)
            if name == 'symmetric':
                # Both extrema are the same +/-100 uV, so gating on either
                # half-wave gives the same answer and nothing may be lost.
                assert dropped == 0, (
                    f"{method}/{name}: the re-gate dropped {dropped} events "
                    f"from a symmetric wave, where both half-waves have the "
                    f"same amplitude")
            else:
                assert dropped > 0, (
                    f"{method}/{name}: the re-gate dropped nothing from an "
                    f"asymmetric wave, so it is inert and the assertion "
                    f"above is vacuous")
                worst = max(e['trough_val'] for e in before
                            if round(float(e['start']), 6) not in kept)
                print(f"   [ok] {method:<21} {name:<11} {len(before):>4} -> "
                      f"{len(after):>4} ({dropped} removed, "
                      f"{100 * dropped / len(before):.0f}%); shallowest "
                      f"trough removed {worst:+.1f} uV vs a {thresh} uV "
                      f"criterion")
        print(f"   [ok] {method:<21} {'symmetric':<11} unchanged, as it must "
              f"be when both half-waves match")


def test_slow_wave_ptp_is_microvolts_not_samples():
    """``ptp`` must be an amplitude, not a sample count — for ALL FOUR methods.

    ``make_slow_waves`` computes ``'ptp': abs(ev[3] - ev[1])`` on sample
    INDICES, and it is shared by every slow-wave method, so the defect is not
    confined to the Massimini family. The value scales with sampling rate and
    is independent of amplitude — 300 µV gave 160 at 256 Hz, 62 at 100 Hz,
    and 90 µV gave 312 at 500 Hz — while Wonambi's own ``SlowWaves``
    docstring promises "peak-to-peak (difference between highest and lowest
    value)" and ``neural_events.db`` stores it in a column labelled
    ``det_ptp`` (uV). In the user's live database Staresina2015 rows averaged
    ``det_ptp`` 375.8 against a real ``peak2peak_amp`` of 95.3 µV.

    The direct inverse of that evidence, per method:

    * the same wave gives the same ptp at every sampling rate;
    * scaling the recording by 1.5 scales ptp by 1.5;
    * ``ptp == peak_val - trough_val`` for every single event;
    * on a synthetic wave of known amplitude, ptp is that amplitude.

    Each method is measured with a signal and thresholds under which its own
    detected set is scale-invariant, so the ratio test isolates the reported
    value rather than a change in which events were found.
    """
    print("\nTesting slow-wave ptp is microvolts for all four methods:")

    from turtlewave_hdEEG.extensions import ImprovedDetectSlowWave

    rates = (256.0, 500.0, 1000.0)

    # Massimini's criteria are absolute in uV, so scaling the signal would
    # change its detected set; the thresholds below sit far enough under a
    # 100 uV wave that both 1.0x and 1.5x are fully accepted.
    # Ngo2015/Staresina2015 are relative, so their detected set is already
    # scale-invariant on their published criteria -- which since 4.3 is what
    # they run with no amplitude arguments at all. They are therefore left at
    # their defaults, so the ratio test is about the reported ptp alone.
    cases = {
        'Massimini2004': (lambda sf, amp: _biphasic_wave(s_freq=sf, amp=amp),
                          dict(neg_peak_thresh=-50.0, p2p_thresh=100.0),
                          True),
        'AASM/Massimini2004': (
            lambda sf, amp: _biphasic_wave(s_freq=sf, amp=amp),
            dict(neg_peak_thresh=-50.0, p2p_thresh=100.0), True),
        'Ngo2015': (
            lambda sf, amp: _synthetic_slow_oscillation(s_freq=sf)
            * (amp / 100.0), {}, False),
        'Staresina2015': (
            lambda sf, amp: _synthetic_slow_oscillation(s_freq=sf)
            * (amp / 100.0), {}, False),
    }

    for method, (gen, kw, known_amp) in cases.items():
        by_rate = {}
        for s_freq in rates:
            for amp in (100.0, 150.0):
                det = ImprovedDetectSlowWave(method=method,
                                             frequency=(0.1, 4), **kw)
                events = det(_make_chantime(gen(s_freq, amp), s_freq))
                assert len(events), (
                    f"{method} found nothing at {s_freq} Hz / {amp} scale")

                for e in events:
                    assert abs(e['ptp']
                               - (e['peak_val'] - e['trough_val'])) < 1e-6, (
                        f"{method}: ptp {e['ptp']} != peak_val - trough_val")
                    assert e['ptp'] > 0, f"{method}: non-positive ptp"

                by_rate[(s_freq, amp)] = float(
                    np.mean([e['ptp'] for e in events]))

        # Sampling-rate invariance. A sample count would rise ~4x from
        # 256 Hz to 1000 Hz.
        for amp in (100.0, 150.0):
            vals = [by_rate[(s, amp)] for s in rates]
            spread = (max(vals) - min(vals)) / np.mean(vals)
            assert spread < 0.02, (
                f"{method}: ptp varies {spread:.1%} across "
                f"{rates} Hz ({[round(v, 1) for v in vals]}), so it is still "
                f"a sample count")

        # Amplitude proportionality.
        for s_freq in rates:
            ratio = by_rate[(s_freq, 150.0)] / by_rate[(s_freq, 100.0)]
            assert abs(ratio - 1.5) < 0.02, (
                f"{method} at {s_freq} Hz: a 1.5x louder recording gave a "
                f"ptp ratio of {ratio:.3f}, so ptp does not track amplitude")

        if known_amp:
            # The synthetic wave's peak-to-peak amplitude is exactly 2 * amp.
            for (s_freq, amp), ptp in by_rate.items():
                assert abs(ptp - 2 * amp) / (2 * amp) < 0.02, (
                    f"{method} at {s_freq} Hz: ptp {ptp:.1f} is not the "
                    f"true {2 * amp:.0f} uV peak-to-peak")

        print(f"   [ok] {method:<21} "
              + "  ".join(f"{s:.0f}Hz={by_rate[(s, 100.0)]:.1f}"
                          for s in rates)
              + f"  |  1.5x -> {by_rate[(256.0, 150.0)]:.1f} "
                f"(x{by_rate[(256.0, 150.0)] / by_rate[(256.0, 100.0)]:.2f})")


def test_det_trough_is_negative_for_every_method():
    """``trough_val`` negative and ``peak_val`` positive, for all four methods.

    ``detect_Massimini2004`` detects an ABOVE-zero run first and stores that
    run's maximum as ``trough_val`` and the following minimum as
    ``peak_val``, the opposite of the zero-crossing methods Ngo2015 and
    Staresina2015 and the opposite of Wonambi's own ``SlowWaves`` docstring
    ("trough_val: the lowest value"). Measured on one signal before the fix:
    Massimini ``trough_val=+295``, Staresina ``trough_val=-101``. Every
    cross-method comparison of ``det_trough`` / ``min_amp`` in
    ``neural_events.db`` was therefore comparing opposite quantities.

    Also asserts ``ptp == peak_val - trough_val`` for every method, so the
    three fields cannot drift apart and no method can quietly go back to
    Wonambi's sample count.
    """
    print("\nTesting det_trough is negative and det_peak positive everywhere:")

    from turtlewave_hdEEG.extensions import (ImprovedDetectSlowWave,
                                             ImprovedDetectKComplex)

    s_freq = 256.0
    # The jittered oscillation, so Ngo2015's relative thresholds have a
    # spread to work against; a pure sine gives it nothing above 1.25 x mean.
    sig = _synthetic_slow_oscillation(s_freq=s_freq)
    data = _make_chantime(sig, s_freq)
    band = np.asarray(sig, dtype='f')

    cases = [(ImprovedDetectSlowWave, m, {}) for m in
             ('Massimini2004', 'AASM/Massimini2004', 'Ngo2015',
              'Staresina2015')]
    cases.append((ImprovedDetectKComplex, 'AASM/Massimini2004',
                  {'min_isolation': 1.0}))

    for cls, method, kwargs in cases:
        events = cls(method=method, **kwargs)(data)
        label = f"{cls.__name__.replace('ImprovedDetect', '')}/{method}"
        assert len(events), f"{label}: no events, assertions would be vacuous"

        troughs = np.array([e['trough_val'] for e in events])
        peaks = np.array([e['peak_val'] for e in events])
        assert (troughs < 0).all(), (
            f"{label}: {int((troughs >= 0).sum())}/{len(troughs)} events have "
            f"a non-negative trough_val (max {troughs.max():+.1f} uV)")
        assert (peaks > 0).all(), (
            f"{label}: {int((peaks <= 0).sum())}/{len(peaks)} events have a "
            f"non-positive peak_val (min {peaks.min():+.1f} uV)")

        for e in events:
            # Both times must lie inside the event, whichever half-wave came
            # first, so trough_time/peak_time cannot be swapped away from
            # their own values or off the end of the record.
            for key in ('trough_time', 'peak_time'):
                assert e['start'] <= e[key] <= e['end'], (
                    f"{label}: {key} {e[key]} outside "
                    f"[{e['start']}, {e['end']}]")
                idx = int(round(e[key] * s_freq))
                assert 0 <= idx < len(band), f"{label}: {key} off the record"
            assert abs(e['ptp']
                       - (e['peak_val'] - e['trough_val'])) < 1e-6, (
                f"{label}: ptp {e['ptp']} != peak_val - trough_val -- this "
                f"method has gone back to Wonambi's sample count")

        ptps = np.array([e['ptp'] for e in events])
        print(f"   [ok] {label:<28} n={len(events):>4} "
              f"trough_val<0 (mean {troughs.mean():+7.1f}), "
              f"peak_val>0 (mean {peaks.mean():+7.1f}), "
              f"ptp = peak-trough (median {np.median(ptps):6.1f} uV)")


def test_staresina_and_ngo_are_untouched():
    """Staresina2015 and Ngo2015 keep their published configuration.

    Their timing criteria and relative thresholds are aimed at by nothing in
    the Massimini work: Staresina's peak-to-peak gate is
    ``percentile(ptp, opts.ptp_thresh)`` — a relative criterion that always
    keeps ~25 % of candidates and has no absolute amplitude floor — and it
    stays exactly that, as do the zero-crossing intervals.

    What DID move in 4.3 is the post-hoc amplitude filter that used to sit on
    top of them. It compared a microvolt threshold against Wonambi's ``ptp``,
    a sample-index distance, so ``ParalSWA``'s 140.0 default rejected nothing
    at 500 Hz and everything at 128 Hz. It is now off unless the caller asks
    for it, which is what these two papers specify — see
    ``test_sw_amplitude_floor.py`` for that half of the contract. This test
    therefore builds the detectors with no amplitude arguments, i.e. on their
    published criteria.

    Pins the published constants and the relative-threshold behaviour that
    depends on them.
    """
    print("\nTesting Staresina2015 / Ngo2015 configuration is unchanged:")

    from turtlewave_hdEEG.extensions import ImprovedDetectSlowWave

    star = ImprovedDetectSlowWave(method='Staresina2015')
    assert star.ptp_thresh == 75, (
        f"Staresina2015 ptp_thresh is {star.ptp_thresh}, not the published "
        f"75th percentile")
    assert (star.min_dur, star.max_dur) == (0.8, 2.0), \
        f"Staresina2015 duration {(star.min_dur, star.max_dur)} != (0.8, 2.0)"
    assert star.duration == (0.8, 2.0), \
        f"Staresina2015 zero-crossing interval {star.duration} != (0.8, 2.0)"
    assert star.lowpass['freq'] == 1.25, star.lowpass

    ngo = ImprovedDetectSlowWave(method='Ngo2015')
    assert (ngo.peak_thresh, ngo.ptp_thresh) == (1.25, 1.25), \
        f"Ngo2015 thresholds {(ngo.peak_thresh, ngo.ptp_thresh)} != 1.25"
    assert (ngo.min_dur, ngo.max_dur) == (0.833, 2.0), \
        f"Ngo2015 duration {(ngo.min_dur, ngo.max_dur)} != (0.833, 2.0)"
    assert ngo.duration == (0.833, 2.0), \
        f"Ngo2015 zero-crossing interval {ngo.duration} != (0.833, 2.0)"

    # The percentile is relative, so raising the recording's amplitudes must
    # NOT change the yield -- that is the property that makes it a published
    # method rather than an absolute uV criterion, and the reason it is not
    # being "fixed" here.
    s_freq = 256.0
    sig = _synthetic_slow_oscillation(s_freq=s_freq)
    n_1x = len(ImprovedDetectSlowWave(method='Staresina2015')(
        _make_chantime(sig, s_freq)))
    n_3x = len(ImprovedDetectSlowWave(method='Staresina2015')(
        _make_chantime(sig * 3.0, s_freq)))
    assert n_1x == n_3x and n_1x > 0, (
        f"Staresina2015 became amplitude-sensitive: {n_1x} events at 1x, "
        f"{n_3x} at 3x. Its 75 is a percentile, not microvolts")
    print(f"   [ok] Staresina2015 75 is still a percentile: {n_1x} events at "
          f"1x amplitude, {n_3x} at 3x")
    print("   [ok] published constants intact: Staresina 0.8-2.0 s / p75, "
          "Ngo 0.833-2.0 s / 1.25x")

    # ------------------------------------------------------------------
    # min_dur / max_dur must NOT reach the zero-crossing gate.
    # ------------------------------------------------------------------
    # This is the one path that moved, and the earlier version of this test
    # could not see it: it only checked default-constructed detectors, and
    # the identity check that accompanied it passed min_dur=0.8/max_dur=2.0 --
    # the published values -- so the recompute it was meant to catch was a
    # no-op by construction.
    #
    # `_set_method_params` overwrites self.min_dur/self.max_dur for these two
    # methods, but `find_intervals` gates on self.duration, which Wonambi's
    # constructor fixed from the published defaults beforehand. Recomputing
    # self.duration from the overridden values would be arguably more correct
    # -- the GUI's "Slow Wave Duration" control currently reaches only
    # det_filt['freq'] -- and it is deliberately NOT done, because it moves
    # two published methods that already have hundreds of thousands of rows
    # in the user's databases.
    #
    # It needs no exotic input to bite: frontend/turtlewave_gui.py prefills
    # the control with setValue(detector.min_dur) on a 2-decimal spin box, so
    # Ngo2015's 0.833 s default reads back as 0.83 and every zero-crossing
    # interval in [0.830, 0.833) would flip from rejected to accepted on a
    # GUI run with nothing typed.
    published = {'Staresina2015': (0.8, 2.0), 'Ngo2015': (0.833, 2.0)}
    # No amplitude arguments: since 4.3 that IS the no-floor configuration,
    # so what is compared is the duration gate itself. This used to need
    # `neg_peak_thresh=-75.0, p2p_thresh=0.0` to neutralise the post-hoc
    # filter; that workaround is now the default and is pinned as such in
    # tests/test_sw_amplitude_floor.py.
    isolate = {}

    for method, (pub_lo, pub_hi) in published.items():
        for s_freq, lo, hi in ((200.0, 0.83, 2.0), (256.0, 0.85, 2.0),
                               (500.0, 0.90, 1.5), (256.0, 0.5, 3.0)):
            sig = _synthetic_slow_oscillation(s_freq=s_freq)
            det = ImprovedDetectSlowWave(method=method, min_dur=lo,
                                         max_dur=hi, **isolate)
            assert det.duration == (pub_lo, pub_hi), (
                f"{method}: min_dur={lo}/max_dur={hi} reached self.duration "
                f"({det.duration}); find_intervals now gates on the caller's "
                f"values instead of the published {(pub_lo, pub_hi)}")

            base = ImprovedDetectSlowWave(method=method, **isolate)
            with_over = det(_make_chantime(sig, s_freq))
            without = base(_make_chantime(sig, s_freq))
            starts_over = [round(float(e['start']), 6) for e in with_over]
            starts_none = [round(float(e['start']), 6) for e in without]
            assert starts_over == starts_none, (
                f"{method} at {s_freq} Hz: passing min_dur={lo}/max_dur={hi} "
                f"changed the detected set ({len(starts_over)} vs "
                f"{len(starts_none)} events). These two methods must produce "
                f"exactly what they did before")
            assert starts_none, (
                f"{method} at {s_freq} Hz: no events, so the comparison is "
                f"vacuous")
        print(f"   [ok] {method:<14} min_dur/max_dur leave self.duration at "
              f"{(pub_lo, pub_hi)} and the detected set unchanged, at "
              f"200/256/500 Hz")

    # The exact GUI case: Ngo2015's 0.833 default through a 2-decimal spin box.
    s_freq = 256.0
    sig = _synthetic_slow_oscillation(s_freq=s_freq)
    rounded = ImprovedDetectSlowWave(method='Ngo2015', min_dur=0.83,
                                     max_dur=2.0, **isolate)
    default = ImprovedDetectSlowWave(method='Ngo2015', **isolate)
    # Asserted on the gate itself, not only on a count: whether 0.83 vs 0.833
    # changes the yield depends on whether the recording happens to contain a
    # zero-crossing interval in [0.830, 0.833), which a synthetic may not.
    # The mechanism is signal-independent, so pin that.
    assert rounded.duration == (0.833, 2.0), (
        f"Ngo2015 built the way the GUI builds it gates on "
        f"{rounded.duration}, not the published (0.833, 2.0): the spin box "
        f"rounds 0.833 to 0.83 and that is reaching find_intervals")
    n_round = [round(float(e['start']), 6)
               for e in rounded(_make_chantime(sig, s_freq))]
    n_def = [round(float(e['start']), 6)
             for e in default(_make_chantime(sig, s_freq))]
    assert n_round == n_def, (
        f"Ngo2015 run from the GUI with nothing typed ({len(n_round)} events) "
        f"differs from its published default ({len(n_def)})")
    print(f"   [ok] Ngo2015 via the GUI's 2-decimal spin box (0.833 -> 0.83) "
          f"still gates on (0.833, 2.0) and gives the published "
          f"{len(n_def)} events")

    # ------------------------------------------------------------------
    # "Unchanged" is true of the DETECTED SET and of every reported field
    # except one: `ptp`, which is now microvolts for every method.
    # ------------------------------------------------------------------
    # `_as_negative_first` runs for all four methods, so it is worth pinning
    # WHY the sign swap cannot move these two. Ngo2015 and Staresina2015 go
    # through find_peaks_in_slowwwave, which sets column 1 from ``argmin``
    # and column 3 from ``argmax`` over the same interval, so
    # trough_val <= peak_val holds structurally and the conditional swap is
    # never taken. det_trough, det_peak, det_trough_time and det_peak_time
    # therefore do not move; only det_ptp does.
    for method in ('Staresina2015', 'Ngo2015'):
        for s_freq in (256.0, 500.0):
            sig = _synthetic_slow_oscillation(s_freq=s_freq)
            raw = ImprovedDetectSlowWave.__mro__[1].__call__(
                ImprovedDetectSlowWave(method=method, **isolate),
                _make_chantime(sig, s_freq)).events
            assert raw, f"{method} at {s_freq} Hz: nothing to check"
            swapped = [e for e in raw
                       if float(e['trough_val']) > float(e['peak_val'])]
            assert not swapped, (
                f"{method} at {s_freq} Hz: {len(swapped)} raw events have "
                f"trough_val > peak_val, so _as_negative_first WOULD swap "
                f"them and det_trough/det_peak move for this method after "
                f"all")
            # And the fields the swap would have touched come through intact.
            final = ImprovedDetectSlowWave(method=method, **isolate)(
                _make_chantime(sig, s_freq)).events
            for before, after in zip(raw, final):
                for key in ('trough_val', 'peak_val', 'trough_time',
                            'peak_time'):
                    assert abs(float(before[key])
                               - float(after[key])) < 1e-9, (
                        f"{method}: {key} moved between the parent's output "
                        f"and ours")
                assert abs(float(after['ptp'])
                           - (float(after['peak_val'])
                              - float(after['trough_val']))) < 1e-6, (
                    f"{method}: ptp is not peak_val - trough_val")
    print("   [ok] the sign swap is never taken for either method, so "
          "det_trough/det_peak/det_trough_time/det_peak_time are untouched; "
          "det_ptp is the one field that moves (samples -> uV)")


def test_kcomplex_trough_duration_bounds_the_half_wave():
    """The K-complex path shares the trough/whole-wave conflation — pin it.

    ``ParalKC.detect_kcomplexes`` used to forward its ``trough_duration``
    into ``ImprovedDetectKComplex(duration=...)``, i.e. Wonambi's whole-wave
    bound, while the real half-wave limit stayed hardcoded. Its own default
    (0.25, 1.0) therefore rejected every K-complex whose full waveform ran
    past 1 s, which is most of them, and the AASM defaults could return
    nothing at all.

    Asserted at both levels: the detector stores the window where Wonambi
    reads it, and a real ``ParalKC`` run over the published AASM window
    writes K-complexes into the database with a negative trough and a
    peak-to-peak amplitude in microvolts.
    """
    print("\nTesting the K-complex trough window bounds the half-wave:")

    import logging
    from turtlewave_hdEEG import ParalKC
    from turtlewave_hdEEG.extensions import ImprovedDetectKComplex

    # --- detector level ---------------------------------------------------
    det = ImprovedDetectKComplex(method='AASM/Massimini2004',
                                 trough_duration=(0.25, 1.0))
    assert det.trough_duration == (0.25, 1.0), (
        f"trough_duration is {det.trough_duration}: the KC window is not "
        f"reaching Wonambi's half-wave limit")
    assert det.duration == (0, None), (
        f"duration is {det.duration}: the KC trough window is still being "
        f"applied to the whole wave")

    s_freq = 256.0
    sig = _biphasic_wave(s_freq=s_freq)  # 0.71 s half-wave, 1.43 s wave
    data = _make_chantime(sig, s_freq)

    def n_kc(window):
        return len(ImprovedDetectKComplex(
            method='AASM/Massimini2004', frequency=(0.1, 4),
            trough_duration=window, min_isolation=0.0)(data))

    inside = n_kc((0.25, 1.0))
    assert inside > 0, (
        "the AASM 0.25-1.0 s window finds no K-complex on a 0.71 s "
        "half-wave: it is still bounding the 1.43 s whole wave")
    assert n_kc((0.25, 0.5)) == 0, \
        "a window ending before the 0.71 s half-wave still accepted it"
    print(f"   [ok] detector: AASM (0.25, 1.0) -> {inside} KCs, "
          f"(0.25, 0.5) -> 0, whole-wave duration left at (0, None)")

    # --- processor level, end to end into the database --------------------
    tmp = tempfile.mkdtemp(prefix='tw_kc_window_')
    try:
        dataset, annot = _synthetic_recording(tmp, ('NREM2', 'NREM2'))
        out = os.path.join(tmp, 'wonambi')
        os.makedirs(out, exist_ok=True)
        db = os.path.join(out, 'neural_events.db')

        kcs = ParalKC(dataset, annot,
                      log_level=logging.CRITICAL).detect_kcomplexes(
            method='AASM/Massimini2004', chan=['Cz'], frequency=(0.5, 4),
            trough_duration=(0.25, 1.0), stage=['NREM2'], json_dir=out,
            db_path=db, subject='sub-KC', cat=(1, 1, 1, 0))
        assert kcs, (
            "a K-complex run with the published AASM window found nothing; "
            "before the fix this window was applied to the whole wave")

        conn = sqlite3.connect(db)
        try:
            rows = conn.execute(
                "SELECT det_trough, det_peak, det_ptp FROM events "
                "WHERE event_type = 'k_complex'").fetchall()
        finally:
            conn.close()
        assert len(rows) == len(kcs), f"{len(rows)} rows for {len(kcs)} KCs"
        assert all(t is not None and t < 0 for t, _, _ in rows), (
            "det_trough is not negative for every K-complex row: the "
            "Massimini relabel is not reaching the database")
        assert all(p is not None and p > 0 for _, p, _ in rows), \
            "det_peak is not positive for every K-complex row"
        for t, p, ptp in rows:
            assert abs(ptp - (p - t)) < 1e-4, (
                f"det_ptp {ptp} is not det_peak - det_trough ({p - t}): it "
                f"is still Wonambi's sample count")
        print(f"   [ok] processor: {len(rows)} K-complex rows in "
              f"neural_events.db, det_trough all < 0 "
              f"(median {sorted(r[0] for r in rows)[len(rows) // 2]:.1f} uV), "
              f"det_ptp = det_peak - det_trough")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def _gappy_chantime(s_freq=256.0, n_epoch=20, epoch=30.0, gap_every=5,
                    n_chan=2, seed=7):
    """A concatenated, discontinuous segment shaped like fetch(...).read_data().

    Mirrors what ``wonambi.trans.select.Segments.read_data`` builds for
    ``cat=(1, 1, 1, 0)``: one trial whose time axis is the hstack of the
    retained epochs, so it is strictly increasing but NOT uniformly spaced.

    Parameters
    ----------
    s_freq : float
        Sampling frequency in Hz.
    n_epoch : int
        Number of retained epochs.
    epoch : float
        Epoch length in seconds.
    gap_every : int
        Drop one epoch in every ``gap_every``, creating the stitches.
    n_chan : int
        Number of channels.
    seed : int
        Seed for the sample values.

    Returns
    -------
    instance of wonambi.datatype.ChanTime
        Single-trial ChanTime with a gappy time axis.
    """
    from wonambi.datatype import ChanTime

    rng = np.random.default_rng(seed)
    kept = [i for i in range(n_epoch * 2) if i % gap_every][:n_epoch]
    n = int(epoch * s_freq)
    times = [e * epoch + np.arange(n) / s_freq for e in kept]

    data = ChanTime()
    data.s_freq = s_freq
    data.axis['chan'] = np.empty(1, dtype='O')
    data.axis['time'] = np.empty(1, dtype='O')
    data.data = np.empty(1, dtype='O')
    data.axis['chan'][0] = np.array([f'E{i + 1}' for i in range(n_chan)])
    data.axis['time'][0] = np.hstack(times)
    data.data[0] = rng.standard_normal(
        (n_chan, n * len(kept))).astype('f') * 20.0
    return data


def test_fast_time_slice_boundary_is_half_open():
    """Pin the window boundary of the index-based slice to Wonambi's ``select``.

    ``dbwrite.make_param_segment`` slices each event's measurement window by
    index (two ``numpy.searchsorted`` calls) instead of calling
    ``wonambi.trans.select.select`` once per event, which rescans the whole
    night's time axis per requested timestamp. The two MUST agree exactly: the
    window feeds ``compute_batched_params``, so an off-by-one sample would move
    every amplitude and spectral value in the database with no error anywhere.

    Asserts, against a discontinuous concatenated segment:

    1. The interval is HALF-OPEN, ``[t0, t1)`` -- start inclusive, end
       exclusive, exactly ``(t0 <= values) & (values < t1)`` from
       ``wonambi/trans/select.py:260-262``.
    2. ``fast_time_slice`` and ``select`` return byte-identical data, time axis,
       dtype and class, including for windows that straddle a stitch, fall
       entirely inside a gap, or run off either end of the record.
    3. The fast path DECLINES (returns None, so the caller falls back to
       ``select``) on a multi-trial segment and on a time axis with duplicated
       or non-monotonic timestamps, where a contiguous index range is not
       equivalent to Wonambi's value-based selection.
    """
    print("\nTesting fast_time_slice boundary convention:")

    from wonambi.datatype import ChanTime
    from wonambi.trans import select
    from turtlewave_hdEEG import dbwrite

    data = _gappy_chantime()
    t = data.axis['time'][0]
    s_freq = data.s_freq

    # (1) half-open: [t[k], t[k + m]) keeps exactly m samples, t[k]..t[k+m-1]
    for k, m in [(0, 1), (0, 256), (137, 640), (int(29 * s_freq), 512)]:
        t0, t1 = float(t[k]), float(t[k + m])
        got = dbwrite.fast_time_slice(data, t0, t1).axis['time'][0]
        assert got.size == m, (
            f"[{t0}, {t1}) must keep {m} samples, kept {got.size}")
        assert got[0] == t[k], "window start must be INCLUSIVE"
        assert got[-1] == t[k + m - 1], "window end must be EXCLUSIVE"
    print("   [ok] interval is half-open [t0, t1)")

    # (2) byte-identical to select, including across stitches and off the ends
    stitch = int(np.argmax(np.diff(t) > 2 / s_freq))
    windows = [(float(t[0]), float(t[0]) + 1.0),
               (float(t[stitch]) - 0.5, float(t[stitch + 1]) + 0.5),
               (float(t[stitch]) + 1e-6, float(t[stitch + 1]) - 1e-6),
               (-10.0, float(t[0]) + 0.25),
               (float(t[-1]) - 0.25, float(t[-1]) + 10.0),
               (1e9, 1e9 + 1.0),
               (5.0, 5.0)]
    for t0, t1 in windows:
        fast = dbwrite.fast_time_slice(data, t0, t1)
        ref = select(data, time=(t0, t1))
        assert fast is not None, f"fast path declined a valid window {t0, t1}"
        assert type(fast) is type(ref)
        assert fast.s_freq == ref.s_freq
        assert fast.data[0].dtype == ref.data[0].dtype, (t0, t1)
        assert fast.data[0].shape == ref.data[0].shape, (t0, t1)
        assert fast.data[0].tobytes() == ref.data[0].tobytes(), (
            f"data bytes differ for window {t0, t1}")
        assert fast.axis['time'][0].tobytes() == \
            ref.axis['time'][0].tobytes(), (
            f"time axis bytes differ for window {t0, t1}")
        assert np.array_equal(fast.axis['chan'][0], ref.axis['chan'][0])
    print(f"   [ok] byte-identical to select over {len(windows)} windows "
          f"(stitch, gap, both ends, empty)")

    # make_param_segment must agree with the select-based window it replaced
    for start, end in [(float(t[300]), float(t[300]) + 0.8),
                       (float(t[stitch]) - 0.2, float(t[stitch]) + 0.2)]:
        seg = dbwrite.make_param_segment(data, start, end, 'spindle',
                                         'NREM2', 'E1')
        ref = select(data, time=(max(0.0, start - 0.1), end + 0.1))
        assert seg['data'].data[0].tobytes() == ref.data[0].tobytes()
        assert seg['data'].axis['time'][0].tobytes() == \
            ref.axis['time'][0].tobytes()
    print("   [ok] make_param_segment reproduces the select-based window "
          "(0.1 s buffer)")

    # (3a) a NaN end bound must DECLINE, not return the rest of the night.
    # searchsorted sorts NaN last, so an unguarded `hi` would be len(t) while
    # select's mask `(values < nan)` is all-False. This is the one input where
    # the fast path would otherwise hand event_params a 50 s window and get a
    # plausible-looking amplitude and power out of it instead of nothing.
    for t0, t1 in [(float(t[10]), float('nan')), (float('nan'), float(t[500])),
                   (float(t[10]), float('inf')), (float('-inf'), float(t[500])),
                   (float(t[10]), None), (None, float(t[500]))]:
        assert dbwrite.fast_time_slice(data, t0, t1) is None, (
            f"non-finite bound {t0, t1} must decline, not slice")
    nan_ref = select(data, time=(float(t[10]), float('nan')))
    assert nan_ref.axis['time'][0].size == 0, (
        "select's NaN behaviour changed; the guard's premise no longer holds")
    nan_seg = dbwrite.make_param_segment(data, float(t[10]), float('nan'),
                                         'spindle', 'NREM2', 'E1')
    assert nan_seg['data'].axis['time'][0].size == 0, (
        "a NaN event end produced a non-empty measurement window")
    print("   [ok] non-finite bounds decline; a NaN end yields an EMPTY window, "
          "matching select, not the rest of the recording")

    # (3b) a non-float64 time axis must decline. NumPy 1.26 value-based casting
    # evaluates select's `t0 <= values` in float32 while searchsorted compares
    # in float64, so the two disagree by one sample on about half of windows.
    f32 = ChanTime()
    f32.s_freq = s_freq
    for axis_name in ('chan', 'time'):
        f32.axis[axis_name] = np.empty(1, dtype='O')
    f32.data = np.empty(1, dtype='O')
    f32.axis['chan'][0] = data.axis['chan'][0]
    f32.axis['time'][0] = t.astype('float32')
    f32.data[0] = data.data[0]
    assert f32.axis['time'][0].dtype == np.float32
    assert dbwrite.fast_time_slice(f32, float(t[10]), float(t[500])) is None, (
        "a float32 time axis must decline: select compares in float32, "
        "searchsorted in float64")
    print("   [ok] non-float64 time axis declines (float32 casting divergence)")

    # (3c) the axis/data shape guard. `read_data(concat_chan=True)` ravels the
    # data to 1-D while leaving the full time axis in place, so the time axis
    # no longer describes the array; slicing that by index silently returns
    # samples from the wrong channel.
    ravelled = ChanTime()
    ravelled.s_freq = s_freq
    for axis_name in ('chan', 'time'):
        ravelled.axis[axis_name] = np.empty(1, dtype='O')
    ravelled.data = np.empty(1, dtype='O')
    ravelled.axis['chan'][0] = np.array([', '.join(data.axis['chan'][0])])
    ravelled.axis['time'][0] = t
    ravelled.data[0] = np.ravel(data.data[0])          # 1-D: ndim 1 vs 2 axes
    assert dbwrite.fast_time_slice(
        ravelled, float(t[10]), float(t[500])) is None, (
        "a ravelled concat_chan segment must decline: its data is 1-D while "
        "the segment still declares two axes")

    short = ChanTime()
    short.s_freq = s_freq
    for axis_name in ('chan', 'time'):
        short.axis[axis_name] = np.empty(1, dtype='O')
    short.data = np.empty(1, dtype='O')
    short.axis['chan'][0] = data.axis['chan'][0]
    short.axis['time'][0] = t
    short.data[0] = data.data[0][:, :t.size // 2]      # right ndim, wrong len
    assert dbwrite.fast_time_slice(
        short, float(t[10]), float(t[500])) is None, (
        "a data array shorter than its time axis must decline")
    print("   [ok] axis/data shape guard declines the ravelled concat_chan "
          "segment and a short data array")

    # (3) the fast path must decline where index slicing is not equivalent
    multi = ChanTime()
    multi.s_freq = s_freq
    for axis_name in ('chan', 'time'):
        multi.axis[axis_name] = np.empty(2, dtype='O')
    multi.data = np.empty(2, dtype='O')
    for i in range(2):
        multi.axis['chan'][i] = data.axis['chan'][0]
        multi.axis['time'][i] = t[:1000] + i * 1000.0
        multi.data[i] = data.data[0][:, :1000]
    assert dbwrite.fast_time_slice(multi, float(t[10]), float(t[500])) is None, (
        "multi-trial segment must fall back to select")

    dup = ChanTime()
    dup.s_freq = s_freq
    for axis_name in ('chan', 'time'):
        dup.axis[axis_name] = np.empty(1, dtype='O')
    dup.data = np.empty(1, dtype='O')
    dup.axis['chan'][0] = data.axis['chan'][0]
    dup.axis['time'][0] = np.concatenate([t[:1000], t[:1000]])
    dup.data[0] = np.hstack([data.data[0][:, :1000]] * 2)
    assert dbwrite.fast_time_slice(dup, float(t[10]), float(t[500])) is None, (
        "duplicated timestamps must fall back to select")
    # ...and make_param_segment still returns a usable window via select
    fallback = dbwrite.make_param_segment(dup, float(t[10]), float(t[500]),
                                          'spindle', 'NREM2', 'E1')
    assert fallback is not None and fallback['data'].axis['time'][0].size > 0
    print("   [ok] declines multi-trial and duplicated-timestamp axes, "
          "caller falls back to select")

    # the monotonicity memo must not survive its time array being replaced
    assert dbwrite.fast_time_slice(data, float(t[10]), float(t[500])) \
        is not None
    data.axis['time'][0] = np.concatenate([t[:1000], t[:1000]])
    data.data[0] = np.hstack([data.data[0][:, :1000]] * 2)
    assert dbwrite.fast_time_slice(data, float(t[10]), float(t[500])) is None, (
        "cached monotonicity verdict outlived the time axis it described")
    print("   [ok] monotonicity memo invalidates when the time axis is "
          "replaced")


def test_package_structure():
    """Test the overall package structure"""
    print("\n6. Testing package structure:")
    
    # Check top-level components
    components = [item for item in dir(turtlewave_hdEEG) if not item.startswith('_')]
    print(f"Top-level components: {components}")
    
    # Check for specific components
    expected_components = ['ParalEvents', 'CustomAnnotations', 'LargeDataset', 'XLAnnotations','ImprovedDetectSpindle']
    for comp in expected_components:
        assert comp in components, f"{comp} should be available at the top level"
    print("[ok] All expected top-level components are available")

def test_density_with_bare_subject_id():
    """A driver-shaped call with a bare subject id must return a density.

    Every batch driver passes its ``--subject`` value straight through, and in
    the cluster deployment that value is the bare directory name (``10sd``)
    while detection stores the canonical ``sub-10sd``. When the read path did
    not normalise it, no run produced any density at all -- the feature this
    release is named for silently reported "unavailable" everywhere. This
    guards that exact round trip: write with one spelling, read with the other.
    """
    print("\n9. Testing density with a bare (unnormalised) subject id:")

    import tempfile
    import logging
    from turtlewave_hdEEG import dbwrite, ParalSWA
    from turtlewave_hdEEG.density import event_density

    tmp = tempfile.mkdtemp(prefix='tw_density_')
    db = os.path.join(tmp, 'neural_events.db')
    ParalSWA(None, None, log_level=logging.CRITICAL).initialize_sqlite_database(db)
    conn = dbwrite.open_write_connection(db)
    try:
        dbwrite.ensure_direct_write_schema(conn)
        # Detection side: stores the canonical 'sub-10sd'.
        for i in range(30):
            t = 100.0 + i
            conn.execute(
                "INSERT OR REPLACE INTO events (uuid, event_type, channel, "
                "start_time, end_time, duration, stage, method, freq_lower, "
                "freq_upper) VALUES (?,?,?,?,?,?,?,?,?,?)",
                (dbwrite.event_uuid5('spindle', 'C3', t, 'Moelle2011', 11, 16,
                                     'NREM2'),
                 'spindle', 'C3', t, t + 1.0, 1.0, 'NREM2', 'Moelle2011',
                 11.0, 16.0))
        dbwrite.record_analysed_time(conn, '10sd', 'NREM2', 3000.0,
                                     artefact_seconds_excluded=0.0)
        dbwrite.upsert_processing_status(conn, 'spindle', 'C3', 'Moelle2011',
                                         11.0, 16.0, 'NREM2', True)
        conn.commit()
    finally:
        conn.close()

    stored = sqlite3.connect(db).execute(
        "SELECT DISTINCT subject FROM analysed_time").fetchall()
    assert stored == [('sub-10sd',)], f"write side did not normalise: {stored}"
    print(f"[ok] detection stored the subject as {stored[0][0]!r}")

    # Reader side: the driver's bare CLI value.
    for asked in ('10sd', 'sub-10sd'):
        df = event_density(db, event_type='spindle', method='Moelle2011',
                           stage=['NREM2'], subject=asked)
        assert len(df) == 1, f"subject={asked!r} returned {len(df)} rows"
        density = float(df['density_per_min'].iloc[0])
        assert abs(density - 0.6) < 1e-9, \
            f"subject={asked!r} gave density {density}, expected 0.6"
        print(f"[ok] event_density(subject={asked!r}) -> "
              f"{density:.4f}/min over {df['analysed_minutes'].iloc[0]:.1f} min")

    # read_analysed_time must normalise too.
    rows = dbwrite.read_analysed_time(db, subject='10sd')
    assert rows, "read_analysed_time(subject='10sd') found no denominator"
    print(f"[ok] read_analysed_time(subject='10sd') -> {len(rows)} denominator(s)")

    shutil.rmtree(tmp, ignore_errors=True)


def test_density_identity_axis():
    """A (detector, stage) combination that was never searched gets NO row.

    ``analysed_time`` is keyed on (subject, stage, rejection settings) and is
    shared by every detector that ever ran on the recording. Crossing that
    stage set with the detectors present would report, say, a K-complex
    density of 0.0/min in a stage the K-complex detector never searched --
    a hard zero against a real denominator, which is a fabricated result, not
    a conservative one. The stage scope must be resolved per
    ``(event_type, method)`` from that run's own recorded scope.
    """
    print("\n10. Testing the density identity axis (per-detector stage scope):")

    import tempfile
    import logging
    from turtlewave_hdEEG import dbwrite, ParalSWA
    from turtlewave_hdEEG.density import event_density

    tmp = tempfile.mkdtemp(prefix='tw_identity_')
    db = os.path.join(tmp, 'neural_events.db')
    ParalSWA(None, None, log_level=logging.CRITICAL).initialize_sqlite_database(db)
    conn = dbwrite.open_write_connection(db)
    try:
        dbwrite.ensure_direct_write_schema(conn)

        def add(ch, event_type, method, stage, n, band):
            for i in range(n):
                t = 100.0 + i + (abs(hash((ch, event_type, method, stage))) % 97)
                conn.execute(
                    "INSERT OR REPLACE INTO events (uuid, event_type, channel, "
                    "start_time, end_time, duration, stage, method, "
                    "freq_lower, freq_upper) VALUES (?,?,?,?,?,?,?,?,?,?)",
                    (dbwrite.event_uuid5(event_type, ch, t, method, band[0],
                                         band[1], stage),
                     event_type, ch, t, t + 1.0, 1.0, stage, method,
                     band[0], band[1]))

        # Slow waves searched NREM2 only; spindles searched NREM2 and NREM3.
        add('C3', 'slow_wave', 'Massimini2004', 'NREM2', 50, (0.5, 4.0))
        add('C3', 'spindle', 'Moelle2011', 'NREM2', 30, (11.0, 16.0))
        add('C3', 'spindle', 'Moelle2011', 'NREM3', 20, (11.0, 16.0))
        dbwrite.record_analysed_time(conn, 'sub-A', 'NREM2', 3000.0,
                                     artefact_seconds_excluded=0.0)
        dbwrite.record_analysed_time(conn, 'sub-A', 'NREM3', 1500.0,
                                     artefact_seconds_excluded=0.0)
        dbwrite.upsert_processing_status(conn, 'slow_wave', 'C3',
                                         'Massimini2004', 0.5, 4.0, 'NREM2',
                                         True)
        dbwrite.upsert_processing_status(conn, 'spindle', 'C3', 'Moelle2011',
                                         11.0, 16.0, 'NREM2NREM3', True)
        conn.commit()
    finally:
        conn.close()

    df = event_density(db)          # the flagship read API on its defaults
    combos = {(r.event_type, r.method, r.stage) for r in df.itertuples()}
    assert ('slow_wave', 'Massimini2004', 'NREM3') not in combos, \
        "fabricated a slow-wave row for a stage that detector never searched"
    assert ('slow_wave', 'Massimini2004', 'NREM2') in combos
    assert ('spindle', 'Moelle2011', 'NREM2') in combos
    assert ('spindle', 'Moelle2011', 'NREM3') in combos
    assert len(df) == 3, f"expected 3 rows, got {len(df)}:\n{df}"
    print(f"[ok] event_density(db) returned {len(df)} rows, none fabricated")

    sw = df[df['event_type'] == 'slow_wave'].iloc[0]
    assert abs(float(sw['density_per_min']) - 1.0) < 1e-9
    print(f"[ok] slow_wave/NREM2 = {float(sw['density_per_min']):.4f}/min "
          f"over {float(sw['analysed_minutes']):.1f} min")

    # Pooling is per identity: the slow-wave row must not gain NREM3's time.
    pooled = event_density(db, combine_stages=True)
    sw_p = pooled[pooled['event_type'] == 'slow_wave'].iloc[0]
    sp_p = pooled[pooled['event_type'] == 'spindle'].iloc[0]
    assert sw_p['stage'] == 'NREM2', f"slow wave pooled as {sw_p['stage']!r}"
    assert abs(float(sw_p['analysed_minutes']) - 50.0) < 1e-9
    assert sp_p['stage'] == 'NREM2+NREM3'
    assert abs(float(sp_p['analysed_minutes']) - 75.0) < 1e-9
    print(f"[ok] pooled per identity: slow_wave over {sw_p['stage']} "
          f"({float(sw_p['analysed_minutes']):.1f} min), spindle over "
          f"{sp_p['stage']} ({float(sp_p['analysed_minutes']):.1f} min)")

    shutil.rmtree(tmp, ignore_errors=True)


def test_density_multi_method_run():
    """A multi-method run must not invent an identity or lose its zeros.

    ``processing_status.method`` holds the run's JOINED method set
    (``'Moelle2011_Wamsley2012'``) while ``events.method`` holds the single
    method that detected each event. Labelling zero rows with the joined
    string produces an identity that appears nowhere in ``events`` -- a hard
    0.0/min against a real denominator -- and the channel that ran but fired
    nothing then gets no row under either real method, which defeats
    ``include_zero_channels`` exactly where it matters. Every earlier version
    of this test was single-method, which is why that survived.
    """
    print("\n11. Testing density on a multi-method run:")

    import tempfile
    import logging
    from turtlewave_hdEEG import dbwrite, ParalSWA
    from turtlewave_hdEEG.density import event_density, format_density_table

    tmp = tempfile.mkdtemp(prefix='tw_multimethod_')
    db = os.path.join(tmp, 'neural_events.db')
    ParalSWA(None, None, log_level=logging.CRITICAL).initialize_sqlite_database(db)
    conn = dbwrite.open_write_connection(db)
    try:
        dbwrite.ensure_direct_write_schema(conn)

        def add(ch, method, n):
            for i in range(n):
                t = 100.0 + i + (abs(hash((ch, method))) % 97)
                conn.execute(
                    "INSERT OR REPLACE INTO events (uuid, event_type, channel, "
                    "start_time, end_time, duration, stage, method, "
                    "freq_lower, freq_upper) VALUES (?,?,?,?,?,?,?,?,?,?)",
                    (dbwrite.event_uuid5('spindle', ch, t, method, 11, 16,
                                         'NREM2'),
                     'spindle', ch, t, t + 1.0, 1.0, 'NREM2', method,
                     11.0, 16.0))

        # One run, two methods, three channels. Fz ran and fired nothing.
        add('Cz', 'Moelle2011', 20)
        add('Cz', 'Wamsley2012', 10)
        add('Pz', 'Moelle2011', 5)
        dbwrite.record_analysed_time(conn, 'sub-A', 'NREM2', 600.0,
                                     artefact_seconds_excluded=0.0)
        for ch in ('Cz', 'Pz', 'Fz'):
            dbwrite.upsert_processing_status(
                conn, 'spindle', ch, 'Moelle2011_Wamsley2012', 11.0, 16.0,
                'NREM2', True)
        conn.commit()
    finally:
        conn.close()

    df = event_density(db)
    methods = set(df['method'])
    assert 'Moelle2011_Wamsley2012' not in methods, \
        f"fabricated the joined method as an identity: {sorted(methods)}"
    assert methods == {'Moelle2011', 'Wamsley2012'}, sorted(methods)
    print(f"[ok] identities are the real per-event methods: {sorted(methods)}")

    # 3 channels x 2 methods, every combination present exactly once.
    assert len(df) == 6, f"expected 6 rows, got {len(df)}:\n{df}"
    channels = set(df['channel'])
    assert channels == {'Cz', 'Pz', 'Fz'}, sorted(channels)
    for m in ('Moelle2011', 'Wamsley2012'):
        got = set(df[df['method'] == m]['channel'])
        assert got == {'Cz', 'Pz', 'Fz'}, f"{m} covered {sorted(got)}"
    print(f"[ok] {len(df)} rows = 3 channels x 2 methods, Fz included in both")

    fz = df[df['channel'] == 'Fz']
    assert (fz['n_events'] == 0).all()
    assert (fz['density_per_min'] == 0.0).all()
    assert (fz['analysed_minutes'] == 10.0).all()
    print("[ok] Fz (ran, fired nothing) -> 0 events, 0.000/min over 10.0 min "
          "under BOTH methods")

    moelle = df[df['method'] == 'Moelle2011'].set_index('channel')
    assert abs(float(moelle.loc['Cz', 'density_per_min']) - 2.0) < 1e-9
    assert abs(float(moelle.loc['Pz', 'density_per_min']) - 0.5) < 1e-9
    print(f"[ok] Moelle2011: Cz={float(moelle.loc['Cz','density_per_min']):.3f}"
          f"/min, Pz={float(moelle.loc['Pz','density_per_min']):.3f}/min, "
          f"Fz=0.000/min")

    # The montage summary must count the montage, not a phantom.
    rendered = format_density_table(df[df['method'] == 'Moelle2011'])
    assert '3 channel(s)' in rendered, rendered
    print("[ok] format_density_table reports '3 channel(s)' for a 3-channel "
          "montage")

    shutil.rmtree(tmp, ignore_errors=True)


def test_cycle_subject_spelling_delete():
    """Re-running the cycle writers must replace old-spelling rows, not add to them.

    The writers normalise the subject before inserting, so a row written
    earlier under the bare folder name -- which the cycle how-to tells users
    to pass -- is not matched by a delete on the canonical id. Without the
    widened delete the insert adds a *second* row: ``sleep_cycles`` ends up
    with both spellings, and ``stage_durations`` (``PRIMARY KEY (subject)``,
    one row per recording by contract) doubles any total taken over it.
    """
    print("\n12. Testing the cycle subject-spelling delete:")

    import tempfile
    import logging
    from turtlewave_hdEEG import dbwrite, ParalSWA, ParalCycles

    tmp = tempfile.mkdtemp(prefix='tw_spelling_')
    db = os.path.join(tmp, 'neural_events.db')
    ParalSWA(None, None, log_level=logging.CRITICAL).initialize_sqlite_database(db)
    conn = dbwrite.open_write_connection(db)
    try:
        # Pre-existing rows, written under the BARE id by an earlier run.
        conn.execute(
            "INSERT INTO sleep_cycles (subject, method, cycle_number, "
            "nrem_start, nrem_end, rem_start, rem_end, nrem_dur_min, "
            "nrem_n23_dur_min, rem_dur_min, cycle_dur_min) "
            "VALUES ('10sd','2022',1,0,600,600,900,10.0,8.0,5.0,15.0)")
        conn.execute(
            "INSERT INTO stage_durations (subject, epoch_length, wake_min, "
            "n1_min, n2_min, n3_min, rem_min, artefact_min, total_min) "
            "VALUES ('10sd',30,60.0,20.0,150.0,90.0,80.0,0.0,400.0)")
        conn.commit()
    finally:
        conn.close()

    cyc = ParalCycles(annotations=None, subject='10sd',
                      log_level=logging.CRITICAL)
    cycles = [{'method': '2022', 'cycle_number': 1, 'nrem_start_sec': 0.0,
               'nrem_end_sec': 600.0, 'rem_end_sec': 900.0,
               'nrem_dur_min': 10.0, 'nrem_n23_dur_min': 8.0,
               'rem_dur_min': 5.0, 'cycle_dur_min': 15.0}]
    durations = {'epoch_length': 30, 'wake_min': 60.0, 'n1_min': 20.0,
                 'n2_min': 150.0, 'n3_min': 90.0, 'rem_min': 80.0,
                 'artefact_min': 0.0, 'total_min': 400.0}
    cyc.store_cycles_to_database(cycles, db, subject='10sd')
    cyc.store_stage_durations(durations, db, subject='10sd')

    conn = sqlite3.connect(db)
    try:
        cycle_rows = conn.execute(
            "SELECT subject, method, cycle_number FROM sleep_cycles").fetchall()
        dur_rows = conn.execute(
            "SELECT subject, total_min FROM stage_durations").fetchall()
        total = conn.execute(
            "SELECT SUM(total_min) FROM stage_durations").fetchone()[0]
    finally:
        conn.close()

    assert len(cycle_rows) == 1, f"sleep_cycles duplicated: {cycle_rows}"
    assert cycle_rows[0][0] == 'sub-10sd', cycle_rows
    print(f"[ok] sleep_cycles: 1 row, {cycle_rows[0][0]!r}")

    assert len(dur_rows) == 1, f"stage_durations duplicated: {dur_rows}"
    assert dur_rows[0][0] == 'sub-10sd', dur_rows
    print(f"[ok] stage_durations: 1 row, {dur_rows[0][0]!r}")

    assert total == 400.0, f"SUM(total_min) = {total}, expected 400.0"
    print(f"[ok] SELECT SUM(total_min) = {total} (not 800.0)")

    shutil.rmtree(tmp, ignore_errors=True)


def test_pac_twin_delete_is_scoped():
    """The pac_coupling twin delete must remove the twin and nothing else.

    ``subject`` is part of the natural key and is normalised on the way in, so
    a row written earlier under another spelling of the same recording is a
    *different* key and ``INSERT OR REPLACE`` would leave it as a duplicate.
    The twin is deleted first -- but that delete carries the row's whole
    natural key, so it must not touch a neighbour differing in any one
    component. This is the highest-consequence delete in the package; the
    seven near misses below pin every column of the key.
    """
    print("\n13. Testing the scope of the pac_coupling twin delete:")

    import tempfile
    import logging
    from turtlewave_hdEEG import dbwrite, ParalPAC

    tmp = tempfile.mkdtemp(prefix='tw_pactwin_')
    db = os.path.join(tmp, 'neural_events.db')

    base = dict(channel='C3', event_type='slow_wave', method='Staresina2015',
                stage='NREM2', phase_freq_lower=0.5, phase_freq_upper=1.25,
                amp_freq_lower=11.0, amp_freq_upper=16.0)

    # The twin, then one neighbour per key column, then a different subject.
    rows = [
        ('twin (differs only in subject spelling)', dict(base, subject='10sd')),
        ('neighbour: channel', dict(base, subject='10sd', channel='C4')),
        ('neighbour: event_type', dict(base, subject='10sd',
                                       event_type='spindle')),
        ('neighbour: method', dict(base, subject='10sd', method='Ngo2015')),
        ('neighbour: stage', dict(base, subject='10sd', stage='NREM3')),
        ('neighbour: amp_freq_lower', dict(base, subject='10sd',
                                           amp_freq_lower=12.0)),
        ('neighbour: phase_freq_lower', dict(base, subject='10sd',
                                             phase_freq_lower=0.75)),
        ('different subject entirely', dict(base, subject='sub-OTHER')),
    ]

    conn = dbwrite.open_write_connection(db)
    try:
        dbwrite.ensure_pac_schema(conn)
        for label, r in rows:
            conn.execute(
                "INSERT INTO pac_coupling (subject, channel, event_type, "
                "method, stage, phase_freq_lower, phase_freq_upper, "
                "amp_freq_lower, amp_freq_upper, n_events) "
                "VALUES (?,?,?,?,?,?,?,?,?,?)",
                (r['subject'], r['channel'], r['event_type'], r['method'],
                 r['stage'], r['phase_freq_lower'], r['phase_freq_upper'],
                 r['amp_freq_lower'], r['amp_freq_upper'], 111))
        conn.commit()
        before = conn.execute("SELECT COUNT(*) FROM pac_coupling").fetchone()[0]
    finally:
        conn.close()
    assert before == 8, f"fixture built {before} rows, expected 8"
    print(f"[ok] fixture: {before} rows (1 twin + 6 near misses + 1 other "
          f"subject)")

    class _FakeDataset:
        filename = os.path.join(tmp, 'x.set')
        header = {'s_freq': 100.0}

    pac = ParalPAC(dataset=_FakeDataset(), rootpath=tmp,
                   log_level=logging.CRITICAL)
    stats = pac.store_pac_to_database(
        db_path=db, subject='10sd', event_type='slow_wave',
        method='Staresina2015', stage='NREM2', phase_freq=(0.5, 1.25),
        amp_freq=(11.0, 16.0), idpac=(1, 2, 4),
        results={'C3': {'0.5-1.25Hz_11-16Hz': {
            'mi_raw': 0.17, 'mi_norm': 0.17, 'pval': 0.49,
            'preferred_phase_rad': -1.14, 'preferred_phase_deg': -65.3,
            'mean_vector_length': 0.0801, 'rho': -0.88, 'rayleigh_z': 2.2,
            'rayleigh_p': 0.1, 'n_segments': 351, 'outputfile': None,
            'csv_written': False, 'amp_file': 'x.npy'}}})
    assert stats.get('ok'), stats

    conn = sqlite3.connect(db)
    try:
        after = conn.execute("SELECT COUNT(*) FROM pac_coupling").fetchone()[0]
        survivors = set(conn.execute(
            "SELECT subject, channel, event_type, method, stage, "
            "phase_freq_lower, amp_freq_lower FROM pac_coupling"))
    finally:
        conn.close()

    assert after == 8, f"{before} rows in, {after} out (expected 8)"
    print(f"[ok] {before} rows in, {after} rows out")

    canonical = ('sub-10sd', 'C3', 'slow_wave', 'Staresina2015', 'NREM2',
                 0.5, 11.0)
    assert canonical in survivors, "the canonical row was not written"
    twin = ('10sd', 'C3', 'slow_wave', 'Staresina2015', 'NREM2', 0.5, 11.0)
    assert twin not in survivors, "the old-spelling twin survived"
    print("[ok] the twin was replaced by the canonical row")

    for label, r in rows[1:]:
        key = (r['subject'], r['channel'], r['event_type'], r['method'],
               r['stage'], r['phase_freq_lower'], r['amp_freq_lower'])
        assert key in survivors, f"collateral damage to {label}: {key}"
    print(f"[ok] all {len(rows) - 1} neighbours intact (channel, event_type, "
          f"method, stage, amp_freq, phase_freq, other subject)")

    shutil.rmtree(tmp, ignore_errors=True)


def _pac_coupled_recording(tmp, n_events=50, s_freq=128.0, seed=0):
    """Write an EDF carrying phase-amplitude-coupled slow waves, plus its events.

    Each event is one slow oscillation of jittered period (0.85-1.6 s, i.e.
    0.6-1.2 Hz) with a 13.5 Hz burst whose envelope follows the cosine of the
    slow-wave phase, so sigma amplitude peaks at the slow wave's positive
    peak. The jitter matters: with every event the same length the
    concatenated signal is strictly periodic and the time-lag surrogates
    (``idpac[1] = 3``) reproduce the coupling, driving the z-score to zero.

    Parameters
    ----------
    tmp : str
        Directory to write the EDF and the events database into.
    n_events : int, optional
        Number of coupled slow waves. Default ``50`` -- exactly one surrogate
        block, so no incomplete block is padded by resampling.
    s_freq : float, optional
        Sampling frequency in Hz. Default ``128.0``.
    seed : int, optional
        Seed for the noise, the event periods and the inter-event gaps.
        Default ``0``.

    Returns
    -------
    tuple
        ``(dataset, db_path)`` -- a ``wonambi.Dataset`` over the written EDF
        and the path to a SQLite database whose ``events`` table holds one
        ``slow_wave`` row per event on channel ``Cz``.
    """
    import uuid as _uuid
    from wonambi import Dataset
    from wonambi.ioeeg import write_edf
    from wonambi.utils.simulate import create_data

    rng = np.random.RandomState(seed)
    events = []
    onset = 5.0
    for _ in range(n_events):
        period = rng.uniform(0.85, 1.6)
        events.append((onset, period))
        onset += period + 2.0 + rng.uniform(0, 3.0)

    duration = onset + 10.0
    n_samples = int(duration * s_freq)
    t = np.arange(n_samples) / s_freq
    sig = rng.randn(n_samples) * 4.0
    for start, period in events:
        window = (t >= start - 0.5) & (t < start + period + 0.5)
        tt = t[window] - start
        sw_phase = 2 * np.pi * tt / period - np.pi / 2
        slow = 60.0 * np.sin(sw_phase)
        envelope = 12.0 * (1 + np.cos(sw_phase)) / 2
        sigma = envelope * np.sin(2 * np.pi * 13.5 * tt)
        sig[window] += (slow + sigma) * np.hanning(window.sum())

    data = create_data(datatype='ChanTime', n_trial=1, s_freq=s_freq,
                       chan_name=['Cz'], time=(0, duration))
    n_time = len(data.axis['time'][0])
    data.data[0] = np.asarray(sig[:n_time], dtype='f')[None, :]
    edf = os.path.join(tmp, 'sub-PAC.edf')
    write_edf(data, edf)

    db_path = os.path.join(tmp, 'neural_events.db')
    conn = sqlite3.connect(db_path)
    try:
        conn.execute("""
        CREATE TABLE events (
            uuid TEXT PRIMARY KEY, event_type TEXT, channel TEXT,
            start_time REAL, end_time REAL, duration REAL, stage TEXT,
            method TEXT, freq_lower REAL, freq_upper REAL)""")
        for start, period in events:
            conn.execute(
                "INSERT INTO events VALUES (?,?,?,?,?,?,?,?,?,?)",
                (str(_uuid.uuid4()), 'slow_wave', 'Cz', start, start + period,
                 period, 'NREM2', 'Massimini2004', 0.1, 4.0))
        conn.commit()
    finally:
        conn.close()

    return Dataset(edf), db_path


def test_pac_mi_raw_is_the_unnormalised_modulation_index():
    """``mi_raw`` must hold the raw Tort MI, not a second copy of ``mi_norm``.

    ``pac.fit`` RETURNS the surrogate-normalised estimate (a z-score under the
    default ``idpac=(2, 3, 4)``) and keeps the unnormalised one in
    ``pac.pac``. Both stored columns used to be the returned value, so every
    ``pac_coupling.mi_raw`` written before 4.4 was a z-score filed under a
    raw-MI name -- silently, since a z-score is a plausible-looking number.
    The two scales are pinned here: the raw MI is a Kullback-Leibler
    divergence over ``log(nbins)``, bounded by 1; the z-score is unbounded and
    well above 2 on strongly coupled data.
    """
    print("\n13b. Testing that PAC mi_raw is the unnormalised modulation "
          "index:")

    import logging
    import warnings
    from turtlewave_hdEEG import ParalPAC

    tmp = tempfile.mkdtemp(prefix='tw_pacmi_')
    try:
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            dataset, db_path = _pac_coupled_recording(tmp)

            pac = ParalPAC(dataset=dataset, rootpath=tmp,
                           log_level=logging.CRITICAL)

            def run(idpac):
                pac.analyze_pac(
                    chan=['Cz'], stage=['NREM2'], idpac=idpac,
                    phase_freq=(0.5, 1.25), amp_freq=(11, 16),
                    use_detected_events=True, event_type='slow_wave',
                    event_opts={'buffer': 1.0, 'sw_method': 'Massimini2004'},
                    db_path=db_path, out_dir=os.path.join(tmp, 'pac_out'),
                    write_db=False, write_csv=True)
                entry = pac.tracking['event_pac']['Cz']['0.5-1.25Hz_11-16Hz']
                csv = pd.read_csv(entry['outputfile'])
                return entry, csv

            z_entry, z_csv = run((2, 3, 4))
            raw, norm = z_entry['mi_raw'], z_entry['mi_norm']
            print(f"[info] idpac=(2,3,4): mi_raw={raw:.6f}, mi_norm={norm:.4f} "
                  f"over {z_entry['n_segments']} coupled slow waves")

            assert raw > 0, f"mi_raw={raw} is not a positive modulation index"
            assert raw < 1, (f"mi_raw={raw} exceeds the Tort MI bound of 1; it "
                             f"is not on the raw scale")
            assert norm > 2, (f"mi_norm={norm} is not a z-score above 2 on "
                              f"strongly coupled data; the fixture is too weak "
                              f"to tell the two columns apart")
            assert raw != norm, ("mi_raw is still a copy of mi_norm")
            print(f"[ok] mi_raw is on the Tort scale (0 < {raw:.6f} < 1) and "
                  f"mi_norm is a z-score ({norm:.4f} > 2)")

            assert np.isclose(z_csv['mi_raw'][0], raw), (
                f"CSV mi_raw={z_csv['mi_raw'][0]} != tracking mi_raw={raw}")
            assert np.isclose(z_csv['mi_norm'][0], norm), (
                f"CSV mi_norm={z_csv['mi_norm'][0]} != tracking mi_norm={norm}")
            print("[ok] the per-channel CSV carries the same two values as the "
                  "in-memory result")

            # idpac[2] = 0: no normalisation, so the two are legitimately
            # equal -- and equal to the raw value of the z-scored run above,
            # which is what pins mi_raw as the UNNORMALISED estimate rather
            # than merely a different number.
            plain_entry, plain_csv = run((2, 3, 0))
            p_raw, p_norm = plain_entry['mi_raw'], plain_entry['mi_norm']
            print(f"[info] idpac=(2,3,0): mi_raw={p_raw:.6f}, "
                  f"mi_norm={p_norm:.6f}")
            assert p_raw == p_norm, (
                f"with idpac[2]=0 nothing is normalised, so mi_raw={p_raw} and "
                f"mi_norm={p_norm} must be identical")
            assert np.isclose(p_raw, raw, rtol=1e-9), (
                f"the unnormalised run gives {p_raw} but the z-scored run "
                f"reports mi_raw={raw}; mi_raw is not the unnormalised "
                f"estimate of the same data")
            assert np.isclose(plain_csv['mi_raw'][0], p_raw)
            print(f"[ok] idpac=(2,3,0): mi_raw == mi_norm == {p_raw:.6f}, "
                  f"the same value the z-scored run reports as mi_raw")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def test_pac_is_reproducible_with_a_padded_block():
    """Two PAC runs on identical input must give identical results.

    With an event count that is not a multiple of 50, the last surrogate
    block is padded by resampling its own events. That draw used the global,
    unseeded NumPy generator, so MI moved slightly run to run. The global
    generator is reseeded to different values before each run here to prove
    the result no longer depends on global RNG state.
    """
    print("\n13c. Testing that PAC is reproducible when the last block is "
          "padded:")

    import logging
    import warnings
    from turtlewave_hdEEG import ParalPAC

    tmp = tempfile.mkdtemp(prefix='tw_pacrep_')
    try:
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            # 73 events: one full block plus a 23-event block padded with 27
            # resampled events.
            dataset, db_path = _pac_coupled_recording(tmp, n_events=73)
            pac = ParalPAC(dataset=dataset, rootpath=tmp,
                           log_level=logging.CRITICAL)

            def run(global_seed):
                np.random.seed(global_seed)
                pac.analyze_pac(
                    chan=['Cz'], stage=['NREM2'], idpac=(2, 3, 4),
                    phase_freq=(0.5, 1.25), amp_freq=(11, 16),
                    use_detected_events=True, event_type='slow_wave',
                    event_opts={'buffer': 1.0, 'sw_method': 'Massimini2004'},
                    db_path=db_path, out_dir=os.path.join(tmp, 'pac_out'),
                    write_db=False, write_csv=False)
                entry = pac.tracking['event_pac']['Cz']['0.5-1.25Hz_11-16Hz']
                return {k: entry[k] for k in
                        ('n_segments', 'mi_raw', 'mi_norm', 'pval',
                         'preferred_phase_deg', 'mean_vector_length')}

            first = run(1)
            second = run(987654)
            print(f"[info] run 1: {first}")
            print(f"[info] run 2: {second}")
            assert first['n_segments'] == 73, (
                f"expected 73 segments, got {first['n_segments']}; the "
                f"fixture no longer exercises the padded block")
            for key in first:
                assert first[key] == second[key], (
                    f"{key} differs between runs: {first[key]} vs "
                    f"{second[key]}; the PAC path still draws from the "
                    f"global RNG")
            print("[ok] mi_raw, mi_norm, p-value and preferred phase are "
                  "identical across runs with different global seeds")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def _synthetic_recording(tmp, stages, s_freq=128.0, seed=0,
                         chan_names=('Cz',)):
    """Write a scored synthetic EDF and open it as a (Dataset, Annotations).

    Small enough to run three real detectors in a unit test: 30 s per
    requested stage, a continuous asymmetric slow oscillation (which
    Massimini2004/AASM and the K-complex detector both fire on) plus one
    13.5 Hz spindle burst per epoch.

    Parameters
    ----------
    tmp : str
        Directory to write the EDF and scoring XML into.
    stages : sequence of str
        Stage of each consecutive 30 s epoch, e.g.
        ``('NREM2', 'NREM2', 'NREM3', 'NREM3')``.
    s_freq : float, optional
        Sampling frequency in Hz. Default ``128.0``.
    seed : int, optional
        Seed for the noise and the per-cycle amplitude jitter. Default ``0``.
    chan_names : sequence of str, optional
        Channel names; every channel carries the same signal. Default
        ``('Cz',)``.

    Returns
    -------
    tuple
        ``(dataset, annotations)`` -- a ``wonambi.Dataset`` over the written
        EDF and a ``wonambi.attr.Annotations`` with one rater and one epoch
        per entry of ``stages``.
    """
    from wonambi import Dataset
    from wonambi.attr import Annotations
    from wonambi.attr.annotations import create_empty_annotations
    from wonambi.ioeeg import write_edf
    from wonambi.utils.simulate import create_data

    duration = 30.0 * len(stages)
    sig = _synthetic_slow_oscillation(s_freq=s_freq, duration=duration,
                                      seed=seed)
    t = np.arange(len(sig)) / s_freq
    for i in range(len(stages)):
        t0 = i * 30.0 + 20.0
        burst = (t >= t0) & (t < t0 + 1.0)
        sig[burst] += 30.0 * np.sin(2 * np.pi * 13.5 * (t[burst] - t0))

    data = create_data(datatype='ChanTime', n_trial=1, s_freq=s_freq,
                       chan_name=list(chan_names), time=(0, duration))
    data.data[0] = np.tile(
        np.asarray(sig, dtype='f')[None, :len(data.axis['time'][0])],
        (len(chan_names), 1))

    edf = os.path.join(tmp, 'sub-T.edf')
    write_edf(data, edf)
    dataset = Dataset(edf)

    xml = os.path.join(tmp, 'sub-T_scoring.xml')
    create_empty_annotations(xml, dataset)
    annot = Annotations(xml)
    # add_rater() also lays down the epoch grid; calling create_epochs() as
    # well would append a SECOND grid and get_epochs() would return both.
    annot.add_rater('tester')
    for i, stg in enumerate(stages):
        annot.set_stage_for_epoch(i * 30.0, stg, save=True)
    return dataset, annot


def test_stage_token_vocabulary():
    """Phase 0: one spelling per stage set, and one way to ask about it.

    ``join_stage_token`` is what makes ``events.stage`` an equality-comparable
    key. Without canonical ordering a caller passing ``['NREM3','NREM2']``
    writes ``'NREM3NREM2'``, which never matches the ``'NREM2NREM3'`` another
    caller wrote: the same scope becomes two tokens, every reader filtering on
    one silently misses the other, and nothing raises.

    ``stage_tokens_covering`` is the other half -- the read-side primitive that
    has to work against a per-epoch database AND a joint one, and has to
    refuse a request for a strict subset of a joint token rather than answer
    it with part of the truth.
    """
    print("\n14. Testing the stage-token vocabulary (phase 0):")

    from turtlewave_hdEEG.dbwrite import (join_stage_token, split_stage_token,
                                          stage_components,
                                          stage_tokens_covering,
                                          pooled_denominator)

    # Order-insensitivity: one SET, one spelling.
    assert join_stage_token(['NREM3', 'NREM2']) == 'NREM2NREM3'
    assert (join_stage_token(['NREM2', 'NREM3'])
            == join_stage_token(['NREM3', 'NREM2'])
            == join_stage_token({'NREM3', 'NREM2'})
            == join_stage_token('NREM2NREM3') == 'NREM2NREM3')
    assert join_stage_token(['NREM2', 'NREM2']) == 'NREM2'
    assert join_stage_token(None) == '' and join_stage_token([]) == ''
    assert join_stage_token(['Wake', 'REM', 'NREM1']) == 'NREM1REMWake'
    print("[ok] join_stage_token is order-insensitive, de-duplicating and "
          "canonical (NREM1, NREM2, NREM3, REM, Wake)")

    # Round trip.
    for stages in (['NREM2'], ['NREM2', 'NREM3'], ['NREM1', 'REM', 'Wake']):
        assert split_stage_token(join_stage_token(stages)) == sorted(
            stages, key=['NREM1', 'NREM2', 'NREM3', 'REM', 'Wake'].index)
    print("[ok] split_stage_token(join_stage_token(x)) round-trips")

    # 'REM' is a substring of 'NREM1'; the greedy longest-first split must not
    # be fooled by it.
    assert split_stage_token('NREM1REM') == ['NREM1', 'REM']
    assert stage_components('Undefined') == ['Undefined']  # forgiving on read
    print("[ok] 'NREM1REM' splits as ['NREM1', 'REM'], not as a REM run")

    # Covering, both directions.
    per_epoch = ['NREM2', 'NREM3', 'REM']
    joint = ['NREM2NREM3']
    assert stage_tokens_covering(per_epoch, ['NREM2', 'NREM3']) == ['NREM2',
                                                                    'NREM3']
    assert stage_tokens_covering(joint, ['NREM2', 'NREM3']) == ['NREM2NREM3']
    assert stage_tokens_covering(joint, 'NREM2NREM3') == ['NREM2NREM3']
    assert stage_tokens_covering(joint, ['NREM2']) == []
    assert stage_tokens_covering(per_epoch, ['NREM2']) == ['NREM2']
    assert stage_tokens_covering(per_epoch, None) == per_epoch
    print("[ok] stage_tokens_covering reads both database shapes, and refuses "
          "a strict subset of a joint token")

    # Pooled denominator: all-or-nothing.
    denom = {'NREM2': {'analysed_seconds': 1800.0,
                       'artefact_seconds_excluded': 60.0, 'source': 'detection'},
             'NREM3': {'analysed_seconds': 1200.0,
                       'artefact_seconds_excluded': 0.0, 'source': 'detection'}}
    pooled = pooled_denominator('NREM2NREM3', denom)
    assert pooled.analysed_seconds == 3000.0 and pooled.missing == []
    assert pooled.artefact_seconds_excluded == 60.0
    assert pooled.source == 'detection'
    partial = pooled_denominator('NREM2REM', denom)
    assert partial.missing == ['REM'] and partial.analysed_seconds != partial.analysed_seconds
    print(f"[ok] pooled_denominator('NREM2NREM3') = "
          f"{pooled.analysed_seconds:.0f} s; a missing component gives NaN, "
          f"never a partial sum")


def test_detectors_write_joint_stage_token():
    """Phase 1: all three detectors label a run with ONE stage token.

    The bug this closes: spindles stored the requested stage LIST, slow waves
    stored each event's own epoch stage. On a two-stage run the two never
    matched, so the PAC tab's ``JOIN events sp ON sw.stage = sp.stage`` was
    structurally unable to return a channel and the user got "No channels
    selected" with no explanation.

    Also asserts the additive ``events.epoch_stage`` column really carries the
    per-epoch value, which is what keeps an N2-vs-N3 split recoverable, and
    that a run scoped to a stage the scoring does not contain raises instead
    of stamping thousands of rows with a label nothing can contradict.
    """
    print("\n15. Testing the joint stage token written by all three detectors "
          "(phase 1):")

    import logging
    from turtlewave_hdEEG import ParalEvents, ParalSWA, ParalKC

    tmp = tempfile.mkdtemp(prefix='tw_joint_')
    try:
        dataset, annot = _synthetic_recording(
            tmp, ('NREM2', 'NREM2', 'NREM3', 'NREM3'))
        out = os.path.join(tmp, 'wonambi')
        os.makedirs(out, exist_ok=True)

        def run_all(db, stage):
            """Run all three detectors over one stage set into one database."""
            kw = dict(chan=['Cz'], stage=stage, json_dir=out, db_path=db,
                      subject='sub-T', cat=(1, 1, 1, 0))
            n = {}
            n['spindle'] = len(ParalEvents(
                dataset, annot, log_level=logging.CRITICAL).detect_spindles(
                    method='Moelle2011', frequency=(11, 16), **kw))
            # Both run on their method's published criteria: with
            # trough_duration/neg_peak_thresh/p2p_thresh left unset,
            # AASM/Massimini2004 resolves to its own (0.25, 1.0) s /
            # -40 uV / 75 uV. What is under test here is the stage
            # bookkeeping, not the morphology criteria.
            n['slow_wave'] = len(ParalSWA(
                dataset, annot, log_level=logging.CRITICAL).detect_slow_waves(
                    method='AASM/Massimini2004', frequency=(0.5, 4), **kw))
            n['k_complex'] = len(ParalKC(
                dataset, annot, log_level=logging.CRITICAL).detect_kcomplexes(
                    method='AASM/Massimini2004', frequency=(0.5, 4), **kw))
            return n

        # --- two-stage run: exactly one token, on every event type ---------
        db2 = os.path.join(out, 'neural_events.db')
        counts = run_all(db2, ['NREM2', 'NREM3'])
        assert all(counts.values()), f"a detector found nothing: {counts}"
        conn = sqlite3.connect(db2)
        try:
            by_type = dict(conn.execute(
                "SELECT event_type, COUNT(DISTINCT stage) FROM events "
                "GROUP BY event_type").fetchall())
            tokens = {r[0] for r in conn.execute(
                "SELECT DISTINCT stage FROM events")}
            epoch_stages = {r[0] for r in conn.execute(
                "SELECT DISTINCT epoch_stage FROM events")}
            ps_tokens = {r[0] for r in conn.execute(
                "SELECT DISTINCT stage FROM processing_status")}
        finally:
            conn.close()
        assert tokens == {'NREM2NREM3'}, f"events.stage = {tokens}"
        assert set(by_type) == {'spindle', 'slow_wave', 'k_complex'}, by_type
        assert set(by_type.values()) == {1}, by_type
        assert ps_tokens == {'NREM2NREM3'}, ps_tokens
        print(f"[ok] two-stage run: every event of {sorted(by_type)} carries "
              f"the single token 'NREM2NREM3' ({counts})")
        assert epoch_stages == {'NREM2', 'NREM3'}, epoch_stages
        print(f"[ok] events.epoch_stage still splits them: {sorted(epoch_stages)}")

        # --- single-stage run: the token is just that stage ----------------
        tmp1 = tempfile.mkdtemp(prefix='tw_joint1_', dir=tmp)
        db1 = os.path.join(tmp1, 'neural_events.db')
        counts1 = run_all(db1, ['NREM2'])
        assert all(counts1.values()), f"a detector found nothing: {counts1}"
        conn = sqlite3.connect(db1)
        try:
            tokens1 = {r[0] for r in conn.execute(
                "SELECT DISTINCT stage FROM events")}
        finally:
            conn.close()
        assert tokens1 == {'NREM2'}, f"events.stage = {tokens1}"
        print(f"[ok] single-stage run: token is 'NREM2' ({counts1})")

        # --- a requested stage the scoring does not contain must RAISE -----
        tmp_rem = tempfile.mkdtemp(prefix='tw_unscored_', dir=tmp)
        raised = None
        try:
            ParalEvents(dataset, annot,
                        log_level=logging.CRITICAL).detect_spindles(
                method='Moelle2011', chan=['Cz'], frequency=(11, 16),
                stage=['REM'], json_dir=out,
                db_path=os.path.join(tmp_rem, 'neural_events.db'),
                subject='sub-T', cat=(1, 1, 1, 0))
        except ValueError as e:
            raised = str(e)
        assert raised is not None, \
            "a run scoped to an unscored stage completed silently"
        assert 'REM' in raised, raised
        assert not os.path.exists(os.path.join(tmp_rem, 'neural_events.db')) \
            or sqlite3.connect(os.path.join(tmp_rem, 'neural_events.db')
                               ).execute("SELECT COUNT(*) FROM events "
                                         "WHERE 1=1").fetchone()[0] == 0
        print(f"[ok] stage=['REM'] on an N2/N3 recording raises, naming it: "
              f"{raised.splitlines()[0][:90]}...")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def test_mixed_stage_format_database_reads_back():
    """Phase 2: joint spindles and legacy per-epoch slow waves, one database.

    The realistic upgrade case: a database written by 4.2 holds per-epoch
    slow waves, and a 4.3 spindle run adds joint-token rows beside them. Every
    reader has to answer for both shapes at once, from one query, without the
    caller knowing which is which.
    """
    print("\n16. Testing a database holding BOTH stage formats (phase 2):")

    import logging
    from turtlewave_hdEEG import dbwrite, ParalSWA
    from turtlewave_hdEEG.density import event_density

    tmp = tempfile.mkdtemp(prefix='tw_mixed_')
    db = os.path.join(tmp, 'neural_events.db')
    ParalSWA(None, None, log_level=logging.CRITICAL).initialize_sqlite_database(db)
    conn = dbwrite.open_write_connection(db)
    try:
        dbwrite.ensure_direct_write_schema(conn)

        def add(event_type, method, band, token, epoch_stage, n, t0):
            for i in range(n):
                t = t0 + i * 3.0
                conn.execute(
                    "INSERT OR REPLACE INTO events (uuid, event_type, channel,"
                    " start_time, end_time, duration, stage, epoch_stage, "
                    "method, freq_lower, freq_upper) "
                    "VALUES (?,?,?,?,?,?,?,?,?,?,?)",
                    (dbwrite.event_uuid5(event_type, 'Cz', t, method, band[0],
                                         band[1], token),
                     event_type, 'Cz', t, t + 1.0, 1.0, token, epoch_stage,
                     method, band[0], band[1]))

        # 4.3 spindles: one joint token. 4.2 slow waves: per-epoch stages.
        add('spindle', 'Moelle2011', (11.0, 16.0), 'NREM2NREM3', 'NREM2', 30, 10.0)
        add('slow_wave', 'Massimini2004', (0.5, 4.0), 'NREM2', None, 20, 11.0)
        add('slow_wave', 'Massimini2004', (0.5, 4.0), 'NREM3', None, 10, 2011.0)
        dbwrite.record_analysed_time(conn, 'sub-M', 'NREM2', 1800.0,
                                     artefact_seconds_excluded=0.0)
        dbwrite.record_analysed_time(conn, 'sub-M', 'NREM3', 1200.0,
                                     artefact_seconds_excluded=0.0)
        dbwrite.upsert_processing_status(conn, 'spindle', 'Cz', 'Moelle2011',
                                         11.0, 16.0, 'NREM2NREM3', True)
        dbwrite.upsert_processing_status(conn, 'slow_wave', 'Cz',
                                         'Massimini2004', 0.5, 4.0,
                                         'NREM2NREM3', True)
        conn.commit()
    finally:
        conn.close()

    # (a) the CSV exporter finds both, under the same requested stage set.
    sp_csv = dbwrite.export_events_to_csv(
        db, 'spindle', 'Moelle2011', (11.0, 16.0), ['NREM2', 'NREM3'],
        output_dir=tmp)
    sw_csv = dbwrite.export_events_to_csv(
        db, 'slow_wave', 'Massimini2004', (0.5, 4.0), ['NREM2', 'NREM3'],
        output_dir=tmp)
    assert sp_csv and sw_csv, (sp_csv, sw_csv)
    n_sp = sum(1 for _ in open(sp_csv)) - 2      # provenance line + header
    n_sw = sum(1 for _ in open(sw_csv)) - 2
    assert (n_sp, n_sw) == (30, 30), (n_sp, n_sw)
    # Both sides of the naming convention: the filename carries the canonical
    # token, and it is the same one the database holds.
    assert os.path.basename(sp_csv).endswith('_11-16Hz_NREM2NREM3.csv'), sp_csv
    print(f"[ok] export_events_to_csv: {n_sp} joint spindles and {n_sw} "
          f"per-epoch slow waves, both via one stage request")
    print(f"     filename token matches the database token: "
          f"{os.path.basename(sp_csv)}")

    # (b) density reports both, each against its own pooled denominator.
    df = event_density(db, subject='sub-M')
    got = {(r.event_type, r.stage): (int(r.n_events),
                                     round(float(r.analysed_minutes), 4))
           for r in df.itertuples()}
    assert got[('spindle', 'NREM2NREM3')] == (30, 50.0), got
    assert got[('slow_wave', 'NREM2')] == (20, 30.0), got
    assert got[('slow_wave', 'NREM3')] == (10, 20.0), got
    print(f"[ok] event_density reads both shapes in one call: {got}")

    shutil.rmtree(tmp, ignore_errors=True)


def test_density_pools_joint_stage_token():
    """Phase 3: density's stage dimension is the run's TOKEN, pooled on read.

    ``analysed_time`` stays keyed per single scored stage -- artefact-free
    time is a property of a stage, while a joint token is a label for a run's
    scope -- so the joint denominator is assembled at read time. The four
    requests below must agree, and the fifth must decline rather than answer
    with part of the truth.
    """
    print("\n17. Testing density over a joint stage token (phase 3):")

    import logging
    from turtlewave_hdEEG import dbwrite, ParalSWA
    from turtlewave_hdEEG.density import event_density

    tmp = tempfile.mkdtemp(prefix='tw_pool_')
    db = os.path.join(tmp, 'neural_events.db')
    ParalSWA(None, None, log_level=logging.CRITICAL).initialize_sqlite_database(db)
    conn = dbwrite.open_write_connection(db)
    try:
        dbwrite.ensure_direct_write_schema(conn)
        for i in range(30):
            t = 100.0 + i * 5.0
            conn.execute(
                "INSERT OR REPLACE INTO events (uuid, event_type, channel, "
                "start_time, end_time, duration, stage, epoch_stage, method, "
                "freq_lower, freq_upper) VALUES (?,?,?,?,?,?,?,?,?,?,?)",
                (dbwrite.event_uuid5('spindle', 'C3', t, 'Moelle2011', 11, 16,
                                     'NREM2NREM3'),
                 'spindle', 'C3', t, t + 1.0, 1.0, 'NREM2NREM3',
                 'NREM2' if i < 18 else 'NREM3', 'Moelle2011', 11.0, 16.0))
        dbwrite.record_analysed_time(conn, 'sub-P', 'NREM2', 1800.0,
                                     artefact_seconds_excluded=0.0)
        dbwrite.record_analysed_time(conn, 'sub-P', 'NREM3', 1200.0,
                                     artefact_seconds_excluded=0.0)
        dbwrite.upsert_processing_status(conn, 'spindle', 'C3', 'Moelle2011',
                                         11.0, 16.0, 'NREM2NREM3', True)
        conn.commit()
    finally:
        conn.close()

    for label, stage in (('stage=None', None),
                         ("stage=['NREM2','NREM3']", ['NREM2', 'NREM3']),
                         ("stage='NREM2NREM3'", 'NREM2NREM3')):
        df = event_density(db, event_type='spindle', method='Moelle2011',
                           stage=stage, subject='sub-P')
        assert len(df) == 1, f"{label} returned {len(df)} rows:\n{df}"
        row = df.iloc[0]
        assert row['stage'] == 'NREM2NREM3', row['stage']
        assert abs(float(row['analysed_minutes']) - 50.0) < 1e-9, row
        assert abs(float(row['density_per_min']) - 0.6) < 1e-9, row
        print(f"[ok] {label:<26} -> 1 row, {float(row['analysed_minutes']):.1f} "
              f"min (1800 s + 1200 s pooled), "
              f"{float(row['density_per_min']):.3f}/min")

    # combine_stages is now a correct no-op: the token already pools.
    pooled = event_density(db, event_type='spindle', method='Moelle2011',
                           subject='sub-P', combine_stages=True)
    assert len(pooled) == 1 and pooled.iloc[0]['stage'] == 'NREM2NREM3'
    assert abs(float(pooled.iloc[0]['analysed_minutes']) - 50.0) < 1e-9
    print("[ok] combine_stages=True is a no-op on a joint token (50.0 min, "
          "not 100.0 -- the components are pooled once, not once per token)")

    # A strict subset of the token: no row, rather than 30 events over 30 min.
    subset = event_density(db, event_type='spindle', method='Moelle2011',
                           stage=['NREM2'], subject='sub-P')
    assert len(subset) == 0, f"expected no row, got:\n{subset}"
    print("[ok] stage=['NREM2'] alone returns NO row (0.0/min or 1.0/min "
          "would both be fabrications)")

    # The SQL view answers the same question without Python.
    conn = sqlite3.connect(db)
    try:
        view = conn.execute(
            "SELECT channel, stage, n_events, analysed_minutes, "
            "density_per_min, denominator_complete FROM v_event_density"
        ).fetchall()
    finally:
        conn.close()
    assert len(view) == 1, view
    assert view[0][1] == 'NREM2NREM3' and view[0][2] == 30
    assert abs(view[0][3] - 50.0) < 1e-9 and abs(view[0][4] - 0.6) < 1e-9
    assert view[0][5] == 1
    print(f"[ok] v_event_density (plain SQL, no Python): {view[0]}")

    # The view's component matching is string-based, and 'NREM1' CONTAINS
    # 'REM'. A naive substring test would give 'NREM1REM' three components
    # (NREM1, REM, and REM again from inside NREM1) and a denominator half
    # again too large. And an incomplete denominator must come back NULL, not
    # as the partial sum.
    conn = sqlite3.connect(db)
    try:
        conn.execute("UPDATE events SET stage = 'NREM1REM'")
        from turtlewave_hdEEG.utils import reject_key, DEFAULT_REJECT_TYPES
        rk = reject_key(DEFAULT_REJECT_TYPES)
        conn.execute("INSERT OR REPLACE INTO analysed_time (subject, stage, "
                     "reject_types, reject_artifacts, reject_arousals, "
                     "analysed_seconds, artefact_seconds_excluded) "
                     "VALUES ('sub-P','NREM1',?,1,1,600.0,0.0)", (rk,))
        conn.execute("INSERT OR REPLACE INTO analysed_time (subject, stage, "
                     "reject_types, reject_artifacts, reject_arousals, "
                     "analysed_seconds, artefact_seconds_excluded) "
                     "VALUES ('sub-P','REM',?,1,1,600.0,0.0)", (rk,))
        conn.commit()
        trap = conn.execute("SELECT stage, analysed_minutes, density_per_min, "
                            "denominator_complete FROM v_event_density"
                            ).fetchall()
        assert len(trap) == 1, trap
        assert trap[0][0] == 'NREM1REM'
        assert abs(trap[0][1] - 20.0) < 1e-9, trap   # 600 + 600 s, not 1800
        assert abs(trap[0][2] - 1.5) < 1e-9, trap    # 30 events / 20 min
        print(f"[ok] 'NREM1REM' pools NREM1 + REM once each ({trap[0][1]:.1f} "
              f"min): the REM-inside-NREM1 substring trap is handled")

        conn.execute("DELETE FROM analysed_time WHERE stage = 'REM'")
        conn.commit()
        partial = conn.execute(
            "SELECT analysed_minutes, density_per_min, denominator_complete "
            "FROM v_event_density").fetchall()
        assert partial == [(None, None, 0)], partial
        print("[ok] a missing component gives NULL minutes AND NULL density "
              "in the view, never the partial sum")
    finally:
        conn.close()

    shutil.rmtree(tmp, ignore_errors=True)


def test_stage_format_guard_blocks_duplicate_set():
    """Risk 1: re-detecting a pre-4.3 scope must refuse, not silently double it.

    ``event_uuid5`` hashes the stage, so re-running a scope whose rows were
    written per-epoch produces both a new uuid AND a new stage: neither the
    primary key nor the ``event_chan_time`` UNIQUE constraint matches, and
    ``INSERT OR REPLACE`` therefore APPENDS a complete duplicate set. Every
    count and every density in that scope doubles, with no error anywhere.
    This is the guard, and this test is the reason it exists.
    """
    print("\n18. Testing the pre-4.3 duplicate-set guard (risk 1):")

    import logging
    from turtlewave_hdEEG import dbwrite, ParalSWA

    tmp = tempfile.mkdtemp(prefix='tw_dupguard_')
    db = os.path.join(tmp, 'neural_events.db')
    ParalSWA(None, None, log_level=logging.CRITICAL).initialize_sqlite_database(db)
    conn = dbwrite.open_write_connection(db)
    try:
        dbwrite.ensure_direct_write_schema(conn)
        # A 4.2-shaped database: per-epoch stages, and NO stage_format marker.
        conn.execute("DELETE FROM db_meta WHERE key = ?",
                     (dbwrite.STAGE_FORMAT_KEY,))
        for i in range(10):
            t = 100.0 + i
            stg = 'NREM2' if i < 6 else 'NREM3'
            conn.execute(
                "INSERT OR REPLACE INTO events (uuid, event_type, channel, "
                "start_time, end_time, duration, stage, method, freq_lower, "
                "freq_upper) VALUES (?,?,?,?,?,?,?,?,?,?)",
                (dbwrite.event_uuid5('spindle', 'Cz', t, 'Moelle2011', 11, 16,
                                     stg),
                 'spindle', 'Cz', t, t + 1.0, 1.0, stg, 'Moelle2011',
                 11.0, 16.0))
        conn.commit()
        assert dbwrite.stage_format(conn) is None
        n_before = conn.execute("SELECT COUNT(*) FROM events").fetchone()[0]

        # (a) ensure_direct_write_schema must NOT stamp a database that
        # already holds events -- the absent marker IS the evidence.
        dbwrite.ensure_direct_write_schema(conn)
        assert dbwrite.stage_format(conn) is None, \
            "the marker was stamped on a legacy database, destroying the guard"
        print("[ok] a database with existing events is left unmarked "
              "(stamping it would erase the only evidence of its shape)")

        # (b) the guard refuses the scope that would duplicate.
        raised = None
        try:
            dbwrite.assert_stage_format_compatible(
                conn, 'spindle', ['Moelle2011'], 11.0, 16.0,
                stage_token='NREM2NREM3', channels=['Cz'], db_path=db)
        except ValueError as e:
            raised = str(e)
        assert raised is not None, "the duplicating re-detection was allowed"
        assert 'migrate_stage_to_joint.py' in raised, raised
        assert 'DUPLICATE' in raised.upper(), raised
        print(f"[ok] re-detecting spindles/Moelle2011/11-16Hz on Cz raises and "
              f"names the migration")

        # (b2) stage_token is keyword-REQUIRED, and None is refused. A caller
        # that omitted it would keep only the marker check and lose the
        # different-stage-set protection -- silently, because the remaining
        # check still runs and still passes. Both mistakes must be loud.
        try:
            dbwrite.assert_stage_format_compatible(
                conn, 'spindle', ['Moelle2011'], 11.0, 16.0, channels=['Cz'],
                db_path=db)
        except TypeError as e:
            assert 'stage_token' in str(e), e
        else:
            raise AssertionError(
                "assert_stage_format_compatible accepted a call with no "
                "stage_token; the different-stage-set check would be skipped")
        try:
            dbwrite.assert_stage_format_compatible(
                conn, 'spindle', ['Moelle2011'], 11.0, 16.0, stage_token=None,
                channels=['Cz'], db_path=db)
        except ValueError as e:
            assert 'stage token' in str(e), e
        else:
            raise AssertionError("stage_token=None was accepted")
        print("[ok] omitting stage_token is a TypeError and stage_token=None "
              "a ValueError -- the guard cannot be silently downgraded")

        # (c) scopes that CANNOT duplicate are still allowed: a different
        # event type, a different band, and a channel being replaced.
        dbwrite.assert_stage_format_compatible(
            conn, 'slow_wave', ['Massimini2004'], 0.5, 4.0,
            stage_token='NREM2NREM3', channels=['Cz'], db_path=db)
        dbwrite.assert_stage_format_compatible(
            conn, 'spindle', ['Moelle2011'], 9.0, 12.0,
            stage_token='NREM2NREM3', channels=['Cz'], db_path=db)
        dbwrite.assert_stage_format_compatible(
            conn, 'spindle', ['Moelle2011'], 11.0, 16.0,
            stage_token='NREM2NREM3', channels=['Cz'],
            replace_channels=['Cz'], db_path=db)
        dbwrite.assert_stage_format_compatible(
            conn, 'spindle', ['Moelle2011'], 11.0, 16.0,
            stage_token='NREM2NREM3', channels=['Pz'], db_path=db)
        print("[ok] a new event type, a new band, a replaced channel and an "
              "untouched channel are all still allowed")

        # (d) the marker alone is NOT enough: a joint database re-detected
        # under a different stage set still appends, so the token check
        # applies whatever the marker says.
        dbwrite.set_db_meta(conn, dbwrite.STAGE_FORMAT_KEY,
                            dbwrite.STAGE_FORMAT_JOINT)
        try:
            dbwrite.assert_stage_format_compatible(
                conn, 'spindle', ['Moelle2011'], 11.0, 16.0,
                stage_token='NREM2NREM3', channels=['Cz'], db_path=db)
        except ValueError as e:
            assert 'NREM2NREM3' in str(e), e
        else:
            raise AssertionError(
                "stage_format='joint' let a different-stage-set re-run "
                "through; it would append a duplicate set")
        print("[ok] marker='joint' does NOT excuse a different stage token")

        # (e) after the migration collapses the stages, the same call is
        # allowed -- the real post-migration sequence.
        conn.execute("UPDATE events SET stage = 'NREM2NREM3'")
        conn.commit()
        dbwrite.assert_stage_format_compatible(
            conn, 'spindle', ['Moelle2011'], 11.0, 16.0,
            stage_token='NREM2NREM3', channels=['Cz'], db_path=db)
        n_after = conn.execute("SELECT COUNT(*) FROM events").fetchone()[0]
        assert n_after == n_before, (n_before, n_after)
        print(f"[ok] once the stages are collapsed AND the marker stamped, the "
              f"run proceeds; the guard never modified the {n_after} rows")
    finally:
        conn.close()
        shutil.rmtree(tmp, ignore_errors=True)


def test_detection_populates_cycles_without_touching_xml():
    """Phase 5: a detection run fills cycles, durations and events.cycle.

    Before this, ``sleep_cycles`` and ``stage_durations`` were created by every
    run and filled by none -- only the standalone cycle script populated them
    -- so a database produced entirely through the GUI had two empty tables and
    ``events.cycle`` NULL on every row.

    The hard constraint is the annotation XML: a detection run reads the
    rater's scoring and must never write to it. That is asserted here on the
    file's mtime and byte content, not on an argument, because
    ``write_cycle_markers`` swallows its own failures -- an accidental write
    would leave no trace in the log.
    """
    print("\n19. Testing automatic cycles / stage durations (phase 5):")

    import logging
    from turtlewave_hdEEG import ParalEvents, ParalSWA, CustomAnnotations

    tmp = tempfile.mkdtemp(prefix='tw_cycles_')
    try:
        # 86 epochs = 43 min, laid out as two full cycles. The detector
        # defaults (nrem_min=30 epochs, rem_min=10) are used unchanged, so
        # this exercises the same thresholds production does.
        stages = (['NREM2'] * 20 + ['NREM3'] * 12 + ['REM'] * 11
                  + ['NREM2'] * 20 + ['NREM3'] * 12 + ['REM'] * 11)
        dataset, annot = _synthetic_recording(tmp, tuple(stages))
        xml = annot.xml_file
        wrapped = CustomAnnotations(xml)

        xml_mtime_before = os.path.getmtime(xml)
        with open(xml, 'rb') as f:
            xml_bytes_before = f.read()

        out = os.path.join(tmp, 'wonambi')
        os.makedirs(out, exist_ok=True)
        db = os.path.join(out, 'neural_events.db')
        kw = dict(chan=['Cz'], stage=['NREM2', 'NREM3'], json_dir=out,
                  db_path=db, subject='sub-T', cat=(1, 1, 1, 0))

        n_sp = len(ParalEvents(
            dataset, wrapped, log_level=logging.CRITICAL).detect_spindles(
                method='Moelle2011', frequency=(11, 16), **kw))
        assert n_sp, "no spindles detected, so the cycle tagging is vacuous"

        conn = sqlite3.connect(db)
        try:
            cyc = conn.execute(
                "SELECT method, COUNT(*) FROM sleep_cycles GROUP BY method"
            ).fetchall()
            durations = conn.execute(
                "SELECT subject, n2_min, n3_min, rem_min, total_min "
                "FROM stage_durations").fetchall()
            tagged, total = conn.execute(
                "SELECT COUNT(cycle), COUNT(*) FROM events").fetchone()
            cycle_vals = sorted({r[0] for r in conn.execute(
                "SELECT DISTINCT cycle FROM events WHERE cycle IS NOT NULL")})
        finally:
            conn.close()

        methods = {m for m, _ in cyc}
        assert methods == {'2022', '1979'}, f"sleep_cycles holds {cyc}"
        print(f"[ok] sleep_cycles holds BOTH definitions: {dict(cyc)}")
        assert len(durations) == 1, durations
        assert durations[0][0] == 'sub-T', durations
        assert abs(durations[0][4] - 43.0) < 1e-6, durations   # 86 x 30 s
        print(f"[ok] stage_durations: one row for {durations[0][0]!r}, "
              f"N2={durations[0][1]:.1f} N3={durations[0][2]:.1f} "
              f"REM={durations[0][3]:.1f} total={durations[0][4]:.1f} min")
        assert tagged == total and total == n_sp, (tagged, total, n_sp)
        print(f"[ok] events.cycle populated on all {tagged}/{total} rows "
              f"(cycle numbers {cycle_vals})")

        # THE hard constraint: the rater's file is untouched.
        assert os.path.getmtime(xml) == xml_mtime_before, \
            "the detection run modified the annotation XML's mtime"
        with open(xml, 'rb') as f:
            assert f.read() == xml_bytes_before, \
                "the detection run modified the annotation XML's contents"
        print("[ok] the annotation XML is byte-for-byte unchanged "
              "(mtime and contents)")

        # A second detector on the same database: cycles are a no-op, and it
        # tags only ITS OWN rows.
        n_sw = len(ParalSWA(
            dataset, wrapped, log_level=logging.CRITICAL).detect_slow_waves(
                method='AASM/Massimini2004', frequency=(0.5, 4),
                neg_peak_thresh=-37.0, p2p_thresh=75.0, **kw))
        assert n_sw, "no slow waves detected"
        conn = sqlite3.connect(db)
        try:
            cyc2 = conn.execute("SELECT COUNT(*) FROM sleep_cycles").fetchone()[0]
            dur2 = conn.execute("SELECT COUNT(*) FROM stage_durations").fetchone()[0]
            per_type = dict(conn.execute(
                "SELECT event_type, COUNT(cycle) FROM events GROUP BY 1"))
            n_runs = conn.execute(
                "SELECT COUNT(DISTINCT run_id) FROM events").fetchone()[0]
        finally:
            conn.close()
        assert cyc2 == sum(n for _, n in cyc), (cyc2, cyc)
        assert dur2 == 1, dur2
        assert per_type['spindle'] == n_sp and per_type['slow_wave'] == n_sw
        assert n_runs == 2, n_runs
        print(f"[ok] second detector: cycles/durations unchanged "
              f"({cyc2} cycle rows, {dur2} duration row), both runs' events "
              f"tagged ({per_type}) across {n_runs} run ids")
        assert os.path.getmtime(xml) == xml_mtime_before, \
            "the second detection run modified the annotation XML"
        print("[ok] annotation XML still untouched after the second run")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def test_tag_method_outside_methods_is_an_error():
    """Phase 5: a tag_method outside methods must not fail silently.

    It used to be self-contradictory and silent: the ``m == tag_method`` gate
    never fires, so NO XML markers are written, while ``events.cycle`` is
    still overwritten by whichever definition happened to run last. The
    database and the annotation file then disagree about the cycle numbering,
    from one misspelled argument, with nothing recording which is which.
    """
    print("\n20. Testing the tag_method misconfiguration guard (phase 5):")

    import logging
    from turtlewave_hdEEG import finalize_cycles_and_durations, ParalSWA

    tmp = tempfile.mkdtemp(prefix='tw_tagmethod_')
    db = os.path.join(tmp, 'neural_events.db')
    ParalSWA(None, None, log_level=logging.CRITICAL).initialize_sqlite_database(db)
    try:
        raised = None
        try:
            finalize_cycles_and_durations(
                None, db, subject='sub-T', methods=('2022', '1979'),
                tag_method='2002', log_level=logging.CRITICAL)   # typo
        except ValueError as e:
            raised = str(e)
        assert raised is not None, "a tag_method typo was accepted"
        assert "'2002'" in raised and '2022' in raised, raised
        print(f"[ok] tag_method='2002' raises: {raised.split('.')[0]}.")

        # tag_method=None is the explicit "store both, tag nothing" case and
        # must still be accepted (it fails later for want of annotations, not
        # on the guard).
        try:
            finalize_cycles_and_durations(
                None, db, subject='sub-T', methods=('2022', '1979'),
                tag_method=None, log_level=logging.CRITICAL)
        except ValueError as e:
            assert 'tag_method' not in str(e), \
                f"tag_method=None was rejected by the guard: {e}"
        print("[ok] tag_method=None is accepted (store both, tag nothing)")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def test_rerun_under_a_different_stage_set_is_refused():
    """A joint-to-joint re-run over a DIFFERENT stage set must not append.

    The ``stage_format`` marker cannot see this one: both runs are joint. But
    the stage is part of ``event_uuid5`` AND the last component of the
    ``event_chan_time`` UNIQUE constraint, so run 2's rows match run 1's on
    neither key and ``INSERT OR REPLACE`` appends. Every event of run 1
    survives as a duplicate, ``COUNT(*)`` is inflated, and ``event_density``
    returns two overlapping rows that sum to more events than exist.

    This is a regression the joint token itself introduces -- under per-epoch
    storage the two runs shared stage values and replaced correctly -- so a
    CHANGELOG line is not a fix for it.
    """
    print("\n23. Testing the different-stage-set re-run guard:")

    import logging
    from turtlewave_hdEEG import ParalEvents
    from turtlewave_hdEEG.density import event_density

    tmp = tempfile.mkdtemp(prefix='tw_restage_')
    try:
        dataset, annot = _synthetic_recording(
            tmp, ('NREM2', 'NREM2', 'NREM3', 'NREM3'))
        work = os.path.join(tmp, 'wonambi')
        os.makedirs(work, exist_ok=True)
        db = os.path.join(work, 'neural_events.db')
        pe = ParalEvents(dataset, annot, log_level=logging.CRITICAL)

        def run(stages, replace=None):
            return len(pe.detect_spindles(
                method='Moelle2011', chan=['Cz'], frequency=(11, 16),
                stage=stages, json_dir=work, db_path=db, subject='sub-T',
                cat=(1, 1, 1, 0), replace_channels=replace))

        def rows():
            conn = sqlite3.connect(db)
            try:
                return dict(conn.execute(
                    "SELECT stage, COUNT(*) FROM events GROUP BY 1").fetchall())
            finally:
                conn.close()

        n1 = run(['NREM2'])
        assert n1, "no spindles detected in NREM2"
        before = rows()
        assert before == {'NREM2': n1}, before
        print(f"[ok] run 1 (stage=['NREM2']): {before}")

        raised = None
        try:
            run(['NREM2', 'NREM3'])
        except ValueError as e:
            raised = str(e)
        assert raised is not None, (
            "a re-run under a different stage set was accepted; it appends a "
            "duplicate set")
        assert 'NREM2NREM3' in raised and 'DUPLICATE' in raised.upper(), raised
        assert 'replace_channels' in raised, raised
        assert rows() == before, "the refused run still modified the database"
        print(f"[ok] run 2 (stage=['NREM2','NREM3']) is REFUSED before any "
              f"write; database still {rows()}")

        # Density must not be able to double-count, which is what the appended
        # rows would have caused.
        df = event_density(db, event_type='spindle', method='Moelle2011',
                           subject='sub-T')
        assert int(df['n_events'].sum()) == n1, df
        print(f"[ok] event_density sums to {int(df['n_events'].sum())} events, "
              f"not {n1 * 2 + 2}")

        # The escape hatch the error message advertises must actually work.
        n2 = run(['NREM2', 'NREM3'], replace=['Cz'])
        after = rows()
        assert after == {'NREM2NREM3': n2}, after
        print(f"[ok] replace_channels=['Cz'] proceeds and REPLACES: {after} "
              f"(the NREM2 rows are gone, not kept alongside)")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def test_density_warns_about_tokens_it_excludes():
    """A request that silently drops a token must say so.

    An identity holding both ``'NREM2'`` (legacy per-epoch rows) and
    ``'NREM2NREM3'`` (a later joint run) answers ``stage=['NREM2']`` from the
    first token alone. That is a number rather than a missing row, and it is
    the shape a partly-migrated database is in, so it has to be loud.
    """
    print("\n24. Testing the density warning for excluded stage tokens:")

    import logging
    from turtlewave_hdEEG import dbwrite, ParalSWA
    from turtlewave_hdEEG.density import event_density

    tmp = tempfile.mkdtemp(prefix='tw_excl_')
    db = os.path.join(tmp, 'neural_events.db')
    ParalSWA(None, None, log_level=logging.CRITICAL).initialize_sqlite_database(db)
    conn = dbwrite.open_write_connection(db)
    try:
        dbwrite.ensure_direct_write_schema(conn)

        def add(token, n, t0):
            for i in range(n):
                t = t0 + i
                conn.execute(
                    "INSERT OR REPLACE INTO events (uuid, event_type, channel,"
                    " start_time, end_time, duration, stage, method, "
                    "freq_lower, freq_upper) VALUES (?,?,?,?,?,?,?,?,?,?)",
                    (dbwrite.event_uuid5('spindle', 'Cz', t, 'Moelle2011',
                                         11.0, 16.0, token),
                     'spindle', 'Cz', t, t + 1.0, 1.0, token, 'Moelle2011',
                     11.0, 16.0))

        add('NREM2', 10, 100.0)
        add('NREM2NREM3', 30, 500.0)
        dbwrite.record_analysed_time(conn, 'sub-F', 'NREM2', 1800.0,
                                     artefact_seconds_excluded=0.0)
        dbwrite.record_analysed_time(conn, 'sub-F', 'NREM3', 1200.0,
                                     artefact_seconds_excluded=0.0)
        dbwrite.upsert_processing_status(conn, 'spindle', 'Cz', 'Moelle2011',
                                         11.0, 16.0, 'NREM2NREM3', True)
        conn.commit()
    finally:
        conn.close()

    records = []

    class _Capture(logging.Handler):
        def emit(self, record):
            records.append(record)

    log = logging.getLogger('tw_density_excluded_test')
    log.setLevel(logging.WARNING)
    log.addHandler(_Capture())
    try:
        df = event_density(db, event_type='spindle', method='Moelle2011',
                           stage=['NREM2'], subject='sub-F', logger_=log)
    finally:
        log.handlers.clear()

    assert len(df) == 1 and int(df['n_events'].iloc[0]) == 10, df
    warned = [r.getMessage() for r in records
              if r.levelno >= logging.WARNING and 'EXCLUDED' in r.getMessage()]
    assert warned, (
        "density answered stage=['NREM2'] with 10 of 40 events and said "
        f"nothing about the other 30. Messages seen: "
        f"{[r.getMessage()[:60] for r in records]}")
    assert 'NREM2NREM3' in warned[0] and '30 event' in warned[0], warned[0]
    print(f"[ok] returned {int(df['n_events'].iloc[0])} events AND warned: "
          f"{warned[0][:120]}...")

    shutil.rmtree(tmp, ignore_errors=True)


def test_migration_keeps_per_channel_stage_sets_apart():
    """Two stage sets in one scope must not be collapsed into one token.

    ``processing_status`` is keyed per (channel, stage), so it records that E1
    was searched over N2 alone while E2 was searched over N2+N3 -- same event
    type, method and band. Unioning those and relabelling both
    ``'NREM2NREM3'`` makes E1's events divide by N2+N3 analysed time
    afterwards, understating that channel's density by ``N2 / (N2 + N3)``
    permanently, with nothing recording that it happened. The collision check
    cannot see it either: the rows are on different channels.
    """
    print("\n25. Testing per-channel stage sets in the migration:")

    import logging
    from turtlewave_hdEEG import dbwrite, ParalSWA

    mig = _import_migration_script()
    tmp = tempfile.mkdtemp(prefix='tw_perchan_')
    db = os.path.join(tmp, 'neural_events.db')
    ParalSWA(None, None, log_level=logging.CRITICAL).initialize_sqlite_database(db)
    conn = dbwrite.open_write_connection(db)
    try:
        for i in range(10):        # E1: searched NREM2 only
            t = 100.0 + i
            conn.execute(
                "INSERT INTO events (uuid, event_type, channel, start_time, "
                "end_time, duration, stage, method, freq_lower, freq_upper) "
                "VALUES (?,?,?,?,?,?,?,?,?,?)",
                (dbwrite.event_uuid5('spindle', 'E1', t, 'Moelle2011', 11.0,
                                     16.0, 'NREM2'),
                 'spindle', 'E1', t, t + 1.0, 1.0, 'NREM2', 'Moelle2011',
                 11.0, 16.0))
        for i in range(20):        # E2: searched NREM2 + NREM3
            t = 300.0 + i
            stg = 'NREM2' if i < 12 else 'NREM3'
            conn.execute(
                "INSERT INTO events (uuid, event_type, channel, start_time, "
                "end_time, duration, stage, method, freq_lower, freq_upper) "
                "VALUES (?,?,?,?,?,?,?,?,?,?)",
                (dbwrite.event_uuid5('spindle', 'E2', t, 'Moelle2011', 11.0,
                                     16.0, stg),
                 'spindle', 'E2', t, t + 1.0, 1.0, stg, 'Moelle2011',
                 11.0, 16.0))
        dbwrite.upsert_processing_status(conn, 'spindle', 'E1', 'Moelle2011',
                                         11.0, 16.0, 'NREM2', True)
        dbwrite.upsert_processing_status(conn, 'spindle', 'E2', 'Moelle2011',
                                         11.0, 16.0, 'NREM2NREM3', True)
        conn.commit()
    finally:
        conn.close()

    assert mig.main([db, '--apply']) == 0
    conn = sqlite3.connect(db)
    try:
        got = dict(conn.execute(
            "SELECT channel, stage FROM events GROUP BY channel, stage"
        ).fetchall())
        counts = dict(conn.execute(
            "SELECT channel, COUNT(*) FROM events GROUP BY channel").fetchall())
    finally:
        conn.close()
    assert got == {'E1': 'NREM2', 'E2': 'NREM2NREM3'}, got
    assert counts == {'E1': 10, 'E2': 20}, counts
    print(f"[ok] E1 (searched NREM2 alone) keeps 'NREM2'; E2 collapses to "
          f"'NREM2NREM3'. {got}")
    print("[ok] E1's 10 events are NOT relabelled, so they keep dividing by "
          "N2 time alone")

    shutil.rmtree(tmp, ignore_errors=True)


def test_migration_unblocks_null_stage_rows():
    """A NULL stage must not survive the migration and block forever.

    The duplicate guard treats NULL as a different stage token -- correctly,
    since a NULL-stage row was keyed on ``'None'`` and duplicates in exactly
    the same way. So a NULL row that survives the migration refuses every
    future re-detection of its scope, while the migration stamps the marker
    and reports "re-detection into this database is now allowed". That closed
    loop sends the user from a successful migration to a hard ValueError that
    tells them to run the migration.

    It is not a corner case: 4.2's direct-write path stored NULL whenever no
    scored epoch contained an event, and the 4.0.x CSV importer stored NULL
    for every row of a CSV with no Stage column.

    Asserts the fix from both ends -- the rows are relabelled AND a real
    detector run afterwards is accepted -- and that the honest-failure paths
    (``--keep-null-stage``, and a scope whose stage set is on record nowhere)
    report the database as NOT unblocked instead of claiming success.
    """
    print("\n26. Testing NULL-stage rows through the migration:")

    import logging
    from turtlewave_hdEEG import dbwrite, ParalEvents

    mig = _import_migration_script()

    def build(tmp, all_null):
        """A 4.2-shaped database whose stages are partly or wholly NULL."""
        dataset, annot = _synthetic_recording(
            tmp, ('NREM2', 'NREM2', 'NREM3', 'NREM3'))
        work = os.path.join(tmp, 'wonambi')
        os.makedirs(work, exist_ok=True)
        db = os.path.join(work, 'neural_events.db')
        pe = ParalEvents(dataset, annot, log_level=logging.CRITICAL)
        kw = dict(method='Moelle2011', chan=['Cz'], frequency=(11, 16),
                  stage=['NREM2', 'NREM3'], json_dir=work, db_path=db,
                  subject='sub-T', cat=(1, 1, 1, 0))
        assert pe.detect_spindles(**kw), "no spindles detected"
        conn = sqlite3.connect(db)
        try:
            real = conn.execute(
                "SELECT channel, start_time, end_time, duration, epoch_stage, "
                "method, freq_lower, freq_upper FROM events "
                "ORDER BY start_time").fetchall()
            conn.execute("DELETE FROM events")
            for i, (ch, t0, t1, dur, epoch, meth, lo, hi) in enumerate(real):
                stg = None if (all_null or i % 2) else epoch
                conn.execute(
                    "INSERT INTO events (uuid, event_type, channel, "
                    "start_time, end_time, duration, stage, method, "
                    "freq_lower, freq_upper) VALUES (?,?,?,?,?,?,?,?,?,?)",
                    (dbwrite.event_uuid5('spindle', ch, t0, meth, lo, hi, stg),
                     'spindle', ch, t0, t1, dur, stg, meth, lo, hi))
            conn.execute("DELETE FROM db_meta WHERE key = 'stage_format'")
            conn.commit()
            n_null = conn.execute(
                "SELECT COUNT(*) FROM events WHERE stage IS NULL").fetchone()[0]
        finally:
            conn.close()
        assert n_null, "fixture has no NULL stages"
        return db, pe, kw, n_null

    def stages(db):
        conn = sqlite3.connect(db)
        try:
            return dict(conn.execute(
                "SELECT COALESCE(stage, 'NULL'), COUNT(*) FROM events "
                "GROUP BY 1").fetchall())
        finally:
            conn.close()

    def marker(db):
        conn = sqlite3.connect(db)
        try:
            return dbwrite.stage_format(conn)
        finally:
            conn.close()

    def redetects(pe, kw):
        try:
            pe.detect_spindles(**kw)
            return True
        except ValueError:
            return False

    # (a) NULL rows are relabelled with the run's own token, and the database
    # is genuinely re-detectable afterwards.
    for label, all_null in (('half the rows NULL', False),
                            ('EVERY row NULL', True)):
        tmp = tempfile.mkdtemp(prefix='tw_null_')
        try:
            db, pe, kw, n_null = build(tmp, all_null)
            assert not redetects(pe, kw), \
                "the pre-migration database was not blocked; test is vacuous"
            assert mig.main([db, '--apply']) == 0
            after = stages(db)
            assert after == {'NREM2NREM3': sum(after.values())}, after
            assert marker(db) == 'joint'
            assert redetects(pe, kw), (
                "the migration stamped success but re-detection is still "
                "refused -- the closed loop is back")
            print(f"[ok] {label}: {n_null} NULL row(s) -> 'NREM2NREM3', marker "
                  f"stamped, and a real detector run is ACCEPTED afterwards")
        finally:
            shutil.rmtree(tmp, ignore_errors=True)

    # (b) --keep-null-stage keeps them, and must NOT claim success.
    tmp = tempfile.mkdtemp(prefix='tw_null_keep_')
    try:
        db, pe, kw, n_null = build(tmp, False)
        rc = mig.main([db, '--apply', '--keep-null-stage'])
        assert rc == 3, f"expected rc=3 (not fully unblocked), got {rc}"
        assert marker(db) is None, \
            "the marker was stamped on a database that is still blocked"
        assert stages(db).get('NULL') == n_null, stages(db)
        assert not redetects(pe, kw)
        print(f"[ok] --keep-null-stage: rc=3, marker NOT stamped, {n_null} "
              f"NULL row(s) kept, re-detection still refused (as reported)")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)

    # (c) a scope whose stage set is on record nowhere: nothing is invented,
    # nothing is written, no backup is left to clean up, and --stage-token
    # resolves it.
    tmp = tempfile.mkdtemp(prefix='tw_null_notarget_')
    try:
        db, pe, kw, n_null = build(tmp, True)
        conn = sqlite3.connect(db)
        try:
            conn.execute("DELETE FROM processing_status")
            conn.execute("DELETE FROM detection_runs")
            conn.commit()
        finally:
            conn.close()
        assert mig.main([db]) == 3, "the dry run did not predict the blocker"
        assert mig.main([db, '--apply']) == 3
        assert stages(db) == {'NULL': n_null}, stages(db)
        assert marker(db) is None
        assert not os.path.exists(db + mig.BACKUP_SUFFIX), (
            "a run that wrote nothing left a backup behind, so the re-run it "
            "asks for would be refused by the backup guard")
        print("[ok] no derivable target: dry run and --apply both report rc=3, "
              "nothing invented, no backup left to clean up")
        assert mig.main([db, '--apply', '--stage-token', 'NREM2,NREM3']) == 0
        assert stages(db) == {'NREM2NREM3': n_null}, stages(db)
        assert marker(db) == 'joint'
        assert redetects(pe, kw)
        print("[ok] --stage-token NREM2,NREM3 resolves it: rc=0, marker "
              "stamped, re-detection accepted")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def test_migration_runs_backfills_even_when_partly_blocked():
    """Requested back-fills must run even when the verdict is exit 3.

    ``analysed_time`` and the cycle tables are independent of the stage token,
    and the pre-write shortcut deliberately lets a run proceed *because* a
    back-fill was requested. Returning 3 before running them made that
    reasoning false and dropped work the user asked for, with nothing in the
    log saying so -- and the corrective re-run then hits the backup guard, so
    the work had nowhere to go.
    """
    print("\n28. Testing back-fills on a partly-blocked migration:")

    import logging
    from turtlewave_hdEEG import dbwrite, ParalSWA

    mig = _import_migration_script()
    tmp = tempfile.mkdtemp(prefix='tw_mig_backfill_')
    try:
        # A real hypnogram (two cycles) so the cycle back-fill has something
        # to find, and two scopes: one migratable, one with no derivable
        # target (which is what forces the exit-3 verdict).
        dataset, annot = _synthetic_recording(
            tmp, tuple(['NREM2'] * 20 + ['NREM3'] * 12 + ['REM'] * 11
                       + ['NREM2'] * 20 + ['NREM3'] * 12 + ['REM'] * 11))
        work = os.path.join(tmp, 'wonambi')
        os.makedirs(work, exist_ok=True)
        db = os.path.join(work, 'neural_events.db')
        ParalSWA(None, None,
                 log_level=logging.CRITICAL).initialize_sqlite_database(db)
        conn = dbwrite.open_write_connection(db)
        try:
            for i in range(4):
                t = 100.0 + i
                conn.execute(
                    "INSERT INTO events (uuid, event_type, channel, "
                    "start_time, end_time, duration, stage, method, "
                    "freq_lower, freq_upper) VALUES (?,?,?,?,?,?,?,?,?,?)",
                    (dbwrite.event_uuid5('spindle', 'Cz', t, 'Moelle2011',
                                         11.0, 16.0, 'NREM2'),
                     'spindle', 'Cz', t, t + 1.0, 1.0, 'NREM2', 'Moelle2011',
                     11.0, 16.0))
            for i in range(4):            # no processing_status -> no target
                t = 200.0 + i
                conn.execute(
                    "INSERT INTO events (uuid, event_type, channel, "
                    "start_time, end_time, duration, stage, method, "
                    "freq_lower, freq_upper) VALUES (?,?,?,?,?,?,?,?,?,?)",
                    (dbwrite.event_uuid5('slow_wave', 'Pz', t, 'Massimini2004',
                                         0.5, 4.0, None),
                     'slow_wave', 'Pz', t, t + 1.0, 1.0, None,
                     'Massimini2004', 0.5, 4.0))
            dbwrite.upsert_processing_status(
                conn, 'spindle', 'Cz', 'Moelle2011', 11.0, 16.0,
                'NREM2NREM3', True)
            conn.commit()
        finally:
            conn.close()

        rc = mig.main([db, '--apply', '--annot', annot.xml_file,
                       '--backfill-analysed-time', '--backfill-cycles'])
        assert rc == 3, f"expected rc=3 (partly blocked), got {rc}"

        conn = sqlite3.connect(db)
        try:
            n_time = conn.execute(
                "SELECT COUNT(*) FROM analysed_time").fetchone()[0]
            n_cyc = conn.execute(
                "SELECT COUNT(*) FROM sleep_cycles").fetchone()[0]
            n_dur = conn.execute(
                "SELECT COUNT(*) FROM stage_durations").fetchone()[0]
            spindle = dict(conn.execute(
                "SELECT stage, COUNT(*) FROM events WHERE event_type='spindle'"
                " GROUP BY 1").fetchall())
            marker = dbwrite.stage_format(conn)
        finally:
            conn.close()

        assert n_time, "the requested analysed_time back-fill was dropped"
        assert n_cyc, "the requested cycle back-fill was dropped"
        assert n_dur, "stage_durations was not written"
        # The migratable scope was still migrated, and the marker still
        # withheld because the other scope is blocked.
        assert spindle == {'NREM2NREM3': 4}, spindle
        assert marker is None, "the marker was stamped on a blocked database"
        print(f"[ok] rc=3 AND the requested work ran: analysed_time={n_time} "
              f"row(s), sleep_cycles={n_cyc}, stage_durations={n_dur}; the "
              f"migratable scope became {spindle} and the marker stayed "
              f"unstamped")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def test_migration_reports_backfill_outcome_not_intention():
    """A back-fill that failed must reach the exit code and the message.

    The trap this closes is one step worse than dropping the work: the
    summary was gated on whether a back-fill had been REQUESTED, so a run
    whose back-fills both failed still reported that they "DID run", and a
    run with no blocked scope returned 0 -- which is what marks a subject
    done in a per-subject batch driver.

    ``rc == 0`` must mean, and only mean, that everything asked for succeeded
    and the database is fully re-detectable.
    """
    print("\n29. Testing back-fill outcome reporting:")

    import logging
    from turtlewave_hdEEG import dbwrite, ParalSWA

    mig = _import_migration_script()
    tmp = tempfile.mkdtemp(prefix='tw_backfill_outcome_')
    try:
        dataset, annot = _synthetic_recording(
            tmp, tuple(['NREM2'] * 20 + ['NREM3'] * 12 + ['REM'] * 11
                       + ['NREM2'] * 20 + ['NREM3'] * 12 + ['REM'] * 11))
        missing_annot = os.path.join(tmp, 'does_not_exist.xml')

        def build(name, blocked):
            work = os.path.join(tmp, name, 'wonambi')
            os.makedirs(work, exist_ok=True)
            db = os.path.join(work, 'neural_events.db')
            ParalSWA(None, None,
                     log_level=logging.CRITICAL).initialize_sqlite_database(db)
            conn = dbwrite.open_write_connection(db)
            try:
                for i in range(4):
                    t = 100.0 + i
                    conn.execute(
                        "INSERT INTO events (uuid, event_type, channel, "
                        "start_time, end_time, duration, stage, method, "
                        "freq_lower, freq_upper) VALUES (?,?,?,?,?,?,?,?,?,?)",
                        (dbwrite.event_uuid5('spindle', 'Cz', t, 'Moelle2011',
                                             11.0, 16.0, 'NREM2'),
                         'spindle', 'Cz', t, t + 1.0, 1.0, 'NREM2',
                         'Moelle2011', 11.0, 16.0))
                dbwrite.upsert_processing_status(
                    conn, 'spindle', 'Cz', 'Moelle2011', 11.0, 16.0,
                    'NREM2NREM3', True)
                if blocked:
                    for i in range(4):   # no status row -> no derivable target
                        t = 200.0 + i
                        conn.execute(
                            "INSERT INTO events (uuid, event_type, channel, "
                            "start_time, end_time, duration, stage, method, "
                            "freq_lower, freq_upper) "
                            "VALUES (?,?,?,?,?,?,?,?,?,?)",
                            (dbwrite.event_uuid5('slow_wave', 'Pz', t,
                                                 'Massimini2004', 0.5, 4.0,
                                                 None),
                             'slow_wave', 'Pz', t, t + 1.0, 1.0, None,
                             'Massimini2004', 0.5, 4.0))
                conn.commit()
            finally:
                conn.close()
            return db

        def tables(db):
            conn = sqlite3.connect(db)
            try:
                def n(table):
                    if conn.execute(
                            "SELECT name FROM sqlite_master WHERE type='table'"
                            " AND name=?", (table,)).fetchone() is None:
                        return 0
                    return conn.execute(
                        f"SELECT COUNT(*) FROM {table}").fetchone()[0]
                return (n('analysed_time'), n('sleep_cycles'),
                        n('stage_durations'))
            finally:
                conn.close()

        def run(db, annot_path):
            """Run the migration, capturing its log records."""
            records = []

            class _Capture(logging.Handler):
                def emit(self, record):
                    records.append(record.getMessage())

            handler = _Capture()
            mig.LOG.addHandler(handler)
            # The script calls logging.basicConfig, which is a no-op once
            # pytest has configured the root logger, so INFO records would be
            # filtered out by the logger's effective level before reaching the
            # handler and the success case would capture nothing.
            previous = mig.LOG.level
            mig.LOG.setLevel(logging.INFO)
            try:
                rc = mig.main([db, '--apply', '--annot', annot_path,
                               '--backfill-analysed-time',
                               '--backfill-cycles'])
            finally:
                mig.LOG.removeHandler(handler)
                mig.LOG.setLevel(previous)
            return rc, records

        # (a) back-fills FAIL and no scope is blocked. The old code returned 0
        # here -- a subject marked done with three empty tables.
        db = build('fail_clean', blocked=False)
        rc, records = run(db, missing_annot)
        assert rc == 3, f"a failed back-fill returned rc={rc}; 0 marks done"
        assert tables(db) == (0, 0, 0), tables(db)
        joined = "\n".join(records)
        assert 'DID run' not in joined, \
            "the summary claimed the back-fills ran when they failed"
        assert 'did NOT complete' in joined, joined[-400:]
        assert 'analysed_time' in joined and 'cycles' in joined
        print(f"[ok] back-fills failed, nothing blocked -> rc=3 (was 0), "
              f"tables {tables(db)}, message names both failures and never "
              f"says 'DID run'")

        # (b) back-fills FAIL and a scope is blocked: both are reported, and
        # the marker is withheld for the blocked scope.
        db = build('fail_blocked', blocked=True)
        rc, records = run(db, missing_annot)
        assert rc == 3, rc
        joined = "\n".join(records)
        assert 'DID run' not in joined, joined[-400:]
        assert 'blocked scope' in joined and 'did NOT complete' in joined
        conn = sqlite3.connect(db)
        try:
            assert dbwrite.stage_format(conn) is None
        finally:
            conn.close()
        print("[ok] back-fills failed AND a scope blocked -> rc=3, both named, "
              "marker withheld")

        # (c) back-fills SUCCEED: rc=0, real counts, everything populated.
        db = build('ok', blocked=False)
        rc, records = run(db, annot.xml_file)
        assert rc == 0, rc
        n_time, n_cyc, n_dur = tables(db)
        assert n_time and n_cyc and n_dur, (n_time, n_cyc, n_dur)
        joined = "\n".join(records)
        # The count must be ROWS written, not rejection settings attempted.
        assert f"analysed_time: {n_time} row(s)" in joined, joined[-400:]
        assert 'did NOT complete' not in joined
        print(f"[ok] back-fills succeeded -> rc=0, analysed_time={n_time} "
              f"sleep_cycles={n_cyc} stage_durations={n_dur}, and the summary "
              f"counts ROWS written rather than settings attempted")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def test_store_analysed_time_strict_raises():
    """``strict=True`` must surface what the default swallows.

    The default contract is right for a detector -- a completed detection must
    not be lost to a denominator problem -- and wrong for a back-fill, whose
    only job is that write.

    The failure mode is subtler than an exception.
    ``build_density_denominators`` is deliberately tolerant, so an unreadable
    or epoch-less scoring produces **zero seconds**, not an error: the row is
    written, the return value is success-shaped, and every density in that
    scope silently becomes NaN. A zero-second denominator is not a
    denominator, so ``strict`` rejects it too.
    """
    print("\n30. Testing store_analysed_time(strict=True):")

    import logging
    from turtlewave_hdEEG import dbwrite, ParalSWA

    tmp = tempfile.mkdtemp(prefix='tw_strict_')
    db = os.path.join(tmp, 'neural_events.db')
    ParalSWA(None, None, log_level=logging.CRITICAL).initialize_sqlite_database(db)
    conn = dbwrite.open_write_connection(db)
    try:
        dbwrite.ensure_direct_write_schema(conn)

        quiet = logging.getLogger('tw_strict_test')
        quiet.addHandler(logging.NullHandler())
        quiet.propagate = False

        def n_rows():
            return conn.execute(
                "SELECT COUNT(*) FROM analysed_time").fetchone()[0]

        # Default: an unusable scoring writes a ZERO-second row and returns a
        # success-shaped value. Unchanged, because a detector must not lose a
        # completed run to this -- density reports a zero denominator as NaN.
        got = dbwrite.store_analysed_time(
            conn, 'sub-S', None, None, ['NREM2'], True, True, logger=quiet)
        assert got == {'NREM2': 0.0}, got
        assert n_rows() == 1, n_rows()
        print(f"[ok] default: an unusable scoring stores {got} and does not "
              f"raise (detector contract unchanged)")

        # strict=True: the same call is a failure, and no row survives.
        conn.execute("DELETE FROM analysed_time")
        conn.commit()
        try:
            dbwrite.store_analysed_time(
                conn, 'sub-S', None, None, ['NREM2'], True, True,
                logger=quiet, strict=True)
        except ValueError as e:
            assert '0 seconds' in str(e), e
        else:
            raise AssertionError(
                "strict=True accepted a zero-second denominator, so a "
                "back-fill still cannot tell success from silence")
        assert n_rows() == 0, \
            "strict=True raised but left the zero-second row behind"
        print("[ok] strict=True: raises ValueError and keeps NO row")

        # An empty stage list is an error under strict, a warning by default.
        assert dbwrite.store_analysed_time(
            conn, 'sub-S', None, None, [], True, True, logger=quiet) == {}
        try:
            dbwrite.store_analysed_time(
                conn, 'sub-S', None, None, [], True, True, logger=quiet,
                strict=True)
        except ValueError:
            print("[ok] strict=True: an empty stage list raises too")
        else:
            raise AssertionError("strict=True accepted an empty stage list")
    finally:
        conn.close()
        shutil.rmtree(tmp, ignore_errors=True)


def test_migration_refuses_an_explicit_backfill_without_annot():
    """An explicitly requested back-fill must never be downgraded to a no-op.

    ``--backfill-analysed-time`` / ``--backfill-cycles`` cannot run without
    ``--annot``. Warning and clearing both flags let every later path --
    including ``return 0`` -- run as though nothing had been asked for, so a
    batch driver whose ``--annot`` glob came back empty for one subject
    marked that subject done with ``analysed_time`` still empty, and the
    subject then dropped out of every density comparison for good.

    The distinction that makes this fixable is three-state: ``None`` (neither
    flag given, the back-fill merely defaulted on because the table was
    empty -- nothing was asked for, so carrying on is right), ``True``
    (explicitly requested -- must be honoured or refused), ``False``
    (explicitly declined). Both halves are asserted, so the test cannot pass
    by simply blocking the feature.
    """
    print("\n32. Testing an explicit back-fill request without --annot:")

    import logging
    from turtlewave_hdEEG import dbwrite

    mig = _import_migration_script()
    tmp = tempfile.mkdtemp(prefix='tw_backfill_annot_')
    try:
        dataset, annot = _synthetic_recording(
            tmp, tuple(['NREM2'] * 20 + ['NREM3'] * 12 + ['REM'] * 11
                       + ['NREM2'] * 20 + ['NREM3'] * 12 + ['REM'] * 11))
        counter = [0]

        def fresh(already_joint=False):
            """A pre-4.3 database, optionally already migrated."""
            counter[0] += 1
            sub = os.path.join(tmp, f'db{counter[0]}')
            os.makedirs(sub, exist_ok=True)
            db = _sub10sd_shaped_db(sub)
            if already_joint:
                assert mig.main([db, '--apply']) == 0
                os.remove(db + mig.BACKUP_SUFFIX)
            return db

        def state(db):
            conn = sqlite3.connect(db)
            try:
                def n(table):
                    if conn.execute(
                            "SELECT name FROM sqlite_master WHERE type='table'"
                            " AND name=?", (table,)).fetchone() is None:
                        return None
                    return conn.execute(
                        f"SELECT COUNT(*) FROM {table}").fetchone()[0]
                return {
                    'analysed_time': n('analysed_time'),
                    'sleep_cycles': n('sleep_cycles'),
                    'marker': dbwrite.stage_format(conn),
                    'stages': dict(conn.execute(
                        "SELECT stage, COUNT(*) FROM events "
                        "GROUP BY 1").fetchall()),
                    'backup': os.path.exists(db + mig.BACKUP_SUFFIX),
                }
            finally:
                conn.close()

        # (a) explicitly requested, no --annot: refused, nothing written.
        for label, extra in (
                ('both flags', ['--backfill-analysed-time',
                                '--backfill-cycles']),
                ('one flag', ['--backfill-cycles'])):
            db = fresh()
            before = state(db)
            assert mig.main([db, '--apply'] + extra) == 1, label
            after = state(db)
            assert after == before, (label, before, after)
            assert after['marker'] is None, label
            assert not after['backup'], \
                f"{label}: a refused run left a backup behind"
            print(f"[ok] {label} without --annot: rc=1, database untouched "
                  f"({after['stages']}), no marker, no backup")

        # The same refusal in DRY RUN, so it is learned before --apply.
        db = fresh()
        assert mig.main([db, '--backfill-analysed-time']) == 1
        print("[ok] the dry run refuses it too, rather than reporting a plan "
              "it could not carry out")

        # And on the 'Nothing to do' path -- an already-migrated database,
        # which is the exit most likely to be read as success.
        db = fresh(already_joint=True)
        assert mig.main([db, '--apply', '--backfill-analysed-time']) == 1
        conn = sqlite3.connect(db)
        try:
            assert conn.execute(
                "SELECT COUNT(*) FROM analysed_time").fetchone()[0] == 0
        finally:
            conn.close()
        print("[ok] an already-migrated database with an explicit back-fill "
              "and no --annot returns 1, not the 'Nothing to do' 0")

        # (b) NOT requested, merely defaulted on because the table is empty:
        # warn and proceed. This is the half that stops the fix from being
        # 'refuse whenever --annot is missing'.
        db = fresh()
        assert mig.main([db, '--apply']) == 0
        after = state(db)
        assert after['stages'] == {'NREM2NREM3': 80}, after
        assert after['marker'] == 'joint', after
        assert after['analysed_time'] == 0, after
        print(f"[ok] no flags, tables empty, no --annot: rc=0, migration "
              f"proceeds ({after['stages']}, marker={after['marker']!r}) and "
              f"only warns about the back-fill")

        # (c) explicitly DECLINED: also proceeds. `False` must not be caught
        # by a check looking for `True`.
        db = fresh()
        assert mig.main([db, '--apply', '--no-backfill-analysed-time',
                         '--no-backfill-cycles']) == 0
        assert state(db)['marker'] == 'joint'
        print("[ok] --no-backfill-* without --annot proceeds (rc=0): an "
              "explicit decline is not an explicit request")

        # (d) explicitly requested WITH --annot: honoured.
        db = fresh()
        assert mig.main([db, '--apply', '--annot', annot.xml_file,
                         '--backfill-analysed-time',
                         '--backfill-cycles']) == 0
        after = state(db)
        assert after['analysed_time'] and after['sleep_cycles'], after
        print(f"[ok] the same flags WITH --annot: rc=0, analysed_time="
              f"{after['analysed_time']} sleep_cycles={after['sleep_cycles']}")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def test_migration_sees_a_scope_with_a_null_method():
    """A NULL method must not make a scope invisible to the planner.

    Scopes come from a ``GROUP BY``, so any component can be NULL, and
    ``method = NULL`` is never true. Such a scope selected no rows, was
    planned as a no-op with an EMPTY group list, and ``remaining_blockers``
    then iterated that same empty list and reported nothing -- so the marker
    was stamped over rows nobody had looked at.
    """
    print("\n31. Testing a scope whose method is NULL:")

    import logging
    from turtlewave_hdEEG import dbwrite, ParalSWA

    mig = _import_migration_script()
    tmp = tempfile.mkdtemp(prefix='tw_nullmethod_')
    try:
        db = os.path.join(tmp, 'neural_events.db')
        ParalSWA(None, None,
                 log_level=logging.CRITICAL).initialize_sqlite_database(db)
        conn = dbwrite.open_write_connection(db)
        try:
            for i in range(6):
                t = 100.0 + i
                conn.execute(
                    "INSERT INTO events (uuid, event_type, channel, "
                    "start_time, end_time, duration, stage, method, "
                    "freq_lower, freq_upper) VALUES (?,?,?,?,?,?,?,?,?,?)",
                    (f'orphan-{i}', 'spindle', 'Cz', t, t + 1.0, 1.0,
                     'NREM2' if i < 4 else 'NREM3', None, 11.0, 16.0))
            conn.commit()
        finally:
            conn.close()

        assert mig.main([db, '--apply']) == 0
        conn = sqlite3.connect(db)
        try:
            got = dict(conn.execute(
                "SELECT stage, COUNT(*) FROM events GROUP BY 1").fetchall())
        finally:
            conn.close()
        # Before the fix these rows were invisible and left as NREM2/NREM3
        # while the marker was stamped over them.
        assert got == {'NREM2NREM3': 6}, got
        print(f"[ok] the NULL-method scope is planned and collapsed: {got}")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def test_migration_sees_a_collision_with_an_already_target_row():
    """A row already carrying the target is a collision partner too.

    After the rewrite every row in a group carries the target, so the
    ``event_chan_time`` UNIQUE constraint reduces to one row per
    ``(channel, start_time)``. Counting only the rows that MOVE misses the
    pair that matters -- the already-at-target row is exactly what a moving
    row lands on. The dry run then reports a clean bill of health and
    ``--apply`` dies with an unhandled ``IntegrityError`` after the backup has
    been written.

    Newly reachable because NULL rows now move: a NULL-vs-already-target pair
    used to be inert.
    """
    print("\n29. Testing collision detection against an already-target row:")

    import logging
    from turtlewave_hdEEG import dbwrite, ParalSWA

    mig = _import_migration_script()

    def build(tmp, other, partner):
        db = os.path.join(tmp, 'neural_events.db')
        ParalSWA(None, None,
                 log_level=logging.CRITICAL).initialize_sqlite_database(db)
        conn = dbwrite.open_write_connection(db)
        try:
            for stage in (other, partner):
                conn.execute(
                    "INSERT INTO events (uuid, event_type, channel, "
                    "start_time, end_time, duration, stage, method, "
                    "freq_lower, freq_upper) VALUES (?,?,?,?,?,?,?,?,?,?)",
                    (dbwrite.event_uuid5('spindle', 'Cz', 500.0, 'Moelle2011',
                                         11.0, 16.0, stage),
                     'spindle', 'Cz', 500.0, 501.0, 1.0, stage, 'Moelle2011',
                     11.0, 16.0))
            dbwrite.upsert_processing_status(
                conn, 'spindle', 'Cz', 'Moelle2011', 11.0, 16.0,
                'NREM2NREM3', True)
            conn.commit()
        finally:
            conn.close()
        return db

    cases = [
        ('a NULL row onto an already-joint row', None, 'NREM2NREM3'),
        ('a per-epoch row onto an already-joint row', 'NREM2', 'NREM2NREM3'),
        ('two per-epoch rows onto the target', 'NREM2', 'NREM3'),
    ]
    for label, other, partner in cases:
        tmp = tempfile.mkdtemp(prefix='tw_collide_')
        try:
            db = build(tmp, other, partner)
            before = sorted(sqlite3.connect(db).execute(
                "SELECT COALESCE(stage, 'NULL'), COUNT(*) FROM events "
                "GROUP BY 1").fetchall())

            assert mig.main([db]) == 1, (
                f"{label}: the DRY RUN gave a clean bill of health on a "
                f"database the rewrite would hard-fail on")
            # No traceback, the designed refusal, and nothing written.
            assert mig.main([db, '--apply']) == 1, label
            after = sorted(sqlite3.connect(db).execute(
                "SELECT COALESCE(stage, 'NULL'), COUNT(*) FROM events "
                "GROUP BY 1").fetchall())
            assert after == before, (label, before, after)
            assert not os.path.exists(db + mig.BACKUP_SUFFIX), (
                f"{label}: a backup was written for a run that aborts, so the "
                f"retry would hit the backup guard")
            print(f"[ok] {label}: dry run and --apply both rc=1, database "
                  f"unmodified {before}, no backup written")
        finally:
            shutil.rmtree(tmp, ignore_errors=True)


def test_migration_refuses_a_stage_token_outside_the_vocabulary():
    """``--stage-token N2N3`` must not be written and called a success.

    The rows would carry a label no detector ever produces, so the duplicate
    guard keeps refusing -- while the marker says the database is migrated.
    ``remaining_blockers`` cannot catch it: it compares each row against the
    plan's own target, which is the wrong reference here.
    """
    print("\n30. Testing --stage-token vocabulary validation:")

    import logging
    from turtlewave_hdEEG import dbwrite, ParalSWA

    mig = _import_migration_script()
    tmp = tempfile.mkdtemp(prefix='tw_badtoken_')
    try:
        db = os.path.join(tmp, 'neural_events.db')
        ParalSWA(None, None,
                 log_level=logging.CRITICAL).initialize_sqlite_database(db)
        conn = dbwrite.open_write_connection(db)
        try:
            for i in range(4):
                t = 100.0 + i
                conn.execute(
                    "INSERT INTO events (uuid, event_type, channel, "
                    "start_time, end_time, duration, stage, method, "
                    "freq_lower, freq_upper) VALUES (?,?,?,?,?,?,?,?,?,?)",
                    (dbwrite.event_uuid5('spindle', 'Cz', t, 'Moelle2011',
                                         11.0, 16.0, 'NREM2'),
                     'spindle', 'Cz', t, t + 1.0, 1.0, 'NREM2', 'Moelle2011',
                     11.0, 16.0))
            conn.commit()
        finally:
            conn.close()

        assert mig.main([db, '--apply', '--stage-token', 'N2N3']) == 1
        conn = sqlite3.connect(db)
        try:
            got = dict(conn.execute(
                "SELECT stage, COUNT(*) FROM events GROUP BY 1").fetchall())
            marker = dbwrite.stage_format(conn)
        finally:
            conn.close()
        assert got == {'NREM2': 4}, got
        assert marker is None, marker
        assert not os.path.exists(db + mig.BACKUP_SUFFIX)
        print("[ok] --stage-token N2N3 is refused (rc=1): nothing written, no "
              "marker, no backup")

        # The spelled-out form is accepted and canonicalised.
        assert mig.main([db, '--apply', '--stage-token', 'NREM3,NREM2']) == 0
        conn = sqlite3.connect(db)
        try:
            got = dict(conn.execute(
                "SELECT stage, COUNT(*) FROM events GROUP BY 1").fetchall())
            marker = dbwrite.stage_format(conn)
        finally:
            conn.close()
        assert got == {'NREM2NREM3': 4}, got
        assert marker == 'joint'
        print("[ok] --stage-token 'NREM3,NREM2' is accepted and canonicalised "
              "to 'NREM2NREM3' (rc=0, marker stamped)")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def _synthetic_spindle_train(s_freq=256.0, minutes=3.0, ptp_uv=30.0,
                             bg_uv=25.0, every_s=10.0, seed=1):
    """Build a 1/f background with Hann-windowed 13 Hz spindles injected.

    Parameters
    ----------
    s_freq : float
        Sampling frequency in Hz.
    minutes : float
        Length of the signal in minutes.
    ptp_uv : float
        Peak-to-peak amplitude of each injected burst, in microvolts.
    bg_uv : float
        Standard deviation of the 1/f background, in microvolts.
    every_s : float
        Mean interval between injected bursts, in seconds.
    seed : int
        Seed for the background noise, burst durations and jitter.

    Returns
    -------
    sig : ndarray
        Signal in microvolts, shape (n_samples,).
    truth : list of tuple of float
        ``(start_s, end_s)`` of every injected burst.
    """
    rng = np.random.default_rng(seed)
    n = int(minutes * 60 * s_freq)
    white = rng.standard_normal(n)
    spec = np.fft.rfft(white)
    f = np.fft.rfftfreq(n, 1.0 / s_freq)
    f[0] = f[1]
    sig = np.fft.irfft(spec / f, n)
    sig = sig / sig.std() * bg_uv

    truth = []
    t0 = 5.0
    while t0 + 3.0 < n / s_freq:
        dur = rng.uniform(0.5, 1.5)
        ns = int(dur * s_freq)
        t = np.arange(ns) / s_freq
        beg = int(t0 * s_freq)
        sig[beg:beg + ns] += (np.hanning(ns)
                              * np.sin(2 * np.pi * 13.0 * t)
                              * (ptp_uv / 2.0))
        truth.append((t0, t0 + dur))
        t0 += every_s + rng.uniform(-1.0, 1.0)
    return sig, truth


def _event_recall(detected, truth, min_overlap=0.2):
    """Fraction of injected events overlapped by at least one detection.

    Parameters
    ----------
    detected : list of tuple of float
        ``(start_s, end_s)`` per detected event.
    truth : list of tuple of float
        ``(start_s, end_s)`` per injected event.
    min_overlap : float
        Overlap counting as a hit, as a fraction of the injected event's
        duration.

    Returns
    -------
    float
        Event-wise recall in [0, 1].
    """
    hits = sum(any(min(te, de) - max(ts, ds) >= min_overlap * (te - ts)
                   for ds, de in detected)
               for ts, te in truth)
    return hits / len(truth) if truth else float('nan')


def test_lacourse_config_matches_the_published_a7():
    """Lacourse2018 must reach the detector as A7 published it.

    ``_ensure_step_parameters`` used to force ``zscore['pcl_range'] = None``
    on every method, which for Lacourse2018 discarded Wonambi's ``(10, 90)``
    -- A7's z-scores are taken against a *clean* 30 s baseline and the
    percentile trim is what stands in for that cleaning. Untrimmed, the SD in
    the denominator is inflated by any spindle or transient inside the
    baseline window, so ``rel_sig_pow`` and ``sigma_covar`` stop clearing 1.6
    and 1.3. Measured on a 10 min 256 Hz synthetic, the window-wise pass rate
    fell from 0.0933 to 0.0643 for relative power and 0.1107 to 0.0818 for
    covariance.

    Also locks the two other silent config losses on this path: a partial dict
    from a caller must MERGE (the GUI sends ``{'dur': 0.3}``, and losing
    ``'step': 0.1`` turns off Wonambi's 10 Hz downsampling, evaluating every
    moving window at every sample), and an explicitly-passed ``None``
    threshold must not wipe a published default.
    """
    print("\n33. Testing Lacourse2018 (A7) parameter forwarding:")

    from wonambi.detect import DetectSpindle as WonambiDetectSpindle
    from turtlewave_hdEEG.extensions import ImprovedDetectSpindle

    ours = ImprovedDetectSpindle('Lacourse2018', frequency=(11, 16),
                                 duration=(0.3, 2.5), polar='normal')
    ours._ensure_step_parameters()          # what __call__ does before detecting
    theirs = WonambiDetectSpindle('Lacourse2018', frequency=(11, 16),
                                  duration=(0.3, 2.5))

    for key in ('frequency', 'duration', 'tolerance', 'min_interval',
                'abs_pow_thresh', 'rel_pow_thresh', 'covar_thresh',
                'corr_thresh'):
        assert getattr(ours, key) == getattr(theirs, key), (
            f"Lacourse2018 {key}: ours {getattr(ours, key)!r} != A7/wonambi "
            f"{getattr(theirs, key)!r}")

    for key in ('zscore', 'windowing', 'moving_ms', 'moving_power_ratio',
                'moving_covar', 'moving_sd', 'smooth'):
        want, got = getattr(theirs, key), getattr(ours, key)
        for sub, value in want.items():
            assert got.get(sub) == value, (
                f"Lacourse2018 {key}['{sub}']: ours {got.get(sub)!r} != "
                f"A7/wonambi {value!r}")
    print(f"   zscore  ours={ours.zscore['pcl_range']}  "
          f"a7/wonambi={theirs.zscore['pcl_range']}")

    merged = ImprovedDetectSpindle('Lacourse2018', frequency=(11, 16),
                                   duration=(0.3, 2.5),
                                   windowing={'dur': 0.3},
                                   moving_power_ratio={'dur': 0.3})
    assert merged.windowing['step'] == 0.1, (
        f"a partial windowing dict replaced instead of merged: "
        f"{merged.windowing!r} — step is gone, so downsampling is off")
    assert merged.moving_power_ratio['freq_narrow'] == (11, 16), (
        f"a partial moving_power_ratio dict lost freq_narrow: "
        f"{merged.moving_power_ratio!r}")
    print(f"   partial dict merge  windowing={merged.windowing['dur']}s "
          f"step={merged.windowing['step']}s")

    nones = ImprovedDetectSpindle('Lacourse2018', frequency=(11, 16),
                                  duration=(0.3, 2.5), abs_pow_thresh=None,
                                  rel_pow_thresh=None, covar_thresh=None,
                                  corr_thresh=None)
    assert (nones.abs_pow_thresh, nones.rel_pow_thresh, nones.covar_thresh,
            nones.corr_thresh) == (1.25, 1.6, 1.3, 0.69), (
        "an explicitly-passed None threshold wiped an A7 default")

    # The per-run advisory in ParalEvents is advisory: a malformed duration
    # must be ignored, not raised on. `tuple(0.5)` is a TypeError, which would
    # let a warning helper abort the whole detection run.
    import logging

    from turtlewave_hdEEG.eventprocessor import ParalEvents

    advisor = ParalEvents.__new__(ParalEvents)
    advisor.logger = logging.getLogger('turtlewave_hdEEG.eventprocessor.test')
    for bad in (0.5, None, (0.3,), 'wrong'):
        advisor._warn_lacourse_config(bad, {})          # must not raise
    print("   advisory survives malformed duration: 0.5, None, (0.3,), 'wrong'")

    # abs_pow_thresh=0.0 is the awkward one: it is NOT negative, so Wonambi
    # keeps it as a fixed floor at log10(uV^2)=0 rather than switching to A7's
    # adaptive mode, and the GUI spinbox reaches it. It must be advised on,
    # and it must not raise.
    for thresh in (0.0, -0.5, 1.25):
        advisor._warn_lacourse_config((0.3, 2.5),
                                      {'abs_pow_thresh': thresh})
    print("   advisory survives abs_pow_thresh: 0.0, -0.5, 1.25")

    print("[ok] Lacourse2018 is constructed exactly as A7/wonambi define it")


def test_lacourse_state_survives_repeat_calls():
    """Wonambi mutates the Lacourse options object; the subclass must undo it.

    ``detect_Lacourse2018`` writes back into the detector it is handed:
    ``opts.tolerance *= step`` and, in adaptive mode, replaces a negative
    ``opts.abs_pow_thresh`` with the absolute value it resolved to. ParalEvents
    reuses one detector for every segment of a channel, so unrestored state
    means tolerance decays by 10x per segment (0.3 -> 0.03 -> 0.003) and
    segments 2..N are thresholded against segment 1's amplitude. Detection has
    no RNG, so identical input must give byte-identical events every time.
    """
    print("\n34. Testing Lacourse2018 state across repeated calls:")

    from turtlewave_hdEEG.extensions import ImprovedDetectSpindle

    s_freq = 256.0
    sig, _ = _synthetic_spindle_train(s_freq=s_freq, minutes=2.0)
    data = _make_chantime(sig, s_freq)

    det = ImprovedDetectSpindle('Lacourse2018', frequency=(11, 16),
                                duration=(0.3, 2.5), polar='normal',
                                tolerance=0.3, abs_pow_thresh=-0.5)
    runs = []
    for call in range(3):
        events = [round(float(e['start']), 6) for e in det(data)]
        runs.append(events)
        print(f"   call {call + 1}: tolerance={det.tolerance!r} "
              f"abs_pow_thresh={det.abs_pow_thresh!r} n={len(events)}")
        assert det.tolerance == 0.3, (
            f"tolerance drifted to {det.tolerance!r} after call {call + 1}")
        assert det.abs_pow_thresh == -0.5, (
            f"abs_pow_thresh was frozen at {det.abs_pow_thresh!r} after call "
            f"{call + 1}; segments 2..N would reuse segment 1's amplitude")

    assert runs[0] == runs[1] == runs[2], (
        "repeated detection on identical data returned different events")
    assert runs[0], "no events detected, so the invariance check is vacuous"

    print("[ok] tolerance and abs_pow_thresh are restored after every call")


def test_lacourse_duration_bound_drives_yield():
    """A7's (0.3, 2.5) s duration is not interchangeable with a global (0.5, 3).

    The four A7 criteria are combined on a 0.1 s grid, so the minimum duration
    is really "how many consecutive 0.1 s windows must pass": three at A7's
    0.3 s, five at a typical global 0.5 s. Wonambi lets the caller's duration
    override the method's own (``DetectSpindle.__init__`` applies
    ``if duration is not None`` AFTER the per-method block), so a processor
    default silently reconfigures A7. This pins the direction and rough size
    of that effect so the trade-off cannot be changed unnoticed.

    Also locks the 2026-09-14 decision that (0.3, 2.5) -- A7 as published --
    is ``ImprovedDetectSpindle``'s own default for ``Lacourse2018``, not an
    override a caller must supply. ``_warn_lacourse_config`` must therefore be
    silent on that default and warn only when a caller explicitly asks for a
    different bound, e.g. the old global (0.5, 3.0).
    """
    print("\n35. Testing the Lacourse2018 duration bound:")

    import logging

    from turtlewave_hdEEG.extensions import ImprovedDetectSpindle
    from turtlewave_hdEEG.eventprocessor import ParalEvents

    # A default construction -- no duration kwarg at all -- must land on A7's
    # own published bound, not a global spindle default meant for the other
    # six methods.
    default_det = ImprovedDetectSpindle('Lacourse2018', frequency=(11, 16),
                                        polar='normal')
    assert default_det.duration == (0.3, 2.5), (
        f"ImprovedDetectSpindle('Lacourse2018') with no duration kwarg "
        f"defaulted to {default_det.duration!r}, not A7's published "
        f"(0.3, 2.5) s")
    print(f"   default construction duration={default_det.duration}")

    # The advisory must track that: silent when the run's duration already
    # matches the default, and warn only on an explicit non-A7 override.
    class _CollectingHandler(logging.Handler):
        def __init__(self):
            super().__init__()
            self.records = []

        def emit(self, record):
            self.records.append(record)

    advisor = ParalEvents.__new__(ParalEvents)
    advisor.logger = logging.getLogger(
        'turtlewave_hdEEG.eventprocessor.duration_warn_test')
    advisor.logger.setLevel(logging.DEBUG)
    handler = _CollectingHandler()
    advisor.logger.addHandler(handler)
    try:
        advisor._warn_lacourse_config(default_det.duration, {})
        assert not any(r.levelno == logging.WARNING and 'overrides' in
                       r.getMessage() for r in handler.records), (
            "the advisory warned about duration on a default (0.3, 2.5) "
            "construction")
        handler.records.clear()

        advisor._warn_lacourse_config((0.5, 3.0), {})
        assert any(r.levelno == logging.WARNING and 'overrides' in
                   r.getMessage() for r in handler.records), (
            "the advisory did not warn when duration was explicitly "
            "overridden to the old global (0.5, 3.0)")
        print("   advisory: silent at the (0.3, 2.5) default, "
              "warns at an explicit (0.5, 3.0)")
    finally:
        advisor.logger.removeHandler(handler)

    s_freq = 256.0
    sig, truth = _synthetic_spindle_train(s_freq=s_freq, minutes=5.0)
    data = _make_chantime(sig, s_freq)

    yields = {}
    for duration in ((0.3, 2.5), (0.5, 3.0)):
        det = ImprovedDetectSpindle('Lacourse2018', frequency=(11, 16),
                                    duration=duration, polar='normal')
        events = [(float(e['start']), float(e['end'])) for e in det(data)]
        yields[duration] = _event_recall(events, truth)
        print(f"   duration={duration}  injected={len(truth)}  "
              f"detected={len(events)}  recall={yields[duration]:.3f}")

    assert yields[(0.3, 2.5)] >= 0.8, (
        f"A7 as published recovered only {yields[(0.3, 2.5)]:.3f} of injected "
        f"30 uV peak-to-peak spindles; the detector is broken, not tuned")
    assert yields[(0.3, 2.5)] > yields[(0.5, 3.0)], (
        "raising the minimum duration to 0.5 s did not reduce recall, so this "
        "synthetic no longer exercises the 0.1 s grid it is meant to")

    print("[ok] A7's own duration bound recovers "
          f"{yields[(0.3, 2.5)]:.0%} vs {yields[(0.5, 3.0)]:.0%} at (0.5, 3.0)")


def test_guard_refuses_an_empty_method_list():
    """``method IN ()`` is always-false, so an empty list must not be accepted.

    SQLite accepts the empty ``IN ()`` and evaluates it as false, so the guard
    would match no rows, return 0 and let the write through -- the same silent
    downgrade that ``stage_token`` is keyword-required to prevent, reached a
    different way. Unreachable from the three detectors, but this is public
    API.
    """
    print("\n27. Testing the empty-method-list guard:")

    import logging
    from turtlewave_hdEEG import dbwrite, ParalSWA

    tmp = tempfile.mkdtemp(prefix='tw_nomethod_')
    db = os.path.join(tmp, 'neural_events.db')
    ParalSWA(None, None, log_level=logging.CRITICAL).initialize_sqlite_database(db)
    conn = dbwrite.open_write_connection(db)
    try:
        dbwrite.ensure_direct_write_schema(conn)
        conn.execute(
            "INSERT INTO events (uuid, event_type, channel, start_time, "
            "end_time, duration, stage, method, freq_lower, freq_upper) "
            "VALUES ('u1','spindle','Cz',1.0,2.0,1.0,'NREM2','Moelle2011',"
            "11.0,16.0)")
        conn.execute("DELETE FROM db_meta WHERE key = 'stage_format'")
        conn.commit()

        # The real call refuses, so the fixture is genuinely at risk.
        try:
            dbwrite.assert_stage_format_compatible(
                conn, 'spindle', ['Moelle2011'], 11.0, 16.0,
                stage_token='NREM2NREM3', channels=['Cz'], db_path=db)
        except ValueError as e:
            assert 'DUPLICATE' in str(e).upper(), e
        else:
            raise AssertionError("fixture is not at risk; test is vacuous")

        for methods in ([], None, (), ['']):
            try:
                dbwrite.assert_stage_format_compatible(
                    conn, 'spindle', methods, 11.0, 16.0,
                    stage_token='NREM2NREM3', channels=['Cz'], db_path=db)
            except ValueError as e:
                assert 'non-blank method' in str(e), e
            else:
                raise AssertionError(
                    f"methods={methods!r} was accepted: 'method IN ()' is "
                    f"always-false, so the guard silently passed a write that "
                    f"appends a duplicate set")
        print("[ok] methods=[], None, () and [''] all raise instead of "
              "silently matching nothing")
    finally:
        conn.close()
        shutil.rmtree(tmp, ignore_errors=True)


def _import_migration_script():
    """Import ``examples/migrate_stage_to_joint.py`` as a module."""
    import importlib.util
    path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                        'examples', 'migrate_stage_to_joint.py')
    spec = importlib.util.spec_from_file_location('migrate_stage_to_joint',
                                                  path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _sub10sd_shaped_db(tmp):
    """Build a database shaped like the 4.0.x one this migration targets.

    Spindles already carry the joined token -- the 4.0.x CSV importer's
    ``_norm_stage`` flattened the requested stage LIST into exactly that form
    -- while slow waves carry each event's own epoch stage. Neither
    ``analysed_time`` nor ``sleep_cycles`` has any rows, and there is no
    ``stage_format`` marker.

    Parameters
    ----------
    tmp : str
        Directory to build under.

    Returns
    -------
    str
        Path to the database.
    """
    import logging
    from turtlewave_hdEEG import dbwrite, ParalSWA

    work = os.path.join(tmp, 'sub-10sd', 'wonambi')
    os.makedirs(work, exist_ok=True)
    db = os.path.join(work, 'neural_events.db')
    # initialize_sqlite_database ONLY. Deliberately NOT
    # ensure_direct_write_schema: that is the 4.3 migration, and calling it
    # here would give the fixture an events table that already has
    # epoch_stage/det_*/run_id and a db_meta table -- i.e. not a pre-4.3
    # database at all, which is exactly how an earlier version of this test
    # missed a bug that only bites when those columns are ADDED during the
    # migration.
    ParalSWA(None, None, log_level=logging.CRITICAL).initialize_sqlite_database(db)
    conn = dbwrite.open_write_connection(db)
    try:
        cols = {r[1] for r in conn.execute("PRAGMA table_info(events)")}
        assert 'epoch_stage' not in cols, \
            "fixture is not pre-4.3: events already has epoch_stage"
        assert conn.execute(
            "SELECT name FROM sqlite_master WHERE type='table' AND "
            "name='db_meta'").fetchone() is None, \
            "fixture is not pre-4.3: db_meta already exists"
        for i in range(30):
            t = 100.0 + i * 7.0
            conn.execute(
                "INSERT INTO events (uuid, event_type, channel, start_time, "
                "end_time, duration, stage, method, freq_lower, freq_upper) "
                "VALUES (?,?,?,?,?,?,?,?,?,?)",
                (dbwrite.event_uuid5('spindle', 'Cz', t, 'Moelle2011', 11.0,
                                     16.0, 'NREM2NREM3'),
                 'spindle', 'Cz', t, t + 1.0, 1.0, 'NREM2NREM3', 'Moelle2011',
                 11.0, 16.0))
        for i in range(50):
            t = 105.0 + i * 11.0
            conn.execute(
                "INSERT INTO events (uuid, event_type, channel, start_time, "
                "end_time, duration, stage, method, freq_lower, freq_upper, "
                "min_amp) VALUES (?,?,?,?,?,?,?,?,?,?,?)",
                (dbwrite.event_uuid5('slow_wave', 'Cz', t, 'Massimini2004',
                                     0.5, 4.0,
                                     'NREM2' if i < 30 else 'NREM3'),
                 'slow_wave', 'Cz', t, t + 1.0, 1.0,
                 'NREM2' if i < 30 else 'NREM3', 'Massimini2004', 0.5, 4.0,
                 -85.5))
        dbwrite.upsert_processing_status(conn, 'spindle', 'Cz', 'Moelle2011',
                                         11.0, 16.0, 'NREM2NREM3', True)
        dbwrite.upsert_processing_status(conn, 'slow_wave', 'Cz',
                                         'Massimini2004', 0.5, 4.0,
                                         'NREM2NREM3', True)
        conn.commit()
    finally:
        conn.close()
    return db


def test_migration_collapses_stage_and_stamps_marker():
    """Phase 6: the migration is safe, idempotent, and unblocks re-detection.

    Everything asserted here is a way the script could destroy or corrupt the
    thing it exists to protect:

    * a dry run that wrote something;
    * a second run that replaced the good pre-migration backup with an
      already-migrated one -- the single way this script could destroy the
      only way back;
    * an archived (irreplaceable) database touched without being asked;
    * a rewrite that changed a column other than ``stage``;
    * a colliding database rewritten into a constraint violation.
    """
    print("\n21. Testing examples/migrate_stage_to_joint.py (phase 6):")

    import logging
    from turtlewave_hdEEG import dbwrite

    mig = _import_migration_script()
    tmp = tempfile.mkdtemp(prefix='tw_migrate_')
    try:
        db = _sub10sd_shaped_db(tmp)

        def snapshot():
            conn = sqlite3.connect(db)
            try:
                def count(table):
                    """Row count, or None when the table does not exist."""
                    if conn.execute(
                            "SELECT name FROM sqlite_master WHERE type='table'"
                            " AND name=?", (table,)).fetchone() is None:
                        return None
                    return conn.execute(
                        f"SELECT COUNT(*) FROM {table}").fetchone()[0]

                return {
                    'stages': dict(conn.execute(
                        "SELECT stage || '/' || event_type, COUNT(*) "
                        "FROM events GROUP BY 1").fetchall()),
                    'marker': dbwrite.stage_format(conn),
                    'n_analysed': count('analysed_time'),
                    'n_cycles': count('sleep_cycles'),
                    'n_tagged': conn.execute(
                        "SELECT COUNT(cycle) FROM events").fetchone()[0],
                    'min_amp': conn.execute(
                        "SELECT DISTINCT min_amp FROM events "
                        "WHERE min_amp IS NOT NULL").fetchall(),
                    'columns': [r[1] for r in conn.execute(
                        "PRAGMA table_info(events)")],
                }
            finally:
                conn.close()

        before = snapshot()
        assert before['marker'] is None
        # The fixture must be a REAL pre-4.3 database: the migration adds
        # columns to events, and a fixture that already had them would hide
        # any bug that only appears when they are added mid-run.
        assert 'epoch_stage' not in before['columns'], before['columns']
        assert before['stages'] == {'NREM2NREM3/spindle': 30,
                                    'NREM2/slow_wave': 30,
                                    'NREM3/slow_wave': 20}, before
        print(f"[ok] fixture: {before['stages']}, no marker, no epoch_stage "
              f"column, no analysed_time/sleep_cycles table "
              f"({len(before['columns'])} events columns)")

        # (a) archive guard.
        arch = os.path.join(tmp, 'wonambi_archive')
        os.makedirs(arch, exist_ok=True)
        shutil.copy(db, os.path.join(arch, 'neural_events.db'))
        rc = mig.main([os.path.join(arch, 'neural_events.db'), '--apply'])
        assert rc == 1, rc
        assert not os.path.exists(
            os.path.join(arch, 'neural_events.db') + mig.BACKUP_SUFFIX)
        print("[ok] a path containing 'archive' is refused (rc=1), untouched")

        # (b) dry run writes nothing at all.
        rc = mig.main([db])
        assert rc == 0, rc
        assert snapshot() == before, "the dry run modified the database"
        assert not os.path.exists(db + mig.BACKUP_SUFFIX), \
            "the dry run wrote a backup"
        print("[ok] the dry run changed nothing and wrote no backup")

        # (c) apply.
        annot_xml = None
        rc = mig.main([db, '--apply'] + ([] if annot_xml is None else
                                         ['--annot', annot_xml]))
        assert rc == 0, rc
        after = snapshot()
        assert after['stages'] == {'NREM2NREM3/spindle': 30,
                                   'NREM2NREM3/slow_wave': 50}, after
        assert after['marker'] == 'joint', after
        assert after['min_amp'] == before['min_amp'], \
            "a column other than stage changed"
        # The migration ADDS columns (epoch_stage, det_*, run_id) while it
        # runs. The "only stage changed" digest must be taken over the
        # pre-migration column list, or it can never match and the script
        # reports rc=2 -- after committing the rewrite and before stamping the
        # marker, i.e. it fails on exactly the databases it exists to serve.
        assert 'epoch_stage' in after['columns'], after['columns']
        assert len(after['columns']) > len(before['columns'])
        print(f"[ok] --apply: {after['stages']}, marker={after['marker']!r}, "
              f"min_amp untouched ({after['min_amp'][0][0]} uV), and the "
              f"{len(after['columns']) - len(before['columns'])} columns the "
              f"migration ADDED did not defeat the 'only stage changed' check")
        assert os.path.exists(db + mig.BACKUP_SUFFIX)

        # (d) a second run must not replace the backup.
        bak = db + mig.BACKUP_SUFFIX
        bak_mtime, bak_size = os.path.getmtime(bak), os.path.getsize(bak)
        rc = mig.main([db, '--apply'])
        assert rc == 0, rc
        assert os.path.getmtime(bak) == bak_mtime, \
            "the second run overwrote the pre-migration backup"
        assert os.path.getsize(bak) == bak_size
        assert snapshot()['stages'] == after['stages']
        print("[ok] a second --apply is a no-op and leaves the backup alone")

        # The backup really is the pre-migration database.
        conn = sqlite3.connect(bak)
        try:
            bak_stages = dict(conn.execute(
                "SELECT stage, COUNT(*) FROM events GROUP BY 1").fetchall())
        finally:
            conn.close()
        assert bak_stages == {'NREM2NREM3': 30, 'NREM2': 30, 'NREM3': 20}, \
            bak_stages
        print(f"[ok] the backup holds the PRE-migration stages: {bak_stages}")

        # (e) a colliding database aborts before writing anything.
        db2 = os.path.join(tmp, 'collide.db')
        from turtlewave_hdEEG import ParalSWA
        ParalSWA(None, None,
                 log_level=logging.CRITICAL).initialize_sqlite_database(db2)
        conn = dbwrite.open_write_connection(db2)
        try:
            for stg in ('NREM2', 'NREM3'):
                conn.execute(
                    "INSERT INTO events (uuid, event_type, channel, "
                    "start_time, end_time, duration, stage, method, "
                    "freq_lower, freq_upper) VALUES (?,?,?,?,?,?,?,?,?,?)",
                    (dbwrite.event_uuid5('slow_wave', 'Cz', 500.0,
                                         'Massimini2004', 0.5, 4.0, stg),
                     'slow_wave', 'Cz', 500.0, 501.0, 1.0, stg,
                     'Massimini2004', 0.5, 4.0))
            conn.commit()
        finally:
            conn.close()
        collide_before = sqlite3.connect(db2).execute(
            "SELECT stage, COUNT(*) FROM events GROUP BY 1").fetchall()
        rc = mig.main([db2, '--apply'])
        collide_after = sqlite3.connect(db2).execute(
            "SELECT stage, COUNT(*) FROM events GROUP BY 1").fetchall()
        assert rc == 1, rc
        assert collide_after == collide_before, collide_after
        assert not os.path.exists(db2 + mig.BACKUP_SUFFIX), \
            "a backup was written for a run that was going to abort"
        print(f"[ok] two rows sharing (channel, start_time) under different "
              f"stages abort the run (rc=1), database unmodified "
              f"{collide_before}, no backup written")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def test_migrated_rows_are_replaced_not_duplicated():
    """Phase 6: the migration actually removes the duplicate-set hazard.

    The end-to-end sequence this whole release exists for: detect under 4.2
    (per-epoch stage, uuid hashed on it), migrate, re-detect under 4.3. The
    row count must not move.

    The subtle part is that the migration collapses ``stage`` but leaves the
    uuid alone, so a migrated row's uuid is no longer ``uuid5`` of its own
    scope. That is safe, and this is the test that says so rather than
    assuming it: the re-detected row now matches on the ``event_chan_time``
    UNIQUE constraint instead of on the primary key, and ``INSERT OR REPLACE``
    resolves a UNIQUE conflict by deleting the old row -- so the uuid is
    rewritten and nothing is duplicated.
    """
    print("\n22. Testing that migrated rows are REPLACED by re-detection "
          "(phase 6):")

    import logging
    from turtlewave_hdEEG import dbwrite, ParalEvents

    mig = _import_migration_script()
    tmp = tempfile.mkdtemp(prefix='tw_migrate_rt_')
    try:
        dataset, annot = _synthetic_recording(
            tmp, ('NREM2', 'NREM2', 'NREM3', 'NREM3'))
        work = os.path.join(tmp, 'wonambi')
        os.makedirs(work, exist_ok=True)
        db = os.path.join(work, 'neural_events.db')
        pe = ParalEvents(dataset, annot, log_level=logging.CRITICAL)
        kw = dict(method='Moelle2011', chan=['Cz'], frequency=(11, 16),
                  stage=['NREM2', 'NREM3'], json_dir=work, db_path=db,
                  subject='sub-T', cat=(1, 1, 1, 0))
        assert pe.detect_spindles(**kw), "no spindles detected"

        # Rewrite what the run produced into 4.2's shape: events.stage and the
        # uuid both keyed on the event's own epoch stage.
        conn = sqlite3.connect(db)
        try:
            real = conn.execute(
                "SELECT channel, start_time, end_time, duration, epoch_stage, "
                "method, freq_lower, freq_upper FROM events").fetchall()
            conn.execute("DELETE FROM events")
            for ch, t0, t1, dur, epoch_stage, meth, lo, hi in real:
                conn.execute(
                    "INSERT INTO events (uuid, event_type, channel, "
                    "start_time, end_time, duration, stage, method, "
                    "freq_lower, freq_upper) VALUES (?,?,?,?,?,?,?,?,?,?)",
                    (dbwrite.event_uuid5('spindle', ch, t0, meth, lo, hi,
                                         epoch_stage),
                     'spindle', ch, t0, t1, dur, epoch_stage, meth, lo, hi))
            conn.execute("DELETE FROM db_meta WHERE key = 'stage_format'")
            conn.commit()
            n_42 = conn.execute("SELECT COUNT(*) FROM events").fetchone()[0]
            stages_42 = dict(conn.execute(
                "SELECT stage, COUNT(*) FROM events GROUP BY 1").fetchall())
            uuids_42 = {r[0] for r in conn.execute("SELECT uuid FROM events")}
        finally:
            conn.close()
        assert len(stages_42) == 2, stages_42
        print(f"[ok] 4.2-shaped database: {n_42} rows, {stages_42}")

        assert mig.main([db, '--apply']) == 0
        conn = sqlite3.connect(db)
        try:
            stages_mig = dict(conn.execute(
                "SELECT stage, COUNT(*) FROM events GROUP BY 1").fetchall())
            uuids_mig = {r[0] for r in conn.execute("SELECT uuid FROM events")}
        finally:
            conn.close()
        assert stages_mig == {'NREM2NREM3': n_42}, stages_mig
        assert uuids_mig == uuids_42, "the migration changed a uuid"
        print(f"[ok] migrated: {stages_mig}; every uuid left untouched")

        assert pe.detect_spindles(**kw), "re-detection found nothing"
        conn = sqlite3.connect(db)
        try:
            n_after = conn.execute("SELECT COUNT(*) FROM events").fetchone()[0]
            uuids_after = {r[0] for r in conn.execute("SELECT uuid FROM events")}
        finally:
            conn.close()
        assert n_after == n_42, (
            f"re-detection after migration produced {n_after} rows from "
            f"{n_42}: the duplicate set is still being appended")
        assert uuids_after != uuids_42, \
            "the uuids were not rewritten, so nothing was actually replaced"
        print(f"[ok] re-detection REPLACED: {n_42} -> {n_after} rows, uuids "
              f"rewritten to uuid5 of the joint scope")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def test_reject_types_is_first_class():
    """36: the reject set is resolved once, keyed, migrated and read back.

    Before 4.4 the only record of what a run excluded was two booleans, so a
    run that also excluded ``Move`` wrote a row with the SAME primary key as
    one that did not and silently replaced its denominator. Four things have
    to hold for that to be fixed:

    1. one resolver, whose default is ``('Artefact',)`` from 4.8 and whose
       key is order-insensitive;
    2. a pre-4.4 ``analysed_time`` table migrates to the new key with the set
       its booleans imply, and the new primary key actually enforces
       uniqueness on it;
    3. ``event_density`` picks the row matching the requested set, and warns
       (rather than pooling) when a second set is present;
    4. ``db_meta`` records which library version last touched the database.
    """
    print("\n36. Testing reject_types as a first-class parameter:")

    import logging
    from turtlewave_hdEEG import dbwrite
    from turtlewave_hdEEG.density import event_density
    from turtlewave_hdEEG.utils import (DEFAULT_REJECT_TYPES,
                                        KNOWN_REJECT_TYPES,
                                        PRE_4_8_DEFAULT_REJECT_TYPES,
                                        resolve_reject_types, reject_key)
    OLD = list(PRE_4_8_DEFAULT_REJECT_TYPES)

    # --- (1) the resolver -------------------------------------------------
    assert resolve_reject_types() == ('Artefact',), resolve_reject_types()
    assert DEFAULT_REJECT_TYPES == ('Artefact',)
    assert PRE_4_8_DEFAULT_REJECT_TYPES == ('Artefact', 'Arousal', 'Move')
    assert 'Resp' in KNOWN_REJECT_TYPES and 'Snore' in KNOWN_REJECT_TYPES
    for opt_in in ('Arousal', 'Move', 'Resp', 'Snore'):
        assert opt_in not in DEFAULT_REJECT_TYPES, f"{opt_in} must be opt-in"
    print(f"   [ok] default reject set is {resolve_reject_types()}; "
          f"Arousal/Move/Resp/Snore opt-in")

    # The booleans subtract from / add to the set; they never define it.
    assert resolve_reject_types(reject_arousals=False) == ('Artefact',)
    assert resolve_reject_types(reject_arousals=True) == ('Artefact', 'Arousal')
    assert resolve_reject_types(reject_artifacts=False) == ()
    assert resolve_reject_types(OLD, reject_arousals=False) == \
        ('Artefact', 'Move')
    assert resolve_reject_types(['Artefact'], reject_arousals=True) == \
        ('Artefact', 'Arousal')
    assert resolve_reject_types([]) == ()
    assert resolve_reject_types('Artefact') == ('Artefact',)
    print("   [ok] boolean shims add/remove exactly their one type; "
          "a bare string is one type, not five characters")

    try:
        resolve_reject_types(['Artefact', '  '])
    except ValueError:
        print("   [ok] an empty reject type raises instead of silently "
              "matching nothing")
    else:
        _fail("an empty reject type was accepted")

    # The key is what the database compares, so it must be order-insensitive.
    assert reject_key(('Artefact', 'Arousal', 'Move')) == 'Arousal,Artefact,Move'
    assert reject_key(['Move', 'Arousal', 'Artefact']) == 'Arousal,Artefact,Move'
    assert reject_key([]) == '' and reject_key(None) == ''
    print(f"   [ok] reject_key is sorted and order-insensitive: "
          f"{reject_key(['Move', 'Arousal', 'Artefact'])!r}")

    # --- (2) migrating a pre-4.4 analysed_time ---------------------------
    from turtlewave_hdEEG import ParalSWA
    tmp = tempfile.mkdtemp(prefix='tw_reject_')
    try:
        db = os.path.join(tmp, 'neural_events.db')
        # events must exist BEFORE the fixture's view is created, or the view
        # is unresolvable for a second reason and the RENAME fails on `events`
        # instead of on `analysed_time` -- testing a different bug from the one
        # every 4.3 database in the field hits.
        ParalSWA(None, None,
                 log_level=logging.CRITICAL).initialize_sqlite_database(db)
        conn = dbwrite.open_write_connection(db)
        try:
            conn.execute("DROP VIEW IF EXISTS v_event_density")
            conn.execute("DROP TABLE IF EXISTS analysed_time")
            conn.execute('''
            CREATE TABLE analysed_time (
                subject TEXT NOT NULL, stage TEXT NOT NULL,
                reject_artifacts INTEGER NOT NULL,
                reject_arousals INTEGER NOT NULL,
                analysed_seconds REAL NOT NULL,
                artefact_seconds_excluded REAL, epoch_length REAL,
                source TEXT, annotation_file TEXT, turtlewave_version TEXT,
                processing_timestamp TEXT,
                PRIMARY KEY (subject, stage, reject_artifacts, reject_arousals)
            )''')
            for stage, sec, r_a, r_r in (('NREM2', 1800.0, 1, 1),
                                         ('NREM3', 1200.0, 1, 1),
                                         ('NREM2', 1900.0, 1, 0)):
                conn.execute(
                    "INSERT INTO analysed_time (subject, stage, "
                    "reject_artifacts, reject_arousals, analysed_seconds, "
                    "artefact_seconds_excluded, source) "
                    "VALUES ('sub-R', ?, ?, ?, ?, 0.0, 'detection')",
                    (stage, r_a, r_r, sec))
            # A 4.3 database carries v_event_density over analysed_time, and
            # SQLite >= 3.25 reparses every view when a table is renamed.
            # Without the fixture's view the migration is tested on a shape no
            # database in the field has, and the ALTER that fails on all of
            # them ("error in view v_event_density: no such table:
            # main.analysed_time") passes here. This is the 4.3 view text.
            conn.execute('''
            CREATE VIEW v_event_density AS
            SELECT e.channel AS channel, e.stage AS stage, COUNT(*) AS n_events,
                   a.analysed_seconds / 60.0 AS analysed_minutes,
                   a.reject_artifacts AS reject_artifacts,
                   a.reject_arousals AS reject_arousals
            FROM events e JOIN analysed_time a ON a.stage = e.stage
            GROUP BY e.channel, e.stage, a.reject_artifacts, a.reject_arousals''')
            conn.commit()

            dbwrite.ensure_analysed_time_schema(conn)
            assert conn.execute(
                "SELECT name FROM sqlite_master WHERE type='view' AND "
                "name='v_event_density'").fetchall(), \
                "the migration dropped v_event_density without rebuilding it"
            print("   [ok] the migration survives v_event_density over "
                  "analysed_time, and rebuilds the view")
            migrated = dict(((r[0], r[1]), r[2]) for r in conn.execute(
                "SELECT stage, reject_types, analysed_seconds "
                "FROM analysed_time ORDER BY stage, reject_types"))
            assert migrated == {('NREM2', 'Arousal,Artefact'): 1800.0,
                                ('NREM3', 'Arousal,Artefact'): 1200.0,
                                ('NREM2', 'Artefact'): 1900.0}, migrated
            print(f"   [ok] pre-4.4 rows migrate to the key their booleans "
                  f"imply: {sorted(migrated)}")

            # Idempotent, and the new PK is real.
            dbwrite.ensure_analysed_time_schema(conn)
            assert conn.execute(
                "SELECT COUNT(*) FROM analysed_time").fetchone()[0] == 3
            pk = [r[1] for r in conn.execute("PRAGMA table_info(analysed_time)")
                  if r[5]]
            assert pk == ['subject', 'stage', 'reject_types'], pk
            try:
                conn.execute(
                    "INSERT INTO analysed_time (subject, stage, reject_types, "
                    "reject_artifacts, reject_arousals, analysed_seconds) "
                    "VALUES ('sub-R','NREM2','Arousal,Artefact',1,1,99.0)")
            except sqlite3.IntegrityError:
                print(f"   [ok] re-running the migration is a no-op, and the "
                      f"primary key is {tuple(pk)}")
            else:
                _fail("the new primary key does not enforce uniqueness")
            conn.rollback()

            # The 4.4-4.7 default set is a DIFFERENT row, not a replacement
            # of the pre-4.4 one. This is the whole point of the key change.
            dbwrite.record_analysed_time(conn, 'sub-R', 'NREM2', 1700.0,
                                         artefact_seconds_excluded=100.0,
                                         reject_types=OLD)
            dbwrite.record_analysed_time(conn, 'sub-R', 'NREM3', 1150.0,
                                         artefact_seconds_excluded=50.0,
                                         reject_types=OLD)
            assert conn.execute(
                "SELECT analysed_seconds FROM analysed_time WHERE stage='NREM2'"
                " AND reject_types='Arousal,Artefact'").fetchone()[0] == 1800.0
            print("   [ok] a default (Move-excluding) run adds a row instead "
                  "of overwriting the pre-4.4 denominator")

            conn.commit()
        finally:
            conn.close()

        # Events + roster so density has something to divide.
        conn = dbwrite.open_write_connection(db)
        try:
            dbwrite.ensure_direct_write_schema(conn)
            for i in range(30):
                t = 100.0 + i * 5.0
                conn.execute(
                    "INSERT OR REPLACE INTO events (uuid, event_type, channel, "
                    "start_time, end_time, duration, stage, epoch_stage, "
                    "method, freq_lower, freq_upper) VALUES (?,?,?,?,?,?,?,?,?,?,?)",
                    (dbwrite.event_uuid5('spindle', 'C3', t, 'Moelle2011',
                                         11, 16, 'NREM2'),
                     'spindle', 'C3', t, t + 1.0, 1.0, 'NREM2', 'NREM2',
                     'Moelle2011', 11.0, 16.0))
            dbwrite.upsert_processing_status(conn, 'spindle', 'C3',
                                             'Moelle2011', 11.0, 16.0,
                                             'NREM2', True)
            conn.commit()

            # --- (4) db_meta version stamp --------------------------------
            stamped = dbwrite.get_db_meta(conn, dbwrite.TURTLEWAVE_VERSION_KEY)
            assert stamped == turtlewave_hdEEG.__version__, (
                f"db_meta[{dbwrite.TURTLEWAVE_VERSION_KEY}]={stamped!r}, "
                f"expected {turtlewave_hdEEG.__version__!r}")
            print(f"   [ok] db_meta['{dbwrite.TURTLEWAVE_VERSION_KEY}'] = "
                  f"{stamped!r} after ensure_direct_write_schema")
        finally:
            conn.close()

        # --- (3) density picks the matching row --------------------------
        for types, expect_min in ((['Artefact', 'Arousal'], 30.0),
                                  (['Artefact', 'Arousal', 'Move'], 1700 / 60.0),
                                  (['Artefact'], 1900 / 60.0)):
            df = event_density(db, event_type='spindle', method='Moelle2011',
                               stage=['NREM2'], subject='sub-R',
                               reject_types=types)
            assert len(df) == 1, (types, df)
            got = float(df.iloc[0]['analysed_minutes'])
            assert abs(got - expect_min) < 1e-9, (types, got, expect_min)
            assert df.iloc[0]['reject_types'] == reject_key(types), df.iloc[0]
            print(f"   [ok] reject_types={types} -> {got:.2f} analysed min, "
                  f"stamped {df.iloc[0]['reject_types']!r}")

        # A request the database has no denominator for is an error, not a
        # number borrowed from another reject set.
        try:
            event_density(db, event_type='spindle', method='Moelle2011',
                          stage=['NREM2'], subject='sub-R',
                          reject_types=['Artefact', 'Arousal', 'Snore'])
        except ValueError as e:
            assert 'reject_types' in str(e), str(e)
            print("   [ok] a reject set with no stored denominator raises "
                  "instead of dividing by another set's time")
        else:
            _fail("a missing reject set silently produced a density")

        # With nothing requested and THREE sets stored, no set is guessed:
        # the read raises, naming every set found, for density (either
        # missing= mode) and for read_analysed_time.
        for call in (
                lambda: event_density(db, event_type='spindle',
                                      method='Moelle2011', stage=['NREM2'],
                                      subject='sub-R'),
                lambda: event_density(db, event_type='spindle',
                                      method='Moelle2011', stage=['NREM2'],
                                      subject='sub-R', missing='nan'),
                lambda: dbwrite.read_analysed_time(db)):
            try:
                call()
            except ValueError as e:
                msg = str(e)
                assert 'different reject sets' in msg, msg
                assert "'Arousal,Artefact'" in msg and "'Artefact'" in msg
                assert 'reject_types=' in msg, msg
            else:
                _fail("an unqualified read on a multi-set database "
                      "guessed a set")
        print(f"   [ok] an unqualified read on a multi-set database "
              f"raises and names the sets: {msg[:96]}...")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)

    # --- (5) the upgrade path a real user hits ---------------------------
    # ensure_direct_write_schema is what EVERY detector run calls at
    # connection time, and it calls the migration unguarded. Run it end to end
    # on a database with the full 4.3 shape -- events, the pre-4.4
    # analysed_time, detection_runs with only the two booleans, and
    # v_event_density over analysed_time -- and require that it completes, that
    # the view still selects, and that detection_runs.reject_types is
    # back-filled from the booleans.
    tmp = tempfile.mkdtemp(prefix='tw_reject_43_')
    try:
        db = os.path.join(tmp, 'neural_events.db')
        ParalSWA(None, None,
                 log_level=logging.CRITICAL).initialize_sqlite_database(db)
        conn = dbwrite.open_write_connection(db)
        try:
            dbwrite.ensure_direct_write_schema(conn)   # 4.3 column set
            conn.execute("DROP VIEW IF EXISTS v_event_density")
            conn.execute("DROP TABLE IF EXISTS analysed_time")
            conn.execute('''
            CREATE TABLE analysed_time (
                subject TEXT NOT NULL, stage TEXT NOT NULL,
                reject_artifacts INTEGER NOT NULL,
                reject_arousals INTEGER NOT NULL,
                analysed_seconds REAL NOT NULL,
                artefact_seconds_excluded REAL, epoch_length REAL,
                source TEXT, annotation_file TEXT, turtlewave_version TEXT,
                processing_timestamp TEXT,
                PRIMARY KEY (subject, stage, reject_artifacts, reject_arousals)
            )''')
            conn.execute(
                "INSERT INTO analysed_time (subject, stage, reject_artifacts, "
                "reject_arousals, analysed_seconds, artefact_seconds_excluded) "
                "VALUES ('sub-V', 'NREM2', 1, 1, 1800.0, 0.0)")
            for i in range(9):
                t = 10.0 + i * 5
                conn.execute(
                    "INSERT OR REPLACE INTO events (uuid, event_type, channel, "
                    "start_time, end_time, duration, stage, epoch_stage, "
                    "method, freq_lower, freq_upper) VALUES (?,?,?,?,?,?,?,?,?,?,?)",
                    (dbwrite.event_uuid5('spindle', 'C3', t, 'Moelle2011',
                                         11, 16, 'NREM2'),
                     'spindle', 'C3', t, t + 1.0, 1.0, 'NREM2', 'NREM2',
                     'Moelle2011', 11.0, 16.0))
            conn.execute(
                "INSERT INTO detection_runs (run_id, subject, event_type, "
                "method, stages, reject_artifacts, reject_arousals) VALUES "
                "('run-43', 'sub-V', 'spindle', 'Moelle2011', 'NREM2', 1, 1)")
            conn.execute('''
            CREATE VIEW v_event_density AS
            SELECT e.channel AS channel, e.stage AS stage, COUNT(*) AS n_events,
                   a.analysed_seconds / 60.0 AS analysed_minutes,
                   a.reject_artifacts AS reject_artifacts,
                   a.reject_arousals AS reject_arousals
            FROM events e JOIN analysed_time a ON a.stage = e.stage
            GROUP BY e.channel, e.stage, a.reject_artifacts, a.reject_arousals''')
            conn.commit()
            before = conn.execute(
                "SELECT channel, n_events, analysed_minutes "
                "FROM v_event_density").fetchall()
            assert before == [('C3', 9, 30.0)], before
        finally:
            conn.close()

        # The whole point: this is the call every detection run makes first.
        conn = dbwrite.open_write_connection(db)
        try:
            dbwrite.ensure_direct_write_schema(conn)
            after = conn.execute(
                "SELECT channel, n_events, analysed_minutes, reject_types "
                "FROM v_event_density").fetchall()
            assert after == [('C3', 9, 30.0, 'Arousal,Artefact')], after
            runs = conn.execute(
                "SELECT run_id, reject_types FROM detection_runs").fetchall()
            assert runs == [('run-43', 'Arousal,Artefact')], runs
            print(f"   [ok] ensure_direct_write_schema completes on a 4.3 "
                  f"database (events + pre-4.4 analysed_time + detection_runs "
                  f"+ view); the view still selects {after[0]} and "
                  f"detection_runs.reject_types is back-filled")
        finally:
            conn.close()
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def test_old_default_database_after_4_8():
    """36b: a database made under the 4.4-4.7 default still reads correctly.

    4.8 reduced the default reject set to ``('Artefact',)``. A database whose
    runs used ``('Artefact', 'Arousal', 'Move')`` must, with no argument:

    1. read its own denominator (not the new default's, not nothing);
    2. refuse a same-scope re-detection under the new default, naming the
       stored set, and leave every old row in place;
    3. accept a same-scope re-detection that passes the old set;
    4. keep a new-default run of ANOTHER scope separate; from then on the
       database stores two sets, so every unqualified read raises and names
       both, and ``reject_types=`` reads each scope's own denominator;
    5. do the same for a channel that ran and fired nothing.
    """
    print("\n36b. Testing an old-default (4.4-4.7) database under the 4.8 "
          "default:")

    import logging
    from turtlewave_hdEEG import dbwrite, ParalEvents
    from turtlewave_hdEEG.density import event_density
    from turtlewave_hdEEG.utils import PRE_4_8_DEFAULT_REJECT_TYPES

    OLD = list(PRE_4_8_DEFAULT_REJECT_TYPES)
    tmp = tempfile.mkdtemp(prefix='tw_old_default_')
    try:
        dataset, annot = _synthetic_recording(
            tmp, ('NREM2', 'NREM2', 'NREM2', 'NREM2'))
        # An arousal, so the old and new denominators differ by its 10 s.
        annot.add_event('Arousal', (35.0, 45.0))
        work = os.path.join(tmp, 'wonambi')
        os.makedirs(work, exist_ok=True)
        db = os.path.join(work, 'neural_events.db')
        pe = ParalEvents(dataset, annot, log_level=logging.CRITICAL)
        kw = dict(method='Moelle2011', chan=['Cz'], frequency=(11, 16),
                  stage=['NREM2'], json_dir=work, db_path=db,
                  subject='sub-T', cat=(1, 1, 1, 0))

        def snapshot():
            conn = sqlite3.connect(db)
            try:
                return (
                    sorted(conn.execute(
                        "SELECT uuid, freq_lower FROM events").fetchall()),
                    sorted(conn.execute(
                        "SELECT stage, reject_types, analysed_seconds "
                        "FROM analysed_time").fetchall()))
            finally:
                conn.close()

        # --- a 4.7-style run --------------------------------------------
        assert pe.detect_spindles(reject_types=OLD, **kw), "no spindles"
        before = snapshot()
        old_sec = before[1][0][2]
        assert [r[1] for r in before[1]] == ['Arousal,Artefact,Move'], before

        # (1) unqualified reads find the stored set.
        df = event_density(db, event_type='spindle', method='Moelle2011',
                           stage=['NREM2'], subject='sub-T')
        assert df.iloc[0]['reject_types'] == 'Arousal,Artefact,Move', df
        assert abs(df.iloc[0]['analysed_minutes'] - old_sec / 60.0) < 1e-9
        stored = dbwrite.read_analysed_time(db)
        assert [v['reject_types'] for v in stored.values()] == \
            ['Arousal,Artefact,Move'], stored
        print(f"   [ok] unqualified density and read_analysed_time use the "
              f"stored set ({old_sec:.0f} s analysed)")
        # The review -> re-detect driver takes the set from here.
        rec = dbwrite.recover_run_scope(db, 'spindle', 'Moelle2011', 11, 16)
        assert sorted(rec['reject_types']) == sorted(OLD), rec['reject_types']
        print(f"   [ok] recover_run_scope gives a re-run the original set "
              f"{rec['reject_types']}")

        # (2) same scope, new default: refused, nothing changed.
        try:
            pe.detect_spindles(**kw)
        except ValueError as e:
            msg = str(e)
            assert "reject_types=['Arousal', 'Artefact', 'Move']" in msg, msg
            assert '4.8' in msg, msg
        else:
            _fail("a new-default run over an old-default scope was accepted")
        assert snapshot() == before, "the refused run changed the database"
        # A caller who NAMED the differing set did not inherit the default,
        # so the refusal must not blame the 4.8 default change.
        try:
            pe.detect_spindles(reject_types=['Artefact'], **kw)
        except ValueError as e:
            msg = str(e)
            assert "reject_types=['Arousal', 'Artefact', 'Move']" in msg, msg
            assert '4.8 changed the default' not in msg, msg
        else:
            _fail("an explicit differing set over an old-default scope was "
                  "accepted")
        assert snapshot() == before, "the refused run changed the database"
        print("   [ok] a same-scope run under the new default is refused, "
              "names the stored set, and changes nothing; the 4.8 note is "
              "given only when no set was passed")

        # (3) same scope, old set passed: accepted, still one key.
        assert pe.detect_spindles(reject_types=OLD, **kw)
        again = snapshot()
        assert [r[1] for r in again[1]] == ['Arousal,Artefact,Move'], again
        assert len(again[0]) == len(before[0]), (again[0], before[0])
        print("   [ok] passing the stored set re-detects the scope in place")

        # (4) another scope (band) under the new default: kept apart.
        kw_new = dict(kw, frequency=(12, 15))
        pe.detect_spindles(**kw_new)
        after = snapshot()
        keys = sorted({r[1] for r in after[1]})
        assert keys == ['Arousal,Artefact,Move', 'Artefact'], after[1]
        assert [r for r in after[1] if r[1] == 'Arousal,Artefact,Move'] == \
            before[1], "old-key denominator rows changed"
        assert [u for u in after[0] if u[1] == 11.0] == \
            [u for u in again[0] if u[1] == 11.0], "old-key events changed"
        new_sec = [r[2] for r in after[1] if r[1] == 'Artefact'][0]
        assert abs((new_sec - old_sec) - 10.0) < 0.5, (old_sec, new_sec)

        # Two sets are now stored, so the reader does not guess which one a
        # count belongs to: every unqualified read raises and names both, and
        # an explicit reject_types reads its own run's denominator.
        def _raises_naming_both(**kw):
            try:
                event_density(db, event_type='spindle', method='Moelle2011',
                              stage=['NREM2'], subject='sub-T', **kw)
            except ValueError as e:
                msg = str(e)
                assert "'Arousal,Artefact,Move'" in msg and "'Artefact'" in msg
                assert 'reject_types=' in msg, msg
            else:
                _fail(f"an unqualified read of a two-set database was "
                      f"answered ({kw})")

        for kw_read in ({'freq_lower': 11, 'freq_upper': 16},
                        {'freq_lower': 12, 'freq_upper': 15}, {},
                        {'missing': 'nan'}):
            _raises_naming_both(**kw_read)
        try:
            dbwrite.read_analysed_time(db)
        except ValueError:
            pass
        else:
            _fail("read_analysed_time answered a two-set database unqualified")
        old_df = event_density(db, event_type='spindle', method='Moelle2011',
                               stage=['NREM2'], subject='sub-T',
                               freq_lower=11, freq_upper=16, reject_types=OLD)
        assert old_df.iloc[0]['reject_types'] == 'Arousal,Artefact,Move'
        assert abs(old_df.iloc[0]['analysed_minutes'] - old_sec / 60.0) < 1e-9
        new_df = event_density(db, event_type='spindle', method='Moelle2011',
                               stage=['NREM2'], subject='sub-T', freq_lower=12,
                               freq_upper=15, reject_types=['Artefact'],
                               missing='nan')
        if len(new_df):
            assert new_df.iloc[0]['reject_types'] == 'Artefact', new_df
            assert abs(new_df.iloc[0]['analysed_minutes']
                       - new_sec / 60.0) < 1e-9
        print(f"   [ok] a new-default run of another band adds 'Artefact' "
              f"rows ({new_sec:.0f} s) beside the old ones; unqualified reads "
              f"now raise and name both sets; reject_types= reads each "
              f"band's own denominator")

        # (5) a channel that ran in the old scope and fired nothing: an
        # unqualified read raises too (nothing is inferred from
        # detection_runs), and the explicit old set gives its 0 events over
        # the old run's time.
        conn = dbwrite.open_write_connection(db)
        try:
            dbwrite.upsert_processing_status(
                conn, 'spindle', 'C4', 'Moelle2011', 11.0, 16.0, 'NREM2',
                True, error_message='No events detected')
            conn.commit()
        finally:
            conn.close()
        _raises_naming_both(channel='C4', freq_lower=11, freq_upper=16)
        z_df = event_density(db, event_type='spindle', method='Moelle2011',
                             channel='C4', stage=['NREM2'], subject='sub-T',
                             freq_lower=11, freq_upper=16, reject_types=OLD)
        assert len(z_df) == 1 and z_df.iloc[0]['n_events'] == 0, z_df
        assert abs(z_df.iloc[0]['analysed_minutes'] - old_sec / 60.0) < 1e-9
        print(f"   [ok] a channel that fired nothing raises unqualified and "
              f"reads 0 events over {old_sec:.0f} s with reject_types=OLD")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def test_pre_4_4_database_unqualified_read():
    """36c: a 4.3-shaped database, never opened by 4.4+, reads its own set.

    Its ``analysed_time`` and ``detection_runs`` have no ``reject_types``
    column, only ``reject_artifacts`` / ``reject_arousals``. An unqualified
    read must resolve the set those booleans name (for every pair), not the
    4.8 default, because it is the only set stored; a database holding two
    pairs must raise, not guess, including through the deprecated booleans
    when both pairs fit them.
    """
    print("\n36c. Testing unqualified reads of a pre-4.4 database:")
    import json
    import logging
    from turtlewave_hdEEG import dbwrite, ParalSWA
    from turtlewave_hdEEG.density import event_density

    def build(tmp, pairs):
        """One spindle run on C3 (3 events), one NREM2 row per pair."""
        db = os.path.join(tmp, 'neural_events.db')
        ParalSWA(None, None, log_level=logging.CRITICAL
                 ).initialize_sqlite_database(db)
        conn = dbwrite.open_write_connection(db)
        dbwrite.ensure_direct_write_schema(conn)
        dbwrite.record_run(conn, 'run-1', 'spindle', 'Moelle2011', 'cit',
                           json.dumps({'frequency': [11.0, 16.0]}), 'None',
                           'normal', 'NREM2', subject='sub-R',
                           reject_types=['Artefact'])
        for i in range(3):
            t = 100.0 + 5 * i
            conn.execute(
                "INSERT INTO events (uuid, event_type, channel, start_time, "
                "end_time, duration, stage, method, freq_lower, freq_upper, "
                "run_id) VALUES (?,?,?,?,?,?,?,?,?,?,?)",
                (dbwrite.event_uuid5('spindle', 'C3', t, 'Moelle2011', 11.0,
                                     16.0, 'NREM2'), 'spindle', 'C3', t,
                 t + 1, 1.0, 'NREM2', 'Moelle2011', 11.0, 16.0, 'run-1'))
        dbwrite.upsert_processing_status(conn, 'spindle', 'C3', 'Moelle2011',
                                         11.0, 16.0, 'NREM2', True)
        conn.commit()
        # Rewrite both tables to the 4.3 shape: booleans, no reject_types.
        for v in [r[0] for r in conn.execute(
                "SELECT name FROM sqlite_master WHERE type='view'")]:
            conn.execute(f"DROP VIEW {v}")
        conn.execute("DROP TABLE analysed_time")
        conn.execute(
            "CREATE TABLE analysed_time (subject TEXT, stage TEXT, "
            "reject_artifacts INTEGER, reject_arousals INTEGER, "
            "analysed_seconds REAL, artefact_seconds_excluded REAL, "
            "epoch_length REAL, source TEXT, annotation_file TEXT, "
            "turtlewave_version TEXT, processing_timestamp TEXT, "
            "PRIMARY KEY (subject, stage, reject_artifacts, reject_arousals))")
        for n, (a, r) in enumerate(pairs):
            conn.execute(
                "INSERT INTO analysed_time (subject, stage, reject_artifacts, "
                "reject_arousals, analysed_seconds, artefact_seconds_excluded,"
                " source) VALUES ('sub-R', 'NREM2', ?, ?, ?, 0, 'test')",
                (a, r, 1800.0 + 600.0 * n))
        cols = [r[1] for r in conn.execute("PRAGMA table_info(detection_runs)")
                if r[1] != 'reject_types']
        conn.execute(f"CREATE TABLE dr2 AS SELECT {','.join(cols)} "
                     f"FROM detection_runs")
        conn.execute("UPDATE dr2 SET reject_artifacts = ?, reject_arousals = ?",
                     pairs[0])
        conn.execute("DROP TABLE detection_runs")
        conn.execute("ALTER TABLE dr2 RENAME TO detection_runs")
        conn.commit()
        conn.close()
        return db

    for pair, want in (((1, 1), 'Arousal,Artefact'), ((1, 0), 'Artefact'),
                       ((0, 1), 'Arousal'), ((0, 0), '')):
        tmp = tempfile.mkdtemp(prefix='tw_pre44_')
        try:
            db = build(tmp, [pair])
            for kw in ({}, {'missing': 'nan'}):
                df = event_density(db, event_type='spindle', stage=['NREM2'],
                                   **kw)
                assert len(df) == 1, df
                row = df.iloc[0]
                assert row['reject_types'] == want, (pair, row)
                assert row['n_events'] == 3, row
                assert abs(row['analysed_minutes'] - 30.0) < 1e-9, (pair, row)
            stored = dbwrite.read_analysed_time(db)
            assert {k: (v['analysed_seconds'], v['reject_types'])
                    for k, v in stored.items()} == \
                {('sub-R', 'NREM2'): (1800.0, want)}, (pair, stored)
            c = sqlite3.connect(db)
            try:
                assert 'reject_types' not in dbwrite._table_columns(
                    c, 'analysed_time'), "a reader migrated the table"
            finally:
                c.close()
            print(f"   [ok] pair {pair}: density and read_analysed_time use "
                  f"{want or '<nothing rejected>'!r} (30.0 min)")
        finally:
            shutil.rmtree(tmp, ignore_errors=True)

    tmp = tempfile.mkdtemp(prefix='tw_pre44_two_')
    try:
        db = build(tmp, [(1, 1), (1, 0)])
        for call in (lambda: event_density(db, event_type='spindle',
                                           stage=['NREM2']),
                     lambda: event_density(db, event_type='spindle',
                                           stage=['NREM2'], missing='nan'),
                     lambda: dbwrite.read_analysed_time(db)):
            try:
                call()
            except ValueError as e:
                msg = str(e)
                assert "'Arousal,Artefact'" in msg and "'Artefact'" in msg, msg
                assert 'reject_types=' in msg, msg
            else:
                _fail("a pre-4.4 database holding two boolean pairs was read "
                      "without a reject set being named")
        df = event_density(db, event_type='spindle', stage=['NREM2'],
                           reject_types=['Artefact'])
        assert abs(df.iloc[0]['analysed_minutes'] - 40.0) < 1e-9, df
        # The deprecated booleans constrain membership only: Artefact=True
        # fits both stored pairs (raise), Arousal=False fits one (its row).
        try:
            event_density(db, event_type='spindle', stage=['NREM2'],
                          reject_artifacts=True)
        except ValueError as e:
            assert 'reject_types=' in str(e), str(e)
        else:
            _fail("reject_artifacts=True fitting two stored sets was answered")
        df = event_density(db, event_type='spindle', stage=['NREM2'],
                           reject_arousals=False)
        assert df.iloc[0]['reject_types'] == 'Artefact', df
        assert abs(df.iloc[0]['analysed_minutes'] - 40.0) < 1e-9, df
        print("   [ok] two stored pairs raise and name both; "
              "reject_types=['Artefact'] reads its own row (40.0 min); the "
              "booleans raise when two sets fit and read the one that fits")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def test_unqualified_read_never_guesses():
    """36d: with no reject set named, a two-set database is never read.

    The three cases the 4.8 reject-set gate found reading the wrong set
    silently when the reader inferred the set from ``detection_runs``. With
    no inference, each raises naming both stored sets, and ``reject_types=``
    reads the right denominator. A database storing ONE set reads it.
    """
    print("\n36d. Testing that an unqualified read never guesses the set:")
    import json
    import logging
    from turtlewave_hdEEG import dbwrite, ParalSWA, ParalEvents
    from turtlewave_hdEEG.density import event_density
    from turtlewave_hdEEG.utils import PRE_4_8_DEFAULT_REJECT_TYPES

    OLD = list(PRE_4_8_DEFAULT_REJECT_TYPES)
    A = ['Artefact']
    SP = ('spindle', 'Moelle2011', 11.0, 16.0)

    def add_run(conn, et, method, lo, hi, key, chans=('C3',), secs=None,
                link=True, stages='NREM2', params=None):
        run_id = f"run-{et}-{lo}-{','.join(key)}"
        dbwrite.record_run(
            conn, run_id, et, method, 'cit',
            json.dumps({'frequency': [lo, hi], 'reject_types': key}
                       if params is None else params),
            'None', 'normal', stages, subject='sub-R', reject_types=key)
        for chan in chans:
            for i in range(3):
                t = 100.0 + 5.0 * i
                conn.execute(
                    "INSERT INTO events (uuid, event_type, channel, "
                    "start_time, end_time, duration, stage, method, "
                    "freq_lower, freq_upper, run_id) "
                    "VALUES (?,?,?,?,?,?,?,?,?,?,?)",
                    (dbwrite.event_uuid5(et, chan, t, method, lo, hi,
                                         'NREM2'), et, chan, t, t + 1, 1.0,
                     'NREM2', method, lo, hi, run_id if link else None))
            dbwrite.upsert_processing_status(conn, et, chan, method, lo, hi,
                                             'NREM2', True)
        if secs:
            dbwrite.record_analysed_time(conn, 'sub-R', 'NREM2', secs,
                                         artefact_seconds_excluded=0.0,
                                         reject_types=key)

    def build(tmp, runs, sql=()):
        db = os.path.join(tmp, 'neural_events.db')
        ParalSWA(None, None, log_level=logging.CRITICAL
                 ).initialize_sqlite_database(db)
        conn = dbwrite.open_write_connection(db)
        try:
            dbwrite.ensure_direct_write_schema(conn)
            for args, kw in runs:
                add_run(conn, *args, **kw)
            for q in sql:
                conn.execute(q)
            conn.commit()
        finally:
            conn.close()
        return db

    def must_raise(db, **kw):
        try:
            event_density(db, subject='sub-R', **kw)
        except ValueError as e:
            msg = str(e)
            assert "'Arousal,Artefact,Move'" in msg and "'Artefact'" in msg, msg
            assert 'reject_types=' in msg, msg
        else:
            _fail(f"an unqualified read of a two-set database was answered "
                  f"({kw})")

    def minutes(db, key, **kw):
        df = event_density(db, subject='sub-R', reject_types=key, **kw)
        return sorted(set(df['analysed_minutes']))

    N2 = dict(event_type='spindle', stage=['NREM2'])
    # superset2: an old run whose scope a newer run's lookup only loosely
    # matched (per-epoch stage list, or no band in params_json), beside a
    # 4.8 run on another channel of the same scope.
    for name, run_kw, sql in (
            ('per-epoch stages', dict(stages="['NREM2', 'NREM3']"),
             ("DELETE FROM db_meta WHERE key LIKE '%stage%'",)),
            ('no band recorded', dict(params={}), ())):
        tmp = tempfile.mkdtemp(prefix='tw_noguess_')
        try:
            db = build(tmp, [((*SP, OLD), dict(secs=1800., chans=('C1',),
                                               **run_kw)),
                             ((*SP, A), dict(secs=2400., chans=('C2',)))],
                       sql)
            for kw in (N2, dict(N2, channel='C1'), dict(N2, channel='C2')):
                must_raise(db, **kw)
            assert minutes(db, OLD, channel='C1', **N2) == [30.0]
            assert minutes(db, A, channel='C2', **N2) == [40.0]
            print(f"   [ok] old run with {name} + 4.8 run on another channel: "
                  f"unqualified reads raise; reject_types= gives 30 / 40 min")
        finally:
            shutil.rmtree(tmp, ignore_errors=True)

    # unlinked: CSV-imported events with no run row beside a 4.8 run.
    SW = ('slow_wave', 'Staresina2015', 0.5, 1.25)
    SP2 = ('spindle', 'Moelle2011', 12.0, 15.0)
    for name, second, reads in (
            ('CSV spindle + 4.8 slow-wave run', SW,
             (dict(stage=['NREM2']), dict(), dict(stage=['NREM2'],
                                                  missing='nan'), N2)),
            ('CSV spindle 11-16 + 4.8 spindle 12-15 run', SP2,
             (N2, dict(N2, channel='C3'),
              dict(N2, freq_lower=11, freq_upper=16)))):
        tmp = tempfile.mkdtemp(prefix='tw_noguess_')
        try:
            db = build(tmp, [((*SP, OLD), dict(secs=1800., link=False)),
                             ((*second, A), dict(secs=2400., chans=('C5',)))],
                       ("DELETE FROM detection_runs WHERE event_type = "
                        "'spindle' AND run_id LIKE 'run-spindle-11.0%'",))
            for kw in reads:
                must_raise(db, **kw)
            assert minutes(db, OLD, freq_lower=11, freq_upper=16, **N2) == \
                [30.0]
            print(f"   [ok] {name}: {len(reads)} unqualified reads raise; "
                  f"reject_types=OLD gives the CSV rows 30 min")
        finally:
            shutil.rmtree(tmp, ignore_errors=True)

    # e2e_loose: a real old-set run relabelled to look pre-4.3 (per-epoch
    # stages, channel C1), then a 4.8 default run on Cz.
    tmp = tempfile.mkdtemp(prefix='tw_noguess_e2e_')
    try:
        ds, an = _synthetic_recording(tmp, ('NREM2',) * 4)
        an.add_event('Arousal', (35.0, 45.0))
        an.add_event('Move', (65.0, 70.0))
        work = os.path.join(tmp, 'w')
        os.makedirs(work)
        db = os.path.join(work, 'neural_events.db')
        pe = ParalEvents(ds, an, log_level=logging.CRITICAL)
        kw = dict(method='Moelle2011', chan=['Cz'], frequency=(11, 16),
                  stage=['NREM2'], json_dir=work, db_path=db,
                  subject='sub-T', cat=(1, 1, 1, 0))
        assert pe.detect_spindles(reject_types=OLD, **kw), "no spindles"
        c = sqlite3.connect(db)
        c.execute("UPDATE events SET channel='C1'")
        c.execute("UPDATE processing_status SET channel='C1'")
        c.execute("UPDATE detection_runs SET stages=?",
                  ("['NREM2', 'NREM3']",))
        c.execute("DELETE FROM db_meta WHERE key='stage_format'")
        c.commit()
        old_sec = c.execute("SELECT analysed_seconds FROM analysed_time"
                            ).fetchone()[0]
        c.close()
        # One set stored: the unqualified read uses it.
        df = event_density(db, event_type='spindle', stage=['NREM2'],
                           subject='sub-T')
        assert set(df['reject_types']) == {'Arousal,Artefact,Move'}, df
        assert abs(df.iloc[0]['analysed_minutes'] - old_sec / 60.) < 1e-9
        try:
            pe.detect_spindles(**kw)
            accepted = True
        except ValueError:
            accepted = False
        c = sqlite3.connect(db)
        keys = sorted(r[0] for r in c.execute(
            "SELECT DISTINCT reject_types FROM analysed_time"))
        c.close()
        if len(keys) > 1:
            for ch in (None, 'C1', 'Cz'):
                try:
                    event_density(db, event_type='spindle', stage=['NREM2'],
                                  subject='sub-T', channel=ch)
                except ValueError as e:
                    assert 'reject_types=' in str(e), str(e)
                else:
                    _fail(f"two-set read answered (channel={ch})")
            c1 = event_density(db, event_type='spindle', stage=['NREM2'],
                               subject='sub-T', channel='C1',
                               reject_types=OLD)
            assert abs(c1.iloc[0]['analysed_minutes'] - old_sec / 60.) < 1e-9
        print(f"   [ok] real run: one stored set reads it "
              f"({old_sec:.0f} s); the 4.8 Cz run was "
              f"{'accepted' if accepted else 'refused'}, stored sets {keys}, "
              f"and no unqualified read of the result guesses")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def test_reject_set_switch_by_replace():
    """36e: after a montage replace switches the set, the new set is usable.

    ``detection_runs`` keeps the replaced run's row. Check 4 used to count
    it, so after a replace from the 4.4-4.7 set to ``('Artefact',)`` every
    later run on that scope was refused under EITHER set. Only runs that
    still own an event row count now: the new set re-runs, the old is refused.
    """
    print("\n36e. Testing a reject-set switch made by replace_channels:")
    import logging
    from turtlewave_hdEEG import ParalEvents
    from turtlewave_hdEEG.utils import PRE_4_8_DEFAULT_REJECT_TYPES

    OLD = list(PRE_4_8_DEFAULT_REJECT_TYPES)
    tmp = tempfile.mkdtemp(prefix='tw_replace_switch_')
    try:
        ds, an = _synthetic_recording(tmp, ('NREM2',) * 4)
        an.add_event('Arousal', (35.0, 45.0))
        work = os.path.join(tmp, 'w')
        os.makedirs(work)
        db = os.path.join(work, 'neural_events.db')
        pe = ParalEvents(ds, an, log_level=logging.CRITICAL)
        kw = dict(method='Moelle2011', chan=['Cz'], frequency=(11, 16),
                  stage=['NREM2'], json_dir=work, db_path=db,
                  subject='sub-T', cat=(1, 1, 1, 0))
        assert pe.detect_spindles(reject_types=OLD, **kw), "no spindles"
        assert pe.detect_spindles(reject_types=['Artefact'],
                                  replace_channels=['Cz'], **kw)
        # The same (new) set again: an ordinary idempotent re-run.
        assert pe.detect_spindles(reject_types=['Artefact'], **kw)
        try:
            pe.detect_spindles(reject_types=OLD, **kw)
        except ValueError as e:
            assert "reject_types=['Artefact']" in str(e), str(e)
        else:
            _fail("a run under the replaced set was accepted over the new "
                  "set's rows")
        c = sqlite3.connect(db)
        try:
            live = c.execute(
                "SELECT DISTINCT d.reject_types FROM events e JOIN "
                "detection_runs d ON d.run_id = e.run_id").fetchall()
        finally:
            c.close()
        assert live == [('Artefact',)], live
        print("   [ok] after replacing OLD with 'Artefact', an 'Artefact' "
              "re-run is accepted and an OLD run is refused")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def test_arousal_threshold_warning():
    """A whole-signal threshold with scored arousals left in is warned about.

    The 4.8 default rejects Artefact only. Methods whose threshold is a mean,
    SD, percentile or MAD of the whole analysed signal
    (``WHOLE_SIGNAL_THRESHOLD_METHODS``) then compute it over arousal time
    too. One WARNING per detection call, never per channel, and only when the
    method is affected, ``Arousal`` is not rejected and the scoring holds an
    arousal in the analysed stages. The warning changes no result.
    """
    print("\n36h. Testing the arousal warning for whole-signal thresholds:")
    import logging
    from turtlewave_hdEEG import ParalEvents, ParalSWA, ParalKC
    from turtlewave_hdEEG.utils import (WHOLE_SIGNAL_THRESHOLD_METHODS,
                                        threshold_from_whole_signal)

    # The method table, one name at a time.
    affected = ['Ferrarelli2007', 'Moelle2011', 'Nir2011', 'Wamsley2012',
                'Martin2013', 'CIRUS', 'Ngo2015', 'Staresina2015',
                'DeltaZC', 'DeltaZC-P75', 'DeltaZC-M3']
    unaffected = ['Ray2015', 'Lacourse2018', 'Massimini2004',
                  'AASM/Massimini2004', 'DeltaZC-F24.5', 'DeltaZC-F0']
    assert all(threshold_from_whole_signal(m) for m in affected), \
        [m for m in affected if not threshold_from_whole_signal(m)]
    assert not any(threshold_from_whole_signal(m) for m in unaffected), \
        [m for m in unaffected if threshold_from_whole_signal(m)]
    assert threshold_from_whole_signal('Lacourse2018',
                                       {'abs_pow_thresh': -1.0})
    assert 'Moelle2011' in WHOLE_SIGNAL_THRESHOLD_METHODS
    print("   [ok] method table: affected and unaffected methods as "
          "documented; Lacourse2018 only with a negative abs_pow_thresh")

    class _Grab(logging.Handler):
        def __init__(self):
            super().__init__(logging.WARNING)
            self.msgs = []

        def emit(self, record):
            self.msgs.append(record.getMessage())

    def warnings_of(proc, call, **kw):
        grab = _Grab()
        proc.logger.setLevel(logging.WARNING)
        for h in list(proc.logger.handlers):   # keep the test output quiet
            proc.logger.removeHandler(h)
        proc.logger.addHandler(grab)
        try:
            getattr(proc, call)(**kw)
        finally:
            proc.logger.removeHandler(grab)
        return [m for m in grab.msgs if 'scored arousals' in m]

    tmp = tempfile.mkdtemp(prefix='tw_arousal_warn_')
    try:
        stages = ('NREM2', 'NREM2', 'NREM3', 'NREM3')
        os.makedirs(os.path.join(tmp, 'a'))
        dataset, annot = _synthetic_recording(
            os.path.join(tmp, 'a'), stages, chan_names=('Cz', 'C4'))
        annot.add_event('Arousal', (35.0, 45.0))        # NREM2, 10 s
        annot.add_event('Arousal', (100.0, 104.0))      # NREM3, 4 s
        os.makedirs(os.path.join(tmp, 'b'))
        dataset_b, annot_b = _synthetic_recording(
            os.path.join(tmp, 'b'), stages, chan_names=('Cz', 'C4'))

        n = [0]

        def sp(ds, an, **kw):
            n[0] += 1
            out = os.path.join(tmp, f'run{n[0]}')
            os.makedirs(out)
            args = dict(method='Moelle2011', chan=['Cz', 'C4'],
                        frequency=(11, 16), stage=['NREM2'], json_dir=out,
                        db_path=os.path.join(out, 'neural_events.db'),
                        subject='sub-T', cat=(1, 1, 1, 0))
            args.update(kw)
            return warnings_of(ParalEvents(ds, an, log_level=logging.WARNING),
                               'detect_spindles', **args)

        got = sp(dataset, annot, reject_types=['Artefact'])
        assert len(got) == 1, got
        c = sqlite3.connect(os.path.join(tmp, 'run1', 'neural_events.db'))
        try:
            ran = sorted(r[0] for r in c.execute(
                "SELECT DISTINCT channel FROM processing_status"))
        finally:
            c.close()
        assert ran == ['C4', 'Cz'], ran   # both channels ran, one warning
        assert got[0].startswith('Moelle2011 sets its threshold from the '
                                 'whole analysed signal'), got[0]
        # Only the NREM2 arousal is in the analysed stage.
        assert '1 scored arousals (10 s)' in got[0], got[0]
        assert "hide spindles" in got[0], got[0]
        assert "reject_types=['Artefact', 'Arousal']" in got[0], got[0]
        print("   [ok] Moelle2011, two channels, arousal in NREM2 not "
              "rejected: one warning for the call, counting only the "
              "analysed stage's arousal")
        got = sp(dataset, annot, reject_types=['Artefact'],
                 method=['Moelle2011', 'Ray2015'],
                 stage=['NREM2', 'NREM3'])
        assert len(got) == 1 and got[0].startswith('Moelle2011 sets') and \
            '2 scored arousals (14 s)' in got[0], got
        assert sp(dataset, annot, reject_types=['Artefact', 'Arousal']) \
            == []
        assert sp(dataset_b, annot_b, reject_types=['Artefact']) == []
        assert sp(dataset, annot, reject_types=['Artefact'],
                  method='Ray2015') == []
        assert sp(dataset, annot, reject_types=['Artefact'],
                  stage=['NREM3'], frequency=(11, 16)) != []
        print("   [ok] no warning with Arousal rejected, with no arousals, "
              "or for Ray2015; a multi-method run warns once, naming only "
              "the affected method")

        def sw(proc_cls, call, **kw):
            n[0] += 1
            out = os.path.join(tmp, f'run{n[0]}')
            os.makedirs(out)
            args = dict(chan=['Cz', 'C4'], stage=['NREM2', 'NREM3'],
                        json_dir=out, subject='sub-T', cat=(1, 1, 1, 0),
                        db_path=os.path.join(out, 'neural_events.db'),
                        reject_types=['Artefact'])
            args.update(kw)
            return warnings_of(proc_cls(dataset, annot,
                                        log_level=logging.WARNING),
                               call, **args)

        got = sw(ParalSWA, 'detect_slow_waves', method='Staresina2015')
        assert len(got) == 1 and 'hide slow waves' in got[0] and \
            got[0].startswith('Staresina2015 sets'), got
        got = sw(ParalSWA, 'detect_slow_waves', method='DeltaZC-P75')
        assert len(got) == 1 and 'hide delta waves' in got[0], got
        assert sw(ParalSWA, 'detect_slow_waves',
                  method='DeltaZC-F24.5') == []
        assert sw(ParalSWA, 'detect_slow_waves',
                  method='Massimini2004') == []
        assert sw(ParalKC, 'detect_kcomplexes',
                  method='AASM/Massimini2004') == []
        print("   [ok] slow waves: Staresina2015 and DeltaZC-P75 warn once; "
              "DeltaZC-F, Massimini2004 and the K-complex detector do not")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def test_pac_rows_record_their_reject_set():
    """36f: pac_coupling keys on the reject set (4.8).

    A pre-4.8 table is migrated in place: its rows are kept and labelled
    ``PAC_REJECT_NOT_RECORDED`` (their set was never stored), a view over it
    survives, the journal mode is untouched, and a second open is a no-op.
    A run under another set adds rows beside the stored ones; the same set
    replaces its own. An insert that names no set (an older TurtleWave
    writing into a migrated database) gets the not-recorded label.
    """
    print("\n36f. Testing reject_types on pac_coupling:")
    import logging
    from turtlewave_hdEEG import dbwrite, ParalPAC

    NR = dbwrite.PAC_REJECT_NOT_RECORDED
    tmp = tempfile.mkdtemp(prefix='tw_pac_reject_')
    try:
        db = os.path.join(tmp, 'neural_events.db')
        # The 4.7 table, verbatim apart from comments.
        c = sqlite3.connect(db)
        c.execute("PRAGMA journal_mode = DELETE")
        c.execute(
            "CREATE TABLE pac_coupling (subject TEXT NOT NULL, channel TEXT "
            "NOT NULL, event_type TEXT NOT NULL, method TEXT NOT NULL, stage "
            "TEXT NOT NULL, phase_freq_lower REAL NOT NULL, phase_freq_upper "
            "REAL NOT NULL, amp_freq_lower REAL NOT NULL, amp_freq_upper REAL "
            "NOT NULL, mi_raw REAL, mi_norm REAL, median_mi_pval REAL, "
            "preferred_phase_rad REAL, preferred_phase_deg REAL, "
            "mean_vector_length REAL, rho REAL, rayleigh_z REAL, rayleigh_p "
            "REAL, n_events INTEGER NOT NULL, idpac TEXT, ref_chan TEXT, "
            "invert INTEGER, turtlewave_version TEXT, processing_timestamp "
            "TEXT, source_path TEXT, PRIMARY KEY (subject, channel, "
            "event_type, method, stage, phase_freq_lower, phase_freq_upper, "
            "amp_freq_lower, amp_freq_upper))")
        for ch in ('C3', 'C4'):
            c.execute(
                "INSERT INTO pac_coupling (subject, channel, event_type, "
                "method, stage, phase_freq_lower, phase_freq_upper, "
                "amp_freq_lower, amp_freq_upper, mi_raw, n_events) VALUES "
                "('sub-P', ?, 'slow_wave', 'Staresina2015', 'NREM2', 0.5, "
                "1.25, 11.0, 16.0, 0.11, 100)", (ch,))
        c.execute("CREATE VIEW v_user_pac AS SELECT channel, mi_raw "
                  "FROM pac_coupling")
        # User-created objects on the table: an index and a trigger that
        # still apply after the migration, and an index on a column the
        # migrated table does not keep (it must be skipped and logged).
        c.execute("ALTER TABLE pac_coupling ADD COLUMN user_note TEXT")
        c.execute("CREATE INDEX idx_user_pac_mi ON pac_coupling(mi_raw)")
        c.execute("CREATE INDEX idx_user_pac_note ON pac_coupling(user_note)")
        c.execute("CREATE TABLE user_pac_log (channel TEXT)")
        c.execute("CREATE TRIGGER trg_user_pac AFTER INSERT ON pac_coupling "
                  "BEGIN INSERT INTO user_pac_log VALUES (new.channel); END")
        # The reviewer's stale_objs case: a trigger and a view that name the
        # user-added column. SQLite accepts both at CREATE time on the new
        # table, so recreating them would break every later PAC insert.
        c.execute("CREATE TABLE user_note_log (x)")
        c.execute("CREATE TRIGGER trg_user_note AFTER INSERT ON pac_coupling "
                  "BEGIN INSERT INTO user_note_log VALUES (new.user_note); "
                  "END")
        c.execute("CREATE VIEW v_user_note AS SELECT channel, user_note "
                  "FROM pac_coupling")
        # A view over the table that fails to read for another reason (its
        # other table is gone): dropped and logged, not left broken.
        c.execute("CREATE TABLE ghost_pac (channel TEXT)")
        c.execute("CREATE VIEW v_ghost_pac AS SELECT p.channel FROM "
                  "pac_coupling p JOIN ghost_pac g ON g.channel = p.channel")
        c.execute("DROP TABLE ghost_pac")
        c.commit()
        c.close()

        def state():
            c = sqlite3.connect(db)
            try:
                pk = [r[1] for r in sorted(
                    c.execute("PRAGMA table_info(pac_coupling)"),
                    key=lambda r: r[5]) if r[5]]
                rows = c.execute(
                    "SELECT channel, reject_types, mi_raw FROM pac_coupling "
                    "ORDER BY 1, 2").fetchall()
                return (pk, rows, c.execute(
                    "PRAGMA journal_mode").fetchone()[0], c.execute(
                    "SELECT COUNT(*) FROM v_user_pac").fetchone()[0])
            finally:
                c.close()

        class _Grab(logging.Handler):
            def __init__(self):
                super().__init__(logging.WARNING)
                self.msgs = []

            def emit(self, record):
                self.msgs.append(record.getMessage())

        grab = _Grab()
        mig_log = logging.getLogger('tw_test_pac_migration')
        mig_log.addHandler(grab)
        mig_log.propagate = False
        for i in (1, 2):
            conn = dbwrite.open_write_connection(db)
            try:
                # legacy_alter_table is per connection; a caller that had it
                # ON must get it back ON (the migration switches it ON for
                # the rename and used to force it OFF afterwards).
                conn.execute("PRAGMA legacy_alter_table = ON")
                dbwrite.ensure_direct_write_schema(conn, mig_log)
                legacy = conn.execute(
                    "PRAGMA legacy_alter_table").fetchone()[0]
            finally:
                conn.close()
            assert legacy == 1, f"legacy_alter_table left at {legacy}"
            pk, rows, journal, n_view = state()
            assert pk[-1] == 'reject_types' and len(pk) == 10, pk
            assert rows == [('C3', NR, 0.11), ('C4', NR, 0.11)], rows
            assert journal == 'delete', journal
            assert n_view == 2, n_view
        print(f"   [ok] a 4.7 table migrates: key gains reject_types, rows "
              f"kept as {NR!r}, view kept, journal 'delete' kept; the second "
              f"open changes nothing")
        c = sqlite3.connect(db)
        try:
            objs = {r[0]: r[1] for r in c.execute(
                "SELECT name, type FROM sqlite_master "
                "WHERE tbl_name = 'pac_coupling' AND sql IS NOT NULL")}
            assert objs.get('idx_user_pac_mi') == 'index', objs
            assert objs.get('trg_user_pac') == 'trigger', objs
            assert 'idx_user_pac_note' not in objs, objs
            assert 'trg_user_note' not in objs, objs
            views = {r[0] for r in c.execute(
                "SELECT name FROM sqlite_master WHERE type = 'view'")}
            assert 'v_user_note' not in views and \
                'v_ghost_pac' not in views and 'v_user_pac' in views, views
            c.execute(
                "INSERT INTO pac_coupling (subject, channel, event_type, "
                "method, stage, phase_freq_lower, phase_freq_upper, "
                "amp_freq_lower, amp_freq_upper, n_events) VALUES "
                "('sub-T', 'TRG', 'x', 'm', 's', 0, 1, 2, 3, 1)")
            assert c.execute("SELECT channel FROM user_pac_log").fetchall() \
                == [('TRG',)]
            c.execute("DELETE FROM pac_coupling WHERE subject = 'sub-T'")
            c.commit()
        finally:
            c.close()
        for obj in ('idx_user_pac_note', 'trg_user_note', 'v_user_note',
                    'v_ghost_pac'):
            skipped = [m for m in grab.msgs if repr(obj) in m]
            assert len(skipped) == 1 and 'NOT recreated' in skipped[0], \
                (obj, grab.msgs)
            if obj != 'v_ghost_pac':
                assert "'user_note'" in skipped[0], skipped[0]
        assert not [m for m in grab.msgs
                    if 'idx_user_pac_mi' in m or 'trg_user_pac' in m], \
            grab.msgs
        print("   [ok] user index and trigger recreated (trigger fires); an "
              "index, a trigger and a view naming a dropped column skipped "
              "with one warning each (PAC insert still works); a view that "
              "no longer reads dropped and logged; legacy_alter_table "
              "restored to ON")

        # SQLite can end a transaction itself part-way (some errors roll
        # back the whole transaction). The migration must then raise, not
        # commit an autocommitted half and log "Migrated".
        db2 = os.path.join(tmp, 'rolled_back.db')
        c = sqlite3.connect(db2)
        c.execute(
            "CREATE TABLE pac_coupling (subject TEXT NOT NULL, channel TEXT "
            "NOT NULL, event_type TEXT NOT NULL, method TEXT NOT NULL, stage "
            "TEXT NOT NULL, phase_freq_lower REAL NOT NULL, phase_freq_upper "
            "REAL NOT NULL, amp_freq_lower REAL NOT NULL, amp_freq_upper REAL "
            "NOT NULL, n_events INTEGER NOT NULL, PRIMARY KEY (subject, "
            "channel, event_type, method, stage, phase_freq_lower, "
            "phase_freq_upper, amp_freq_lower, amp_freq_upper))")
        c.execute("INSERT INTO pac_coupling VALUES "
                  "('s', 'C3', 'x', 'm', 'N2', 0.5, 1.25, 11, 16, 5)")
        c.commit()
        c.close()

        class _EndsTransaction(sqlite3.Connection):
            """Reports the transaction as ended before the commit."""
            @property
            def in_transaction(self):
                return False

        conn = sqlite3.connect(db2, factory=_EndsTransaction)
        try:
            try:
                dbwrite.ensure_pac_schema(conn, mig_log)
                raised = False
            except sqlite3.OperationalError as exc:
                raised = 'part-way' in str(exc)
        finally:
            conn.close()
        assert raised, "a transaction ended part-way was not reported"
        c = sqlite3.connect(db2)
        try:
            cols = {r[1] for r in c.execute("PRAGMA table_info(pac_coupling)")}
            n_rows = c.execute("SELECT COUNT(*) FROM pac_coupling").fetchone()
        finally:
            c.close()
        assert 'reject_types' not in cols and n_rows == (1,), (cols, n_rows)
        print("   [ok] a transaction SQLite ended part-way raises; the old "
              "table and its row are untouched")

        class _FakeDataset:
            filename = os.path.join(tmp, 'x.set')
            header = {'s_freq': 100.0}

        pac = ParalPAC(dataset=_FakeDataset(), rootpath=tmp,
                       log_level=logging.CRITICAL)

        def store(mi, **kw):
            return pac.store_pac_to_database(
                db_path=db, subject='sub-P', event_type='slow_wave',
                method='Staresina2015', stage='NREM2', phase_freq=(0.5, 1.25),
                amp_freq=(11.0, 16.0), idpac=(1, 2, 4),
                results={'C3': {'0.5-1.25Hz_11-16Hz': {
                    'mi_raw': mi, 'n_segments': 90, 'amp_file': 'x.npy'}}},
                **kw)

        st = store(0.22, reject_types=['Artefact'])
        assert (st['added'], st['updated']) == (1, 0), st
        st = store(0.23, reject_types=('Artefact',))
        assert (st['added'], st['updated']) == (0, 1), st
        st = store(0.24, reject_types=[])
        assert (st['added'], st['updated']) == (1, 0), st
        rows = state()[1]
        assert rows == [('C3', '', 0.24), ('C3', NR, 0.11),
                        ('C3', 'Artefact', 0.23), ('C4', NR, 0.11)], rows
        print("   [ok] another set adds rows beside the stored ones; the same "
              "set replaces its own; '' (reject nothing) is its own set")

        # An older TurtleWave inserts without the column: labelled NR, and
        # its INSERT OR REPLACE replaces only the NR row.
        c = sqlite3.connect(db)
        c.execute(
            "INSERT OR REPLACE INTO pac_coupling (subject, channel, "
            "event_type, method, stage, phase_freq_lower, phase_freq_upper, "
            "amp_freq_lower, amp_freq_upper, mi_raw, n_events) VALUES "
            "('sub-P', 'C3', 'slow_wave', 'Staresina2015', 'NREM2', 0.5, "
            "1.25, 11.0, 16.0, 0.99, 100)")
        c.commit()
        c.close()
        rows = state()[1]
        assert ('C3', NR, 0.99) in rows and ('C3', 'Artefact', 0.23) in rows
        assert len(rows) == 4, rows
        print("   [ok] an insert naming no set (older version) is labelled "
              "not recorded and leaves the other sets' rows alone")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


class _ListHandler:
    """Collect formatted log records from one logger (test helper)."""

    def __init__(self, name):
        import logging
        self.records = []
        outer = self

        class _H(logging.Handler):
            def emit(self, record):
                outer.records.append(record.getMessage())

        self.handler = _H(level=logging.DEBUG)
        self.logger = logging.getLogger(name)
        self.logger.addHandler(self.handler)

    def close(self):
        self.logger.removeHandler(self.handler)


def test_scoring_changed_warning_caps_channels():
    """36g: the scoring_changed warning names at most 12 channels.

    On a 256-channel montage it listed every channel. 15 channels detected
    under another scoring than the denominator's: the warning names 12 and
    says "and 3 more", and all 15 rows still carry scoring_changed=True.
    """
    print("\n36g. Testing the capped scoring_changed channel list:")
    import json
    import logging
    from turtlewave_hdEEG import dbwrite, ParalSWA
    from turtlewave_hdEEG.density import event_density, _capped_names

    assert _capped_names(['b', 'a']) == 'a, b'
    assert _capped_names([f'E{i:03d}' for i in range(1, 14)]).endswith(
        'E012 and 1 more')
    tmp = tempfile.mkdtemp(prefix='tw_cap_')
    cap = _ListHandler('tw_test_cap')
    try:
        db = os.path.join(tmp, 'neural_events.db')
        ParalSWA(None, None, log_level=logging.CRITICAL
                 ).initialize_sqlite_database(db)
        conn = dbwrite.open_write_connection(db)
        try:
            dbwrite.ensure_direct_write_schema(conn)
            dbwrite.record_run(conn, 'r1', 'spindle', 'Moelle2011', 'c',
                               json.dumps({'frequency': [11.0, 16.0]}),
                               'None', 'normal', 'NREM2', subject='sub-C',
                               reject_types=['Artefact'])
            chans = [f'E{i:03d}' for i in range(1, 16)]
            for ch in chans:
                conn.execute(
                    "INSERT INTO events (uuid, event_type, channel, "
                    "start_time, end_time, duration, stage, method, "
                    "freq_lower, freq_upper, run_id) "
                    "VALUES (?,?,?,?,?,?,?,?,?,?,?)",
                    (dbwrite.event_uuid5('spindle', ch, 10.0, 'Moelle2011',
                                         11.0, 16.0, 'NREM2'), 'spindle', ch,
                     10.0, 11.0, 1.0, 'NREM2', 'Moelle2011', 11.0, 16.0,
                     'r1'))
            dbwrite.record_analysed_time(conn, 'sub-C', 'NREM2', 600.0,
                                         reject_types=['Artefact'])
            conn.execute("UPDATE detection_runs SET annotation_hash = 'old'")
            conn.execute("UPDATE analysed_time SET annotation_hash = 'new'")
            conn.commit()
        finally:
            conn.close()
        cap.logger.setLevel(logging.DEBUG)
        df = event_density(db, event_type='spindle', stage=['NREM2'],
                           logger_=cap.logger)
        assert len(df) == 15 and df['scoring_changed'].all(), df
        msgs = [m for m in cap.records if 'scoring changed' in m]
        assert len(msgs) == 1, cap.records
        assert 'E001, E002' in msgs[0] and 'E012 and 3 more' in msgs[0], msgs
        assert 'E013' not in msgs[0], msgs[0]
        print("   [ok] 15 flagged channels: the warning names E001..E012 "
              "'and 3 more'; all 15 rows flagged")
    finally:
        cap.close()
        shutil.rmtree(tmp, ignore_errors=True)


def test_density_warns_on_events_from_another_reject_set():
    """36i: a read whose scope holds events of another reject set warns.

    ``event_density`` divides every in-scope event by the denominator of
    the set in use, whatever set the event's run used. 4.8.0 keeps the
    numbers and logs one warning naming the events and channels whose run
    (``events.run_id`` -> ``detection_runs.reject_types``) recorded another
    set. Zero-event channels have no run link and cannot be named. No
    warning for a single-set scope or for events with no run link, and the
    returned frame is the same as without the check.
    """
    print("\n36i. Testing the warning for events of another reject set:")
    import json
    import logging
    import numpy as np
    import pandas as pd
    from wonambi import Dataset
    from wonambi.ioeeg import write_edf
    from turtlewave_hdEEG import dbwrite, ParalEvents, ParalSWA
    from turtlewave_hdEEG import density as dens
    from turtlewave_hdEEG.utils import PRE_4_8_DEFAULT_REJECT_TYPES

    OLD = list(PRE_4_8_DEFAULT_REJECT_TYPES)
    tag = 'reject_types='
    tmp = tempfile.mkdtemp(prefix='tw_mixed_set_')
    cap = _ListHandler('tw_test_mixed_set')
    cap.logger.setLevel(logging.DEBUG)

    def read(db, rs):
        """Density with the check, its mixed-set warnings, and without it."""
        cap.records.clear()
        kw = dict(event_type='spindle', method='Moelle2011',
                  stage=['NREM2'], reject_types=rs, logger_=cap.logger)
        df = dens.event_density(db, **kw)
        warned = [m for m in cap.records if 'but ' in m and tag in m
                  and 'denominator of' in m]
        real = dens._warn_mixed_reject_sets
        dens._warn_mixed_reject_sets = lambda *a, **k: {}
        try:
            base = dens.event_density(db, **kw)
        finally:
            dens._warn_mixed_reject_sets = real
        pd.testing.assert_frame_equal(df, base)
        return df, warned

    def synthetic_db(name, run_link):
        """Two channels of events under an 'Artefact' run, or unlinked."""
        db = os.path.join(tmp, name)
        ParalSWA(None, None, log_level=logging.CRITICAL
                 ).initialize_sqlite_database(db)
        conn = dbwrite.open_write_connection(db)
        try:
            dbwrite.ensure_direct_write_schema(conn)
            # A run under another set that owns no event: never compared.
            dbwrite.record_run(conn, 'r_old', 'spindle', 'Moelle2011', 'c',
                               json.dumps({'frequency': [11.0, 16.0]}),
                               'None', 'normal', 'NREM2', subject='sub-M',
                               reject_types=OLD)
            dbwrite.record_run(conn, 'r_new', 'spindle', 'Moelle2011', 'c',
                               json.dumps({'frequency': [11.0, 16.0]}),
                               'None', 'normal', 'NREM2', subject='sub-M',
                               reject_types=['Artefact'])
            for ch in ('Cz', 'C4'):
                for t0 in (10.0, 40.0):
                    conn.execute(
                        "INSERT INTO events (uuid, event_type, channel, "
                        "start_time, end_time, duration, stage, method, "
                        "freq_lower, freq_upper, run_id) "
                        "VALUES (?,?,?,?,?,?,?,?,?,?,?)",
                        (dbwrite.event_uuid5('spindle', ch, t0, 'Moelle2011',
                                             11.0, 16.0, 'NREM2'),
                         'spindle', ch, t0, t0 + 1.0, 1.0, 'NREM2',
                         'Moelle2011', 11.0, 16.0,
                         'r_new' if run_link else None))
            dbwrite.record_analysed_time(conn, 'sub-M', 'NREM2', 600.0,
                                         reject_types=['Artefact'])
            conn.commit()
        finally:
            conn.close()
        return db

    try:
        # The probe's database: Cz detected under the 4.4-4.7 set, C4 (a
        # 1 Hz sine, fires nothing) under 'Artefact'.
        ds, an = _synthetic_recording(tmp, ('NREM2',) * 4,
                                      chan_names=('Cz', 'C4'))
        an.add_event('Arousal', (35.0, 45.0))
        d = ds.read_data()
        n_ = d.data[0].shape[1]
        d.data[0][1] = (50 * np.sin(2 * np.pi * 1.0 * np.arange(n_)
                                    / d.s_freq)).astype('f')
        write_edf(d, os.path.join(tmp, 'sub-T.edf'))
        ds = Dataset(os.path.join(tmp, 'sub-T.edf'))
        work = os.path.join(tmp, 'w')
        os.makedirs(work)
        db = os.path.join(work, 'neural_events.db')
        kw = dict(method='Moelle2011', frequency=(11, 16), stage=['NREM2'],
                  cat=(1, 1, 1, 0), subject='sub-T', db_path=db,
                  json_dir=work)
        ParalEvents(ds, an, log_level=logging.CRITICAL).detect_spindles(
            chan=['Cz'], reject_types=OLD, **kw)
        ParalEvents(ds, an, log_level=logging.CRITICAL).detect_spindles(
            chan=['C4'], reject_types=['Artefact'], **kw)
        c = sqlite3.connect(db)
        try:
            by_chan = c.execute("SELECT channel, COUNT(*) FROM events "
                                "GROUP BY channel").fetchall()
        finally:
            c.close()
        assert by_chan == [('Cz', 4)], by_chan

        # Read with the OLD set: Cz's events match it, and C4 (detected
        # under 'Artefact') has no event, so nothing can name it.
        df, warned = read(db, OLD)
        assert warned == [], warned
        c4 = df[df['channel'] == 'C4'].iloc[0]
        assert c4['n_events'] == 0 and c4['density_per_min'] == 0.0, df
        print("   [ok] reject_types=OLD: no warning; C4 (zero events, "
              "detected under 'Artefact') cannot be checked and reads 0.0")

        # Read with ['Artefact']: Cz's 4 events came from the OLD run.
        df, warned = read(db, ['Artefact'])
        assert len(warned) == 1, cap.records
        w = warned[0]
        assert ("4 event(s) on channel(s) Cz were detected with "
                "reject_types='Arousal,Artefact,Move'") in w, w
        assert "denominator of reject_types='Artefact'" in w, w
        assert 'C4' not in w, w
        cz = df[df['channel'] == 'Cz'].iloc[0]
        assert cz['n_events'] == 4 and cz['density_per_min'] == 2.0, df
        print("   [ok] reject_types=['Artefact']: one warning naming Cz with "
              "4 events under 'Arousal,Artefact,Move'; density unchanged")

        # A scope whose events all come from one set does not warn, even
        # with a run of another set (owning no event) recorded.
        df, warned = read(synthetic_db('single.db', True), ['Artefact'])
        assert warned == [] and len(df) == 2, (warned, df)
        print("   [ok] single-set scope: no warning")

        # Events with no run link (older databases, CSV imports): no check.
        df, warned = read(synthetic_db('unlinked.db', False), ['Artefact'])
        assert warned == [] and len(df) == 2, (warned, df)
        print("   [ok] unlinked events: no warning")
        print("   [ok] every read returned the same frame as without the "
              "check")
    finally:
        cap.close()
        shutil.rmtree(tmp, ignore_errors=True)


def test_comodulogram_runs_and_has_amp_by_phase_shape():
    """``generate_comodulogram`` returns an ``(n_amp, n_pha)`` map.

    It passed the bands positionally into ``Pac.filterfit(sf, x_pha,
    x_amp=None, n_perm=200, ...)``, which raised ``TypeError`` (``n_perm``
    given twice); the fallback then raised on the x_pha/x_amp shape check, so
    the method returned ``None`` on every call. Also pins that the seeded
    surrogates reproduce exactly and that ``idpac[1] == 0`` gives NaN
    p-values instead of crashing.
    """
    print("\n30. Testing the PAC comodulogram:")

    import logging
    import warnings
    from turtlewave_hdEEG import ParalPAC

    tmp = tempfile.mkdtemp(prefix='tw_comod_')
    try:
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            dataset, annot = _synthetic_recording(tmp, ('NREM2', 'NREM2'))
            pac = ParalPAC(dataset=dataset, annotations=annot, rootpath=tmp,
                           log_level=logging.CRITICAL)
            pha = [(0.5, 1.5), (1.5, 4), (4, 8)]
            amp = [(8, 13), (13, 30)]
            kw = dict(chan='Cz', stage=['NREM2'], phase_freqs=pha,
                      amp_freqs=amp, out_dir=os.path.join(tmp, 'comod'))

            res = pac.generate_comodulogram(idpac=(2, 3, 4), **kw)
            assert res is not None, "generate_comodulogram returned None"
            comod = res['comod']
            assert comod.shape == (len(amp), len(pha)), comod.shape
            assert np.all(np.isfinite(comod)), comod
            assert res['pvalues'].shape == comod.shape, res['pvalues'].shape
            assert np.all(np.isfinite(res['pvalues'])), res['pvalues']
            assert os.path.exists(res['output_file'])
            assert os.path.exists(res['fig_file'])
            saved = np.load(res['output_file'])
            assert np.array_equal(saved['comod'], comod)
            print(f"[ok] idpac=(2,3,4): comod shape {comod.shape} "
                  f"(n_amp, n_pha), finite, p-values {res['pvalues'].shape}, "
                  f".npz + .png written")

            again = pac.generate_comodulogram(idpac=(2, 3, 4), **kw)
            assert np.array_equal(again['comod'], comod), (
                "seeded surrogates did not reproduce the z-scored map")
            assert np.array_equal(again['pvalues'], res['pvalues'])
            print("[ok] a second run reproduces the surrogate-normalised map "
                  "and p-values exactly")

            raw = pac.generate_comodulogram(idpac=(2, 0, 0), **kw)
            assert raw is not None, "idpac=(2,0,0) returned None"
            assert raw['comod'].shape == (len(amp), len(pha))
            assert np.all(np.isnan(raw['pvalues'])), raw['pvalues']
            assert np.all((raw['comod'] > 0) & (raw['comod'] < 1)), (
                f"raw Tort MI outside (0, 1): {raw['comod']}")
            print("[ok] idpac=(2,0,0): raw Tort MI in (0, 1), p-values NaN")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def test_pac_event_band_filter_is_exact():
    """PAC selects events stored at EXACTLY the requested band.

    The filter was ``freq_lower >= lo AND freq_upper <= hi``, so asking for
    0.1-4 Hz also pooled a 0.5-1.25 Hz run of the same method on the same
    channel. Also pins the diagnostic for a band nothing was stored at, and
    that ``idpac=(2, 0, 0)`` (no surrogates) stores a NaN p-value rather than
    aborting the channel inside tensorpac's ``infer_pvalues``.
    """
    print("\n31. Testing the exact PAC event band filter:")

    import logging
    import uuid as _uuid
    import warnings
    from turtlewave_hdEEG import ParalPAC

    tmp = tempfile.mkdtemp(prefix='tw_pacband_')
    try:
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            dataset, db_path = _pac_coupled_recording(tmp)
            # Second run of the same method on the same channel at a band
            # nested inside the first one: same 50 events, other band.
            conn = sqlite3.connect(db_path)
            try:
                rows = conn.execute(
                    "SELECT channel, start_time, end_time, duration, stage, "
                    "method FROM events").fetchall()
                for r in rows:
                    conn.execute(
                        "INSERT INTO events VALUES (?,?,?,?,?,?,?,?,?,?)",
                        (str(_uuid.uuid4()), 'slow_wave') + tuple(r)
                        + (0.5, 1.25))
                conn.commit()
            finally:
                conn.close()

            pac = ParalPAC(dataset=dataset, rootpath=tmp,
                           log_level=logging.WARNING)
            cap = _ListHandler('turtlewave_hdEEG.pacprocessor')

            def run(band, idpac=(2, 3, 4)):
                pac.tracking = {'event_pac': {}}
                pac.analyze_pac(
                    chan=['Cz'], stage=['NREM2'], idpac=idpac,
                    phase_freq=(0.5, 1.25), amp_freq=(11, 16),
                    use_detected_events=True, event_type='slow_wave',
                    event_opts={'buffer': 1.0, 'sw_method': 'Massimini2004',
                                'sw_freq_range': band},
                    db_path=db_path, out_dir=os.path.join(tmp, 'pac_out'),
                    write_db=False, write_csv=True)
                return pac.tracking['event_pac'].get('Cz', {}).get(
                    '0.5-1.25Hz_11-16Hz')

            try:
                for band in ((0.1, 4.0), (0.5, 1.25)):
                    entry = run(band)
                    assert entry is not None, f"no PAC result at {band}"
                    assert entry['n_segments'] == 50, (
                        f"band {band} selected {entry['n_segments']} events; "
                        f"exactly the 50 stored at that band expected (100 = "
                        f"both runs pooled)")
                print("[ok] 0.1-4.0 Hz and 0.5-1.25 Hz each select their own "
                      "50 events, not the 100 the range filter pooled")

                cap.records.clear()
                assert run((0.3, 2.0)) is None, "an unstored band gave a result"
                hits = [m for m in cap.records if 'Bands stored' in m]
                assert len(hits) == 1, cap.records
                assert '(0.1, 4.0)' in hits[0] and '(0.5, 1.25)' in hits[0], (
                    hits[0])
                print(f"[ok] an unstored band selects nothing and warns once: "
                      f"{hits[0][:110]}...")

                entry = run((0.5, 1.25), idpac=(2, 0, 0))
                assert entry is not None, (
                    "idpac=(2,0,0) aborted the channel (infer_pvalues on no "
                    "surrogates)")
                csv = pd.read_csv(entry['outputfile'])
                assert np.isnan(csv['median_mi_pval'][0]), csv['median_mi_pval']
                assert entry['mi_raw'] == entry['mi_norm']
                print(f"[ok] idpac=(2,0,0): channel completes, "
                      f"median_mi_pval is NaN, mi_raw == mi_norm "
                      f"== {entry['mi_raw']:.6f}")
            finally:
                cap.close()
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def test_sw_default_band_follows_the_method():
    """``frequency=None`` resolves to the method's own band.

    The old default ``(0.1, 4)`` applied to every method; for Ngo2015 and
    Staresina2015 the upper bound is the low-pass cut-off, so both ran at a
    4 Hz low-pass instead of the published 3.5 Hz / 1.25 Hz.
    """
    print("\n32. Testing the per-method default slow-wave band:")

    import logging
    import warnings
    from turtlewave_hdEEG import ParalSWA, resolve_sw_frequency
    from turtlewave_hdEEG.extensions import ImprovedDetectSlowWave

    assert resolve_sw_frequency('Ngo2015') == (0.5, 3.5)
    assert resolve_sw_frequency('Staresina2015') == (0.5, 1.25)
    assert resolve_sw_frequency('Massimini2004') == (0.1, 4)
    assert resolve_sw_frequency('AASM/Massimini2004') == (0.1, 4)
    assert resolve_sw_frequency('Ngo2015', (0.3, 2)) == (0.3, 2)
    try:
        resolve_sw_frequency(['Ngo2015', 'Massimini2004'])
    except ValueError:
        pass
    else:
        raise AssertionError("conflicting default bands were accepted")
    det = ImprovedDetectSlowWave('Ngo2015',
                                 frequency=resolve_sw_frequency('Ngo2015'))
    assert det.lowpass['freq'] == 3.5, det.lowpass
    print("[ok] resolver: Ngo2015 (0.5, 3.5), Staresina2015 (0.5, 1.25), "
          "Massimini family (0.1, 4); explicit band honoured; mixed defaults "
          "refused; Ngo2015 detector low-pass 3.5 Hz")

    tmp = tempfile.mkdtemp(prefix='tw_swband_')
    try:
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            dataset, annot = _synthetic_recording(tmp, ('NREM2', 'NREM2'))
            out = os.path.join(tmp, 'wonambi')
            os.makedirs(out, exist_ok=True)
            db = os.path.join(out, 'neural_events.db')
            kw = dict(chan=['Cz'], stage=['NREM2'], json_dir=out, db_path=db,
                      subject='sub-T', cat=(1, 1, 1, 0))
            for meth in ('Ngo2015', 'Massimini2004'):
                ParalSWA(dataset, annot, log_level=logging.CRITICAL
                         ).detect_slow_waves(method=meth, **kw)
        conn = sqlite3.connect(db)
        try:
            ps = dict((r[0], (r[1], r[2])) for r in conn.execute(
                "SELECT method, freq_lower, freq_upper FROM processing_status"))
            runs = dict(conn.execute(
                "SELECT method, params_json FROM detection_runs").fetchall())
        finally:
            conn.close()
        import json as _json
        assert ps['Ngo2015'] == (0.5, 3.5), ps
        assert ps['Massimini2004'] == (0.1, 4.0), ps
        assert _json.loads(runs['Ngo2015'])['frequency'] == [0.5, 3.5], runs
        assert _json.loads(runs['Massimini2004'])['frequency'] == [0.1, 4]
        print(f"[ok] ParalSWA with no frequency: stored bands {ps}")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def test_kcomplex_default_criteria_follow_the_method():
    """``ParalKC`` criteria default to the method's own.

    They defaulted to the AASM numbers for every method, so
    ``method='Massimini2004'`` ran with AASM criteria. The default method
    must resolve to exactly the old values, and provenance must record the
    numbers applied, not ``None``.
    """
    print("\n33. Testing per-method K-complex default criteria:")

    import json as _json
    import logging
    import warnings
    from turtlewave_hdEEG import ParalKC

    res = ParalKC._resolve_criteria(
        ['AASM/Massimini2004', 'Massimini2004'], (0.1, 4.0),
        None, None, None, 'normal', 1.0)
    assert res['AASM/Massimini2004'] == {
        'trough_duration': [0.25, 1.0], 'neg_peak_thresh': -40.0,
        'p2p_thresh': 75.0}, res
    assert res['Massimini2004'] == {
        'trough_duration': [0.3, 1.0], 'neg_peak_thresh': -80.0,
        'p2p_thresh': 140.0}, res
    old = ParalKC._resolve_criteria(['AASM/Massimini2004'], (0.1, 4.0),
                                    (0.25, 1.0), -40.0, 75.0, 'normal', 1.0)
    assert old['AASM/Massimini2004'] == res['AASM/Massimini2004'], old
    print(f"[ok] AASM/Massimini2004 None-defaults == the old explicit "
          f"(0.25, 1.0)/-40/75; Massimini2004 gets {res['Massimini2004']}")

    tmp = tempfile.mkdtemp(prefix='tw_kccrit_')
    try:
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            dataset, annot = _synthetic_recording(tmp, ('NREM2', 'NREM2'))
            out = os.path.join(tmp, 'wonambi')
            os.makedirs(out, exist_ok=True)
            db = os.path.join(out, 'neural_events.db')
            kw = dict(chan=['Cz'], stage=['NREM2'], json_dir=out, db_path=db,
                      subject='sub-T', cat=(1, 1, 1, 0))
            n = {}
            for meth in ('AASM/Massimini2004', 'Massimini2004'):
                n[meth] = len(ParalKC(dataset, annot,
                                      log_level=logging.CRITICAL
                                      ).detect_kcomplexes(method=meth, **kw))
        conn = sqlite3.connect(db)
        try:
            runs = dict(conn.execute(
                "SELECT method, params_json FROM detection_runs "
                "WHERE event_type = 'k_complex'").fetchall())
        finally:
            conn.close()
        for meth, (td, neg, p2p) in {
                'AASM/Massimini2004': ([0.25, 1.0], -40.0, 75.0),
                'Massimini2004': ([0.3, 1.0], -80.0, 140.0)}.items():
            p = _json.loads(runs[meth])
            assert (p['trough_duration'], p['neg_peak_thresh'],
                    p['p2p_thresh']) == (td, neg, p2p), (meth, p)
            assert sorted(p['published_criteria']) == [
                'neg_peak_thresh', 'p2p_thresh', 'trough_duration'], p
        print(f"[ok] params_json records the applied criteria per method "
              f"(no None); events: {n}")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)



def test_detrend_removes_a_linear_ramp():
    """``detrend=True`` removes a linear trend (it was a silent no-op).

    Before 4.7 both processors called ``math(..., operator='detrend')``.
    Wonambi 7.15 takes a NumPy function NAME in ``operator_name``; the string
    in ``operator`` raised inside the callers' ``try``, was logged, and the
    data went to the detector un-detrended. Known answer: a 5 uV/s ramp on a
    10 Hz sine comes out with slope ~0 and the sine intact.
    """
    print("\n31. Testing detrend (known-answer linear ramp):")
    import inspect
    from wonambi.trans import math
    from turtlewave_hdEEG import swprocessor, kcomplexprocessor
    from turtlewave_hdEEG.swprocessor import detrend_segment

    s_freq = 256.0
    t = np.arange(int(20 * s_freq)) / s_freq
    sine = 20.0 * np.sin(2 * np.pi * 10.0 * t)
    data = _make_chantime(sine + 5.0 * t + 100.0, s_freq)

    # The old call really failed (so the old runs were not detrended).
    try:
        math(data, operator='detrend', axis='time')
        raise AssertionError("operator='detrend' unexpectedly worked")
    except AttributeError:
        pass

    out = detrend_segment(data)
    y = np.asarray(out.data[0][0], dtype=float)
    slope_before = np.polyfit(t, data.data[0][0].astype(float), 1)[0]
    slope_after = np.polyfit(t, y, 1)[0]
    assert abs(slope_before - 5.0) < 0.05, slope_before
    assert abs(slope_after) < 1e-3, slope_after
    assert abs(y.mean()) < 1e-3, y.mean()
    assert np.max(np.abs(y - sine)) < 0.5, np.max(np.abs(y - sine))
    # the input is not modified in place
    assert abs(np.polyfit(t, data.data[0][0].astype(float), 1)[0] - 5.0) < 0.05
    for mod in (swprocessor, kcomplexprocessor):
        src = inspect.getsource(mod)
        assert "operator='detrend', axis" not in src, mod.__name__
        assert 'detrend_segment(' in src, mod.__name__
    print(f"[ok] slope {slope_before:.3f} -> {slope_after:.2e} uV/s, sine "
          f"kept; both processors call detrend_segment")


def test_annotation_hash_flags_a_rescored_xml():
    """A re-scored XML is visible in analysed_time, detection_runs, density.

    The key of analysed_time stays (subject, stage, reject_types): density
    sums rows, so keying on the scoring file would double the denominator.
    Instead each row and each run carries scoring_hash: a hash of the
    rater's epochs (start, end, stage, quality) and rejection events, not of
    the file's bytes. Asserted: hashes stored and equal on a normal run; a
    Wonambi save / clear_cycles (new 'modified' stamp, cycle markers gone)
    and a detector event added to the XML change nothing; store_analysed_time
    warns when it replaces a row computed from different staging;
    event_density warns and sets scoring_changed for the runs detected under
    the old scoring; NULL (pre-4.7) hashes are never compared.
    """
    print("\n32. Testing annotation_hash (re-scored XML):")
    import logging
    from turtlewave_hdEEG import ParalEvents, CustomAnnotations, dbwrite
    from turtlewave_hdEEG.density import event_density, DENSITY_COLUMNS

    class _Rec(logging.Handler):
        def __init__(self):
            super().__init__(level=logging.DEBUG)
            self.msgs = []

        def emit(self, record):
            self.msgs.append((record.levelno, record.getMessage()))

    tmp = tempfile.mkdtemp(prefix='tw_annhash_')
    try:
        dataset, annot = _synthetic_recording(tmp, ('NREM2',) * 4)
        xml = annot.xml_file
        db = os.path.join(tmp, 'wonambi', 'neural_events.db')
        os.makedirs(os.path.dirname(db), exist_ok=True)
        ParalEvents(dataset, annot, log_level=logging.CRITICAL).detect_spindles(
            method='Moelle2011', frequency=(11, 16), chan=['Cz'],
            stage=['NREM2'], json_dir=os.path.dirname(db), db_path=db,
            subject='sub-T', cat=(1, 1, 1, 0))
        h1 = dbwrite.scoring_hash(xml)
        assert h1 == dbwrite.scoring_hash(annot), "object and path disagree"
        conn = sqlite3.connect(db)
        at = {r[0] for r in conn.execute(
            "SELECT annotation_hash FROM analysed_time")}
        dr = {r[0] for r in conn.execute(
            "SELECT annotation_hash FROM detection_runs")}
        assert at == dr == {h1}, (at, dr, h1)
        conn.close()
        assert 'scoring_changed' in DENSITY_COLUMNS
        df = event_density(db, event_type='spindle', method='Moelle2011',
                           stage=['NREM2'])
        assert len(df) and not df['scoring_changed'].any(), df
        print(f"[ok] analysed_time and detection_runs carry scoring_hash "
              f"{h1[:10]}; density scoring_changed False")

        # Saves that do not touch staging or rejection events: same hash.
        from wonambi.attr import Annotations as _WA
        with open(xml, 'rb') as f:
            raw1 = f.read()
        w = _WA(xml)
        w.clear_cycles()                       # saves; new 'modified' stamp
        w.add_event_type('spindle')
        w.add_event('spindle', (12.0, 13.0), chan='Cz')   # detector output
        with open(xml, 'rb') as f:
            assert f.read() != raw1, "fixture: the file bytes should change"
        assert dbwrite.scoring_hash(xml) == h1
        ParalEvents(dataset, CustomAnnotations(xml),
                    log_level=logging.CRITICAL).detect_spindles(
            method='Ferrarelli2007', frequency=(11, 16), chan=['Cz'],
            stage=['NREM2'], json_dir=os.path.dirname(db), db_path=db,
            subject='sub-T', cat=(1, 1, 1, 0))
        df = event_density(db, event_type='spindle', stage=['NREM2'])
        assert not df['scoring_changed'].any(), df
        print("[ok] save + clear_cycles + a detector event change the bytes "
              "but not scoring_hash; a second method's run is not flagged")

        # A denominator row for a stage outside the run's scope, carrying
        # another hash, is not compared: NREM2 density stays unflagged.
        conn = sqlite3.connect(db)
        rkey = conn.execute("SELECT reject_types FROM analysed_time "
                            "WHERE stage = 'NREM2'").fetchone()[0]
        dbwrite.record_analysed_time(conn, 'sub-T', 'NREM3', 30.0,
                                     reject_types=rkey.split(',') if rkey
                                     else [], annotation_hash='f' * 40)
        conn.commit()
        assert conn.execute("SELECT COUNT(*) FROM analysed_time WHERE "
                            "stage = 'NREM3' AND reject_types = ?",
                            (rkey,)).fetchone()[0] == 1
        df = event_density(db, event_type='spindle', stage=['NREM2'])
        assert not df['scoring_changed'].any(), df
        conn.execute("DELETE FROM analysed_time WHERE stage = 'NREM3'")
        conn.commit()
        conn.close()
        print("[ok] an out-of-scope stage's denominator with another hash "
              "does not flag the NREM2 density")

        # Same content stored again: no warning.
        log = logging.getLogger('tw_test_annhash')
        log.propagate = False
        rec = _Rec()
        log.addHandler(rec)
        conn = dbwrite.open_write_connection(db)
        dbwrite.store_analysed_time(conn, 'sub-T', annot, dataset, ['NREM2'],
                                    annotation_file=xml, logger=log)
        assert not [m for lv, m in rec.msgs if lv >= logging.WARNING], rec.msgs

        # Re-score: one epoch to NREM3.
        annot = CustomAnnotations(xml)
        annot.set_stage_for_epoch(0.0, 'NREM3', save=True)
        h2 = dbwrite.scoring_hash(annot)
        assert h2 != h1 and h2 == dbwrite.scoring_hash(xml)
        dbwrite.store_analysed_time(conn, 'sub-T', annot, dataset, ['NREM2'],
                                    annotation_file=xml, logger=log)
        warns = [m for lv, m in rec.msgs if lv == logging.WARNING]
        assert len(warns) == 1 and 'changed since earlier runs' in warns[0], \
            rec.msgs
        conn.close()
        print("[ok] store_analysed_time silent on the same content, one "
              "WARNING after a re-score")

        rec.msgs.clear()
        df = event_density(db, event_type='spindle', method='Moelle2011',
                           stage=['NREM2'], logger_=log)
        assert df['scoring_changed'].all(), df
        assert any('scoring changed' in m for lv, m in rec.msgs
                   if lv == logging.WARNING), rec.msgs
        print("[ok] density warns and reports scoring_changed=True for runs "
              "detected under the old scoring")

        # Pre-4.7 rows (NULL hash) are not compared.
        conn = sqlite3.connect(db)
        conn.execute("UPDATE detection_runs SET annotation_hash = NULL")
        conn.commit()
        conn.close()
        rec.msgs.clear()
        df = event_density(db, event_type='spindle', method='Moelle2011',
                           stage=['NREM2'], logger_=log)
        assert not df['scoring_changed'].any()
        assert not any('scoring changed' in m for _, m in rec.msgs)
        log.removeHandler(rec)
        print("[ok] NULL hashes (pre-4.7 runs) are not compared")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


# ---------------------------------------------------------------------------
# DeltaZC delta-wave detector (Method Spec 3.1, acceptance checks 1-24,
# _scratch/research/delta-events/method_spec.md)
# ---------------------------------------------------------------------------

import json
import logging as _dz_logging


class _DzLog(_dz_logging.Handler):
    """Collects (level, message) from a library logger."""

    def __init__(self):
        super().__init__(level=_dz_logging.DEBUG)
        self.msgs = []

    def emit(self, record):
        self.msgs.append((record.levelno, record.getMessage()))


def _dz_attach(logger_name):
    """Attach a fresh collecting handler to a library logger."""
    import logging as _lg
    rec = _DzLog()
    _lg.getLogger(logger_name).addHandler(rec)
    return rec


def _dz_edf(tmp, sigs, s_freq, stages, artefacts=(), name='sub-D',
            physical_max=1000):
    """Write a scored multi-channel EDF and open it (Dataset, Annotations).

    Parameters
    ----------
    tmp : str
        Output directory.
    sigs : dict
        ``{channel: signal}``, all the same length (uV).
    s_freq : float
        Sampling frequency (Hz).
    stages : sequence of str
        Stage of each 30 s epoch; the signal must cover them.
    artefacts : sequence of (float, float), optional
        ``Artefact`` events (s).
    name : str, optional
        File stem.
    physical_max : float, optional
        EDF physical range (uV).

    Returns
    -------
    tuple
        ``(dataset, annotations)``.
    """
    from wonambi import Dataset
    from wonambi.attr import Annotations
    from wonambi.attr.annotations import create_empty_annotations
    from wonambi.ioeeg import write_edf
    from wonambi.utils.simulate import create_data

    chans = list(sigs)
    duration = 30.0 * len(stages)
    data = create_data(datatype='ChanTime', n_trial=1, s_freq=s_freq,
                       chan_name=chans, time=(0, duration))
    n = len(data.axis['time'][0])
    data.data[0] = np.vstack([np.asarray(sigs[c], dtype='f')[:n]
                              for c in chans])
    edf = os.path.join(tmp, name + '.edf')
    write_edf(data, edf, physical_max=physical_max)
    dataset = Dataset(edf)
    xml = os.path.join(tmp, name + '_scoring.xml')
    create_empty_annotations(xml, dataset)
    annot = Annotations(xml)
    annot.add_rater('tester')
    for i, stg in enumerate(stages):
        annot.set_stage_for_epoch(i * 30.0, stg, save=True)
    for a, b in artefacts:
        annot.add_event('Artefact', (float(a), float(b)))
    annot.save()
    return dataset, Annotations(xml)


def _dz_run(dataset, annot, out, method='DeltaZC-P75', db=True, **kw):
    """One ParalSWA run on channel Cz over NREM2+NREM3."""
    import logging as _lg
    from turtlewave_hdEEG import ParalSWA

    os.makedirs(out, exist_ok=True)
    args = dict(method=method, chan=kw.pop('chan', ['Cz']),
                stage=kw.pop('stage', ['NREM2', 'NREM3']), json_dir=out,
                cat=(1, 1, 1, 0))
    if db:
        args.update(db_path=os.path.join(out, 'neural_events.db'),
                    subject='sub-D')
    else:
        args.update(write_db=False)
    args.update(kw)
    return ParalSWA(dataset, annot, log_level=_lg.CRITICAL) \
        .detect_slow_waves(**args)


def _dz_rows(db, method=None, cols='*'):
    conn = sqlite3.connect(db)
    try:
        sql = f"SELECT {cols} FROM events"
        params = []
        if method:
            sql += " WHERE method = ?"
            params = [method]
        return conn.execute(sql + " ORDER BY start_time", params).fetchall()
    finally:
        conn.close()


def _dz_sine(f, amp, fs, dur, phase=0.0):
    t = np.arange(int(round(dur * fs))) / fs
    return amp * np.sin(2 * np.pi * f * t + phase)


def test_deltazc_sines_and_percentile_share():
    """DeltaZC checks 1-3: a 2 Hz sine, a 0.8 Hz sine, and the P75 share."""
    print("\nDeltaZC checks 1-3: sines and the percentile share:")
    from scipy.signal import sosfiltfilt
    from turtlewave_hdEEG.extensions import (ImprovedDetectSlowWave,
                                             detect_deltazc, deltazc_sos)

    for fs in (500.0, 256.0):
        det = ImprovedDetectSlowWave('DeltaZC-F0')
        ev = det(_make_chantime(_dz_sine(2.0, 50.0, fs, 120.0), fs)).events
        inner = [e for e in ev if 10.0 < e['start'] < 110.0]
        assert abs(len(inner) - 200) <= 1, (fs, len(inner))
        dur = np.median([e['dur'] for e in inner])
        ptp = np.median([e['ptp'] for e in inner])
        assert abs(dur - 0.50) <= 0.01, (fs, dur)
        assert abs(ptp - 100.0) <= 10.0, (fs, ptp)
        ev08 = det(_make_chantime(_dz_sine(0.8, 50.0, fs, 120.0), fs)).events
        assert not [e for e in ev08 if 10.0 < e['start'] < 110.0], fs
        print(f"[ok] {fs:g} Hz: 2 Hz sine -> {len(inner)} interior events, "
              f"dur {dur:.3f} s, ptp {ptp:.1f} uV; 0.8 Hz sine -> none")

    rng = np.random.default_rng(3)
    x = sosfiltfilt(deltazc_sos(100.0), rng.standard_normal(60000) * 20)
    ev, info = detect_deltazc(x, 100.0, rule='P', value=75)
    share = len(ev) / info['n_candidates']
    assert abs(share - 0.25) <= 0.005, share
    print(f"[ok] P75 on band-passed noise keeps {share:.4f} of "
          f"{info['n_candidates']} candidates")


def _dz_candidates_reference(y, fs, analysed):
    """Independent R5 candidate list (plain loop), for checks 4 and 22."""
    n_lo = int(np.ceil(0.22 * fs - 1e-9))
    n_hi = int(np.floor(0.8 * fs + 1e-9))
    starts = [i for i in range(1, len(y)) if y[i - 1] >= 0 and y[i] < 0]
    out = []
    for s, e in zip(starts[:-1], starts[1:]):
        if not (n_lo <= e - s <= n_hi) or not analysed[s:e].all():
            continue
        z = next(i for i in range(s, e) if y[i] >= 0)
        tr = s + int(np.argmin(y[s:z]))
        pk = z + int(np.argmax(y[z:e]))
        out.append((s, z, e, tr, pk, y[pk] - y[tr]))
    return out


def test_deltazc_percentile_after_removal():
    """DeltaZC check 4: the P75 threshold is taken over analysed candidates."""
    print("\nDeltaZC check 4: percentile after artefact removal:")
    from scipy.signal import sosfiltfilt
    from wonambi.trans import fetch
    from turtlewave_hdEEG.extensions import deltazc_sos

    fs = 128.0
    tmp = tempfile.mkdtemp(prefix='tw_dz4_')
    try:
        rng = np.random.default_rng(4)
        x = (sosfiltfilt(deltazc_sos(fs), rng.standard_normal(int(120 * fs)))
             * 30.0)
        x[int(50 * fs):int(52 * fs)] += 400.0 * np.sin(
            2 * np.pi * 3 * np.arange(int(2 * fs)) / fs)
        dataset, annot = _dz_edf(tmp, {'Cz': x}, fs, ('NREM2',) * 4,
                                 artefacts=[(49.0, 53.0)])
        out = os.path.join(tmp, 'w')
        _dz_run(dataset, annot, out, stage=['NREM2'])
        db = os.path.join(out, 'neural_events.db')
        conn = sqlite3.connect(db)
        thr = conn.execute("SELECT value FROM detection_thresholds WHERE "
                           "name = 'threshold_uV'").fetchone()[0]
        conn.close()
        segs = fetch(dataset, annot, cat=(1, 1, 1, 0),
                     stage=['NREM2'], reject_epoch=True,
                     reject_artf=['Arousal', 'Artefact', 'Move'])
        segs.read_data(['Cz'], [], grp_name='eeg')
        n = int(dataset.header['n_samples'])
        analysed = np.zeros(n, bool)
        for seg in segs:
            analysed[np.rint(np.hstack(seg['data'].axis['time']) * fs)
                     .astype(int)] = True
        raw = dataset.read_data(chan=['Cz']).data[0][0].astype('f8')
        y = sosfiltfilt(deltazc_sos(fs), raw)
        ref = _dz_candidates_reference(y, fs, analysed)
        expect = float(np.percentile([c[-1] for c in ref], 75))
        assert abs(thr - expect) < 1e-6, (thr, expect)
        rows = _dz_rows(db, cols='start_time, end_time')
        assert rows and not [r for r in rows if r[1] > 49.0 and r[0] < 53.0]
        print(f"[ok] P75 threshold {thr:.3f} uV equals an independent "
              f"percentile over {len(ref)} analysed candidates; no event "
              f"overlaps the artefact")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def _dz_eeglab(tmp, sig, fs, n_epochs, boundary_sample=None, name='rec'):
    """EEGLAB recording (one channel Cz) with an optional boundary event."""
    from wonambi.attr import Annotations
    from wonambi.attr.annotations import create_empty_annotations
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from eeglab_fixture import write_set, event
    from turtlewave_hdEEG.eeglab_io import open_dataset

    path = os.path.join(tmp, name + '.set')
    events = None
    if boundary_sample is not None:
        # EEGLAB puts a boundary half-way between two samples (1-based).
        events = [event(boundary_sample + 0.5, 'boundary')]
    write_set(path, layout='group', v73=False, n_samples=len(sig), srate=fs,
              labels=['Cz'], types=None, n_good=None,
              data=np.asarray(sig, dtype='f4')[None, :], events=events)
    dataset = open_dataset(path)
    xml = os.path.join(tmp, name + '_scoring.xml')
    create_empty_annotations(xml, dataset)
    annot = Annotations(xml)
    annot.add_rater('tester')
    for i in range(n_epochs):
        annot.set_stage_for_epoch(i * 30.0, 'NREM2', save=True)
    return dataset, Annotations(xml)


def test_deltazc_boundary_step():
    """DeltaZC check 5: filtering never crosses an EEGLAB boundary."""
    print("\nDeltaZC check 5: a 1,000 uV step at an EEGLAB boundary:")
    fs = 128.0
    tmp = tempfile.mkdtemp(prefix='tw_dz5_')
    try:
        n = int(120 * fs)
        b = int(60 * fs) + 37            # boundary not on a wave edge
        tb = b / fs
        # A quarter-sample phase keeps the sine's zero crossings off the
        # sample grid, so float32 storage of the 1,000 uV offset cannot move
        # a crossing by one sample.
        base = _dz_sine(2.0, 40.0, fs, 120.0, phase=2 * np.pi * 2.0 * 0.25 / fs)
        step = base.copy()
        step[b:] += 1000.0
        runs = {}
        for label, sig in (('step', step), ('flat', base)):
            d = os.path.join(tmp, label)
            os.makedirs(d)
            dataset, annot = _dz_eeglab(d, sig, fs, 4, boundary_sample=b)
            _dz_run(dataset, annot, os.path.join(d, 'w'), method='DeltaZC-F0',
                    stage=['NREM2'])
            db = os.path.join(d, 'w', 'neural_events.db')
            runs[label] = _dz_rows(
                db, cols='start_time, end_time, det_trough_time, duration, '
                         'det_ptp')
            conn = sqlite3.connect(db)
            pj = json.loads(conn.execute(
                "SELECT params_json FROM detection_runs").fetchone()[0])
            conn.close()
            assert pj['deltazc']['boundaries_source'] in ('header',
                                                          'read_markers'), pj
        ev = runs['step']
        assert not [r for r in ev if r[0] < tb <= r[1]], "an event spans it"
        # More than 2 s from the boundary AND from the recording's own
        # edges, which are part edges too (R2) and carry the filter's start
        # and end transients.
        far2 = [r for r in ev if abs(r[2] - tb) > 2.0
                and 2.0 < r[2] < 118.0]
        assert all(abs(r[3] - 0.5) <= 0.01 for r in far2), far2[:3]
        assert all(abs(r[4] - 80.0) <= 8.0 for r in far2), \
            [r[4] for r in far2 if abs(r[4] - 80) > 8][:5]
        far5 = lambda rows: [tuple(round(v, 6) for v in r) for r in rows
                             if abs(r[2] - tb) > 5.0]
        a, c = far5(runs['step']), far5(runs['flat'])
        assert len(a) == len(c) and all(
            all(abs(p - q) < 1e-3 for p, q in zip(r1[:4], r2[:4]))
            and abs(r1[4] - r2[4]) < 0.05 for r1, r2 in zip(a, c)), \
            (len(a), len(c))
        print(f"[ok] no event spans the boundary; {len(far2)} events beyond "
              f"2 s are 0.50 s / 80 uV; {len(a)} events beyond 5 s match the "
              f"recording without the step")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def test_deltazc_cut_position_is_exact():
    """DeltaZC R2: the split sample is exact for both boundary sources.

    An EEGLAB ``boundary`` at latency L (1-based, half-way between two
    samples) cuts at sample ``ceil(L - 0.5 - 1e-6)``: the first sample after
    the splice. Check 5 cannot see a cut that is a few samples late, so this
    pins the sample itself.
    """
    print("\nDeltaZC R2: the cut sample is exact for both boundary sources:")
    from turtlewave_hdEEG import LargeDataset, ParalSWA
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from eeglab_fixture import write_set, event

    fs = 128.0
    n = int(120 * fs)
    b = int(60 * fs) + 37                        # 7717, off any wave edge
    tmp = tempfile.mkdtemp(prefix='tw_dzcut_')
    try:
        # Wonambi read_markers() path: open_dataset has no header['event'].
        dataset, annot = _dz_eeglab(tmp, np.zeros(n), fs, 4,
                                    boundary_sample=b)
        assert not dataset.header.get('event')
        cuts, src = ParalSWA(dataset, annot,
                             log_level=_dz_logging.CRITICAL
                             )._deltazc_cut_samples()
        assert src == 'read_markers' and cuts == [b], (src, cuts)
        print(f"[ok] read_markers path: cut at sample {cuts[0]} "
              f"(boundary latency {b + 0.5})")

        # header['event'] path: LargeDataset, MATLAB 7.3 and the older
        # layout. The older layout needs two events (see the note below).
        for v73, lats in ((True, [b + 0.5]), (True, [3000.5, b + 0.5]),
                          (False, [3000.5, b + 0.5])):
            path = os.path.join(tmp, f'ld_{v73}_{len(lats)}.set')
            write_set(path, layout='group', v73=v73, n_samples=n, srate=fs,
                      labels=['Cz'], types=None, n_good=None,
                      data=np.zeros((1, n), dtype='f4'),
                      events=[event(x, 'boundary') for x in lats])
            ld = LargeDataset(path)
            assert ld.header.get('event'), 'LargeDataset kept no events'
            cuts, src = ParalSWA(ld, annot, log_level=_dz_logging.CRITICAL
                                 )._deltazc_cut_samples()
            want = [int(np.ceil(x - 0.5 - 1e-6)) for x in lats]
            assert src == 'header' and cuts == want == sorted(want), \
                (v73, lats, src, cuts, want)
            assert cuts[-1] == b, cuts
        print(f"[ok] header path (LargeDataset): cut at sample {b}, the same "
              f"sample as the read_markers path")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def test_largedataset_reads_a_lone_event():
    """An older-format .set with ONE event is read like a list of one.

    ``scipy.io.loadmat(squeeze_me=True)`` returns a lone ``EEG.event`` as a
    bare ``mat_struct``; iterating it raised and ``header['event']`` stayed
    unset, so a single ``boundary`` was neither masked as Artefact nor used
    as a DeltaZC cut. Zero and two events must read as before.
    """
    print("\nLargeDataset: a lone EEGLAB event in an older-format .set:")
    from turtlewave_hdEEG import LargeDataset, ParalSWA, XLAnnotations
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from eeglab_fixture import write_set, event

    fs, n = 128.0, int(120 * 128)
    pad = XLAnnotations.BOUNDARY_PAD_SECONDS
    cases = {
        'one_boundary': [event(7717.5, 'boundary', duration=256)],
        'one_arousal': [event(5000, 'Arousal12', duration=640)],
        'zero': [],
        'two_boundaries': [event(3000.5, 'boundary'),
                           event(7717.5, 'boundary')],
    }
    tmp = tempfile.mkdtemp(prefix='tw_lone_')
    try:
        for name, evs in cases.items():
            path = os.path.join(tmp, name + '.set')
            write_set(path, layout='group', v73=False, n_samples=n, srate=fs,
                      labels=['Cz'], types=None, n_good=None,
                      data=np.zeros((1, n), dtype='f4'), events=evs)
            ld = LargeDataset(path)
            hdr = ld.header.get('event')
            assert hdr is not None, f"{name}: header['event'] not set"
            assert list(hdr['onsets']) == [e['latency'] for e in evs], \
                (name, hdr)
            assert list(hdr['types']) == [e['type'] for e in evs], (name, hdr)

            xl = XLAnnotations(ld, os.path.join(tmp, name + '_scoring.xml'))
            n_written, _ = xl.add_artefacts_from_events()
            art = sorted((e['start'], e['end'])
                         for e in xl.annotations.get_events(name='Artefact'))
            aro = sorted((e['start'], e['end'])
                         for e in xl.annotations.get_events(name='Arousal'))
            b_lat = [e['latency'] for e in evs if e['type'] == 'boundary']
            want_art = [(x / fs - pad, x / fs + pad) for x in b_lat]
            assert len(art) == len(want_art) and all(
                abs(a - c) < 1e-3 and abs(b - d) < 1e-3
                for (a, b), (c, d) in zip(art, want_art)), (name, art)
            if name == 'one_arousal':
                assert len(aro) == 1 and abs(aro[0][0] - 5000 / fs) < 1e-3 \
                    and abs(aro[0][1] - (5000 + 640) / fs) < 1e-3, aro
            else:
                assert not aro, (name, aro)
            assert n_written == len(evs), (name, n_written)

            cuts, src = ParalSWA(ld, xl.annotations,
                                 log_level=_dz_logging.CRITICAL
                                 )._deltazc_cut_samples()
            want_cuts = [int(np.ceil(x - 0.5 - 1e-6)) for x in b_lat]
            if evs:
                assert src == 'header' and cuts == want_cuts, \
                    (name, src, cuts, want_cuts)
            else:
                assert cuts == [], (name, src, cuts)
            print(f"[ok] {name}: {len(hdr['onsets'])} event(s) in the header, "
                  f"Artefact {[(round(a, 3), round(b, 3)) for a, b in art]}, "
                  f"Arousal {len(aro)}, DeltaZC cuts {cuts} ({src})")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def test_deltazc_legacy_slow_wave_output_is_unchanged():
    """DeltaZC check 8, second half: the frozen pre-change snapshot.

    The legacy slow-wave CSV keeps the same columns, and
    ``event_population_summary`` of the pre-change database is the same as
    when it was captured from the base source (``tests/fixtures/
    delta_baseline/README.md``).
    """
    print("\nDeltaZC check 8: legacy CSV columns and population summary:")
    from turtlewave_hdEEG import ParalSWA, dbwrite

    here = os.path.dirname(os.path.abspath(__file__))
    fx = os.path.join(here, 'fixtures', 'delta_baseline')
    snap = json.load(open(os.path.join(fx, 'prechange_snapshot.json')))
    assert snap['sw_csv_columns'] and \
        not snap['sw_csv_columns'][0].startswith('Wonambi'), \
        "the snapshot holds the banner line, not the CSV header"
    tmp = tempfile.mkdtemp(prefix='tw_dz8b_')
    try:
        dataset, annot = _synthetic_recording(
            tmp, ('NREM2', 'NREM2', 'NREM3', 'NREM3', 'NREM2', 'NREM3'),
            s_freq=128.0)
        jdir = os.path.join(tmp, 'json')
        os.makedirs(jdir)
        sw = ParalSWA(dataset, annot, log_level=_dz_logging.CRITICAL)
        sw.detect_slow_waves(method='Staresina2015', chan=['Cz'],
                             stage=['NREM2', 'NREM3'], json_dir=jdir,
                             write_db=False, cat=(1, 1, 1, 0))
        csv = os.path.join(tmp, 'sw.csv')
        sw.export_slow_wave_parameters_to_csv(jdir, csv)
        with open(csv, newline='') as f:
            skip = 1 if f.readline().startswith('Wonambi') else 0
        cols = list(pd.read_csv(csv, skiprows=skip).columns)
        assert cols == snap['sw_csv_columns'], \
            (set(cols) ^ set(snap['sw_csv_columns']))

        db = os.path.join(tmp, 'prechange.db')
        shutil.copy(os.path.join(fx, 'prechange.db'), db)
        conn = dbwrite.open_write_connection(db)
        try:
            dbwrite.ensure_direct_write_schema(conn)
            runs = conn.execute(
                "SELECT run_id, event_type FROM detection_runs "
                "ORDER BY event_type").fetchall()
            got = {et: dbwrite.event_population_summary(
                conn, rid, et).to_dict(orient='list') for rid, et in runs}
        finally:
            conn.close()
        want = snap['event_population_summary']
        assert set(got) == set(want), (set(got), set(want))
        for et in want:
            assert list(got[et]) == list(want[et]), \
                (et, set(got[et]) ^ set(want[et]))
            for col, vals in want[et].items():
                a = np.asarray(got[et][col], dtype=object)
                b_ = np.asarray(vals, dtype=object)
                assert len(a) == len(b_), (et, col)
                for x, y in zip(a, b_):
                    if isinstance(y, str) or isinstance(x, str):
                        assert x == y, (et, col, x, y)
                    else:
                        assert (np.isnan(x) and np.isnan(y)) or \
                            abs(float(x) - float(y)) < 1e-9, (et, col, x, y)
        print(f"[ok] {len(cols)} legacy CSV columns and the population "
              f"summary of {sorted(want)} equal the snapshot taken at "
              f"{snap['base_sha'][:7]}")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def test_deltazc_artefact_edge_is_audited_not_removed():
    """DeltaZC check 6: no guard at rejected time; near_splice audits it."""
    print("\nDeltaZC check 6: artefact edge (R12, no guard):")
    fs = 128.0
    tmp = tempfile.mkdtemp(prefix='tw_dz6_')
    try:
        x = _dz_sine(2.0, 20.0, fs, 120.0)
        i0 = int(60 * fs)
        x[i0:i0 + int(fs)] += 300.0
        rej = (59.5, 61.5)
        dataset, annot = _dz_edf(tmp, {'Cz': x}, fs, ('NREM2',) * 4,
                                 artefacts=[rej])
        out = os.path.join(tmp, 'w')
        _dz_run(dataset, annot, out, method='DeltaZC-F0', stage=['NREM2'])
        db = os.path.join(out, 'neural_events.db')
        rows = _dz_rows(db, cols='det_trough_time, near_splice, so_overlap')
        near = [r for r in rows if (rej[0] - 3.0 <= r[0] < rej[0])
                or (rej[1] < r[0] <= rej[1] + 3.0)]
        assert len(near) >= 8, len(near)
        assert all(r[1] == 1 for r in near), near
        conn = sqlite3.connect(db)
        n_view = conn.execute("SELECT SUM(n_events) FROM v_event_density"
                              ).fetchone()[0]
        n_counted = conn.execute("SELECT COUNT(*) FROM events WHERE "
                                 "so_overlap = 0").fetchone()[0]
        conn.close()
        assert n_view == n_counted, (n_view, n_counted)
        print(f"[ok] {len(near)} events within 3 s of rejected time are kept "
              f"and all carry near_splice = 1; density numerator "
              f"{n_view} = so_overlap = 0 rows")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def _dz_so_and_delta(fs, dur, seed=7):
    """0.6 Hz, 150 uV SO cycles with 2.5 Hz, 40 uV cycles between them."""
    rng = np.random.default_rng(seed)
    out = []
    while sum(len(p) for p in out) < int(dur * fs):
        so_t = np.arange(int(fs / 0.6)) / fs
        so = -75.0 * np.sin(2 * np.pi * 0.6 * so_t)
        # One 2.5 Hz, 40 uV cycle riding on the SO down-state, so some
        # delta troughs lie inside a slow oscillation.
        c = int(fs / 0.6 / 4)
        w = int(fs / 2.5)
        so[c - w // 2:c - w // 2 + w] += -20.0 * np.sin(
            2 * np.pi * 2.5 * np.arange(w) / fs)
        out.append(so)
        k = int(rng.integers(3, 6))
        d_t = np.arange(int(k * fs / 2.5)) / fs
        out.append(-20.0 * np.sin(2 * np.pi * 2.5 * d_t))
    x = np.concatenate(out)[:int(dur * fs)]
    return x + rng.standard_normal(x.size) * 1.0


def test_deltazc_flag_and_density():
    """DeltaZC check 7: so_overlap and every density path."""
    print("\nDeltaZC check 7: slow-oscillation flag and density:")
    import logging as _lg
    from turtlewave_hdEEG import ParalSWA
    from turtlewave_hdEEG.density import event_density

    fs = 128.0
    tmp = tempfile.mkdtemp(prefix='tw_dz7_')
    try:
        x = _dz_so_and_delta(fs, 180.0)
        dataset, annot = _dz_edf(tmp, {'Cz': x}, fs, ('NREM2', 'NREM3') * 3)
        out = os.path.join(tmp, 'w')
        so = _dz_run(dataset, annot, os.path.join(tmp, 'so'),
                     method='Staresina2015')
        _dz_run(dataset, annot, out, method='DeltaZC-F10')
        db = os.path.join(out, 'neural_events.db')
        rows = _dz_rows(db, cols='det_trough_time, so_overlap')
        iv = [(float(e['start']), float(e['end'])) for e in so]
        inside = lambda t: any(a <= t <= b for a, b in iv)
        n_in = sum(1 for t, f in rows if inside(t))
        assert all((f == 1) == inside(t) for t, f in rows), rows[:5]
        assert 0 < n_in < len(rows), (n_in, len(rows))
        n0 = sum(1 for _, f in rows if f == 0)
        conn = sqlite3.connect(db)
        n_view = conn.execute("SELECT SUM(n_events) FROM v_event_density"
                              ).fetchone()[0]
        conn.close()
        df = event_density(db, event_type='slow_wave', method='DeltaZC-F10',
                           stage=['NREM2', 'NREM3'])
        n_py = int(df['n_events'].sum())
        csv_path = os.path.join(tmp, 'density.csv')
        df.to_csv(csv_path, index=False)
        n_csv = int(pd.read_csv(csv_path)['n_events'].sum())
        assert n_view == n_py == n_csv == n0, (n_view, n_py, n_csv, n0)

        # Legacy JSON path and its density export.
        jdir = os.path.join(tmp, 'json')
        _dz_run(dataset, annot, jdir, method='DeltaZC-F10', db=False)
        from turtlewave_hdEEG import CustomAnnotations
        sw = ParalSWA(dataset, CustomAnnotations(annot.xml_file),
                      log_level=_lg.CRITICAL)
        dcsv = os.path.join(tmp, 'sw_density.csv')
        sw.export_slow_wave_density_to_csv(
            jdir, dcsv, stage=['NREM2', 'NREM3'],
            file_pattern='slowwaves_DeltaZC-F10_1.25-4.5Hz_NREM2NREM3',
            reject_types=['Arousal', 'Artefact', 'Move'])
        jfile = os.path.join(
            jdir, 'slowwaves_DeltaZC-F10_1.25-4.5Hz_NREM2NREM3_Cz.json')
        jev = json.load(open(jfile))
        assert all('so_overlap' in e for e in jev)
        n0_json = sum(1 for e in jev if e['so_overlap'] == 0)
        with open(dcsv) as fh:
            txt = fh.read()
        # The legacy export is a sectioned CSV; the channel row of the
        # 'Channel,Count,...' table carries the count.
        cz = [ln.split(',') for ln in txt.splitlines() if ln.startswith('Cz,')]
        assert cz and int(float(cz[0][1])) == n0_json, (cz, n0_json)
        assert n0_json < len(jev)
        print(f"[ok] {n_in} of {len(rows)} delta troughs inside a "
              f"Staresina2015 SO are flagged, the rest are 0; view, "
              f"event_density, density CSV and JSON density export all "
              f"count {n0} unflagged events")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def test_deltazc_existing_methods_unchanged():
    """DeltaZC check 8: the four slow-wave methods match the golden lists."""
    print("\nDeltaZC check 8: existing slow-wave methods are unchanged:")
    here = os.path.dirname(os.path.abspath(__file__))
    sys.path.insert(0, here)
    import capture_delta_baseline as cap

    gold = json.load(open(os.path.join(here, 'fixtures', 'delta_baseline',
                                       'golden_sw_events.json')))
    tmp = tempfile.mkdtemp(prefix='tw_dz8_')
    try:
        import io
        import contextlib
        with contextlib.redirect_stdout(io.StringIO()):
            now = cap.capture_golden(tmp)
        assert set(now) == set(gold['runs']), (set(now), set(gold['runs']))
        # The fixture was captured on one machine; other platforms and
        # SciPy/BLAS builds differ in the last bits of the filtered signal.
        # Event counts must match exactly, times and amplitudes to 1e-6.
        for key, chans in gold['runs'].items():
            for ch, fields in chans.items():
                got = now[key][ch]
                n_g, n_n = len(fields['start']), len(got['start'])
                assert n_g == n_n, (f"{key} {ch}: {n_n} events, fixture "
                                    f"{n_g} ({gold['base_sha'][:7]})")
                dev = {f: max((abs(a - b) for a, b in zip(v, got[f])),
                              default=0.0) for f, v in fields.items()}
                assert all(d <= 1e-6 for d in dev.values()), (
                    f"{key} {ch} differs from {gold['base_sha'][:7]}: "
                    f"max deviation per field {dev}")
        n = sum(len(v['Cz']['start']) for v in gold['runs'].values())
        print(f"[ok] {len(now)} method x polarity runs ({n} events) match "
              f"(same counts, values within 1e-6) the fixture captured at {gold['base_sha'][:7]}")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def test_deltazc_identity_and_resume():
    """DeltaZC check 9: two rules give disjoint rows; re-runs are net zero."""
    print("\nDeltaZC check 9: run identity:")
    tmp = tempfile.mkdtemp(prefix='tw_dz9_')
    try:
        dataset, annot = _synthetic_recording(
            tmp, ('NREM2', 'NREM2', 'NREM3', 'NREM3'))
        out = os.path.join(tmp, 'w')
        _dz_run(dataset, annot, out, method='DeltaZC-P75')
        db = os.path.join(out, 'neural_events.db')
        n_p = len(_dz_rows(db, 'DeltaZC-P75'))
        _dz_run(dataset, annot, out, method='DeltaZC-M3', resume=True)
        n_m = len(_dz_rows(db, 'DeltaZC-M3'))
        assert n_p and n_m, (n_p, n_m)
        conn = sqlite3.connect(db)
        uu = conn.execute("SELECT method, uuid FROM events").fetchall()
        conn.close()
        up = {u for m, u in uu if m == 'DeltaZC-P75'}
        um = {u for m, u in uu if m == 'DeltaZC-M3'}
        assert not up & um and len(uu) == n_p + n_m
        _dz_run(dataset, annot, out, method='DeltaZC-P75')
        assert len(_dz_rows(db)) == n_p + n_m
        print(f"[ok] P75 ({n_p}) and M3 ({n_m}) rows are disjoint, M3 was "
              f"not skipped on resume, and re-running P75 adds nothing")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def test_deltazc_polarity():
    """DeltaZC check 10: polar='opposite' negates exactly once."""
    print("\nDeltaZC check 10: polarity:")
    from turtlewave_hdEEG.extensions import ImprovedDetectSlowWave

    fs = 256.0
    t = np.arange(int(60 * fs)) / fs
    ph = 2 * np.pi * 2.0 * t
    s = np.sin(ph)
    x = -np.abs(s) ** 0.5 * (s < 0) * 60.0 + (s > 0) * s ** 2 * 25.0
    norm = ImprovedDetectSlowWave('DeltaZC-F0')(_make_chantime(x, fs)).events
    opp = ImprovedDetectSlowWave('DeltaZC-F0', polar='opposite')(
        _make_chantime(-x, fs)).events
    wrong = ImprovedDetectSlowWave('DeltaZC-F0')(
        _make_chantime(-x, fs)).events
    key = lambda ev: [(round(e['start'], 6), round(e['ptp'], 4)) for e in ev]
    assert norm and key(norm) == key(opp), (len(norm), len(opp))
    assert key(norm) != key(wrong)
    assert all(e['trough_val'] < 0 for e in norm + opp)
    print(f"[ok] {len(norm)} events: opposite(-x) == normal(x) != normal(-x),"
          f" trough_val < 0 throughout")


def test_deltazc_construction_and_refusals():
    """DeltaZC check 11: construction, normalisation and refusals."""
    print("\nDeltaZC check 11: construction and refusals:")
    from turtlewave_hdEEG.extensions import ImprovedDetectSlowWave

    det = ImprovedDetectSlowWave('DeltaZC-P75')
    assert det.det_filt == {'order': 3, 'freq': (1.25, 4.5)}, det.det_filt
    assert det.duration == (0.22, 0.8)
    assert det.threshold_rule == 'P' and det.threshold_value == 75
    assert det.mad_scale == 1.4826
    assert ImprovedDetectSlowWave('DeltaZC').method == 'DeltaZC-P75'
    ImprovedDetectSlowWave('DeltaZC-M3', frequency=(1.25, 4.5))
    for kw in ({'frequency': (1.0, 4.5)}, {'duration': (0.2, 1.0)},
               {'min_dur': 0.3}, {'max_dur': 1.0},
               {'trough_duration': (0.1, 0.4)}, {'neg_peak_thresh': -40},
               {'p2p_thresh': 75}):
        try:
            ImprovedDetectSlowWave('DeltaZC-P75', **kw)
        except ValueError:
            continue
        raise AssertionError(f"DeltaZC accepted {kw}")
    tmp = tempfile.mkdtemp(prefix='tw_dz11_')
    try:
        dataset, annot = _synthetic_recording(tmp, ('NREM2', 'NREM3'))
        for kw in ({'peak_thresh_sigma': 1.0}, {'ptp_thresh_sigma': 1.0},
                   {'min_dur': 0.3}, {'frequency': (1.0, 4.0)}):
            try:
                _dz_run(dataset, annot, os.path.join(tmp, 'w'), **kw)
            except ValueError:
                continue
            raise AssertionError(f"ParalSWA DeltaZC accepted {kw}")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    print("[ok] DeltaZC-P75 constructs with its fixed band, gate and rule; "
          "'DeltaZC' -> P75; every fixed criterion is refused")


def test_deltazc_reference_equals_staresina():
    """DeltaZC check 12: the internal SO reference is plain Staresina2015."""
    print("\nDeltaZC check 12: slow-oscillation reference equality:")
    import turtlewave_hdEEG.swprocessor as swp

    seen = []
    orig = swp.DetectSlowWave

    class _Spy(orig):
        def __call__(self, data):
            out = orig.__call__(self, data)
            if self.method == 'Staresina2015':
                seen.append((self.lowpass['freq'], self.duration,
                             [(e['start'], e['end']) for e in out.events]))
            return out

    tmp = tempfile.mkdtemp(prefix='tw_dz12_')
    swp.DetectSlowWave = _Spy
    try:
        dataset, annot = _synthetic_recording(
            tmp, ('NREM2', 'NREM2', 'NREM3', 'NREM3'))
        for detrend in (False, True):
            del seen[:]
            _dz_run(dataset, annot, os.path.join(tmp, f'dz{detrend}'),
                    method='DeltaZC-P75', frequency=(1.25, 4.5),
                    detrend=detrend)
            internal = list(seen)
            del seen[:]
            so = _dz_run(dataset, annot, os.path.join(tmp, f'so{detrend}'),
                         method='Staresina2015', detrend=detrend)
            assert len(internal) == 1 and internal[0][0] == 1.25, internal
            assert internal[0][1] == (0.8, 2.0)
            ref = sorted(internal[0][2])
            alone = sorted((float(e['start']), float(e['end'])) for e in so)
            assert [tuple(map(float, r)) for r in ref] == alone, \
                (len(ref), len(alone))
            print(f"[ok] detrend={detrend}: the internal reference has "
                  f"low-pass 1.25 Hz and equals the {len(alone)} events of a "
                  f"standalone Staresina2015 run")
    finally:
        swp.DetectSlowWave = orig
        shutil.rmtree(tmp, ignore_errors=True)


def test_deltazc_missing_reference():
    """DeltaZC check 13: no NULL flag; zero SOs; a failing reference."""
    print("\nDeltaZC check 13: missing slow-oscillation reference:")
    import turtlewave_hdEEG.swprocessor as swp

    fs = 128.0
    tmp = tempfile.mkdtemp(prefix='tw_dz13_')
    try:
        x = _dz_sine(2.5, 30.0, fs, 120.0) + np.random.default_rng(1) \
            .standard_normal(int(120 * fs))
        dataset, annot = _dz_edf(tmp, {'Cz': x}, fs, ('NREM2',) * 4)
        out = os.path.join(tmp, 'w')
        _dz_run(dataset, annot, out, method='DeltaZC-P75', stage=['NREM2'])
        db = os.path.join(out, 'neural_events.db')
        rows = _dz_rows(db, cols='so_overlap')
        assert rows and all(r[0] == 0 for r in rows), set(rows)
        conn = sqlite3.connect(db)
        so_n = conn.execute("SELECT value FROM detection_thresholds WHERE "
                            "name = 'so_reference_n'").fetchone()[0]
        conn.close()
        assert so_n == 0, so_n
        print(f"[ok] no SO on the channel: {len(rows)} events, all "
              f"so_overlap = 0, so_reference_n = 0")

        orig = swp.DetectSlowWave

        class _Broken(orig):
            def __call__(self, data):
                if self.method == 'Staresina2015':
                    raise RuntimeError('injected reference failure')
                return orig.__call__(self, data)

        out2 = os.path.join(tmp, 'w2')
        swp.DetectSlowWave = _Broken
        try:
            _dz_run(dataset, annot, out2, method='DeltaZC-P75',
                    stage=['NREM2'])
        finally:
            swp.DetectSlowWave = orig
        db2 = os.path.join(out2, 'neural_events.db')
        conn = sqlite3.connect(db2)
        ps = conn.execute("SELECT success, error_message FROM "
                          "processing_status").fetchall()
        n_ev = conn.execute("SELECT COUNT(*) FROM events").fetchone()[0]
        conn.close()
        assert n_ev == 0 and ps and ps[0][0] == 0, (n_ev, ps)
        assert 'injected' in (ps[0][1] or '')
        _dz_run(dataset, annot, out2, method='DeltaZC-P75', resume=True,
                stage=['NREM2'])
        rows2 = _dz_rows(db2, cols='so_overlap')
        assert len(rows2) == len(rows)
        conn = sqlite3.connect(db2)
        n_null = conn.execute("SELECT COUNT(*) FROM events WHERE method "
                              "LIKE 'DeltaZC%' AND so_overlap IS NULL"
                              ).fetchone()[0]
        conn.close()
        assert n_null == 0
        print("[ok] a failing reference fails the channel with no events; "
              "resume retries it; no DeltaZC row has a NULL so_overlap")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def test_deltazc_flag_round_trip_and_token_naming():
    """DeltaZC checks 14-15: so_overlap and the token through every file."""
    print("\nDeltaZC checks 14-15: flag round-trip and token naming:")
    import logging as _lg
    from turtlewave_hdEEG import ParalSWA
    from turtlewave_hdEEG.utils import deltazc_token, parse_deltazc_token

    for tok in ('P75', 'F24.5', 'F0', 'F0.5', 'M3', 'M2.5'):
        full = 'DeltaZC-' + tok
        assert deltazc_token(*parse_deltazc_token(full)) == full, full
    for bad in ('DeltaZC-F24.50', 'DeltaZC-P075', 'DeltaZC-F024.5',
                'DeltaZC-M3.0', 'DeltaZC-F1e2', 'DeltaZC-P100',
                'DeltaZC-F24.567'):
        try:
            parse_deltazc_token(bad)
        except ValueError:
            continue
        raise AssertionError(f"accepted {bad}")
    for rule, value in (('F', 24.567), ('F', 0.1 + 0.2), ('P', 75.5),
                        ('M', 0), ('F', -1)):
        try:
            deltazc_token(rule, value)
        except ValueError:
            continue
        raise AssertionError(f"formatted {rule}{value}")
    assert deltazc_token('P', 75.0) == 'DeltaZC-P75'
    assert deltazc_token('F', 40.0) == 'DeltaZC-F40'
    print("[ok] canonical tokens round-trip; every non-canonical spelling "
          "and three-decimal value is refused")

    fs = 128.0
    tmp = tempfile.mkdtemp(prefix='tw_dz14_')
    try:
        x = _dz_so_and_delta(fs, 120.0)
        dataset, annot = _dz_edf(tmp, {'Cz': x}, fs, ('NREM2', 'NREM3') * 2)
        tok = 'DeltaZC-F24.5'
        jdir = os.path.join(tmp, 'json')
        _dz_run(dataset, annot, jdir, method=tok, db=False)
        prefix = f'slowwaves_{tok}_1.25-4.5Hz_NREM2NREM3'
        jfile = os.path.join(jdir, prefix + '_Cz.json')
        assert os.path.exists(jfile), os.listdir(jdir)
        jev = json.load(open(jfile))
        assert jev and {e['so_overlap'] for e in jev} == {0, 1}, \
            {e['so_overlap'] for e in jev}
        sw = ParalSWA(dataset, annot, log_level=_lg.CRITICAL)
        csv = os.path.join(tmp, f'sw_parameters_{tok}_1.25-4.5Hz_'
                                f'NREM2NREM3.csv')
        sw.export_slow_wave_parameters_to_csv(jdir, csv, file_pattern=prefix)
        df = pd.read_csv(csv, skiprows=1)    # line 1 is 'Wonambi v7.15'
        assert 'so_overlap' in df.columns
        db = os.path.join(tmp, 'import.db')
        ParalSWA(dataset, annot, log_level=_lg.CRITICAL) \
            .import_parameters_csv_to_database(csv, db)
        conn = sqlite3.connect(db)
        got = conn.execute("SELECT method, uuid, so_overlap FROM events"
                           ).fetchall()
        conn.close()
        want = {e['uuid']: e['so_overlap'] for e in jev}
        assert {m for m, _, _ in got} == {tok}, {m for m, _, _ in got}
        assert {u: f for _, u, f in got} == want
        print(f"[ok] {tok}: JSON {os.path.basename(jfile)}, file_pattern, "
              f"CSV {os.path.basename(csv)} and events.method all carry the "
              f"token; {len(got)} so_overlap values survive the round trip")

        bad = os.path.join(tmp, f'sw_parameters_{tok}_1.25-4.5Hz_'
                                f'NREM2NREM3_noflag.csv')
        df.drop(columns=['so_overlap']).to_csv(bad, index=False)
        try:
            ParalSWA(dataset, annot, log_level=_lg.CRITICAL) \
                .import_parameters_csv_to_database(
                    bad, os.path.join(tmp, 'refused.db'))
        except ValueError as exc:
            assert 'so_overlap' in str(exc)
        else:
            raise AssertionError("a DeltaZC CSV without so_overlap imported")
        conn = sqlite3.connect(os.path.join(tmp, 'refused.db'))
        try:
            n = conn.execute("SELECT COUNT(*) FROM events").fetchone()[0]
        except sqlite3.OperationalError:
            n = 0
        conn.close()
        assert n == 0
        print("[ok] a DeltaZC CSV without so_overlap is refused before any "
              "insert")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def test_deltazc_one_method_per_run():
    """DeltaZC check 16: DeltaZC must be the only method of its run."""
    print("\nDeltaZC check 16: one method per run:")
    tmp = tempfile.mkdtemp(prefix='tw_dz16_')
    try:
        dataset, annot = _synthetic_recording(tmp, ('NREM2', 'NREM3'))
        for methods in (['Staresina2015', 'DeltaZC-P75'],
                        ['DeltaZC-P75', 'DeltaZC-M3']):
            try:
                _dz_run(dataset, annot, os.path.join(tmp, 'w'),
                        method=methods)
            except ValueError:
                continue
            raise AssertionError(f"accepted {methods}")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    print("[ok] mixed and double-DeltaZC method lists raise")


def test_deltazc_run_scope_refusals_and_provenance():
    """DeltaZC: cat and event_type refusals; the F-rule provenance note."""
    print("\nDeltaZC: run-scope refusals and fixed-rule provenance:")
    tmp = tempfile.mkdtemp(prefix='tw_dzcat_')
    try:
        dataset, annot = _synthetic_recording(
            tmp, ('NREM2', 'NREM2', 'NREM3', 'NREM3'))
        for kw in ({'cat': (1, 0, 1, 0)}, {'cat': (0, 0, 0, 0)},
                   {'cat': (1, 1, 0, 0)}, {'event_type': 'k_complex'},
                   {'event_type': 'delta_wave'}):
            out = os.path.join(tmp, 'refused')
            try:
                _dz_run(dataset, annot, out, method='DeltaZC-F10', **kw)
            except ValueError:
                pass
            else:
                raise AssertionError(f"DeltaZC accepted {kw}")
            db = os.path.join(out, 'neural_events.db')
            assert not os.path.exists(db), kw
            assert not os.listdir(out), (kw, os.listdir(out))
        print("[ok] cat other than (1, 1, 1, 0) and event_type other than "
              "'slow_wave' raise before anything is written")

        prov = {}
        for meth, note in (('DeltaZC-F24.5', 'p95 of the 2026 OSA control '
                            'nights'), ('DeltaZC-F10', None),
                           ('DeltaZC-P75', None)):
            out = os.path.join(tmp, meth)
            _dz_run(dataset, annot, out, method=meth, provenance_note=note)
            conn = sqlite3.connect(os.path.join(out, 'neural_events.db'))
            pj = json.loads(conn.execute(
                "SELECT params_json FROM detection_runs").fetchone()[0])
            conn.close()
            prov[meth] = pj['deltazc']['provenance_note']
        assert prov['DeltaZC-F24.5'] == 'p95 of the 2026 OSA control nights'
        assert prov['DeltaZC-F10'].startswith('none given')
        assert prov['DeltaZC-P75'] is None
        print(f"[ok] params_json records the F-rule provenance note: {prov}")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def test_deltazc_continuous_read_and_denominator():
    """DeltaZC checks 17-18: the continuous read and analysed_time."""
    print("\nDeltaZC checks 17-18: continuous read and denominator:")
    import logging as _lg
    from wonambi.trans import fetch
    from turtlewave_hdEEG import ParalSWA

    fs = 128.0
    tmp = tempfile.mkdtemp(prefix='tw_dz17_')
    try:
        rng = np.random.default_rng(17)
        n = int(120 * fs)
        sigs = {'Cz': rng.standard_normal(n) * 30,
                'M1': rng.standard_normal(n) * 10 + 5,
                'M2': rng.standard_normal(n) * 10 - 5}
        dataset, annot = _dz_edf(tmp, sigs, fs, ('NREM2', 'Wake', 'NREM3',
                                                 'NREM2'),
                                 artefacts=[(70.0, 75.0)])
        sw = ParalSWA(dataset, annot, log_level=_lg.CRITICAL)
        ref = ['M1', 'M2']
        old = ParalSWA.CONTINUOUS_CHUNK_S
        ParalSWA.CONTINUOUS_CHUNK_S = 17.0     # force several chunks
        try:
            x = sw._read_continuous_channel('Cz', ref, 'eeg')
        finally:
            ParalSWA.CONTINUOUS_CHUNK_S = old
        segs = fetch(dataset, annot, cat=(1, 1, 1, 0),
                     stage=['NREM2', 'NREM3'], reject_epoch=True,
                     reject_artf=['Arousal', 'Artefact', 'Move'])
        segs.read_data(['Cz'], ref, grp_name='eeg')
        worst = 0.0
        for seg in segs:
            t = np.hstack(seg['data'].axis['time'])
            v = np.hstack(seg['data'](chan='Cz (eeg)'))
            idx = np.rint(t * fs).astype(int)
            worst = max(worst, float(np.max(np.abs(x[idx] - v))))
        assert worst <= 1e-3, worst
        print(f"[ok] chunked continuous read with ref_chan={ref} equals "
              f"segments.read_data over analysed time (max |diff| "
              f"{worst:.2e} uV)")

        dbs = {}
        for meth in ('DeltaZC-P75', 'Staresina2015'):
            out = os.path.join(tmp, meth)
            _dz_run(dataset, annot, out, method=meth, ref_chan=ref)
            conn = sqlite3.connect(os.path.join(out, 'neural_events.db'))
            dbs[meth] = conn.execute(
                "SELECT subject, stage, reject_types, analysed_seconds, "
                "artefact_seconds_excluded FROM analysed_time ORDER BY "
                "stage").fetchall()
            conn.close()
        assert dbs['DeltaZC-P75'] == dbs['Staresina2015'] and \
            dbs['Staresina2015'], dbs
        print(f"[ok] analysed_time of a DeltaZC run equals Staresina2015's: "
              f"{dbs['Staresina2015']}")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def _dz_span_vs_full(dataset, annot, out, method, **kw):
    """Run one DeltaZC scope with the span read and with the full read."""
    from turtlewave_hdEEG import ParalSWA

    res = {}
    for label, full in (('span', False), ('full', True)):
        ParalSWA._DELTAZC_FULL_READ = full
        try:
            d = os.path.join(out, f'{label}_{method}')
            _dz_run(dataset, annot, d, method=method, **kw)
        finally:
            ParalSWA._DELTAZC_FULL_READ = False
        db = os.path.join(d, 'neural_events.db')
        conn = sqlite3.connect(db)
        rows = conn.execute(
            "SELECT start_time, end_time, det_trough_time, det_peak_time, "
            "det_zero_time, so_overlap, det_trough, det_peak, det_ptp "
            "FROM events ORDER BY start_time").fetchall()
        thr = dict(conn.execute(
            "SELECT channel || '|' || name, value FROM detection_thresholds "
            "WHERE name IN ('threshold_uV', 'n_candidates')").fetchall())
        pj = json.loads(conn.execute(
            "SELECT params_json FROM detection_runs").fetchone()[0])
        conn.close()
        res[label] = (rows, thr, pj)
    return res


def _dz_assert_span_rule(res, what):
    """Same candidates, events and times; amplitudes/thresholds <= 1e-9."""
    (rs, ts, pj), (rf, tf, _) = res['span'], res['full']
    assert rs and len(rs) == len(rf), (what, len(rs), len(rf))
    worst = 0.0
    for a, b in zip(rs, rf):
        assert a[:6] == b[:6], (what, a[:6], b[:6])
        worst = max([worst] + [abs(p - q) for p, q in zip(a[6:], b[6:])])
    assert set(ts) == set(tf), (what, set(ts) ^ set(tf))
    for k in ts:
        if k.endswith('n_candidates'):
            assert ts[k] == tf[k], (what, k, ts[k], tf[k])
        else:
            worst = max(worst, abs(ts[k] - tf[k]))
    assert worst <= 1e-9, (what, worst)
    assert pj['deltazc']['read_margin_s'] == 10.0
    return len(rs), worst


def test_deltazc_span_read_matches_full_read():
    """DeltaZC: the span-only read equals the whole-recording read (R2).

    Acceptance rule (decision 2026-11-19): same candidates and events,
    identical start, end, trough, peak and zero times, amplitudes and
    thresholds within 1e-9 uV.
    """
    print("\nDeltaZC: span-only read against the whole-recording read:")
    fs = 128.0
    tmp = tempfile.mkdtemp(prefix='tw_dzspan_')
    try:
        # Several analysed runs separated by more than 2 x 10 s (Wake and
        # artefact gaps), and a reference montage.
        rng = np.random.default_rng(31)
        n = int(300 * fs)
        x = np.concatenate([_dz_so_and_delta(fs, 300.0)])[:n]
        sigs = {'Cz': x + rng.standard_normal(n) * 3,
                'M1': rng.standard_normal(n) * 8 + 20,
                'M2': rng.standard_normal(n) * 8 - 20}
        rec = os.path.join(tmp, 'edf')
        os.makedirs(rec)
        dataset, annot = _dz_edf(
            rec, sigs, fs, ('NREM2', 'Wake', 'NREM3', 'NREM3', 'Wake',
                            'Wake', 'NREM2', 'NREM2', 'NREM3', 'NREM2'),
            artefacts=[(95.0, 97.0), (200.0, 230.0)])
        for meth in ('DeltaZC-P75', 'DeltaZC-M1.5', 'DeltaZC-F10'):
            res = _dz_span_vs_full(dataset, annot, tmp, meth,
                                   ref_chan=['M1', 'M2'])
            k, worst = _dz_assert_span_rule(res, meth)
            print(f"[ok] {meth}, ref_chan=['M1', 'M2']: {k} events with "
                  f"identical times; largest amplitude/threshold difference "
                  f"{worst:.1e} uV")

        # The EEGLAB boundary fixture of check 5 (1,000 uV splice step).
        b = int(60 * fs) + 37
        sig = _dz_sine(2.0, 40.0, fs, 120.0, phase=2 * np.pi * 2.0 * 0.25 / fs)
        sig = sig + np.random.default_rng(5).standard_normal(sig.size) * 4
        sig[b:] += 1000.0
        eeg = os.path.join(tmp, 'eeg')
        os.makedirs(eeg)
        dataset, annot = _dz_eeglab(eeg, sig, fs, 4, boundary_sample=b)
        # Rejected stretches longer than 2 x 10 s, so the span read really
        # reads less than the recording and one span holds the boundary.
        for a_, b_ in ((15.0, 40.0), (85.0, 110.0)):
            annot.add_event('Artefact', (a_, b_))
        annot.save()
        res = _dz_span_vs_full(dataset, annot, eeg, 'DeltaZC-P75',
                               stage=['NREM2'])
        k, worst = _dz_assert_span_rule(res, 'boundary fixture')
        print(f"[ok] EEGLAB boundary fixture: {k} events with identical "
              f"times; largest difference {worst:.1e} uV")

        # Large artefacts in rejected time just outside the 10 s margin: the
        # difference scales with the artefact, so the bound is relative
        # (about 1e-12 of the largest signal outside the margin), not a fixed
        # 1e-9 uV. Events and times must still be identical.
        from turtlewave_hdEEG.extensions import (
            detect_deltazc, deltazc_read_spans, deltazc_span_parts,
            deltazc_part_bounds, deltazc_sos)
        from scipy.signal import sosfiltfilt
        fs5 = 500.0
        n5 = int(600 * fs5)
        rng5 = np.random.default_rng(0)
        x5 = (sosfiltfilt(deltazc_sos(fs5), rng5.standard_normal(n5)) * 60
              + rng5.standard_normal(n5) * 5)
        burst = 3000.0 * np.sign(np.sin(2 * np.pi * 2 * np.arange(
            int(2 * fs5)) / fs5))
        for t_b in (100.5, 139.5, 310.2, 389.8):
            i_b = int(t_b * fs5)
            x5[i_b:i_b + burst.size] += burst
        an5 = np.zeros(n5, bool)
        for a_, b_ in ((30, 90), (150, 300), (400, 560)):
            an5[int(a_ * fs5):int(b_ * fs5)] = True
        spans5 = deltazc_read_spans(an5, fs5)
        xs5 = np.zeros_like(x5)
        for a_, b_ in spans5:
            xs5[a_:b_] = x5[a_:b_]
        largest = float(np.max(np.abs(x5[~an5])))
        for rule, value in (('P', 75), ('M', 3), ('F', 20)):
            ev_f, in_f = detect_deltazc(
                x5, fs5, analysed=an5, part_bounds=deltazc_part_bounds(n5, fs5),
                rule=rule, value=value)
            ev_s, in_s = detect_deltazc(
                xs5, fs5, analysed=an5,
                part_bounds=deltazc_span_parts(spans5), rule=rule,
                value=value)
            keys = ('start', 'end', 'trough_time', 'peak_time', 'zero_time')
            assert in_f['n_candidates'] == in_s['n_candidates']
            assert ev_f and [tuple(e[k] for k in keys) for e in ev_f] == \
                [tuple(e[k] for k in keys) for e in ev_s], rule
            diff = max([abs(a['ptp'] - b['ptp']) for a, b in zip(ev_f, ev_s)]
                       + [abs(in_f['threshold_uV'] - in_s['threshold_uV'])])
            assert diff <= 1e-11 * largest, (rule, diff, largest)
            print(f"[ok] {largest:.0f} uV artefacts 10.5 s outside the runs, "
                  f"{rule}{value}: {len(ev_f)} events with identical times; "
                  f"largest difference {diff:.1e} uV "
                  f"({diff / largest:.1e} of the artefact)")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def test_deltazc_coupling_and_warning():
    """DeltaZC checks 19-20: PAC phase source and the P-rule warning."""
    print("\nDeltaZC checks 19-20: coupling exclusion and density warning:")
    from turtlewave_hdEEG.pacprocessor import phase_source_method_clause
    from turtlewave_hdEEG.density import event_density
    from turtlewave_hdEEG.utils import DELTAZC_P_RULE_WARNING

    tmp = tempfile.mkdtemp(prefix='tw_dz19_')
    try:
        dataset, annot = _synthetic_recording(
            tmp, ('NREM2', 'NREM2', 'NREM3', 'NREM3'))
        out = os.path.join(tmp, 'w')
        for meth in ('Staresina2015', 'DeltaZC-P75', 'DeltaZC-F24.5',
                     'DeltaZC-M3'):
            _dz_run(dataset, annot, out, method=meth)
        db = os.path.join(out, 'neural_events.db')
        conn = sqlite3.connect(db)
        base = ("SELECT DISTINCT method FROM events WHERE "
                "event_type = 'slow_wave' AND channel = ?")
        sql, params = phase_source_method_clause(None)
        got = {r[0] for r in conn.execute(base + sql, ['Cz'] + params)}
        sql, params = phase_source_method_clause('DeltaZC-P75')
        named = {r[0] for r in conn.execute(base + sql, ['Cz'] + params)}
        conn.close()
        assert got == {'Staresina2015'}, got
        assert named == {'DeltaZC-P75'}, named
        print("[ok] a PAC phase source with no sw_method selects only "
              "Staresina2015; a named DeltaZC token is honoured")

        for meth, want in (('DeltaZC-P75', True), ('DeltaZC-F24.5', False),
                           ('DeltaZC-M3', False)):
            df = event_density(db, event_type='slow_wave', method=meth,
                               stage=['NREM2', 'NREM3'])
            has = ('note' in df.columns
                   and (df['note'] == DELTAZC_P_RULE_WARNING).all())
            assert has == want, (meth, list(df.columns))
            if not want:
                assert 'note' not in df.columns, meth
        df_so = event_density(db, event_type='slow_wave',
                              method='Staresina2015', stage=['NREM2', 'NREM3'])
        from turtlewave_hdEEG.density import DENSITY_COLUMNS
        assert list(df_so.columns) == list(DENSITY_COLUMNS)
        df_all = event_density(db, event_type='slow_wave',
                               stage=['NREM2', 'NREM3'])
        assert set(df_all.loc[df_all['note'] != '', 'method']) == \
            {'DeltaZC-P75'}, df_all[['method', 'note']]
        print("[ok] event_density carries the P-rule note in a 'note' column "
              "for DeltaZC-P75 rows only; other scopes keep their columns")

        # The legacy JSON density export writes it into the file.
        from turtlewave_hdEEG import ParalSWA, CustomAnnotations
        import logging as _lg
        for meth, want in (('DeltaZC-P75', True), ('DeltaZC-F24.5', False)):
            jdir = os.path.join(tmp, 'json_' + meth)
            _dz_run(dataset, annot, jdir, method=meth, db=False)
            dcsv = os.path.join(tmp, f'density_{meth}.csv')
            ParalSWA(dataset, CustomAnnotations(annot.xml_file),
                     log_level=_lg.CRITICAL).export_slow_wave_density_to_csv(
                jdir, dcsv, stage=['NREM2', 'NREM3'],
                file_pattern=f'slowwaves_{meth}_1.25-4.5Hz_NREM2NREM3',
                reject_types=['Arousal', 'Artefact', 'Move'])
            with open(dcsv) as fh:
                rows = [ln.rstrip('\n') for ln in fh]
            has = any(ln.startswith('Note,') and DELTAZC_P_RULE_WARNING in ln
                      for ln in rows)
            assert has == want, (meth, rows[:12])
        print("[ok] the JSON density export file carries a 'Note' row for "
              "DeltaZC-P75 and none for DeltaZC-F24.5")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def test_deltazc_minimum_candidates():
    """DeltaZC check 21: under P, 19 candidates give none and 20 give some."""
    print("\nDeltaZC check 21: minimum candidates:")
    fs = 128.0
    x = _dz_sine(2.0, 40.0, fs, 120.0)
    # Down-going crossings of the 2 Hz sine at 0.25 + 0.5 k s; wave k spans
    # [0.25 + 0.5 k, 0.75 + 0.5 k). Analysed time from mid-wave 9 to
    # mid-wave 28 (or 29) holds exactly waves 10..28 (or 10..29).
    for n_waves in (19, 20):
        tmp = tempfile.mkdtemp(prefix='tw_dz21_')
        try:
            t0 = 0.25 + 0.5 * 10 - 0.25
            t1 = 0.25 + 0.5 * (10 + n_waves) + 0.25
            dataset, annot = _dz_edf(tmp, {'Cz': x}, fs, ('NREM2',) * 4,
                                     artefacts=[(0.0, t0), (t1, 120.0)])
            out = os.path.join(tmp, 'w')
            from turtlewave_hdEEG import ParalSWA
            import logging as _lg
            sw = ParalSWA(dataset, annot, log_level=_lg.WARNING)
            for h in list(sw.logger.handlers):
                sw.logger.removeHandler(h)
            rec = _dz_attach('turtlewave_hdEEG.swprocessor')
            os.makedirs(out)
            db = os.path.join(out, 'neural_events.db')
            try:
                sw.detect_slow_waves(
                    method='DeltaZC-P75', chan=['Cz'], stage=['NREM2'],
                    json_dir=out, db_path=db, subject='sub-D',
                    cat=(1, 1, 1, 0))
            finally:
                sw.logger.removeHandler(rec)
            conn = sqlite3.connect(db)
            n_c = conn.execute("SELECT value FROM detection_thresholds WHERE "
                               "name = 'n_candidates'").fetchone()[0]
            n_ev = conn.execute("SELECT COUNT(*) FROM events").fetchone()[0]
            ok = conn.execute("SELECT success FROM processing_status"
                              ).fetchone()[0]
            conn.close()
            warned = any(lv == _lg.WARNING and 'fewer than 20' in m
                         for lv, m in rec.msgs)
            assert n_c == n_waves, (n_waves, n_c)
            assert ok == 1
            if n_waves == 19:
                assert n_ev == 0 and warned, (n_ev, rec.msgs)
            else:
                assert n_ev > 0 and not warned, (n_ev, rec.msgs)
            print(f"[ok] {n_waves} candidates: {n_ev} events, "
                  f"warning={warned}, channel processed")
        finally:
            shutil.rmtree(tmp, ignore_errors=True)


def test_deltazc_sample_convention():
    """DeltaZC check 22: start, end, dur and the inclusive gate in samples."""
    print("\nDeltaZC check 22: sample convention:")
    from scipy.signal import sosfiltfilt
    from turtlewave_hdEEG.extensions import detect_deltazc, deltazc_sos

    fs = 100.0
    for period, kept in ((22, True), (80, True), (81, False), (21, False)):
        n = period * 80
        # A quarter sample of phase keeps every zero crossing between samples,
        # so the crossing sample cannot flip with rounding.
        x = 50.0 * np.sin(2 * np.pi * (np.arange(n) + 0.25) / period)
        ev, _ = detect_deltazc(x, fs, rule='F', value=0)
        inner = [e for e in ev if 5.0 < e['start'] < n / fs - 5.0]
        assert bool(inner) == kept, (period, len(inner))
        if not kept:
            continue
        y = sosfiltfilt(deltazc_sos(fs), x)
        ref = _dz_candidates_reference(y, fs, np.ones(n, bool))
        by_start = {round(c[0] / fs, 9): c for c in ref}
        for e in inner:
            s, z, e_i, tr, pk, ptp = by_start[round(e['start'], 9)]
            assert y[s - 1] >= 0 > y[s]
            assert abs(e['end'] - (e_i - 1) / fs) < 1e-9
            assert abs(e['dur'] - (e_i - s) / fs) < 1e-12
            assert abs(e['zero_time'] - z / fs) < 1e-9
            assert abs(e['ptp'] - ptp) < 1e-9
        assert all(abs(e['dur'] - period / fs) < 1e-12 for e in inner)
    print("[ok] start = first negative sample, end = time[e - 1], "
          "dur = (e - s)/fs; 0.22 s and 0.80 s kept, 0.81 s and 0.21 s not")


def test_deltazc_migration_of_a_prechange_database():
    """DeltaZC check 23: a pre-change database migrates unchanged."""
    print("\nDeltaZC check 23: migration of the pre-change database:")
    from turtlewave_hdEEG import dbwrite

    here = os.path.dirname(os.path.abspath(__file__))
    fx = os.path.join(here, 'fixtures', 'delta_baseline')
    snap = json.load(open(os.path.join(fx, 'prechange_snapshot.json')))
    tmp = tempfile.mkdtemp(prefix='tw_dz23_')
    try:
        db = os.path.join(tmp, 'prechange.db')
        shutil.copy(os.path.join(fx, 'prechange.db'), db)
        conn = sqlite3.connect(db)
        before = {r[1] for r in conn.execute("PRAGMA table_info(events)")}
        conn.close()
        assert 'so_overlap' not in before
        conn = dbwrite.open_write_connection(db)
        try:
            dbwrite.ensure_direct_write_schema(conn)
            cols = {r[1] for r in conn.execute("PRAGMA table_info(events)")}
            views = {r[0] for r in conn.execute(
                "SELECT name FROM sqlite_master WHERE type = 'view'")}
            dens = pd.read_sql_query(
                "SELECT * FROM v_event_density ORDER BY event_type, method, "
                "stage, channel, reject_types", conn)
            conn.execute("SELECT * FROM v_event_density_reviewed").fetchall()
        finally:
            conn.close()
        assert 'so_overlap' in cols
        assert {'v_event_density', 'v_event_density_reviewed'} <= views
        assert list(dens.columns) == snap['v_event_density_columns']
        got = json.loads(json.dumps(dens.to_dict(orient='list'),
                                    default=str))
        assert got == json.loads(json.dumps(snap['v_event_density'],
                                            default=str)), got
        print(f"[ok] so_overlap added, both views re-created, and "
              f"v_event_density ({len(dens)} rows) identical to the snapshot "
              f"taken at {snap['base_sha'][:7]}")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def test_deltazc_review_population_counts_only_counted_waves():
    """DeltaZC: the review sample draws only waves density counts."""
    print("\nDeltaZC: review population leaves out waves inside an SO:")
    from turtlewave_hdEEG import review_sampling

    fs = 128.0
    tmp = tempfile.mkdtemp(prefix='tw_dzpop_')
    try:
        x = _dz_so_and_delta(fs, 180.0)
        dataset, annot = _dz_edf(tmp, {'Cz': x}, fs, ('NREM2', 'NREM3') * 3)
        out = os.path.join(tmp, 'w')
        for meth in ('Staresina2015', 'DeltaZC-F10'):
            _dz_run(dataset, annot, out, method=meth)
        db = os.path.join(out, 'neural_events.db')
        conn = sqlite3.connect(db)
        flagged = {r[0] for r in conn.execute(
            "SELECT uuid FROM events WHERE so_overlap = 1")}
        so_scope = {'event_type': 'slow_wave', 'method': 'Staresina2015',
                    'freq_lower': 0.5, 'freq_upper': 1.25,
                    'stage': 'NREM2NREM3'}
        dz_scope = {'event_type': 'slow_wave', 'method': 'DeltaZC-F10',
                    'freq_lower': 1.25, 'freq_upper': 4.5,
                    'stage': 'NREM2NREM3'}
        so_before = review_sampling._population(conn, so_scope)
        dz = review_sampling._population(conn, dz_scope)
        n_dz = conn.execute("SELECT COUNT(*) FROM events WHERE method = "
                            "'DeltaZC-F10'").fetchone()[0]
        assert flagged, "fixture has no flagged delta wave"
        drawn = {e['uuid'] for e in dz['events']}
        assert not drawn & flagged, len(drawn & flagged)
        assert dz['out_of_scope'].get('inside_slow_oscillation') == \
            len(flagged), dz['out_of_scope']
        assert dz['n_population'] == n_dz
        assert len(drawn) + sum(dz['out_of_scope'].values()) == n_dz
        sample = review_sampling.select_sample(
            [(e['uuid'], e['region'], e['stage'], e['flagged'])
             for e in dz['events']], seed=1, total=40, n_shared=10,
            flag_available=dz['flag_available'])
        picked = {r['uuid'] if isinstance(r, dict) else r[0] for r in sample}
        assert picked and not picked & flagged

        # Staresina2015 draws exactly as before: identical to a population
        # read from a copy of the database without the so_overlap column.
        cols = [r[1] for r in conn.execute("PRAGMA table_info(events)")
                if r[1] != 'so_overlap']
        conn.close()
        legacy = os.path.join(tmp, 'legacy.db')
        shutil.copy(db, legacy)
        lc = sqlite3.connect(legacy)
        for v in [r[0] for r in lc.execute(
                "SELECT name FROM sqlite_master WHERE type = 'view'")]:
            lc.execute(f"DROP VIEW {v}")
        lc.execute(f"CREATE TABLE ev2 AS SELECT {', '.join(cols)} FROM events")
        lc.execute("DROP TABLE events")
        lc.execute("ALTER TABLE ev2 RENAME TO events")
        lc.commit()
        so_legacy = review_sampling._population(lc, so_scope)
        dz_legacy = review_sampling._population(lc, dz_scope)
        lc.close()
        key = lambda pop: [(e['uuid'], e['flagged'], e['region'], e['stage'])
                           for e in pop['events']]
        assert key(so_before) == key(so_legacy)
        assert so_before['n_population'] == so_legacy['n_population']
        assert so_before['out_of_scope'] == so_legacy['out_of_scope']
        assert 'inside_slow_oscillation' not in so_before['out_of_scope']
        assert len(dz_legacy['events']) == len(drawn) + len(flagged)
        print(f"[ok] DeltaZC scope: {len(drawn)} drawable waves, "
              f"{len(flagged)} inside a slow oscillation left out and "
              f"reported; Staresina2015 population ({len(so_before['events'])}"
              f" events) unchanged; a database without so_overlap still "
              f"draws")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def test_deltazc_review_sampling_flag():
    """DeltaZC check 24: NULL amp_ratio does not flag a DeltaZC event."""
    print("\nDeltaZC check 24: review-sampling flag:")
    from turtlewave_hdEEG import review_sampling

    tmp = tempfile.mkdtemp(prefix='tw_dz24_')
    try:
        dataset, annot = _synthetic_recording(
            tmp, ('NREM2', 'NREM2', 'NREM3', 'NREM3'))
        out = os.path.join(tmp, 'w')
        for meth in ('DeltaZC-P75', 'Staresina2015'):
            _dz_run(dataset, annot, out, method=meth)
        db = os.path.join(out, 'neural_events.db')
        conn = sqlite3.connect(db)
        conn.execute("UPDATE events SET amp_ratio = NULL, near_splice = 0, "
                     "in_band = 1")
        conn.commit()
        res = {}
        for meth, band in (('DeltaZC-P75', (1.25, 4.5)),
                           ('Staresina2015', (0.5, 1.25))):
            sc = {'event_type': 'slow_wave', 'method': meth,
                  'freq_lower': band[0], 'freq_upper': band[1],
                  'stage': 'NREM2NREM3'}
            pop = review_sampling._population(conn, sc)
            res[meth] = [e['flagged'] for e in pop['events']]
        conn.close()
        assert res['DeltaZC-P75'] and not any(res['DeltaZC-P75']), res
        assert res['Staresina2015'] and all(res['Staresina2015'])
        print(f"[ok] {len(res['DeltaZC-P75'])} DeltaZC events with NULL "
              f"amp_ratio, near_splice 0, in_band 1 are not flagged; the "
              f"same values still flag Staresina2015 events")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)



if __name__ == "__main__":
    print("TESTING TURTLEWAVE-HDEEG PACKAGE UPDATES")
    print("=======================================")

    # Run all tests
    test_utils_functions()
    test_custom_annotations()
    test_paralevents_class()
    test_largedataset_class()
    test_xlannotations_class()
    test_improved_detect_spindle()
    test_slow_wave_polarity()
    test_ngo2015_adaptive_thresholds_are_attributes()
    test_massimini_criteria_are_the_published_ones()
    test_trough_duration_criterion_gates_the_negative_half_wave()
    test_permissive_search_recovers_paper_valid_waves()
    test_permissive_search_recall_against_injected_ground_truth()
    test_trough_depth_criterion_gates_the_negative_peak()
    test_slow_wave_ptp_is_microvolts_not_samples()
    test_det_trough_is_negative_for_every_method()
    test_staresina_and_ngo_are_untouched()
    test_kcomplex_trough_duration_bounds_the_half_wave()
    test_fast_time_slice_boundary_is_half_open()
    test_package_structure()
    test_density_with_bare_subject_id()
    test_density_identity_axis()
    test_density_multi_method_run()
    test_cycle_subject_spelling_delete()
    test_pac_twin_delete_is_scoped()
    test_pac_mi_raw_is_the_unnormalised_modulation_index()
    test_pac_is_reproducible_with_a_padded_block()
    test_stage_token_vocabulary()
    test_detectors_write_joint_stage_token()
    test_mixed_stage_format_database_reads_back()
    test_density_pools_joint_stage_token()
    test_stage_format_guard_blocks_duplicate_set()
    test_detection_populates_cycles_without_touching_xml()
    test_tag_method_outside_methods_is_an_error()
    test_migration_collapses_stage_and_stamps_marker()
    test_migrated_rows_are_replaced_not_duplicated()
    test_rerun_under_a_different_stage_set_is_refused()
    test_density_warns_about_tokens_it_excludes()
    test_migration_keeps_per_channel_stage_sets_apart()
    test_migration_unblocks_null_stage_rows()
    test_migration_runs_backfills_even_when_partly_blocked()
    test_migration_reports_backfill_outcome_not_intention()
    test_store_analysed_time_strict_raises()
    test_migration_refuses_an_explicit_backfill_without_annot()
    test_migration_sees_a_scope_with_a_null_method()
    test_migration_sees_a_collision_with_an_already_target_row()
    test_migration_refuses_a_stage_token_outside_the_vocabulary()
    test_guard_refuses_an_empty_method_list()
    test_lacourse_config_matches_the_published_a7()
    test_lacourse_state_survives_repeat_calls()
    test_lacourse_duration_bound_drives_yield()
    test_reject_types_is_first_class()
    test_old_default_database_after_4_8()
    test_pre_4_4_database_unqualified_read()
    test_unqualified_read_never_guesses()
    test_reject_set_switch_by_replace()
    test_pac_rows_record_their_reject_set()
    test_scoring_changed_warning_caps_channels()
    test_density_warns_on_events_from_another_reject_set()
    test_comodulogram_runs_and_has_amp_by_phase_shape()
    test_pac_event_band_filter_is_exact()
    test_sw_default_band_follows_the_method()
    test_kcomplex_default_criteria_follow_the_method()
    test_detrend_removes_a_linear_ramp()
    test_annotation_hash_flags_a_rescored_xml()
    # DeltaZC delta-wave detector, Method Spec 3.1 acceptance checks 1-24.
    test_deltazc_sines_and_percentile_share()
    test_deltazc_percentile_after_removal()
    test_deltazc_boundary_step()
    test_deltazc_cut_position_is_exact()
    test_largedataset_reads_a_lone_event()
    test_deltazc_artefact_edge_is_audited_not_removed()
    test_deltazc_flag_and_density()
    test_deltazc_existing_methods_unchanged()
    test_deltazc_legacy_slow_wave_output_is_unchanged()
    test_deltazc_identity_and_resume()
    test_deltazc_polarity()
    test_deltazc_construction_and_refusals()
    test_deltazc_reference_equals_staresina()
    test_deltazc_missing_reference()
    test_deltazc_flag_round_trip_and_token_naming()
    test_deltazc_one_method_per_run()
    test_deltazc_run_scope_refusals_and_provenance()
    test_deltazc_continuous_read_and_denominator()
    test_deltazc_span_read_matches_full_read()
    test_deltazc_coupling_and_warning()
    test_deltazc_minimum_candidates()
    test_deltazc_sample_convention()
    test_deltazc_migration_of_a_prechange_database()
    test_deltazc_review_sampling_flag()
    test_deltazc_review_population_counts_only_counted_waves()
    test_arousal_threshold_warning()

    print("\nAll tests completed!")

    # Tests above that wrap their body in try/except print "[FAIL]" instead of
    # raising, so a failure there would otherwise be invisible to the process
    # exit code. Everything else uses bare asserts, which already abort the
    # script with a non-zero exit code on failure.
    if _FAILURES:
        print(f"\n{_FAILURES} test(s) reported [FAIL]. See output above.")
        sys.exit(1)
    else:
        print("\nNo [FAIL]s reported.")