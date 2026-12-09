import os
import json
import uuid
import bisect
import logging

from wonambi.trans import fetch
from wonambi.attr import Annotations

from turtlewave_hdEEG.extensions import ImprovedDetectKComplex
from turtlewave_hdEEG.swprocessor import ParalSWA, detrend_segment
from turtlewave_hdEEG import dbwrite
from turtlewave_hdEEG import event_metrics
from turtlewave_hdEEG.extensions import detection_threshold_values
from turtlewave_hdEEG.utils import (derive_subject, resolve_reject_types,
                                    resolve_cat,
                                    warn_interpolated_channels,
                                    warn_arousals_in_whole_signal_threshold)
from turtlewave_hdEEG.eventprocessor import (_build_epoch_lookup,
                                             assert_scoring_covers_stages)


class ParalKC:
    """
    K-complex detection across many channels.

    Mirrors the ParalSWA pattern: detection writes each channel's events
    straight into ``neural_events.db`` (the store of record). The legacy
    ``write_db=False`` path still writes one JSON per channel into
    ``json_dir``, and its CSV / SQLite export reuses the slow-wave helpers on
    ParalSWA (KC parameters are structurally identical to SW parameters, so
    duplicating the export code would just be drift bait).

    Detected events are stored under the ``'k_complex'`` event type (in
    Wonambi XML annotations and the SQLite events table) and JSON files use
    the ``kcomplex_`` prefix to keep them distinct from slow waves on disk.
    """

    EVENT_TYPE = 'k_complex'
    FILE_PREFIX = 'kcomplex'
    SUPPORTED_METHODS = ImprovedDetectKComplex.SUPPORTED_METHODS

    def __init__(self, dataset, annotations=None, log_level=logging.INFO,
                 log_file=None):
        self.dataset = dataset
        self.annotations = annotations
        self.logger = self._setup_logger(log_level, log_file)
        self._sw_proxy = ParalSWA(dataset=dataset, annotations=annotations,
                                  log_level=log_level, log_file=log_file)

    def _setup_logger(self, log_level, log_file=None):
        logger = logging.getLogger('turtlewave_hdEEG.kcomplexprocessor')
        logger.setLevel(log_level)
        formatter = logging.Formatter(
            '%(asctime)s - %(name)s - %(levelname)s - %(message)s')
        if not logger.handlers:
            console = logging.StreamHandler()
            console.setFormatter(formatter)
            logger.addHandler(console)
            if log_file:
                fh = logging.FileHandler(log_file)
                fh.setFormatter(formatter)
                logger.addHandler(fh)
        return logger

    @staticmethod
    def _resolve_criteria(methods, frequency, trough_duration,
                          neg_peak_thresh, p2p_thresh, polar, min_isolation):
        """Criteria each method's detector actually applies.

        Built through the real constructor, so a ``None`` argument resolves
        exactly as detection resolves it (``ImprovedDetectSlowWave`` applies
        the method's published values, then any explicit override).

        Parameters
        ----------
        methods : list of str
            K-complex methods of the run.
        frequency, trough_duration, neg_peak_thresh, p2p_thresh, polar, min_isolation
            As passed to :meth:`detect_kcomplexes`.

        Returns
        -------
        dict
            ``{method: {'trough_duration': [lo, hi], 'neg_peak_thresh':
            float (negative, uV), 'p2p_thresh': float (uV)}}``.
        """
        out = {}
        for meth in methods:
            det = ImprovedDetectKComplex(
                method=meth, frequency=frequency,
                trough_duration=trough_duration,
                neg_peak_thresh=neg_peak_thresh, p2p_thresh=p2p_thresh,
                polar=polar, min_isolation=min_isolation)
            out[meth] = {
                'trough_duration': [float(v) for v in det.trough_duration],
                'neg_peak_thresh': float(det.max_trough_amp),
                'p2p_thresh': float(det.min_ptp),
            }
        return out

    def detect_kcomplexes(self, method='AASM/Massimini2004', chan=None,
                          ref_chan=None, grp_name='eeg',
                          frequency=(0.1, 4.0),
                          trough_duration=None,
                          neg_peak_thresh=None, p2p_thresh=None,
                          min_isolation=1.0,
                          detrend=False, polar='normal',
                          reject_artifacts=None, reject_arousals=None,
                          reject_types=None,
                          stage=None, cat=(1, 1, 1, 0),
                          save_to_annotations=False, json_dir=None,
                          *, write_db=None, db_path=None, subject=None,
                          resume=False,
                          run_params=None, replace_channels=None, n_fft_sec=4,
                          compute_figures=True):
        """
        Detect K-complexes in the dataset.

        Parameters
        ----------
        method : str or list
            One of 'AASM/Massimini2004' (default) or 'Massimini2004'.
            Other Wonambi SW methods are not exposed here because they
            target slow oscillations rather than KCs.
        chan : list or str
            Channels to analyze.
        frequency : tuple
            Bandpass for KC detection. AASM KC default is (0.1, 4.0) Hz —
            wider than the SO band so the full KC waveform is captured.
        trough_duration : tuple or None
            Min/max duration of the NEGATIVE HALF-WAVE (s). It bounds the
            half-wave, not the whole K-complex -- a KC with a 0.5 s negative
            half-wave typically runs ~1 s in total. ``None`` (default) uses
            the method's published window: (0.25, 1.0) s for
            AASM/Massimini2004, (0.3, 1.0) s for Massimini2004.
        neg_peak_thresh : float or None
            Depth the trough must reach in µV; the sign is ignored. ``None``
            (default) uses the method's published value: -40 µV for
            AASM/Massimini2004 (Wonambi's own configuration), -80 µV for
            Massimini2004.
        p2p_thresh : float or None
            Minimum peak-to-peak amplitude in µV. ``None`` (default) uses the
            method's published value: 75 µV for AASM/Massimini2004 (the AASM
            slow-wave-activity figure), 140 µV for Massimini2004.

            Before 4.6.3 these three defaulted to the AASM numbers
            ((0.25, 1.0), -40, 75) for EVERY method, so
            ``method='Massimini2004'`` silently ran with AASM criteria. The
            default method's criteria are unchanged; a Massimini2004 run with
            no explicit criteria now uses Massimini's own and detects fewer,
            larger events. ``detection_runs.params_json`` records the values
            actually applied, never ``None``; see Notes.
        min_isolation : float
            Minimum gap in seconds between successive KC trough times. KCs
            closer than this are dropped — this is what distinguishes a KC
            from one cycle of an N3 slow-oscillation train. Set to 0 to
            disable.
        polar : str
            'normal' or 'opposite' — flips the segment polarity before
            detection (kept for parity with ParalSWA, not for the
            reverse-morphology KC literature).
        stage : list or str
            Sleep stages to analyze. KCs are typically scored in N2;
            override to include other stages if needed.
        reject_types : str or iterable of str or None, optional
            Annotation event types whose time is excluded from detection AND
            from the density denominator. ``None`` (default) uses
            :data:`turtlewave_hdEEG.utils.DEFAULT_REJECT_TYPES` --
            ``('Artefact',)`` from 4.8 (4.4 to 4.7:
            ``('Artefact', 'Arousal', 'Move')``). ``'Arousal'`` and ``'Move'``
            are opt-in.

            ``'Resp'`` is a legitimate opt-in here and nowhere else by default:
            respiratory events evoke K-complexes at termination, so a study of
            *spontaneous* KC density in sleep-disordered breathing has a real
            reason to mask them. Note that an evoked KC is a genuine cortical
            response, not an artefact, so masking it is a scientific choice to
            state in the methods, not a clean-up step.
        cat, reject_artifacts, reject_arousals, save_to_annotations, json_dir
            Same semantics as ParalSWA.detect_slow_waves; the two booleans are
            deprecated shims for ``reject_types``.
        write_db : bool or None, keyword-only, default None
            Database write mode.

            * ``None`` (default) -- AUTO: write K-complexes straight into the
              database under the ``'k_complex'`` event type, resolving its
              path with :func:`turtlewave_hdEEG.dbwrite.resolve_db_target`.
              No per-channel JSON is written.
            * ``True`` -- the same, and equally an error if no database can be
              resolved.
            * ``False`` -- legacy JSON-only path, unchanged.

            A failure to resolve or open the database **raises**; it is never
            downgraded to a silent no-op.
        db_path : str or None, keyword-only
            Target SQLite database (or directory -> ``neural_events.db``).
            ``None`` resolves the target from ``json_dir``.
        subject : str or None, keyword-only
            Subject identifier keying the ``analysed_time`` density
            denominator. ``None`` derives one with
            :func:`turtlewave_hdEEG.utils.derive_subject`. Any value is
            normalised to the canonical ``sub-`` form.
        resume : bool, keyword-only, default False
            When True (and ``write_db``), channels already recorded as
            ``success = 1`` for the same scope are skipped.
        run_params : dict or None, keyword-only
            Extra parameters merged into ``detection_runs.params_json``.
        replace_channels : iterable of str or None, keyword-only
            Scoped channel re-detection (P3). Channels in this set have their
            existing rows for this exact scope (event_type, method, band)
            DELETE-then-INSERT replaced in one transaction; channels not in the
            set keep the append/upsert path and are never touched. Only
            meaningful with ``write_db=True``. ``None`` (default) disables it.
            A channel that already holds events of this scope (and reject
            set) detected under a different scoring (staging or rejection
            events changed since; ``detection_runs.annotation_hash``) must be
            in this set, or the run raises
            :class:`~turtlewave_hdEEG.dbwrite.ScoringChangedError` before
            writing anything. Review decisions on replaced channels carry
            over (:func:`~turtlewave_hdEEG.dbwrite.carry_over_reviews`); the
            run's totals are in ``self.last_review_carryover``.
        n_fft_sec : int, keyword-only, default 4
            FFT window (seconds) for the batched spectral re-measurement.
        compute_figures : bool, keyword-only, default True
            Compute the per-event review figures
            (:mod:`turtlewave_hdEEG.event_metrics`) on the detector's own
            segment and store them in the additive ``events`` figure columns.
            Database path only. False writes NULL figures and detects exactly
            the same events.

        Returns
        -------
        list
            List of detected K-complex event dicts across all channels.

        Raises
        ------
        ValueError
            If a database write is in effect and no database file can be
            resolved (see
            :func:`turtlewave_hdEEG.dbwrite.resolve_db_target`).

        Notes
        -----
        The run also stores its density denominator -- the artefact-free
        in-stage seconds it actually analysed -- in ``analysed_time``, so
        :func:`turtlewave_hdEEG.density.event_density` can derive K-complex
        density from the database without re-reading any file.

        Provenance of the criteria: ``params_json`` stores the
        ``trough_duration`` / ``neg_peak_thresh`` / ``p2p_thresh`` the
        detector actually applied (read back from a constructed
        :class:`~turtlewave_hdEEG.extensions.ImprovedDetectKComplex`), plus
        ``resolved_criteria`` (the same, per method) and
        ``published_criteria`` (the names left at ``None``, i.e. taken from
        the method). With several methods whose criteria differ, the flat
        keys hold ``None`` and only ``resolved_criteria`` is per method.
        """
        # Wonambi fetch() raises on cat=None; validate up front (default
        # (1, 1, 1, 0), as the GUI and the batch drivers pass).
        cat = resolve_cat(cat)
        if ref_chan is None:
            ref_chan = []

        if isinstance(method, list):
            for m in method:
                if m not in self.SUPPORTED_METHODS:
                    raise ValueError(
                        f"Unsupported KC method '{m}'. "
                        f"Use one of: {self.SUPPORTED_METHODS}")
            methods = list(method)
        else:
            if method not in self.SUPPORTED_METHODS:
                raise ValueError(
                    f"Unsupported KC method '{method}'. "
                    f"Use one of: {self.SUPPORTED_METHODS}")
            methods = [method]

        if isinstance(chan, str):
            chan = [chan]
        # Channels whose signal the cleaning pipeline reconstructed from
        # neighbours: flagged once per run and recorded in provenance, never
        # dropped.
        interp_selected = warn_interpolated_channels(
            self.dataset, chan, self.logger)
        if isinstance(stage, str):
            stage = [stage]

        # write_db=None means AUTO: the database is the store of record.
        # write_db=False is the legacy escape hatch and is the ONLY mode that
        # still writes per-channel JSON.
        auto_db = write_db is None
        write_db = True if auto_db else bool(write_db)
        write_json = (not write_db) and bool(json_dir)

        # json_dir still holds the optional annotation XML and locates the
        # database, so it is created either way.
        if json_dir:
            os.makedirs(json_dir, exist_ok=True)

        if self.dataset is None:
            self.logger.error("No dataset provided for K-complex detection")
            return []

        if self.annotations is None and save_to_annotations:
            self.logger.warning(
                "save_to_annotations requested but no annotations object — "
                "K-complexes will not be saved to annotations.")
            save_to_annotations = False

        # One resolution for the whole run: the same tuple is handed to
        # fetch(), recorded in detection_runs and used to key the analysed_time
        # denominator, so numerator and denominator cannot describe different
        # time.
        # Whether the caller named no set at all, so the guard can say the
        # 4.8 default change is why a re-run now differs from a 4.4-4.7 run.
        reject_types_defaulted = (reject_types is None
                                  and reject_artifacts is None
                                  and reject_arousals is None)
        reject_types = list(resolve_reject_types(
            reject_types, reject_artifacts, reject_arousals,
            logger_=self.logger))
        self.logger.info(
            "Excluding %s time from detection and from the density "
            "denominator.", ", ".join(reject_types) or "no event types")
        # Once per call: arousals left in move a whole-signal threshold.
        warn_arousals_in_whole_signal_threshold(
            methods, reject_types, self.annotations, stage, 'K-complexes',
            logger_=self.logger)

        # Two forms of the method, deliberately kept apart:
        #   method_db  - canonical, UNESCAPED ('AASM/Massimini2004'), for
        #                every database write and query, matching the
        #                CSV-import path and the citation table.
        #   method_str - filesystem-safe ('AASM_Massimini2004'), ONLY for
        #                filenames and path components.
        method_db = "_".join(methods)
        method_str = method_db.replace('/', '_')
        # Single source of truth for the band token so the JSON filenames
        # written here and any file_pattern a caller rebuilds later cannot
        # drift (see dbwrite.fmt_freq_token).
        freq_str = dbwrite.fmt_freq_token(frequency[0], frequency[1])
        # ONE canonical token for the run's stage set, used for events.stage,
        # the event_uuid5 stage argument, processing_status, the JSON dict and
        # the filename -- so all three detectors agree on what a stage means.
        stages_str = dbwrite.join_stage_token(stage) if stage else "all"

        self.logger.info(
            f"Detecting K-complexes (method={method_db}, "
            f"freq={freq_str}, stages={stages_str}, "
            f"min_isolation={min_isolation}s)")

        new_annotations = None
        annotation_file_path = None
        if save_to_annotations:
            chan_str = ("_".join(chan) if chan and len(chan) <= 3
                        else f"{chan[0]}_plus_{len(chan) - 1}_chans")
            annotation_filename = (
                f"{self.FILE_PREFIX}_{method_str}_{chan_str}_{freq_str}.xml")
            annotation_file_path = (os.path.join(json_dir, annotation_filename)
                                    if json_dir else annotation_filename)
            try:
                import shutil
                if (hasattr(self.annotations, 'xml_file')
                        and os.path.exists(self.annotations.xml_file)):
                    shutil.copy(self.annotations.xml_file,
                                annotation_file_path)
                    new_annotations = Annotations(annotation_file_path)
                    try:
                        existing = new_annotations.get_events(self.EVENT_TYPE)
                        if existing:
                            self.logger.info(
                                f"Removing {len(existing)} existing "
                                f"{self.EVENT_TYPE} events")
                            new_annotations.remove_event_type(self.EVENT_TYPE)
                    except Exception as e:
                        self.logger.debug(
                            f"No existing {self.EVENT_TYPE} events to "
                            f"remove: {e}")
                else:
                    with open(annotation_file_path, 'w', encoding='utf-8') as f:
                        f.write('<?xml version="1.0" ?>\n'
                                '<annotations><dataset><filename>')
                        if hasattr(self.dataset, 'filename'):
                            f.write(str(self.dataset.filename))
                        f.write('</filename></dataset>'
                                '<rater><name>Wonambi</name></rater>'
                                '</annotations>')
                    new_annotations = Annotations(annotation_file_path)
                self.logger.info(
                    f"Will save K-complexes to: {annotation_file_path}")
            except Exception as e:
                self.logger.error(f"Could not prepare annotation file: {e}")
                save_to_annotations = False
                new_annotations = None

        # Epoch -> stage lookup so each KC is attributed to the single scored
        # epoch it falls in (matches the SW convention).
        _det_epochs = _build_epoch_lookup(
            self.annotations, self.logger, required=write_db)
        _det_epoch_starts = [e[0] for e in _det_epochs]
        _n_null_stage = 0
        _n_out_of_scope = 0

        def _stage_at(t):
            """Return the scored stage of the epoch containing time t, or None."""
            if t is None or not _det_epochs:
                return None
            idx = bisect.bisect_right(_det_epoch_starts, t) - 1
            if 0 <= idx < len(_det_epochs) and _det_epochs[idx][0] <= t < _det_epochs[idx][1]:
                return _det_epochs[idx][2]
            return None

        # A requested stage with no scored epoch would otherwise be invisible:
        # the joint token labels every row with the requested set whether or
        # not the recording contains it. Fatal on the database path.
        assert_scoring_covers_stages(
            _det_epochs, stage, self.logger, required=write_db,
            event_label='K-complex')
        _requested_stages = set(str(s) for s in stage) if stage else set()

        # (Built BEFORE the database connection is opened: on the database
        # path an unusable scoring aborts the run, and doing it first means
        # that abort cannot leave a connection open.)

        # ------------------------------------------------------------------
        # Direct-to-DB write path setup (opt-in; JSON behaviour unchanged).
        # ------------------------------------------------------------------
        stages_key = stages_str
        db_conn = None
        run_id = None
        db_skip = set()
        rec_start = None
        s_freq = None
        # Review decisions moved by this run's replace_channels path
        # (dbwrite.carry_over_reviews), summed over the replaced channels;
        # read by the GUI after the run.
        self.last_review_carryover = {'carried': 0, 'unmatched': 0,
                                      'near_miss': 0,
                                      'failed_channels': []}
        if write_db:
            # Resolve first: an unresolvable target raises here, BEFORE any
            # channel is detected, instead of silently downgrading to a run
            # whose results go nowhere.
            db_path = dbwrite.resolve_db_target(
                db_path=db_path, output_dir=json_dir, logger=self.logger,
                recording=self.dataset)
            # Deliberately NOT wrapped in try/except: a database that cannot be
            # opened or migrated must abort the run, not turn it into a no-op.
            self.initialize_sqlite_database(db_path)
            db_conn = dbwrite.open_write_connection(db_path)
            try:
                dbwrite.ensure_direct_write_schema(db_conn, self.logger)
                try:
                    s_freq = self.dataset.header['s_freq']
                except Exception:
                    s_freq = None
                try:
                    rec_start = self.dataset.header.get('start_time')
                except Exception:
                    rec_start = None
                run_id = str(uuid.uuid4())
                # Record the criteria the detector APPLIES, not the
                # arguments: since 4.6.3 they default to None ("the
                # method's own"), and a None in provenance would make the
                # run's thresholds unreadable from the database.
                resolved = self._resolve_criteria(
                    methods, frequency, trough_duration, neg_peak_thresh,
                    p2p_thresh, polar, min_isolation)

                def _flat(key):
                    vals = [resolved[m][key] for m in methods]
                    return vals[0] if all(v == vals[0] for v in vals) else None

                params_dict = {
                    'frequency': list(frequency),
                    'trough_duration': _flat('trough_duration'),
                    'neg_peak_thresh': _flat('neg_peak_thresh'),
                    'p2p_thresh': _flat('p2p_thresh'),
                    'resolved_criteria': resolved,
                    'published_criteria': [
                        name for name, val in (
                            ('trough_duration', trough_duration),
                            ('neg_peak_thresh', neg_peak_thresh),
                            ('p2p_thresh', p2p_thresh)) if val is None],
                    'min_isolation': min_isolation,
                    'detrend': detrend, 'polar': polar,
                    'method': method_db,
                    'ref_chan': ref_chan, 'cat': cat,
                    'reject_types': list(reject_types),
                    'reject_artifacts': 'Artefact' in reject_types,
                    'reject_arousals': 'Arousal' in reject_types,
                    'n_fft_sec': n_fft_sec,
                    'interpolated_channels': list(interp_selected),
                    'event_figures': (event_metrics.figure_config('k_complex')
                                      if compute_figures else None),
                }
                if run_params:
                    params_dict.update(run_params)
                # Resolve the subject BEFORE the first write, and refuse if this
                # database already belongs to a different recording: events has no
                # subject column, so a second subject's rows would overwrite the
                # first's under the same uuid5 keys.
                annot_file = getattr(self.annotations, 'xml_file', None)
                db_subject = derive_subject(
                    annotation_path=annot_file,
                    root_dir=dbwrite.recording_root_from_db(db_path),
                    explicit=subject)
                dbwrite.assert_single_subject(
                    db_conn, db_subject, db_path=db_path, logger=self.logger)
                # One database per recording: refuse a recording of another
                # length or sampling rate, then stamp the identity on a new
                # database. After the subject guard, so a refused run never
                # stamps a database that belongs to someone else.
                dbwrite.enforce_recording_identity(
                    db_conn, self.dataset, db_path=db_path, logger=self.logger)

                # Refuse any write that would append a duplicate set rather
                # than replace: the stage is part of both the uuid5 and the
                # event_chan_time UNIQUE key, so rows stored under a DIFFERENT
                # stage token (a pre-4.3 per-epoch stage, or an earlier run
                # over a different stage set) would survive alongside this
                # run's. stages_str is what makes the second case visible.
                dbwrite.assert_stage_format_compatible(
                    db_conn, self.EVENT_TYPE, methods, frequency[0],
                    frequency[1], stage_token=stages_str, channels=chan,
                    replace_channels=replace_channels, db_path=db_path,
                    logger=self.logger, reject_types=list(reject_types),
                    reject_types_defaulted=reject_types_defaulted)

                # Refuse channels whose events of this scope were detected
                # under another scoring (staging or rejection events changed):
                # an ordinary re-run would keep the old events beside the new
                # ones. Before the first write, so a refusal writes nothing.
                dbwrite.assert_scoring_unchanged(
                    db_conn, self.EVENT_TYPE, methods, frequency[0], frequency[1],
                    stage_token=stages_str, channels=chan,
                    annotations=self.annotations, annotation_file=annot_file,
                    replace_channels=replace_channels,
                    reject_types=list(reject_types), db_path=db_path,
                    logger=self.logger)

                dbwrite.record_run(
                    db_conn, run_id, self.EVENT_TYPE, method_db,
                    dbwrite.method_citation(method_db),
                    json.dumps(params_dict, default=str),
                    ref_chan, polar, stage, reject_types=list(reject_types),
                    subject=db_subject,
                    interpolated_channels=interp_selected,
                    annotation_file=annot_file,
                    annotations=self.annotations)

                # Density denominator: the artefact-free in-stage time this run
                # actually analysed, so density can be derived from the database
                # alone (turtlewave_hdEEG.density.event_density).
                dbwrite.store_analysed_time(
                    db_conn, db_subject, self.annotations, self.dataset, stage,
                    reject_types=list(reject_types),
                    annotation_file=annot_file, logger=self.logger)

                # Sleep cycles + stage durations, on this run's connection and
                # WITHOUT touching the annotation XML. A no-op when they are
                # already stored. events.cycle is tagged after the channel
                # loop, scoped to this run.
                dbwrite.ensure_cycles_populated(
                    db_conn, self.annotations, db_subject, db_path=db_path,
                    logger=self.logger, stages=stage,
                    reject_types=list(reject_types))

                if resume:
                    db_skip = dbwrite.resume_skip_channels(
                        db_conn, self.EVENT_TYPE, method_db,
                        frequency[0], frequency[1], stages_key)
                    if db_skip:
                        self.logger.info(
                            f"Resume: skipping {len(db_skip)} already-completed "
                            f"channels for this scope")
            except Exception:
                # Never leave the connection held on an aborted setup, and
                # never let a failing close() replace the real exception --
                # close() itself raises 'disk I/O error' on the mapped network
                # drives 4.0.2 was cut for, which would swallow the setup
                # failure and never reach the raise below.
                try:
                    db_conn.close()
                except Exception:
                    pass
                db_conn = None
                raise

        all_kcs = []

        # Scoped channel re-detection (P3): channels whose existing rows are
        # DELETE-then-INSERT replaced for this scope; all others stay on P2's
        # append/upsert path untouched.
        replace_set = {str(c) for c in replace_channels} if replace_channels else set()

        for ch in chan:
            if write_db and resume and ch in db_skip:
                self.logger.info(f"Resume: channel {ch} already complete for this scope; skipping")
                continue
            try:
                self.logger.info(f"Reading data for channel {ch}")
                segments = fetch(self.dataset, self.annotations, cat=cat,
                                 stage=stage, cycle=None,
                                 reject_epoch=True, reject_artf=reject_types)
                segments.read_data(ch, ref_chan, grp_name=grp_name)

                channel_kcs = []
                channel_json_kcs = []
                channel_db_events = []
                channel_param_segments = []
                # Run-wide criteria (incl. min_isolation) per method, written
                # in the same transaction as this channel's events.
                channel_thresholds = []

                for meth in methods:
                    self.logger.info(f"Applying method: {meth}")
                    for i, seg in enumerate(segments):
                        processed_seg = seg.copy()
                        # Do NOT invert here. `polar` is passed to
                        # DetectKComplex below, which forwards it as Wonambi's
                        # own `opts.invert`; the underlying Massimini method
                        # then negates its local copy of the signal exactly
                        # once (wonambi/detect/slowwave.py:192). Any inversion
                        # added here would cancel that and make
                        # polar='opposite' identical to polar='normal'. Note
                        # `seg.copy()` above is a shallow dict copy, so
                        # processed_seg['data'] is still the caller's ChanTime
                        # until detrend replaces it — an in-place negation here
                        # would also leak across methods.
                        # Locked down by test_slow_wave_polarity in
                        # tests/test_turtlewave.py.
                        if detrend:
                            try:
                                processed_seg['data'] = detrend_segment(
                                    processed_seg['data'])
                            except Exception as e:
                                self.logger.error(
                                    f"Error detrending segment {i + 1}: {e}")

                        # `trough_duration` is the NEGATIVE HALF-WAVE window,
                        # not the whole-wave duration. It used to be forwarded
                        # as Wonambi's `duration`, which bounds the whole wave
                        # while the real half-wave limit stayed hardcoded --
                        # so the AASM window (0.25, 1.0) rejected every
                        # K-complex whose full waveform ran past 1 s, which is
                        # most of them.
                        detector = ImprovedDetectKComplex(
                            method=meth,
                            frequency=frequency,
                            trough_duration=trough_duration,
                            neg_peak_thresh=neg_peak_thresh,
                            p2p_thresh=p2p_thresh,
                            polar=polar,
                            min_isolation=min_isolation,
                        )

                        kcs = detector(processed_seg['data'])

                        # This segment's criteria and whole-wave bound, for
                        # the figures pass (thresh_ratio, near_bound).
                        seg_thresholds = None
                        if write_db and compute_figures:
                            seg_thresholds = detection_threshold_values(
                                detector, kcs)[0]
                        seg_bounds = getattr(detector, 'duration', None)

                        if write_db:
                            spec = dbwrite.detection_threshold_spec(
                                detector, kcs, ch, segment_idx=i,
                                data=processed_seg['data'])
                            if spec is not None:
                                channel_thresholds.append(spec)

                        if kcs and save_to_annotations and new_annotations is not None:
                            kcs.to_annot(new_annotations, self.EVENT_TYPE)

                        for kc in kcs:
                            kc['uuid'] = str(uuid.uuid4())
                            kc['chan'] = ch
                            channel_kcs.append(kc)

                            if write_db:
                                kc_start = float(kc.get('start', 0))
                                kc_end = float(kc.get('end', 0))
                                kc_dur = float(kc.get('dur', kc_end - kc_start))
                                # events.stage is the RUN's stage token. The
                                # epoch stage is kept beside it in the additive
                                # epoch_stage column and used as the assertion
                                # below.
                                epoch_stage = _stage_at(kc_start)
                                if epoch_stage is None:
                                    # No scored epoch contains this event.
                                    # Counted and reported after the loop.
                                    _n_null_stage += 1
                                elif (_requested_stages
                                        and epoch_stage not in _requested_stages):
                                    _n_out_of_scope += 1
                                morph = dbwrite.event_det_morphology(kc)
                                ev = {
                                    'uuid': dbwrite.event_uuid5(
                                        self.EVENT_TYPE, ch, kc_start, meth,
                                        frequency[0], frequency[1], stages_str),
                                    'start_time': kc_start, 'end_time': kc_end,
                                    'duration': kc_dur, 'stage': stages_str,
                                    'epoch_stage': epoch_stage,
                                    'method': meth,
                                    # Private keys for the figures pass;
                                    # write_channel_events ignores them.
                                    '_seg_idx': i,
                                    '_thresholds': seg_thresholds,
                                    '_duration_bounds': seg_bounds,
                                }
                                ev.update(morph)
                                channel_db_events.append(ev)
                                channel_param_segments.append(
                                    dbwrite.make_param_segment(
                                        processed_seg['data'], kc_start, kc_end,
                                        self.EVENT_TYPE, stages_str, ch))

                            # Legacy write_db=False path only
                            if write_json:
                                channel_json_kcs.append({
                                    'uuid': kc['uuid'],
                                    'chan': ch,
                                    'start_time': float(kc.get('start', 0)),
                                    'end_time': float(kc.get('end', 0)),
                                    'trough_time': float(kc.get('trough_time', 0)),
                                    'peak_time': float(kc.get('peak_time', 0)),
                                    'duration': float(kc.get('dur', 0)),
                                    'trough_val': float(kc.get('trough_val', 0)),
                                    'peak_val': float(kc.get('peak_val', 0)),
                                    'ptp': float(kc.get('ptp', 0)),
                                    'method': meth,
                                    'min_isolation': min_isolation,
                                    # The run's canonical stage token, the same
                                    # string the database stores, so the JSON
                                    # and the database cannot disagree about
                                    # what an event's stage means. Was the raw
                                    # requested LIST.
                                    'stage': stages_str,
                                    'epoch_stage': _stage_at(
                                        float(kc.get('start', 0))),
                                    'freq_range': frequency,
                                })

                all_kcs.extend(channel_kcs)
                self.logger.info(
                    f"Found {len(channel_kcs)} K-complexes in channel {ch}")

                # Direct-DB write: one batched re-measurement + one transaction
                # per channel, BEFORE the JSON write.
                if write_db and db_conn is not None:
                    # Per-event review figures, now that every method's
                    # events on this channel are known.
                    if compute_figures:
                        event_metrics.apply_channel_figures(
                            segments, channel_db_events, frequency,
                            self.EVENT_TYPE, _det_epochs, stage,
                            log=self.logger, channel=ch)
                    batched = dbwrite.compute_batched_params(
                        channel_param_segments, frequency, s_freq,
                        n_fft_sec, self.logger)
                    dbwrite.write_channel_events(
                        db_conn, run_id, self.EVENT_TYPE, ch, method_db,
                        frequency[0], frequency[1], stages_key,
                        channel_db_events, batched, rec_start,
                        n_fft_sec, self.logger,
                        replace=(ch in replace_set), replace_methods=methods,
                        thresholds=channel_thresholds,
                        review_counts=self.last_review_carryover)
                    self.logger.info(
                        f"Wrote {len(channel_db_events)} K-complex rows for "
                        f"channel {ch} to the database")

                if write_json:
                    ch_json = os.path.join(
                        json_dir,
                        f"{self.FILE_PREFIX}_{method_str}_{freq_str}_"
                        f"{stages_str}_{ch}.json")
                    # Empty JSON marks a channel that ran and found nothing
                    if not channel_json_kcs:
                        with open(ch_json, 'w', encoding='utf-8') as f:
                            json.dump([], f)
                    else:
                        with open(ch_json, 'w', encoding='utf-8') as f:
                            json.dump(channel_json_kcs, f, indent=2)
                        self.logger.info(
                            f"Saved K-complex data for channel {ch} to "
                            f"{ch_json}")
            except Exception as e:
                # A real read/detection failure is logged as an error with a
                # traceback so it is not mistaken for a channel that legitimately
                # had no K-complexes.
                self.logger.error(
                    f"Failed to process channel {ch}: {e}", exc_info=True)
                # In the direct-DB path, record the failure in processing_status
                # (success=0) instead of an error sentinel JSON, so a resume
                # re-runs only this channel.
                if write_db and db_conn is not None:
                    dbwrite.record_channel_failure(
                        db_conn, self.EVENT_TYPE, ch, method_db,
                        frequency[0], frequency[1], stages_key, e)
                # Legacy path only: write an error sentinel (not an empty list) so
                # downstream import can tell a failed channel apart from one that
                # legitimately had no K-complexes.
                elif write_json:
                    try:
                        ch_json = os.path.join(
                            json_dir,
                            f"{self.FILE_PREFIX}_{method_str}_{freq_str}_"
                            f"{stages_str}_{ch}.json")
                        with open(ch_json, 'w', encoding='utf-8') as f:
                            json.dump({"error": str(e), "channel": ch}, f)
                    except Exception as je:
                        self.logger.error(
                            f"Could not write sentinel JSON for {ch}: {je}")

        if write_db and _n_null_stage:
            self.logger.error(
                "%d of %d detected K-complex(es) fall outside every scored "
                "epoch (events.epoch_stage is NULL). They still carry this "
                "run's stage token '%s' and so still count towards its "
                "density, but no scored epoch vouches for them. Check that the "
                "scoring covers the whole recording.",
                _n_null_stage, len(all_kcs), stages_str)
        if write_db and _n_out_of_scope:
            # The retained assertion: detection ran on segments fetched for the
            # requested stages, so an event whose own epoch stage is outside
            # that set means the stage token on its row is not the whole truth.
            self.logger.warning(
                "%d of %d detected K-complex(es) fall in a scored epoch "
                "OUTSIDE the requested stage set %s (see events.epoch_stage). "
                "They are labelled with this run's stage token '%s' like every "
                "other row. A handful at segment boundaries is expected; a "
                "large share means the fetch and the scoring disagree.",
                _n_out_of_scope, len(all_kcs), sorted(_requested_stages),
                stages_str)

        if write_db and db_conn is not None:
            # events.cycle for THIS run's rows only, from the stored cycles.
            dbwrite.tag_run_cycles(db_conn, db_subject, run_id=run_id,
                                   logger=self.logger)
            try:
                db_conn.close()
            except Exception:
                pass

        if save_to_annotations and new_annotations is not None and all_kcs:
            try:
                new_annotations.save(annotation_file_path)
                self.logger.info(
                    f"Saved {len(all_kcs)} K-complexes to "
                    f"{annotation_file_path}")
            except Exception as e:
                self.logger.error(f"Error saving annotation file: {e}")

        self.logger.info(
            f"Total K-complexes detected across all channels: {len(all_kcs)}")
        return all_kcs

    # --- Export delegation -------------------------------------------------
    # KC params and SW params are structurally identical (neg-peak amp,
    # pos-peak amp, PTP, duration), so the SW exporters are reused as-is.
    # Pass file_pattern with the KC prefix so only KC JSONs are picked up.

    def export_kc_parameters_to_csv(self, json_input, csv_file,
                                    export_params='all', frequency=None,
                                    ref_chan=None, grp_name='eeg',
                                    n_fft_sec=4, file_pattern=None,
                                    skip_empty_files=True, strict=True):
        """Export K-complex parameters to CSV.

        Parameters
        ----------
        json_input : str
            Directory holding the per-channel K-complex JSON files.
        csv_file : str
            Output CSV path.
        export_params : dict or str
            Parameters to export; ``'all'`` exports everything available.
        frequency : tuple or None
            Band used for the power calculations.
        ref_chan : list or None
            Reference channel(s) used when re-measuring parameters.
        grp_name : str
            Channel group name.
        n_fft_sec : int
            FFT window length in seconds.
        file_pattern : str or None
            Filename prefix selecting the JSON files to aggregate.
        skip_empty_files : bool
            Whether to list the channels whose JSON held no events in the log
            at INFO (``False``) or only at DEBUG (``True``, the default).
        strict : bool
            If True (default), raise ``FileNotFoundError`` when
            ``file_pattern`` matches no JSON file rather than returning
            quietly. See
            :meth:`ParalSWA.export_slow_wave_parameters_to_csv`.

        Returns
        -------
        dict or None
            Dictionary of calculated parameters, or None when there was
            nothing to export. A run that detected no K-complexes writes a
            header-only CSV and returns None; only an unmatched
            ``file_pattern`` raises.
        """
        # Pass event_type=EVENT_TYPE so the SW exporter writes 'k_complex'
        # into the CSV's "Event type" column instead of the default
        # 'slow_wave'. Without this, the importer (and downstream review GUI
        # filters) would mislabel KCs as slow waves.
        return self._sw_proxy.export_slow_wave_parameters_to_csv(
            json_input=json_input, csv_file=csv_file,
            export_params=export_params, frequency=frequency,
            ref_chan=ref_chan, grp_name=grp_name, n_fft_sec=n_fft_sec,
            file_pattern=file_pattern, skip_empty_files=skip_empty_files,
            event_type=self.EVENT_TYPE, strict=strict)

    def export_kc_density_to_csv(self, json_input, csv_file, stage=None,
                                 file_pattern=None, reject_artifacts=None,
                                 reject_arousals=None, reject_types=None):
        """Export K-complex statistics to CSV with whole-night and per-stage densities.

        .. deprecated:: 4.2.0
            Use ``turtlewave_hdEEG.density.event_density(db_path,
            event_type='k_complex', ...)`` instead, which derives density from
            ``neural_events.db`` and its stored ``analysed_time`` denominator.
            This method reads the per-channel JSON that detection stopped
            writing in 4.2 (it still works against a legacy directory produced
            with ``write_db=False``). Scheduled for removal in 5.0. The
            deprecation notice is emitted by the delegated slow-wave exporter.

        Delegates to :meth:`ParalSWA.export_slow_wave_density_to_csv`, since
        K-complex and slow-wave density are computed identically; pass
        ``file_pattern`` with the K-complex prefix so only K-complex JSONs are
        aggregated.

        The stage-specific density denominator is the artefact-free in-stage
        time actually fed to the detector (per channel), computed with
        :func:`turtlewave_hdEEG.utils.compute_analysed_seconds`, not the sum of
        all scored epochs of the stage. Detection rejects artefact/arousal
        epochs, so using all scored epochs as the denominator systematically
        under-estimates density in proportion to each recording's artefact
        load.

        Parameters
        ----------
        json_input : str or list
            Path to JSON file, directory of JSON files, or list of JSON files
        csv_file : str
            Path to output CSV file
        stage : str or list
            Sleep stage(s) to include
        file_pattern : str or None
            Pattern to filter JSON files
        reject_types : str or iterable of str or None, optional
            Event types whose time is subtracted from the density denominator.
            Must match the detection run's set. ``None`` (the default) assumes
            :data:`turtlewave_hdEEG.utils.DEFAULT_REJECT_TYPES` and logs a
            warning saying so.
        reject_artifacts, reject_arousals : bool or None, optional
            Deprecated shims for ``reject_types``. Default ``None``.

        Returns
        -------
        dict or None
            Per-stage, per-channel statistics keyed by stage, or None when
            ``file_pattern`` matched no JSON file (a placeholder CSV is written
            in that case).
        """
        return self._sw_proxy.export_slow_wave_density_to_csv(
            json_input=json_input, csv_file=csv_file, stage=stage,
            file_pattern=file_pattern, reject_artifacts=reject_artifacts,
            reject_arousals=reject_arousals, reject_types=reject_types)

    def initialize_sqlite_database(self, db_path='neural_events.db'):
        """Create the ``neural_events.db`` schema if it is not already there.

        Delegates to :meth:`ParalSWA.initialize_sqlite_database`; the schema is
        shared by every event type, so K-complexes need no table of their own.

        Parameters
        ----------
        db_path : str, optional
            Path to the SQLite database. Default ``'neural_events.db'``.

        Returns
        -------
        str
            The path to the initialised database.
        """
        return self._sw_proxy.initialize_sqlite_database(db_path)

    def import_parameters_csv_to_database(self, csv_file, db_path,
                                          append=True, method=None,
                                          force=False):
        """Import a K-complex parameters CSV into ``neural_events.db``.

        Parameters
        ----------
        csv_file : str
            Path to the parameters CSV produced by
            :meth:`export_kc_parameters_to_csv`.
        db_path : str
            Path to the SQLite database.
        append : bool
            If True, add without replacing existing entries.
        method : str or None
            The *original* method string, e.g. ``'AASM/Massimini2004'``. Pass
            it explicitly: the importer's filename parser breaks on the
            escaped form ``AASM_Massimini2004`` and would store just
            ``'AASM'``.
        force : bool
            Overwrite rows that carry a ``run_id`` from the direct-to-database
            path, losing their provenance link. Default False refuses.

        Returns
        -------
        dict
            Import statistics, including ``"ok": True`` on success. A run that
            detected no K-complexes yields a header-only CSV and imports as a
            clean no-op: ``{"ok": True, "no_events": True, "added": 0, ...}``.
            See :meth:`ParalSWA.import_parameters_csv_to_database`.
        """
        # Pass event_type='k_complex' so the row lands under the right type
        # in the events table.
        return self._sw_proxy.import_parameters_csv_to_database(
            csv_file=csv_file, db_path=db_path, append=append,
            event_type=self.EVENT_TYPE, method=method, force=force)

    def save_detection_summary(self, output_dir, method, parameters,
                               results_summary):
        return self._sw_proxy.save_detection_summary(
            output_dir=output_dir, method=method, parameters=parameters,
            results_summary=results_summary)
