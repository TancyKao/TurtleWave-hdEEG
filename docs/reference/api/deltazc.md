# DeltaZC (Delta-Wave Events) Reference

`DeltaZC` detects delta-wave events, zero-crossing waves of 0.22 to 0.8 s in a 1.25 to 4.5 Hz band-pass. It is a slow-wave detection method: you select it through `ParalSWA.detect_slow_waves` or `ImprovedDetectSlowWave`, and its events are stored with event type `slow_wave`. This page lists what is fixed, how the method name carries the amplitude rule, what is stored, and the public functions. For what the method means and where it should not be used, read
[About delta wave events](../../explanation/delta-wave-events.md). For the steps, read
[How to detect and review delta waves](../../how-to/detect-delta-waves.md).

!!! warning "DeltaZC is an adaptation, not a published method"
    No expert-labelled delta benchmark exists for it. The evidence so far is one night. See
    [About delta wave events](../../explanation/delta-wave-events.md#limits-stated-plainly).

## Fixed settings

Only the amplitude rule is chosen. Everything else is fixed, and an attempt to change it raises `ValueError`.

| Setting | Value | Constant |
|---------|-------|----------|
| Band | 1.25 to 4.5 Hz, stored as the band token `1.25-4.5Hz` | `DELTAZC_BAND` |
| Filter | 3rd-order Butterworth band-pass (a 6th-order filter), applied forward and backward with `scipy.signal.sosfiltfilt`, at the recording's sampling rate | `DELTAZC_FILTER_ORDER`, `DELTAZC_FILTER_DESCRIPTION` |
| Whole-wave duration | 0.22 to 0.8 s, both ends inclusive | `DELTAZC_DURATION` |
| Minimum candidates under P and M | 20 waves per channel | `DELTAZC_MIN_CANDIDATES` |
| Scale of the median absolute deviation | 1.4826 | `MAD_SCALE` |
| Read margin around each analysed stretch | 10 s | `DELTAZC_READ_MARGIN_S` |

The signal is the channel as stored, with the run's `ref_chan` applied and the run's `polar` (`'opposite'` negates the signal once before filtering). Each channel is read continuously and filtered in parts. A part ends at every EEGLAB `boundary` event, at every time-axis gap and at the ends of the recording, and filtering never crosses a part edge. A part too short for the filter gives no events.

A candidate wave runs from the first negative sample after a non-negative one (`s`), through the first non-negative sample after that (`z`), to the next `s` (`e`). Its duration is `(e - s) / s_freq`. `start` is the time of sample `s`, `zero_time` the time of sample `z`, `end` the time of sample `e - 1`. The trough is the minimum between `s` and `z`, the peak the maximum between `z` and `e`, and `ptp` is peak minus trough in µV. A candidate is kept only if every one of its samples is analysed time: the run's stages are searched and the run's rejected annotation types are left out.

## The method token

The stored method name carries the amplitude rule. Build it with `deltazc_token`, never by hand.

| Rule | Token | Value | Threshold on `ptp` |
|------|-------|-------|--------------------|
| Percentile (default) | `DeltaZC-P<q>` | integer q from 1 to 99 | `numpy.percentile(ptp, q)` over the channel's candidates |
| Fixed amplitude | `DeltaZC-F<v>` | v of 0 µV or more | v |
| Median plus MAD | `DeltaZC-M<k>` | k above 0 | `median(ptp) + k * 1.4826 * MAD(ptp)`, where MAD is the median absolute deviation from the median |

A wave is kept when its `ptp` is at or above the threshold. Under P and M, a channel with fewer than 20 candidate waves gives no events. The channel counts as processed, a warning is logged, and `n_candidates` is stored. F has no minimum.

Token spelling is strict:

- q is a plain integer without sign or leading zero.
- v and k are fixed-point decimals with at most two decimal places, no exponent, no sign, no trailing zeros and no trailing point. A value with more than two decimals is refused, not rounded.
- The parser accepts a token only if the formatter would write exactly that token.
- The bare name `DeltaZC` is accepted as input and becomes `DeltaZC-P75`. It is never stored.

```python
from turtlewave_hdEEG import deltazc_token, parse_deltazc_token

deltazc_token('P', 75)       # 'DeltaZC-P75'
deltazc_token('F', 24.5)     # 'DeltaZC-F24.5'
deltazc_token('M', 2.5)      # 'DeltaZC-M2.5'
parse_deltazc_token('DeltaZC-F0.5')   # ('F', 0.5)
```

These are refused with `ValueError`: `DeltaZC-F24.50`, `DeltaZC-P075`, `DeltaZC-F024.5`, `DeltaZC-M3.0`, `DeltaZC-F1e2`, `DeltaZC-P100`, `DeltaZC-F24.567`.

## What a run stores

| Where | What |
|-------|------|
| `events.event_type` | `slow_wave` |
| `events.method` | the token, for example `DeltaZC-P75` |
| `events.stage` | the run's joint stage token, for example `NREM2NREM3` |
| Band token | `1.25-4.5Hz` (`freq_lower`, `freq_upper` 1.25 and 4.5) |
| `events.so_overlap` | 1 when the wave's trough lies inside a slow oscillation on the same channel, otherwise 0. Never NULL for DeltaZC rows. NULL means another method or an older row. |
| `events.det_ptp`, `det_trough`, `det_peak` | peak-to-peak, trough and peak value in µV of the filtered signal |
| `events.near_splice` | 1 when the wave lies within 3 s of the edge of an analysed stretch, or spans that edge. With the default `cat=(1, 1, 1, 0)` an edge is a recording edge, rejected time, or a change into a stage outside the run; N2 next to N3 inside an N2+N3 run is not an edge. This is the audit for the artefact-edge limit. |
| `thresh_ratio` | `det_ptp` divided by the channel's threshold; skipped under `F0` |
| Background figures | `bg_rms`, `bg_n_windows`, `bg_stage_mixed`, `amp_ratio`, `halfwaves_above_bg`, `cycles_nominal`, `peak_freq_ap`, `prominence_db` and `low_prominence` are NULL by design, because at 35 to 47 delta waves per minute there is almost no event-free window to estimate a background |
| `detection_thresholds` | per channel: `threshold_uV`, `n_candidates` and `so_reference_n`, the number of reference slow oscillations found on the channel (0 when none) |
| `detection_runs.params_json['deltazc']` | rule, value, filter call, duration gate, minimum candidates, slow-oscillation reference construction, boundary source and, for F, the `provenance_note` |

Density counts only rows with `so_overlap = 0` (`COALESCE(so_overlap, 0) = 0`), divided by the analysed minutes. This holds for `event_density`, the `v_event_density` view and its reviewed twin, `export_slow_wave_density_to_csv` and the review GUI counts. Flagged rows stay stored, and a review sample of a delta-wave scope is drawn only from counted rows (`so_overlap = 0`). For every P-rule token, `event_density` logs a warning with the text held in `DELTAZC_P_RULE_WARNING` and puts it in its `note` column, and `export_slow_wave_density_to_csv` both logs it as a warning and writes it as a `Note` row in the whole-night summary block of the file.

## Behaviour of `ParalSWA.detect_slow_waves`

Pass a DeltaZC token as `method`. The call behaves as follows.

- `method` must hold exactly one method. A list that contains a DeltaZC token and anything else, including a second DeltaZC token, raises `ValueError` before anything is written.
- The band is forced to `(1.25, 4.5)`. A `frequency` that is not numerically that pair raises `ValueError`; `frequency=None` and `frequency=(1.25, 4.5)` are accepted.
- `trough_duration`, `neg_peak_thresh`, `p2p_thresh`, `min_dur`, `max_dur`, `peak_thresh_sigma` and `ptp_thresh_sigma` must be `None`, otherwise `ValueError`.
- `cat` must be `(1, 1, 1, 0)` and `event_type` must be `'slow_wave'`.
- `provenance_note` (keyword-only) records where a fixed value came from. It is stored with an F run; an F run without one records that none was given.
- The slow-oscillation reference is built inside the run for each channel: `ImprovedDetectSlowWave('Staresina2015', polar=<run polar>)` on the same fetched segments, with no other argument. Reference slow oscillations are not written as events. If the reference raises for a channel, that channel fails, writes no events and is retried on resume. If it finds no slow oscillation, every event on the channel gets `so_overlap = 0` and `so_reference_n = 0`.
- The scoring, rejected types and `analysed_time` are those of any other slow-wave method with the same stages and reject set.
- The legacy JSON path (`write_db=False`) writes `slowwaves_<token>_1.25-4.5Hz_<stages>_<channel>.json`, for example `slowwaves_DeltaZC-P75_1.25-4.5Hz_NREM2NREM3_Cz.json`, and each event carries `so_overlap`. `import_parameters_csv_to_database` raises `ValueError` before any insert for a DeltaZC CSV without a `so_overlap` column.
- Phase-amplitude coupling and slow-oscillation-spindle coupling leave DeltaZC rows out unless the caller names a DeltaZC token explicitly.

The full signature is under [Slow Wave Processor](swprocessor.md).

## Behaviour of `ImprovedDetectSlowWave`

`ImprovedDetectSlowWave('DeltaZC-P75')` constructs the DeltaZC path and leaves the Staresina2015 and Ngo2015 branches untouched. The detector then has:

| Attribute | Value |
|-----------|-------|
| `method` | the canonical token (`'DeltaZC'` becomes `'DeltaZC-P75'`) |
| `det_filt` | `{'order': 3, 'freq': (1.25, 4.5)}` |
| `duration` | `(0.22, 0.8)` |
| `threshold_rule`, `threshold_value` | `'P'` and 75 for `DeltaZC-P75` |
| `mad_scale` | 1.4826 |

`duration`, `trough_duration`, `neg_peak_thresh`, `p2p_thresh`, `min_dur` and `max_dur` must be `None`, and `frequency` must be `None` or `(1.25, 4.5)`. Called on a `ChanTime` object it treats every sample as analysed time and cuts at time gaps. The pipeline path in `ParalSWA` instead passes the analysed-time mask and the boundary cuts to `detect_deltazc`. The class is documented under [Detector Extensions](extensions.md).

## Public names

The names in the first table live in `turtlewave_hdEEG.utils` and are re-exported at the package top level. Their full documentation is on the [Utilities](utils.md) page.

| Name | Purpose |
|------|---------|
| [`deltazc_token`](utils.md#turtlewave_hdEEG.utils.deltazc_token) | Build the canonical method token from a rule and a value |
| [`parse_deltazc_token`](utils.md#turtlewave_hdEEG.utils.parse_deltazc_token) | Read a canonical token back as `(rule, value)`; refuses other spellings |
| [`canonical_deltazc_token`](utils.md#turtlewave_hdEEG.utils.canonical_deltazc_token) | Validate a name and return the stored form (`DeltaZC` gives `DeltaZC-P75`) |
| [`is_deltazc`](utils.md#turtlewave_hdEEG.utils.is_deltazc) | Whether a method name is `DeltaZC` or starts with `DeltaZC-` |
| [`event_kind`](utils.md#turtlewave_hdEEG.utils.event_kind) | `'delta_wave'` for a `slow_wave` row of a DeltaZC method, otherwise the event type unchanged |
| [`fixed_sw_band`](utils.md#turtlewave_hdEEG.utils.fixed_sw_band) | `(1.25, 4.5)` for DeltaZC; `ValueError` for other methods |
| [`fixed_sw_duration`](utils.md#turtlewave_hdEEG.utils.fixed_sw_duration) | `(0.22, 0.8)` for DeltaZC; `ValueError` for other methods |
| [`deltazc_density_note`](utils.md#turtlewave_hdEEG.utils.deltazc_density_note) | The comparison warning for a P-rule method, otherwise `None` |

The constants are `DELTAZC_METHOD`, `DELTAZC_BAND`, `DELTAZC_DURATION`, `DELTAZC_FILTER_ORDER`, `DELTAZC_FILTER_DESCRIPTION`, `MAD_SCALE`, `DELTAZC_P_RULE_WARNING` (all in `turtlewave_hdEEG.utils`) and `DELTAZC_READ_MARGIN_S` (in `turtlewave_hdEEG.extensions`).

`event_kind` is the one place that tests the `DeltaZC-` prefix. Channel exclusion verdicts in the review GUI are not keyed by kind: they stay on the stored event type `slow_wave`, so excluding a channel applies to both slow oscillations and delta waves.

The functions below live in `turtlewave_hdEEG.extensions` and are re-exported at the package top level.

::: turtlewave_hdEEG.extensions.detect_deltazc
    options:
      show_root_heading: true
      show_source: false
      heading_level: 3

::: turtlewave_hdEEG.extensions.so_overlap_flags
    options:
      show_root_heading: true
      show_source: false
      heading_level: 3

::: turtlewave_hdEEG.extensions.deltazc_read_spans
    options:
      show_root_heading: true
      show_source: false
      heading_level: 3
