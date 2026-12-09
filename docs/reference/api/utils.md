# Utilities API Reference

Shared helpers used across the detection processors, including
`compute_analysed_seconds` and `build_density_denominators`, which compute the
**artefact-free** in-stage time a detector actually pooled. Event density
(events per minute) is divided by this artefact-free time rather than by all
scored epochs of a stage — see
[Event density is artefact-free](../../explanation/overview.md#event-density-is-artefact-free)
for why this matters.

`derive_subject` is the single, shared resolver for the subject id that keys
`sleep_cycles`, `stage_durations` and `pac_coupling` — every detector, PAC
run and back-fill script should call it rather than deriving a subject id
locally. See
[About naming, subject identity & provenance conventions](../../explanation/naming-and-identity-conventions.md)
for the precedence order and why it matters.

`region_from_label` maps a 10-20 / 10-5 electrode label to a coarse scalp
region. `interpolated_channels` and `warn_interpolated_channels` report which
selected channels the recording marks as interpolated; the detectors call the
latter once per run. See
[How to analyse Compumedics and other cut EEGLAB recordings](../../how-to/analyse-compumedics-recordings.md#recognise-interpolated-channels).

`region_map(channels, montage='auto', recording_channels=None)` gives the region
of every channel of a recording and `detect_montage(channels,
recording_channels=None)` names the net (`'egi256'`, `'egi_unknown'` or `None`).
On an EGI HydroCel GSN 256 set, `E1` to `E257` take a built-in table; every other
set uses `region_from_label`. Pass the whole channel set, because one `E<n>`
label alone does not tell the net. Since 4.8.0, when `channels` is only part of
the recording (a run on `E85`, `E110` and `E111`), pass the recording's full
channel list as `recording_channels`: when it names the HydroCel GSN 256 net,
that decides, and only `channels` are mapped. `region_map` ignores it when
`montage` is given explicitly.

`DEFAULT_REJECT_TYPES` is the set every detector excludes when `reject_types` is
not given: `('Artefact',)` since 4.8.0. `PRE_4_8_DEFAULT_REJECT_TYPES`
(`('Artefact', 'Arousal', 'Move')`) is the default of 4.4 to 4.7, kept for code
that must keep meaning that set; 4.3 and earlier used `('Artefact', 'Arousal')`.
Both are re-exported from `turtlewave_hdEEG`. A scope's stored rows keep the
set they were detected under, and readers resolve it from what the database
holds, not from these constants. See
[Upgrade to 4.8.0](../../how-to/upgrade-to-4.8.0.md).

`quiet_wonambi_warnings()` silences two harmless `DeprecationWarning`s of the
pinned Wonambi 7.15: the `fooof` package-deprecation notice, printed when Wonambi
imports `fooof`, and NumPy's "Conversion of an array with ndim > 0 to a scalar is
deprecated" from `wonambi/trans/analyze.py`. It silences nothing else.

`import turtlewave_hdEEG` calls it, before importing Wonambi, only when the
environment variable named by `QUIET_WONAMBI_ENV` (`TURTLEWAVE_QUIET_WONAMBI`) is
`1`, `true`, `yes` or `on`. The GUIs and the example scripts set the
variable to `1` with `os.environ.setdefault` before their imports, so exporting
`TURTLEWAVE_QUIET_WONAMBI=0` turns it off. The `fooof` notice can be stopped only
if the function runs before the first `import wonambi`, because `fooof` resets
the warning filter itself just before it warns; called later it still handles the
NumPy warning. See
[Upgrade to 4.6](../../how-to/upgrade-to-4.6.md#quiet-two-harmless-wonambi-warnings).

`resolve_sw_frequency`, `published_sw_band` and `published_sw_duration` give the
slow-wave detection band a method uses when you pass none: Ngo2015
(0.5, 3.5) Hz, Staresina2015 (0.5, 1.25) Hz, the Massimini family
`DEFAULT_MASSIMINI_SW_BAND` (0.1, 4) Hz. `PUBLISHED_BAND_SW_METHODS` lists the
two methods whose band is a published low-pass. See
[Choosing the detection band](../../how-to/detect-slow-waves.md#choosing-the-detection-band).
For these two methods the upper bound of `frequency` replaces the published
low-pass and the lower bound is not applied; the duration gate stays at the
published value. A Staresina2015 run given 1 to 4.5 Hz still finds 0.8 to 2 s
waves, not delta waves, and is not a standard run.

`deltazc_token`, `parse_deltazc_token`, `canonical_deltazc_token`, `is_deltazc`,
`event_kind`, `fixed_sw_band`, `fixed_sw_duration` and `deltazc_density_note`
belong to the `DeltaZC` delta-wave method, together with the constants
`DELTAZC_METHOD`, `DELTAZC_BAND`, `DELTAZC_DURATION`, `DELTAZC_FILTER_ORDER`,
`DELTAZC_FILTER_DESCRIPTION`, `DELTAZC_MIN_CANDIDATES`, `DELTAZC_DEFAULT_RULE`,
`DELTAZC_P_RULE_WARNING` and `MAD_SCALE`. `fixed_sw_band` and `fixed_sw_duration`
are the counterpart of `published_sw_band` and `published_sw_duration` for a
method that is adapted rather than published. See the
[DeltaZC reference](deltazc.md).

::: turtlewave_hdEEG.utils
    options:
      show_root_heading: true
      show_source: true
      heading_level: 2
