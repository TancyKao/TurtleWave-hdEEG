# Slow Wave Processor API Reference

The Slow Wave Processor module provides specialized functionality for detecting slow waves in sleep EEG data.

`ParalSWA.detect_slow_waves` also runs the `DeltaZC` delta-wave method: pass one
token from `deltazc_token` as `method`. Such a run takes one method, a fixed band
and duration, and writes a `so_overlap` flag on every event. The rules and what
is stored are in the [DeltaZC reference](deltazc.md#behaviour-of-paralswadetect_slow_waves).

For `Staresina2015` and `Ngo2015` the upper bound of `frequency` replaces the
published low-pass and the lower bound is not applied; the duration gate stays at
the published value. A `Staresina2015` run given 1 to 4.5 Hz still finds waves of
0.8 to 2 s, not delta waves, and is not a standard run, so do not pool it with
runs at the published band.

::: turtlewave_hdEEG.swprocessor
    options:
      show_root_heading: true
      show_source: true
      heading_level: 2