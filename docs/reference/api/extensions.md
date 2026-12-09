# Detector Extensions API Reference

The Extensions module subclasses Wonambi's `DetectSpindle` and `DetectSlowWave`
to re-apply custom thresholds, RMS windows, smoothing, and polarity that
Wonambi's own constructors would otherwise overwrite.

::: turtlewave_hdEEG.extensions.ImprovedDetectSpindle
    options:
      show_root_heading: true
      show_source: true
      heading_level: 2

`ImprovedDetectSlowWave('DeltaZC-P75')` selects the delta-wave path. It takes a
method token that carries the amplitude rule, fixes the band at 1.25 to 4.5 Hz and
the duration at 0.22 to 0.8 s, and raises `ValueError` for any other band, duration
or amplitude argument. The Staresina2015 and Ngo2015 branches are unchanged, and
the upper bound of `frequency` replaces their published low-pass, the lower bound is not applied, and the duration gate stays at the published value. See the
[DeltaZC reference](deltazc.md#behaviour-of-improveddetectslowwave).

::: turtlewave_hdEEG.extensions.ImprovedDetectSlowWave
    options:
      show_root_heading: true
      show_source: true
      heading_level: 2
