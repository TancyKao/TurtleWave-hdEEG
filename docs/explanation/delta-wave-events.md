# About Delta Wave Events

This page explains what the `DeltaZC` method does, why it is built the way it is, and what its counts can and cannot tell you. It does not give steps. For those, read
[How to detect and review delta waves](../how-to/detect-delta-waves.md). For names, fixed values and stored columns, read
[DeltaZC reference](../reference/api/deltazc.md).

## What the method does

`DeltaZC` finds delta waves in each channel and gives each one a peak-to-peak amplitude in microvolts (µV). The name stands for delta, zero crossing: a wave is the stretch between two moments the signal goes from positive to negative.

In plain words:

1. The channel is band-passed between 1.25 and 4.5 Hz. The filter runs forward and backward, so it does not shift waves in time. It runs on the continuous signal, in separate parts that end wherever the recording was spliced, so that no splice is filtered across.
2. Each stretch from one negative-going zero crossing to the next is a candidate wave. A candidate counts only if the whole wave lasts 0.22 to 0.8 s and lies entirely in time the run analyses (the chosen stages, without rejected annotations).
3. For each candidate the trough, the peak and the peak-to-peak amplitude are measured on the filtered signal.
4. An amplitude rule keeps some of the candidates. You choose the rule, and the choice is part of the method name:

    - `DeltaZC-P75` keeps the candidates whose amplitude is at or above the 75th percentile of that channel's candidates. This is the default.
    - `DeltaZC-F<µV>` keeps candidates of at least a fixed amplitude, for example `DeltaZC-F24.5`.
    - `DeltaZC-M<k>` keeps candidates above the channel's median amplitude plus k times the scaled median absolute deviation (MAD), for example `DeltaZC-M3`. The MAD is the median distance of the amplitudes from their median, scaled by 1.4826 so that it matches a standard deviation for normally spread data.

5. Each kept wave is checked against slow oscillations on the same channel and flagged if its trough lies inside one (see [The `so_overlap` flag](#the-so_overlap-flag)).

The band and the duration limits are fixed on purpose. A delta-wave count is only meaningful if every run used the same definition, so the method accepts no other band or duration.

## An adaptation, not a published method

`DeltaZC` is built from published ideas, and it is not itself a published or validated method.

- Defining waves by successive zero crossings and a duration window follows the half-wave approach of Riedner et al. (2007, Sleep 30(12):1643-1657), which uses 0.5 to 4 Hz and a 0.25 to 1.0 s negative half-wave without an amplitude threshold. The lab confirmed that paper from its own copy; it was not re-read for this page.
- The most similar human scalp detector found is in the 2021 bioRxiv preprint of Wüst et al. (doi 10.1101/2021.09.03.458607): delta is the 0.75 to 4.25 Hz band, successive downward zero crossings 0.25 to 1.0 s apart, top 25 % by amplitude. We checked the preprint's methods; this page relies on nothing else from that group.
- The median-plus-MAD rule follows the relative amplitude rule of the slow-wave toolbox of Mensen, Riedner and Tononi (2016), which uses the median of the negative peaks plus 5 MAD. We confirmed the toolbox code, not the paper text.
- Kim, Gulati and Ganguly (2019, Cell 179(2):514-526) separate slow oscillations from delta waves by waveform rather than by frequency, because both carry 1 to 4 Hz power. That work is on rat intracortical recordings, with the opposite sign convention to the scalp. `DeltaZC` does not use their classifier.

The band, the duration window, the three amplitude rules and the slow-oscillation flag were chosen for this toolbox. No expert has labelled delta waves in these recordings, so no hit rate or false-alarm rate is known. The build was checked with synthetic signals, and by confirming that the existing slow-wave methods give the same events as before.

## The `so_overlap` flag

A delta wave and a slow oscillation are not separate things in the signal. A slow oscillation of 0.5 to 1.25 Hz has a sharp negative trough, and a 1.25 to 4.5 Hz filter picks that trough up as a delta wave. On the one night examined, 51 % of slow-oscillation troughs coincided with a `DeltaZC-P75` trough, against 12 % expected by chance.

Counting those waves as delta would count slow-oscillation activity twice, once as a slow oscillation and once as delta. So each run also finds slow oscillations on the same channel and the same stretches of signal, using `Staresina2015` with its published settings. A delta wave whose trough lies inside one of those slow oscillations gets `so_overlap = 1`.

Flagged waves stay in the database, so you can see what the detector saw, but density leaves them out: the numerator counts waves with `so_overlap = 0`. On the one night examined the flag covered 4.7 % of events. A review sample of a delta-wave scope is drawn only from counted waves, so no reviewer time goes to flagged ones. The reference slow oscillations are not written as events. A `DeltaZC` run does not need an earlier `Staresina2015` run, and it does not read one from the database.

A channel where the reference finds no slow oscillation gets `so_overlap = 0` on every wave, and `so_reference_n = 0` is stored so that you can tell. A `DeltaZC` row never has a missing flag. A missing flag means a row from another method or from an older release.

## Limits stated plainly

### A percentile count is not a between-person measure

Under the percentile rule, the number of events on a channel is by construction about 25 % of the candidate waves on that channel, whatever the person's delta activity. The candidate rate is set by the shape of the spectrum, not by how much delta the person has. Two people can therefore get nearly the same count per minute from very different amounts of delta.

Amplitudes can be compared between people, because the amplitude of each kept wave is measured in µV. Counts under the percentile rule cannot. The density export prints a warning to that effect for every percentile token. The lab's `Staresina2015` slow-oscillation count has the same property.

The other two rules mean something different. A fixed rule mixes incidence and amplitude, and a chosen value holds only within one montage and one reference, and only if it was set without looking at the groups being compared. The median-plus-MAD rule counts unusually large waves relative to each night's own candidates. It does not depend on overall signal gain, but it rises less than expected when a person simply has more delta overall.

### No guard around rejected artefacts in this release

Because the filter runs forward and backward on continuous signal, energy from a rejected artefact rings into the analysed time beside it. Waves inside the rejected time are removed, but waves next to it can be larger than they should be. On the night examined this gave about 2 % more events under the 75th percentile, and about 5 % more at the 95th percentile, within 3 s of rejected time. Arousal-related physiology cannot be separated from that ringing.

This release has no guard around rejected time. Waves within 3 s of the edge of an analysed stretch carry `near_splice = 1`, so you can audit them. For a group comparison under a fixed or median-plus-MAD rule, run the analysis once with and once without the `near_splice` waves, and report whether the result changes. Nights with more arousals carry more of this effect.

### Run N2 and N3 together

The percentile, the median-plus-MAD threshold and the slow-oscillation reference are all computed over the stages of one run. A separate N2-only and N3-only run forces each stage to the same 25 % under the percentile rule (34.8 and 35.2 events per minute on the night examined). Together in one run, the same night gave 31.1 per minute in N2 and 47.3 per minute in N3. The N2-only and N3-only references also give different slow-oscillation sets and so different flags. Run the stages you want to compare in the same `DeltaZC` run, as `NREM2` and `NREM3` together.

### The evidence is one night

Every number on this page that describes data comes from one night of one participant, with 32 channels. On that night, the surplus of large delta waves in N3 over a surrogate with the same spectrum was small: a surrogate set at the 95th percentile amplitude produced 0.69 as many waves as the real data in N2 and 0.88 as many in N3. A check across several healthy, mild cognitive impairment and sleep apnoea nights has not been done. If it shows that real clean N3 has no more large delta waves than a spectrum-matched surrogate at any threshold up to the 99th percentile, then the count adds nothing to 1.25 to 4.5 Hz power.

The splice rule, which stops the filter crossing an EEGLAB `boundary` event, was checked on synthetic recordings. The night examined had no boundary events, so it has not been checked on real data.

## Why delta waves share the slow-wave event type

Delta waves are stored with event type `slow_wave`, and the method name (`DeltaZC-P75`) tells them apart. This keeps one table and one detection pipeline, but it means that code which groups by event type alone pools delta waves with slow oscillations, at about 35 to 47 delta waves per minute against about 1 slow oscillation per minute. The library function `event_kind` labels delta rows as `delta_wave`, and the places that need the split use it. Phase-amplitude coupling leaves delta rows out unless you name a `DeltaZC` method. Channel exclusion in the review GUI is shared: excluding a channel applies to both slow oscillations and delta waves, and the review GUI says so when you exclude one.

The figures that review sampling and the review GUI show for slow waves need an event-free background window. At delta rates there almost never is one, so for delta waves those figures are left empty on purpose, and the review GUI shows "not applicable for delta waves" in their place.

## References

Only sources whose text or code was checked during the design work are listed.

- Kim J, Gulati T, Ganguly K (2019). Competing roles of slow oscillations and delta waves in memory consolidation versus forgetting. Cell 179(2):514-526.
- Wüst LN, Antonenko D, Malinowski R, et al. Interrelations and functional roles of key oscillatory activities during daytime sleep in older adults. bioRxiv preprint 10.1101/2021.09.03.458607 (2021).
- Mensen A, Riedner B, Tononi G (2016). Optimizing detection and analysis of slow waves in sleep EEG. J Neurosci Methods 274:1-12. Toolbox code checked; paper text not.
- Riedner BA et al. (2007). Sleep 30(12):1643-1657. Read from the lab's own copy; not re-read for this page.
- Dimulescu C et al. (2024). Improving the detection of sleep slow oscillations in electroencephalographic data. Front Neuroinform 18:1338886. Absolute, relative and percentile slow-oscillation detectors each reached a balanced accuracy of about 61 % or less against two human raters in 10 older adults, so no amplitude rule should be read as matching a human scorer.
