# How to Detect and Review Delta Waves

This guide shows you how to detect delta wave events (`DeltaZC`, 1.25 to 4.5 Hz) from a script and from the detection GUI, read them from the database, and review them in the review GUI. To understand the method and its limits first, read
[About delta wave events](../explanation/delta-wave-events.md). For every name and stored column, read the
[DeltaZC reference](../reference/api/deltazc.md).

## Before you start

- Load the recording and the sleep scoring as for any slow-wave run, see
  [Detect Slow Waves](detect-slow-waves.md).
- Run `NREM2` and `NREM3` together in one run. Separate runs give different per-stage densities.
- Choose the amplitude rule first. The rule is part of the method name, and each rule is stored under its own name:

    | Rule | Method name | Use it when |
    |------|-------------|-------------|
    | Top share per channel | `DeltaZC-P75` | You want an amplitude per wave and do not compare counts between people |
    | Fixed amplitude | `DeltaZC-F24.5` | You have a microvolt value set independently of the groups, within one montage and reference |
    | Median plus k times MAD | `DeltaZC-M3` | You want unusually large waves relative to each night |

- Upgrade every environment that will read the database first, see
  [Upgrade before writing DeltaZC rows](upgrade-before-delta-waves.md).

## Detect delta waves from a script

**Problem:** You want delta wave events for a recording, stored in its events database.

**Solution:** Build the method name with `deltazc_token` and pass it as `method`. Pass no band, duration or amplitude arguments.

```python
from wonambi.dataset import Dataset as WonambiDataset
from turtlewave_hdEEG import ParalSWA, CustomAnnotations, deltazc_token

data = WonambiDataset('subject001.set')
annot = CustomAnnotations('subject001_annotations.xml')

token = deltazc_token('P', 75)          # 'DeltaZC-P75'
processor = ParalSWA(dataset=data, annotations=annot)
events = processor.detect_slow_waves(
    method=token,
    chan=['Cz', 'Fz'],
    stage=['NREM2', 'NREM3'],           # run the stages together
    json_dir='wonambi/sw_results',
    subject='sub-001',
)
print(token, len(events))
```

Events go straight into the recording's database (`<recording>_neural_events.db`, in the folder that holds `json_dir`, here `wonambi/`), with event type `slow_wave`, method `DeltaZC-P75` and band `1.25-4.5Hz`.

To use another rule, change the token. For a fixed amplitude, say where the value came from, because the method name does not say:

```python
token = deltazc_token('F', 24.5)        # 'DeltaZC-F24.5'
events = processor.detect_slow_waves(
    method=token,
    chan=['Cz', 'Fz'],
    stage=['NREM2', 'NREM3'],
    json_dir='wonambi/sw_results',
    subject='sub-001',
    provenance_note='24.5 uV: 75th percentile of the pilot night, montage Cz-average',
)
```

```python
token = deltazc_token('M', 3)           # 'DeltaZC-M3'
```

Several things to know:

- `DeltaZC` must be the only method in its run. A list such as `['Staresina2015', 'DeltaZC-P75']` raises `ValueError`, and nothing is written.
- Passing `frequency`, `trough_duration`, `neg_peak_thresh`, `p2p_thresh`, `min_dur`, `max_dur`, `peak_thresh_sigma` or `ptp_thresh_sigma` raises `ValueError`. Omit them.
- A value with more than two decimals, such as `deltazc_token('F', 24.567)`, raises `ValueError`. Values are not rounded for you.
- Under `P` and `M`, a channel with fewer than 20 candidate waves gives no events. The log says so.
- An EEGLAB recording with no event list logs the warning "yields no event list, so no boundary (splice) events could be read". The channel is then filtered as one continuous part. This is expected for a recording that was never cut, and it is a problem only if the recording was cut or concatenated.
- A second run with a different token, for example `DeltaZC-M3` after `DeltaZC-P75`, adds a separate set of rows. Re-running the same token does not add rows.
- The percentile rule (`DeltaZC-P`, the default) and the MAD rule (`DeltaZC-M`) take their threshold from the peak-to-peak of all candidate waves in the analysed signal, so a default delta-wave run is affected by arousals left in with the 4.8.0 default `reject_types=['Artefact']`. `DeltaZC-F` uses fixed microvolts and is not affected. When `Arousal` is not excluded and the scoring holds arousals in the analysed stages, the run logs one WARNING that ends `To exclude them pass reject_types=['Artefact', 'Arousal'].` The warning counts events named exactly `Arousal` and does not subtract arousal time that `Artefact` already covers. See [When to add Arousal](upgrade-to-4.8.0.md#when-to-add-arousal) for the full text and the methods it covers.

## Read delta waves and their density

**Problem:** You want the waves, the flagged waves, and a density that follows the rules.

**Solution:** Select the `DeltaZC-` methods, and count only rows with `so_overlap = 0`:

```python
import sqlite3
import pandas as pd
from turtlewave_hdEEG import existing_db_in, event_kind

db = existing_db_in('wonambi')
conn = sqlite3.connect(f'file:{db}?mode=ro', uri=True)
waves = pd.read_sql_query(
    "SELECT channel, start_time, duration, stage, method, det_ptp, "
    "so_overlap, near_splice FROM events "
    "WHERE event_type = 'slow_wave' AND method LIKE 'DeltaZC-%'",
    conn,
)
conn.close()

waves['kind'] = [event_kind('slow_wave', m) for m in waves['method']]   # 'delta_wave'
counted = waves[waves['so_overlap'] == 0]
print(len(waves), 'stored,', len(counted), 'counted')
print(counted.groupby('channel')['det_ptp'].median())   # amplitude in uV
```

Density leaves flagged waves out. For a percentile method it also logs the comparison warning and repeats it in the `note` column of the result:

```python
from turtlewave_hdEEG.density import event_density, format_density_table

density_df = event_density(
    db, event_type='slow_wave', method='DeltaZC-P75',
    stage=['NREM2', 'NREM3'], subject='sub-001',
    reject_types=['Artefact'],   # must match the detection call
)
print(format_density_table(density_df))
```

The threshold each channel used and its candidate count are in the `detection_thresholds` table:

```python
from turtlewave_hdEEG import read_detection_thresholds

conn = sqlite3.connect(f'file:{db}?mode=ro', uri=True)
run_id = conn.execute(
    "SELECT run_id FROM detection_runs WHERE method = 'DeltaZC-P75'"
).fetchone()[0]
print(read_detection_thresholds(conn, run_id))
conn.close()
```

!!! warning "Do not compare percentile counts between people or groups"
    Under `DeltaZC-P75` the count is a fixed share of candidate waves on each channel. Compare amplitudes (`det_ptp`) instead.

!!! note "Waves near rejected time"
    Waves within 3 s of the edge of an analysed stretch have `near_splice = 1`. For a group comparison under a fixed or median-plus-MAD rule, repeat the analysis without them and check that the result holds.

## Detect delta waves in the detection GUI

!!! note "Checked against the code, not run on screen"
    Every label, tooltip and message below was compared with the strings in the built GUI code. No step has been run on a display yet, so check each on screen before you rely on it.

**Solution:**

1. Open the slow-wave detection tab and choose `DeltaZC` in the **Detection Method** list. It is the fifth item, after `Staresina2015`. Its tooltip reads "Delta waves, 1.25–4.5 Hz. Adapted method." The method list holds the method group name `DeltaZC`; the name stored with the events is built from your rule (step 4).
2. Read the description under **Method-Specific Parameters**: it says that DeltaZC is an adapted method, not a published one, and that waves inside a slow oscillation are flagged and left out of density. The **Wave Duration** boxes (0.220 and 0.800 s) and the **Frequency Band (fixed)** label ("1.25–4.5 Hz band-pass · fixed for this method", with "3rd-order Butterworth, zero phase" beneath) are read-only. Their tooltip reads "Fixed for DeltaZC; the detector does not take a custom band or duration for this method."
3. In **Amplitude Rule**, choose one of the three rules. Only the chosen row's box is active:
    - **Top share per channel**: a percentile from 1 to 99, shown with the suffix "th". The default is 75, with a grey hint "keeps the top 25% of candidate waves on each channel". While this rule is selected, a muted warning says that the count is a fixed share of candidate waves and cannot be compared between people or groups, but amplitudes can.
    - **Fixed amplitude**: microvolts, 1.00 to 300.00 with two decimals. It starts as "not set".
    - **Median + k × MAD**: k from 0.25 to 10.00. The default is 3. Its tooltip states the 1.4826 scale of the MAD.
4. Check the line **Stored as method:** under the rules. It shows the exact name the run will be stored under, for example `DeltaZC-P75` or `DeltaZC-F24.5`. The name is built by the library, and the log repeats it as "Using method: DeltaZC-P75 (delta waves, adapted method; top 25% per channel)".
5. Choose the stages (tick both `NREM2` and `NREM3`) and the channels, as for other slow-wave methods.
6. Click **Detect Slow Waves**. The status bar reads "Detecting delta waves (DeltaZC-P75)...". The log states the method, "Duration range: 0.22-0.8 s (fixed for DeltaZC)", a note that matches the rule (the percentile note also explains `near_splice`), and the density header "Delta wave density (events per minute of searched time, ... and excluding N waves inside slow oscillations ...)". The library's own percentile warning appears once.

If the fixed rule is selected and no value is set, a message "Amplitude value needed" appears and the run does not start. The same happens for a value below 1 µV ("Amplitude value out of range"). A value that cannot be stored in the name gives "Amplitude value not accepted". If the library refuses a run because another method was asked for in the same run, the message "DeltaZC runs alone" says: "DeltaZC must be the only method in its run. Run DeltaZC on its own, then run the other slow-wave methods separately. Nothing was written to the database." Nothing is written in any of these cases.

The amplitude rule and its three values are kept when you switch to another method and back, until you close the GUI.

**Export CSV** writes files named with the method (for example `slow_wave_DeltaZC-P75_1.25-4.5Hz_NREM2NREM3_density.csv`) and shows the rule note in its completion message. The density CSV carries the percentile warning in its `note` column (the legacy `export_slow_wave_density_to_csv` file carries it as a `Note` row); the events CSV has no comment lines.

In the coupling tab, delta-wave methods are left out of the slow-wave phase-source list unless you tick **Show delta-wave methods** (tooltip: "Delta waves are not slow oscillations. Pick one only if you mean to couple to delta waves."). Unticking it while a delta-wave source is selected falls back to a slow-oscillation source and logs it.

## Review delta waves in the review GUI

!!! note "Checked against the code, not run on screen"
    The wording below was compared with the strings in the built review GUI code. It has not been run on a display yet.

**Solution:**

1. Open the database in the review GUI as usual, see
   [Review EEG Events](review-eeg-events.md).
2. In the filter dock, delta waves have their own **Delta wave** row under **Slow wave**, each with its own count. Slow oscillations and delta waves are counted separately.
3. On the QC dashboard, choose `delta_wave` in the **Event type** combo. The method combo then lists only the `DeltaZC-` methods. On opening, the dashboard, the Epochs panel and the detail dock select the first kind that has rows.
4. If the database holds two `DeltaZC` rules, "All Methods" pools them and the QC header says so. Choose one method for a clean density.
5. Open a channel on the **Epochs** tab. The title reads, for example, "Cz · delta waves · DeltaZC-P75 · 1.25–4.5 Hz · n=412 counted (+37 inside slow oscillations)". The filtered trace uses the 1.25–4.5 Hz band.
6. Waves inside a slow oscillation are drawn with a dashed outline and a lighter fill, and the event panel shows the tag "inside slow oscillation — not counted in density". The checkbox **Hide waves inside slow oscillations** appears only for delta drills and is off by default; tick it to hide them. They are never counted in the n or the density shown.
7. For delta waves, the "Signal vs background" figure reads "not applicable for delta waves", the topography option reads "Amp vs background — n/a" and is greyed out, and the amplitude-versus-background filter reports "Amplitude vs background: not applicable for delta waves" in the status bar. The tooltip says delta waves are too close together for an event-free background window. This is expected and does not mark a wave as suspect. `near_splice`, `in_band` and `thresh_ratio` are shown as for slow waves.
8. Excluding a channel applies to both slow oscillations and delta waves on that channel. The exclude tooltip and the status line say: "Excluding a channel applies to both slow waves and delta waves on this channel."
9. A review sample of a delta-wave scope is drawn only from counted waves, those with `so_overlap = 0`. The draw dialog says "Drawn from counted delta waves only; waves inside slow oscillations are not sampled." The GUI says this only when it is true of the library in use. If the installed library still draws from every delta wave, the GUI omits the sentence and logs a warning instead, so use a library release that includes the change.

Percentile-rule densities carry a tooltip and a line under the density figure saying that counts are a fixed share of candidate waves and cannot be compared between people or groups.

## Troubleshooting

**`ValueError: ... cannot be set (pass None)`.** You passed a band, duration or amplitude argument. Remove it and set the rule through the token.

**`ValueError: ... Non-canonical DeltaZC token`.** The token is spelled in a form the formatter would not write, such as `DeltaZC-F24.50` or `DeltaZC-P075`. Build it with `deltazc_token`.

**A channel has no delta waves.** Under `P` and `M` a channel needs at least 20 candidate waves. Check `n_candidates` in `detection_thresholds`.

**Densities look different when I run N2 and N3 separately.** They do. Run them together.
