
"""
hdEEG_spindle_detector.py
This script is designed to detect spindles in high-density EEG (hdEEG) data using the TurtleWave-hdEEG library. 
It processes EEG data, applies spindle detection algorithms, and exports the results in JSON and CSV format.
Modules:
    - wonambi.dataset: Used to load EEG datasets.
    - wonambi.attr: Used to handle annotations in EEG data.
    - turtlewave_hdEEG: Custom library for processing EEG events and annotations.
Functions:
    - detect_spindles: Detects spindles in EEG data based on specified parameters.
    - event_density: Derives per-channel density from neural_events.db.
    - export_spindle_parameters_to_csv / export_spindle_density_to_csv:
      legacy (--legacy-json) CSV exports, deprecated since 4.2.
Workflow:
    1. Define file paths for the EEG dataset and annotations.
    2. Load the dataset and annotations.
    3. Create an instance of the ParalEvents class for processing events.
    4. Specify test parameters for spindle detection, including method, channels, frequency range, and sleep stages.
    5. Run the spindle detection algorithm; events go straight into
       neural_events.db (no per-channel JSON).
    6. Report per-channel spindle density derived from that database.
Parameters:
    - root_dir (str): Root directory containing the EEG dataset and annotations.
    - datafilename (str): Name of the EEG dataset file.
    - annotfilename (str): Name of the annotation file.
    - test_method (str): Spindle detection method to use (e.g., 'Ferrarelli2007', 'Moelle2011').
    - test_stages (list): Sleep stages to include in the analysis (e.g., 'NREM3').
    - test_frequency (tuple): Frequency range for spindle detection (e.g., (9, 12)).
    - out_dir (str): Results directory; locates neural_events.db, and holds
      the JSON/CSV on the legacy --legacy-json path.
Outputs:
    - Rows in neural_events.db (events, detection_runs, analysed_time).
    - With --legacy-json: per-channel JSON plus parameter/density CSVs.
Usage:
    1. Ensure you have the TurtleWave-hdEEG library installed.
    Run this script to detect spindles in hdEEG data and export the results for further analysis.


"""

import os
# Silence two harmless DeprecationWarnings of the pinned Wonambi 7.15 (the
# fooof notice and NumPy's array-to-scalar conversion); see
# turtlewave_hdEEG.utils.quiet_wonambi_warnings. This must be set BEFORE
# turtlewave_hdEEG (and so Wonambi) is imported. Export
# TURTLEWAVE_QUIET_WONAMBI=0 to see the warnings.
os.environ.setdefault('TURTLEWAVE_QUIET_WONAMBI', '1')
import sys
from turtlewave_hdEEG.utils import read_channels_from_csv
from turtlewave_hdEEG import open_dataset  # reads both EEGLAB layouts
from turtlewave_hdEEG import ParalEvents, CustomAnnotations, fmt_freq_token
from turtlewave_hdEEG import resolve_db_target
import logging
import argparse as _ap

# Give the library's handler-less module loggers somewhere to write.
#
# The Paral* processors build their own console handler in `_setup_logger`, so
# their records already reach the terminal exactly once. The module-level
# loggers (`turtlewave_hdEEG.dataset`, `turtlewave_hdEEG.utils`) have no
# handler of their own, so without this their records go nowhere and the
# script looks silent while it loads the recording.
#
# The handler deliberately goes on those two loggers, not on the root via
# `logging.basicConfig` and not on the `turtlewave_hdEEG` parent. Both of
# those print every processor line TWICE, because a processor logger both
# handles its own records and propagates them upward; the root additionally
# pulls in INFO chatter from third-party libraries. Propagation is switched
# off here so a root handler installed later by another import cannot
# reintroduce the duplication.
for _tw_name in ('turtlewave_hdEEG.dataset', 'turtlewave_hdEEG.utils'):
    _tw_log = logging.getLogger(_tw_name)
    if not any(getattr(h, 'name', None) == 'turtlewave-console'
               for h in _tw_log.handlers):
        _tw_console = logging.StreamHandler()
        _tw_console.name = 'turtlewave-console'
        _tw_console.setFormatter(logging.Formatter(
            '%(asctime)s - %(name)s - %(levelname)s - %(message)s'))
        _tw_log.addHandler(_tw_console)
    _tw_log.setLevel(logging.INFO)
    _tw_log.propagate = False

# Optional CLI overrides (backward-compatible: no args => unchanged behaviour).
# Used by the eeg_review_gui "Export Re-run Package" QC handoff.
_p = _ap.ArgumentParser(add_help=False)
_p.add_argument('--annot', default=None,
                help='override annotation XML (e.g. QC sidecar)')
_p.add_argument('--channels', default=None,
                help='CSV of channels to detect (no header, one per row)')
_p.add_argument('--legacy-json', dest='legacy_json', action='store_true',
                help='opt back into the legacy JSON -> CSV -> import pipeline. '
                     'By default events go straight into neural_events.db and '
                     'no per-channel JSON or intermediate CSV is written.')
# Accepted so existing command lines keep working; it now names the default.
_p.add_argument('--write-db', dest='write_db_flag', action='store_true',
                help=_ap.SUPPRESS)
_p.add_argument('--subject', dest='subject', default=None,
                help='subject id keying the density denominator '
                     '(default: derived from the annotation/recording path)')
_p.add_argument('--resume', dest='resume', action='store_true',
                help='skip channels already completed for this exact '
                     'method/band/stage scope in the database')
_cli, _ = _p.parse_known_args()

# 1. Define the file paths for the dataset and annotations
# The root directory should contain the EEG dataset and the wonambi directory for annotations.
root_dir = "/Users/tancykao/Dropbox/05_Woolcock_DS/AnalyzeTools/turtleRef/01js/ses-1/"
datafilename = "sub-001js_ses-1_task-psg_run-1_desc-avg1_eeg.set"
annotfilename = "sub-001js_ses-1_task-psg_run-1_desc-avg1_eeg.xml"



#Read channels from CSV
# test_channels = read_channels_from_csv(channels_csv_path)
#print(f"Channels loaded from CSV: {test_channels}")

# Construct the full paths for the dataset and annotations
# The dataset file is located in the root directory
# The annotations are in the 'wonambi' subdirectory.
# The JSON files are in the 'wonambi'/'spindle_results' subdirectory.
data_file = os.path.join(root_dir, datafilename)
annot_file = _cli.annot if _cli.annot else os.path.join(root_dir, "wonambi",annotfilename)
out_dir = os.path.join(root_dir, "wonambi", "spindle_results")
# The database in wonambi/: an existing neural_events.db, else
# <recording>_neural_events.db (one database per recording).
# Resolved from out_dir (the database sits in its parent, wonambi/), so a
# missing wonambi/ folder is created rather than taken for a file name.
db_path = resolve_db_target(output_dir=out_dir, recording=data_file)

# 2. Load dataset and annotations
print("Loading dataset and annotations...")
data = open_dataset(data_file)
annot = CustomAnnotations(annot_file)

# 3. Create ParalEvents instance
event_processor = ParalEvents(
    dataset=data, 
    annotations=annot,
    #log_level=logging.warning,  # Change to DEBUG for more detailed logs
    #log_file=os.path.join(root_dir, "wonambi", "spindle_detection.log"),
    )

# 4. Custom define parameters
test_method = 'Moelle2011' # 'Moelle2011', Ferrarelli2007
test_channels = ['E110','E111','E112']  # Channels
if _cli.channels:
    test_channels = read_channels_from_csv(_cli.channels)
    print(f"Channels from --channels: {len(test_channels)}")
test_stages = ['NREM2','NREM3'] # ['NREM2', 'NREM3']
test_frequency = (11, 13)  # Frequency range for spindles
# Annotation event types excluded from detection AND from the density
# denominator. This exact list is stored in detection_runs.reject_types and
# keys the analysed_time denominator, so it must be the same object every call
# below uses. 'Resp' and 'Snore' are opt-in: add them only for a deliberate
# sensitivity analysis, and note that in a sleep-disordered-breathing cohort
# their masked time scales with severity.
# 4.8 default: Artefact only. Add 'Arousal' and/or 'Move' to exclude them
# too (4.4-4.7 excluded both by default). To add rows to a database made
# by 4.4-4.7 for the same scope, use that run's set: ['Artefact',
# 'Arousal', 'Move'].
reject_types = ['Artefact']

# 5. Test detect_spindles with minimal parameters
print("Running detect_spindles...")

spindles = event_processor.detect_spindles(
    method               = test_method,
    chan                 = test_channels,
    frequency            = test_frequency,
    duration             = (0.5, 3),
    stage                = test_stages,
    reject_types         = reject_types,
    cat                  = (1, 1, 1, 0),# concatenate across cycles, stages, and discontinuities (event types separate)
    save_to_annotations  = False, # save to annotations
    json_dir             = out_dir,
    subject              = _cli.subject,
    # neural_events.db is the store of record. --legacy-json opts back into
    # the per-channel JSON that the export/import steps below consume.
    write_db             = False if _cli.legacy_json else True,
    db_path              = None if _cli.legacy_json else db_path,
    resume               = _cli.resume,
)

""" 0 means no concatenation, 1 means concatenation
    position 1: cycle concatenation
    position 2: stage concatenation
    position 3: discontinuous signal concatenation
    position 4: event type concatenation (does not apply here)
"""


# After processing all channels, report density and (legacy only) export CSVs
freq_range = fmt_freq_token(*test_frequency)
stages_str = "".join(test_stages)

if not _cli.legacy_json:
    # Events are already in neural_events.db with det_* and spectral columns
    # and a detection_runs provenance row. Density is derived from the database
    # on read -- its denominator is the artefact-free in-stage time this run
    # analysed, stored in analysed_time. A flat CSV can still be produced on
    # demand:
    #   from turtlewave_hdEEG import export_events_to_csv
    #   export_events_to_csv(db_path, 'spindle', test_method, test_frequency,
    #                        test_stages, output_dir=out_dir)
    from turtlewave_hdEEG.density import event_density, format_density_table

    print("~^~^~^~^~^~^~^~^~^~^~^~^~^~^~^~^~^~^~^~^~^~^~^~^~^~^~^~^~^~^~^~^")
    print(f"Spindle events written to: {db_path}")
    try:
        # The reject set must match the detection call above: it is part of
        # the analysed_time key, so a mismatch divides by a different amount of
        # recording time.
        density_df = event_density(
            db_path, event_type='spindle', method=test_method,
            stage=test_stages, subject=_cli.subject,
            reject_types=reject_types)
        print("Spindle density (events per minute of artefact-free in-stage time):")
        print(format_density_table(density_df))
    except (ValueError, FileNotFoundError) as e:
        print(f"Spindle density unavailable: {e}")
    print("ALL DONE")
    print("~^~^~^~^~^~^~^~^~^~^~^~^~^~^~^~^~^~^~^~^~^~^~^~^~^~^~^~^~^~^~^~^")
else:
    # Legacy path: the per-channel JSON written above is aggregated into CSVs
    # and imported. file_pattern must use the same band token the detector used.
    file_pattern = f"spindles_{test_method}_{freq_range}_{stages_str}"

    param2CSV = event_processor.export_spindle_parameters_to_csv(
        json_input   = out_dir,
        csv_file     = os.path.join(out_dir, f'spindle_parameters_{test_method}_{freq_range}_{stages_str}.csv'),
        file_pattern = file_pattern  # Pattern to match JSON files
    )

    # Pass the same reject set the detection call used. The density
    # denominator is the recording time the detector actually analysed, so a
    # mismatch here (detection kept a type, the denominator subtracts it)
    # biases every density.
    density2CSV = event_processor.export_spindle_density_to_csv(
        json_input       = out_dir,
        csv_file         = os.path.join(out_dir, f'spindle_density_{test_method}_{freq_range}_{stages_str}.csv'),
        stage            = test_stages,
        file_pattern     = file_pattern,
        reject_types     = reject_types
    )

    csv2db = event_processor.import_parameters_csv_to_database(
        csv_file     = os.path.join(out_dir, f'spindle_parameters_{test_method}_{freq_range}_{stages_str}.csv'),
        db_path      = db_path,
        event_type   = 'spindle',
        method       = test_method
        )

    print("~^~^~^~^~^~^~^~^~^~^~^~^~^~^~^~^~^~^~^~^~^~^~^~^~^~^~^~^~^~^~^~^")
    print(f"Spindle parameters saved")
    print(f"Spindle density saved")
    print(f"ALL DONE (legacy JSON+CSV path)")
    print("~^~^~^~^~^~^~^~^~^~^~^~^~^~^~^~^~^~^~^~^~^~^~^~^~^~^~^~^~^~^~^~^")
