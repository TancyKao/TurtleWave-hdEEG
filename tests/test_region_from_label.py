#!/usr/bin/env python3
"""``turtlewave_hdEEG.utils.region_from_label`` maps 10-20 / 10-5 labels to regions.

The table is acceptance criterion 1 of ``_scratch/design/compumedics-channels-spec.md``
section 3: every label must map to exactly the region listed. Criterion 2
(counts over the 257 EEG channels of the reference Compumedics file) runs when
that file is reachable and is skipped, with a message, when it is not.

Run standalone: ``python tests/test_region_from_label.py``.
"""

import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))

from turtlewave_hdEEG.utils import (region_from_label, region_map,  # noqa: E402
                                   detect_montage)

TABLE = {
    'frontal': ['Fp1', 'Fpz', 'FP1h', 'AFp3', 'AF7', 'AFz', 'AFF5h', 'F3', 'Fz', 'F11',
                'F9h', 'FFC3h', 'FFCz'],
    'central': ['FC3', 'FCz', 'FC5h', 'FCC3h', 'FCCz', 'C3', 'Cz', 'C5h', 'CCP5h', 'CP5',
                'CPz', 'CP1h'],
    'parietal': ['CPP3h', 'CPPz', 'P3', 'Pz', 'P9', 'PPO1h', 'PPOz', 'PO3', 'POz', 'PO9',
                 'PO10h'],
    'occipital': ['POO1', 'POOz', 'POO9h', 'O1', 'Oz', 'O1h', 'Iz', 'OCb1h', 'OCB1', 'OCb2'],
    'temporal': ['T7', 'T8h', 'FT9', 'FT11', 'FT7h', 'FFT7h', 'FFt9h', 'FTT9h', 'TTP7h',
                 'TP7', 'TP8h', 'TPP9h'],
    'neck': ['Cb1', 'Cb2', 'Cbz'],
    'other': ['M1', 'M2', 'A1', 'REF', 'Nz', 'E12', 'ECG', 'VEOG', 'EMGChin', 'do_not_use1',
              'SpO2_OSat', '', None],
}

BIPOLAR = {'EEG C3-M2': 'central', 'C4-A1': 'central'}

REFERENCE_FILE = ('/Volumes/Tancy_storage/Z_drug/sub-02dg/ses-1/'
                  'sub-02dg_ses-1_task-psg_run-1_desc-clean_eeg.set')
REFERENCE_COUNTS = {'frontal': 67, 'central': 64, 'parietal': 58, 'temporal': 44,
                    'occipital': 18, 'neck': 3, 'other': 3}


def test_label_table():
    """Every label in the spec table maps to its region."""
    print("\n1. Spec table (acceptance criterion 1):")
    n = 0
    for region, labels in TABLE.items():
        wrong = [(lab, region_from_label(lab)) for lab in labels
                 if region_from_label(lab) != region]
        assert not wrong, f"expected {region}, got {wrong}"
        n += len(labels)
        print(f"   [ok] {region}: {len(labels)} labels")
    for lab, region in BIPOLAR.items():
        assert region_from_label(lab) == region, (lab, region_from_label(lab))
    print(f"   [ok] EDF-style bipolar names {list(BIPOLAR)} read as their first electrode")
    print(f"   [ok] {n + len(BIPOLAR)} labels in total")


def test_parsing_rules():
    """Case, whitespace, prefix stripping and lookalike names."""
    print("\n2. Parsing rules:")
    same = [('cz', 'central'), ('CZ', 'central'), ('fPz', 'frontal'), ('  Cz  ', 'central'),
            ('eeg cz', 'central'), ('EEG Cz-Ref', 'central'), ('eeg Fz-M1', 'frontal'),
            ('FFt9h', 'temporal'), ('ffc3H', 'frontal'), ('Cz-', 'central')]
    for lab, region in same:
        assert region_from_label(lab) == region, (lab, region_from_label(lab), region)
    print(f"   [ok] {len(same)} spelling variants")

    other = ['EEG', 'EEG ', 'Z', 'C', 'Cz1x', 'C3a', '12', 'E1', 'E257', 'VREF', 'ECG_2',
             'BodyPosition_2', 'Chin1', 'Snore', 'Abdomen', 'Thorax', 'Flow', 'Pulse',
             'SpO2', 'M1h', 'A2', 'Nz']
    for lab in other:
        assert region_from_label(lab) == 'other', (lab, region_from_label(lab))
    print(f"   [ok] {len(other)} non-scalp / unparseable labels -> other")

    # non-string input is coerced, not fatal
    assert region_from_label(3) == 'other'
    print("   [ok] non-string input -> other")

    # only the vocabulary the review GUI uses ever comes back
    vocab = {'frontal', 'central', 'parietal', 'temporal', 'occipital', 'neck', 'other'}
    for labels in TABLE.values():
        assert {region_from_label(l) for l in labels} <= vocab
    print("   [ok] results stay within the seven-region vocabulary")


def test_reference_file_counts():
    """Criterion 2: the 257 EEG-typed labels of the reference file."""
    print("\n3. Reference file counts (acceptance criterion 2):")
    if not os.path.exists(REFERENCE_FILE):
        print(f"   [skip] {REFERENCE_FILE} is not reachable")
        return
    from turtlewave_hdEEG.eeglab_io import read_eeglab_channel_info
    info = read_eeglab_channel_info(REFERENCE_FILE)
    eeg = [lab for lab, typ in zip(info['labels'], info['types']) if typ == 'EEG']
    assert len(eeg) == 257, len(eeg)
    counts = {}
    others = []
    for lab in eeg:
        region = region_from_label(lab)
        counts[region] = counts.get(region, 0) + 1
        if region == 'other':
            others.append(lab)
    assert counts == REFERENCE_COUNTS, (counts, REFERENCE_COUNTS)
    assert sorted(others) == ['M1', 'M2', 'REF'], others
    print(f"   [ok] {counts}; other = {sorted(others)}")


EGI256 = [f'E{n}' for n in range(1, 257)]

#: Region counts over E1..E256 of the built-in HydroCel GSN 256 table
#: (generator ``_scratch/egi256_regions/make_egi256_regions.py``).
EGI256_COUNTS = {'frontal': 41, 'central': 63, 'parietal': 34, 'temporal': 22,
                 'occipital': 12, 'other': 84}

#: Face, cheek and neck sites below the T9/T10/P9/P10 ring.
EGI256_BELOW_RING = [
    67, 73, 82, 91, 92, 93, 94, 102, 103, 104, 105, 111, 112, 113, 114, 120,
    121, 122, 123, 133, 134, 135, 136, 145, 146, 147, 148, 156, 157, 158, 165,
    166, 167, 168, 174, 175, 176, 177, 187, 188, 189, 190, 199, 200, 201, 208,
    209, 216, 217, 218, 219, 225, 226, 227, 228, 229, 230, 231, 232, 233, 234,
    235, 236, 237, 238, 239, 240, 241, 242, 243, 244, 245, 246, 247, 248, 249,
    250, 251, 252, 253, 254, 255, 256]


def test_egi256_region_map():
    """HydroCel GSN 256 table, net detection and the 10-20 fallback."""
    print("\n4. EGI HydroCel GSN 256 region map:")
    reg = region_map(EGI256)
    assert detect_montage(EGI256) == 'egi256'
    spots = {'E21': 'frontal', 'E36': 'frontal', 'E224': 'frontal',
             'E59': 'central', 'E183': 'central', 'E101': 'parietal',
             'E116': 'occipital', 'E126': 'occipital', 'E150': 'occipital',
             'E69': 'temporal', 'E202': 'temporal', 'E68': 'temporal',
             'E106': 'parietal', 'E169': 'parietal',
             'E31': 'other', 'E94': 'other', 'E190': 'other',      # Nz, M1, M2
             'E241': 'other', 'E256': 'other', 'E145': 'other',    # face/neck
             'E147': 'other', 'E67': 'other', 'E252': 'other'}     # FT9, F9
    wrong = {k: (reg[k], v) for k, v in spots.items() if reg[k] != v}
    assert not wrong, wrong
    print(f"   [ok] {len(spots)} spot checks (Fz F3 F4 C3 C4 Pz O1 Oz O2 T3 "
          f"T4 T9 P9 P10; Nz M1 M2; face/neck)")
    counts = {}
    for r in reg.values():
        counts[r] = counts.get(r, 0) + 1
    assert counts == EGI256_COUNTS, counts
    below = sorted(int(c[1:]) for c, r in reg.items()
                   if r == 'other' and c not in ('E31', 'E94', 'E190'))
    assert below == sorted(set(EGI256_BELOW_RING) - {94, 190}), below
    print(f"   [ok] counts over E1..E256: {counts}")
    # E257 (vertex reference, Cz) and odd spellings
    assert region_map(EGI256 + ['E257'])['E257'] == 'central'
    alt = region_map(['EEG E21', 'e59-E257', 'E200', 'VREF', 'ECG'])
    assert alt == {'EEG E21': 'frontal', 'e59-E257': 'central',
                   'E200': 'other', 'VREF': 'other', 'ECG': 'other'}, alt
    print("   [ok] E257 central; 'EEG ' prefix, bipolar and case handled")
    # 128-channel net: same labels, different positions -> not mapped
    egi128 = [f'E{n}' for n in range(1, 130)]
    assert detect_montage(egi128) == 'egi_unknown'
    assert set(region_map(egi128).values()) == {'other'}
    assert detect_montage([f'E{n}' for n in range(1, 66)]) == 'egi_unknown'
    assert detect_montage(['E1', 'E300']) == 'egi_unknown'
    print("   [ok] EGI 64/128 nets (max E<n> <= 129) and E>257 stay 'other'")
    # forcing, and 10-20 sets unchanged
    assert region_map(['E21'], montage='egi256') == {'E21': 'frontal'}
    assert region_map(['E21'])['E21'] == 'other'
    assert region_map(EGI256, montage='10-20')['E21'] == 'other'
    named = [lab for labs in TABLE.values() for lab in labs
             if lab and lab != 'E12']
    assert detect_montage(named) is None
    assert region_map(named) == {lab: region_from_label(lab) for lab in named}
    try:
        region_map(['Cz'], montage='egi128')
        raise AssertionError("unknown montage accepted")
    except ValueError:
        pass
    print("   [ok] montage='egi256' forces, '10-20' and non-EGI sets follow "
          "region_from_label")


def test_recording_channels():
    """The recording's full channel list decides the net (4.8.0 spec 4e)."""
    print("\n5. Montage from the recording's channel list:")
    part = ['E85', 'E110', 'E111']
    # Without the list: unchanged (a few low numbers do not tell the net)
    assert detect_montage(part) == 'egi_unknown'
    assert detect_montage(part, recording_channels=None) == 'egi_unknown'
    assert set(region_map(part).values()) == {'other'}
    print("   [ok] E85/E110/E111 alone: egi_unknown, all 'other' (unchanged)")
    # Spec criterion 4e.1: the 256 list decides; only the scope is mapped
    assert detect_montage(part, recording_channels=EGI256) == 'egi256'
    reg = region_map(part, recording_channels=EGI256)
    assert reg == {'E85': 'central', 'E110': 'parietal', 'E111': 'other'}, reg
    assert reg == {c: region_map(EGI256)[c] for c in part}
    print(f"   [ok] with the 256-channel recording list: {reg}")
    # 129-channel recording: still unknown, falls back to the scope
    egi129 = [f'E{n}' for n in range(1, 130)]
    assert detect_montage(part, recording_channels=egi129) == 'egi_unknown'
    assert set(region_map(part, recording_channels=egi129).values()) == {
        'other'}
    # a scope that tells the net on its own keeps doing so when the list
    # does not (fallback to the scope's channels)
    assert detect_montage(['E21', 'E200'], recording_channels=egi129) \
        == 'egi256'
    assert detect_montage(['E21', 'E200'], recording_channels=['Cz', 'Fz']) \
        == 'egi256'
    print("   [ok] 129-channel recording list: egi_unknown; scope fallback "
          "when the list cannot tell")
    # 10-20 names: list or no list, region_from_label throughout
    named = ['Fz', 'Cz', 'Pz', 'O1', 'T7', 'M1']
    full = named + ['F3', 'F4', 'C3', 'C4', 'P3', 'P4', 'O2', 'T8', 'M2']
    assert detect_montage(named, recording_channels=full) is None
    assert region_map(named, recording_channels=full) == region_map(named) \
        == {lab: region_from_label(lab) for lab in named}
    # an explicit montage still wins over the list
    assert region_map(part, montage='10-20', recording_channels=EGI256) == {
        c: 'other' for c in part}
    print("   [ok] 10-20 names unchanged with a list; explicit montage wins")


if __name__ == "__main__":
    print("TESTING region_from_label")
    print("=========================")
    test_label_table()
    test_parsing_rules()
    test_reference_file_counts()
    test_egi256_region_map()
    test_recording_channels()
    print("\nAll region_from_label tests passed.")
