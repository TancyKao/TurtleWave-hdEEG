# delta_baseline fixtures (frozen)

This folder holds the state of the library before the DeltaZC delta-wave detector was added. Do not regenerate it from the working tree: the tests compare the current code against these files, so a re-capture from new code would make the comparison meaningless.

| File | What it is | Used by |
|---|---|---|
| `golden_sw_events.json` | Event lists of Massimini2004, AASM/Massimini2004, Ngo2015 and Staresina2015 on the synthetic recording (128 Hz, `polar` normal and opposite). | `test_deltazc_existing_methods_unchanged` |
| `prechange.db` | A database written before the `so_overlap` column existed: one Staresina2015 run and one Moelle2011 spindle run. | `test_deltazc_migration_of_a_prechange_database`, `test_deltazc_legacy_slow_wave_output_is_unchanged` |
| `prechange_snapshot.json` | The `v_event_density` rows and columns, `event_population_summary` per run, and the column list of the legacy slow-wave CSV export. | the same two tests |

## How it was captured

`golden_sw_events.json` and `prechange.db` were captured by `tests/capture_delta_baseline.py` at commit `81de637` and committed in `53b81a4`. Both files are byte-identical to that commit.

`prechange_snapshot.json` was re-captured on 2026-11-19 from the base source, not from the working tree, because the first capture read the CSV banner line (`Wonambi v7.15`) instead of the header row, so `sw_csv_columns` held one wrong entry. The capture now skips the banner. The re-capture used an export of the base commit and the existing `prechange.db`:

```bash
mkdir -p "$SCRATCH/base_tree"
git archive 53b81a4 | tar -x -C "$SCRATCH/base_tree"
cp tests/capture_delta_baseline.py "$SCRATCH/base_tree/tests/"
cd "$SCRATCH/base_tree"
PYTHONPATH=. python tests/capture_delta_baseline.py --snapshot-only \
    --db <repo>/tests/fixtures/delta_baseline/prechange.db \
    --out <repo>/tests/fixtures/delta_baseline \
    --base-sha 81de637fd3713917e513367e2a11c788fbe12464
```

Only `sw_csv_columns` changed. `v_event_density`, `v_event_density_columns`, `event_population_summary` and `base_sha` are equal to the first capture.

Never use `git checkout` to reach the base commit: `git archive` into a scratch folder leaves the working tree and branch alone.
