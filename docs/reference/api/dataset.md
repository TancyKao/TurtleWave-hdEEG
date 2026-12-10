# Dataset API Reference

The Dataset module wraps `wonambi.Dataset`, adding optional memory-mapped
backing for large EEGLAB `.set`/`.fdt` files and reading EEGLAB metadata
(start time, events) out of the underlying `.mat` structure.

Since 4.8.0 a lone `EEG.event` in an older-format (non-HDF5) `.set` is read like a
list of one. Before, it was dropped: a single `boundary` was not masked as
`Artefact` or used as a `DeltaZC` cut, the recording start date was not read, and
with `etc.stages` and a boundary that removed data the scoring came out all
`Unknown`. See
[Upgrade to 4.8.0](../../how-to/upgrade-to-4.8.0.md#regenerate-files-from-older-format-set-recordings).

::: turtlewave_hdEEG.dataset
    options:
      show_root_heading: true
      show_source: true
      heading_level: 2
