# Review GUI dark theme at 95782d0

Captured on 2026-12-10 from the unmodified code at commit 95782d0 (version
4.8.0, before the light theme), offscreen, so `tests/test_review_theme.py`
can check that the dark theme still looks exactly as it did (criterion 13.8
of section 13 of the 4.8.0 GUI spec).

- `dark_qss_95782d0.txt`: `eeg_review_gui.DARK_QSS`, byte for byte.
- `dark_palette_95782d0.json`: every colour role in its dark value, in the
  four parts of `frontend/review_theme.PALETTES` (`ui`, `event`, `stage`,
  `alpha`). The 24 original `THEME` keys, `EVT_COLOR` and `STAGE_COLOR` were
  read from the module; every other value was checked against the literal at
  its source line in 95782d0 before it was written.
- `dark_runtime_95782d0.json`: values read off 95782d0's own code: `_heat_bg`
  at several z, the filter-dock swatch style sheets, the checkbox tick image
  colour, the Amp flag and Status cells of `ChannelQCModel`, and the armed
  decision button style.

One role was added by hand after capture: `region_edge` `#c8c864` in
`dark_palette_95782d0.json` (2026-12-10, build-review ruling 3 of section
13). At 95782d0 the current-epoch marker on the strip and the hypnogram was
built without a pen, so pyqtgraph drew its two edge lines in its default
`(200, 200, 100)`, which is `#c8c864`. The light theme needs that pen as a
table role, so the role was written in with the value 95782d0 drew; the
fixture still records what 95782d0 looked like.

Do not regenerate these from newer code: they are the reference.
