#!/usr/bin/env python3
"""Headless checks: the review GUI's light theme (4.8.0).

Acceptance criteria 13.1 to 13.13 and 13.15 of section 13 of
``_scratch/gui_spec_4_8_0.md`` (light by default, dark as the option,
``review/theme`` read at start-up, dark exactly as at 95782d0). Criteria
13.17 to 13.22 need a real display. 13.14 (speed) and 13.16 (no diff
outside the review GUI against 95782d0) are checked once on the change,
not here: this file reads only the repository's own files, runs no child
process and needs no git history.

A synthetic two-channel recording (EDF) with a spindle database built from
``review_population_fixture`` and a DeltaZC database detected by the library
is written to a temporary folder; nothing else is read or written.
``tests/fixtures/review_theme/`` holds what 95782d0 drew in dark (the style
sheet, the colour table and a few values read off its widgets).

Run with:
    QT_QPA_PLATFORM=offscreen python tests/test_review_theme.py
"""
import contextlib
import hashlib
import io
import itertools
import json
import os
import re
import shutil
import sys
import tempfile

for _stream in (sys.stdout, sys.stderr):
    if hasattr(_stream, 'reconfigure'):
        _stream.reconfigure(errors='replace')

REAL_STDOUT = sys.stdout
FAILURES = []
CHECKS = [0]


def say(*a):
    print(*a, file=REAL_STDOUT, flush=True)


def check(item, label, ok, detail=""):
    CHECKS[0] += 1
    say(f"  [{'PASS' if ok else 'FAIL'}] ({item}) {label}"
        + (f"  -> {detail}" if detail else ""))
    if not ok:
        FAILURES.append(f"({item}) {label}: {detail}")


os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')
# this file sets review/theme itself; a theme from the environment would
# change what an "empty store" means
os.environ.pop('TW_REVIEW_THEME', None)
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
sys.path.insert(0, HERE)
FIX = os.path.join(HERE, 'fixtures', 'review_theme')

with contextlib.redirect_stdout(io.StringIO()):
    import test_turtlewave as tt                              # noqa: E402
import gui_settings_guard                                    # noqa: E402
gui_settings_guard.isolate()     # before any frontend import

import numpy as np                                            # noqa: E402
from PyQt5 import QtWidgets, QtCore, QtGui                   # noqa: E402
from PyQt5.QtCore import Qt                                   # noqa: E402
import frontend.eeg_review_gui as rg                          # noqa: E402
from frontend import review_theme as th                       # noqa: E402
from frontend import event_review as er                       # noqa: E402
import review_population_fixture as fx                        # noqa: E402

pg = rg.pg
KEY = er.THEME_SETTING_KEY

say("=" * 78)
say("Headless: review GUI light theme (4.8.0 spec, section 13)")
say("=" * 78)

check('import', "the light palette is active at import",
      th.active() == 'light' and rg.THEME is th.THEME
      and rg.THEME == th.PALETTES['light']['ui'], th.active())

app = QtWidgets.QApplication.instance() or QtWidgets.QApplication(sys.argv)
app.setStyle('Fusion')
TMP = tempfile.mkdtemp(prefix='tw_theme_')
_BOXES = []
for _name in ('information', 'warning', 'critical'):
    setattr(QtWidgets.QMessageBox, _name, staticmethod(
        lambda *a, **k: _BOXES.append(a[1:3]) or QtWidgets.QMessageBox.Ok))
QtWidgets.QMessageBox.question = staticmethod(
    lambda *a, **k: QtWidgets.QMessageBox.No)


def settings():
    return rg._review_settings()


def start(theme=None):
    """What main() does before it builds the window: the saved theme, then
    the application style sheet."""
    name = rg.apply_theme_from_settings()
    app.setStyleSheet(rg.app_qss() + rg.checkbox_mark_qss())
    return name


# ---------------------------------------------------------------------------
# Synthetic recording and databases
# ---------------------------------------------------------------------------
FS = 128.0
STAGES = ('NREM2', 'NREM3') * 3                 # 180 s
CH = ['Cz', 'Fz']
rng = np.random.default_rng(13)
SDB = os.path.join(TMP, 'spindles.db')
con = fx.open_schema(SDB)
fx.add_run(con, 'run-theme')
starts = {}
for ch in CH:
    rows, info = fx.make_rows(ch, 20, 'run-theme', rng, t0=5.0)
    fx.insert_rows(con, rows)
    starts[ch] = list(zip(info['starts'], info['dur']))
con.commit()
con.close()
t = np.arange(int(30 * len(STAGES) * FS)) / FS
sigs = {}
for i, ch in enumerate(CH):
    x = tt._dz_so_and_delta(FS, 30.0 * len(STAGES), seed=50 + i) * 0.6
    for s0, d in starts[ch]:
        m = (t >= s0) & (t < s0 + d)
        x[m] += 25.0 * np.sin(np.pi * (t[m] - s0) / d) ** 2 \
            * np.sin(2 * np.pi * 11.0 * t[m])
    sigs[ch] = x
dataset, annot = tt._dz_edf(TMP, sigs, FS, STAGES, name='sub-fx')
EDF = os.path.join(TMP, 'sub-fx.edf')
with contextlib.redirect_stdout(io.StringIO()):
    tt._dz_run(dataset, annot, os.path.join(TMP, 'delta'),
               method='DeltaZC-P75', chan=CH)
DDB = os.path.join(TMP, 'delta', 'neural_events.db')


def pick(path):
    QtWidgets.QFileDialog.getOpenFileName = staticmethod(
        lambda *a, **k: (path, ''))


def open_window(db=None, evt='spindle', eeg=True):
    w = rg.EventReviewGUI()
    w.resize(1400, 900)
    w._ask_reviewer_name = lambda prefill: ('TK', True)
    w.set_reviewer_name('TK')
    w.show()
    app.processEvents()
    if db:
        pick(db)
        w.open_database()
        app.processEvents()
        if eeg:
            w.load_eeg_file(EDF)
            app.processEvents()
        w.qc_widget.evt_combo.setCurrentText(evt)
        app.processEvents()
        w.wait_population()
        app.processEvents()
    return w


def drill(w, ch='Cz'):
    w.on_qc_drill(ch, switch_tab=True)
    app.processEvents()
    ep = w.epochs_panel
    ep.physio.set_channels({'eog': ['Fz']})    # draws Fz as an EOG row
    ep.physio.set_open(True)
    ep.neighbours.set_open(True)
    w.on_qc_drill(ch, switch_tab=True)
    for _ in range(5):
        app.processEvents()
    return ep


def bg(pw):
    return pw.backgroundBrush().color().name()


def named_plots(w):
    ep = w.epochs_panel
    out = {'raw': ep.raw_plot, 'filtered': ep.filt_plot, 'strip': ep.plot,
           'ticker': ep.ticker, 'neighbours': ep.neighbours.plot,
           'topography': w.detail_dock_w.topo}
    for i, (_k, c, pw) in enumerate(ep.physio.rows):
        out[f'physiology {c}'] = pw
    return out


def all_plot_bgs(w):
    return {id(p): bg(p) for p in w.findChildren(pg.PlotWidget)}


def rgba_of(c):
    return (c.red(), c.green(), c.blue(), c.alpha())


def close(w):
    w.close()
    w.deleteLater()
    app.processEvents()


# ===========================================================================
# 13.7, 13.9 to 13.12: the table itself
# ===========================================================================
say("\n-- the colour table (13.7, 13.9 to 13.12) --")
P = th.PALETTES
shape = (set(P) == {'light', 'dark'}
         and all(set(P['light'][k]) == set(P['dark'][k])
                 for k in ('ui', 'event', 'stage', 'alpha'))
         and set(P['light']) == set(P['dark'])
         == {'ui', 'event', 'stage', 'alpha'})
hexes = all(re.fullmatch(r'#[0-9a-f]{6}', v) for name in P
            for part in ('ui', 'event', 'stage')
            for v in P[name][part].values())
alphas = all(isinstance(v, int) and not isinstance(v, bool) and 0 <= v <= 255
             for name in P for v in P[name]['alpha'].values())
kinds = set(er.KIND_ORDER) | {er.event_kind('slow_wave', 'DeltaZC-P75'),
                              er.event_kind('spindle', 'Moelle2011')}
check('13.7', "both palettes have the same keys in ui, event, stage and "
      "alpha; colours are #rrggbb, alphas ints 0-255; EVT_COLOR covers every "
      "kind", shape and hexes and alphas and kinds <= set(rg.EVT_COLOR)
      and all(kinds <= set(P[n]['event']) for n in P),
      repr((shape, hexes, alphas, sorted(kinds))))

RULE1 = re.compile(
    r"#[0-9a-fA-F]{6}\b|#[0-9a-fA-F]{3}\b|rgba?\(|QColor\(\s*[0-9]"
    r"|mkPen\(\s*\(?\s*[0-9]|mkBrush\(\s*\(?\s*[0-9]"
    r"|(brush|color|fill|pen)\s*=\s*\(\s*[0-9]|mkPen\(\s*'[a-z]'"
    r"|\bwhite\b|\bblack\b|Qt\.(white|black|gray|darkGray|lightGray|red)\b")
hits = []
for name in ('eeg_review_gui.py', 'review_sample_widgets.py',
             'sample_review.py', 'event_review.py', 'channel_types.py'):
    with open(os.path.join(ROOT, 'frontend', name), encoding='utf-8') as fh:
        for n, line in enumerate(fh, 1):
            if RULE1.search(line):
                hits.append(f"{name}:{n}: {line.strip()[:70]}")
check('13.9', "no colour literal outside review_theme.py (the Rule 1 grep "
      "finds nothing in the five files)", not hits, '\n      '.join(hits))

L, D = P['light'], P['dark']
cr = th.contrast_ratio
low = []


def need(fg_roles, bg_roles, floor, pal=L):
    for f in fg_roles:
        for b in bg_roles:
            fg = pal['event'][f] if f in pal['event'] else pal['ui'][f]
            r = cr(fg, pal['ui'][b])
            if r < floor:
                low.append(f"{f} on {b}: {r:.2f} < {floor}")


TEXTS = ('text', 'text_2', 'text_3', 'text_caption', 'text_label',
         'text_value', 'accent', 'link', 'ok', 'warn', 'bad', 'outlier_text',
         'danger_text', 'warn_note')
need(TEXTS, ('bg_window', 'bg_panel', 'bg_sub', 'bg_row', 'bg_row_alt',
             'bg_row_sel', 'bg_input'), 4.5)
need(('text', 'text_2', 'text_3'), ('bg_titlebar',), 4.5)
need(('text',), ('accent_soft', 'checked_hover', 'flag_hard_bg',
                 'flag_soft_bg', 'flag_dead_bg'), 4.5)
need(('bad',), ('flag_hard_bg', 'excluded_row_bg'), 4.5)
need(('warn',), ('flag_soft_bg',), 4.5)
need(('flag_dead_fg',), ('flag_dead_bg',), 4.5)
need(('primary_text',), ('primary_top', 'primary_bottom'), 4.5)
need(('check_mark',), ('accent',), 4.5)
need(('border_strong',), ('bg_window', 'bg_panel', 'bg_input'), 3)
need(('trace_raw', 'trace_other', 'plot_axis', 'plot_title', 'cursor',
      'region_edge', 'excluded', 'hypno_line', 'plot_placeholder', 'ok',
      'warn', 'bad', 'accent') + tuple(L['event']), ('plot_bg',), 3)
need(tuple(L['event']), ('bg_panel',), 3)
check('13.10', "light contrast: every listed pair meets its floor "
      f"(contrast_ratio('#000000', '#ffffff') = {cr('#000000', '#ffffff')})",
      not low and cr('#000000', '#ffffff') == 21.0
      and er.contrast_ratio is th.contrast_ratio, '; '.join(low))


def blend(colour, a, onto):
    c, b = th.hex_rgb(colour), th.hex_rgb(onto)
    return tuple(round(b[i] + (c[i] - b[i]) * a / 255) for i in range(3))


FILL_ROLE = {'band_unreviewed': 'text_3', 'band_outlier': 'bad',
             'band_outlier_edge': 'bad', 'band_accept': 'ok',
             'band_reject': 'text_3', 'band_unsure': 'warn',
             'brush_fill': 'accent', 'current_epoch': 'current_epoch',
             'excluded_strip': 'excluded_strip', 'excluded_hatch': 'excluded'}
fills = {}
for k, role in FILL_ROLE.items():
    c_l = cr(blend(L['ui'][role], L['alpha'][k], '#ffffff'), '#ffffff')
    c_d = cr(blend(D['ui'][role], D['alpha'][k], '#0a0a0a'), '#0a0a0a')
    fills[k] = (round(c_l, 3), round(c_d, 3))
check('13.11', "fill strength: each light fill on #ffffff is within 0.02 of "
      "the dark fill on #0a0a0a (contrast ratio)",
      set(FILL_ROLE) == set(L['alpha']) - {'plot_label_bg',
                                            'physio_selection'}
      and all(abs(a - b) <= 0.02 for a, b in fills.values()), repr(fills))

# Machado, Oliveira & Fernandes 2009, severity 1.0, on linear RGB
MACHADO = {
    'protan': ((0.152286, 1.052583, -0.204868),
               (0.114503, 0.786281, 0.099216),
               (-0.003882, -0.048116, 1.051998)),
    'deutan': ((0.367322, 0.860646, -0.227968),
               (0.280085, 0.672501, 0.047413),
               (-0.011820, 0.042940, 0.968881)),
}


def _linear(colour):
    out = []
    for c in th.hex_rgb(colour):
        c /= 255.0
        out.append(c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4)
    return out


def _oklab(rgb):
    r, g, b = rgb
    lm = (0.4122214708 * r + 0.5363325363 * g + 0.0514459929 * b,
          0.2119034982 * r + 0.6806995451 * g + 0.1073969566 * b,
          0.0883024619 * r + 0.2817188376 * g + 0.6299787005 * b)
    l_, m_, s_ = (v ** (1.0 / 3.0) for v in lm)
    return (0.2104542553 * l_ + 0.7936177850 * m_ - 0.0040720468 * s_,
            1.9779984951 * l_ - 2.4285922050 * m_ + 0.4505937099 * s_,
            0.0259040371 * l_ + 0.7827717662 * m_ - 0.8086757660 * s_)


def _simulate(rgb, kind):
    if kind is None:
        return rgb
    m = MACHADO[kind]
    return [min(1.0, max(0.0, sum(m[i][j] * rgb[j] for j in range(3))))
            for i in range(3)]


def delta_e(c1, c2, kind=None):
    a = _oklab(_simulate(_linear(c1), kind))
    b = _oklab(_simulate(_linear(c2), kind))
    return 100.0 * sum((x - y) ** 2 for x, y in zip(a, b)) ** 0.5


pairs = {}
for (k1, c1), (k2, c2) in itertools.combinations(L['event'].items(), 2):
    pairs[f"{k1}/{k2}"] = (delta_e(c1, c2),
                           min(delta_e(c1, c2, 'protan'),
                               delta_e(c1, c2, 'deutan')))
worst_n = min(pairs.items(), key=lambda kv: kv[1][0])
worst_c = min(pairs.items(), key=lambda kv: kv[1][1])
check('13.12', "light event colours: OKLab deltaE x 100 >= 14 normal and >= 7 "
      "under the worse of protan / deutan for every pair "
      f"(closest: {worst_n[0]} {worst_n[1][0]:.1f}, {worst_c[0]} "
      f"{worst_c[1][1]:.1f}; spec table 14.3 and 7.0)",
      len(pairs) == 10 and all(n >= 14 and c >= 7 for n, c in pairs.values())
      and round(pairs['pac/delta_wave'][0], 1) == 14.4
      and round(pairs['pac/delta_wave'][1], 1) == 7.0
      and round(pairs['slow_wave/delta_wave'][0], 1) == 14.3,
      repr({k: (round(a, 1), round(b, 1)) for k, (a, b) in pairs.items()}))

# ===========================================================================
# 13.1 to 13.3: the setting
# ===========================================================================
say("\n-- the setting (13.1 to 13.3) --")
settings().remove(KEY)
name = start()
win = open_window(SDB)
ep = drill(win)
plots = named_plots(win)
bgs = {k: bg(p) for k, p in plots.items()}
check('13.1', "empty store: light; the live dicts are the light palette; "
      "the style sheet and pyqtgraph's options are light; raw, filtered, "
      "strip, ticker, Neighbours, physiology and topography plots are white",
      name == 'light' and th.THEME == L['ui'] and th.EVT_COLOR == L['event']
      and th.STAGE_COLOR == L['stage'] and th.ALPHA == L['alpha']
      and 'background: #eceef1' in rg.app_qss()
      and pg.getConfigOption('background') == '#ffffff'
      and pg.getConfigOption('foreground') == L['ui']['plot_title']
      and any(k.startswith('physiology') for k in bgs)
      and set(bgs.values()) == {'#ffffff'}
      and set(all_plot_bgs(win).values()) == {'#ffffff'},
      repr(bgs))
LIGHT_RAW_PEN = ep._raw_curve.opts['pen'].color().name() \
    if ep._raw_curve is not None else None
check('13.1b', "light: the raw trace is drawn in trace_raw and the filtered "
      "trace in the spindle colour",
      LIGHT_RAW_PEN == L['ui']['trace_raw']
      and ep._filt_curve.opts['pen'].color().name() == L['event']['spindle'],
      repr(LIGHT_RAW_PEN))


def marker_edges(ep):
    """Pen colours of the current-epoch marker's two edge lines, on the
    strip and on the hypnogram."""
    return {'strip': [ln.pen.color().name() for ln in ep._ov_marker.lines],
            'hypnogram': [ln.pen.color().name()
                          for ln in ep._hypno_marker.lines]}


STRIP_SEEN = {'light': (ep.strip_legend.text(), marker_edges(ep))}
close(win)

settings().setValue('review/neighbours_open', True)
settings().setValue('review/pool_threshold', 0.8)
settings().remove(KEY)
name2 = start()
w2 = open_window(SDB)
close(w2)
settings().sync()
check('13.2', "existing user (other review/ keys, no review/theme): light, "
      "and opening and closing the window writes no review/theme",
      name2 == 'light' and not settings().contains(KEY)
      and settings().contains('review/neighbours_open'),
      repr(settings().allKeys()))
bad = []
for value in ('blue', '', 'Dark'):
    settings().setValue(KEY, value)
    got = rg.apply_theme_from_settings()
    stored = settings().value(KEY)
    if got != 'light' or stored != value or th.THEME != L['ui']:
        bad.append((value, got, stored))
check('13.3', "review/theme 'blue', '' and 'Dark' give light with no error "
      "and are left as stored", not bad, repr(bad))

# ===========================================================================
# 13.4 to 13.6: the menu
# ===========================================================================
say("\n-- the View menu (13.4 to 13.6) --")


def view_actions(w):
    for m in w.menuBar().findChildren(QtWidgets.QMenu):
        if m.title().replace('&', '') == 'View':
            return m.actions()
    return []


settings().remove(KEY)
start()
win = open_window(SDB)
drill(win)
acts = view_actions(win)
texts = [a.text() for a in acts]
i_topo = texts.index('Topography & detail dock') \
    if 'Topography & detail dock' in texts else -1
la, da = win.theme_actions['light'], win.theme_actions['dark']
menu_ok = (i_topo >= 0 and acts[i_topo + 1].isSeparator()
           and acts[i_topo + 2] is la and acts[i_topo + 3] is da
           and la.text() == er.THEME_LIGHT_ACTION == 'Light theme'
           and da.text() == er.THEME_DARK_ACTION == 'Dark theme'
           and la.isCheckable() and da.isCheckable()
           and la.actionGroup() is da.actionGroup() is not None
           and la.actionGroup().isExclusive()
           and la.statusTip() == da.statusTip() == er.THEME_ACTION_TIP
           == 'Colours of the review GUI. A change applies the next time '
              'you open it.'
           and la.isChecked() and not da.isChecked())
settings().setValue(KEY, 'dark')
w_d = rg.EventReviewGUI()
dark_ticked = (w_d.theme_actions['dark'].isChecked()
               and not w_d.theme_actions['light'].isChecked())
close(w_d)
settings().remove(KEY)
check('13.4', "View: separator, then 'Light theme' and 'Dark theme', "
      "checkable, exclusive, with the status tip; light ticked with no "
      "value, dark ticked with 'dark' saved", menu_ok and dark_ticked,
      repr(texts))

before = (dict(th.THEME), app.styleSheet(), all_plot_bgs(win))
da.trigger()
app.processEvents()
st_dark = (settings().value(KEY), da.isChecked(), la.isChecked(),
           win.status_bar.currentMessage())
after_dark = (dict(th.THEME), app.styleSheet(), all_plot_bgs(win))
la.trigger()
app.processEvents()
st_light = (settings().value(KEY), la.isChecked(), da.isChecked(),
            win.status_bar.currentMessage())
after_light = (dict(th.THEME), app.styleSheet(), all_plot_bgs(win))
check('13.5', "Dark theme stores 'dark', ticks it and says it applies next "
      "time; Light theme then stores 'light' and says it is in use; THEME, "
      "the style sheet and every plot background are unchanged throughout",
      st_dark == ('dark', True, False, 'The dark theme applies the next time '
                  'you open the review GUI.')
      and st_light == ('light', True, False, 'The light theme is in use.')
      and before == after_dark == after_light
      and set(before[2].values()) == {'#ffffff'},
      repr((st_dark, st_light)))
da.trigger()                      # 13.6 starts from 13.5's Dark theme
app.processEvents()
close(win)
name = start()
win = open_window(SDB)
drill(win)
check('13.6', "after Dark theme, a fresh apply_theme_from_settings() gives "
      "dark and a window built then has #0a0a0a plots",
      name == 'dark' and th.THEME == D['ui'] and th.ALPHA == D['alpha']
      and set(all_plot_bgs(win).values()) == {'#0a0a0a'}
      and win.theme_actions['dark'].isChecked(),
      repr(set(all_plot_bgs(win).values())))
close(win)

# ===========================================================================
# 13.8: dark is today
# ===========================================================================
say("\n-- dark is 95782d0 (13.8) --")
#: "Dark (today)" column of the spec's tables, frozen
DARK_95782D0 = {
    'ui': {
        'bg_window': '#3a3a3a', 'bg_titlebar': '#2d2d2d',
        'bg_menubar': '#353535', 'bg_toolbar': '#3a3a3a',
        'bg_panel': '#424242', 'bg_sub': '#4a4a4a', 'bg_row': '#404040',
        'bg_row_alt': '#454545', 'bg_row_hover': '#525252',
        'bg_row_sel': '#2f4d77', 'border': '#1f1f1f',
        'border_strong': '#5a5a5a', 'text': '#e5e5e5', 'text_2': '#b8b8b8',
        'text_3': '#888888', 'accent': '#5a8fce', 'accent_soft': '#2c4666',
        'ok': '#69b35d', 'warn': '#e0a334', 'bad': '#e0533f',
        'dead': '#888888', 'plot_bg': '#0a0a0a', 'plot_axis': '#888888',
        'plot_grid': '#1f1f1f', 'bg_menu_hover': '#4a4a4a',
        'bg_input': '#2a2a2a', 'scroll_handle': '#5a5a5a',
        'button_top': '#545454', 'button_bottom': '#3e3e3e',
        'button_hover_top': '#5e5e5e', 'button_hover_bottom': '#484848',
        'primary_top': '#3d6fa8', 'primary_bottom': '#2a5489',
        'primary_border': '#4477b3', 'primary_text': '#ffffff',
        'danger_text': '#f0a59a', 'checked_hover': '#36557d',
        'check_mark': '#e5e5e5', 'text_caption': '#6b7585',
        'text_label': '#9ba6b5', 'text_value': '#d6dee8',
        'text_strong': '#e7eef7', 'divider': '#3a4250',
        'status_divider': '#262d39', 'pill_bg': '#131821',
        'led_on': '#3fb950', 'led_off': '#6b7585', 'warn_note': '#d29922',
        'outlier_text': '#f85149', 'link': '#5a8fce', 'redetect': '#5a8fce',
        'flag_hard_bg': '#4a2326', 'flag_soft_bg': '#48391c',
        'flag_dead_bg': '#282c34', 'flag_dead_fg': '#9ba6b5',
        'excluded_row_bg': '#302224', 'heat_red': '#f85149',
        'heat_amber': '#d29922', 'heat_blue': '#5874a0',
        'heat_blend_bg': '#0b0e13', 'trace_raw': '#9ba6b5',
        'trace_other': '#b8b8b8', 'cursor': '#ffffff',
        'region_edge': '#c8c864',
        'current_epoch': '#58a6ff', 'excluded': '#a371f7',
        'excluded_strip': '#a771f7', 'hypno_line': '#78a0c8',
        'plot_label_bg': '#0a0a0a', 'plot_placeholder': '#787878',
        'plot_title': '#969696', 'topo_dot': '#141414'},
    'event': {'slow_wave': '#5fd3a4', 'spindle': '#f0b056',
              'k_complex': '#d680e0', 'pac': '#a78bfa',
              'delta_wave': '#9ad0ec'},
    'stage': {'Wake': '#5d6776', 'W': '#5d6776', 'N1': '#58a6ff',
              'NREM1': '#58a6ff', 'Stage1': '#58a6ff', 'N2': '#5fd3a4',
              'NREM2': '#5fd3a4', 'Stage2': '#5fd3a4', 'N3': '#3fb950',
              'NREM3': '#3fb950', 'Stage3': '#3fb950', 'REM': '#d680e0'},
    'alpha': {'band_unreviewed': 30, 'band_outlier': 46,
              'band_outlier_edge': 140, 'band_accept': 40, 'band_reject': 20,
              'band_unsure': 40, 'brush_fill': 50, 'current_epoch': 70,
              'excluded_strip': 60, 'excluded_hatch': 90,
              'plot_label_bg': 200, 'physio_selection': 160},
}
with open(os.path.join(FIX, 'dark_palette_95782d0.json'),
          encoding='utf-8') as fh:
    captured = json.load(fh)
diff = {part: sorted(k for k in set(D[part]) | set(DARK_95782D0[part])
                     if D[part].get(k) != DARK_95782D0[part].get(k))
        for part in DARK_95782D0}
check('13.8a', "PALETTES['dark'] equals the frozen 95782d0 table role by "
      "role, alpha part included (and the table captured from 95782d0)",
      not any(diff.values()) and captured == DARK_95782D0, repr(diff))

with open(os.path.join(FIX, 'dark_qss_95782d0.txt'), encoding='utf-8',
          newline='') as fh:
    old_qss = fh.read()
th.use('dark')
new_qss = rg.app_qss()
# 95782d0 wrote the primary button's text colour as the word 'white'; the
# table holds it as #ffffff (the same colour), and Rule 1 bans the word
same_but_word = old_qss.replace('    color: white;\n',
                                '    color: #ffffff;\n') == new_qss
check('13.8b', "dark app_qss() equals 95782d0's DARK_QSS byte for byte, "
      "except 'color: white;' now written 'color: #ffffff;' (one line)",
      same_but_word and old_qss.count('white') == 1
      and len(old_qss.splitlines()) == len(new_qss.splitlines()),
      f"{len(old_qss)} vs {len(new_qss)} chars")

with open(os.path.join(FIX, 'dark_runtime_95782d0.json'),
          encoding='utf-8') as fh:
    rt = json.load(fh)
settings().setValue(KEY, 'dark')
start()
win = open_window(SDB)
ep = drill(win)
STRIP_SEEN['dark'] = (ep.strip_legend.text(), marker_edges(ep))
uu = list(ep._ev['uuid'])
ep.set_reviews({uu[0]: ('accept', None, 'TK'),
                uu[1]: ('reject', 'artefact', 'TK'),
                uu[2]: ('unsure', None, 'TK')})


def style(u, out=False):
    f, pen, *_ = ep._band_style(u, out)
    c = pen.color()
    return (tuple(f), (c.red(), c.green(), c.blue(), c.alpha()),
            int(pen.style()))


bands = {'accept': style(uu[0]), 'reject': style(uu[1]),
         'unsure': style(uu[2]), 'unreviewed': style(uu[3]),
         'outlier': style(uu[3], True)}
want_bands = {
    'accept': ((105, 179, 93, 40), (105, 179, 93, 255), int(Qt.SolidLine)),
    'reject': ((136, 136, 136, 20), (224, 83, 63, 255), int(Qt.DashLine)),
    'unsure': ((224, 163, 52, 40), (224, 163, 52, 255), int(Qt.DotLine)),
    'unreviewed': ((136, 136, 136, 30), None, int(Qt.NoPen)),
    'outlier': ((224, 83, 63, 46), (224, 83, 63, 140), int(Qt.SolidLine)),
}
bands_ok = all(bands[k][0] == v[0] and bands[k][2] == v[2]
               and (v[1] is None or bands[k][1] == v[1])
               for k, v in want_bands.items())
t0, t1 = ep.span(ep._epoch)
ep.set_exclusions([{'id': 7, 'start_time': t0 + 2.0, 'end_time': t0 + 5.0,
                    'channel': 'Cz'}])
app.processEvents()
hatch = ep.exclusion_items(ep.raw_plot).get(7, [None])[0]
hb = hatch.brush if hatch is not None else QtGui.QBrush()
phys = ep.physio.row_text_items.get('Fz')
pfill = rgba_of(phys[0].fill.color()) if phys else None
c13 = {
    'raw pen': ep._raw_curve.opts['pen'].color().name(),
    'filtered pen (spindle)': ep._filt_curve.opts['pen'].color().name(),
    'current epoch': rgba_of(ep._ov_marker.brush.color()),
    'current epoch edges': marker_edges(ep)['strip'],
    'strip cursor': ep._ep_cursor.pen.color().name(),
    'excluded hatch': (rgba_of(hb.color()), int(hb.style())),
    'physiology label fill': pfill,
}
check('13.8c', "dark, drilled spindle run: raw #9ba6b5, filtered #f0b056, "
      "current epoch (88,166,255,70) with edge lines #c8c864, cursor #ffffff, "
      "hatch (163,113,247,90) BDiagPattern, physiology label fill "
      "(10,10,10,200)",
      c13 == {'raw pen': '#9ba6b5', 'filtered pen (spindle)': '#f0b056',
              'current epoch': (88, 166, 255, 70),
              'current epoch edges': ['#c8c864', '#c8c864'],
              'strip cursor': '#ffffff',
              'excluded hatch': ((163, 113, 247, 90), int(Qt.BDiagPattern)),
              'physiology label fill': (10, 10, 10, 200)}, repr(c13))
check('13.8c', "dark band fill and edge for accepted, rejected, unsure, "
      "unreviewed and outlier events are today's RGBA", bands_ok,
      repr(bands))
close(win)
win = open_window(DDB, 'delta_wave')
ep = drill(win)
check('13.8c', "dark, drilled delta run: filtered #9ad0ec, raw #9ba6b5",
      ep._filt_curve.opts['pen'].color().name() == '#9ad0ec'
      and ep._raw_curve.opts['pen'].color().name() == '#9ba6b5',
      ep._filt_curve.opts['pen'].color().name())
close(win)

# 13.9a and 13.9b: the strip legend and the marker edges, both themes
LEGENDS = {
    'STRIP_LEGEND': ('grey bars = events per epoch · red = amplitude '
                     'outliers · purple = excluded time · blue band = '
                     'current epoch'),
    'STRIP_LEGEND_SAMPLE': ' · blue ticks = sample events',
    'STRIP_LEGEND_NO_OUTLIERS': ('grey bars = events per epoch · purple = '
                                 'excluded time · blue band = current epoch'),
    'STRIP_LEGEND_SHOWN': (' · marks along the bottom = epochs with shown '
                           'events'),
}
got_legends = {k: getattr(er, k) for k in LEGENDS}
check('13.9a', "the four strip legend strings are the build-review ones and "
      "none says 'white'; the drilled strip's legend ends 'blue band = "
      "current epoch' in light and in dark",
      got_legends == LEGENDS
      and not any('white' in v for v in got_legends.values())
      and all(STRIP_SEEN[t][0].endswith('blue band = current epoch')
              and 'white' not in STRIP_SEEN[t][0] for t in ('light', 'dark')),
      repr({t: STRIP_SEEN[t][0] for t in STRIP_SEEN}))
check('13.9b', "the current-epoch marker's two edge lines on the strip and "
      "the hypnogram are drawn in region_edge: #1a62b0 in light, #c8c864 in "
      "dark",
      L['ui']['region_edge'] == '#1a62b0' and D['ui']['region_edge']
      == '#c8c864'
      and all(STRIP_SEEN[t][1] == {'strip': [P[t]['ui']['region_edge']] * 2,
                                   'hypnogram': [P[t]['ui']['region_edge']]
                                   * 2} for t in ('light', 'dark')),
      repr({t: STRIP_SEEN[t][1] for t in STRIP_SEEN}))

import pandas as pd                                           # noqa: E402
m = rg.ChannelQCModel()
m.set_data(pd.DataFrame([
    {'channel': 'A', 'region': 'frontal', 'n': 10, 'flag': 'hard',
     'verdict': ''},
    {'channel': 'B', 'region': 'frontal', 'n': 10, 'flag': 'soft',
     'verdict': ''},
    {'channel': 'C', 'region': 'frontal', 'n': 10, 'flag': 'dead',
     'verdict': ''},
    {'channel': 'D', 'region': 'frontal', 'n': 10, 'flag': '',
     'verdict': 'drop'},
    {'channel': 'E', 'region': 'frontal', 'n': 10, 'flag': '',
     'verdict': ''}]), redetect=['D', 'E'], event_type='spindle')
fc, vc = rg._QC_COL_INDEX['flag'], rg._QC_COL_INDEX['verdict']
cells = {}
for r in range(5):
    b_ = m.data(m.index(r, fc), Qt.BackgroundRole)
    f_ = m.data(m.index(r, fc), Qt.ForegroundRole)
    cells[m.channel_at(r)] = {
        'flag_bg': list(rgba_of(b_)) if isinstance(b_, QtGui.QColor) else None,
        'flag_fg': list(rgba_of(f_)) if isinstance(f_, QtGui.QColor) else None,
        'status_html': m.data(m.index(r, vc), rg._STATUS_HTML_ROLE)}
heat = {z: (list(rgba_of(rg._heat_bg(float(z))))
            if rg._heat_bg(float(z)) is not None else None)
        for z in rt['heat_bg']}
swatch = {k: rg._swatch(v).styleSheet() for k, v in rg.EVT_COLOR.items()}
marks_dir = tempfile.mkdtemp(dir=TMP)
rg.checkbox_mark_qss(marks_dir)
img = QtGui.QImage(os.path.join(marks_dir, 'checked.png'))
tick = sorted({(img.pixelColor(x, y).red(), img.pixelColor(x, y).green(),
                img.pixelColor(x, y).blue()) for x in range(img.width())
               for y in range(img.height())
               if img.pixelColor(x, y).alpha() == 255})
check('13.8c', "dark Amp flag cells (hard, soft, dead, excluded) and the "
      "Status cell HTML are as at 95782d0", cells == rt['qc_cells'],
      json.dumps(cells)[:300])
check('13.8c', "dark _heat_bg(1.0), (3.0), (5.0) (and 0.4 to 7.0) equal "
      "95782d0's", heat == rt['heat_bg'], repr(heat))
check('13.8c', "dark filter-dock swatch style sheets and the armed button "
      "style are as at 95782d0", swatch == rt['swatch_qss']
      and rg.EventDecisionPanel.armed_qss() == rt['armed_qss'],
      repr(swatch))
check('13.8c', "dark checkbox tick image is painted #e5e5e5", tick ==
      [tuple(v) for v in rt['tick_rgb']] == [(229, 229, 229)], repr(tick))

# ===========================================================================
# 13.13: nothing else changes
# ===========================================================================
say("\n-- nothing but pixels (13.13) --")


def sha(path):
    with open(path, 'rb') as fh:
        return hashlib.sha256(fh.read()).hexdigest()


H = os.path.join(TMP, 'hash.db')
shutil.copy(SDB, H)
h0 = sha(H)
settings().remove(KEY)
start()
win = open_window(H, eeg=False)
h1 = sha(H)
win.theme_actions['dark'].trigger()
app.processEvents()
close(win)
win.db = None
h2 = sha(H)
check('13.13', "opening a database, deciding nothing, choosing Dark theme "
      "and closing leaves the file's SHA-256 unchanged",
      h0 == h1 == h2, repr((h0[:12], h1[:12], h2[:12])))
pngs = {}
for theme in ('light', 'dark'):
    settings().setValue(KEY, theme)
    start()
    win = open_window(SDB)
    drill(win)
    win.tabs.setCurrentIndex(1)
    out = os.path.join(TMP, f'export_{theme}.png')
    QtWidgets.QFileDialog.getSaveFileName = staticmethod(
        lambda *a, **k: (out, ''))
    win.export_figure()
    app.processEvents()
    im = QtGui.QImage(out)
    pngs[theme] = (im.pixelColor(0, 0).name() if not im.isNull() else None,
                   th.THEME['plot_bg'])
    close(win)
check('13.13', "Export Figure on the Epochs tab: the PNG's corner pixel is "
      "the active plot_bg (white in light, #0a0a0a in dark)",
      pngs == {'light': ('#ffffff', '#ffffff'),
               'dark': ('#0a0a0a', '#0a0a0a')}, repr(pngs))

# ===========================================================================
# 13.15: the existing review-GUI tests
# ===========================================================================
say("\n-- the existing review-GUI tests (13.15) --")
OLD = {'test_reject_types_gui.py': ("'#6b7585' in", "'#d29922' in"),
       'test_review_gui_sample.py': ("'#e0a334' in",),
       'test_review_gui_event_decisions.py': ("== '#e0533f'",
                                              "(105, 179, 93, 40)"),
       'test_review_gui_population.py': ('DARK_QSS', 'ARMED_QSS')}
left = []
for f, snippets in OLD.items():
    with open(os.path.join(HERE, f), encoding='utf-8') as fh:
        txt = fh.read()
    left += [f"{f}: {s}" for s in snippets if s in txt]
    if 'rg.apply_theme_from_settings()' not in txt:
        left.append(f"{f}: does not apply the saved theme")
check('13.15', "the colour assertions in the existing review-GUI tests read "
      "table roles, and those tests apply the saved theme (run them with "
      "TW_REVIEW_THEME=dark for the dark pass)", not left, repr(left))

th.use('light')
check('boxes', "no message box was raised", not _BOXES, repr(_BOXES))
ok, detail = gui_settings_guard.untouched()
check('prefs', "the real review-GUI preferences file was not touched", ok,
      detail)
shutil.rmtree(TMP, ignore_errors=True)
say("\n" + "=" * 78)
if FAILURES:
    say(f"{len(FAILURES)} of {CHECKS[0]} checks FAILED")
    for f in FAILURES:
        say("  - " + f)
    say("=" * 78)
    sys.stdout.flush()
    os._exit(1)
say(f"{CHECKS[0]}/{CHECKS[0]} checks passed")
say("=" * 78)
sys.stdout.flush()
os._exit(0)
