"""Colours of the review GUI, light and dark (4.8.0 spec, section 13).

Qt-free: every colour the review GUI sets is a value in :data:`PALETTES`,
so nothing else in the review GUI writes a colour literal. Each palette has
four parts:

``ui``
    role -> ``#rrggbb`` (chrome, text, plot marks);
``event``
    event kind -> ``#rrggbb`` (filter-dock swatches, filtered trace);
``stage``
    stage label -> ``#rrggbb`` (hypnogram);
``alpha``
    fill role -> opacity, an int from 0 to 255.

:data:`THEME`, :data:`EVT_COLOR`, :data:`STAGE_COLOR` and :data:`ALPHA` are
the live dicts of the active palette. :func:`use` refills them in place, so a
module that did ``from review_theme import THEME`` sees the change. The
light palette is active at import; the review GUI picks the saved theme once
at start-up, before any widget is built.

The dark palette is the review GUI as it looked before 4.8.0 (95782d0),
value for value.
"""

_STAGE_ALIASES = {'Wake': ('Wake', 'W'), 'N1': ('N1', 'NREM1', 'Stage1'),
                  'N2': ('N2', 'NREM2', 'Stage2'),
                  'N3': ('N3', 'NREM3', 'Stage3'), 'REM': ('REM',)}


def _stages(wake, n1, n2, n3, rem):
    out = {}
    for key, colour in (('Wake', wake), ('N1', n1), ('N2', n2), ('N3', n3),
                        ('REM', rem)):
        for name in _STAGE_ALIASES[key]:
            out[name] = colour
    return out


PALETTES = {
    'light': {
        'ui': {
            # chrome
            'bg_window': '#eceef1',
            'bg_titlebar': '#e2e5e9',
            'bg_menubar': '#e6e8eb',
            'bg_toolbar': '#eceef1',
            'bg_panel': '#f5f6f8',
            'bg_sub': '#e8ebef',
            'bg_row': '#ffffff',
            'bg_row_alt': '#f3f5f7',
            'bg_row_hover': '#e3e9f2',
            'bg_row_sel': '#dde8f6',
            'border': '#c9ced6',
            'border_strong': '#7d8693',
            'text': '#1d232b',
            'text_2': '#444c57',
            'text_3': '#5b6470',
            'accent': '#1a62b0',
            'accent_soft': '#dbe8f7',
            'ok': '#2a7230',
            'warn': '#8a5a00',
            'bad': '#bf2424',
            'dead': '#5b6470',
            'plot_bg': '#ffffff',
            'plot_axis': '#4a5260',
            'plot_grid': '#e6e8eb',
            'bg_menu_hover': '#d5dae1',
            'bg_input': '#ffffff',
            'scroll_handle': '#848d99',
            'button_top': '#ffffff',
            'button_bottom': '#eceef1',
            'button_hover_top': '#f7f8fa',
            'button_hover_bottom': '#e2e5e9',
            'primary_top': '#2f74c0',
            'primary_bottom': '#1f5fa6',
            'primary_border': '#1a4f8c',
            'primary_text': '#ffffff',
            'danger_text': '#b3261e',
            'checked_hover': '#c3d8f2',
            'check_mark': '#ffffff',
            'text_caption': '#5b6470',
            'text_label': '#444c57',
            'text_value': '#1d232b',
            'text_strong': '#1d232b',
            'divider': '#c9ced6',
            'status_divider': '#c9ced6',
            'pill_bg': '#ffffff',
            'led_on': '#2a7230',
            'led_off': '#5b6470',
            'warn_note': '#8a5a00',
            'outlier_text': '#bf2424',
            'link': '#1a62b0',
            'redetect': '#1a62b0',
            'flag_hard_bg': '#fbe3e3',
            'flag_soft_bg': '#fbefd6',
            'flag_dead_bg': '#e9ecf0',
            'flag_dead_fg': '#5b6470',
            'excluded_row_bg': '#f6e6e8',
            'heat_red': '#e5534b',
            'heat_amber': '#d9a21b',
            'heat_blue': '#5b84c4',
            'heat_blend_bg': '#ffffff',
            # plot marks
            'trace_raw': '#3c4450',
            'trace_other': '#444c57',
            'cursor': '#1d232b',
            # edge lines of the current-epoch marker (strip, hypnogram)
            'region_edge': '#1a62b0',
            'current_epoch': '#1a62b0',
            'excluded': '#7b4fd0',
            'excluded_strip': '#7b4fd0',
            'hypno_line': '#4a5260',
            'plot_label_bg': '#ffffff',
            'plot_placeholder': '#5b6470',
            'plot_title': '#444c57',
            'topo_dot': '#141414',
        },
        'event': {
            'slow_wave': '#339377',
            'spindle': '#cb5a1a',
            'k_complex': '#951d52',
            'pac': '#8b61e3',
            'delta_wave': '#4690d0',
        },
        'stage': _stages('#5f6673', '#2f6fd0', '#339377', '#1f5f2e',
                         '#951d52'),
        'alpha': {
            'band_unreviewed': 23,
            'band_outlier': 28,
            'band_outlier_edge': 118,
            'band_accept': 39,
            'band_reject': 13,
            'band_unsure': 42,
            'brush_fill': 40,
            'current_epoch': 76,
            'excluded_strip': 53,
            'excluded_hatch': 90,
            'plot_label_bg': 200,
            'physio_selection': 160,
        },
    },
    # today's appearance (95782d0); each value is the literal it replaced
    'dark': {
        'ui': {
            'bg_window': '#3a3a3a',
            'bg_titlebar': '#2d2d2d',
            'bg_menubar': '#353535',
            'bg_toolbar': '#3a3a3a',
            'bg_panel': '#424242',
            'bg_sub': '#4a4a4a',
            'bg_row': '#404040',
            'bg_row_alt': '#454545',
            'bg_row_hover': '#525252',
            'bg_row_sel': '#2f4d77',
            'border': '#1f1f1f',
            'border_strong': '#5a5a5a',
            'text': '#e5e5e5',
            'text_2': '#b8b8b8',
            'text_3': '#888888',
            'accent': '#5a8fce',
            'accent_soft': '#2c4666',
            'ok': '#69b35d',
            'warn': '#e0a334',
            'bad': '#e0533f',
            'dead': '#888888',
            'plot_bg': '#0a0a0a',
            'plot_axis': '#888888',
            'plot_grid': '#1f1f1f',
            'bg_menu_hover': '#4a4a4a',
            'bg_input': '#2a2a2a',
            'scroll_handle': '#5a5a5a',
            'button_top': '#545454',
            'button_bottom': '#3e3e3e',
            'button_hover_top': '#5e5e5e',
            'button_hover_bottom': '#484848',
            'primary_top': '#3d6fa8',
            'primary_bottom': '#2a5489',
            'primary_border': '#4477b3',
            'primary_text': '#ffffff',
            'danger_text': '#f0a59a',
            'checked_hover': '#36557d',
            'check_mark': '#e5e5e5',
            'text_caption': '#6b7585',
            'text_label': '#9ba6b5',
            'text_value': '#d6dee8',
            'text_strong': '#e7eef7',
            'divider': '#3a4250',
            'status_divider': '#262d39',
            'pill_bg': '#131821',
            'led_on': '#3fb950',
            'led_off': '#6b7585',
            'warn_note': '#d29922',
            'outlier_text': '#f85149',
            'link': '#5a8fce',
            'redetect': '#5a8fce',
            'flag_hard_bg': '#4a2326',
            'flag_soft_bg': '#48391c',
            'flag_dead_bg': '#282c34',
            'flag_dead_fg': '#9ba6b5',
            'excluded_row_bg': '#302224',
            'heat_red': '#f85149',
            'heat_amber': '#d29922',
            'heat_blue': '#5874a0',
            'heat_blend_bg': '#0b0e13',
            'trace_raw': '#9ba6b5',
            'trace_other': '#b8b8b8',
            'cursor': '#ffffff',
            # pyqtgraph's default InfiniteLine pen (200, 200, 100)
            'region_edge': '#c8c864',
            'current_epoch': '#58a6ff',
            'excluded': '#a371f7',
            'excluded_strip': '#a771f7',
            'hypno_line': '#78a0c8',
            'plot_label_bg': '#0a0a0a',
            'plot_placeholder': '#787878',
            'plot_title': '#969696',
            'topo_dot': '#141414',
        },
        'event': {
            'slow_wave': '#5fd3a4',
            'spindle': '#f0b056',
            'k_complex': '#d680e0',
            'pac': '#a78bfa',
            'delta_wave': '#9ad0ec',
        },
        'stage': _stages('#5d6776', '#58a6ff', '#5fd3a4', '#3fb950',
                         '#d680e0'),
        'alpha': {
            'band_unreviewed': 30,
            'band_outlier': 46,
            'band_outlier_edge': 140,
            'band_accept': 40,
            'band_reject': 20,
            'band_unsure': 40,
            'brush_fill': 50,
            'current_epoch': 70,
            'excluded_strip': 60,
            'excluded_hatch': 90,
            'plot_label_bg': 200,
            'physio_selection': 160,
        },
    },
}

#: live dicts of the active palette (refilled in place by :func:`use`)
THEME = {}
EVT_COLOR = {}
STAGE_COLOR = {}
ALPHA = {}
_ACTIVE = ['light']


def use(name):
    """Make palette ``name`` (``'light'`` or ``'dark'``) the active one.

    Clears and refills :data:`THEME`, :data:`EVT_COLOR`, :data:`STAGE_COLOR`
    and :data:`ALPHA` in place. Raises ``KeyError`` for an unknown name.
    """
    pal = PALETTES[name]
    for live, part in ((THEME, 'ui'), (EVT_COLOR, 'event'),
                       (STAGE_COLOR, 'stage'), (ALPHA, 'alpha')):
        live.clear()
        live.update(pal[part])
    _ACTIVE[0] = name
    return name


def active():
    """Name of the active palette."""
    return _ACTIVE[0]


def hex_rgb(colour):
    """``(r, g, b)`` of a ``#rrggbb`` string."""
    s = str(colour).lstrip('#')
    return tuple(int(s[i:i + 2], 16) for i in (0, 2, 4))


def rgb(role):
    """``(r, g, b)`` of a ``ui`` role of the active palette."""
    return hex_rgb(THEME[role])


def rgba(role, alpha_role):
    """``(r, g, b, a)``: ``ui`` role ``role`` at opacity ``alpha_role`` (an
    ``alpha`` role, or an int from 0 to 255)."""
    a = ALPHA[alpha_role] if isinstance(alpha_role, str) else int(alpha_role)
    return rgb(role) + (a,)


def _luminance(colour):
    def lin(c):
        c = c / 255.0
        return c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4
    r, g, b = (hex_rgb(colour) if isinstance(colour, str)
               else tuple(colour)[:3])
    return 0.2126 * lin(r) + 0.7152 * lin(g) + 0.0722 * lin(b)


def contrast_ratio(fg, bg):
    """WCAG 2 contrast ratio of two colours (``#rrggbb`` or ``(r, g, b)``),
    from 1.0 to 21.0 (``#000000`` on ``#ffffff``)."""
    a, b = _luminance(fg), _luminance(bg)
    hi, lo = max(a, b), min(a, b)
    return (hi + 0.05) / (lo + 0.05)


use('light')
