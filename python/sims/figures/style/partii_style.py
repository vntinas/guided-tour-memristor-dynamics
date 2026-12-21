"""partii_style.py -- figure style for Part II of the Guided Tour (elsarticle 5p, two-column).

Implements PartII_sims/specs/figure_style.md. Read that file for the rationale, the open
decisions and the exact rules. This module contains no model code and no data.

    import partii_style as PS
    info = PS.apply()                      # Carlito, print palette, strict fonts
    fig, ax = PS.new_fig('w1', 2.4)        # 'w1' = one column, 'w2' = full text width
    ax.plot(t, x, color=PS.ROLE['main'], lw=PS.LW['data'])
    PS.panel_tag(ax, 'a')
    PS.save_pdf(fig, 'fig_name.pdf', sources=['data/foo.npz'])

Geometry: figures are generated at the placed size (W1 = 252 pt = 3.487 in, W2 = 522 pt =
7.223 in, TeX points) and included with width=\\columnwidth or \\textwidth, so the LaTeX scale
is exactly 1 and every point size below is the size on the printed page.

Voltage convention (decision DEC-VOLT-CONV, version 1.1): every Part II JART voltage axis uses the
TUTORIAL convention v_m = V(OE) - V(AE), SET at positive v_m, fitted bands SET [+0.6, +1.1] V and
RESET [-1.2, -0.9] V. The native model convention v_M = V(AE) - V(OE) = -v_m (SET [-1.1, -0.6] V,
RESET [+0.9, +1.2] V) exists only to quote a model spec and is always requested by name
(convention='native'). See jart_validity_bands, classify_device_voltage, voltage_label.

Dependencies: numpy and matplotlib (3.10.x tested). Fonts are free (Carlito, OFL) and are
located without any hard-coded path: PARTII_FONT_DIR, a fonts/ folder next to this file, the
matplotlib font list, then kpsewhich (TeX Live). Missing fonts raise an error (strict=True).
"""
from __future__ import annotations

import hashlib
import logging
import math
import os
import re
import shutil
import subprocess
import sys
import warnings
import zlib

import numpy as np
import matplotlib

try:
    matplotlib.use("Agg")
except Exception:  # pragma: no cover
    pass
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib import font_manager  # noqa: E402
from matplotlib.artist import Artist  # noqa: E402
from matplotlib.collections import PolyCollection  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402
from matplotlib.patches import Polygon  # noqa: E402
from matplotlib.text import Text  # noqa: E402
from matplotlib.transforms import IdentityTransform  # noqa: E402

__version__ = "1.1"
logging.getLogger("fontTools").setLevel(logging.ERROR)

# ============================================================================ geometry
TEX_PT_PER_IN = 72.27
W1_IN = 252.0 / TEX_PT_PER_IN          # \columnwidth of elsarticle 5p = 3.4868 in
W2_IN = 522.0 / TEX_PT_PER_IN          # \textwidth   of elsarticle 5p = 7.2230 in
WIDTH = {"w1": W1_IN, "w2": W2_IN}
W1_BP = W1_IN * 72.0                   # 251.05 bp, the PDF page width of a W1 figure
W2_BP = W2_IN * 72.0                   # 520.06 bp
TEXTHEIGHT_IN = 682.0 / TEX_PT_PER_IN  # 9.44 in
MAX_HEIGHT_IN = {"w1": 5.6, "w2": 6.3}  # leaves room for a caption on a text page

# standard figure sizes (width key, height in inches); stacks use stack_height(n)
RECIPES = {
    "single_w1": ("w1", 2.4), "tall_w1": ("w1", 3.2), "plane_w1": ("w1", 3.3),
    "row2_w2": ("w2", 2.8), "row3_w2": ("w2", 2.45), "grid2x2_w2": ("w2", 4.8),
    "grid2x3_w2": ("w2", 5.0), "grid3x3_w2": ("w2", 6.3),
}

FLOOR_PT = 6.5                         # no rendered glyph (scripts included) below this size
SCRIPT_SHRINK = 0.8                    # mathtext script scale (matplotlib default is 0.7)

# ============================================================================ palettes
# style v3, approved 2026-11-19: SLATE #3D669B -> #2D67A5 (same hue and L*, C* 33 to 39). SLATE_L stays.
# MUTE: guides, hatches, zero lines, upper stack spines. Rule B1: MUTE never draws a data or context
# curve in a panel that holds any TEAL mark (TEAL-MUTE is a named tier-2 exception, spec 5.3).
# GHOST: reference curve at LW['ref'], context curve of a highlight at LW['ctx'], frozen dots.
_COMMON = dict(INK="#14213D", INK2="#2B3A55", SLATE="#2D67A5", GRAY="#5B6475", MUTE="#8A93A3",
               GHOST="#D5DAE1", LIGHT="#F3F5F8", WHITE="#FFFFFF",
               TEAL_L="#E3F1F1", ROSE_L="#FBE9EC", AMBER_L="#F8EEDB", SLATE_L="#E6ECF4")
# style v3, approved 2026-11-19: narrow continuity token, the rendered NbO2 hot core. Use it ONLY as
# the opaque fill of a thin state strip that means "NbO2 core metallic, T >= T_C" (spec 5.2). Never a
# line, marker, text or band colour, never alpha, and not in ROLE or the prop cycle. Re-measure it
# whenever the NbO2 render changes. Its use in FIG-S6-FLOW waits for that figure's first render.
CORE_HOT = "#B96034"
PALETTES = {
    # default: NMDC tokens re-leveled so that SET and RESET differ by 19 L* in greyscale
    "print": dict(_COMMON, TEAL="#2F8F8D", TEAL_T="#1D7573", ROSE="#9C2237", AMBER="#D69A3C"),
    # exact NMDC 2026 deck tokens (SET and RESET have the same grey level, see the spec)
    "nmdc": dict(_COMMON, TEAL="#0E7C7B", TEAL_T="#0E7C7B", ROSE="#C8364A", AMBER="#B7791F"),
}
_TOKENS = ("INK", "INK2", "SLATE", "GRAY", "MUTE", "GHOST", "LIGHT", "WHITE", "TEAL_L", "ROSE_L",
           "AMBER_L", "SLATE_L", "TEAL", "TEAL_T", "ROSE", "AMBER")
INK = INK2 = SLATE = GRAY = MUTE = GHOST = LIGHT = WHITE = ""
TEAL_L = ROSE_L = AMBER_L = SLATE_L = TEAL = TEAL_T = ROSE = AMBER = ""
PALETTE_NAME = None
ROLE: dict = {}

# ============================================================================ sizes (placed size)
SIZES = {   # points. 'math_min' is the smallest base size allowed for text with sub/superscripts
    "carlito": dict(label=8.5, tick=8.25, legend=8.25, annot=8.25, small=7.25, tag=9.0),
    "arimo": dict(label=8.5, tick=8.25, legend=8.25, annot=8.25, small=7.25, tag=9.0),
    "tinos": dict(label=9.0, tick=8.75, legend=8.75, annot=8.75, small=7.75, tag=9.5),
}
FS: dict = {}
MATH_MIN_PT = FLOOR_PT / SCRIPT_SHRINK   # 8.125 pt

LW = dict(data=1.4, thin=1.0, ref=2.6, nullcline=1.0, spine=0.6, zero=0.5, leader=0.5,
          band_edge=0.6, guide=0.7, field=0.0,
          # style v3, approved 2026-11-19 (spec 4): hl = the one stretch of a curve where a property
          # holds, 2x data, butt caps, over the curve and under the markers, ROSE (or INK on grey
          # context), never AMBER, TEAL, SLATE or MUTE. ctx = GHOST context of an hl stretch in a
          # one-message panel, butt caps, under all data, never the main data. apply() sets round
          # solid caps, so pass solid_capstyle='butt' when drawing either width.
          hl=2.8, ctx=1.4)
MS = dict(event=5.5, eq=5.5, point=3.8)
DASH = dict(second=(4.0, 2.0), nullcline=(3.0, 1.6), slow=(5.0, 1.5, 1.0, 1.5),
            guide=(1.0, 1.8), formal=(1.0, 1.3))


def ls(name):
    """Dash pattern in absolute points (lines.scale_dashes is False)."""
    return (0, DASH[name])


# ============================================================================ colour science
def _hex2rgb(h):
    h = h.lstrip("#")
    return np.array([int(h[i:i + 2], 16) for i in (0, 2, 4)], float) / 255.0


def _rgb2hex(c):
    c = np.clip(np.round(np.asarray(c, float) * 255.0), 0, 255).astype(int)
    return "#%02X%02X%02X" % tuple(c)


def _lin(c):
    c = np.asarray(c, float)
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


def _delin(c):
    c = np.clip(c, 0.0, 1.0)
    return np.where(c <= 0.0031308, 12.92 * c, 1.055 * c ** (1 / 2.4) - 0.055)


_M_RGB2XYZ = np.array([[0.4124564, 0.3575761, 0.1804375],
                       [0.2126729, 0.7151522, 0.0721750],
                       [0.0193339, 0.1191920, 0.9503041]])
_WHITE_XYZ = np.array([0.95047, 1.0, 1.08883])


def lab(hexcolor):
    """CIELAB (D65) of an sRGB hex colour."""
    xyz = (_M_RGB2XYZ @ _lin(_hex2rgb(hexcolor))) / _WHITE_XYZ
    f = np.where(xyz > (6 / 29) ** 3, np.cbrt(xyz), xyz / (3 * (6 / 29) ** 2) + 4 / 29)
    return np.array([116 * f[1] - 16, 500 * (f[0] - f[1]), 200 * (f[1] - f[2])])


def lab2hex(L, a, b):
    fy = (L + 16) / 116
    fx, fz = fy + a / 500, fy - b / 200
    g = lambda t: t ** 3 if t > 6 / 29 else 3 * (6 / 29) ** 2 * (t - 4 / 29)  # noqa: E731
    xyz = np.array([g(fx), g(fy), g(fz)]) * _WHITE_XYZ
    return _rgb2hex(_delin(np.linalg.solve(_M_RGB2XYZ, xyz)))


def delta_e00(l1, l2):
    """CIEDE2000 colour difference between two Lab triples."""
    L1, a1, b1 = l1
    L2, a2, b2 = l2
    C1, C2 = math.hypot(a1, b1), math.hypot(a2, b2)
    Cb = (C1 + C2) / 2
    G = 0.5 * (1 - math.sqrt(Cb ** 7 / (Cb ** 7 + 25 ** 7)))
    a1p, a2p = (1 + G) * a1, (1 + G) * a2
    C1p, C2p = math.hypot(a1p, b1), math.hypot(a2p, b2)
    h1 = math.degrees(math.atan2(b1, a1p)) % 360
    h2 = math.degrees(math.atan2(b2, a2p)) % 360
    dL, dC = L2 - L1, C2p - C1p
    if C1p * C2p == 0:
        dh = 0.0
    else:
        dh = h2 - h1
        dh = dh - 360 if dh > 180 else (dh + 360 if dh < -180 else dh)
    dH = 2 * math.sqrt(C1p * C2p) * math.sin(math.radians(dh / 2))
    Lb, Cbp = (L1 + L2) / 2, (C1p + C2p) / 2
    if C1p * C2p == 0:
        hb = h1 + h2
    else:
        hb = (h1 + h2) / 2
        if abs(h1 - h2) > 180:
            hb += 180 if h1 + h2 < 360 else -180
    T = (1 - 0.17 * math.cos(math.radians(hb - 30)) + 0.24 * math.cos(math.radians(2 * hb))
         + 0.32 * math.cos(math.radians(3 * hb + 6)) - 0.20 * math.cos(math.radians(4 * hb - 63)))
    dth = 30 * math.exp(-(((hb - 275) / 25) ** 2))
    Rc = 2 * math.sqrt(Cbp ** 7 / (Cbp ** 7 + 25 ** 7))
    Sl = 1 + 0.015 * (Lb - 50) ** 2 / math.sqrt(20 + (Lb - 50) ** 2)
    Sc, Sh = 1 + 0.045 * Cbp, 1 + 0.015 * Cbp * T
    Rt = -math.sin(math.radians(2 * dth)) * Rc
    return math.sqrt((dL / Sl) ** 2 + (dC / Sc) ** 2 + (dH / Sh) ** 2 + Rt * (dC / Sc) * (dH / Sh))


# Machado, Oliveira and Fernandes (2009), severity 1.0, applied in linear sRGB
_CVD = {
    "protan": np.array([[0.152286, 1.052583, -0.204868], [0.114503, 0.786281, 0.099216],
                        [-0.003882, -0.048116, 1.051998]]),
    "deutan": np.array([[0.367322, 0.860646, -0.227968], [0.280085, 0.672501, 0.047413],
                        [-0.011820, 0.042940, 0.968881]]),
    "tritan": np.array([[1.255528, -0.076749, -0.178779], [-0.078411, 0.930809, 0.147602],
                        [0.004733, 0.691367, 0.303900]]),
}


def cvd_sim(hexcolor, kind):
    return _rgb2hex(_delin(np.clip(_CVD[kind] @ _lin(_hex2rgb(hexcolor)), 0, 1)))


def contrast_white(hexcolor):
    """WCAG contrast ratio against white."""
    lum = _lin(_hex2rgb(hexcolor)) @ np.array([0.2126, 0.7152, 0.0722])
    return 1.05 / (lum + 0.05)


def pair_report(a, b):
    """Greyscale and colour-vision separation of two hex colours."""
    r = dict(dL=abs(lab(a)[0] - lab(b)[0]), normal=delta_e00(lab(a), lab(b)))
    for k in _CVD:
        r[k] = delta_e00(lab(cvd_sim(a, k)), lab(cvd_sim(b, k)))
    return r


# sequential ramps are paths in Lab so that L* is exactly monotonic (greyscale-safe)
_RAMP_ANCHORS = {
    "set": ["#EAF4F4", "#2F8F8D", "#0B3F3E"],
    "reset": ["#FAEDEF", "#9C2237", "#4A0F1B"],
    "ord": ["#F4F6FA", "#2D67A5", "#0F1A33"],      # style v3, approved 2026-11-19: re-keyed to SLATE
}
# light end keeps >= 2.5:1 on white. style v3, approved 2026-11-19: 'ord' light end L* 68 -> 67 (2.52:1)
_RAMP_RANGE = {"set": (66.0, 26.0), "reset": (62.0, 22.0), "ord": (67.0, 16.0)}


def ramp(kind, n, hi=None, lo=None):
    """n colours of a lightness-ordered ramp, lightest first. kind: 'set' (teal family, signed
    SET amplitudes), 'reset' (rose family, signed RESET amplitudes) or 'ord' (slate blue, any
    ordinal family such as frequency, W/L, gate voltage or load ratio). L* is evenly spaced."""
    h0, l0 = _RAMP_RANGE[kind]
    hi = h0 if hi is None else hi
    lo = l0 if lo is None else lo
    A = np.array([lab(h) for h in _RAMP_ANCHORS[kind]])
    A = A[np.argsort(A[:, 0])]
    Ls = np.array([(hi + lo) / 2]) if n == 1 else np.linspace(hi, lo, n)
    out = []
    for L in Ls:
        a = np.interp(L, A[:, 0], A[:, 1])
        b = np.interp(L, A[:, 0], A[:, 2])
        out.append(lab2hex(L, a, b))
    return out


# ============================================================================ fonts
class FontError(RuntimeError):
    pass


_FAMILIES = {
    "carlito": ("Carlito", ["Carlito-Regular.ttf", "Carlito-Bold.ttf", "Carlito-Italic.ttf",
                            "Carlito-BoldItalic.ttf"]),
    "arimo": ("Arimo", ["Arimo-Regular.ttf", "Arimo-Bold.ttf", "Arimo-Italic.ttf",
                        "Arimo-BoldItalic.ttf"]),
    "liberation": ("Liberation Sans", ["LiberationSans-Regular.ttf", "LiberationSans-Bold.ttf",
                                       "LiberationSans-Italic.ttf", "LiberationSans-BoldItalic.ttf"]),
    "tinos": ("Tinos", ["Tinos-Regular.ttf", "Tinos-Bold.ttf", "Tinos-Italic.ttf",
                        "Tinos-BoldItalic.ttf"]),
}
_FALLBACK_CHAIN = {"carlito": ["carlito", "arimo", "liberation"], "arimo": ["arimo", "liberation"],
                   "tinos": ["tinos"]}


def _registered(name):
    return name in {f.name for f in font_manager.fontManager.ttflist}


def _find_font_file(filename):
    dirs = [d for d in os.environ.get("PARTII_FONT_DIR", "").split(os.pathsep) if d]
    dirs.append(os.path.join(os.path.dirname(os.path.abspath(__file__)), "fonts"))
    for d in dirs:
        p = os.path.join(d, filename)
        if os.path.isfile(p):
            return p
    if shutil.which("kpsewhich"):
        for fmt in ("truetype fonts", "opentype fonts"):
            try:
                p = subprocess.run(["kpsewhich", "-format=" + fmt, filename], capture_output=True,
                                   text=True, timeout=20).stdout.strip()
            except Exception:  # pragma: no cover
                p = ""
            if p and os.path.isfile(p):
                return p
    return None


def _ensure_family(key):
    name, files = _FAMILIES[key]
    if _registered(name):
        return name, None
    got = None
    for f in files:
        p = _find_font_file(f)
        if p:
            font_manager.fontManager.addfont(p)
            got = got or p
    return (name, got) if _registered(name) else (None, None)


def resolve_font(font="carlito", strict=True):
    """Return (family_name, source_path). strict=True requires the requested family."""
    if font not in _FAMILIES:
        raise ValueError(f"unknown font key {font!r}; choose from {sorted(_FAMILIES)}")
    chain = _FALLBACK_CHAIN.get(font, [font])
    for i, key in enumerate(chain):
        name, path = _ensure_family(key)
        if name:
            if i > 0:
                if strict:
                    raise FontError(f"font '{font}' not found; '{name}' would be a fallback")
                warnings.warn(f"Part II style: '{font}' not found, using '{name}'. "
                              "Figures are NOT release-quality.", RuntimeWarning, stacklevel=3)
            return name, path
    if strict:
        raise FontError(
            f"font '{font}' not found. Install Carlito (fonts-crosextra-carlito, or TeX Live "
            "package carlito), or put Carlito-*.ttf in PARTII_FONT_DIR or in a fonts/ folder next "
            "to partii_style.py. Use apply(strict=False) only for throw-away drafts.")
    warnings.warn("Part II style: no free sans font found, using DejaVu Sans. "
                  "Figures are NOT release-quality.", RuntimeWarning, stacklevel=3)
    return "DejaVu Sans", None


_APPLIED: dict = {}


def set_palette(name="print"):
    """Switch the module-level colour tokens ('print' default, 'nmdc' exact deck tokens)."""
    global PALETTE_NAME
    if name not in PALETTES:
        raise ValueError(name)
    P = PALETTES[name]
    g = globals()
    for k in _TOKENS:
        g[k] = P[k]
    PALETTE_NAME = name
    ROLE.clear()
    ROLE.update(
        main=INK, second=SLATE, third=AMBER,
        set=TEAL, stable=TEAL, attracting=TEAL, passive=TEAL,
        reset=ROSE, unstable=ROSE, repelling=ROSE, active=ROSE,
        slow=AMBER, highlight=AMBER, reference=GHOST, structure=GRAY, guide=MUTE,
        validity=MUTE, formal=GRAY, text=INK, text_set=TEAL_T, text_reset=ROSE,
        band_set=TEAL_L, band_reset=ROSE_L, band_highlight=AMBER_L, band_neutral=LIGHT,
        band_entity=SLATE_L,
    )
    _build_cmaps()
    return name


def _lab_cmap(name, hexes, N=256):
    """Colormap interpolated linearly in CIELAB between the given hex colours."""
    A = np.array([lab(h) for h in hexes])
    t = np.linspace(0, 1, len(A))
    u = np.linspace(0, 1, N)
    cols = [lab2hex(*[np.interp(v, t, A[:, j]) for j in range(3)]) for v in u]
    return LinearSegmentedColormap.from_list(name, cols, N=N)


def _build_cmaps():
    g = globals()
    g["SPEED_COLORS"] = ramp("ord", 11, hi=96, lo=14)
    g["CMAP_SPEED"] = _lab_cmap("partii_speed", g["SPEED_COLORS"])
    # style v3, approved 2026-11-19: both maps follow the re-keyed 'ord' ramp. The arrows map keeps its
    # L* 70 light end on purpose (2.29:1). Arrows are not 1.4 pt data lines, so the 2.5:1 rule does not bind
    g["CMAP_SPEED_ARROWS"] = _lab_cmap("partii_speed_arrows", ramp("ord", 9, hi=70, lo=14))
    # signed maps (for example max Re lambda): low = negative = stable = teal,
    # high = positive = active, unstable = rose
    g["CMAP_SIGNED"] = _lab_cmap("partii_signed", [ramp("set", 1, hi=40, lo=40)[0], "#F7F7F7",
                                                   ramp("reset", 1, hi=40, lo=40)[0]])


def _set_script_scale(strict):
    import matplotlib._mathtext as mt
    if hasattr(mt, "SHRINK_FACTOR"):
        mt.SHRINK_FACTOR = SCRIPT_SHRINK
        return True
    msg = "matplotlib._mathtext.SHRINK_FACTOR not found; math scripts will be below the 6.5 pt floor"
    if strict:
        raise FontError(msg)
    warnings.warn(msg, RuntimeWarning)
    return False


def apply(font="carlito", palette="print", strict=True):
    """Set rcParams for Part II figures and return a dict describing what was applied."""
    fam, path = resolve_font(font, strict)
    script_ok = _set_script_scale(strict)
    set_palette(palette)
    FS.clear()
    FS.update(SIZES.get(font, SIZES["carlito"]))
    serif = font == "tinos"
    if serif:
        math = dict(fontset="stix", rm="STIXGeneral", it="STIXGeneral:italic", bf="STIXGeneral:bold",
                    fallback="stix")
    else:
        math = dict(fontset="custom", rm=fam, it=f"{fam}:italic", bf=f"{fam}:bold",
                    fallback="stixsans")
    plt.rcParams.update({
        "font.family": [fam] if fam != "DejaVu Sans" else ["DejaVu Sans"],
        "font.size": FS["label"],
        "mathtext.fontset": math["fontset"], "mathtext.rm": math["rm"], "mathtext.it": math["it"],
        "mathtext.bf": math["bf"], "mathtext.fallback": math["fallback"],
        "axes.labelsize": FS["label"], "axes.labelcolor": INK, "axes.labelpad": 2.0,
        "axes.titlesize": FS["tag"], "axes.titlecolor": INK, "axes.titleweight": "bold",
        "axes.titlepad": 3.0, "axes.edgecolor": GRAY, "axes.linewidth": LW["spine"],
        "axes.spines.top": False, "axes.spines.right": False, "axes.facecolor": WHITE,
        "axes.grid": False, "axes.axisbelow": True,
        "axes.prop_cycle": plt.cycler(color=[INK, SLATE, AMBER, MUTE]),
        "axes.formatter.use_mathtext": True, "axes.formatter.limits": (-3, 4),
        "axes.unicode_minus": True,
        "xtick.labelsize": FS["tick"], "ytick.labelsize": FS["tick"],
        "xtick.color": GRAY, "ytick.color": GRAY, "xtick.labelcolor": INK, "ytick.labelcolor": INK,
        "xtick.direction": "out", "ytick.direction": "out",
        "xtick.major.size": 2.5, "ytick.major.size": 2.5, "xtick.minor.size": 1.5,
        "ytick.minor.size": 1.5, "xtick.major.width": LW["spine"], "ytick.major.width": LW["spine"],
        "xtick.minor.width": 0.4, "ytick.minor.width": 0.4, "xtick.major.pad": 2.0,
        "ytick.major.pad": 2.0,
        "legend.fontsize": FS["legend"], "legend.frameon": False, "legend.handlelength": 1.8,
        "legend.handletextpad": 0.5, "legend.borderaxespad": 0.3, "legend.labelspacing": 0.3,
        "lines.linewidth": LW["data"], "lines.markersize": MS["point"],
        "lines.solid_capstyle": "round", "lines.dash_capstyle": "butt", "lines.scale_dashes": False,
        "patch.linewidth": 0.5, "hatch.linewidth": 0.4, "hatch.color": MUTE,
        "figure.facecolor": WHITE, "figure.dpi": 150,
        "figure.constrained_layout.use": True, "figure.constrained_layout.h_pad": 0.025,
        "figure.constrained_layout.w_pad": 0.025, "figure.constrained_layout.hspace": 0.04,
        "figure.constrained_layout.wspace": 0.04,
        "savefig.facecolor": WHITE, "savefig.format": "pdf", "savefig.bbox": None,
        "savefig.dpi": 600, "pdf.fonttype": 42, "ps.fonttype": 42, "pdf.compression": 6,
        "svg.fonttype": "none", "image.interpolation": "nearest", "path.simplify": True,
        "path.simplify_threshold": 0.111,
    })
    _APPLIED.update(family=fam, font_file=path, font_key=font, palette=palette,
                    script_scale_ok=script_ok, matplotlib=matplotlib.__version__)
    return dict(_APPLIED)


# ============================================================================ figure creation / saving
def new_fig(width="w1", height=2.4, nrows=1, ncols=1, **kw):
    """Figure at the placed size. width: 'w1' | 'w2' | inches. Never use bbox_inches='tight'."""
    w = WIDTH.get(width, width)
    if isinstance(width, str) and width in MAX_HEIGHT_IN and height > MAX_HEIGHT_IN[width]:
        raise ValueError(f"height {height} in exceeds {MAX_HEIGHT_IN[width]} in for {width}")
    return plt.subplots(nrows, ncols, figsize=(float(w), float(height)), **kw)


def stack_height(n, extra=0.0):
    """Height (in) of a shared-x stack of n rows at W1 or W2: 0.95 n + 0.5."""
    return 0.95 * n + 0.5 + extra


def new_stack(width="w1", n=3, height=None, ratios=None, hspace=0.03):
    """n rows with one shared x axis. Returns fig, list of axes (top first)."""
    h = stack_height(n) if height is None else height
    fig, axes = plt.subplots(n, 1, figsize=(float(WIDTH.get(width, width)), h), sharex=True,
                             gridspec_kw=dict(height_ratios=ratios) if ratios else None)
    fig.get_layout_engine().set(hspace=hspace, h_pad=0.01)
    shared_x(axes)
    return fig, list(np.atleast_1d(axes))


def shared_x(axes):
    """One bottom x axis for a tight stack (no alpha: the upper bottom spines turn MUTE)."""
    axes = list(axes)
    for a in axes[:-1]:
        a.tick_params(axis="x", which="both", labelbottom=False)
        a.set_xlabel("")
        a.spines["bottom"].set_color(MUTE)


def save_pdf(fig, path, sources=None, close=True):
    """Vector PDF at the exact figure size, reproducible bytes. sources: data files whose
    sha256 prefix is recorded in the PDF Subject field (provenance, not figure text)."""
    path = os.fspath(path)
    os.makedirs(os.path.dirname(os.path.abspath(path)) or ".", exist_ok=True)
    subj = []
    for s in sources or []:
        try:
            subj.append(f"{os.path.basename(s)}:{hashlib.sha256(open(s, 'rb').read()).hexdigest()[:12]}")
        except OSError:
            subj.append(f"{os.path.basename(s)}:missing")
    meta = {"Title": os.path.splitext(os.path.basename(path))[0], "CreationDate": None,
            "Creator": f"partii_style {__version__} font={_APPLIED.get('family')} "
                       f"palette={PALETTE_NAME}",
            "Subject": "; ".join(subj) if subj else None}
    meta = {k: v for k, v in meta.items() if v is not None or k == "CreationDate"}
    fig.savefig(path, format="pdf", metadata=meta)
    if close:
        plt.close(fig)
    return path


# ============================================================================ text helpers
def fmt_v(v, nd=2, sign=True):
    """Voltage text with a true minus sign, e.g. '−1.90 V' or '+0.66 V'."""
    s = f"{abs(v):.{nd}f} V"
    if v < 0:
        return "−" + s
    return ("+" + s) if sign else s


def panel_tag(ax, letter, inside=False, pad=3.0):
    """Panel identifier '(a)'. Default: bold, in the left title slot above the axes (outside the
    plot box, so constrained layout reserves the room). inside=True places it in the top-left
    corner on an opaque white box and returns the Text (check it with tag_collides)."""
    text = f"({letter})"
    if not inside:
        ax.set_title(text, loc="left", fontsize=FS["tag"], fontweight="bold", color=INK, pad=pad)
        return None
    return ax.text(0.015, 0.97, text, transform=ax.transAxes, ha="left", va="top",
                   fontsize=FS["tag"], fontweight="bold", color=INK, zorder=9,
                   bbox=dict(boxstyle="square,pad=0.15", fc=WHITE, ec="none"))


def id_tag(ax, text, outside=True):
    """Identity tag of at most two words (e.g. 'JART', 'NbO$_2$ pair') in the right title slot."""
    if len(text.split()) > 2:
        raise ValueError("identity tags are at most two words")
    if outside:
        ax.set_title(text, loc="right", fontsize=FS["annot"], fontweight="bold", color=INK, pad=3.0)
        return None
    return ax.text(0.985, 0.97, text, transform=ax.transAxes, ha="right", va="top",
                   fontsize=FS["annot"], fontweight="bold", color=INK, zorder=9,
                   bbox=dict(boxstyle="square,pad=0.15", fc=WHITE, ec="none"))


def tag_collides(ax, tag_text):
    """True if any plotted line (densified to 1 px steps) or scatter point lies under the tag
    box. Draws the figure once, so call it after limits and layout are final."""
    fig = ax.figure
    fig.canvas.draw()
    bb = tag_text.get_window_extent().expanded(1.05, 1.05)
    pts = []
    for ln in ax.lines:
        xy = ln.get_xydata()
        xy = xy[np.isfinite(xy).all(axis=1)] if len(xy) else xy
        if len(xy) == 0:
            continue
        P = ax.transData.transform(xy)
        if len(P) > 1:
            seg = np.hypot(*np.diff(P, axis=0).T)
            s_ = np.concatenate([[0.0], np.cumsum(seg)])
            if s_[-1] > 0:
                g = np.arange(0.0, s_[-1], 1.0)
                P = np.column_stack([np.interp(g, s_, P[:, 0]), np.interp(g, s_, P[:, 1])])
        pts.append(P)
    for col in ax.collections:
        off = getattr(col, "get_offsets", lambda: [])()
        if len(off):
            pts.append(col.get_offset_transform().transform(np.asarray(off)))
    for p in pts:
        if len(p) and np.any((p[:, 0] >= bb.x0) & (p[:, 0] <= bb.x1) & (p[:, 1] >= bb.y0)
                             & (p[:, 1] <= bb.y1)):
            return True
    return False


def note(ax, text, xy, xytext=None, color=None, leader=True, box=False, **kw):
    """Plain-language on-plot label (INK text) with an optional thin grey leader line. box=True
    puts the text on an opaque white box (use over direction fields or lines, never alpha)."""
    if box:
        kw.setdefault("bbox", dict(boxstyle="square,pad=0.2", fc=WHITE, ec="none"))
    ap = dict(arrowstyle="-", color=GRAY, lw=LW["leader"], shrinkA=1, shrinkB=1.5) if (
        leader and xytext is not None) else None
    return ax.annotate(text, xy=xy, xytext=xytext if xytext is not None else xy,
                       fontsize=kw.pop("fontsize", FS["annot"]), color=color or INK,
                       va=kw.pop("va", "center"), arrowprops=ap, zorder=kw.pop("zorder", 8),
                       annotation_clip=kw.pop("annotation_clip", False), **kw)


def zero_lines(ax, x=True, y=True):
    if x:
        ax.axhline(0, color=MUTE, lw=LW["zero"], zorder=0.5)
    if y:
        ax.axvline(0, color=MUTE, lw=LW["zero"], zorder=0.5)


# ============================================================================ markers
def event_marker(ax, x, y, kind="set", size=None):
    """SET = teal up-triangle, RESET = rose down-triangle (shape carries the meaning in print)."""
    shape, col = ("^", TEAL) if kind == "set" else ("v", ROSE)
    ax.plot([x], [y], shape, ms=size or MS["event"], mfc=col, mec=WHITE, mew=0.6, zorder=7,
            clip_on=False, ls="none")


def eq_marker(ax, x, y, kind="stable", size=None):
    """Equilibria: stable = filled teal dot, unstable = open rose ring, saddle = half-filled."""
    ms = size or MS["eq"]
    if kind == "stable":
        ax.plot([x], [y], "o", ms=ms, mfc=TEAL, mec=WHITE, mew=0.6, zorder=8, clip_on=False, ls="none")
    elif kind == "unstable":
        ax.plot([x], [y], "o", ms=ms, mfc=WHITE, mec=ROSE, mew=1.0, zorder=8, clip_on=False, ls="none")
    elif kind == "saddle":
        ax.plot([x], [y], "o", ms=ms, mfc=ROSE, mec=ROSE, mew=1.0, fillstyle="left",
                markerfacecoloralt=WHITE, zorder=8, clip_on=False, ls="none")
    else:
        raise ValueError(kind)


# ============================================================================ bands and validity marks
def region_band(ax, lo, hi, orient="x", tint=None, edge=None, label=None, hatch=None,
                ls_name="guide", label_side=None):
    """Shaded interval with an opaque tint, thin dotted edges and an optional text label. A
    tint alone never carries meaning, so always give an edge style or a hatch and a label.
    orient 'x' spans lo..hi on the x axis, 'y' on the y axis. The label sits OUTSIDE the band
    (never on its edge lines): 'above' or 'below' for y bands, 'top' for x bands."""
    edge = edge or MUTE
    span = ax.axvspan if orient == "x" else ax.axhspan
    line = ax.axvline if orient == "x" else ax.axhline
    span(lo, hi, facecolor=tint or LIGHT, edgecolor=edge if hatch else "none", hatch=hatch,
         linewidth=0, zorder=0)
    for v in (lo, hi):
        line(v, color=edge, lw=LW["band_edge"], ls=ls(ls_name), zorder=0.6)
    if label:
        if orient == "x":
            ax.annotate(label, xy=(0.5 * (lo + hi), 1.0), xycoords=("data", "axes fraction"),
                        xytext=(0, -1.5), textcoords="offset points", ha="center", va="top",
                        fontsize=FS["small"], color=INK, zorder=1, annotation_clip=False)
        else:
            side = label_side or "above"
            y, dy, va = (hi, 1.5, "bottom") if side == "above" else (lo, -1.5, "top")
            ax.annotate(label, xy=(0.985, y), xycoords=("axes fraction", "data"), xytext=(0, dy),
                        textcoords="offset points", ha="right", va=va, fontsize=FS["small"],
                        color=INK, zorder=1, annotation_clip=False)


def validity_band(ax, kind, lo, hi, orient="y", label=None, label_side=None):
    """Calibrated (fitted-kinetics) range. SET band: dotted hatch, RESET band: diagonal hatch,
    both neutral MUTE, so legible in greyscale. lo < hi. The label sits OUTSIDE the band on the
    side away from 0 V (below a negative band, above a positive one) unless label_side is given.

    The limits must carry the sign of the axis convention (inventory X-3): on a tutorial axis
    (v_m, SET positive) SET is (0.6, 1.1) and RESET is (-1.2, -0.9); on a native axis (v_M)
    they are (-1.1, -0.6) and (0.9, 1.2). Figure code should call jart_validity_bands, which
    chooses the limits from the convention, instead of calling this function with literals."""
    hatch = "....." if kind == "set" else "/////"
    if label_side is None:
        label_side = "below" if (lo + hi) < 0 else "above"
    region_band(ax, lo, hi, orient=orient, tint=WHITE, edge=MUTE, hatch=hatch, label=label,
                label_side=label_side)


def formal_segments(ax, x, y, mask, color=None, lw=None, ls_name="formal"):
    """Draw y(x) with the samples where mask is True (outside the validity domain, rapid,
    sub-ns...) as a dotted GRAY line of the same width and the remainder in `color`."""
    x, y, mask = np.asarray(x, float), np.asarray(y, float), np.asarray(mask, bool)
    edge = mask.copy()
    edge[1:] |= mask[:-1]
    edge[:-1] |= mask[1:]
    lw = lw or LW["data"]
    ax.plot(x, np.ma.masked_where(edge, y), color=color or INK, lw=lw, zorder=3)
    ax.plot(x, np.ma.masked_where(~edge, y), color=GRAY, lw=lw, ls=ls(ls_name), zorder=3)


# ============================================================================ JART voltage convention (DEC-VOLT-CONV)
# Tutorial convention (manuscript, claims_section02/03/04): v_m = V(OE) - V(AE), SET at positive v_m.
# Native convention (model_jart.md, JART-TUD code):         v_M = V(AE) - V(OE) = -v_m, SET at negative v_M.
# The tutorial convention is the default on every Part II JART axis. The native convention is
# only for quoting a model spec and must be requested by name.
JART_CONVENTION = "tutorial"
JART_BANDS = {                                    # fitted kinetic bands (V), lo < hi
    "tutorial": {"set": (0.6, 1.1), "reset": (-1.2, -0.9)},
    "native": {"set": (-1.1, -0.6), "reset": (0.9, 1.2)},
}
VOLT_SYMBOL = {"tutorial": r"v_{\mathrm{m}}", "native": r"v_{\mathrm{M}}"}
VOLT_DEFINITION = {"tutorial": ("v_{\\mathrm{m}} = V(\\mathrm{OE}) - V(\\mathrm{AE})", "positive"),
                   "native": ("v_{\\mathrm{M}} = V(\\mathrm{AE}) - V(\\mathrm{OE})", "negative")}
BAND_CLASSES = ("over_reset", "reset", "sub_band", "set", "over_set")   # in order along the tutorial axis


def _conv(convention):
    c = JART_CONVENTION if convention is None else convention
    if c not in JART_BANDS:
        raise ValueError(f"unknown voltage convention {convention!r}, expected one of {sorted(JART_BANDS)}")
    return c


def to_convention(v, src, dst):
    """Convert voltages between the two conventions (v_M = -v_m). Same convention: unchanged."""
    return np.asarray(v, float) * (1.0 if _conv(src) == _conv(dst) else -1.0)


def jart_band_limits(convention=None):
    """{'set': (lo, hi), 'reset': (lo, hi)} in volts in the given convention (default: tutorial)."""
    return {k: tuple(v) for k, v in JART_BANDS[_conv(convention)].items()}


def voltage_label(convention=None, unit="V"):
    """Axis label that names the convention actually plotted, e.g. '$v_{\\mathrm{m}}$ (V)'."""
    return rf"${VOLT_SYMBOL[_conv(convention)]}$ ({unit})"


def voltage_caption(convention=None):
    """LaTeX sentences for the caption: terminal convention (stated once per caption, spec 7.3)
    and the fitted bands. Numbers come from JART_BANDS, so the caption cannot drift from the plot."""
    c = _conv(convention)
    b = JART_BANDS[c]
    dfn, sgn = VOLT_DEFINITION[c]
    f = lambda x: ("+" if x > 0 else "-") + f"{abs(x):.1f}"      # noqa: E731
    return (f"Voltages follow the {c} convention ${dfn}$, so SET occurs at {sgn} ${VOLT_SYMBOL[c]}$. "
            f"Hatched bands mark the fitted kinetic range, SET from ${f(b['set'][0])}$ to ${f(b['set'][1])}$ V "
            f"and RESET from ${f(b['reset'][0])}$ to ${f(b['reset'][1])}$ V.")


def jart_validity_bands(ax, convention=None, orient="y", labels=True):
    """Shade and mark both fitted JART bands on a voltage axis (orient 'y' for voltage on y, 'x'
    for voltage on x). The limits are chosen from the convention (default tutorial: SET
    [+0.6, +1.1] V, RESET [-1.2, -0.9] V), so a band can never land on the wrong polarity.
    The caller must set the axis label with voltage_label(convention). labels: True for the
    text 'fitted SET' / 'fitted RESET', False for none, or a (set_text, reset_text) pair.
    Returns the limits used."""
    c = _conv(convention)
    b = JART_BANDS[c]
    if labels is True:
        labels = ("fitted SET", "fitted RESET")
    elif not labels:
        labels = (None, None)
    validity_band(ax, "set", *b["set"], orient=orient, label=labels[0])
    validity_band(ax, "reset", *b["reset"], orient=orient, label=labels[1])
    return jart_band_limits(c)


def classify_device_voltage(v, t=None, convention=None, tol=1e-9, masks=False):
    """Classify a device-voltage trace against the fitted JART bands.

    v: device voltage samples in `convention` (default tutorial). t: sample times, optional.
    With t the fractions are DWELL-TIME fractions, with v taken as piecewise linear between
    samples (exact for PWL sources and step edges stored as repeated times, second order for a
    smooth trace). Without t they are sample-count fractions. tol (V) absorbs round-off only:
    the four band edges belong to the bands.

    Five classes along the tutorial axis, named physically so they do not depend on the
    convention requested: over_reset (v_m < -1.2 V), reset (-1.2..-0.9), sub_band (-0.9..+0.6,
    the rest level and weak drive between the bands, kinetics not calibrated there), set
    (+0.6..+1.1), over_set (v_m > +1.1 V). in_band = set + reset. out_of_band = the rest.
    over_band = over_set + over_reset is the extrapolation to report under DEC-VALIDITY-BANDS.
    driven_in_band = in_band / (in_band + over_band) is the in-band share of the time the device
    is driven beyond the rest zone (nan if never driven). exceeds_band is True when any sample
    lies beyond an outer band edge. Raises ValueError on non-finite voltage (a failed run).
    masks=True adds per-sample boolean arrays (e.g. for formal_segments)."""
    c = _conv(convention)
    v = np.asarray(v, float).ravel()
    if v.size == 0:
        raise ValueError("empty voltage trace")
    if not np.all(np.isfinite(v)):
        raise ValueError("non-finite device voltage in trace")
    vt = to_convention(v, c, "tutorial")
    (lo_s, hi_s), (lo_r, hi_r) = JART_BANDS["tutorial"]["set"], JART_BANDS["tutorial"]["reset"]
    cuts = np.array([lo_r - tol, hi_r + tol, lo_s - tol, hi_s + tol])
    bounds = np.concatenate(([-np.inf], cuts, [np.inf]))
    # per-sample class index 0..4 (BAND_CLASSES order): closed bands, edges included
    idx = np.searchsorted(cuts, vt, side="right")
    sample_masks = {name: idx == k for k, name in enumerate(BAND_CLASSES)}
    if t is None:
        weighting, n_eff = "samples", float(vt.size)
        dwell = np.array([m.sum() for m in sample_masks.values()], float)
    else:
        t = np.asarray(t, float).ravel()
        if t.shape != v.shape or t.size < 2 or not np.all(np.isfinite(t)):
            raise ValueError("t must be finite, have at least 2 samples and match v")
        dt = np.diff(t)
        if np.any(dt < 0):
            raise ValueError("t must be non-decreasing")
        weighting, n_eff = "time", float(t[-1] - t[0])
        if n_eff <= 0.0:
            raise ValueError("trace has zero duration")
        a, b = vt[:-1], vt[1:]
        lo_seg, hi_seg = np.minimum(a, b), np.maximum(a, b)
        span = hi_seg - lo_seg
        flat = span <= tol                                   # constant segment: class of its mid value
        cls_mid = np.searchsorted(cuts, 0.5 * (a + b), side="right")
        dwell = np.zeros(5)
        for k in range(5):
            ov = np.clip(np.minimum(hi_seg, bounds[k + 1]) - np.maximum(lo_seg, bounds[k]), 0.0, None)
            frac = np.where(flat, (cls_mid == k).astype(float), ov / np.where(flat, 1.0, span))
            dwell[k] = float(np.sum(dt * frac))
    fr = dict(zip(BAND_CLASSES, (dwell / n_eff).tolist()))
    in_band = fr["set"] + fr["reset"]
    over_band = fr["over_set"] + fr["over_reset"]
    driven = in_band + over_band
    excess = float(max(vt.max() - hi_s, lo_r - vt.min(), 0.0))
    res = dict(convention=c, bands=jart_band_limits(c), weighting=weighting, n_samples=int(v.size),
               fractions=fr, in_band=in_band, out_of_band=fr["sub_band"] + over_band, over_band=over_band,
               driven_in_band=(in_band / driven) if driven > 0 else float("nan"),
               exceeds_band=excess > tol, max_excess_V=excess if excess > tol else 0.0,
               v_min=float(v.min()), v_max=float(v.max()))
    if t is not None:
        res["dwell"] = dict(zip(BAND_CLASSES, dwell.tolist()))
    pc = lambda x: f"{100.0 * x:.1f}%"                       # noqa: E731
    res["summary"] = (f"{c} convention, {weighting}-weighted: in-band {pc(in_band)} "
                      f"(SET {pc(fr['set'])}, RESET {pc(fr['reset'])}), between bands {pc(fr['sub_band'])}, "
                      f"beyond bands {pc(over_band)}; v in [{v.min():+.3f}, {v.max():+.3f}] V"
                      + (f"; exceeds the fitted range by {res['max_excess_V']:.3f} V" if res["exceeds_band"] else ""))
    if masks:
        res["masks"] = dict(sample_masks, in_band=sample_masks["set"] | sample_masks["reset"],
                            out_of_band=~(sample_masks["set"] | sample_masks["reset"]))
    return res


# ============================================================================ bi-symmetric log (Part I appendix)
C_PARTI = 1.0 / math.log(10.0)       # Part I default, unit slope at the origin
EPS_F = 1e-3                         # accepted speed floor of Section 2 (s^-1)


def bisymlog(x, C=C_PARTI):
    """Webber (2012) transform used for every DRM in Part I: sign(x) log10(1 + |x|/C)."""
    x = np.asarray(x, float)
    return np.sign(x) * np.log10(1.0 + np.abs(x) / C)


def inv_bisymlog(y, C=C_PARTI):
    y = np.asarray(y, float)
    return np.sign(y) * C * (10.0 ** np.abs(y) - 1.0)


def bisymlog_axis(ax, which="y", C=C_PARTI, dmin=-6, dmax=12, step=2, lim=None):
    """Put transformed data on `which` and label the ticks with the UNtransformed values
    (0 and +-10^k), as Part I does. dmin..dmax are decades; step thins the labels."""
    ks = list(range(dmin, dmax + 1, step))
    vals = [-(10.0 ** k) for k in reversed(ks)] + [0.0] + [10.0 ** k for k in ks]
    pos = [float(bisymlog(v, C)) for v in vals]
    labs = []
    for v in vals:
        if v == 0:
            labs.append("0")
        else:
            k = int(round(math.log10(abs(v))))
            labs.append(("−" if v < 0 else "") + rf"$10^{{{k}}}$")
    if which == "y":
        ax.set_yticks(pos)
        ax.set_yticklabels(labs)
        if lim is not None:
            ax.set_ylim(*[float(bisymlog(v, C)) for v in lim])
    else:
        ax.set_xticks(pos)
        ax.set_xticklabels(labs)
        if lim is not None:
            ax.set_xlim(*[float(bisymlog(v, C)) for v in lim])


def frozen_band(ax, eps=EPS_F, C=C_PARTI, label="frozen"):
    """Light band for |xdot| < eps on a bisymlog y axis (the 'slowing is not equilibrium' floor)."""
    h = float(bisymlog(eps, C))
    ax.axhspan(-h, h, facecolor=LIGHT, edgecolor="none", zorder=0, lw=0)
    for v in (-h, h):
        ax.axhline(v, color=MUTE, lw=LW["band_edge"], ls=ls("guide"), zorder=0.6)
    if label:
        ax.text(0.99, h + 0.02 * (ax.get_ylim()[1] - ax.get_ylim()[0]), label,
                transform=ax.get_yaxis_transform(), ha="right", va="bottom", fontsize=FS["small"],
                color=GRAY, zorder=1)


def equilibria_1d(x, f):
    """Zeros of f(x) by linear interpolation, with stability: 'stable' where f goes + to - as x
    increases, 'unstable' where it goes - to +. Returns a list of (x_star, kind). Exact zeros
    on the grid are classified from their two neighbours; zeros at the end points are skipped."""
    x, f = np.asarray(x, float), np.asarray(f, float)
    sg = np.sign(f)
    out = []
    for i in range(len(x) - 1):
        if sg[i] == 0:
            if i > 0 and sg[i - 1] != 0 and sg[i + 1] != 0 and sg[i - 1] != sg[i + 1]:
                out.append((float(x[i]), "stable" if sg[i - 1] > 0 else "unstable"))
        elif sg[i] * sg[i + 1] < 0:
            xs = x[i] - f[i] * (x[i + 1] - x[i]) / (f[i + 1] - f[i])
            out.append((float(xs), "stable" if f[i] > 0 else "unstable"))
    return out


# ============================================================================ tangent arrows (the DRM arrow convention)
class TangentArrows(Artist):
    """Arrowheads that lie ON a plotted curve and point along the curve's tangent AS DRAWN.

    The tangent is measured in display space at draw time (after limits, scales, layout and dpi
    are final), so it is correct on linear, log, symlog and bisymlog axes and for any aspect
    ratio. Physical derivatives are never converted to angles in data space (that was the
    Part I Fig. 8 error). direction is +1 (head points toward later samples), -1 (toward
    earlier samples) or an array of such values per sample. For a DRM pass x as the state grid
    and direction = np.sign(xdot): the head points the way the state moves. mask (bool per
    sample) restricts arrows to the True samples (e.g. above the frozen floor)."""

    def __init__(self, ax, x, y, n=3, direction=1, mask=None, color=None, head=6.0, half_width=2.2,
                 positions=None, zorder=6):
        super().__init__()
        x, y = np.asarray(x, float), np.asarray(y, float)
        ok = np.isfinite(x) & np.isfinite(y)
        self.x, self.y = x[ok], y[ok]
        d = np.broadcast_to(np.asarray(direction, float), x.shape)[ok]
        self.dir = np.where(d >= 0, 1.0, -1.0)
        self.mask = np.ones_like(self.x, bool) if mask is None else np.asarray(mask, bool)[ok]
        self.n, self.positions = n, positions
        self.color = color or INK
        self.head, self.hw = head, half_width
        self.set_zorder(zorder)
        ax.add_artist(self)
        self._ax = ax

    def _px_per_pt(self, renderer=None):
        if renderer is None:
            renderer = self._ax.figure.canvas.get_renderer()
        return renderer.points_to_pixels(1.0)

    def heads(self, renderer=None):
        """List of (position_px, unit_tangent_px) in display space, in the travel direction."""
        k = self._px_per_pt(renderer)
        P = self._ax.transData.transform(np.column_stack([self.x, self.y]))
        if len(P) < 2:
            return []
        seg = np.hypot(*np.diff(P, axis=0).T)
        s = np.concatenate([[0.0], np.cumsum(seg)])
        if s[-1] <= 0:
            return []
        segok = self.mask[:-1] & self.mask[1:]
        cm = np.concatenate([[0.0], np.cumsum(np.where(segok, seg, 0.0))])
        if cm[-1] <= 0:
            return []
        fr = self.positions if self.positions is not None else (np.arange(self.n) + 0.5) / self.n
        out = []
        delta = 0.8 * self.head * k
        for f in fr:
            sm = f * cm[-1]
            i = int(np.clip(np.searchsorted(cm, sm, side="right") - 1, 0, len(seg) - 1))
            while i < len(seg) - 1 and not segok[i]:
                i += 1
            frac = 0.0 if seg[i] == 0 else np.clip((sm - cm[i]) / seg[i], 0, 1) if segok[i] else 0.0
            s0 = s[i] + frac * seg[i]
            a, b = max(s0 - delta, 0.0), min(s0 + delta, s[-1])
            if b - a < 1e-9:
                continue
            pa = np.array([np.interp(a, s, P[:, 0]), np.interp(a, s, P[:, 1])])
            pb = np.array([np.interp(b, s, P[:, 0]), np.interp(b, s, P[:, 1])])
            pc = np.array([np.interp(s0, s, P[:, 0]), np.interp(s0, s, P[:, 1])])
            u = (pb - pa) / np.hypot(*(pb - pa))
            out.append((pc, u * self.dir[i]))
        return out

    def draw(self, renderer):
        if not self.get_visible():
            return
        k = renderer.points_to_pixels(1.0)
        for pc, u in self.heads(renderer):
            n = np.array([-u[1], u[0]])
            tip = pc + 0.5 * self.head * k * u
            base = pc - 0.5 * self.head * k * u
            verts = np.array([tip, base + self.hw * k * n, base - self.hw * k * n])
            patch = Polygon(verts, closed=True, fc=self.color, ec=WHITE, lw=0.3,
                            transform=IdentityTransform())
            patch.set_figure(self.figure)
            patch.draw(renderer)


def tangent_arrows(ax, x, y, **kw):
    return TangentArrows(ax, x, y, **kw)


def drm_curve(ax, x, xdot, color=None, ls_="-", lw=None, n_arrows=2, C=C_PARTI, eps=None, zorder=3):
    """One State Dynamic Route on a bisymlog axis. Arrowheads sit on the curve, follow its
    display tangent and point the way the state moves (right where xdot > 0, left where < 0).
    No arrows where |xdot| <= eps (frozen). Returns the transformed y."""
    x, xdot = np.asarray(x, float), np.asarray(xdot, float)
    y = bisymlog(xdot, C)
    ax.plot(x, y, color=color or INK, ls=ls_, lw=lw or LW["data"], zorder=zorder)
    floor = C if eps is None else eps
    TangentArrows(ax, x, y, n=n_arrows, direction=np.sign(xdot), mask=np.abs(xdot) > floor,
                  color=color or INK)
    return y


# ============================================================================ direction fields (phase planes)
class FlowField(PolyCollection):
    """Unit-length arrows that point along the flow AS DRAWN, for any axis units, scales and
    aspect. (U, V) are the physical derivatives (dX/dt, dY/dt). Each is mapped to display
    space with the local derivative of the axis transform before the angle is taken, so the
    arrow direction equals the direction a trajectory has on the page. Length is in points.
    speed (optional) colours the arrows on CMAP_SPEED_ARROWS with `norm`. Samples with
    speed < floor are drawn as small GHOST dots (frozen) by the helper direction_field."""

    def __init__(self, ax, X, Y, U, V, speed=None, norm=None, length=7.0, shaft=0.55, head=3.2,
                 half_head=1.5, color=None, cmap=None):
        super().__init__([np.zeros((3, 2))], closed=True)
        self._ax = ax
        self.X, self.Y = np.ravel(X).astype(float), np.ravel(Y).astype(float)
        self.U, self.V = np.ravel(U).astype(float), np.ravel(V).astype(float)
        self.length, self.shaft, self.head, self.half_head = length, shaft, head, half_head
        self.set_transform(IdentityTransform())
        self.set_edgecolor("none")
        if speed is not None:
            self.set_array(np.ravel(speed).astype(float))
            self.set_cmap(cmap or CMAP_SPEED_ARROWS)
            if norm is not None:
                self.set_norm(norm)
            else:
                self.autoscale_None()
        else:
            self.set_facecolor(color or MUTE)
        ax.add_collection(self, autolim=False)

    def _dir_px(self):
        """Unit flow direction in display space at every sample (Jacobian of transData)."""
        tr = self._ax.transData
        P = tr.transform(np.column_stack([self.X, self.Y]))
        # local Jacobian by a symmetric difference of 1 percent of the axis range
        x0, x1 = self._ax.get_xlim()
        y0, y1 = self._ax.get_ylim()
        hx, hy = 1e-4 * (x1 - x0), 1e-4 * (y1 - y0)
        dpx = (tr.transform(np.column_stack([self.X + hx, self.Y])) - tr.transform(
            np.column_stack([self.X - hx, self.Y]))) / (2 * hx)
        dpy = (tr.transform(np.column_stack([self.X, self.Y + hy])) - tr.transform(
            np.column_stack([self.X, self.Y - hy]))) / (2 * hy)
        D = dpx * self.U[:, None] + dpy * self.V[:, None]
        n = np.hypot(D[:, 0], D[:, 1])
        with np.errstate(invalid="ignore", divide="ignore"):
            u = np.where(n[:, None] > 0, D / n[:, None], 0.0)
        return P, u, n > 0

    def arrows_display(self):
        P, u, mv = self._dir_px()
        return P, u, mv

    def draw(self, renderer):
        k = renderer.points_to_pixels(1.0)
        P, u, mv = self._dir_px()
        L, w, h, hw = self.length * k, self.shaft * k / 2, self.head * k, self.half_head * k
        verts = []
        for p, d, m in zip(P, u, mv):
            if not m:
                verts.append(np.repeat(p[None, :], 7, axis=0))   # zero-area polygon
                continue
            nrm = np.array([-d[1], d[0]])
            t0, t1, t2 = p - 0.5 * L * d, p + (0.5 * L - h) * d, p + 0.5 * L * d
            verts.append(np.array([t0 + w * nrm, t1 + w * nrm, t1 + hw * nrm, t2, t1 - hw * nrm,
                                   t1 - w * nrm, t0 - w * nrm]))
        self.set_verts(verts)
        super().draw(renderer)


def direction_field(ax, X, Y, U, V, speed=None, norm=None, floor=None, length=7.0, color=None,
                    rasterize_above=400):
    """See FlowField. floor: samples with speed < floor are plotted as GHOST dots, not arrows."""
    X, Y, U, V = (np.ravel(a).astype(float) for a in (X, Y, U, V))
    spd = None if speed is None else np.ravel(speed).astype(float)
    fro = (U == 0) & (V == 0)
    if floor is not None and spd is not None:
        fro |= spd < floor
    if np.any(fro):
        ax.plot(X[fro], Y[fro], ".", ms=1.6, color=GHOST, zorder=1.5, ls="none")
        keep = ~fro
        X, Y, U, V = X[keep], Y[keep], U[keep], V[keep]
        spd = None if spd is None else spd[keep]
    q = FlowField(ax, X, Y, U, V, speed=spd, norm=norm, length=length, color=color)
    q.set_zorder(2)
    if len(X) > rasterize_above:
        q.set_rasterized(True)
    return q


def axis_speed(ax, U, V):
    """Speed of a planar flow in AXIS LENGTHS PER SECOND, hypot(U/(x1-x0), V/(y1-y0)), for planes
    whose axes carry different units. For a normalised [0,1] x [0,1] plane it equals the usual
    speed. Say so in the caption of every speed-coloured plane. Use the final axis limits."""
    x0, x1 = ax.get_xlim()
    y0, y1 = ax.get_ylim()
    return np.hypot(np.asarray(U, float) / (x1 - x0), np.asarray(V, float) / (y1 - y0))


def speed_colorbar(fig, mappable, ax, label=r"$|\dot{x}|$ (s$^{-1}$)", ticks=None):
    cb = fig.colorbar(mappable, ax=ax, fraction=0.05, pad=0.02, aspect=30)
    cb.outline.set_visible(False)
    cb.ax.tick_params(labelsize=FS["tick"], length=2, width=0.5, color=GRAY)
    cb.set_label(label, fontsize=FS["label"], color=INK, labelpad=2)
    if ticks is not None:
        cb.set_ticks(ticks)
    return cb


# ============================================================================ automated checks
def audit_pdf(path):
    """Inspect a PDF with the standard library only. Returns a dict with the page size in bp,
    the set of text sizes actually painted (from Tf operators, text matrices checked for unit
    scale), the font base names, and flags for Type 3 fonts and raster images."""
    raw = open(path, "rb").read()
    sizes, tm_bad = [], 0
    for m in re.finditer(rb"stream\r?\n(.*?)\r?\nendstream", raw, re.S):
        b = m.group(1)
        try:
            b = zlib.decompress(b)
        except Exception:
            pass
        if b" Tf" not in b:
            continue
        sizes += [float(v) for v in re.findall(rb"/F[\w.]+ ([\d.]+) Tf", b)]
        for tm in re.findall(rb"([-\d.]+) ([-\d.]+) ([-\d.]+) ([-\d.]+) [-\d.]+ [-\d.]+ Tm", b):
            a, bb = float(tm[0]), float(tm[1])
            if abs(math.hypot(a, bb) - 1.0) > 1e-3:
                tm_bad += 1
    mb = re.search(rb"/MediaBox\s*\[\s*([-\d.]+)\s+([-\d.]+)\s+([-\d.]+)\s+([-\d.]+)\s*\]", raw)
    box = [float(v) for v in mb.groups()] if mb else None
    fonts = sorted({f.decode("latin1") for f in re.findall(rb"/BaseFont\s*/([^\s/\]>]+)", raw)})
    return dict(width_bp=box[2] - box[0] if box else None, height_bp=box[3] - box[1] if box else None,
                min_size=min(sizes) if sizes else None, sizes=sorted(set(sizes)),
                fonts=fonts, type3=b"/Subtype /Type3" in raw or b"/Subtype/Type3" in raw,
                images=len(re.findall(rb"/Subtype\s*/Image", raw)), bad_tm=tm_bad,
                sha256=hashlib.sha256(raw).hexdigest())


def check_pdf(path, width=None):
    """Acceptance check of a finished figure file. width: 'w1', 'w2' or None. Returns
    (issues, audit). Empty issues means the file meets the spec."""
    a = audit_pdf(path)
    issues = []
    if a["min_size"] is None:
        issues.append("no text found in the PDF")
    elif a["min_size"] < FLOOR_PT - 1e-6:
        issues.append(f"smallest painted text is {a['min_size']} pt (floor {FLOOR_PT})")
    if a["type3"]:
        issues.append("Type 3 font present (set pdf.fonttype 42)")
    if a["bad_tm"]:
        issues.append(f"{a['bad_tm']} text matrices with non-unit scale")
    if width is not None and a["width_bp"] is not None and abs(a["width_bp"] - WIDTH[width] * 72.0) > 0.6:
        issues.append(f"page width {a['width_bp']:.2f} bp, expected {WIDTH[width] * 72.0:.2f} bp for {width}")
    if a["height_bp"] is not None and a["height_bp"] > TEXTHEIGHT_IN * 72.0:
        issues.append("figure is taller than the text block")
    for f in a["fonts"]:
        if not re.match(r"^[A-Z]{6}\+", f):
            issues.append(f"font {f} is not an embedded subset")
        if "DejaVu" in f:
            issues.append(f"fallback font {f} in use")
    return issues, a


_SCRIPT_RE = re.compile(r"[\^_]")
_NESTED_RE = re.compile(r"[\^_]\{[^{}]*[\^_]")


def lint_figure(fig, expect_width=("w1", "w2")):
    """Rule check on a drawn figure. Returns a list of strings, empty when the figure complies."""
    issues = []
    fig.canvas.draw()
    wi = fig.get_size_inches()[0]
    if expect_width and not any(abs(wi - WIDTH[w]) < 0.006 for w in expect_width):
        issues.append(f"figure width {wi:.3f} in is neither W1 nor W2")
    if getattr(fig, "_suptitle", None) is not None and fig._suptitle.get_text():
        issues.append("figure suptitle present")
    for ax in fig.axes:
        if ax.get_title("center"):
            issues.append(f"centre title {ax.get_title('center')!r}")
        lt = ax.get_title("left")
        if lt and not re.fullmatch(r"\([a-z]\)", lt):
            issues.append(f"left title slot holds {lt!r}, only a panel letter '(a)' is allowed")
        rt = ax.get_title("right")
        if rt and len(rt.split()) > 2:
            issues.append(f"right title {rt!r} is longer than two words")
    for t in fig.findobj(Text):
        s = t.get_text()
        if not s.strip() or not t.get_visible():
            continue
        fs = t.get_fontsize()
        if fs < FLOOR_PT:
            issues.append(f"text {s!r} is {fs:.2f} pt (floor {FLOOR_PT})")
        if "$" in s and _SCRIPT_RE.search(s) and fs < MATH_MIN_PT - 1e-9:
            issues.append(f"math with scripts {s!r} at {fs:.2f} pt (scripts < {FLOOR_PT} pt)")
        if _NESTED_RE.search(s):
            issues.append(f"nested script in {s!r}")
        for bad, name in ((":", "colon"), (";", "semicolon"), ("—", "em dash")):
            if bad in s:
                issues.append(f"{name} in text {s!r}")
    for ax in fig.axes:
        items = [(t.get_text(), Text.get_window_extent(t)) for t in ax.texts   # text box only, without the leader arrow
                 if t.get_visible() and t.get_text().strip()]
        for i in range(len(items)):
            for j in range(i + 1, len(items)):
                bi, bj = items[i][1], items[j][1]
                if bi.overlaps(bj) and bi.width > 0 and bj.width > 0:
                    issues.append(f"labels {items[i][0]!r} and {items[j][0]!r} overlap")
    for a in fig.findobj():
        try:
            al = a.get_alpha()
        except Exception:
            continue
        if al is not None and np.all(np.asarray(al) < 1) and a.get_visible():
            if isinstance(a, (Text,)) or "Spine" in type(a).__name__:
                continue
            issues.append(f"transparency (alpha={al}) on {type(a).__name__}")
    return issues


def palette_report(name=None):
    """Table of role colours: L*, contrast, and pairwise greyscale / colour-vision separation."""
    P = PALETTES[name or PALETTE_NAME]
    toks = ["INK", "ROSE", "TEAL", "AMBER", "SLATE", "GRAY", "MUTE", "GHOST"]
    rep = {"levels": {t: (P[t], round(float(lab(P[t])[0]), 1), round(float(contrast_white(P[t])), 2))
                      for t in toks}, "pairs": {}}
    # style v3, approved 2026-11-19: SLATE-GRAY (the pair the new SLATE lifts) and TEAL-MUTE (the
    # named tier-2 exception carried by rule B1) are reported too
    for a, b in [("TEAL", "ROSE"), ("TEAL", "AMBER"), ("ROSE", "AMBER"), ("TEAL", "GRAY"),
                 ("TEAL", "SLATE"), ("ROSE", "SLATE"), ("INK", "ROSE"), ("INK", "TEAL"),
                 ("INK", "SLATE"), ("SLATE", "GRAY"), ("TEAL", "MUTE")]:
        rep["pairs"][f"{a}-{b}"] = {k: round(float(v), 1) for k, v in pair_report(P[a], P[b]).items()}
    return rep


set_palette("print")


def _cli(argv):  # pragma: no cover
    """python3 partii_style.py selftest | check [w1|w2] file.pdf ... | palette"""
    if not argv or argv[0] == "selftest":
        sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
        from partii_selftest import main
        return main()
    if argv[0] == "check":
        w = argv[1] if argv[1] in WIDTH else None
        bad = 0
        for f in argv[2 if w else 1:]:
            iss, a = check_pdf(f, w)
            print(("OK   " if not iss else "FAIL ") + f + ("" if not iss else "  " + "; ".join(iss)))
            bad += bool(iss)
        return 1 if bad else 0
    if argv[0] == "palette":
        import json
        print(json.dumps(palette_report(argv[1] if len(argv) > 1 else None), indent=1))
        return 0
    print(_cli.__doc__)
    return 2


if __name__ == "__main__":  # pragma: no cover
    sys.exit(_cli(sys.argv[1:]))
