"""
plotstyle.py — Helvetica publication style for figures.

Import and call set_style() at the
top of every figure script, or just `import plotstyle` (style is applied on import).
"""
import os
import matplotlib as mpl
from matplotlib import font_manager

DPI = 300  # raster output

# ---- Helvetica + Nature publication style -------------------------------
# register Helvetica (HPC rarely ships it). .ttc collections are supported;
# addfont works at runtime, so no matplotlib cache clearing is needed.
# Set AD_HELVETICA to a .ttf/.ttc if you have one; otherwise matplotlib's
# default sans-serif is used and figures render identically apart from the face.
HELVETICA_PATHS = [
    p for p in [
        os.environ.get("AD_HELVETICA", ""),
        os.path.expanduser("~/.fonts/Helvetica.ttf"),
        "/usr/share/fonts/truetype/helvetica/Helvetica.ttf",
    ] if p
]

# ggsci NPG (Nature Publishing Group) palette
NPG = [
    "#E64B35", "#4DBBD5", "#00A087", "#3C5488", "#F39B7F",
    "#8491B4", "#91D1C2", "#DC0000", "#7E6148", "#B09C85",
]


def npg_palette(n=None):
    """Return the NPG palette, optionally the first n colours (cycles if n > 10)."""
    if n is None:
        return list(NPG)
    return [NPG[i % len(NPG)] for i in range(n)]


def set_style(verbose=True):
    _hv = None
    for fp in HELVETICA_PATHS:
        if os.path.exists(fp):
            try:
                font_manager.fontManager.addfont(fp)
                _hv = fp
            except Exception as e:
                if verbose:
                    print(f"  could not register {fp}: {e}")
    if verbose:
        print("Helvetica file registered:", _hv or "none found -> will fall back")

    mpl.rcParams.update({
        "font.family":       "sans-serif",
        "font.sans-serif":   ["Helvetica", "Arial", "Nimbus Sans", "DejaVu Sans"],
        "pdf.fonttype":      42,   # editable text in Illustrator (Nature requirement)
        "ps.fonttype":       42,
        "svg.fonttype":      "none",
        "figure.dpi":        110,
        "savefig.dpi":       DPI,
        "savefig.bbox":      "tight",
        "axes.spines.top":   False,
        "axes.spines.right": False,
        "axes.linewidth":    0.8,
        "axes.labelsize":    8,
        "axes.titlesize":    9,
        "xtick.labelsize":   7,
        "ytick.labelsize":   7,
        "legend.fontsize":   7,
        "legend.frameon":    False,
        "xtick.major.width": 0.8,
        "ytick.major.width": 0.8,
        "lines.linewidth":   1.2,
        "font.size":         8,
        "axes.prop_cycle":   mpl.cycler(color=NPG),
    })

    _fp = font_manager.FontProperties(family=mpl.rcParams["font.sans-serif"])
    resolved = font_manager.FontProperties(
        fname=font_manager.findfont(_fp)).get_name()
    if verbose:
        print("Active sans-serif font ->", resolved)
        if "Helvetica" not in resolved:
            print("  Helvetica did not resolve. Check the .ttc path above and that")
            print("  'Helvetica' is in font.sans-serif; otherwise it falls back gracefully.")
        else:
            print("  (note: a .ttc registers regular Helvetica; bold may be synthesised)")
    return resolved


# apply on import so scripts can just `import plotstyle`
set_style(verbose=False)
