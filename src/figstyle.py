"""
figstyle.py — visual system for the manuscript.

Journal constraints (journal figure guidelines): width 6.68-19.05 cm, height up
to 22.23 cm; Arial, Times or Symbol only, 8-12 pt; TIFF (LZW, flattened, no
alpha) or EPS; RGB; 300-600 dpi. Here: Arial throughout, 8 pt text, 9 pt
titles, 12 pt bold upper-case panel letters; TIFF at 450 dpi for submission,
PDF and PNG for review copies.

Colour does one job per mark (palette validated for colour-vision deficiency
with the dataviz skill's validator; all-pairs CVD dE 10.3):
  polarity  DEPLETED vermillion / RETAINED blue / NS grey, and the diverging
            map for signed correlations (negative = vermillion)
  identity  EXC wine / INH bluish green
  tests     PERM (label permutation) grey / MATCHED (identity matched) black;
            no hue, so they never compete with polarity or identity
Arial faces are read from <repo>/fonts_arial or AD_ARIAL_DIR.
"""
import glob, os
import numpy as np
import matplotlib as mpl
from matplotlib import font_manager
from matplotlib.colors import LinearSegmentedColormap

MM = 1 / 25.4
WIDTH = 190 * MM
MAX_H = 222 * MM
DPI_TIFF = 450

DEPLETED, RETAINED, NS = "#D55E00", "#0072B2", "#BDBDBD"
EXC, INH = "#AA3377", "#009E73"
INK, INK2, GRID = "#1A1A1A", "#595959", "#D9D9D9"
NULL_FILL, NULL_LINE = "#D9D9D9", "#7F7F7F"
PERM, MATCHED = "#9E9E9E", "#1A1A1A"
RHO_CMAP = LinearSegmentedColormap.from_list("rho", [DEPLETED, "#F1C6A8", "#F4F4F4", "#A9CCE6", RETAINED])

FS, FS_TITLE, FS_PANEL = 8.0, 9.0, 12.0
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FIGDIR = os.path.join(ROOT, "results", "figures_core")


def _fonts():
    for d in (os.environ.get("AD_ARIAL_DIR", ""), os.path.join(ROOT, "fonts_arial")):
        if d and os.path.isdir(d):
            for f in glob.glob(os.path.join(d, "*.ttf")):
                font_manager.fontManager.addfont(f)


def apply():
    _fonts()
    mpl.rcParams.update({
        "font.family": "sans-serif", "font.sans-serif": ["Arial"],
        "mathtext.fontset": "custom", "mathtext.rm": "Arial", "mathtext.it": "Arial:italic",
        "mathtext.bf": "Arial:bold", "mathtext.default": "regular",
        "pdf.fonttype": 42, "ps.fonttype": 42, "svg.fonttype": "none",
        "font.size": FS, "axes.labelsize": FS, "axes.titlesize": FS_TITLE,
        "xtick.labelsize": FS, "ytick.labelsize": FS, "legend.fontsize": FS,
        "axes.linewidth": 0.6, "axes.edgecolor": INK, "axes.labelcolor": INK,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.titlepad": 4.0, "axes.labelpad": 2.5,
        "xtick.major.width": 0.6, "ytick.major.width": 0.6,
        "xtick.major.size": 3.0, "ytick.major.size": 3.0,
        "xtick.major.pad": 2.0, "ytick.major.pad": 2.0,
        "xtick.color": INK, "ytick.color": INK,
        "lines.linewidth": 1.0, "lines.markersize": 4,
        "patch.linewidth": 0, "legend.frameon": False,
        "legend.handlelength": 1.2, "legend.handletextpad": 0.4,
        "legend.borderaxespad": 0.2, "legend.labelspacing": 0.3,
        "savefig.dpi": DPI_TIFF, "figure.dpi": 150,
    })


def panel(ax, letter):
    fig = ax.figure
    if not hasattr(fig, "_panel_letters"):
        fig._panel_letters = []
    fig._panel_letters.append((ax, letter))


def place_letters(fig):
    """Upper-case bold letter at the top-left of each panel's tight box; panels
    whose frames start at the same x share one letter x."""
    reg = getattr(fig, "_panel_letters", [])
    if not reg:
        return
    fig.canvas.draw(); r = fig.canvas.get_renderer(); inv = fig.transFigure.inverted()
    boxes = []
    for ax, letter in reg:
        tb = ax.get_tightbbox(r)
        (x0, _), (_, y1) = inv.transform([(tb.x0, tb.y0), (tb.x1, tb.y1)])
        boxes.append((ax, letter, x0, y1, ax.get_position().x0, ax.get_position().width))
    cols = []
    for b in sorted(boxes, key=lambda t: t[4]):
        if cols and abs(b[4] - cols[-1][0][4]) < 0.03:
            cols[-1].append(b)
        else:
            cols.append([b])
    pad = 2 / (fig.get_figwidth() * 72)
    for col in cols:
        narrow = min(b[5] for b in col)
        # a panel spanning several columns keeps its own letter position, so its
        # long labels do not drag the letters of the single-column panels
        rest = [b for b in col if b[5] <= 1.4 * narrow]
        x = min(b[2] for b in rest) - pad
        for ax, letter, x0, ytop, _, wdt in col:
            xx = (x0 - pad) if wdt > 1.4 * narrow else x
            t = fig.text(xx, ytop, letter, fontsize=FS_PANEL, fontweight="bold", ha="right", va="top", color=INK)
            bw = t.get_window_extent(r).width / fig.bbox.width
            if xx - bw < 0:                                        # keep the letter inside the figure
                t.set_x(bw + pad / 2)


def title(ax, text, loc="left"):
    ax.set_title(text, loc=loc, fontsize=FS_TITLE, color=INK)


def note(ax, x, y, text, ha="left", va="top", color=INK2, **kw):
    ax.text(x, y, text, transform=ax.transAxes, ha=ha, va=va, fontsize=FS, color=color, **kw)


def pfmt(p, prefix=True):
    lab = r"$\it{P}$ = " if prefix else ""
    if p is None or not np.isfinite(p):
        return lab + "n.a."
    if p >= 0.001:
        return lab + f"{p:#.2g}".rstrip(".")
    m, e = f"{p:.1e}".split("e")
    return lab + rf"{m} × 10$^{{{int(e)}}}$"


def minus(s):
    return s.replace("-", "−")


# ---------------------------------------------------------------- overlap control
def _data_points(ax):
    """Display coordinates of every scatter point and line vertex drawn in ax."""
    pts = []
    for c in ax.collections:
        try:
            off = c.get_offsets()
            if len(off):
                pts.append(c.get_offset_transform().transform(off))
        except Exception:
            pass
    for ln in ax.lines:
        xy = ln.get_xydata()
        if len(xy) and ln.get_visible():
            t = ln.get_transform().transform(xy)
            if len(t) == 2:                                        # densify straight segments (axhline etc.)
                t = np.linspace(t[0], t[1], 60)
            pts.append(t)
    # filled areas (bars, histograms, fill_between): grid points inside each shape
    paths = [(p_.get_path(), p_.get_transform()) for p_ in ax.patches if p_.get_visible() and p_.get_gid() != "bg"]
    for c in ax.collections:
        if c.get_visible() and len(c.get_offsets()) <= 1 and c.get_gid() != "bg" and np.size(c.get_facecolor()):
            paths += [(pa, c.get_transform()) for pa in c.get_paths()]
    for pa, tr in paths:
        try:
            dp = tr.transform_path(pa); v = dp.vertices
        except Exception:
            continue
        if len(v) < 3:
            continue
        x0, y0 = v.min(0); x1, y1 = v.max(0)
        if (x1 - x0) * (y1 - y0) < 4:
            continue
        gx, gy = np.meshgrid(np.arange(x0, x1 + 1, 3), np.arange(y0, y1 + 1, 3))
        G = np.column_stack([gx.ravel(), gy.ravel()])
        inside = G[dp.contains_points(G)]
        pts.append(np.vstack([inside, v]) if len(inside) else v)
    return np.vstack(pts) if pts else np.empty((0, 2))


def _texts_in(ax):
    out = [t for t in ax.texts if t.get_text().strip()]
    leg = ax.get_legend()
    if leg is not None:
        out.append(leg)
    return out


def _hits(bb, P, pad=1.0):
    if len(P) == 0:
        return 0
    return int(np.sum((P[:, 0] > bb.x0 - pad) & (P[:, 0] < bb.x1 + pad) & (P[:, 1] > bb.y0 - pad) & (P[:, 1] < bb.y1 + pad)))


def free_note(ax, text, color=None, fontsize=None, order=("ur", "ul", "lr", "ll", "uc", "lc"), **kw):
    """Place a text box in the first corner of ax where it covers no data point,
    line or other text; if none is free, extend the y range and use the top."""
    fig = ax.figure
    pos = {"ur": (0.98, 0.98, "right", "top"), "ul": (0.02, 0.98, "left", "top"), "lr": (0.98, 0.02, "right", "bottom"),
           "ll": (0.02, 0.02, "left", "bottom"), "uc": (0.5, 0.98, "center", "top"), "lc": (0.5, 0.02, "center", "bottom")}
    for attempt in range(4):
        fig.canvas.draw(); r = fig.canvas.get_renderer(); P = _data_points(ax)
        others = [t.get_window_extent(r) for t in _texts_in(ax)]
        for k in order:
            x, y, ha, va = pos[k]
            t = ax.text(x, y, text, transform=ax.transAxes, ha=ha, va=va, fontsize=fontsize or FS, color=color or INK2, **kw)
            bb = t.get_window_extent(r)
            if _hits(bb, P) == 0 and not any(bb.overlaps(o) for o in others):
                return t
            t.remove()
        lo, hi = ax.get_ylim(); ax.set_ylim(lo, hi + 0.22 * (hi - lo))      # make head room and retry
    return ax.text(0.02, 0.98, text, transform=ax.transAxes, ha="left", va="top", fontsize=fontsize or FS, color=color or INK2, **kw)


def free_legend(ax, order=("upper left", "upper right", "lower right", "lower left", "upper center", "lower center",
                             "center left", "center right"), grow=0.2, **kw):
    """Legend in the first location where it covers no data and no text of ax;
    if none is free, give the y range head room and retry."""
    fig = ax.figure
    for attempt in range(5):
        for loc in order:
            leg = ax.legend(loc=loc, **kw); fig.canvas.draw(); r = fig.canvas.get_renderer()
            bb = leg.get_window_extent(r); P = _data_points(ax)
            others = [t.get_window_extent(r) for t in ax.texts if t.get_text().strip()]
            if _hits(bb, P, pad=1) == 0 and not any(bb.overlaps(o) for o in others):
                return leg
        lo, hi = ax.get_ylim()
        if ax.get_yscale() == "log":
            ax.set_ylim(lo, hi * 10 ** (grow * 4))
        else:
            ax.set_ylim(lo, hi + grow * (hi - lo))
    return ax.legend(loc=order[0], **kw)


def label_points(ax, items, fontsize=None, color=None):
    """items: (label, x, y) in data coordinates. Each label is placed at the
    nearest position (spiral search) where it covers no data point and no other
    label, joined to its anchor by a thin leader line."""
    fig = ax.figure; fig.canvas.draw(); r = fig.canvas.get_renderer()
    P = _data_points(ax); placed = []; axbb = ax.get_window_extent(r)
    for lab, x0, y0 in items:
        ax_xy = ax.transData.transform((x0, y0)); best = None
        for rad in np.arange(12, 140, 8):
            for ang in np.linspace(0, 2 * np.pi, 24, endpoint=False):
                xy = ax_xy + rad * np.array([np.cos(ang), np.sin(ang)])
                t = ax.text(*ax.transData.inverted().transform(xy), lab, ha="center", va="center", fontsize=fontsize or FS,
                            color=color or INK)
                bb = t.get_window_extent(r)
                ok = (_hits(bb, P, pad=2) == 0 and not any(bb.overlaps(o) for o in placed)
                      and bb.x0 > axbb.x0 and bb.x1 < axbb.x1 and bb.y0 > axbb.y0 and bb.y1 < axbb.y1)
                if ok:
                    best = (t, bb, xy); break
                t.remove()
            if best:
                break
        if best:
            t, bb, xy = best; placed.append(bb)
            ax.annotate("", xy=(x0, y0), xytext=tuple(ax.transData.inverted().transform(xy)),
                        arrowprops=dict(arrowstyle="-", color=INK2, lw=0.4, shrinkA=4, shrinkB=1))
        else:
            ax.text(x0, y0, lab, ha="center", va="center", fontsize=fontsize or FS, color=color or INK,
                    bbox=dict(boxstyle="round,pad=0.1", fc="white", ec="none"))


def _rect(t, r):
    """Corners (display) of a text's own, possibly rotated, rectangle."""
    bb = t.get_window_extent(r); th = np.deg2rad(t.get_rotation())
    if abs(np.sin(th)) < 1e-6:
        return np.array([[bb.x0, bb.y0], [bb.x1, bb.y0], [bb.x1, bb.y1], [bb.x0, bb.y1]])
    rot = t.get_rotation(); t.set_rotation(0); b0 = t.get_window_extent(r); t.set_rotation(rot)
    c = np.array([(bb.x0 + bb.x1) / 2, (bb.y0 + bb.y1) / 2]); w, h = b0.width / 2, b0.height / 2
    R = np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]])
    return c + np.array([[-w, -h], [w, -h], [w, h], [-w, h]]) @ R.T


def _poly_overlap(A, B, tol=1.0):
    """Separating-axis test for two convex quadrilaterals (allowing tol px of contact)."""
    for P in (A, B):
        for i in range(4):
            e = P[(i + 1) % 4] - P[i]; n = np.array([-e[1], e[0]]); n = n / (np.linalg.norm(n) + 1e-12)
            a, b = A @ n, B @ n
            if a.max() - tol <= b.min() or b.max() - tol <= a.min():
                return False
    return True


def check_overlaps(fig):
    """List text-text overlaps, texts covering data in their own axes, and texts
    spilling into another axes."""
    fig.canvas.draw(); r = fig.canvas.get_renderer(); issues = []
    axes = [a for a in fig.axes if a.get_visible()]
    items = []                                             # (owner axes or None, kind, bbox, label)
    for t in fig.texts:
        if t.get_text().strip():
            items.append((None, "letter", t.get_window_extent(r), t.get_text()))
    for leg in fig.legends:
        items.append((None, "figlegend", leg.get_window_extent(r), "figure legend"))
    for ax in axes:
        for t in (ax.title, ax._left_title, ax._right_title, ax.xaxis.label, ax.yaxis.label):
            if t.get_text().strip() and t.get_visible():
                items.append((ax, "label", t.get_window_extent(r), t.get_text()[:30]))
        ab = ax.get_window_extent(r)
        for axis_, t in ([("x", t) for t in ax.get_xticklabels()] + [("y", t) for t in ax.get_yticklabels()]) if ax.axison else []:
            if not (t.get_text().strip() and t.get_visible()):
                continue
            tb = t.get_window_extent(r); c = (tb.x0 + tb.x1) / 2 if axis_ == "x" else (tb.y0 + tb.y1) / 2
            lo, hi = (ab.x0, ab.x1) if axis_ == "x" else (ab.y0, ab.y1)
            if lo - 1 <= c <= hi + 1:                              # ticks outside the view are not drawn
                items.append((ax, axis_ + "tick", tb, t.get_text()[:20], _rect(t, r)))
        for t in ax.texts:
            if t.get_text().strip() and t.get_visible():
                items.append((ax, "text", t.get_window_extent(r), t.get_text()[:30].replace("\n", " ")))
        leg = ax.get_legend()
        if leg is not None:
            items.append((ax, "legend", leg.get_window_extent(r), "legend"))
    for i in range(len(items)):
        for j in range(i + 1, len(items)):
            a, b = items[i], items[j]
            if a[1].endswith("tick") and b[1].endswith("tick") and a[0] is b[0] and a[1] != b[1]:
                continue                                           # x and y ticks meeting at the origin
            if len(a) > 4 and len(b) > 4 and a[0] is b[0] and a[1] == b[1]:
                if _poly_overlap(a[4], b[4]):
                    issues.append(f"text overlap: '{a[3]}' x '{b[3]}'")
                continue
            if a[2].overlaps(b[2]):
                inter = (min(a[2].x1, b[2].x1) - max(a[2].x0, b[2].x0)) * (min(a[2].y1, b[2].y1) - max(a[2].y0, b[2].y0))
                if inter > 4:
                    issues.append(f"text overlap: '{a[3]}' x '{b[3]}'")
    for ax in axes:
        P = _data_points(ax)
        for t in _texts_in(ax):
            if getattr(t, "_allow_overlap", False):
                continue
            n = _hits(t.get_window_extent(r), P, pad=0)
            if n:
                lab = "legend" if t is ax.get_legend() else t.get_text()[:30].replace("\n", " ")
                issues.append(f"text over data ({n} pts): '{lab}' in '{ax.get_title(loc='left')[:22]}'")
    for leg in fig.legends:
        bb = leg.get_window_extent(r)
        for ax in axes:
            n = _hits(bb, _data_points(ax), pad=0)
            if n:
                issues.append(f"figure legend over data ({n} pts) in '{ax.get_title(loc='left')[:22]}'")
    for own, kind, bb, lab, *_ in items:
        if kind in ("letter",):
            continue
        if kind == "figlegend":
            for ax in axes:
                ab = ax.get_window_extent(r)
                if ax.axison and bb.overlaps(ab):
                    inter = (min(bb.x1, ab.x1) - max(bb.x0, ab.x0)) * (min(bb.y1, ab.y1) - max(bb.y0, ab.y0))
                    if inter > 4:
                        issues.append(f"figure legend inside panel '{ax.get_title(loc='left')[:22]}'")
            continue
        for ax in axes:
            if ax is own or own is None or (hasattr(ax, "_parent_axes") and ax._parent_axes is own):
                continue
            if own in getattr(ax, "child_axes", []) or ax in getattr(own, "child_axes", []):
                continue
            ab = ax.get_window_extent(r)
            if ax.axison and bb.overlaps(ab):
                inter = (min(bb.x1, ab.x1) - max(bb.x0, ab.x0)) * (min(bb.y1, ab.y1) - max(bb.y0, ab.y0))
                if inter > 4:
                    issues.append(f"spills into another panel: '{lab}'")
                    break
    W_, H_ = fig.bbox.width, fig.bbox.height
    for own, kind, bb, lab, *_ in items:
        if bb.x0 < -1 or bb.x1 > W_ + 1 or bb.y0 < -1 or bb.y1 > H_ + 1:
            issues.append(f"outside figure ({kind}): '{lab}' x {bb.x0:.0f}-{bb.x1:.0f} of {W_:.0f}, y {bb.y0:.0f}-{bb.y1:.0f} of {H_:.0f}")
    return sorted(set(issues))


def save(fig, name, outdir=None, max_w=190.5, max_h=222.3):
    """Fig<N>.tif (LZW, RGB, flattened) + PDF and PNG review copies.
    Width and height are checked against the journal limits (journal limits by default;
    170 x 225 mm for the BMC double column)."""
    from PIL import Image
    place_letters(fig)
    iss = check_overlaps(fig)
    for x in iss:
        print(f"    [{name}] {x}")
    outdir = outdir or FIGDIR
    os.makedirs(outdir, exist_ok=True)
    base = os.path.join(outdir, name)
    fig.savefig(base + ".pdf", bbox_inches="tight", pad_inches=0.03)
    fig.savefig(base + ".png", dpi=200, bbox_inches="tight", pad_inches=0.03, facecolor="white")
    tmp = base + "_tmp.png"
    fig.savefig(tmp, dpi=DPI_TIFF, bbox_inches="tight", pad_inches=0.03, facecolor="white")
    im = Image.open(tmp).convert("RGB")
    im.save(base + ".tif", compression="tiff_lzw", dpi=(DPI_TIFF, DPI_TIFF))
    os.remove(tmp)
    w_mm, h_mm = im.size[0] / DPI_TIFF * 25.4, im.size[1] / DPI_TIFF * 25.4
    flag = "" if (w_mm <= max_w and h_mm <= max_h) else "  <-- EXCEEDS JOURNAL LIMITS"
    print(f"  {name}: {w_mm:.0f} x {h_mm:.0f} mm, {os.path.getsize(base + '.tif') / 1e6:.1f} MB tif{flag}")


apply()
