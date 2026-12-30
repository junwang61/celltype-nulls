"""
figures.py — main figures of the manuscript (revised version).
170 mm wide (BMC double column), Arial 8 pt, TIFF + PDF + PNG, via
figstyle.py. Every panel is read from a saved result table (illustrative
surrogates and layouts from figure_data_extra.py); the only computations here
are densities, least-squares lines, residuals for display and 2-D layouts.

Text never covers data: annotations are placed by figstyle.free_note,
legends by figstyle.free_legend, graph labels by figstyle.label_points
(leader lines); reference lines stop at the data so that they leave room for
text; every figure is checked by figstyle.check_overlaps when saved.

Usage: python src/figures_methods.py [1 2 3 4 5 6 7]
"""
import os, sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, FancyBboxPatch
from scipy import stats

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import figstyle as fs
from figstyle import (DEPLETED, RETAINED, EXC, INH, INK, INK2, GRID, NULL_FILL, NULL_LINE,
                          RHO_CMAP, MM, panel, title, pfmt, minus, free_note, free_legend, label_points)
import figures_core as fp
import celltype_nulls as cn

panel = lambda ax, letter: fs.panel(ax, letter.lower())          # BMC style: lower-case panel letters

ROOT = os.path.dirname(HERE); TAB = os.path.join(ROOT, "results", "tables")
OUT = os.environ.get("FIG_OUT", os.path.join(ROOT, "results", "figures"))     # revision 2: FIG_OUT=results/figures_r2
W = 170 * MM
T = lambda n, **k: pd.read_csv(os.path.join(TAB, n), **k)
SAVE = lambda fig, name: fs.save(fig, name, outdir=OUT, max_w=170.5, max_h=225.5)
METH = [("naive", "Naive", "#BDBDBD", "o"), ("stratified", "Within subclass", "#969696", "s"),
        ("fixed_effect", "Fixed effects", "#636363", "D"), ("msr", "MSR", "#6BAED6", "^"),
        ("variogram", "Variogram", "#08519C", "v")]
CLASS_LAB = {"exc": "Excitatory", "inh": "Inhibitory"}
CLS = {"exc": EXC, "inh": INH, "excitatory": EXC, "inhibitory": INH, "EN": EXC, "IN": INH}
LOCS = ("upper left", "upper right", "lower right", "lower left", "upper center", "lower center", "center left", "center right")
LOC = lambda first: (first,) + tuple(l for l in LOCS if l != first)
ALPHA_LINE = dict(color=DEPLETED, lw=0.7, ls=(0, (1, 1.5)))


# ----------------------------------------------------------------------------- helpers
def graph(ax, cls, vals=None, cmap=RHO_CMAP, lim=0.55, labels=True, min_label=3, size=True, outline=True):
    L = T("supertype_identity_layout.csv"); E = T("supertype_identity_edges.csv")
    L = L[L["class"] == cls].set_index("supertype"); E = E[E["class"] == cls]
    X, Y = L.mds_x, L.mds_y
    for a_, b_ in zip(E.a, E.b):
        ax.plot([X[a_], X[b_]], [Y[a_], Y[b_]], color="#DDDDDD", lw=0.45, zorder=1)
    v = L.rho if vals is None else vals
    s_ = (10 + 70 * np.sqrt(L.n_rna / L.n_rna.max())) if size else 12
    sig = L.significant.to_numpy() & outline
    sc = ax.scatter(X, Y, s=s_, c=v, cmap=cmap, vmin=-lim, vmax=lim, edgecolors=np.where(sig, INK, "white"),
                    linewidths=np.where(sig, 0.8, 0.3), zorder=3)
    ax.set_xticks([]); ax.set_yticks([]); ax.spines[:].set_visible(False)
    ax.set_aspect("equal", "datalim"); ax.margins(0.2 if labels else 0.04)
    if labels:
        label_points(ax, [(sub, g.mds_x.median(), g.mds_y.median()) for sub, g in L.groupby("subclass") if len(g) >= min_label])
    return sc


def hcolorbar(fig, ax, sc, label, ticks=(-0.5, 0, 0.5), rect=(0.0, -0.08, 0.3, 0.035)):
    cax = ax.inset_axes(list(rect)); cb = fig.colorbar(sc, cax=cax, orientation="horizontal", ticks=list(ticks))
    cb.outline.set_visible(False); cb.ax.set_xticklabels([minus(f"{t:g}") for t in ticks]); cb.set_label(label, fontsize=fs.FS, labelpad=1)
    return cb


def logcount_axis(ax):
    ax.set_yscale("log"); ax.set_yticks([0.5, 10, 100, 1000, 10000])
    ax.set_yticklabels(["0", "10", "10$^2$", "10$^3$", "10$^4$"]); ax.minorticks_off()


def density_rows(ax, rows, xgrid, height=0.7):
    for y0, v, fill, line in rows:
        d = stats.gaussian_kde(v)(xgrid); d = d / d.max() * height
        ax.fill_between(xgrid, y0, y0 + d, color=fill, lw=0, alpha=0.9); ax.plot(xgrid, y0 + d, color=line, lw=0.8)


def rep_axis(ax, reps, lab):
    ax.set_xticks(range(len(reps))); ax.set_xticklabels([lab[r] for r in reps], rotation=35, ha="right", rotation_mode="anchor")


def vline(ax, x, y0, y1, **kw):
    """Vertical reference line that stops at the data (leaves room for text above)."""
    ax.plot([x, x], [y0, y1], **kw)


def legend_axes(fig, spec, handles, ncol, **kw):
    ax = fig.add_subplot(spec); ax.axis("off")
    ax.legend(handles=handles, loc="center", ncol=ncol, frameon=False, **kw)
    return ax


def dumbbell(ax, rows, ref=0.05):
    """rows: (label, P permutation/naive, P calibrated) -> -log10 P dumbbells."""
    y = np.arange(len(rows))[::-1]
    for yy, (lab, p1, p2) in zip(y, rows):
        ax.plot([-np.log10(p1), -np.log10(p2)], [yy, yy], color=GRID, lw=1.2)
        ax.scatter(-np.log10(p1), yy, s=22, color="#BDBDBD", zorder=3); ax.scatter(-np.log10(p2), yy, s=22, color="#08519C", zorder=3)
    vline(ax, -np.log10(ref), -0.5, len(rows) - 0.5, **ALPHA_LINE)
    ax.set_yticks(y); ax.set_yticklabels([r[0] for r in rows]); ax.set_ylim(-0.7, len(rows) + 1.0)


def psychad_name(s):
    s = s.replace("EN_", "").replace("IN_", "")
    for a, b in (("L2_3", "L2/3"), ("L3_5", "L3–5"), ("L5_6", "L5/6")):
        s = s.replace(a, b)
    return s.replace("_", " ")


# ----------------------------------------------------------------------------- Fig 1  concept
def figure1():
    Lr = T("supertype_identity_layout.csv"); L = Lr[Lr["class"] == "inhibitory"].set_index("supertype")
    ce = T("concept_example.csv").set_index("supertype").reindex(L.index); cnul = T("concept_nulls.csv")
    cv = T("concept_variogram.csv"); cs = T("concept_surrogates.csv").set_index("supertype").reindex(L.index)
    fig = plt.figure(figsize=(W, 150 * MM))
    gs = fig.add_gridspec(3, 1, height_ratios=[1, 1, 0.5], hspace=0.5, left=0.08, right=0.985, top=0.95, bottom=0.03)
    r1 = gs[0].subgridspec(1, 4, width_ratios=[1, 1, 0.9, 1.15], wspace=0.45)
    r2 = gs[1].subgridspec(1, 3, width_ratios=[1.2, 1, 1], wspace=0.4)
    lim = np.abs(ce[["map_a", "map_b"]].to_numpy()).max()
    for j, (colname, lab_) in enumerate((("map_a", "Map 1 (e.g. vulnerability)"), ("map_b", "Map 2 (e.g. a gene)"))):
        ax = fig.add_subplot(r1[j]); panel(ax, "AB"[j])
        graph(ax, "inhibitory", vals=ce[colname].to_numpy(), cmap=fp.AUC_CMAP, lim=lim, labels=False, size=False, outline=False)
        title(ax, lab_)
    ax = fig.add_subplot(r1[2]); panel(ax, "C")
    r = stats.spearmanr(ce.map_a, ce.map_b)[0]
    ax.scatter(ce.map_a, ce.map_b, s=10, color=INK2, lw=0.3, edgecolors="white")
    ax.set_xlabel("Map 1"); ax.set_ylabel("Map 2"); ax.set_xticks([]); ax.set_yticks([])
    free_note(ax, f"r = {r:.2f}", color=INK); title(ax, "Independent maps")
    ax = fig.add_subplot(r1[3]); panel(ax, "D")
    g = np.linspace(-0.8, 0.8, 300); hmax = 0; labs = []
    for colname, col_, lab_ in (("r_naive", "#9E9E9E", "Naive"), ("r_variogram", "#08519C", "Surrogates")):
        v = cnul[colname].to_numpy(); d = stats.gaussian_kde(v)(g); hmax = max(hmax, d.max())
        ax.fill_between(g, 0, d, color=col_, alpha=0.25, lw=0); ax.plot(g, d, color=col_, lw=1.1)
        labs.append((f"{lab_}: {pfmt((1 + np.sum(np.abs(v) >= abs(r) - 1e-12)) / (1 + len(v)))}", col_))
    vline(ax, r, 0, hmax * 1.05, color=INK, lw=1.4)
    ax.set_yticks([]); ax.spines["left"].set_visible(False); ax.set_ylim(0, hmax * 1.75)
    ax.set_xlabel("r expected by chance"); title(ax, "Two nulls")
    free_legend(ax, handles=[Patch(color=c, alpha=0.4, label=t) for t, c in labs], order=LOC("upper left"), fontsize=fs.FS - 0.5)
    ax = fig.add_subplot(r2[0]); panel(ax, "E")
    ax.plot(cv.distance, cv.observed, color=INK, lw=1.4, marker="o", ms=3, label="Map 1")
    ax.plot(cv.distance, cv.naive_mean, color="#9E9E9E", lw=1.1, ls=(0, (3, 2)), label="Naive surrogates")
    ax.plot(cv.distance, cv.variogram_mean, color="#08519C", lw=1.1, label="Variogram surrogates")
    ax.set_xlabel("Distance between supertypes (scVI)"); ax.set_ylabel("Semivariance")
    free_legend(ax, order=LOC("upper left"), fontsize=fs.FS - 0.5); title(ax, "Structure kept by surrogates")
    for j, (colname, lab_) in enumerate((("naive_example", "A naive surrogate"), ("variogram_example", "A variogram surrogate"))):
        ax = fig.add_subplot(r2[1 + j]); panel(ax, "FG"[j])
        graph(ax, "inhibitory", vals=cs[colname].to_numpy(), cmap=fp.AUC_CMAP, lim=lim, labels=False, size=False, outline=False)
        title(ax, lab_)
    ax = fig.add_subplot(gs[2]); panel(ax, "H")
    ax.set_xlim(0, 100); ax.set_ylim(0, 24); ax.axis("off")
    boxes = [(0, "Data", "SEA-AD MTG snATAC,\nsnRNA, MERFISH;\n10 regions; 2 cohorts"),
             (25.5, "Cell-type maps", "Vulnerability, genes,\ncategories, soma size,\ndepth, chromatin"),
             (51, "Nulls compared", "Naive, within subclass,\nfixed effects, MSR,\nvariogram, matched"),
             (76.5, "Calibration", "Simulations, random\nphenotypes, five\ngeometries, 2nd atlas")]
    for x, head, body in boxes:
        ax.add_patch(FancyBboxPatch((x, 0.5), 22.5, 23, boxstyle="round,pad=0,rounding_size=1.2", fc="#F2F2F2", ec="none", gid="bg"))
        ax.text(x + 1.5, 22.0, head, fontsize=fs.FS, fontweight="bold", va="top", color=INK)
        ax.text(x + 1.5, 15.0, body, fontsize=fs.FS, va="top", color=INK2, linespacing=1.3)
    for x in (22.8, 48.3, 73.8):
        ax.annotate("", xy=(x + 2.6, 12), xytext=(x + 0.2, 12), arrowprops=dict(arrowstyle="-|>", color=INK2, lw=0.8))
    SAVE(fig, "Fig1")


# ----------------------------------------------------------------------------- Fig 2  autocorrelation
def moran_scatter(ax, cls):
    L = T("supertype_identity_layout.csv"); E = T("supertype_identity_edges.csv")
    L = L[L["class"] == cls].set_index("supertype"); E = E[E["class"] == cls]
    nb = {s: [] for s in L.index}
    for a_, b_ in zip(E.a, E.b):
        nb[a_].append(b_); nb[b_].append(a_)
    lag = np.array([L.rho[nb[s]].mean() for s in L.index])
    ax.scatter(L.rho, lag, s=12, color=CLS[cls], lw=0.3, edgecolors="white")
    z = np.polyfit(L.rho, lag, 1); xx = np.linspace(L.rho.min(), L.rho.max(), 20); ax.plot(xx, np.polyval(z, xx), color=INK, lw=0.9)
    ax.set_xlabel("Vulnerability of supertype"); ax.set_ylabel("Mean of its neighbours")


def figure2():
    V = T("vulnerability_coherence.csv"); N = T("vulnerability_coherence_nulls.csv"); AB = T("moran_ablation.csv")
    BT = pd.concat([T("vulnerability_bootstrap_exc.csv"), T("vulnerability_bootstrap_inh.csv")])
    fig = plt.figure(figsize=(W, 205 * MM))
    gs = fig.add_gridspec(3, 1, height_ratios=[1.15, 0.9, 1.0], hspace=0.42, left=0.1, right=0.975, top=0.96, bottom=0.07)
    r1 = gs[0].subgridspec(1, 2, width_ratios=[1.55, 1], wspace=0.15)
    r2 = gs[1].subgridspec(1, 3, wspace=0.55); r3 = gs[2].subgridspec(1, 3, wspace=0.6, width_ratios=[1.05, 1, 1])
    ax = fig.add_subplot(r1[0]); panel(ax, "A"); sc = graph(ax, "inhibitory")
    title(ax, "Inhibitory supertypes: 5-nearest-neighbour graph, snRNA latent")
    hcolorbar(fig, ax, sc, "Vulnerability (ρ)", rect=(0.0, -0.02, 0.22, 0.03))
    ax = fig.add_subplot(r1[1]); panel(ax, "B"); graph(ax, "excitatory", min_label=4); title(ax, "Excitatory supertypes")
    ax = fig.add_subplot(r2[0]); panel(ax, "C")
    for k, cls in enumerate(["inhibitory", "excitatory"]):
        y0 = 1 - k; o = V[(V["class"] == cls) & (V.vulnerability_source == "MTG snATAC axis")].iloc[0]
        tag = "inh" if cls == "inhibitory" else "exc"
        density_rows(ax, [(y0, N[(N["class"] == cls) & (N.null == "class")].morans_I.to_numpy(), NULL_FILL, NULL_LINE),
                          (y0, N[(N["class"] == cls) & (N.null == "subclass")].morans_I.to_numpy(), "#A6A6A6", "#7F7F7F"),
                          (y0, BT[(BT["class"] == tag) & (BT.kind == "donor_permutation")].morans_I.to_numpy(), "#C6DBEF", "#3182BD")],
                     np.linspace(-0.35, 0.75, 300), height=0.55)
        vline(ax, o.morans_I, y0, y0 + 0.62, color=CLS[cls], lw=1.6)
    ax.set_yticks([1.25, 0.25]); ax.set_yticklabels(["Inhibitory", "Excitatory"]); ax.set_ylim(-0.05, 2.9); ax.set_xlim(-0.35, 0.8)
    ax.set_xlabel("Moran's I (MTG)")
    free_legend(ax, handles=[Patch(color=NULL_FILL, label="Shuffled in class"), Patch(color="#A6A6A6", label="Shuffled in subclass"),
                             Patch(color="#9ECAE1", label="Donors permuted"), Line2D([], [], color=INK2, lw=1.6, label="Observed")],
                order=LOC("upper left"), fontsize=fs.FS - 0.5)
    title(ax, "Autocorrelation")
    for j, cls in enumerate(["inhibitory", "excitatory"]):
        ax = fig.add_subplot(r2[1 + j]); panel(ax, "DE"[j]); moran_scatter(ax, cls)
        o = V[(V["class"] == cls) & (V.vulnerability_source == "MTG snATAC axis")].iloc[0]
        free_note(ax, f"I = {o.morans_I:.2f}", color=INK, order=("ul", "lr", "ur", "ll"))
        title(ax, f"Moran scatter, {cls}")
    ax = fig.add_subplot(r3[0]); panel(ax, "F")
    for tag in ("inh", "exc"):
        d = AB[(AB["class"] == tag) & (AB["map"] == "MTG snATAC") & AB.graph.str.startswith("knn")].sort_values("k")
        ax.plot(d.k, d.z_label_perm, color=CLS[tag], marker="o", ms=3.2, lw=1.1)
        ax.plot(d.k, d.z_donor_perm, color=CLS[tag], marker="s", ms=2.8, lw=1.0, ls=(0, (3, 1.5)))
    ax.axhline(1.645, **ALPHA_LINE); ax.set_xscale("log"); ax.set_xticks([2, 3, 5, 10, 20]); ax.set_xticklabels(["2", "3", "5", "10", "20"])
    ax.minorticks_off(); ax.set_xlabel("Neighbours per supertype (k)"); ax.set_ylabel("Standardised Moran's I (z)")
    free_legend(ax, handles=[Line2D([], [], color=INK2, marker="o", ms=3, label="vs label permutation"),
                             Line2D([], [], color=INK2, marker="s", ms=3, ls=(0, (3, 1.5)), label="vs donor permutation"),
                             Patch(color=EXC, label="Excitatory"), Patch(color=INH, label="Inhibitory")],
                order=LOC("upper right"), fontsize=fs.FS - 0.5)
    title(ax, "Graph ablation")
    for j, cls in enumerate(["inhibitory", "excitatory"]):
        ax = fig.add_subplot(r3[1 + j]); panel(ax, "GH"[j])
        d = V[V["class"] == cls].copy()
        d["region"] = d.vulnerability_source.str.replace(" snRNA", "").str.replace("MTG snATAC axis", "MTG (ATAC)")
        d = d.sort_values("morans_I"); y = np.arange(len(d)); sig = (d.P_subclass < 0.05).to_numpy()
        ax.hlines(y, d.null_subclass_mean, d.morans_I, color=GRID, lw=1.0)
        ax.scatter(d.null_subclass_mean, y, s=16, marker="|", color=INK2)
        ax.scatter(d.morans_I[sig], y[sig], s=22, color=CLS[cls], zorder=3)
        ax.scatter(d.morans_I[~sig], y[~sig], s=22, facecolors="white", edgecolors=CLS[cls], lw=0.9, zorder=3)
        ax.set_yticks(y); ax.set_yticklabels(d.region); vline(ax, 0, -0.5, len(d) - 0.5, color=INK, lw=0.5)
        ax.set_xlabel("Moran's I"); ax.set_xlim(-0.2, 0.75); ax.set_xticks([0, 0.3, 0.6]); title(ax, f"{cls.capitalize()}, by region")
    fig.legend(handles=[Line2D([], [], marker="o", ls="", color=INK2, ms=4, label="P < 0.05 vs subclass null"),
                        Line2D([], [], marker="o", ls="", mfc="white", mec=INK2, ms=4, label="n.s."),
                        Line2D([], [], marker="|", ls="", color=INK2, ms=6, label="Null mean")],
               loc="lower right", ncol=3, bbox_to_anchor=(0.975, 0.002), frameon=False)
    SAVE(fig, "Fig2")


# ----------------------------------------------------------------------------- Fig 3  simulation
def figure3():
    S = T("simulation_celltype_nulls.csv"); SM = T("surrogate_moran.csv"); V = T("vulnerability_coherence.csv")
    Lr = T("supertype_identity_layout.csv"); L = Lr[Lr["class"] == "inhibitory"].set_index("supertype")
    cent = pd.read_csv(os.path.join(TAB, "supertype_scvi_centroids_mtg.csv"), index_col=0)
    sts = list(L.index); x = L.rho.to_numpy(); groups = L.subclass.to_numpy()
    D = cn.distances(cent.loc[sts].to_numpy()); Wg = cn.knn_graph(D, 5); rng = np.random.default_rng(7)
    ex = [("Observed", x), ("Naive", cn.naive(x, 1, rng)[0]), ("Within subclass", cn.stratified(x, groups, 1, rng)[0]),
          ("MSR", cn.MSR(Wg)(x, 1, rng)[0]), ("Variogram", cn.Variogram(D)(x, 1, rng)[0])]
    fig = plt.figure(figsize=(W, 180 * MM))
    outer = fig.add_gridspec(2, 1, height_ratios=[0.42, 2], hspace=0.1, left=0.09, right=0.98, top=0.95, bottom=0.09)
    gs = outer[0].subgridspec(2, 1, height_ratios=[1, 0.16], hspace=0.08); low = outer[1].subgridspec(2, 1, hspace=0.5)
    top = gs[0].subgridspec(1, 5, wspace=0.08); mid = low[0].subgridspec(1, 3, wspace=0.5); bot = low[1].subgridspec(1, 3, wspace=0.5)
    for k, (lab, v) in enumerate(ex):
        ax = fig.add_subplot(top[k]); graph(ax, "inhibitory", vals=v, labels=False, size=False, outline=False)
        if k == 0:
            panel(ax, "A")
        ax.set_title(f"{lab}\nI = {minus(f'{cn.morans_i(v, Wg):.2f}')}", fontsize=fs.FS, color=INK)
    legend_axes(fig, gs[1], [Line2D([], [], color=c, marker=mk, ms=3.5, label=l) for m, l, c, mk in METH] +
                [Line2D([], [], color=INK2, lw=0.7, ls=(0, (2, 1.5)), label="Map 1 = real vulnerability"),
                 Line2D([], [], color=GRID, lw=1.2, label="Real I")], ncol=7,
                fontsize=fs.FS - 0.5, columnspacing=0.7, handlelength=1.6, handletextpad=0.4)
    for j, tag in enumerate(["exc", "inh"]):
        ax = fig.add_subplot(mid[j]); panel(ax, "BC"[j])
        d = S[(S["class"] == tag) & (S.kind == "typeI_sim")]
        g = d.groupby("scale").agg(I=("morans_I_y", "mean"), **{m: (f"P_{m}", lambda v: float(np.mean(v <= 0.05))) for m, *_ in METH})
        dr = S[(S["class"] == tag) & (S.kind == "typeI_realx")].groupby("scale").agg(**{m: (f"P_{m}", lambda v: float(np.mean(v <= 0.05))) for m, *_ in METH})
        for m, lab, col, mk in METH:
            ax.plot(g.I, g[m], color=col, marker=mk, ms=3.5, lw=1.1)
            ax.plot(g.I, dr[m], color=col, marker=mk, ms=2.5, lw=0.7, ls=(0, (2, 1.5)), alpha=0.8)
        ax.axhline(0.05, **ALPHA_LINE)
        cls_ = "excitatory" if tag == "exc" else "inhibitory"
        ax.axvline(V[(V["class"] == cls_) & (V.vulnerability_source == "MTG snATAC axis")].morans_I.iloc[0], color=GRID, lw=0.8)
        ax.set_xlabel("Moran's I of simulated maps"); ax.set_ylabel("False-positive rate at α = 0.05")
        ax.set_ylim(-0.01, 0.6); title(ax, f"{CLASS_LAB[tag]} (n = {42 if tag == 'exc' else 67})")
    ax = fig.add_subplot(mid[2]); panel(ax, "D")
    for tag, ls in (("exc", "-"), ("inh", (0, (3, 1.5)))):
        d = S[(S["class"] == tag) & (S.kind == "power") & (S.scale == 1.0)]
        g = d.groupby("beta").agg(**{m: (f"P_{m}", lambda v: float(np.mean(v <= 0.05))) for m, *_ in METH})
        for m, lab, col, mk in METH:
            if m in ("msr", "variogram", "naive"):
                ax.plot(g.index, g[m], color=col, marker=mk, ms=3.5, lw=1.1, ls=ls)
    ax.set_xlabel("True association β"); ax.set_ylabel("Rejection rate at α = 0.05"); ax.set_ylim(0, 1.0)
    free_legend(ax, handles=[Line2D([], [], color=INK2, ls="-", label="Excitatory"), Line2D([], [], color=INK2, ls=(0, (3, 1.5)), label="Inhibitory")],
                order=LOC("upper left"), ncol=1)
    title(ax, "Power (naive is inflated)")
    ax = fig.add_subplot(bot[0]); panel(ax, "E")
    names = ["Naive", "Within subclass", "MSR", "Variogram"]
    for k, tag in enumerate(["exc", "inh"]):
        d = SM[SM["class"] == tag]; obs = d[d.null == "observed"].morans_I.iloc[0]
        bp = ax.boxplot([d[d.null == n_].morans_I for n_ in names], positions=np.arange(4) + (k - 0.5) * 0.35, widths=0.28,
                        patch_artist=True, showfliers=False, medianprops=dict(color=INK, lw=0.8), whiskerprops=dict(lw=0.6), capprops=dict(lw=0.6))
        for b_ in bp["boxes"]:
            b_.set(facecolor=CLS[tag], alpha=0.35, lw=0.6)
        ax.axhline(obs, color=CLS[tag], lw=0.9, ls=(0, (3, 2)))
    ax.set_xticks(range(4)); ax.set_xticklabels(names, rotation=30, ha="right", rotation_mode="anchor")
    ax.set_ylabel("Moran's I of surrogates"); title(ax, "Surrogate autocorrelation")
    for j, tag in enumerate(["exc", "inh"]):
        ax = fig.add_subplot(bot[1 + j]); panel(ax, "FG"[j])
        d = S[(S["class"] == tag) & (S.kind == "typeI_sim") & (S.scale == 1.0)]
        n = len(d); q = -np.log10((np.arange(1, n + 1) - 0.5) / n)
        for m, lab, col, mk in METH:
            ax.plot(q, -np.log10(np.sort(d[f"P_{m}"].to_numpy())), color=col, lw=1.1)
        ax.plot([0, q.max()], [0, q.max()], color=INK, lw=0.6, ls=(0, (2, 2)))
        ax.set_xlabel("Expected −log$_{10}$ P"); ax.set_ylabel("Observed −log$_{10}$ P")
        title(ax, f"Null P values, {CLASS_LAB[tag].lower()}")
    SAVE(fig, "Fig3")


# ----------------------------------------------------------------------------- Fig 4  parametric covariance models
GLSM = [("variogram", "Variogram", "#08519C", "v", "-"), ("gls_kernel", "Kernel GLS", "#A63603", "o", "-"),
        ("pgls_tree", "PGLS tree", "#E6550D", "s", "-"), ("pgls_taxonomy", "PGLS taxonomy", "#FD8D3C", "D", "-"),
        ("ols", "OLS", "#BDBDBD", "^", "-")]


def gls_table():
    import ledger_methods as bl
    return bl.gls_table(T)


def figure4():
    S = gls_table(); RP = T("gls_random_phenotypes.csv"); C = T("gcea_null_calibration.csv"); GR = T("gls_real.csv")
    Dt = T("vulnerability_determinants.csv").set_index(["class", "map"]); Q = T("insitu_determinants.csv").set_index(["class", "map"])
    Ge = T("gene_vulnerability_correlates_exc.csv.gz").set_index("gene")
    rate = lambda v: float(np.mean(v <= 0.05))
    fig = plt.figure(figsize=(W, 170 * MM))
    outer = fig.add_gridspec(2, 1, height_ratios=[1.12, 1.0], hspace=0.42, left=0.11, right=0.985, top=0.975, bottom=0.1)
    top = outer[0].subgridspec(2, 1, height_ratios=[0.1, 1], hspace=0.12)
    r1 = top[1].subgridspec(1, 3, wspace=0.5); r2 = outer[1].subgridspec(1, 3, width_ratios=[1.3, 0.75, 1.05], wspace=0.95)
    legend_axes(fig, top[0], [Line2D([], [], color=c, marker=mk, ms=3.5, label=l) for _, l, c, mk, _ in GLSM] +
                [Line2D([], [], color=INK2, lw=0.7, ls=(0, (2, 1.5)), label="Map 1 = real vulnerability")], ncol=6,
                fontsize=fs.FS - 0.5, columnspacing=0.8, handlelength=1.6)
    for j, tag in enumerate(["exc", "inh"]):
        ax = fig.add_subplot(r1[j]); panel(ax, "ab"[j])
        d = S[(S["class"] == tag) & (S.kind == "typeI_sim")]; dr = S[(S["class"] == tag) & (S.kind == "typeI_realx")]
        I = d.groupby("scale").morans_I_y.mean()
        for m, lab, col, mk, _ in GLSM:
            ax.plot(I, d.groupby("scale")[f"P_{m}"].agg(rate), color=col, marker=mk, ms=3.2, lw=1.1)
            ax.plot(I, dr.groupby("scale")[f"P_{m}"].agg(rate), color=col, marker=mk, ms=2.2, lw=0.7, ls=(0, (2, 1.5)), alpha=0.85)
        ax.axhline(0.05, **ALPHA_LINE); ax.set_ylim(-0.01, 0.52)
        ax.set_xlabel("Moran's I of simulated maps"); ax.set_ylabel("False-positive rate at α = 0.05")
        title(ax, f"{CLASS_LAB[tag]} (n = {42 if tag == 'exc' else 67})")
    ax = fig.add_subplot(r2[0]); panel(ax, "d")
    rows = [("naive", "Naive"), ("msr", "MSR"), ("variogram", "Variogram"), ("gls_kernel", "Kernel GLS"),
            ("pgls_tree", "PGLS tree"), ("pgls_taxonomy", "PGLS taxon."), ("ols", "OLS")]
    cols = [(tag, k, sc) for tag in ("exc", "inh") for k, sc in (("typeI_realx", 1.0), ("typeI_exp", 1.0), ("typeI_gene", 1.0))]
    Mx = np.array([[rate(S[(S["class"] == t_) & (S.kind == k) & (S.scale == sc)][f"P_{m}"]) for t_, k, sc in cols] for m, _ in rows])
    from matplotlib.colors import LinearSegmentedColormap
    cm_ = LinearSegmentedColormap.from_list("fpr", ["#FFFFFF", "#FCBBA1", "#CB181D"])
    ax.imshow(Mx, cmap=cm_, vmin=0, vmax=0.4, aspect="auto")
    for i in range(Mx.shape[0]):
        for k in range(Mx.shape[1]):
            ax.text(k, i, f"{100 * Mx[i, k]:.0f}", ha="center", va="center", fontsize=fs.FS - 0.5, color="white" if Mx[i, k] > 0.28 else INK)
    ax.set_yticks(range(len(rows))); ax.set_yticklabels([l for _, l in rows], fontsize=fs.FS - 0.5)
    ax.set_xticks(range(len(cols))); ax.set_xticklabels(["Real\nx", "Exp.", "Gene\nx"] * 2, fontsize=fs.FS - 1)
    ax.tick_params(length=0); ax.spines[:].set_visible(False)
    ax.axvline(2.5, color="white", lw=2.5)
    ax.text(1, -0.95, "Excitatory", ha="center", va="bottom", fontsize=fs.FS - 0.5, color=EXC)
    ax.text(4, -0.95, "Inhibitory", ha="center", va="bottom", fontsize=fs.FS - 0.5, color=INH)
    ax.set_ylim(len(rows) - 0.5, -1.6)
    title(ax, "False positives (%), other maps")
    ax = fig.add_subplot(r1[2]); panel(ax, "c")
    for tag, ls in (("exc", "-"), ("inh", (0, (3, 1.5)))):
        null = S[(S["class"] == tag) & (S.kind == "typeI_sim") & (S.scale == 1.0)]; pw = S[(S["class"] == tag) & (S.kind == "power") & (S.scale == 1.0)]
        for m, lab, col, mk, _ in GLSM[:3]:
            thr = np.quantile(null[f"P_{m}"], 0.05)
            g = pw.groupby("beta")[f"P_{m}"].agg(lambda v: float(np.mean(v <= thr)))
            ax.plot(g.index, g.values, color=col, marker=mk, ms=3.2, lw=1.1, ls=ls)
    ax.set_xlabel("True association β"); ax.set_ylabel("Power at matched size"); ax.set_ylim(0, 1.0)
    free_legend(ax, handles=[Line2D([], [], color=INK2, ls="-", label="Excitatory"), Line2D([], [], color=INK2, ls=(0, (3, 1.5)), label="Inhibitory")],
                order=LOC("upper left"))
    title(ax, "Size-adjusted power")
    ax = fig.add_subplot(r2[1]); panel(ax, "e")
    items = [("variogram", "Variogram", "#08519C")] + [(m, l, c) for m, l, c, _, _ in GLSM[1:]]
    rng = np.random.default_rng(1)
    for i, (m, lab, col) in enumerate(items):
        for k, tag in enumerate(("exc", "inh")):
            v = (C[C["class"] == tag]["genes_variogram"] if m == "variogram" else RP[RP["class"] == tag][f"genes_{m}"]).to_numpy(float)
            v = np.where(v == 0, 0.5, v)
            ax.scatter(i + (k - 0.5) * 0.32 + rng.uniform(-0.07, 0.07, len(v)), v, s=3, color=CLS[tag], alpha=0.3, lw=0, rasterized=True)
            ax.scatter(i + (k - 0.5) * 0.32, max(np.mean(np.where(v == 0.5, 0, v)), 0.5), marker="D", s=18, color=CLS[tag], edgecolors=INK, lw=0.5, zorder=3)
    logcount_axis(ax); ax.set_ylim(0.3, 3e4); ax.set_xticks(range(len(items)))
    ax.set_xticklabels([{"PGLS taxonomy": "PGLS taxon."}.get(l, l) for _, l, _ in items],
                       rotation=40, ha="right", rotation_mode="anchor", fontsize=fs.FS - 0.5)
    ax.set_ylabel("False genes per random phenotype"); title(ax, "False genes")
    ax = fig.add_subplot(r2[2]); panel(ax, "f")
    g_ = lambda c, t: GR[(GR["class"] == c) & (GR.test == t) & (GR.model == "gls_kernel")].value.iloc[0]
    rows = [("Exc. ~ soma size", Dt.loc[("exc", "volume_section_z"), "P_variogram"], g_("exc", "vulnerability~volume_section_z")),
            ("Exc. ~ soma | depth", Dt.loc[("exc", "partial volume_section_z|depth"), "P_variogram"], g_("exc", "vulnerability~volume_section_z|depth")),
            ("Exc. in situ ~ soma", Q.loc[("exc", "volume_section_z"), "P_variogram"], g_("exc", "insitu~volume_section_z")),
            ("Exc. ~ depth", Dt.loc[("exc", "depth"), "P_variogram"], g_("exc", "vulnerability~depth")),
            ("Inh. ~ depth", Dt.loc[("inh", "depth"), "P_variogram"], g_("inh", "vulnerability~depth")),
            ("Inh. in situ ~ depth", Q.loc[("inh", "depth"), "P_variogram"], g_("inh", "insitu~depth")),
            ("Exc. ~ VLDLR", Ge.loc["VLDLR", "P_variogram"], g_("exc", "vulnerability~VLDLR")),
            ("Exc. ~ DAB1", Ge.loc["DAB1", "P_variogram"], g_("exc", "vulnerability~DAB1")),
            ("Exc. ~ RELN", Ge.loc["RELN", "P_variogram"], g_("exc", "vulnerability~RELN"))]
    y = np.arange(len(rows))[::-1]
    for yy, (lab, p1, p2) in zip(y, rows):
        ax.plot([-np.log10(p1), -np.log10(p2)], [yy, yy], color=GRID, lw=1.2)
        ax.scatter(-np.log10(p1), yy, s=22, color="#08519C", zorder=3); ax.scatter(-np.log10(p2), yy, s=22, color="#A63603", zorder=3)
    vline(ax, -np.log10(0.05), -0.5, len(rows) - 0.5, **ALPHA_LINE)
    ax.set_yticks(y); ax.set_yticklabels([r[0] for r in rows], fontsize=fs.FS - 0.5); ax.set_ylim(-0.7, len(rows) + 1.0)
    ax.set_xlabel("−log$_{10}$ P"); ax.set_xlim(0, 4.3)
    free_legend(ax, handles=[Line2D([], [], marker="o", ls="", color="#08519C", ms=4, label="Variogram"),
                             Line2D([], [], marker="o", ls="", color="#A63603", ms=4, label="Kernel GLS")], order=LOC("upper right"),
                ncol=2, columnspacing=0.6)
    title(ax, "Real associations")
    SAVE(fig, "Fig4")


# ----------------------------------------------------------------------------- Fig 5  robustness and second atlas
def figure5_old():
    from sklearn.manifold import MDS
    R = T("representation_sensitivity.csv"); Ps = T("psychad_second_atlas.csv").set_index("class")
    Rp = T("psychad_random_phenotypes.csv"); Pv = T("psychad_vulnerability.csv"); Pc = pd.read_csv(os.path.join(TAB, "psychad_subtype_centroids.csv"), index_col=0)
    reps = ["scvi_k5", "scvi_k3", "scvi_k10", "pca", "corr"]
    lab = {"scvi_k5": "scVI, k=5", "scvi_k3": "scVI, k=3", "scvi_k10": "scVI, k=10", "pca": "PCA", "corr": "Correlation"}
    fig = plt.figure(figsize=(W, 195 * MM))
    gs = fig.add_gridspec(3, 3, hspace=0.8, wspace=0.55, left=0.09, right=0.975, top=0.95, bottom=0.1)
    xs = np.arange(len(reps))
    ax = fig.add_subplot(gs[0, 0]); panel(ax, "A")
    for k, tag in enumerate(["exc", "inh"]):
        d = R[R["class"] == tag].set_index("representation").loc[reps]
        ax.scatter(xs + (k - 0.5) * 0.25, d.morans_I, s=24, color=CLS[tag], label=CLASS_LAB[tag], zorder=3)
        ax.scatter(xs + (k - 0.5) * 0.25, d.null_subclass_mean, s=30, marker="_", color=CLS[tag], zorder=3)
    rep_axis(ax, reps, lab); ax.set_ylabel("Moran's I of vulnerability"); ax.set_ylim(-0.03, 0.8)
    free_legend(ax, order=LOC("upper center"), ncol=2, columnspacing=0.6); title(ax, "Autocorrelation (–: null)")
    ax = fig.add_subplot(gs[0, 1]); panel(ax, "B")
    for m, l, col, mk in [mm for mm in METH if mm[0] in ("naive", "msr", "variogram")]:
        for tag in ("exc", "inh"):
            d = R[R["class"] == tag].set_index("representation").loc[reps]
            ax.plot(xs, d[f"sim_typeI_{m}"], color=col, marker=mk, ms=3.5, lw=1, ls="-" if tag == "exc" else (0, (3, 1.5)),
                    label=l if tag == "exc" else None)
    ax.axhline(0.05, **ALPHA_LINE)
    rep_axis(ax, reps, lab); ax.set_ylabel("False-positive rate"); ax.set_ylim(0, 0.6)
    free_legend(ax, order=LOC("upper left"), ncol=3, columnspacing=0.5)
    title(ax, "Calibration (dashed: inh.)")
    ax = fig.add_subplot(gs[0, 2]); panel(ax, "C")
    for k, tag in enumerate(["exc", "inh"]):
        d = R[R["class"] == tag].set_index("representation").loc[reps]
        ax.scatter(xs + (k - 0.5) * 0.25, -np.log10(d.assoc_P_variogram), s=24, color=CLS[tag], zorder=3,
                   label="Exc. ~ soma size" if tag == "exc" else "Inh. ~ depth")
    ax.axhline(-np.log10(0.05), **ALPHA_LINE)
    rep_axis(ax, reps, lab); ax.set_ylabel("−log$_{10}$ P (variogram)"); ax.set_ylim(0, 5)
    free_legend(ax, order=LOC("upper center"), ncol=1); title(ax, "Associations")
    ax = fig.add_subplot(gs[1, 0:2]); panel(ax, "D")
    for k, cls in enumerate(["EN", "IN"]):
        vals = [Ps.loc[cls, f"sim_typeI_{m}"] for m, *_ in METH]
        ax.bar(np.arange(len(METH)) + (k - 0.5) * 0.38, vals, width=0.36, color=[c for *_, c, _ in METH], alpha=1.0 if k == 0 else 0.55,
               edgecolor=INK, lw=0.4, label=("Excitatory" if cls == "EN" else "Inhibitory") + f" ({int(Ps.loc[cls, 'n_subtypes'])} subtypes)")
    ax.axhline(0.05, **ALPHA_LINE)
    ax.set_xticks(range(len(METH))); ax.set_xticklabels([l.replace(" ", "\n") for _, l, *_ in METH]); ax.set_ylabel("False-positive rate")
    ax.set_ylim(0, 0.3); free_legend(ax, order=LOC("upper right"))
    title(ax, "Independent atlas (PsychAD DLPFC): calibration of each null")
    ax = fig.add_subplot(gs[1, 2]); panel(ax, "E")
    for k, cls in enumerate(["EN", "IN"]):
        d = Rp[Rp["class"] == cls]
        for j, m in enumerate(["naive", "variogram"]):
            v = d[f"genes_{m}"].to_numpy().astype(float); v = np.where(v == 0, 0.5, v)
            ax.scatter(j + (k - 0.5) * 0.3 + np.random.default_rng(j + 3 * k).uniform(-0.06, 0.06, len(v)), v, s=4, alpha=0.4,
                       color=CLS[cls], lw=0)
    logcount_axis(ax); ax.set_xticks([0, 1]); ax.set_xticklabels(["Naive", "Variogram"]); ax.set_xlim(-0.6, 1.6)
    ax.set_ylabel("False genes per phenotype"); title(ax, "Random phenotypes")
    ax = fig.add_subplot(gs[2, 0:2]); panel(ax, "F")
    Pv = Pv.sort_values(["class", "subclass", "rho_AD"]); xpos = 0; ticks, tl = [], []
    for cls in ("EN", "IN"):
        for sub, g in Pv[Pv["class"] == cls].groupby("subclass", sort=False):
            ax.scatter(np.full(len(g), xpos) + np.linspace(-0.15, 0.15, len(g)), g.rho_AD, s=14, color=CLS[cls], lw=0.3, edgecolors="white", zorder=3)
            ticks.append(xpos); tl.append(psychad_name(sub)); xpos += 1
        xpos += 0.6
    ax.axhline(0, color=INK, lw=0.5); ax.set_xticks(ticks); ax.set_xticklabels(tl, rotation=55, ha="right", rotation_mode="anchor", fontsize=fs.FS - 1)
    ax.set_ylabel("ρ with AD status"); ax.set_xlim(-0.8, xpos - 0.2)
    title(ax, "PsychAD subtypes vs AD (none at FDR < 0.05)")
    ax = fig.add_subplot(gs[2, 2]); panel(ax, "G")
    inh = Pv[Pv["class"] == "IN"].set_index("subtype"); Dp = cn.distances(Pc.loc[inh.index].to_numpy())
    xy = MDS(n_components=2, dissimilarity="precomputed", random_state=0, n_init=8, normalized_stress="auto").fit_transform(Dp)
    Wp = cn.knn_graph(Dp, 5)
    for i_ in range(len(xy)):
        for j_ in range(i_ + 1, len(xy)):
            if Wp[i_, j_]:
                ax.plot(xy[[i_, j_], 0], xy[[i_, j_], 1], color="#DDDDDD", lw=0.45, zorder=1)
    sc = ax.scatter(xy[:, 0], xy[:, 1], s=18, c=inh.rho_AD, cmap=RHO_CMAP, vmin=-0.3, vmax=0.3, lw=0.3, edgecolors="white", zorder=3)
    ax.set_xticks([]); ax.set_yticks([]); ax.spines[:].set_visible(False); ax.set_aspect("equal", "datalim"); ax.margins(0.12)
    hcolorbar(fig, ax, sc, "ρ with AD", ticks=(-0.3, 0, 0.3), rect=(0.55, -0.12, 0.45, 0.04))
    free_note(ax, minus(f"I = {Ps.loc['IN', 'morans_I']:.2f}"), color=INK, order=("ul", "ur", "ll", "lr"))
    title(ax, "PsychAD inhibitory graph")
    SAVE(fig, "Fig5")


GEO_LAB = {"scvi": "scVI", "pca": "PCA", "corr": "Corr.", "chromatin": "Chromatin", "sar_chrom": "SAR", "taxonomy": "Taxonomy"}
MLAB = [("naive", "Naive"), ("stratified", "Within subclass"), ("fixed_effect", "Fixed effects"), ("msr", "MSR"),
        ("variogram", "Variogram"), ("gls_kernel", "Kernel GLS"), ("combined", "Combined")]


def with_combined(d):
    d = d.copy(); d["P_combined"] = np.maximum(d.P_variogram, d.P_fixed_effect); return d


def figure5():
    """Calibration when the model of the surrogates is wrong (revision 1)."""
    from matplotlib.colors import LinearSegmentedColormap
    R = T("representation_sensitivity.csv"); Ps = T("psychad_second_atlas.csv").set_index("class"); Rp = T("psychad_random_phenotypes.csv")
    G = with_combined(T("geometry_mismatch.csv")); Dn = with_combined(T("donor_null_benchmark.csv"))
    SC = T("scvi_sensitivity.csv") if os.path.exists(os.path.join(TAB, "scvi_sensitivity.csv")) else None
    rate = lambda v, a=0.05: float(np.mean(np.asarray(v, float) <= a))
    reps = ["scvi_k5", "scvi_k3", "scvi_k10", "pca", "corr"]
    lab = {"scvi_k5": "scVI, k=5", "scvi_k3": "scVI, k=3", "scvi_k10": "scVI, k=10", "pca": "PCA", "corr": "Correlation", "retrained": "scVI retrained"}
    fig = plt.figure(figsize=(W, 200 * MM))
    gs = fig.add_gridspec(3, 3, height_ratios=[1, 1.05, 0.95], hspace=0.72, wspace=0.6, left=0.16, right=0.975, top=0.955, bottom=0.08)
    ax = fig.add_subplot(gs[0, 0]); panel(ax, "a")
    reps2 = reps + (["retrained"] if SC is not None else []); xs = np.arange(len(reps2))
    for m, l, col, mk in [mm for mm in METH if mm[0] in ("naive", "msr", "variogram")]:
        for tag in ("exc", "inh"):
            d = R[R["class"] == tag].set_index("representation").loc[reps][f"sim_typeI_{m}"].tolist()
            if SC is not None:
                d.append(float(SC[(SC["class"] == tag) & (SC.config != "atlas")][f"sim_typeI_{m}"].median()))
            ax.plot(xs, d, color=col, marker=mk, ms=3.2, lw=1, ls="-" if tag == "exc" else (0, (3, 1.5)), label=l if tag == "exc" else None)
    ax.axhline(0.05, **ALPHA_LINE); rep_axis(ax, reps2, lab); ax.set_ylabel("False-positive rate"); ax.set_ylim(0, 0.6)
    free_legend(ax, order=LOC("upper left"), ncol=1, fontsize=fs.FS - 0.5); title(ax, "Analysis geometry")
    ax = fig.add_subplot(gs[0, 1:]); panel(ax, "b")
    geoms = ["scvi", "pca", "corr", "chromatin", "sar_chrom", "taxonomy"]; cols = [(t, g) for t in ("exc", "inh") for g in geoms]
    Mx = np.array([[rate(G[(G["class"] == t) & (G.geometry == g) & (G.kind == "sim")][f"P_{m}"]) for t, g in cols] for m, _ in MLAB])
    cm_ = LinearSegmentedColormap.from_list("fpr", ["#FFFFFF", "#FCBBA1", "#CB181D"])
    ax.imshow(Mx, cmap=cm_, vmin=0, vmax=0.4, aspect="auto")
    for i in range(Mx.shape[0]):
        for k in range(Mx.shape[1]):
            ax.text(k, i, f"{100 * Mx[i, k]:.0f}", ha="center", va="center", fontsize=fs.FS - 1, color="white" if Mx[i, k] > 0.28 else INK)
    ax.set_yticks(range(len(MLAB))); ax.set_yticklabels([l for _, l in MLAB], fontsize=fs.FS - 0.5)
    ax.set_xticks(range(len(cols))); ax.set_xticklabels([GEO_LAB[g] for _, g in cols], rotation=40, ha="right", rotation_mode="anchor", fontsize=fs.FS - 1)
    ax.tick_params(length=0); ax.spines[:].set_visible(False); ax.axvline(len(geoms) - 0.5, color="white", lw=2.5)
    ax.text(2.5, -0.95, "Excitatory", ha="center", va="bottom", fontsize=fs.FS - 0.5, color=EXC)
    ax.text(8.5, -0.95, "Inhibitory", ha="center", va="bottom", fontsize=fs.FS - 0.5, color=INH)
    ax.set_ylim(len(MLAB) - 0.5, -1.6); title(ax, "False positives (%), maps generated by other models")
    ax = fig.add_subplot(gs[1, 0:2]); panel(ax, "c")
    BT = T("donor_null_by_target.csv"); BT = BT[BT.alpha == 0.05].set_index(["class", "target"])
    tg = [("random genes", "20 genes"), ("soma_volume", "Soma"), ("depth", "Depth"), ("detection", "Complexity")]
    MLc = MLAB + [("combined_dperm", "+ Donor perm.")]
    colc = [(t, g) for t in ("exc", "inh") for g, _ in tg]
    Mc = np.array([[BT.loc[(t, g), f"fpr_{m}"] for t, g in colc] for m, _ in MLc])
    ax.imshow(Mc, cmap=cm_, vmin=0, vmax=0.4, aspect="auto")
    for i in range(Mc.shape[0]):
        for k in range(Mc.shape[1]):
            ax.text(k, i, f"{100 * Mc[i, k]:.0f}", ha="center", va="center", fontsize=fs.FS - 1, color="white" if Mc[i, k] > 0.28 else INK)
    ax.set_yticks(range(len(MLc))); ax.set_yticklabels([l for _, l in MLc], fontsize=fs.FS - 0.5)
    ax.set_xticks(range(len(colc))); ax.set_xticklabels([dict(tg)[g] for _, g in colc], rotation=40, ha="right", rotation_mode="anchor", fontsize=fs.FS - 1)
    ax.tick_params(length=0); ax.spines[:].set_visible(False); ax.axvline(len(tg) - 0.5, color="white", lw=2.5)
    ax.axhline(len(MLAB) - 0.5, color="white", lw=2.5)
    ax.text(1.5, -0.95, "Excitatory", ha="center", va="bottom", fontsize=fs.FS - 0.5, color=EXC)
    ax.text(5.5, -0.95, "Inhibitory", ha="center", va="bottom", fontsize=fs.FS - 0.5, color=INH)
    ax.set_ylim(len(MLc) - 0.5, -1.6); title(ax, "False positives (%) of model-free null maps (donors permuted)")
    ax = fig.add_subplot(gs[1, 2]); panel(ax, "d")
    al = np.logspace(-3, -1, 30)
    mis = G[G.geometry != "scvi"]; isg = Dn.target.str.startswith("gene:")
    for m, col, ls_ in (("variogram", "#08519C", "-"), ("combined", "#2CA25F", "-")):
        for d, ls2 in ((mis, "-"), (Dn[isg], (0, (3, 1.5))), (Dn[~isg], (0, (1, 1)))):
            ax.plot(al, [rate(d[f"P_{m}"], a) for a in al], color=col, lw=1.1, ls=ls2)
    ax.plot(al, al, color=INK, lw=0.6, ls=(0, (1, 1.5))); ax.axhline(0.05, color=DEPLETED, lw=0.6, ls=(0, (4, 2)))
    ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlabel("Nominal α"); ax.set_ylabel("Realised false-positive rate")
    ax.set_xlim(2e-3, 0.1); ax.set_ylim(1e-3, 5)
    ax.legend(handles=[Line2D([], [], color="#08519C", label="Variogram"), Line2D([], [], color="#2CA25F", label="Combined"),
                       Line2D([], [], color=INK, label="Other models"),
                       Line2D([], [], color=INK, ls=(0, (3, 1.5)), label="Donor null, genes"),
                       Line2D([], [], color=INK, ls=(0, (1, 1)), label="Donor null, properties")],
              loc="upper left", fontsize=fs.FS - 2, frameon=False, handlelength=1.6, borderaxespad=0.1, labelspacing=0.25)
    title(ax, "Calibration curve")
    ax = fig.add_subplot(gs[2, 0:2]); panel(ax, "e")
    for k, cls in enumerate(["EN", "IN"]):
        vals = [Ps.loc[cls, f"sim_typeI_{m}"] for m, *_ in METH]
        ax.bar(np.arange(len(METH)) + (k - 0.5) * 0.38, vals, width=0.36, color=[c for *_, c, _ in METH], alpha=1.0 if k == 0 else 0.55,
               edgecolor=INK, lw=0.4, label=("Excitatory" if cls == "EN" else "Inhibitory") + f" ({int(Ps.loc[cls, 'n_subtypes'])} subtypes)")
    ax.axhline(0.05, **ALPHA_LINE)
    ax.set_xticks(range(len(METH))); ax.set_xticklabels([l.replace(" ", "\n") for _, l, *_ in METH], fontsize=fs.FS - 0.5); ax.set_ylabel("False-positive rate")
    ax.set_ylim(0, 0.3); free_legend(ax, order=LOC("upper right"))
    title(ax, "Independent atlas (PsychAD DLPFC)")
    ax = fig.add_subplot(gs[2, 2]); panel(ax, "f")
    for k, cls in enumerate(["EN", "IN"]):
        d = Rp[Rp["class"] == cls]
        for j, m in enumerate(["naive", "variogram"]):
            v = d[f"genes_{m}"].to_numpy().astype(float); v = np.where(v == 0, 0.5, v)
            ax.scatter(j + (k - 0.5) * 0.3 + np.random.default_rng(j + 3 * k).uniform(-0.06, 0.06, len(v)), v, s=4, alpha=0.4, color=CLS[cls], lw=0)
    logcount_axis(ax); ax.set_xticks([0, 1]); ax.set_xticklabels(["Naive", "Variogram"]); ax.set_xlim(-0.6, 1.6)
    ax.set_ylabel("False genes per phenotype"); title(ax, "PsychAD, random")
    SAVE(fig, "Fig5")


# ----------------------------------------------------------------------------- Fig 6  transcriptome
def figure6():
    C = T("gcea_null_calibration.csv"); R = T("gene_vulnerability_summary.csv").set_index("class"); STAB = T("gene_geometry_summary.csv"); STAB = STAB[STAB.geometry == "scvi"]
    K = T("gcea_vulnerability_exc.csv.gz"); Ka = T("gcea_vulnerability_exc_adj_detection.csv.gz").set_index("category")
    Ge = T("gene_vulnerability_correlates_exc.csv.gz"); Gi = T("gene_vulnerability_correlates_inh.csv.gz")
    fig = plt.figure(figsize=(W, 222 * MM))
    gs = fig.add_gridspec(4, 1, height_ratios=[1, 0.85, 0.85, 0.95], hspace=0.62, left=0.09, right=0.98, top=0.95, bottom=0.04)
    r1 = gs[0].subgridspec(1, 2, wspace=0.3); r2 = gs[1].subgridspec(1, 4, width_ratios=[0.3, 1.1, 0.9, 1.2], wspace=0.55)
    r3 = gs[2].subgridspec(1, 3, wspace=0.5)
    meth = [("random_genes", "Random genes", "#E0E0E0", "P")] + METH[:2] + METH[3:]
    rng = np.random.default_rng(0)
    for j, what in enumerate(["genes", "categories"]):
        ax = fig.add_subplot(r1[j]); panel(ax, "AB"[j]); labs = []
        for i, (m, lab, col, mk) in enumerate([mm for mm in meth if not (what == "genes" and mm[0] == "random_genes")]):
            for k, tag in enumerate(["exc", "inh"]):
                cc = CLS[tag]; v = C[C["class"] == tag][f"{what}_{m}"].to_numpy().astype(float); v = np.where(v == 0, 0.5, v)
                ax.scatter(i + (k - 0.5) * 0.32 + rng.uniform(-0.07, 0.07, len(v)), v, s=3, color=cc, alpha=0.25, lw=0, rasterized=True)
                obs = R.loc[tag, f"{what}_q_{m}"]
                if m == "variogram":
                    st_ = STAB[STAB["class"] == tag][f"{what}_q05"].tolist() + [obs]
                    ax.plot([i + (k - 0.5) * 0.32] * 2, [max(min(st_), 0.5), max(max(st_), 0.5)], color=cc, lw=2.2, alpha=0.6, zorder=3)
                    obs = float(np.median(st_))
                ax.scatter(i + (k - 0.5) * 0.32, max(obs, 0.5), marker="D", s=26, color=cc, edgecolors=INK, lw=0.6, zorder=4)
            labs.append(lab)
        logcount_axis(ax); ax.set_ylim(0.3, 3e4); ax.set_xticks(range(len(labs))); ax.set_xticklabels(labs, rotation=25, ha="right", rotation_mode="anchor")
        ax.set_ylabel(f"{what.capitalize()} at FDR < 0.05"); title(ax, "Genes" if what == "genes" else "Gene categories")
    fig.legend(handles=[Line2D([], [], marker="o", ls="", color=INK2, alpha=0.4, ms=3, label="Random phenotypes (100 per class)"),
                        Line2D([], [], marker="D", ls="", color=INK2, mec=INK, ms=4, label="Vulnerability (variogram: median and range of draws)"),
                        Patch(color=EXC, label="Excitatory"), Patch(color=INH, label="Inhibitory")],
               loc="upper center", bbox_to_anchor=(0.53, 0.998), ncol=4, frameon=False, columnspacing=1.0, fontsize=fs.FS - 0.5)
    ax = fig.add_subplot(r2[1]); panel(ax, "C")
    G = Ge.set_index("gene"); Kx = K.set_index("category")
    items = [("RELN", G.loc["RELN"]), ("DAB1", G.loc["DAB1"]), ("VLDLR", G.loc["VLDLR"]), ("RORB", G.loc["RORB"]),
             ("Reelin (GO)", Kx.loc["GO: reelin-mediated signaling pathway (GO:0038026)"]),
             ("Reelin (Reactome)", Kx.loc["Reactome: Reelin Signaling Pathway R-HSA-8866376"])]
    dumbbell(ax, [(lab, r.P_naive, r.P_variogram) for lab, r in items])
    ax.set_xlabel("−log$_{10}$ P (uncorrected)"); ax.set_xlim(0, 4.4)
    free_legend(ax, handles=[Line2D([], [], marker="o", ls="", color="#BDBDBD", ms=4, label="Naive"),
                             Line2D([], [], marker="o", ls="", color="#08519C", ms=4, label="Variogram")], order=LOC("upper right"),
                ncol=2, columnspacing=0.6)
    title(ax, "Reported correlates (exc.)")
    Ev = T("example_gene_values.csv"); En = T("example_gene_nulls.csv")
    ax = fig.add_subplot(r2[2]); panel(ax, "D")
    ax.scatter(Ev.vulnerability, Ev.DAB1, s=12, color=EXC, lw=0.3, edgecolors="white")
    r_obs = stats.spearmanr(Ev.vulnerability, Ev.DAB1)[0]
    ax.set_xlabel("Vulnerability (ρ)"); ax.set_ylabel("DAB1 (log CP10k)")
    free_note(ax, minus(f"r = {r_obs:.2f}"), color=INK, order=("ur", "ll", "lr", "ul")); title(ax, "Example: DAB1")
    ax = fig.add_subplot(r2[3]); panel(ax, "E")
    g = np.linspace(-0.85, 0.85, 300); hmax = 0
    for colname, col_, lab_ in (("r_naive", "#9E9E9E", "Naive"), ("r_variogram", "#08519C", "Variogram")):
        v = En[colname].to_numpy(); d = stats.gaussian_kde(v)(g); hmax = max(hmax, d.max())
        ax.fill_between(g, 0, d, color=col_, alpha=0.25, lw=0, label=f"{lab_}: {pfmt(G.loc['DAB1', 'P_naive' if colname == 'r_naive' else 'P_variogram'])}")
        ax.plot(g, d, color=col_, lw=1.1)
    vline(ax, r_obs, 0, hmax * 1.05, color=EXC, lw=1.5); vline(ax, -r_obs, 0, hmax * 1.05, color=EXC, lw=0.8, ls=(0, (2, 2)))
    ax.set_xlabel("r expected by chance"); ax.set_yticks([]); ax.spines["left"].set_visible(False)
    ax.set_ylim(0, hmax * 1.7); free_legend(ax, order=LOC("upper right"), fontsize=fs.FS - 0.5)
    title(ax, "DAB1 against two nulls")
    for j, (tag, Gd) in enumerate((("exc", Ge), ("inh", Gi))):
        ax = fig.add_subplot(r3[j]); panel(ax, "FG"[j])
        ax.scatter(-np.log10(Gd.P_naive), -np.log10(Gd.P_variogram), s=2, color=CLS[tag], alpha=0.25, lw=0, rasterized=True)
        ax.plot([0, 4.1], [0, 4.1], color=INK, lw=0.6, ls=(0, (2, 2)))
        ax.set_xlim(0, 4.2); ax.set_ylim(0, 4.2)
        ax.set_xlabel("−log$_{10}$ P, naive"); ax.set_ylabel("−log$_{10}$ P, variogram")
        title(ax, f"{CLASS_LAB[tag]} genes ({len(Gd):,})")
    ax = fig.add_subplot(r3[2]); panel(ax, "H")
    for tag, Gd in (("exc", Ge), ("inh", Gi)):
        ax.hist(Gd.nullsd_variogram / Gd.nullsd_naive, bins=40, color=CLS[tag], alpha=0.45, label=CLASS_LAB[tag])
    ax.set_xlabel("Null s.d. of r, variogram / naive"); ax.set_ylabel("Genes")
    free_legend(ax, order=LOC("upper right")); title(ax, "Wider chance correlations")
    ax = fig.add_subplot(gs[3]); panel(ax, "I")
    GS = T("gene_geometry_summary.csv")
    groups = [("scvi", "scVI, 10 draws"), ("scvi_pooled_100k", "scVI, pooled 100,000"), ("chromatin", "Chromatin"),
              ("genesplit", "Gene split (genes excluded)"), ("donorsplit", "Donor split")]
    rng = np.random.default_rng(3)
    for gi, (key, lab_) in enumerate(groups):
        for k, tag in enumerate(("exc", "inh")):
            d = GS[(GS["class"] == tag) & (GS.geometry.str.startswith(key) if key != "scvi" else (GS["class"] == tag) & (GS.geometry == "scvi"))]
            if key == "scvi_pooled_100k":
                d = GS[(GS["class"] == tag) & (GS.geometry == key)]
            if not len(d):
                continue
            x = gi + (k - 0.5) * 0.3 + rng.uniform(-0.06, 0.06, len(d))
            ax.scatter(x, d.genes_q05 + 0.5, s=16, color=CLS[tag], lw=0.3, edgecolors="white", zorder=3, label=CLASS_LAB[tag] if gi == 0 else None)
            ax.scatter(x, d.overlap_primary + 0.5, s=16, marker="_", color=INK, lw=1.0, zorder=4, label="in primary list" if gi == 0 and k == 0 else None)
    ax.set_yscale("log"); ax.set_yticks([0.5, 1.5, 10.5, 100.5]); ax.set_yticklabels(["0", "1", "10", "100"]); ax.minorticks_off(); ax.set_ylim(0.35, 900)
    ax.set_xticks(range(len(groups))); ax.set_xticklabels([l for _, l in groups], fontsize=fs.FS - 0.5); ax.set_xlim(-0.6, len(groups) - 0.4)
    ax.set_ylabel("Genes at FDR < 0.05 (variogram)")
    free_legend(ax, order=LOC("upper right"), ncol=3, fontsize=fs.FS - 0.5)
    title(ax, "The gene list depends on surrogate draws and on the representation of relatedness")
    SAVE(fig, "Fig6")


# ----------------------------------------------------------------------------- Fig 7  determinants
def figure7():
    Dt = T("vulnerability_determinants.csv"); Rg = T("determinants_regions.csv"); M = T("merfish_supertype_summary.csv").set_index("supertype")
    Sc = T("merfish_section_cells.csv"); Dp = T("merfish_depth_profiles.csv")
    rho = pd.concat([T("vuln_axis_full_exc.csv"), T("vuln_axis_full_inh.csv")]).set_index("supertype").rho_within_class
    b = np.polyfit(Sc.down, Sc.depth, 1)[0]                       # depth units per section unit (depth is linear in 'down')
    fig = plt.figure(figsize=(W, 222 * MM))
    outer = fig.add_gridspec(3, 1, height_ratios=[1.3, 0.95, 1.0], hspace=0.42, left=0.08, right=0.975, top=0.965, bottom=0.05)
    r1 = outer[0].subgridspec(1, 4, width_ratios=[0.8, 1, 0.8, 1], wspace=0.3)
    r2 = outer[1].subgridspec(1, 3, wspace=1.05, width_ratios=[0.85, 1.05, 0.85]); r3 = outer[2].subgridspec(1, 3, wspace=0.6, width_ratios=[0.9, 0.9, 1.2])
    gcol = {"Depleted": DEPLETED, "Retained": RETAINED, "Unchanged": "#9E9E9E"}
    for j, (cls_name, tag) in enumerate((("Neuronal: Glutamatergic", "exc"), ("Neuronal: GABAergic", "inh"))):
        ax = fig.add_subplot(r1[2 * j]); panel(ax, "AC"[j])
        oth = Sc[Sc.cls != cls_name]; me = Sc[(Sc.cls == cls_name) & Sc.supertype.isin(rho.index)]
        ax.scatter(oth.along * b, oth.depth, s=0.5, color="#E3E3E3", lw=0, rasterized=True)
        vv = me.supertype.map(rho).to_numpy(); o_ = np.argsort(np.abs(vv))
        sc = ax.scatter(me.along.to_numpy()[o_] * b, me.depth.to_numpy()[o_], s=2.0, c=vv[o_], cmap=RHO_CMAP, vmin=-0.55, vmax=0.55,
                        lw=0, rasterized=True)
        ax.set_xlim((Sc.along * b).quantile(0.002), (Sc.along * b).quantile(0.998)); ax.set_ylim(1.0, 0.0)
        ax.set_aspect("equal", adjustable="box"); ax.set_xticks([]); ax.set_yticks([]); ax.spines[:].set_visible(False)
        title(ax, CLASS_LAB[tag])
        hcolorbar(fig, ax, sc, "Vulnerability (ρ)", rect=(0.1, -0.07, 0.8, 0.03))
        ax = fig.add_subplot(r1[2 * j + 1]); panel(ax, "BD"[j])
        for gname, d in Dp[Dp["class"] == tag].groupby("group"):
            ax.plot(d.density, d.depth_mid, color=gcol[gname], lw=1.3, label=f"{gname} ({int(d.n_cells.iloc[0]):,})")
        ax.set_ylim(1.0, 0.0); ax.set_yticks([0, 0.25, 0.5, 0.75, 1]); ax.set_yticklabels(["pia", "0.25", "0.5", "0.75", "WM"])
        ax.set_xlabel("Density of cells")
        lo, hi = ax.get_xlim(); ax.set_xlim(0, hi * 1.05)
        free_legend(ax, order=("lower right", "center right", "upper right"), fontsize=fs.FS - 0.5, handlelength=1.2)
        title(ax, "Depth profile")

    def scat(ax, tag, ycol, xlab, mapname):
        a = T(f"vuln_axis_full_{tag}.csv").set_index("supertype").join(M[[ycol]], how="inner")
        ax.scatter(a[ycol], a.rho_within_class, s=12, color=CLS[tag], lw=0.3, edgecolors="white")
        z = np.polyfit(a[ycol], a.rho_within_class, 1); xx = np.linspace(a[ycol].min(), a[ycol].max(), 20)
        ax.plot(xx, np.polyval(z, xx), color=INK, lw=0.9)
        r = Dt[(Dt["class"] == tag) & (Dt["map"] == mapname)].iloc[0]
        ax.set_xlabel(xlab); ax.set_ylabel("Vulnerability (ρ)")
        free_note(ax, f"variogram\n{pfmt(r.P_variogram)}", color=INK, fontsize=fs.FS - 0.5)
        return r

    ax = fig.add_subplot(r2[0]); panel(ax, "E")
    r = scat(ax, "exc", "volume_z_median", "Soma volume (z in section)", "volume_section_z")
    title(ax, minus(f"Soma size (r = {r.r:.2f})"))
    ax = fig.add_subplot(r2[1]); panel(ax, "F")
    soma_forest(ax, Dt)
    ax = fig.add_subplot(r2[2]); panel(ax, "G")
    r = scat(ax, "inh", "depth_median", "Depth from pia", "depth")
    title(ax, minus(f"Depth, inh. (r = {r.r:.2f})"))
    for j, (tag, mp, lab_) in enumerate((("exc", "volume_section_z", "Exc. ~ soma"), ("inh", "depth", "Inh. ~ depth"))):
        ax = fig.add_subplot(r3[j]); panel(ax, "HI"[j])
        d = Rg[(Rg["class"] == tag) & (Rg["map"] == mp)].sort_values("r"); ys = np.arange(len(d))
        inc = d.included.to_numpy(bool); sig = (d.P_variogram < 0.05).to_numpy() & inc
        ax.hlines(ys, 0, d.r, color=GRID, lw=0.8)
        ax.scatter(d.r[sig], ys[sig], s=20, color=CLS[tag], zorder=3)
        ax.scatter(d.r[~sig & inc], ys[~sig & inc], s=20, facecolors="white", edgecolors=CLS[tag], lw=0.9, zorder=3)
        ax.scatter(d.r[~inc], ys[~inc], s=20, facecolors="white", edgecolors="#9E9E9E", lw=0.9, zorder=3)
        ax.set_yticks(ys); ax.set_yticklabels([f"{r_}*" if not i_ else r_ for r_, i_ in zip(d.region, inc)]); vline(ax, 0, -0.5, len(d) - 0.5, color=INK, lw=0.5)
        ax.set_xlim(-1, 1); ax.set_ylim(-0.7, len(d) - 0.3); ax.set_xlabel("r with regional vulnerability")
        free_legend(ax, handles=[Line2D([], [], marker="o", ls="", color=CLS[tag], ms=4, label="P < 0.05"),
                                 Line2D([], [], marker="o", ls="", mfc="white", mec=CLS[tag], ms=4, label="n.s.")],
                    order=LOC("lower right" if tag == "exc" else "upper left"), fontsize=fs.FS - 0.5, handletextpad=0.2)
        title(ax, f"{lab_}, regions")
    ax = fig.add_subplot(r3[2]); panel(ax, "J")
    hs = []
    for tag in ("exc", "inh"):
        a = T(f"vuln_axis_full_{tag}.csv").set_index("supertype").join(M[["rho_insitu"]], how="inner")
        r = Dt[(Dt["class"] == tag) & (Dt["map"] == "insitu_trend")].iloc[0]
        ax.scatter(a.rho_within_class, a.rho_insitu, s=10, color=CLS[tag], lw=0.3, edgecolors="white")
        hs.append(Line2D([], [], marker="o", ls="", color=CLS[tag], ms=3.5, label=minus(f"{CLASS_LAB[tag][:3]}.: r = {r.r:.2f}, {pfmt(r.P_variogram)}")))
    ax.set_xlabel("Vulnerability, snATAC"); ax.set_ylabel("Vulnerability, MERFISH")
    free_legend(ax, handles=hs, order=LOC("upper left"), handletextpad=0.2, fontsize=fs.FS - 0.5)
    title(ax, "In situ (no nuclear sorting)")
    SAVE(fig, "Fig7")


def soma_forest(ax, Dt):
    """-log10 P of the excitatory soma-volume association under every test, estimator and adjustment
    (for the adjustment for all quality measures together, the combined test and donor permutation)."""
    ex = lambda n: os.path.exists(os.path.join(TAB, n))
    rows = []                                                     # (label, P variogram, P kernel GLS or donor permutation)
    pr = Dt[(Dt["class"] == "exc") & (Dt["map"] == "volume_section_z")].iloc[0]
    GR = T("gls_real.csv"); gl = lambda t: GR[(GR["class"] == "exc") & (GR.test == t) & (GR.model == "gls_kernel")].value.iloc[0]
    rows.append(("Primary", pr.P_variogram, gl("vulnerability~volume_section_z")))
    pd_ = Dt[(Dt["class"] == "exc") & (Dt["map"] == "partial volume_section_z|depth")].iloc[0]
    rows.append(("| depth", pd_.P_variogram, gl("vulnerability~volume_section_z|depth")))
    if ex("donor_permutation_tests.csv"):
        D = T("donor_permutation_tests.csv"); v = D[(D["class"] == "exc") & (D.target == "soma volume (section z)")].P_donor_permutation.iloc[0]
        rows.append(("Donor perm.", v, np.nan, "donor"))
    if ex("vulnerability_robustness.csv"):
        R = T("vulnerability_robustness.csv"); R = R[R["class"] == "exc"].set_index("variant")
        for k, lab in (("clr", "CLR"), ("alr_stable", "ALR"), ("age_adjusted", "Covariates")):
            rows.append((lab, R.loc[k, "assoc_P_variogram"], R.loc[k, "assoc_P_gls_kernel"]))
    if ex("soma_technical.csv"):
        S = T("soma_technical.csv"); S = S[S["class"] == "exc"].set_index("analysis")
        for k, lab in (("vulnerability ~ soma | detection_fraction", "| detection"), ("vulnerability ~ soma | median_umis", "| UMIs"),
                       ("vulnerability ~ soma | slope_log_fragments", "| frag. slope"), ("vulnerability ~ soma | slope_log_umis", "| UMI slope")):
            if k in S.index:
                rows.append((lab, S.loc[k, "P_variogram"], S.loc[k, "P_gls_kernel"]))
    if ex("soma_strict_adjusted.csv"):                            # revision 2: all quality measures together
        S2 = T("soma_strict_adjusted.csv").set_index("model")
        rows.append(("| all quality", S2.loc["all quality", "P_combined"], S2.loc["all quality", "P_gls_kernel"], "combined"))
        rows.append(("Donor perm. | all", S2.loc["all quality", "P_donor_perm_joint"], np.nan, "donor"))
    if ex("age_effects.csv"):
        A = T("age_effects.csv").set_index("analysis")
        k = "exc: vulnerability ~ age-adjusted soma volume"
        if k in A.index:
            rows.append(("Age-adj. soma", A.loc[k, "P_variogram"], np.nan))
    if ex("insitu_determinants.csv"):
        Q = T("insitu_determinants.csv"); q = Q[(Q["class"] == "exc") & (Q["map"] == "volume_section_z")].iloc[0]
        rows.append(("In situ", q.P_variogram, gl("insitu~volume_section_z")))
    y = np.arange(len(rows))[::-1]
    MK = {"variogram": ("o", "#08519C"), "combined": ("^", "#08519C"), "donor": ("s", INK)}
    for yy, row in zip(y, rows):
        lab, p1, p2 = row[:3]; mk, col = MK[row[3] if len(row) > 3 else "variogram"]
        cap = lambda p_: min(-np.log10(max(p_, 1e-12)), 5.0)          # P < 1e-5 drawn at the axis edge
        ax.scatter(cap(p1), yy, s=18, marker=mk, color=col, zorder=3, clip_on=False)
        if np.isfinite(p2):
            ax.scatter(cap(p2), yy, s=18, marker="D", facecolors="white", edgecolors="#A63603", lw=0.8, zorder=3, clip_on=False)
    vline(ax, -np.log10(0.05), -0.5, len(rows) - 0.5, **ALPHA_LINE); vline(ax, -np.log10(0.01), -0.5, len(rows) - 0.5, color=DEPLETED, lw=0.6, ls=(0, (4, 2)))
    ax.set_yticks(y); ax.set_yticklabels([r[0] for r in rows], fontsize=fs.FS - 1); ax.set_ylim(-0.7, len(rows) + 0.9)
    ax.set_xlabel("−log$_{10}$ P"); ax.set_xlim(0, 5.0); ax.set_xticks([0, 1, 2, 3, 4, 5]); ax.set_xticklabels(["0", "1", "2", "3", "4", "≥5"])
    free_legend(ax, handles=[Line2D([], [], marker="o", ls="", color="#08519C", ms=4, label="Variogram"),
                             Line2D([], [], marker="^", ls="", color="#08519C", ms=4, label="Combined"),
                             Line2D([], [], marker="s", ls="", color=INK, ms=4, label="Donor perm."),
                             Line2D([], [], marker="D", ls="", mfc="white", mec="#A63603", ms=4, label="Kernel GLS")],
                order=LOC("upper right"), fontsize=fs.FS - 1, ncol=2, columnspacing=0.5)
    title(ax, "Tests and adjustments")


# ----------------------------------------------------------------------------- Fig 8  chromatin
def figure8():
    C = T("identity_coherence_partitions.csv"); P = T("identity_structure_partitions.csv.gz"); K = T("calibration_identity_null.csv")
    Mt = T("identity_matched_null.csv"); Mp = T("identity_matched_null_partitions.csv")
    fig = plt.figure(figsize=(W, 195 * MM))
    gs = fig.add_gridspec(3, 3, hspace=0.62, wspace=0.55, left=0.1, right=0.975, top=0.955, bottom=0.09)
    ax = fig.add_subplot(gs[0, 0]); panel(ax, "A")
    for k, cls in enumerate(["excitatory", "inhibitory"]):
        c = C[C["class"] == cls]; r = c[~c.observed].coherence_d; o = c[c.observed].coherence_d.iloc[0]; y0 = 1 - k
        density_rows(ax, [(y0, r.to_numpy(), NULL_FILL, NULL_LINE)], np.linspace(0.5, 3.3, 300))
        vline(ax, o, y0, y0 + 0.8, color=CLS[cls], lw=1.6)
        ax.text(o + 0.08, y0 + 0.5, f"+{(o - r.mean()) / r.std():.1f} s.d.", va="center", fontsize=fs.FS, color=INK)
    ax.set_yticks([1.3, 0.3]); ax.set_yticklabels(["Excitatory", "Inhibitory"]); ax.set_xlim(0.4, 4.3); ax.set_ylim(-0.05, 2.05)
    ax.set_xlabel("Coherence d of partition"); title(ax, "Vulnerable sets are coherent")
    ax = fig.add_subplot(gs[0, 1:]); panel(ax, "B")
    s = P[P.test == "within Sst"]; o = s[s.observed].iloc[0]
    ax.scatter(s.auroc_rna, s.auroc_motif, s=2, color="#BDBDBD", lw=0, rasterized=True, label="Other partitions (8,008)")
    ax.scatter([o.auroc_rna], [o.auroc_motif], s=50, marker="D", color=INH, edgecolors="white", lw=0.6, zorder=4, label="Observed partition")
    ax.set_xlabel("snRNA classifier AUROC (identity)"); ax.set_ylabel("Chromatin AUROC")
    free_note(ax, f"Partitions of the Sst supertypes; ρ = {stats.spearmanr(s.auroc_rna, s.auroc_motif)[0]:.2f}", color=INK, order=("ul", "lr"))
    free_legend(ax, order=LOC("lower right"), markerscale=1.0); title(ax, "Chromatin separability tracks identity")
    for j, cls in enumerate(["excitatory", "inhibitory"]):
        ax = fig.add_subplot(gs[1, j]); panel(ax, "CD"[j])
        rnd = C[(C["class"] == cls) & ~C.observed].auroc_motif; mat = Mp[(Mp["class"] == cls) & ~Mp.observed].auroc_motif
        obs = Mp[(Mp["class"] == cls) & Mp.observed].auroc_motif.iloc[0]
        g = np.linspace(min(rnd.min(), mat.min()) - 0.01, max(mat.max(), obs) + 0.01, 300)
        h1 = fp.kde(ax, rnd, NULL_LINE, fill=NULL_FILL, alpha=1, grid=g, label="Random")
        h2 = fp.kde(ax, mat, "#08519C", fill="#9EC9E2", alpha=0.0, grid=g, lw=1.3, label="Coherence-matched")
        vline(ax, obs, 0, max(h1, h2) * 1.1, color=CLS[cls], lw=1.6)
        p_rand = (np.sum(rnd >= obs - 1e-12) + 1) / (len(rnd) + 1)
        ax.set_xlabel("Chromatin AUROC"); ax.set_yticks([]); ax.spines["left"].set_visible(False); ax.set_ylim(0, max(h1, h2) * 2.0)
        free_note(ax, f"random {pfmt(p_rand)}\nmatched {pfmt(Mt[Mt['class'] == cls].P_motif_among_matched.iloc[0])}",
                  color=INK, order=("ul", "ur"), fontsize=fs.FS - 0.5)
        if j == 1:
            free_legend(ax, handles=[Patch(color=NULL_FILL, label="Random"), Line2D([], [], color="#08519C", lw=1.3, label="Matched"),
                                     Line2D([], [], color=INK2, lw=1.6, label="Observed")], order=LOC("upper right"), fontsize=fs.FS - 0.5)
        title(ax, f"{cls.capitalize()}, all supertypes")
    ax = fig.add_subplot(gs[1, 2]); panel(ax, "E")
    rows = []
    for cls in ["excitatory", "inhibitory"]:
        rnd = C[(C["class"] == cls) & ~C.observed].auroc_motif; ob = C[(C["class"] == cls) & C.observed].auroc_motif.iloc[0]
        rows.append((f"{cls.capitalize()[:3]}., all", (np.sum(rnd >= ob - 1e-12) + 1) / (len(rnd) + 1), Mt[Mt["class"] == cls].P_motif_among_matched.iloc[0]))
    for t_ in ["within Sst", "within Vip", "within Pvalb"]:
        o = K[(K.test == t_) & (K.scenario == "observed vulnerability partition")].iloc[0]
        rows.append((t_.replace("within ", "Within "), o.P_permutation_observed, o.P_local_linear_observed))
    dumbbell(ax, rows); ax.set_xlabel("−log$_{10}$ P"); ax.set_xlim(-0.1, 3.4)
    free_legend(ax, handles=[Line2D([], [], marker="o", ls="", color="#BDBDBD", ms=4, label="Permutation"),
                             Line2D([], [], marker="o", ls="", color="#08519C", ms=4, label="Matched")], order=LOC("upper right"),
                ncol=2, columnspacing=0.5)
    title(ax, "Two nulls, same data")
    k = K[K.scenario == "null (identity only)"]
    ax = fig.add_subplot(gs[2, 0]); panel(ax, "F")
    for t_, mk in (("within Sst", "o"), ("within Vip", "s"), ("within Pvalb", "^")):
        g = k[k.test == t_].sort_values("lambda")
        ax.plot(g["lambda"], g.reject_permutation, color="#BDBDBD", ls=(0, (3, 2)), marker=mk, ms=3, lw=1)
        ax.plot(g["lambda"], g.reject_knn, color="#6BAED6", marker=mk, ms=3, lw=1)
        ax.plot(g["lambda"], g.reject_local_linear, color="#08519C", marker=mk, ms=3, lw=1)
    ax.axhline(0.05, **ALPHA_LINE); ax.set_ylim(-0.02, 1.02)
    ax.set_xlabel("Identity weight λ"); ax.set_ylabel("False-positive rate"); title(ax, "Type I error")
    ax = fig.add_subplot(gs[2, 1]); panel(ax, "G")
    from matplotlib.colors import LinearSegmentedColormap
    PV = T("partition_validation.csv"); PV = PV[PV.generator != "observed"]
    gens = ["grf_scvi_0.5", "grf_scvi_1", "grf_scvi_2", "grf_pca_1", "abundance", "contiguity", "compactness", "random"]
    glab = {"grf_scvi_0.5": "Field, ℓ 0.5", "grf_scvi_1": "Field, ℓ 1", "grf_scvi_2": "Field, ℓ 2", "grf_pca_1": "Field, PCA",
            "abundance": "Abundance", "contiguity": "Contiguity", "compactness": "Compactness", "random": "Random"}
    tests = [("reject_permutation", "Perm."), ("reject_knn", "NN"), ("reject_local_linear", "Local"), ("reject_local_multi", "Local+")]
    Mx = np.array([[PV[PV.generator == g_][t_].max() for t_, _ in tests] for g_ in gens])
    cm_ = LinearSegmentedColormap.from_list("fpr", ["#FFFFFF", "#FCBBA1", "#CB181D"])
    ax.imshow(Mx, cmap=cm_, vmin=0, vmax=0.4, aspect="auto")
    for i in range(Mx.shape[0]):
        for j in range(Mx.shape[1]):
            ax.text(j, i, f"{100 * Mx[i, j]:.0f}", ha="center", va="center", fontsize=fs.FS - 1.5, color="white" if Mx[i, j] > 0.28 else INK)
    ax.set_yticks(range(len(gens))); ax.set_yticklabels([glab[g_] for g_ in gens], fontsize=fs.FS - 1)
    ax.set_xticks(range(len(tests))); ax.set_xticklabels([l for _, l in tests], fontsize=fs.FS - 1)
    ax.tick_params(length=0); ax.spines[:].set_visible(False); title(ax, "Other generators")
    ax = fig.add_subplot(gs[2, 2]); panel(ax, "H")
    k2 = K[K.scenario == "signal at high coherence"]
    for t_, mk in (("within Sst", "o"), ("within Vip", "s"), ("within Pvalb", "^")):
        g = k2[k2.test == t_].sort_values("mean_motif_excess_auroc")
        ax.plot(g.mean_motif_excess_auroc, g.reject_local_linear, color="#08519C", marker=mk, ms=3.5, lw=1)
        o = K[(K.test == t_) & (K.scenario == "observed vulnerability partition")].iloc[0]
        ax.plot([o.mean_motif_excess_auroc], [-0.06], marker=mk, color=INH, ms=5, clip_on=False)
    ax.axhline(0.8, color=GRID, lw=0.6, ls=(0, (2, 2))); ax.set_ylim(-0.08, 1.02)
    ax.set_xlabel("AUROC beyond identity"); ax.set_ylabel("Power"); title(ax, "Power (green: observed)")
    fig.legend(handles=[Line2D([], [], color="#BDBDBD", ls=(0, (3, 2)), label="Label permutation"),
                        Line2D([], [], color="#6BAED6", label="Nearest neighbour"), Line2D([], [], color="#08519C", label="Local identity-matched"),
                        Line2D([], [], marker="o", ls="", color=INK2, ms=4, label="Sst"), Line2D([], [], marker="s", ls="", color=INK2, ms=4, label="Vip"),
                        Line2D([], [], marker="^", ls="", color=INK2, ms=4, label="Pvalb")],
               loc="lower center", ncol=6, bbox_to_anchor=(0.53, 0.002), frameon=False)
    SAVE(fig, "Fig8")


# ----------------------------------------------------------------------------- Additional file 1
def supplementary():
    """Figs S1 (donor margins) and S2 (transfer): the panels of figures_core.py, with
    lower-case letters, saved here as FigS1/FigS2."""
    names, orig = {"Fig5": "FigS1", "Fig6": "FigS2"}, fs.save
    fp.panel = panel
    fs.save = lambda fig, name, **k: orig(fig, names[name], outdir=OUT, max_w=190.5, max_h=225.5)
    try:
        fp.figure5(); fp.figure6()
    finally:
        fs.save = orig


if __name__ == "__main__":
    for w in (sys.argv[1:] or ["1", "2", "3", "4", "5", "6", "7", "8", "S"]):
        {"1": figure1, "2": figure2, "3": figure3, "4": figure4, "5": figure5, "6": figure6, "7": figure7, "8": figure8,
         "S": supplementary}[w]()
        plt.close("all")
