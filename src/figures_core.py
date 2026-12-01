"""
figures_core.py — the six figures of the manuscript.
Every panel is read from a saved result table; nothing is recomputed here
beyond densities, medians and a least-squares line. Visual system:
figstyle.py (Arial, 8 pt, 190 mm, TIFF + PDF + PNG).

Usage: python src/figures_core.py [1 2 ...]
"""
import os, sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.transforms as mtr
from matplotlib.lines import Line2D
from matplotlib.patches import FancyBboxPatch, Patch
from scipy import stats

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import figstyle as fs
from figstyle import (DEPLETED, RETAINED, NS, EXC, INH, INK, INK2, GRID, NULL_FILL, NULL_LINE,
                          PERM, MATCHED, RHO_CMAP, MM, WIDTH, panel, title, note, pfmt, minus)

TAB = os.path.join(os.path.dirname(HERE), "results", "tables")
CLS = {"excitatory": EXC, "inhibitory": INH}
from matplotlib.colors import LinearSegmentedColormap
AUC_CMAP = LinearSegmentedColormap.from_list("auc", ["#8C510A", "#F5F5F5", "#5E3C99"])   # below / above 0.5; no polarity hues
T = lambda n, **k: pd.read_csv(os.path.join(TAB, n), **k)


def kde(ax, v, color, lw=1.0, fill=None, alpha=0.35, bw=None, grid=None, scale=1.0, label=None):
    v = np.asarray(v, float); v = v[np.isfinite(v)]
    g = grid if grid is not None else np.linspace(v.min(), v.max(), 300)
    d = stats.gaussian_kde(v, bw_method=bw)(g) * scale
    if fill:
        ax.fill_between(g, 0, d, color=fill, alpha=alpha, lw=0)
    ax.plot(g, d, color=color, lw=lw, label=label)
    return d.max()


# ----------------------------------------------------------------------------- Fig 1
def schematic(ax):
    ax.set_xlim(0, 100); ax.set_ylim(0, 22); ax.axis("off")
    boxes = [(0, "Data", "SEA-AD MTG snATAC and\nmultiome, 84 donors;\nsnRNA in 10 regions"),
             (25.5, "Vulnerability", "Supertype abundance vs\npseudo-progression\n(Spearman ρ)"),
             (51, "Identity structure", "Supertype centroids in\nthe snRNA latent;\nMoran's I, coherence"),
             (76.5, "Chromatin test", "Motif-classifier AUROC\nvs identity-matched\npartitions; GSE214979")]
    for x, head, body in boxes:
        ax.add_patch(FancyBboxPatch((x, 1), 23.5, 20, boxstyle="round,pad=0,rounding_size=1.2",
                                    fc="#F2F2F2", ec="none"))
        ax.text(x + 1.5, 19.3, head, fontsize=fs.FS, fontweight="bold", va="top", color=INK)
        ax.text(x + 1.5, 13.8, body, fontsize=fs.FS, va="top", color=INK2, linespacing=1.25)
    for x in (23.5, 49, 74.5):
        ax.annotate("", xy=(x + 2, 11), xytext=(x, 11), arrowprops=dict(arrowstyle="-|>", color=INK2, lw=0.8))


def figure1():
    exc, inh = T("vuln_axis_full_exc.csv"), T("vuln_axis_full_inh.csv")
    rho = pd.concat([exc, inh]).set_index("supertype").rho_within_class
    fig = plt.figure(figsize=(WIDTH, 128 * MM))
    gs = fig.add_gridspec(2, 2, height_ratios=[0.36, 1], width_ratios=[0.85, 1.45], hspace=0.3, wspace=0.26,
                          left=0.07, right=0.99, top=0.98, bottom=0.14)
    ax = fig.add_subplot(gs[0, :]); panel(ax, "A"); schematic(ax)

    ax = fig.add_subplot(gs[1, 0]); panel(ax, "B")
    a = T("atlas_umap_mtg_atac.csv.gz")
    neu = a["class"].str.startswith("Neuronal")
    ax.scatter(a.umap1[~neu], a.umap2[~neu], s=0.05, color="#E6E6E6", lw=0, rasterized=True)
    r = a.supertype[neu].map(rho)
    o = np.argsort(-np.abs(r.fillna(0).to_numpy()))[::-1]
    sc = ax.scatter(a.umap1[neu].to_numpy()[o], a.umap2[neu].to_numpy()[o], s=0.05, c=r.to_numpy()[o],
                    cmap=RHO_CMAP, vmin=-0.55, vmax=0.55, lw=0, rasterized=True)
    ax.set_xticks([]); ax.set_yticks([]); ax.spines[:].set_visible(False); ax.set_aspect("equal", "datalim")
    for sub_, lab in [("L2/3 IT", "L2/3 IT"), ("L4 IT", "L4 IT"), ("Sst", "Sst"), ("Pvalb", "Pvalb"), ("Vip", "Vip")]:
        m = a.subclass == sub_
        ax.text(a.umap1[m].median(), a.umap2[m].median(), lab, fontsize=fs.FS, ha="center", va="center", color=INK,
                bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.75))
    cax = ax.inset_axes([0.02, 0.06, 0.32, 0.035])
    cb = fig.colorbar(sc, cax=cax, orientation="horizontal", ticks=[-0.5, 0, 0.5])
    cb.ax.set_xticklabels(["−0.5", "0", "0.5"]); cb.outline.set_visible(False)
    cb.set_label("Supertype ρ", fontsize=fs.FS, labelpad=1)
    title(ax, "MTG snATAC atlas, 516,389 nuclei")

    ax = fig.add_subplot(gs[1, 1]); panel(ax, "C")
    x0, ticks, labs, rng = 0, [], [], np.random.default_rng(3)
    for cls, d in (("excitatory", exc), ("inhibitory", inh)):
        order = d.groupby("subclass").rho_within_class.median().sort_values().index
        start = x0
        for sub_ in order:
            g = d[d.subclass == sub_]
            col = np.where(~g.significant_FDR05, NS, np.where(g.rho_within_class < 0, DEPLETED, RETAINED))
            ax.scatter(x0 + rng.uniform(-0.22, 0.22, len(g)), g.rho_within_class, s=9, c=col, lw=0.3,
                       edgecolors="white", zorder=3)
            ticks.append(x0); labs.append(sub_); x0 += 1
        ax.axvspan(start - 0.5, x0 - 0.5, color=CLS[cls], alpha=0.07, lw=0, zorder=0)
        ax.text((start + x0 - 1) / 2, -0.29, cls.capitalize(), transform=mtr.blended_transform_factory(ax.transData, ax.transAxes),
                ha="center", va="top", fontsize=fs.FS, fontweight="bold", color=INK)
        x0 += 0.6
    ax.axhline(0, color=INK, lw=0.6)
    ax.set_xticks(ticks); ax.set_xticklabels(labs, rotation=50, ha="right", rotation_mode="anchor")
    ax.set_xlim(-0.7, x0 - 0.9); ax.set_ylabel("ρ with pseudo-progression")
    ax.legend(handles=[Line2D([], [], marker="o", ls="", color=c, ms=4, label=l) for c, l in
                       ((DEPLETED, "Depleted, FDR < 0.05"), (RETAINED, "Retained, FDR < 0.05"), (NS, "Not significant"))],
              loc="lower left", ncol=3, bbox_to_anchor=(-0.01, 1.0), columnspacing=0.8)
    ax.set_ylim(-0.65, 0.62)
    fs.save(fig, "Fig1"); plt.close(fig)


# ----------------------------------------------------------------------------- Fig 2
def graph(ax, cls, min_label=3):
    L = T("supertype_identity_layout.csv"); E = T("supertype_identity_edges.csv")
    L = L[L["class"] == cls].set_index("supertype"); E = E[E["class"] == cls]
    X, Y = L.mds_x, L.mds_y
    for a_, b_ in zip(E.a, E.b):
        ax.plot([X[a_], X[b_]], [Y[a_], Y[b_]], color="#D4D4D4", lw=0.5, zorder=1)
    size = 10 + 70 * np.sqrt(L.n_rna / L.n_rna.max())
    sc = ax.scatter(X, Y, s=size, c=L.rho, cmap=RHO_CMAP, vmin=-0.55, vmax=0.55,
                    edgecolors=np.where(L.significant, INK, "white"), linewidths=np.where(L.significant, 0.8, 0.4), zorder=3)
    for sub_, g in L.groupby("subclass"):
        if len(g) >= min_label:
            ax.text(g.mds_x.median(), g.mds_y.median(), sub_, fontsize=fs.FS, ha="center", va="center",
                    color=INK, bbox=dict(boxstyle="round,pad=0.12", fc="white", ec="none", alpha=0.85), zorder=5)
    ax.set_xticks([]); ax.set_yticks([]); ax.spines[:].set_visible(False)
    ax.set_aspect("equal", "datalim"); ax.margins(0.08)
    return sc


def figure2():
    V = T("vulnerability_coherence.csv"); N = T("vulnerability_coherence_nulls.csv")
    fig = plt.figure(figsize=(WIDTH, 150 * MM))
    gs = fig.add_gridspec(2, 3, height_ratios=[1.15, 1], width_ratios=[1.25, 1, 1.05], hspace=0.32, wspace=0.5,
                          left=0.095, right=0.985, top=0.95, bottom=0.08)
    ax = fig.add_subplot(gs[0, 0:2]); panel(ax, "A"); sc = graph(ax, "inhibitory")
    title(ax, "Inhibitory supertypes: 5-nearest-neighbour graph in the snRNA latent")
    cax = ax.inset_axes([0.0, 0.02, 0.22, 0.035])
    cb = fig.colorbar(sc, cax=cax, orientation="horizontal", ticks=[-0.5, 0, 0.5]); cb.outline.set_visible(False)
    cb.ax.set_xticklabels(["−0.5", "0", "0.5"]); cb.set_label("ρ with pseudo-progression", fontsize=fs.FS, labelpad=1)
    ax.legend(handles=[Line2D([], [], marker="o", ls="", mfc="#BBBBBB", mec=INK, mew=0.7, ms=5, label="FDR < 0.05")],
              loc="lower right")
    ax = fig.add_subplot(gs[0, 2]); panel(ax, "B"); graph(ax, "excitatory", min_label=4)
    title(ax, "Excitatory supertypes")

    ax = fig.add_subplot(gs[1, 0]); panel(ax, "C")
    ytick = []
    for k, cls in enumerate(["inhibitory", "excitatory"]):
        y0 = 1 - k; ytick.append(y0)
        for nul, col, off in (("class", NULL_FILL, 0.0), ("subclass", "#8C8C8C", 0.0)):
            v = N[(N["class"] == cls) & (N.null == nul)].morans_I.to_numpy()
            g = np.linspace(-0.35, 0.65, 300); d = stats.gaussian_kde(v)(g); d = d / d.max() * 0.42
            ax.fill_between(g, y0, y0 + d, color=col, alpha=0.65 if nul == "class" else 0.55, lw=0)
        obs = V[(V["class"] == cls) & (V.vulnerability_source == "MTG snATAC axis")].iloc[0]
        ax.plot([obs.morans_I] * 2, [y0, y0 + 0.5], color=CLS[cls], lw=1.6)
        ptxt = r"$\it{P}$ ≤ 1 × 10$^{−4}$" if obs.P_subclass <= 1.5e-4 else pfmt(obs.P_subclass)
        ax.text(obs.morans_I + 0.03, y0 + 0.5, f"I = {obs.morans_I:.2f}\n{ptxt}", fontsize=fs.FS, va="top", color=INK)
    ax.set_yticks([y + 0.2 for y in ytick]); ax.set_yticklabels(["Inhibitory", "Excitatory"])
    ax.set_xlabel("Moran's I (MTG snATAC axis)"); ax.set_ylim(-0.05, 1.95); ax.set_xlim(-0.35, 0.95)
    ax.legend(handles=[Patch(color=NULL_FILL, label="ρ shuffled within class"),
                       Patch(color="#8C8C8C", alpha=0.55, label="ρ shuffled within subclass")],
              loc="upper left", bbox_to_anchor=(0, 1.02))

    for j, cls in enumerate(["inhibitory", "excitatory"]):
        ax = fig.add_subplot(gs[1, 1 + j]); panel(ax, "D" if j == 0 else "E")
        d = V[V["class"] == cls].copy()
        d["region"] = d.vulnerability_source.str.replace(" snRNA", "").str.replace("MTG snATAC axis", "MTG (ATAC)")
        d = d.sort_values("morans_I"); y = np.arange(len(d))
        ax.hlines(y, d.null_subclass_mean, d.morans_I, color=GRID, lw=1.0, zorder=1)
        ax.scatter(d.null_subclass_mean, y, s=16, marker="|", color=INK2, zorder=2)
        sig = d.P_subclass < 0.05
        ax.scatter(d.morans_I[sig], y[sig], s=22, color=CLS[cls], zorder=3)
        ax.scatter(d.morans_I[~sig], y[~sig], s=22, facecolors="white", edgecolors=CLS[cls], lw=0.9, zorder=3)
        ax.set_yticks(y); ax.set_yticklabels(d.region)
        for t in ax.get_yticklabels():
            if t.get_text() == "MTG (ATAC)":
                t.set_fontweight("bold")
        ax.axvline(0, color=INK, lw=0.5)
        ax.set_xlabel("Moran's I"); ax.set_xlim(-0.2, 0.7)
        title(ax, f"{cls.capitalize()}, by region")
        if j == 1:
            ax.legend(handles=[Line2D([], [], marker="o", ls="", color=INK2, ms=4, label="P < 0.05,\nsubclass null"),
                               Line2D([], [], marker="o", ls="", mfc="white", mec=INK2, ms=4, label="n.s."),
                               Line2D([], [], marker="|", ls="", color=INK2, ms=6, label="Null mean")],
                      loc="lower right", bbox_to_anchor=(1.02, 0.0))
    fs.save(fig, "Fig2"); plt.close(fig)


# ----------------------------------------------------------------------------- Fig 3
def figure3():
    C = T("identity_coherence_partitions.csv"); P = T("identity_structure_partitions.csv.gz")
    K = T("calibration_identity_null.csv")
    fig = plt.figure(figsize=(WIDTH, 150 * MM))
    gs = fig.add_gridspec(2, 3, hspace=0.5, wspace=0.5, left=0.08, right=0.98, top=0.94, bottom=0.09)

    ax = fig.add_subplot(gs[0, 0]); panel(ax, "A")
    for k, cls in enumerate(["excitatory", "inhibitory"]):
        c = C[C["class"] == cls]; r = c[~c.observed].coherence_d; o = c[c.observed].coherence_d.iloc[0]
        y0 = 1 - k; g = np.linspace(0.5, 3.3, 300); d = stats.gaussian_kde(r)(g); d = d / d.max() * 0.7
        ax.fill_between(g, y0, y0 + d, color=NULL_FILL, lw=0); ax.plot(g, y0 + d, color=NULL_LINE, lw=0.8)
        ax.plot([o, o], [y0, y0 + 0.8], color=CLS[cls], lw=1.6)
        z = (o - r.mean()) / r.std()
        ax.text(o + 0.06, y0 + 0.4, f"+{z:.1f} s.d.", ha="left", va="center", fontsize=fs.FS, color=INK)
    ax.set_yticks([1.3, 0.3]); ax.set_yticklabels(["Excitatory", "Inhibitory"]); ax.set_xlim(0.4, 3.9)
    ax.set_xlabel("Identity coherence d (snRNA)"); ax.set_ylim(-0.05, 2.25)
    ax.legend(handles=[Patch(color=NULL_FILL, label="200 random partitions"),
                       Line2D([], [], color=INK2, lw=1.6, label="Observed partition")], loc="upper left",
              bbox_to_anchor=(0, 1.04))
    title(ax, "Vulnerable sets are coherent")

    ax = fig.add_subplot(gs[0, 1:]); panel(ax, "B")
    s = P[P.test == "within Sst"]; o = s[s.observed].iloc[0]
    ax.scatter(s.auroc_rna, s.auroc_motif, s=2, color="#BDBDBD", lw=0, rasterized=True)
    q = np.quantile(s.auroc_rna, np.linspace(0.02, 0.995, 25)); mids, med = [], []
    for a_, b_ in zip(q[:-1], q[1:]):
        m = (s.auroc_rna >= a_) & (s.auroc_rna < b_); mids.append(s.auroc_rna[m].median()); med.append(s.auroc_motif[m].median())
    ax.plot(mids, med, color=INK, lw=1.0, label="Median of partitions")
    ax.scatter([o.auroc_rna], [o.auroc_motif], s=60, marker="D", color=INH, edgecolors="white", lw=0.6, zorder=4,
               label="Observed (vulnerable vs resistant)")
    rho_ = stats.spearmanr(s.auroc_rna, s.auroc_motif)[0]
    note(ax, 0.02, 0.97, f"All 8,008 partitions of the 16 Sst supertypes\nSpearman ρ = {rho_:.2f}", color=INK)
    ax.set_xlabel("snRNA classifier AUROC (identity)"); ax.set_ylabel("Chromatin (motif) AUROC")
    ax.legend(loc="lower right"); title(ax, "Chromatin separability tracks transcriptomic separability (Sst)")

    shapes = {"within Sst": "o", "within Vip": "s", "within Pvalb": "^"}
    ax = fig.add_subplot(gs[1, 0]); panel(ax, "C")
    k = K[K.scenario == "null (identity only)"]
    for t_, mk in shapes.items():
        g = k[k.test == t_].sort_values("lambda")
        ax.plot(g["lambda"], g.reject_permutation, color=PERM, ls=(0, (3, 2)), marker=mk, ms=3.5, lw=1)
        ax.plot(g["lambda"], g.reject_knn, color="#7FB3D5", marker=mk, ms=3.5, lw=1)
        ax.plot(g["lambda"], g.reject_local_linear, color=MATCHED, marker=mk, ms=3.5, lw=1)
    ax.axhline(0.05, color=DEPLETED, lw=0.7, ls=(0, (1, 1.5)))
    ax.set_xlabel("Identity weight λ of synthetic labels"); ax.set_ylabel("Rejection rate at α = 0.05")
    ax.set_ylim(-0.02, 1.02)
    ax.legend(handles=[Line2D([], [], color=PERM, ls=(0, (3, 2)), label="Permutation"),
                       Line2D([], [], color="#7FB3D5", label="Nearest neighbour"),
                       Line2D([], [], color=MATCHED, label="Matched, local")], loc="center right",
              bbox_to_anchor=(1.0, 0.42))
    title(ax, "Type I error")

    ax = fig.add_subplot(gs[1, 1]); panel(ax, "D")
    k = K[K.scenario == "null (identity only)"]
    for t_, mk in shapes.items():
        g = k[k.test == t_].sort_values("lambda")
        ax.plot(100 * g.mean_rna_auroc_percentile, g.reject_local_linear, color=MATCHED, marker=mk, ms=3.5, lw=1,
                label=t_.replace("within ", ""))
        o = K[(K.test == t_) & (K.scenario == "observed vulnerability partition")].iloc[0]
        ax.axvline(100 * o.mean_rna_auroc_percentile, color=GRID, lw=0.6)
    ax.axhline(0.05, color=DEPLETED, lw=0.7, ls=(0, (1, 1.5)))
    ax.set_xlabel("Coherence percentile of synthetic labels"); ax.set_ylabel("Rejection rate (identity-matched)")
    ax.set_ylim(-0.005, 0.12); ax.legend(loc="upper left")
    title(ax, "Type I error at high coherence")

    ax = fig.add_subplot(gs[1, 2]); panel(ax, "E")
    k = K[K.scenario == "signal at high coherence"]
    for t_, mk in shapes.items():
        g = k[k.test == t_].sort_values("mean_motif_excess_auroc")
        ax.plot(g.mean_motif_excess_auroc, g.reject_local_linear, color=MATCHED, marker=mk, ms=3.5, lw=1,
                label=t_.replace("within ", ""))
        o = K[(K.test == t_) & (K.scenario == "observed vulnerability partition")].iloc[0]
        ax.plot([o.mean_motif_excess_auroc], [-0.06], marker=mk, color=INH, ms=5, clip_on=False)
    ax.axhline(0.8, color=GRID, lw=0.6, ls=(0, (2, 2)))
    ax.set_xlabel("Chromatin AUROC beyond identity"); ax.set_ylabel("Power (identity-matched)")
    ax.set_ylim(-0.08, 1.02); ax.legend(loc="lower right")
    note(ax, 0.03, 0.72, "Green: observed\npartitions", color=INK2)
    title(ax, "Power at high coherence")
    fs.save(fig, "Fig3"); plt.close(fig)


# ----------------------------------------------------------------------------- Fig 4
def figure4():
    M = T("identity_matched_null_partitions.csv"); C = T("identity_coherence_partitions.csv")
    S = T("identity_matched_null.csv"); K = T("calibration_identity_null.csv")
    fig = plt.figure(figsize=(WIDTH, 78 * MM))
    gs = fig.add_gridspec(1, 3, width_ratios=[1, 1, 1.15], wspace=0.42, left=0.07, right=0.985, top=0.88, bottom=0.17)
    for j, cls in enumerate(["excitatory", "inhibitory"]):
        ax = fig.add_subplot(gs[0, j]); panel(ax, "A" if j == 0 else "B")
        rnd = C[(C["class"] == cls) & ~C.observed].auroc_motif
        mat = M[(M["class"] == cls) & ~M.observed].auroc_motif
        obs = M[(M["class"] == cls) & M.observed].auroc_motif.iloc[0]
        g = np.linspace(min(rnd.min(), mat.min()) - 0.01, max(mat.max(), obs) + 0.01, 300)
        h1 = kde(ax, rnd, NULL_LINE, fill=NULL_FILL, alpha=1, grid=g, label="Random")
        h2 = kde(ax, mat, MATCHED, fill="#9EC9E2", alpha=0.0, grid=g, lw=1.3, label="Coherence-matched")
        ax.axvline(obs, color=CLS[cls], lw=1.6, label="Observed")
        s = S[S["class"] == cls].iloc[0]
        p_rand = (np.sum(rnd >= obs - 1e-12) + 1) / (len(rnd) + 1)
        note(ax, 0.02, 0.97, f"vs random: {pfmt(p_rand)}\nvs matched: {pfmt(s.P_motif_among_matched)}", color=INK)
        ax.set_xlabel("Chromatin (motif) AUROC"); ax.set_yticks([]); ax.spines["left"].set_visible(False)
        ax.set_ylim(0, max(h1, h2) * 1.75)
        title(ax, f"{cls.capitalize()}, all supertypes")
        if j == 0:
            ax.legend(loc="upper left", bbox_to_anchor=(0.0, 0.8))

    ax = fig.add_subplot(gs[0, 2]); panel(ax, "C")
    rows = []
    for cls in ["excitatory", "inhibitory"]:
        rnd = C[(C["class"] == cls) & ~C.observed].auroc_motif; obs = C[(C["class"] == cls) & C.observed].auroc_motif.iloc[0]
        rows.append((f"{cls.capitalize()[:3]}., all", (np.sum(rnd >= obs - 1e-12) + 1) / (len(rnd) + 1),
                     S[S["class"] == cls].P_motif_among_matched.iloc[0]))
    for t_ in ["within Sst", "within Vip", "within Pvalb"]:
        o = K[(K.test == t_) & (K.scenario == "observed vulnerability partition")].iloc[0]
        rows.append((t_.replace("within ", "Within "), o.P_permutation_observed, o.P_local_linear_observed))
    y = np.arange(len(rows))[::-1]
    for yy, (lab, p1, p2) in zip(y, rows):
        ax.plot([-np.log10(p1), -np.log10(p2)], [yy, yy], color=GRID, lw=1.2, zorder=1)
        ax.scatter(-np.log10(p1), yy, s=26, color=PERM, zorder=2)
        ax.scatter(-np.log10(p2), yy, s=26, color=MATCHED, zorder=3)
    ax.axvline(-np.log10(0.05), color=DEPLETED, lw=0.7, ls=(0, (1, 1.5)))
    ax.set_yticks(y); ax.set_yticklabels([r[0] for r in rows])
    ax.set_xlabel("−log$_{10}$ P"); ax.set_xlim(-0.1, 3.4)
    ax.legend(handles=[Line2D([], [], marker="o", ls="", color=PERM, ms=5, label="Label permutation"),
                       Line2D([], [], marker="o", ls="", color=MATCHED, ms=5, label="Identity-matched")],
              loc="lower right")
    title(ax, "Same data, two nulls")
    fs.save(fig, "Fig4"); plt.close(fig)


# ----------------------------------------------------------------------------- Fig 5
def figure5():
    Q = T("donor_atac_quality.csv"); R = T("margin_specificity_partitions.csv"); pe = T("phenotype_anchoring_exc.csv")
    fig = plt.figure(figsize=(WIDTH, 68 * MM))
    gs = fig.add_gridspec(1, 4, width_ratios=[1, 1, 1.05, 1.05], wspace=0.5, left=0.075, right=0.92, top=0.86, bottom=0.25)
    ax = fig.add_subplot(gs[0, 0]); panel(ax, "A")
    x, y = pe["Continuous Pseudo-progression Score"], pe.margin; ok = x.notna() & y.notna()
    ax.scatter(x[ok], y[ok], s=9, color=EXC, lw=0.3, edgecolors="white")
    z = np.polyfit(x[ok], y[ok], 1); xx = np.linspace(x[ok].min(), x[ok].max(), 20); ax.plot(xx, np.polyval(z, xx), color=INK, lw=0.9)
    r_, p_ = stats.spearmanr(x[ok], y[ok])
    ax.set_ylim(top=y[ok].max() + 0.22 * (y[ok].max() - y[ok].min()))
    fs.free_note(ax, minus(f"ρ = {r_:.2f}\n") + pfmt(p_), color=INK)
    ax.set_xlabel("Pseudo-progression"); ax.set_ylabel("Donor margin (excitatory)")
    title(ax, "As reported")
    ax = fig.add_subplot(gs[0, 1]); panel(ax, "B")
    ok = Q.cps.notna()
    ax.scatter(Q.cps[ok], Q.tss[ok], s=9, color=INK2, lw=0.3, edgecolors="white")
    z = np.polyfit(Q.cps[ok], Q.tss[ok], 1); xx = np.linspace(Q.cps[ok].min(), Q.cps[ok].max(), 20); ax.plot(xx, np.polyval(z, xx), color=INK, lw=0.9)
    r_, p_ = stats.spearmanr(Q.cps[ok], Q.tss[ok])
    ax.set_ylim(top=Q.tss[ok].max() + 0.22 * (Q.tss[ok].max() - Q.tss[ok].min()))
    fs.free_note(ax, minus(f"ρ = {r_:.2f}\n") + pfmt(p_), color=INK)
    ax.set_xlabel("Pseudo-progression"); ax.set_ylabel("snATAC TSS enrichment")
    title(ax, "Data quality falls")
    for j, cls in enumerate(["excitatory", "inhibitory"]):
        ax = fig.add_subplot(gs[0, 2 + j]); panel(ax, "C" if j == 0 else "D")
        d = R[R["class"] == cls]; rr = d[~d.observed]; o = d[d.observed].iloc[0]
        for k, (col, lab) in enumerate((("rho_margin_cps", "Unadjusted"), ("rho_margin_cps_qc_adjusted", "Quality-adjusted"))):
            y0 = 1 - k; v = rr[col].to_numpy(); g = np.linspace(-0.6, 0.45, 300)
            dd = stats.gaussian_kde(v)(g); dd = dd / dd.max() * 0.7
            ax.fill_between(g, y0, y0 + dd, color=NULL_FILL, lw=0); ax.plot(g, y0 + dd, color=NULL_LINE, lw=0.8)
            ax.plot([o[col]] * 2, [y0, y0 + 0.8], color=CLS[cls], lw=1.6)
            frac = (np.sum(v <= o[col]) + 1) / (len(v) + 1)
            ax.text(0.45, y0 + 0.97, pfmt(frac), ha="right", va="top", fontsize=fs.FS, color=INK)
        ax.axvline(0, color=INK, lw=0.5)
        ax.set_yticks([1.3, 0.3]); ax.set_yticklabels(["Unadj.", "QC-adj."]); ax.set_ylim(-0.05, 2.05)
        ax.set_xlabel("ρ, margin vs progression\n(95 random partitions)")
        title(ax, cls.capitalize())
    fs.save(fig, "Fig5"); plt.close(fig)


# ----------------------------------------------------------------------------- Fig 6
def figure6():
    D = T("transfer_conditional.csv"); G = T("gse_transfer_replication.csv")
    fig = plt.figure(figsize=(WIDTH, 92 * MM))
    gs = fig.add_gridspec(1, 3, width_ratios=[1.1, 1.0, 1.05], wspace=0.45, left=0.105, right=0.975, top=0.87, bottom=0.3)
    tests = ["Pvalb", "Sst", "Vip"]
    for j, feat in enumerate(["rna", "motif"]):
        ax = fig.add_subplot(gs[0, j]); panel(ax, "AB"[j])
        d = D[(D.features == feat) & D.test.isin(tests)]
        trains = [t for t in ["Lamp5", "Pax6", "Pvalb", "Sst", "Sst Chodl", "Vip"] if t in set(d.train)]
        M = np.full((len(trains), len(tests)), np.nan); Pm = np.full_like(M, np.nan)
        for _, r in d.iterrows():
            M[trains.index(r.train), tests.index(r.test)] = r.auroc_obs; Pm[trains.index(r.train), tests.index(r.test)] = r.P_local_ls
        im = ax.imshow(M, cmap=AUC_CMAP, vmin=0, vmax=1, aspect="auto")
        for i in range(len(trains)):
            for k in range(len(tests)):
                if np.isfinite(M[i, k]):
                    star = "*" if Pm[i, k] < 0.05 else ""
                    ax.text(k, i, f"{M[i, k]:.2f}{star}", ha="center", va="center", fontsize=fs.FS,
                            color="white" if abs(M[i, k] - 0.5) > 0.3 else INK)
        ax.set_xticks(range(len(tests))); ax.set_xticklabels(tests); ax.set_yticks(range(len(trains))); ax.set_yticklabels(trains)
        ax.set_xlabel("Tested on"); ax.set_ylabel("Trained on")
        ax.tick_params(length=0); ax.spines[:].set_visible(False)
        title(ax, "snRNA latent" if feat == "rna" else "Chromatin (motif)")
        if j == 1:
            cax = ax.inset_axes([0.0, -0.36, 1.0, 0.05]); cb = fig.colorbar(im, cax=cax, orientation="horizontal", ticks=[0, 0.5, 1])
            cb.outline.set_visible(False); cb.set_label("Within-donor transfer AUROC (* calibrated P < 0.05)", fontsize=fs.FS)
    ax = fig.add_subplot(gs[0, 2]); panel(ax, "C")
    labs, yy, y = [], [], 0
    for a_, b_ in (("Sst", "Vip"), ("Vip", "Sst")):
        r = D[(D.features == "motif") & (D.train == a_) & (D.test == b_)].iloc[0]
        g = G[(G.train == a_) & (G.test == b_) & (G.threshold == 0.5)].iloc[0]
        ax.text(0.452, y + 0.62, f"Chromatin, {a_} → {b_}", fontsize=fs.FS, fontweight="bold", color=INK, va="center",
                bbox=dict(boxstyle="square,pad=0.1", fc="white", ec="none"), zorder=4)
        for lab, auc, pm, col in (("MTG", r.auroc_obs, r.P_local_ls, INH), ("GSE214979", g.auroc_obs, g.P_local_ls, "#7FC9B3")):
            ax.plot([0.5, auc], [y, y], color=col, lw=1.6); ax.scatter(auc, y, s=28, color=col, zorder=3)
            ax.text(0.715, y, pfmt(pm), va="center", ha="right", fontsize=fs.FS, color=INK)
            labs.append(lab); yy.append(y); y -= 1
        ax.plot([0.5, 0.5], [y + 0.55, y + 2.45], color=INK, lw=0.5)    # reference line stops below the heading
        y -= 0.9
    ax.set_yticks(yy); ax.set_yticklabels(labs); ax.set_xlim(0.45, 0.72); ax.set_ylim(y + 0.5, 1.0)
    ax.set_xlabel("Within-donor transfer AUROC")
    title(ax, "Discovery and replication")
    fs.save(fig, "Fig6"); plt.close(fig)


if __name__ == "__main__":
    want = sys.argv[1:] or ["1", "2", "3", "4", "5", "6"]
    for w in want:
        {"1": figure1, "2": figure2, "3": figure3, "4": figure4, "5": figure5, "6": figure6}[w]()
