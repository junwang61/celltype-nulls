"""
figures_supp.py — supplementary figures added in revision 1 (Additional
file 1, Figs S3-S7). Same style and overlap checks as figures.py; every
panel is read from a saved result table.

  S3  robustness of the vulnerability map to how it is estimated
  S4  soma size and technical quality
  S5  donor age
  S6  representation of relatedness and scVI hyperparameters
  S7  PsychAD subtypes (moved from the main text)

Usage: python src/figures_supp.py [3 4 5 6 7]
"""
import os, sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from scipy import stats

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import figstyle as fs
from figstyle import (DEPLETED, EXC, INH, INK, INK2, GRID, MM, title, pfmt, minus, free_note, free_legend)
import figures as fr

T = fr.T; W = fr.W; CLS = fr.CLS; CLASS_LAB = fr.CLASS_LAB; LOC = fr.LOC; ALPHA_LINE = fr.ALPHA_LINE; panel = fr.panel
SAVE = lambda fig, name: fs.save(fig, name, outdir=fr.OUT, max_w=170.5, max_h=225.5)
VAR_LAB = {"primary": "Within-class share", "neuronal": "Share of neurons", "all_cell": "Share of nuclei", "clr": "Centred log-ratio",
           "alr_stable": "Log-ratio, stable ref.", "age_adjusted": "Covariate-adjusted", "high_abundance": "Abundant supertypes"}


def figureS3():
    R = T("vulnerability_robustness.csv"); V = {t: T(f"vulnerability_variants_{t}.csv") for t in ("exc", "inh")}
    B = pd.concat([T("vulnerability_bootstrap_exc.csv"), T("vulnerability_bootstrap_inh.csv")])
    fig = plt.figure(figsize=(W, 150 * MM))
    gs = fig.add_gridspec(2, 3, hspace=0.62, wspace=0.62, left=0.09, right=0.98, top=0.95, bottom=0.16)
    g2 = gs[1, :].subgridspec(1, 2, width_ratios=[1.75, 1], wspace=0.75)
    for j, (var, lab) in enumerate((("clr", "Centred log-ratio"), ("age_adjusted", "Age/sex/PMI"))):
        ax = fig.add_subplot(gs[0, j]); panel(ax, "ab"[j])
        for tag in ("exc", "inh"):
            v = V[tag]; ax.scatter(v.primary, v[var], s=9, color=CLS[tag], lw=0.3, edgecolors="white",
                                   label=f"{CLASS_LAB[tag]}: ρ = {stats.spearmanr(v.primary, v[var])[0]:.2f}")
        lim = [-0.65, 0.6]; ax.plot(lim, lim, color=INK, lw=0.6, ls=(0, (2, 2)))
        ax.set_xlabel("Vulnerability, primary"); ax.set_ylabel({"clr": "Vulnerability, CLR", "age_adjusted": "Vulnerability, adjusted"}[var])
        free_legend(ax, order=LOC("upper left"), fontsize=fs.FS - 0.5, handletextpad=0.2); title(ax, lab)
    ax = fig.add_subplot(gs[0, 2]); panel(ax, "c")
    for tag in ("exc", "inh"):
        v = V[tag]; ax.errorbar(np.log10(v.n_nuclei), v.primary, yerr=1.96 * v.boot_se, fmt="o", ms=2.5, color=CLS[tag], elinewidth=0.5, alpha=0.8,
                                label=CLASS_LAB[tag])
    ax.axhline(0, color=GRID, lw=0.6); ax.set_xlabel("log$_{10}$ nuclei (snATAC)"); ax.set_ylabel("Vulnerability ± 95% bootstrap")
    free_legend(ax, order=LOC("lower right"), fontsize=fs.FS - 0.5); title(ax, "Estimation uncertainty")
    ax = fig.add_subplot(g2[0]); panel(ax, "d")
    vars_ = ["primary", "neuronal", "all_cell", "clr", "alr_stable", "age_adjusted", "high_abundance"]
    for k, tag in enumerate(("exc", "inh")):
        d = R[(R["class"] == tag) & R.variant.isin(vars_)].set_index("variant").loc[vars_]
        xs = np.arange(len(vars_)) + (k - 0.5) * 0.3
        ax.scatter(xs, d.morans_I, s=24, color=CLS[tag], zorder=3, label=CLASS_LAB[tag])
        bi = B[(B["class"] == tag) & (B.kind == "bootstrap")].morans_I; dp = B[(B["class"] == tag) & (B.kind == "donor_permutation")].morans_I
        ax.fill_between([-0.6, len(vars_) - 0.4], dp.quantile(0.025), dp.quantile(0.975), color=CLS[tag], alpha=0.08, lw=0)
        ax.plot([-0.6, len(vars_) - 0.4], [dp.mean()] * 2, color=CLS[tag], lw=0.8, ls=(0, (3, 2)))
        ax.plot([xs[0]] * 2, [bi.quantile(0.025), bi.quantile(0.975)], color=CLS[tag], lw=1.4)
    SHORT = {"primary": "Class", "neuronal": "Neurons", "all_cell": "Nuclei", "clr": "CLR", "alr_stable": "ALR", "age_adjusted": "Adjusted", "high_abundance": "Abundant"}
    ax.set_xticks(range(len(vars_))); ax.set_xticklabels([SHORT[v] for v in vars_], rotation=30, ha="right", rotation_mode="anchor")
    ax.set_xlim(-0.6, len(vars_) - 0.4); ax.set_ylabel("Moran's I of vulnerability")
    free_legend(ax, handles=[Line2D([], [], marker="o", ls="", color=EXC, ms=4, label="Excitatory"), Line2D([], [], marker="o", ls="", color=INH, ms=4, label="Inhibitory"),
                             Line2D([], [], color=INK2, lw=1.4, label="Bootstrap 95% (primary)"), Line2D([], [], color=INK2, lw=0.8, ls=(0, (3, 2)), label="Donor-permutation null (band: 95%)")],
                order=LOC("upper right"), ncol=2, fontsize=fs.FS - 0.5)
    title(ax, "Autocorrelation under each estimator")
    ax = fig.add_subplot(g2[1]); panel(ax, "e")
    for k, (tag, lab) in enumerate((("exc", "Exc. ~ soma"), ("inh", "Inh. ~ depth"))):
        d = R[(R["class"] == tag) & R.variant.isin(vars_)].set_index("variant").loc[vars_]
        y = np.arange(len(vars_))[::-1] + (k - 0.5) * 0.3
        ax.scatter(-np.log10(d.assoc_P_variogram), y, s=18, color=CLS[tag], label=f"{lab}, variogram", zorder=3)
        ax.scatter(-np.log10(d.assoc_P_gls_kernel), y, s=18, marker="D", facecolors="white", edgecolors=CLS[tag], lw=0.8, label=f"{lab}, kernel GLS", zorder=3)
    ax.axvline(-np.log10(0.05), **ALPHA_LINE); ax.axvline(-np.log10(0.01), color=DEPLETED, lw=0.7, ls=(0, (4, 2)))
    ax.set_yticks(range(len(vars_))[::-1]); ax.set_yticklabels([SHORT[v] for v in vars_])
    ax.set_xlabel("−log$_{10}$ P"); ax.set_ylim(-0.7, len(vars_) - 0.3)
    ax.legend(loc="upper center", bbox_to_anchor=(0.1, -0.3), ncol=2, fontsize=fs.FS - 1, frameon=False, handletextpad=0.2, columnspacing=0.6)
    title(ax, "Associations")
    SAVE(fig, "FigS3")


def figureS4():
    """Soma size and technical quality."""
    Q = T("soma_quality_slopes.csv"); S = T("soma_technical.csv")
    fig = plt.figure(figsize=(W, 150 * MM))
    gs = fig.add_gridspec(2, 3, hspace=0.7, wspace=0.6, left=0.09, right=0.98, top=0.95, bottom=0.1)
    q = Q[Q["class"] == "exc"]; st = S[S["class"] == "exc"].set_index("analysis")
    for j, (col, xl, key) in enumerate((("detection_fraction", "Mean detection fraction", "complexity (detection_fraction) ~ soma"),
                                        ("slope_log_umis", "UMI-count slope (snRNA)", "slope_log_umis ~ soma"),
                                        ("slope_log_fragments", "Fragment-count slope (snATAC)", "slope_log_fragments ~ soma"))):
        ax = fig.add_subplot(gs[0, j]); panel(ax, "abc"[j])
        ok = np.isfinite(q[col])
        ax.scatter(q.soma_volume_z[ok], q[col][ok], s=12, color=EXC, lw=0.3, edgecolors="white")
        r = st.loc[key]
        free_note(ax, minus(f"r = {r.r:.2f}\n") + f"variogram {pfmt(r.P_variogram)}", color=INK, fontsize=fs.FS - 0.5)
        ax.set_xlabel("Soma volume (z in section)"); ax.set_ylabel(xl)
        title(ax, ["Complexity", "RNA content", "Chromatin depth"][j])
    ax = fig.add_subplot(gs[1, 0:2]); panel(ax, "d")
    mets = [("slope_log_fragments", "Fragments\n(snATAC)"), ("slope_log_umis", "UMIs"), ("slope_log_genes", "Genes"),
            ("slope_Fraction mitochondrial UMIs", "Mitochondrial\nfraction"), ("slope_Doublet score", "Doublet\nscore")]
    rng = np.random.default_rng(0)
    for i, (c, l) in enumerate(mets):
        for k, tag in enumerate(("exc", "inh")):
            v = Q[Q["class"] == tag][c].dropna().to_numpy()
            ax.scatter(i + (k - 0.5) * 0.3 + rng.uniform(-0.06, 0.06, len(v)), v, s=6, color=CLS[tag], alpha=0.6, lw=0)
            ax.plot([i + (k - 0.5) * 0.3 - 0.1, i + (k - 0.5) * 0.3 + 0.1], [np.median(v)] * 2, color=INK, lw=1.2)
    ax.axhline(0, color=GRID, lw=0.6); ax.set_xticks(range(len(mets))); ax.set_xticklabels([l for _, l in mets], fontsize=fs.FS - 0.5)
    ax.set_ylabel("Quality slope (ρ with pseudo-progression)")
    free_legend(ax, handles=[Patch(color=EXC, label="Excitatory"), Patch(color=INH, label="Inhibitory")], order=LOC("upper right"), fontsize=fs.FS - 0.5)
    title(ax, "Per-supertype change of nuclear quality with pathology")
    ax = fig.add_subplot(gs[1, 2]); panel(ax, "e")
    conds = [("vulnerability ~ soma", "None"), ("vulnerability ~ soma | detection_fraction", "Detection"), ("vulnerability ~ soma | median_umis", "UMIs"),
             ("vulnerability ~ soma | median_genes", "Genes"), ("vulnerability ~ soma | slope_log_fragments", "Fragment slope"),
             ("vulnerability ~ soma | slope_log_umis", "UMI slope"), ("vulnerability ~ soma | slope_log_genes", "Gene slope"),
             ("vulnerability ~ soma | slope_Doublet score", "Doublet slope")]
    y = np.arange(len(conds))[::-1]
    for yy, (k, l) in zip(y, conds):
        r = st.loc[k]; ax.barh(yy, r.r, color=EXC, alpha=0.8 if r.P_variogram < 0.01 else 0.4, height=0.6)
    ax.axvline(0, color=INK, lw=0.5); ax.set_yticks(y); ax.set_yticklabels([l for _, l in conds], fontsize=fs.FS - 1)
    ax.set_xlim(-0.9, 0.05); ax.set_xlabel("Partial r"); title(ax, "Conditioned")
    SAVE(fig, "FigS4")


def figureS5():
    """Donor age."""
    import celltype_nulls as cn
    A = T("age_effects.csv").set_index("analysis"); P = T("age_soma_per_supertype.csv").set_index("supertype")
    M = T("merfish_supertype_summary.csv").set_index("supertype"); V = T("vulnerability_robustness.csv")
    fig = plt.figure(figsize=(W, 120 * MM))
    gs = fig.add_gridspec(2, 3, hspace=0.75, wspace=0.6, left=0.09, right=0.98, top=0.94, bottom=0.12)
    meta = T("supertype_meta_mtg.csv").set_index("supertype")
    ax = fig.add_subplot(gs[0, 0]); panel(ax, "a")
    rng = np.random.default_rng(0)
    for k, (tag, cls) in enumerate((("exc", "Neuronal: Glutamatergic"), ("inh", "Neuronal: GABAergic"))):
        v = P[P.index.map(meta["class"]) == cls].rho_age.dropna()
        ax.scatter(k + rng.uniform(-0.15, 0.15, len(v)), v, s=10, color=CLS[tag], alpha=0.8, lw=0)
        ax.plot([k - 0.2, k + 0.2], [v.median()] * 2, color=INK, lw=1.2)
    ax.axhline(0, color=GRID, lw=0.6); ax.set_xticks([0, 1]); ax.set_xticklabels(["Excitatory", "Inhibitory"]); ax.set_xlim(-0.6, 1.6)
    ax.set_ylabel("ρ, soma volume with age"); title(ax, "Soma volume and age")
    free_note(ax, "none at FDR < 0.05", color=INK, fontsize=fs.FS - 0.5, order=("lc", "uc"))
    ax = fig.add_subplot(gs[0, 1]); panel(ax, "b")
    ex_ = [s_ for s_ in P.index if meta.loc[s_, "class"] == "Neuronal: Glutamatergic"]
    ax.scatter(M.loc[ex_, "volume_z_median"], P.loc[ex_, "volume_z_age_adjusted"], s=12, color=EXC, lw=0.3, edgecolors="white")
    lim = [M.loc[ex_, "volume_z_median"].min() - 0.05, M.loc[ex_, "volume_z_median"].max() + 0.05]; ax.plot(lim, lim, color=INK, lw=0.6, ls=(0, (2, 2)))
    ax.set_xlabel("Soma volume (primary)"); ax.set_ylabel("Soma volume, age-adjusted"); title(ax, "Age-adjusted soma")
    ax = fig.add_subplot(gs[0, 2]); panel(ax, "c")
    vx = T("vuln_axis_full_exc.csv").set_index("supertype").rho_within_class
    ax.scatter(P.loc[ex_, "volume_z_age_adjusted"], vx.reindex(ex_), s=12, color=EXC, lw=0.3, edgecolors="white")
    r = A.loc["exc: vulnerability ~ age-adjusted soma volume"]
    free_note(ax, minus(f"r = {r.r:.2f}\n") + f"variogram {pfmt(r.P_variogram)}", color=INK, fontsize=fs.FS - 0.5)
    ax.set_xlabel("Soma volume, age-adjusted"); ax.set_ylabel("Vulnerability (ρ)"); title(ax, "Excitatory")
    cent = pd.read_csv(os.path.join(fr.TAB, "supertype_scvi_centroids_mtg.csv"), index_col=0)
    ax = fig.add_subplot(gs[1, 0]); panel(ax, "d")
    rows = [("Full", "MTG snATAC"), ("younger", None), ("older", None)]
    for k, tag in enumerate(("exc", "inh")):
        full = V[(V["class"] == tag) & (V.variant == "primary")].morans_I.iloc[0]
        yo = A[A.index.str.startswith(f"{tag}: geometry from younger")].morans_I.iloc[0]
        ol = A[A.index.str.startswith(f"{tag}: geometry from older")].morans_I.iloc[0]
        ax.plot([0, 1, 2], [full, yo, ol], color=CLS[tag], marker="o", ms=4, lw=1.1, label=CLASS_LAB[tag])
    ax.set_xticks([0, 1, 2]); ax.set_xticklabels(["All donors", "Younger", "Older"]); ax.set_ylabel("Moran's I"); ax.set_ylim(0, 0.65); ax.set_xlim(-0.4, 2.4)
    free_legend(ax, order=LOC("lower right"), fontsize=fs.FS - 0.5); title(ax, "Geometry by donor age")
    ax = fig.add_subplot(gs[1, 1]); panel(ax, "e")
    for k, tag in enumerate(("exc", "inh")):
        yo = A[A.index.str.startswith(f"{tag}: geometry from younger")].assoc_P_variogram.iloc[0]
        ol = A[A.index.str.startswith(f"{tag}: geometry from older")].assoc_P_variogram.iloc[0]
        full = A.loc["exc: vulnerability ~ soma volume (primary)"].P_variogram if tag == "exc" else \
            T("vulnerability_determinants.csv").set_index(["class", "map"]).loc[("inh", "depth"), "P_variogram"]
        ax.plot([0, 1, 2], -np.log10([full, yo, ol]), color=CLS[tag], marker="o", ms=4, lw=1.1, label="Exc. ~ soma" if tag == "exc" else "Inh. ~ depth")
    ax.axhline(-np.log10(0.05), **ALPHA_LINE); ax.set_xticks([0, 1, 2]); ax.set_xticklabels(["All donors", "Younger", "Older"]); ax.set_xlim(-0.4, 2.4)
    ax.set_ylabel("−log$_{10}$ P (variogram)"); ax.set_ylim(0, 4.6); free_legend(ax, order=LOC("upper right"), fontsize=fs.FS - 0.5); title(ax, "Associations")
    ax = fig.add_subplot(gs[1, 2]); panel(ax, "f")
    q = P.loc[ex_].join(vx.rename("vuln"))
    ax.scatter(q.rho_age, q.vuln, s=12, color=EXC, lw=0.3, edgecolors="white")
    r = A.loc["exc: vulnerability ~ age effect on soma"]
    free_note(ax, minus(f"r = {r.r:.2f}\n") + f"variogram {pfmt(r.P_variogram)}", color=INK, fontsize=fs.FS - 0.5, order=("ul", "lr", "ur", "ll"))
    ax.set_xlabel("ρ, soma volume with age"); ax.set_ylabel("Vulnerability (ρ)"); title(ax, "Age effect on soma")
    SAVE(fig, "FigS5")


def figureS6():
    """Representation of relatedness and scVI hyperparameters."""
    R = T("representation_sensitivity.csv"); SC = T("scvi_sensitivity.csv")
    reps = ["scvi_k5", "scvi_k3", "scvi_k10", "pca", "corr"]
    lab = {"scvi_k5": "scVI, k=5", "scvi_k3": "scVI, k=3", "scvi_k10": "scVI, k=10", "pca": "PCA", "corr": "Correlation"}
    cfg = [c for c in SC.config.unique()]
    clab = {"atlas": "Atlas", "base": "Base", "latent10": "10 latent", "latent30": "30 latent", "layers1": "1 layer", "hidden256": "256 hidden",
            "hvg5000": "5,000 HVG", "nobatch": "No batch", "seed1": "Seed 1", "seed2": "Seed 2"}
    fig = plt.figure(figsize=(W, 150 * MM))
    gs = fig.add_gridspec(2, 3, hspace=0.75, wspace=0.6, left=0.09, right=0.98, top=0.95, bottom=0.14)
    xs = np.arange(len(reps))
    ax = fig.add_subplot(gs[0, 0]); panel(ax, "a")
    for k, tag in enumerate(["exc", "inh"]):
        d = R[R["class"] == tag].set_index("representation").loc[reps]
        ax.scatter(xs + (k - 0.5) * 0.25, d.morans_I, s=22, color=CLS[tag], label=CLASS_LAB[tag], zorder=3)
        ax.scatter(xs + (k - 0.5) * 0.25, d.null_subclass_mean, s=28, marker="_", color=CLS[tag], zorder=3)
    fr.rep_axis(ax, reps, lab); ax.set_ylabel("Moran's I"); ax.set_ylim(-0.03, 0.8)
    free_legend(ax, order=LOC("upper center"), ncol=2, columnspacing=0.6, fontsize=fs.FS - 0.5); title(ax, "Autocorrelation (–: null)")
    ax = fig.add_subplot(gs[0, 1]); panel(ax, "b")
    for k, tag in enumerate(["exc", "inh"]):
        d = R[R["class"] == tag].set_index("representation").loc[reps]
        ax.scatter(xs + (k - 0.5) * 0.25, -np.log10(d.assoc_P_variogram), s=22, color=CLS[tag], zorder=3,
                   label="Exc. ~ soma size" if tag == "exc" else "Inh. ~ depth")
    ax.axhline(-np.log10(0.05), **ALPHA_LINE); ax.axhline(-np.log10(0.01), color=DEPLETED, lw=0.6, ls=(0, (4, 2)))
    fr.rep_axis(ax, reps, lab); ax.set_ylabel("−log$_{10}$ P (variogram)"); ax.set_ylim(0, 5)
    free_legend(ax, order=LOC("upper center"), fontsize=fs.FS - 0.5); title(ax, "Associations")
    ax = fig.add_subplot(gs[0, 2]); panel(ax, "c")
    for tag in ("exc", "inh"):
        d = SC[(SC["class"] == tag) & (SC.config != "atlas")]
        ax.scatter(d.mantel_with_atlas, d.knn_edge_overlap_with_atlas, s=20, color=CLS[tag], label=CLASS_LAB[tag], lw=0.3, edgecolors="white")
    ax.set_xlabel("Distance correlation with atlas"); ax.set_ylabel("5-NN edges shared with atlas")
    free_legend(ax, order=LOC("lower right"), fontsize=fs.FS - 0.5); title(ax, "Retrained scVI geometries")
    xs2 = np.arange(len(cfg))
    for j, (col, ylab, ttl, ref) in enumerate((("z_label_perm", "Standardised Moran's I (z)", "Moran's I (standardised)", 1.645),
                                               ("assoc_P_variogram", "−log$_{10}$ P (variogram)", "Associations", -np.log10(0.05)),
                                               ("sim_typeI_variogram", "False-positive rate", "Calibration", 0.05))):
        ax = fig.add_subplot(gs[1, j]); panel(ax, "def"[j])
        for k, tag in enumerate(("exc", "inh")):
            d = SC[SC["class"] == tag].set_index("config").loc[cfg]
            v = -np.log10(d[col]) if col.startswith("assoc_P") else d[col]
            ax.scatter(xs2 + (k - 0.5) * 0.25, v, s=18, color=CLS[tag], zorder=3, label=CLASS_LAB[tag])
            if col == "z_label_perm":
                ax.scatter(xs2 + (k - 0.5) * 0.25, d.z_donor_perm, s=18, marker="D", facecolors="white", edgecolors=CLS[tag], lw=0.8, zorder=3)
            if col == "sim_typeI_variogram":
                ax.scatter(xs2 + (k - 0.5) * 0.25, d.sim_typeI_naive, s=18, marker="D", facecolors="white", edgecolors=CLS[tag], lw=0.8, zorder=3)
        ax.axhline(ref, **ALPHA_LINE)
        ax.set_xticks(xs2); ax.set_xticklabels([clab.get(c, c) for c in cfg], rotation=50, ha="right", rotation_mode="anchor", fontsize=fs.FS - 1)
        ax.set_ylabel(ylab, fontsize=fs.FS - 0.5); title(ax, ttl)
        if col == "z_label_perm":
            free_legend(ax, handles=[Line2D([], [], marker="o", ls="", color=INK2, ms=4, label="vs label permutation"),
                                     Line2D([], [], marker="D", ls="", mfc="white", mec=INK2, ms=4, label="vs donor permutation")],
                        order=LOC("upper right"), fontsize=fs.FS - 1)
        if col == "sim_typeI_variogram":
            free_legend(ax, handles=[Line2D([], [], marker="o", ls="", color=INK2, ms=4, label="Variogram"),
                                     Line2D([], [], marker="D", ls="", mfc="white", mec=INK2, ms=4, label="Naive")],
                        order=LOC("center right"), fontsize=fs.FS - 1)
    SAVE(fig, "FigS6")


def figureS7():
    """PsychAD subtypes (panels moved from the main text)."""
    from sklearn.manifold import MDS
    import celltype_nulls as cn
    Ps = T("psychad_second_atlas.csv").set_index("class"); Pv = T("psychad_vulnerability.csv")
    Pc = pd.read_csv(os.path.join(fr.TAB, "psychad_subtype_centroids.csv"), index_col=0)
    fig = plt.figure(figsize=(W, 72 * MM))
    gs = fig.add_gridspec(1, 3, wspace=0.5, left=0.08, right=0.98, top=0.9, bottom=0.3)
    ax = fig.add_subplot(gs[0, 0:2]); panel(ax, "a")
    Pv = Pv.sort_values(["class", "subclass", "rho_AD"]); xpos = 0; ticks, tl = [], []
    for cls in ("EN", "IN"):
        for sub, g in Pv[Pv["class"] == cls].groupby("subclass", sort=False):
            ax.scatter(np.full(len(g), xpos) + np.linspace(-0.15, 0.15, len(g)), g.rho_AD, s=14, color=CLS[cls], lw=0.3, edgecolors="white", zorder=3)
            ticks.append(xpos); tl.append(fr.psychad_name(sub)); xpos += 1
        xpos += 0.6
    ax.axhline(0, color=INK, lw=0.5); ax.set_xticks(ticks); ax.set_xticklabels(tl, rotation=55, ha="right", rotation_mode="anchor", fontsize=fs.FS - 1)
    ax.set_ylabel("ρ with AD status"); ax.set_xlim(-0.8, xpos - 0.2); title(ax, "PsychAD subtypes vs AD (none at FDR < 0.05)")
    ax = fig.add_subplot(gs[0, 2]); panel(ax, "b")
    inh = Pv[Pv["class"] == "IN"].set_index("subtype"); Dp = cn.distances(Pc.loc[inh.index].to_numpy())
    xy = MDS(n_components=2, dissimilarity="precomputed", random_state=0, n_init=8, normalized_stress="auto").fit_transform(Dp)
    Wp = cn.knn_graph(Dp, 5)
    for i_ in range(len(xy)):
        for j_ in range(i_ + 1, len(xy)):
            if Wp[i_, j_]:
                ax.plot(xy[[i_, j_], 0], xy[[i_, j_], 1], color="#DDDDDD", lw=0.45, zorder=1)
    sc = ax.scatter(xy[:, 0], xy[:, 1], s=18, c=inh.rho_AD, cmap=fr.RHO_CMAP, vmin=-0.3, vmax=0.3, lw=0.3, edgecolors="white", zorder=3)
    ax.set_xticks([]); ax.set_yticks([]); ax.spines[:].set_visible(False); ax.set_aspect("equal", "datalim"); ax.margins(0.12)
    fr.hcolorbar(fig, ax, sc, "ρ with AD", ticks=(-0.3, 0, 0.3), rect=(0.55, -0.16, 0.45, 0.05))
    free_note(ax, minus(f"I = {Ps.loc['IN', 'morans_I']:.2f}"), color=INK, order=("ul", "ur", "ll", "lr"))
    title(ax, "PsychAD inhibitory graph")
    SAVE(fig, "FigS7")


if __name__ == "__main__":
    for w in (sys.argv[1:] or ["3"]):
        globals()[f"figureS{w}"](); plt.close("all")
