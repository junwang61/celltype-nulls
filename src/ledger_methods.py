"""
ledger_methods.py — every number quoted in the manuscript, read
from the table that produced it. Extends ledger_core.py (vulnerability
axis, Moran's I, partition tests, margins, transfer) with the map-level
analyses (simulation, transcriptome-wide correlates, calibration with random
phenotypes, cell-type determinants, regions, MERFISH).

Output: results/tables/results_ledger_methods.csv
"""
import os, sys
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import ledger_core as base

TAB = base.TAB


def gls_table(T):
    """gls_simulation.csv with the surrogate-null P of the reproduced datasets (scenario A)
    taken from simulation_celltype_nulls.csv, row by row (same seeds, checked on r)."""
    S = T("gls_simulation.csv"); sim = T("simulation_celltype_nulls.csv")
    for c in ("exc", "inh"):
        a = S[(S["class"] == c) & S.kind.isin(["typeI_sim", "typeI_realx", "power"])]; r = sim[sim["class"] == c].reset_index(drop=True)
        assert len(a) == len(r) and np.allclose(a.r.to_numpy(), r.r.to_numpy())
        for m in ("naive", "stratified", "fixed_effect", "msr", "variogram"):
            S.loc[a.index, f"P_{m}"] = r[f"P_{m}"].to_numpy()
    return S


def main():
    base.rows.clear(); base.main()
    rows = base.rows; add = base.add; T = base.T
    # simulation
    S = T("simulation_celltype_nulls.csv"); f = "simulation_celltype_nulls.csv"
    for (c, kind, sc), g in S[S.kind != "power"].groupby(["class", "kind", "scale"]):
        add(f"sim_{c}_{kind}_s{sc:g}_I", g.morans_I_y.mean(), f)
        for m in ("naive", "stratified", "fixed_effect", "msr", "variogram"):
            add(f"sim_{c}_{kind}_s{sc:g}_{m}", float(np.mean(g[f"P_{m}"] <= 0.05)), f, "rejection rate at 0.05")
    for (c, sc, b), g in S[S.kind == "power"].groupby(["class", "scale", "beta"]):
        add(f"sim_{c}_power_s{sc:g}_b{b:g}_I", g.morans_I_y.mean(), f)
        for m in ("naive", "msr", "variogram"):
            add(f"sim_{c}_power_s{sc:g}_b{b:g}_{m}", float(np.mean(g[f"P_{m}"] <= 0.05)), f)
    add("sim_n_per_cell", int(S.groupby(["class", "kind", "scale", "beta"], dropna=False).size().min()), f)
    # transcriptome-wide, real vulnerability
    for suf in ("", "_adj_detection"):
        g = T(f"gene_vulnerability_summary{suf}.csv").set_index("class")
        for c in g.index:
            for k in g.columns:
                add(f"gw{suf}_{c}_{k}", g.loc[c, k], f"gene_vulnerability_summary{suf}.csv")
    for c in ("exc", "inh"):
        G = T(f"gene_vulnerability_correlates_{c}.csv.gz").set_index("gene"); f = f"gene_vulnerability_correlates_{c}.csv.gz"
        for gene in ("RELN", "DAB1", "VLDLR", "LRP8", "RORB"):
            if gene in G.index:
                for k in ("r", "P_naive", "P_variogram", "P_msr"):
                    add(f"gene_{c}_{gene}_{k}", G.loc[gene, k], f)
        K = T(f"gcea_vulnerability_{c}.csv.gz").set_index("category"); f = f"gcea_vulnerability_{c}.csv.gz"
        for cat, key in (("GO: reelin-mediated signaling pathway (GO:0038026)", "reelin_go"), ("Reactome: Reelin Signaling Pathway R-HSA-8866376", "reelin_reactome")):
            for k in ("score", "P_random_genes", "P_naive", "P_variogram", "P_msr"):
                add(f"cat_{c}_{key}_{k}", K.loc[cat, k], f)
        sig = K[K.q_variogram < 0.05]
        add(f"cat_{c}_variogram_n_positive", int((sig.score > 0).sum()), f); add(f"cat_{c}_variogram_n_negative", int((sig.score < 0).sum()), f)
        top = sig.reindex(sig.score.abs().sort_values(ascending=False).index).head(12).index.tolist()
        add(f"cat_{c}_variogram_top12", " | ".join(top), f)
    # random phenotypes
    C = T("gcea_null_calibration.csv"); f = "gcea_null_calibration.csv"
    for c, g in C.groupby("class"):
        add(f"rp_{c}_n_phenotypes", len(g), f); add(f"rp_{c}_moran_mean", g.morans_I.mean(), f)
        for k in [k for k in g.columns if k.startswith(("genes_", "categories_"))]:
            add(f"rp_{c}_{k}_mean", g[k].mean(), f); add(f"rp_{c}_{k}_frac_any", float((g[k] > 0).mean()), f)
    # determinants
    D = T("vulnerability_determinants.csv"); f = "vulnerability_determinants.csv"
    for _, r in D.iterrows():
        for k in ("r", "r_within", "P_naive", "P_stratified", "P_fixed_effect", "P_msr", "P_variogram", "morans_I_x", "morans_I_resid", "P_resid_I"):
            if k in r and pd.notna(r[k]):
                add(f"det_{r['class']}_{r['map']}_{k}", r[k], f)
    R = T("determinants_regions.csv"); f = "determinants_regions.csv"
    for _, r in R[~R.included].iterrows():                       # below the 15-supertype minimum: reported only
        add(f"reg_below_min_{r['class']}_{r['map']}_{r.region}_n", int(r.n), f)
        add(f"reg_below_min_{r['class']}_{r['map']}_{r.region}_r", r.r, f); add(f"reg_below_min_{r['class']}_{r['map']}_{r.region}_P_variogram", r.P_variogram, f)
    R = R[R.included]
    for (c, m), g in R.groupby(["class", "map"]):
        add(f"reg_{c}_{m}_n_regions", len(g), f); add(f"reg_{c}_{m}_median_r", g.r.median(), f)
        add(f"reg_{c}_{m}_n_negative", int((g.r < 0).sum()), f); add(f"reg_{c}_{m}_n_positive", int((g.r > 0).sum()), f)
        add(f"reg_{c}_{m}_n_P05_variogram", int((g.P_variogram < 0.05).sum()), f)
        add(f"reg_{c}_{m}_sig_regions", ";".join(g.region[g.P_variogram < 0.05]), f)
        for _, r in g.iterrows():
            add(f"reg_{c}_{m}_{r.region}_r", r.r, f); add(f"reg_{c}_{m}_{r.region}_P_variogram", r.P_variogram, f)
    M = T("merfish_supertype_summary.csv"); f = "merfish_supertype_summary.csv"
    add("merfish_n_supertypes", len(M), f)
    pb = pd.read_parquet(os.path.join(TAB, "supertype_pseudobulk_mtg.parquet")); meta = T("supertype_meta_mtg.csv")
    add("pseudobulk_n_supertypes", pb.shape[0], "supertype_pseudobulk_mtg.parquet"); add("pseudobulk_n_genes", pb.shape[1], "supertype_pseudobulk_mtg.parquet")
    add("pseudobulk_n_nuclei", int(meta.n_nuclei.sum()), "supertype_meta_mtg.csv")
    R = T("representation_sensitivity.csv"); f = "representation_sensitivity.csv"
    for _, r in R.iterrows():
        for k in ("morans_I", "P_class", "null_subclass_mean", "P_subclass", "sim_moran", "sim_typeI_naive", "sim_typeI_msr",
                  "sim_typeI_variogram", "assoc_r", "assoc_P_variogram", "genes_variogram_q05"):
            add(f"rep_{r['class']}_{r.representation}_{k}", r[k], f)
    for c, g in R.groupby("class"):
        for k in ("sim_typeI_naive", "sim_typeI_msr", "sim_typeI_variogram", "assoc_P_variogram"):
            add(f"rep_{c}_{k}_range", f"{g[k].min():.4g}-{g[k].max():.4g}", f)
    Ps = T("psychad_second_atlas.csv"); f = "psychad_second_atlas.csv"
    for _, r in Ps.iterrows():
        for k in Ps.columns[1:]:
            add(f"psychad_{r['class']}_{k}", r[k], f)
    G = T("gene_count_stability.csv"); f = "gene_count_stability.csv"
    main_ = T("gene_vulnerability_summary.csv").set_index("class"); rep_ = R[R.representation == "scvi_k5"].set_index("class")
    for c, g in G.groupby("class"):
        allg = g.genes_q05.tolist() + [int(main_.loc[c, "genes_q_variogram"]), int(rep_.loc[c, "genes_variogram_q05"])]
        allc = g.categories_q05.tolist() + [int(main_.loc[c, "categories_q_variogram"])]
        add(f"stab_{c}_genes_range", f"{min(allg)}-{max(allg)}", f, "5 seeds + primary + sensitivity draw (scVI k5)")
        add(f"stab_{c}_genes_zero_draws", int(sum(v == 0 for v in g.genes_q05)), f, "of 5 seeds")
        add(f"stab_{c}_categories_range", f"{min(allc)}-{max(allc)}", f, "5 seeds + primary")
    ce = T("concept_example.csv"); cnl = T("concept_nulls.csv"); f = "concept_example.csv / concept_nulls.csv"
    from scipy import stats as _st
    r_ = _st.spearmanr(ce.map_a, ce.map_b)[0]; add("concept_r", r_, f)
    for k in ("naive", "variogram"):
        v = cnl[f"r_{k}"].to_numpy(); add(f"concept_P_{k}", (1 + np.sum(np.abs(v) >= abs(r_) - 1e-12)) / (1 + len(v)), f)
    sc = T("merfish_section_cells.csv"); f = "merfish_section_cells.csv"
    add("section_n_cells", len(sc), f); add("section_donor", sc.donor.iloc[0], f); add("section_cps", sc.cps.iloc[0], f)
    Q = T("insitu_determinants.csv"); f = "insitu_determinants.csv"
    for _, r in Q.iterrows():
        for k in ("r", "P_naive", "P_msr", "P_variogram", "n", "morans_I_insitu"):
            add(f"insitu_{r['class']}_{r['map']}_{k}", r[k], f)
    # parametric covariance models (gls_control.py)
    S = gls_table(T); f = "gls_simulation.csv (surrogate P of scenario A from simulation_celltype_nulls.csv)"
    meths = ("naive", "msr", "variogram", "gls_kernel", "pgls_tree", "pgls_taxonomy", "ols")
    rate = lambda v: float(np.mean(v <= 0.05))
    for (c, k, sc), g in S[S.kind != "power"].groupby(["class", "kind", "scale"]):
        for m in meths:
            add(f"gls_{c}_{k}_s{sc:g}_{m}", rate(g[f"P_{m}"]), f, "rejection rate at 0.05")
    realistic = S[((S.kind.isin(["typeI_sim", "typeI_realx"])) & (S.scale == 1.0)) | S.kind.isin(["typeI_exp", "typeI_gene"])]
    for m in meths:
        r_ = realistic.groupby(["class", "kind", "scale"])[f"P_{m}"].agg(rate)
        add(f"gls_realistic_range_{m}", f"{r_.min():.3f}-{r_.max():.3f}", f, "both classes: simulated and real-x at l = median distance, exponential fields, real gene as x")
        a_ = S[S.kind.isin(["typeI_sim", "typeI_realx"])].groupby(["class", "kind", "scale"])[f"P_{m}"].agg(rate)
        add(f"gls_simrealx_allscales_range_{m}", f"{a_.min():.3f}-{a_.max():.3f}", f, "both classes, all length scales")
    for c in ("exc", "inh"):
        null = S[(S["class"] == c) & (S.kind == "typeI_sim") & (S.scale == 1.0)]; pw = S[(S["class"] == c) & (S.kind == "power") & (S.scale == 1.0)]
        for m in ("msr", "variogram", "gls_kernel", "pgls_tree"):
            thr = float(np.quantile(null[f"P_{m}"], 0.05)); add(f"gls_{c}_sizeadj_threshold_{m}", thr, f, "5% quantile of null P, l = median")
            for b in (0.2, 0.3, 0.4, 0.5):
                add(f"gls_{c}_power_b{b:g}_sizeadj_{m}", float(np.mean(pw[pw.beta == b][f"P_{m}"] <= thr)), f, "size-adjusted power")
                add(f"gls_{c}_power_b{b:g}_raw_{m}", rate(pw[pw.beta == b][f"P_{m}"]), f)
    RP = T("gls_random_phenotypes.csv"); f = "gls_random_phenotypes.csv"
    for c, g in RP.groupby("class"):
        for k in [k for k in g.columns if k.startswith("genes_")]:
            add(f"glsrp_{c}_{k}_mean", g[k].mean(), f); add(f"glsrp_{c}_{k}_frac_any", float((g[k] > 0).mean()), f)
    GR = T("gls_real.csv"); f = "gls_real.csv"
    for _, r in GR.iterrows():
        add(f"glsreal_{r['class']}_{r['test']}_{r.model}_P", r.value, f)
        if pd.notna(r.get("t")):
            add(f"glsreal_{r['class']}_{r['test']}_{r.model}_t", r.t, f)
    for (c, m), g in GR[GR.test.str.startswith("region_")].groupby(["class", "model"]):
        add(f"glsreg_{c}_{m}_n_regions", len(g), f)
        add(f"glsreg_{c}_{m}_n_P05_expected_sign", int(((g.value < 0.05) & ((g.t < 0) if c == "exc" else (g.t > 0))).sum()), f, "exc: negative (larger soma, more vulnerable); inh: positive")
        add(f"glsreg_{c}_{m}_n_P05_opposite_sign", int(((g.value < 0.05) & ((g.t > 0) if c == "exc" else (g.t < 0))).sum()), f)
    GG = T("gls_genes.csv.gz"); f = "gls_genes.csv.gz"
    for c, g in GG.groupby("class"):
        for gene in ("RELN", "DAB1", "VLDLR", "RORB"):
            if (g.gene == gene).any():
                add(f"glsgene_{c}_{gene}_q_gls_kernel", float(g.loc[g.gene == gene, "q_gls_kernel"].iloc[0]), f, "transcriptome-wide, V fixed at the null fit")
        gv = T(f"gene_vulnerability_correlates_{c}.csv.gz")
        add(f"glsgene_{c}_overlap_variogram", int(len(set(g.gene[g.q_gls_kernel < 0.05]) & set(gv.gene[gv.q_variogram < 0.05]))), f)
    # figure panels added 2026-10-02 (Figs 2F, 3E, 5F-H, 6B/D)
    cg = T("vulnerability_correlogram.csv"); f = "vulnerability_correlogram.csv"
    for _, r in cg.iterrows():
        for k in ("observed", "null_lo", "null_hi"):
            add(f"correlogram_{r['class']}_bin{int(r.bin)}_{k}", r[k], f, "mean product of z-scored vulnerability; bins = eighths of pair distances")
    sm = T("surrogate_moran.csv"); f = "surrogate_moran.csv"
    for (c, n), g in sm.groupby(["class", "null"]):
        add(f"surmoran_{c}_{n.replace(' ', '_')}_median", g.morans_I.median(), f, f"n = {len(g)}")
    for c in ("exc", "inh"):
        G = T(f"gene_vulnerability_correlates_{c}.csv.gz"); f = f"gene_vulnerability_correlates_{c}.csv.gz"
        ratio = G.nullsd_variogram / G.nullsd_naive
        add(f"gene_{c}_nullsd_ratio_median", ratio.median(), f, "null s.d. of r, variogram / naive")
        add(f"gene_{c}_frac_Pvariogram_ge_Pnaive", float((G.P_variogram >= G.P_naive).mean()), f)
    dp = T("merfish_depth_profiles.csv"); f = "merfish_depth_profiles.csv"
    for (c, g_), d in dp.groupby(["class", "group"]):
        w = np.diff(np.linspace(0, 1, len(d) + 1))[0]
        add(f"depth_{c}_{g_}_n_cells", int(d.n_cells.iloc[0]), f)
        add(f"depth_{c}_{g_}_frac_upper40", float((d.density[d.depth_mid < 0.4] * w).sum()), f, "fraction of cells with normalised depth < 0.4")
    out = pd.DataFrame(rows); out.to_csv(os.path.join(TAB, "results_ledger_methods.csv"), index=False)
    print(f"{len(out)} entries")


if __name__ == "__main__":
    main()
