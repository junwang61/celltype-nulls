"""
build_ledger.py — results ledger of revision 1: every entry of
ledger_methods.py plus every number added in the revision, each read from the
table that produced it.

Output: results/tables/results_ledger_r1.csv
"""
import os, sys
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import ledger_methods as gb
import ledger_core as base

TAB = base.TAB
ex = lambda n: os.path.exists(os.path.join(TAB, n))


def main():
    gb.main()                                                        # fills base.rows with the GB ledger
    add, T = base.add, base.T
    f = "vulnerability_robustness.csv"; R = T(f)
    for _, r in R.iterrows():
        for k in ("n_supertypes", "rho_with_primary", "morans_I", "morans_z", "morans_P", "assoc_r", "assoc_P_naive", "assoc_P_msr",
                  "assoc_P_variogram", "assoc_P_gls_kernel", "I_lo", "I_hi", "se_vs_abundance_rho"):
            if k in r and pd.notna(r[k]):
                add(f"rob_{r['class']}_{r.variant}_{k}", r[k], f)
    for _, r in T("vulnerability_donor_covariates.csv").iterrows():
        add(f"donorcov_{r.covariate}_rho_with_CPS", r.rho_with_CPS, "vulnerability_donor_covariates.csv")
        add(f"donorcov_{r.covariate}_P", r.P, "vulnerability_donor_covariates.csv")
    for c in ("exc", "inh"):
        v = T(f"vulnerability_variants_{c}.csv"); f = f"vulnerability_variants_{c}.csv"
        add(f"boot_{c}_se_min", v.boot_se.min(), f); add(f"boot_{c}_se_max", v.boot_se.max(), f); add(f"boot_{c}_se_median", v.boot_se.median(), f)
        add(f"ref_{c}_n_reference_supertypes", int(v.reference_supertype.sum()), f)
    f = "moran_ablation.csv"; M = T(f)
    for _, r in M.iterrows():
        key = f"moranab_{r['class']}_{r['map'].replace(' ', '_')}_{r.graph}"
        for k in ("morans_I", "z_label_perm", "P_label_perm", "donor_null_mean", "z_donor_perm", "P_donor_perm"):
            if pd.notna(r.get(k)):
                add(f"{key}_{k}", r[k], f)
    f = "geometry_mismatch.csv"; G = T(f); G["P_combined"] = np.maximum(G.P_variogram, G.P_fixed_effect)
    for (c, g, k), d in G.groupby(["class", "geometry", "kind"]):
        add(f"mismatch_{c}_{g}_{k}_I", d.morans_I_y.mean(), f)
        for m in ("naive", "stratified", "fixed_effect", "msr", "variogram", "gls_kernel", "combined"):
            add(f"mismatch_{c}_{g}_{k}_{m}_05", float(np.mean(d[f"P_{m}"] <= 0.05)), f); add(f"mismatch_{c}_{g}_{k}_{m}_01", float(np.mean(d[f"P_{m}"] <= 0.01)), f)
        add(f"mismatch_{c}_{g}_mantel", d.mantel_with_scvi.iloc[0], f)
    f = "dataset_sizes.csv"
    for _, r in T(f).iterrows():
        add("data_" + r["item"].replace(" ", "_"), int(r.value), f, r.file)
    f = "multiregion_abundance.csv"
    for reg, nd in T(f).groupby("region").n_donors.first().items():
        add(f"data_multiregion_{reg}_n_donors", int(nd), f)
    f = "donor_null_by_target.csv"
    for _, r in T(f).iterrows():
        for k in [c for c in r.index if c.startswith("fpr_")]:
            add(f"dnullt_{r['class']}_{r.target.replace(' ', '_')}_{k[4:]}_{'05' if r.alpha == 0.05 else '01'}", r[k], f)
    f = "donor_null_benchmark.csv"; D = T(f); D["P_combined"] = np.maximum(D.P_variogram, D.P_fixed_effect)
    for c, d in D.groupby("class"):
        add(f"dnull_{c}_mean_I", d.groupby("map").morans_I_x.first().mean(), f)
        for m in ("naive", "stratified", "fixed_effect", "msr", "variogram", "gls_kernel", "combined"):
            add(f"dnull_{c}_{m}_05", float(np.mean(d[f"P_{m}"] <= 0.05)), f); add(f"dnull_{c}_{m}_01", float(np.mean(d[f"P_{m}"] <= 0.01)), f)
    f = "donor_null_transcriptome.csv"; Dt = T(f)
    for c, d in Dt.groupby("class"):
        for k in [k for k in d.columns if k.startswith(("genes_", "categories_"))]:
            add(f"dnulltw_{c}_{k}_mean", d[k].mean(), f); add(f"dnulltw_{c}_{k}_frac_any", float((d[k] > 0).mean()), f)
        nz = d.genes_variogram[d.genes_variogram > 0]
        add(f"dnulltw_{c}_genes_variogram_nonzero_range", f"{int(nz.min())}-{int(nz.max())}" if len(nz) else "none", f)
    real = {"exc": (141, 437)}
    for c, (g, k) in real.items():
        d = Dt[Dt["class"] == c]
        add(f"dnulltw_{c}_P_count_genes_ge_{g}", float((1 + (d.genes_variogram >= g).sum()) / (1 + len(d))), f, "real pooled count vs donor-null maps")
        add(f"dnulltw_{c}_P_count_categories_ge_{k}", float((1 + (d.categories_variogram >= k).sum()) / (1 + len(d))), f)
    f = "donor_permutation_tests.csv"
    for _, r in T(f).iterrows():
        add(f"dperm_{r['class']}_{r.target.replace(' ', '_')}_P", r.P_donor_permutation, f); add(f"dperm_{r['class']}_{r.target.replace(' ', '_')}_r", r.r, f)
    f = "gene_geometry_summary.csv"; S = T(f)
    for (c, g), d in S.groupby(["class", "geometry"]):
        for k in ("genes_q05", "overlap_primary", "categories_q05", "translation_categories_q05"):
            if d[k].notna().any():
                add(f"genegeo_{c}_{g}_{k}_range", f"{int(d[k].min())}-{int(d[k].max())}", f)
        for k in ("genes_in_all_10_draws", "genes_in_any_draw", "genes_per_draw_min", "genes_per_draw_max"):
            if k in d and d[k].notna().any():
                add(f"genegeo_{c}_{g}_{k}", int(d[k].iloc[0]), f)
    for kind in ("genesplit", "donorsplit", "chromatin", "scvi"):
        d = S[S.geometry.str.startswith(kind) & (S.geometry != "scvi_pooled_100k")]
        for c, dd in d.groupby("class"):
            add(f"genegeo_{c}_{kind}_all_runs_genes_range", f"{int(dd.genes_q05.min())}-{int(dd.genes_q05.max())}", f)
            add(f"genegeo_{c}_{kind}_all_runs_categories_range", f"{int(dd.categories_q05.min())}-{int(dd.categories_q05.max())}", f)
            add(f"genegeo_{c}_{kind}_all_runs_translation_range", f"{int(dd.translation_categories_q05.min())}-{int(dd.translation_categories_q05.max())}", f)
    f = "soma_technical.csv"
    for _, r in T(f).iterrows():
        for k in ("r", "P_naive", "P_variogram", "P_gls_kernel"):
            if pd.notna(r.get(k)):
                add(f"somatech_{r['class']}_{r.analysis}_{k}", r[k], f)
    f = "partition_validation.csv"; PV = T(f)
    for _, r in PV.iterrows():
        for k in [k for k in PV.columns if k.startswith(("reject_", "P_"))]:
            if pd.notna(r[k]):
                add(f"partval_{r.test.replace(' ', '_')}_{r.generator}_{k}", r[k], f)
    for k in ("reject_permutation", "reject_knn", "reject_local_linear", "reject_local_multi"):
        v = PV[PV.generator != "observed"][k]; add(f"partval_range_{k}", f"{v.min():.3f}-{v.max():.3f}", f)
    f = "partition_balance.csv"
    for _, r in T(f).iterrows():
        add(f"partbal_{r['class']}_{r.feature}_observed", r.observed, f)
        if pd.notna(r.get("std_diff")):
            add(f"partbal_{r['class']}_{r.feature}_std_diff", r.std_diff, f)
    if ex("age_effects.csv"):
        f = "age_effects.csv"
        for _, r in T(f).iterrows():
            for k in ("n", "r", "P_naive", "P_variogram", "mantel_with_full", "morans_I", "assoc_r", "assoc_P_variogram"):
                if k in r and pd.notna(r[k]):
                    add(f"age_{r.analysis}_{k}", r[k], f)
    if ex("scvi_sensitivity.csv"):
        f = "scvi_sensitivity.csv"; SC = T(f)
        for _, r in SC.iterrows():
            for k in ("mantel_with_atlas", "knn_edge_overlap_with_atlas", "morans_I", "z_label_perm", "P_label_perm", "z_donor_perm",
                      "P_donor_perm", "assoc_r", "assoc_P_variogram", "sim_typeI_naive", "sim_typeI_msr", "sim_typeI_variogram"):
                add(f"scvisens_{r['class']}_{r.config}_{k}", r[k], f)
        for c, d in SC[SC.config != "atlas"].groupby("class"):
            for k in ("mantel_with_atlas", "morans_I", "z_label_perm", "assoc_P_variogram", "sim_typeI_variogram", "sim_typeI_naive", "P_donor_perm"):
                add(f"scvisens_{c}_retrained_{k}_range", f"{d[k].min():.4g}-{d[k].max():.4g}", f)
    S = gb.gls_table(T)
    for c in ("exc", "inh"):
        p = S[(S["class"] == c) & (S.kind == "power") & (S.scale == 1.0) & (S.beta == 0.5)]
        add(f"power_{c}_b0.5_combined", float(np.mean(np.maximum(p.P_variogram, p.P_fixed_effect) <= 0.05)), "simulation_celltype_nulls.csv")
    out = pd.DataFrame(base.rows); out.to_csv(os.path.join(TAB, "results_ledger_r1.csv"), index=False)
    print(f"{len(out)} entries")


if __name__ == "__main__":
    main()
