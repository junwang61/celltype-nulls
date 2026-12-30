"""
ledger_core.py — every number quoted in the the journal
manuscript, read from the result table that produced it.

Output: results/tables/results_ledger_core.csv (key, value, source table, how)
"""
import os, sys
import numpy as np
import pandas as pd
from scipy import stats

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
TAB = os.path.join(os.path.dirname(HERE), "results", "tables")
from vuln_auroc_traceable import labels_from_axis
rows = []


def add(key, value, src, how=""):
    rows.append({"key": key, "value": value, "source": src, "how": how})


def T(n):
    return pd.read_csv(os.path.join(TAB, n))


def main():
    # vulnerability axis
    for c in ("exc", "inh"):
        a = T(f"vuln_axis_full_{c}.csv"); f = f"vuln_axis_full_{c}.csv"
        add(f"{c}_n_supertypes", len(a), f)
        add(f"{c}_n_depleted_fdr", int((a.significant_FDR05 & (a.rho_within_class < 0)).sum()), f)
        add(f"{c}_n_retained_fdr", int((a.significant_FDR05 & (a.rho_within_class > 0)).sum()), f)
        lab = pd.Series(labels_from_axis(a, "sign_all"))
        add(f"{c}_n_label_vulnerable", int((lab == "vulnerable").sum()), f, "sign of least-squares slope (labels_from_axis)")
        add(f"{c}_n_label_resistant", int((lab == "resistant").sum()), f, "sign of least-squares slope (labels_from_axis)")
    q = T("donor_atac_quality.csv"); add("n_donors_atac", len(q), "donor_atac_quality.csv"); add("n_donors_cps", int(q.cps.notna().sum()), "donor_atac_quality.csv")
    r, p = stats.spearmanr(q.cps, q.tss, nan_policy="omit"); add("rho_tss_cps", r, "donor_atac_quality.csv"); add("p_tss_cps", p, "donor_atac_quality.csv")
    # Moran's I
    v = T("vulnerability_coherence.csv"); f = "vulnerability_coherence.csv"
    for c in ("excitatory", "inhibitory"):
        m = v[(v["class"] == c) & (v.vulnerability_source == "MTG snATAC axis")].iloc[0]
        for k in ("morans_I", "null_class_mean", "P_class", "null_subclass_mean", "P_subclass"):
            add(f"{c[:3]}_moran_atac_{k}", m[k], f)
        rr = v[(v["class"] == c) & (v.vulnerability_source != "MTG snATAC axis")]
        add(f"{c[:3]}_moran_regions_n", len(rr), f)
        add(f"{c[:3]}_moran_regions_sig_subclass", int((rr.P_subclass < 0.05).sum()), f, "P_subclass < 0.05")
        add(f"{c[:3]}_moran_regions_sig_class", int((rr.P_class < 0.05).sum()), f, "P_class < 0.05")
        add(f"{c[:3]}_moran_regions_ns_subclass", ";".join(rr[rr.P_subclass >= 0.05].vulnerability_source.str.replace(" snRNA", "")
                                                            + "=" + rr[rr.P_subclass >= 0.05].P_subclass.round(3).astype(str)), f)
        add(f"{c[:3]}_moran_regions_I_range", f"{rr.morans_I.min():.2f}-{rr.morans_I.max():.2f}", f)
    # coherence and permutation
    cp = T("identity_coherence_partitions.csv"); f = "identity_coherence_partitions.csv"
    for c in ("excitatory", "inhibitory"):
        d = cp[cp["class"] == c]; o = d[d.observed].iloc[0]; rnd = d[~d.observed]
        add(f"{c[:3]}_d_obs", o.coherence_d, f); add(f"{c[:3]}_d_random_mean", rnd.coherence_d.mean(), f); add(f"{c[:3]}_d_random_sd", rnd.coherence_d.std(), f)
        add(f"{c[:3]}_d_z", (o.coherence_d - rnd.coherence_d.mean()) / rnd.coherence_d.std(), f)
        add(f"{c[:3]}_n_random_ge_d_obs", int((rnd.coherence_d >= o.coherence_d).sum()), f)
        add(f"{c[:3]}_rna_auroc_obs", o.auroc_rna, f); add(f"{c[:3]}_rna_auroc_random_mean", rnd.auroc_rna.mean(), f)
        add(f"{c[:3]}_n_random_ge_rna_obs", int((rnd.auroc_rna >= o.auroc_rna).sum()), f)
        add(f"{c[:3]}_motif_auroc_obs", o.auroc_motif, f); add(f"{c[:3]}_motif_auroc_random_mean", rnd.auroc_motif.mean(), f)
        add(f"{c[:3]}_motif_perm_P", (np.sum(rnd.auroc_motif >= o.auroc_motif - 1e-12) + 1) / (len(rnd) + 1), f, "(k+1)/(n+1)")
        add(f"{c[:3]}_rho_motif_rna_random", stats.spearmanr(d.auroc_motif, d.auroc_rna)[0], f)
        add(f"{c[:3]}_rho_d_rna", stats.spearmanr(d.coherence_d, d.auroc_rna)[0], f)
    mn = T("identity_matched_null.csv"); f = "identity_matched_null.csv"
    for _, m in mn.iterrows():
        for k in ("n_matched", "share_mean", "matched_rna_mean", "matched_motif_mean", "P_motif_among_matched",
                  "n_matched_rna_ge_obs", "P_motif_among_rna_ge_obs", "rho_motif_rna_matched"):
            add(f"{m['class'][:3]}_matched_{k}", m[k], f)
    # within subclass
    k = T("calibration_identity_null.csv"); f = "calibration_identity_null.csv"
    pp = T("identity_structure_partitions.csv.gz")
    for t in ("Sst", "Vip", "Pvalb"):
        o = k[(k.test == f"within {t}") & (k.scenario == "observed vulnerability partition")].iloc[0]
        add(f"{t}_n_partitions", int(o.n_partitions), f); add(f"{t}_rna_percentile", o.mean_rna_auroc_percentile, f)
        add(f"{t}_motif_excess", o.mean_motif_excess_auroc, f)
        add(f"{t}_P_perm", o.P_permutation_observed, f); add(f"{t}_P_knn", o.P_knn_observed, f)
        add(f"{t}_P_local_linear", o.P_local_linear_observed, f); add(f"{t}_P_local_ls", o.P_local_ls_observed, f)
        d = pp[pp.test == f"within {t}"]; ob = d[d.observed].iloc[0]
        add(f"{t}_motif_obs", ob.auroc_motif, "identity_structure_partitions.csv.gz"); add(f"{t}_rna_obs", ob.auroc_rna, "identity_structure_partitions.csv.gz")
        add(f"{t}_rna_mean", d.auroc_rna.mean(), "identity_structure_partitions.csv.gz")
        add(f"{t}_rho_motif_rna", stats.spearmanr(d.auroc_motif, d.auroc_rna)[0], "identity_structure_partitions.csv.gz")
        top = d[d.auroc_rna >= ob.auroc_rna - 1e-12]
        add(f"{t}_n_rna_ge_obs", len(top) - 1, "identity_structure_partitions.csv.gz", "excluding observed")
        add(f"{t}_n_rna_ge_obs_motif_ge_obs", int((top.auroc_motif >= ob.auroc_motif - 1e-12).sum()) - 1, "identity_structure_partitions.csv.gz")
        for scen, tag in (("null (identity only)", "null"), ("signal at high coherence", "edge")):
            g = k[(k.test == f"within {t}") & (k.scenario == scen)].set_index("lambda")
            for lam in g.index:
                add(f"{t}_{tag}_lam{lam:g}_pct", g.loc[lam, "mean_rna_auroc_percentile"], f)
                add(f"{t}_{tag}_lam{lam:g}_excess", g.loc[lam, "mean_motif_excess_auroc"], f)
                for meth in ("permutation", "knn", "local_linear"):
                    add(f"{t}_{tag}_lam{lam:g}_{meth}", g.loc[lam, f"reject_{meth}"], f)
    nul = k[k.scenario == "null (identity only)"]
    add("max_typeI_local_linear", nul.reject_local_linear.max(), f, "over all subclasses and lambda")
    add("max_typeI_knn", nul.reject_knn.max(), f)
    # margin
    ms = T("margin_specificity.csv"); f = "margin_specificity.csv"
    for _, m in ms.iterrows():
        for kk in m.index[1:]:
            add(f"{m['class'][:3]}_margin_{kk}", m[kk], f)
    mp = T("margin_specificity_partitions.csv"); f = "margin_specificity_partitions.csv"
    for c in ("excitatory", "inhibitory"):
        d = mp[mp["class"] == c]; o = d[d.observed].iloc[0]; r_ = d[~d.observed]
        add(f"{c[:3]}_margin_P_raw", (np.sum(r_.rho_margin_cps <= o.rho_margin_cps) + 1) / (len(r_) + 1), f, "(k+1)/(n+1), one-sided")
        add(f"{c[:3]}_margin_P_adj", (np.sum(r_.rho_margin_cps_qc_adjusted <= o.rho_margin_cps_qc_adjusted) + 1) / (len(r_) + 1), f)
    pe = T("phenotype_anchoring_exc.csv"); pi = T("phenotype_anchoring_inh.csv")
    for c, d in (("exc", pe), ("inh", pi)):
        ok = d.margin.notna() & d["Continuous Pseudo-progression Score"].notna()
        r, p = stats.spearmanr(d.margin[ok], d["Continuous Pseudo-progression Score"][ok])
        add(f"{c}_margin_lodo_rho", r, f"phenotype_anchoring_{c}.csv"); add(f"{c}_margin_lodo_p", p, f"phenotype_anchoring_{c}.csv")
    # transfer
    tc = T("transfer_conditional.csv"); f = "transfer_conditional.csv"
    for _, m in tc.iterrows():
        add(f"transfer_{m.features}_{m.train}->{m.test}_auroc", m.auroc_obs, f)
        add(f"transfer_{m.features}_{m.train}->{m.test}_P_local_ls", m.P_local_ls, f)
    tci = tc[tc.n_partitions > 20]
    add("transfer_typeI_local_ls_range", f"{tci.typeI_local_ls_all.min():.3f}-{tci.typeI_local_ls_all.max():.3f}", f)
    for feat in ("motif", "rna"):
        d = tci[tci.features == feat]
        add(f"transfer_{feat}_n_pairs_tested", len(d), f); add(f"transfer_{feat}_n_pairs_P05", int((d.P_local_ls < 0.05).sum()), f)
        add(f"transfer_{feat}_min_q_bh", float(stats.false_discovery_control(d.P_local_ls.to_numpy()).min()), f, "BH over pairs")
    g = T("gse_transfer_replication.csv"); f = "gse_transfer_replication.csv"
    for _, m in g[g.primary].iterrows():
        add(f"gse_{m.train}->{m.test}_thr{m.threshold}_auroc", m.auroc_obs, f); add(f"gse_{m.train}->{m.test}_thr{m.threshold}_P_local_ls", m.P_local_ls, f)
        add(f"gse_{m.train}->{m.test}_thr{m.threshold}_n_test", int(m.n_test_nuclei), f); add(f"gse_n_donors", int(m.n_donors), f)
    ma = T("gse_supertype_mapping_accuracy.csv").iloc[0]
    for kk in ma.index:
        add(f"gse_map_{kk}", ma[kk], "gse_supertype_mapping_accuracy.csv")
    out = pd.DataFrame(rows)
    out.to_csv(os.path.join(TAB, "results_ledger_core.csv"), index=False)
    print(f"{len(out)} entries")


if __name__ == "__main__":
    main()
