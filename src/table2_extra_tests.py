"""
table2_extra_tests.py — kernel GLS and donor-permutation P for the associations of
vulnerability with transcriptional complexity and with the expression specificity of
Alzheimer's disease risk genes (absolute and relative to all expressed genes), so
that they can be reported in Table 2 with every test. (Revision 2: reviewer 2,
point 3: values moved from the text to Table 2.)

Maps as in vulnerability_determinants.py; kernel GLS as in gls_control.py (checked
by reproducing the soma-volume P of gls_real.csv); donor permutation against the
1,000 null maps of vulnerability_robustness.py, as in donor_permutation_tests.py.

Output: results/tables/table2_extra_tests.csv
"""
import os, sys
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import celltype_nulls as cn
import gls_control as gc

ROOT = os.path.dirname(HERE); TAB = os.path.join(ROOT, "results", "tables"); GWAS_THR = -np.log10(5e-8)


def main():
    pb = pd.read_parquet(os.path.join(TAB, "supertype_pseudobulk_mtg.parquet"))
    det = pd.read_parquet(os.path.join(TAB, "supertype_detect_frac_mtg.parquet"))
    cent = pd.read_csv(os.path.join(TAB, "supertype_scvi_centroids_mtg.csv"), index_col=0)
    meta = pd.read_csv(os.path.join(TAB, "supertype_meta_mtg.csv")).set_index("supertype")
    mer = pd.read_csv(os.path.join(TAB, "merfish_supertype_summary.csv")).set_index("supertype")
    gw = pd.read_parquet(os.path.join(ROOT, "data", "gwas", "bellenguez_gene_scores.parquet")).set_index("gene")
    risk = [g for g in gw.index[gw.gwas_score >= GWAS_THR] if g in pb.columns]
    GR = pd.read_csv(os.path.join(TAB, "gls_real.csv")); DT = pd.read_csv(os.path.join(TAB, "vulnerability_determinants.csv")).set_index(["class", "map"])
    rows = []
    for tag, cls in (("exc", "Neuronal: Glutamatergic"), ("inh", "Neuronal: GABAergic")):
        axis = pd.read_csv(os.path.join(TAB, f"vuln_axis_full_{tag}.csv")).set_index("supertype")
        sts = [s for s in cent.index if meta.loc[s, "class"] == cls and s in axis.index and s in mer.index]
        N = pd.read_parquet(os.path.join(TAB, f"vulnerability_donor_null_maps_{tag}.parquet"))
        assert list(N.columns) == sts
        x = axis.loc[sts, "rho_within_class"].to_numpy(); groups = meta.loc[sts, "subclass"].to_numpy()
        D = cn.distances(cent.loc[sts].to_numpy()); M = gc.models(D, groups)
        ref = GR[(GR["class"] == tag) & (GR.test == "vulnerability~volume_section_z") & (GR.model == "gls_kernel")].value.iloc[0]
        assert abs(gc.gls_all(M, x, mer.loc[sts, "volume_z_median"].to_numpy(float))["P_gls_kernel"] - ref) < 1e-9, "GLS not reproduced"
        E = pb.loc[sts, risk]; Z = (E - E.mean()) / E.std().replace(0, np.nan)
        expr = det.columns[(det.loc[sts] >= 0.10).any(axis=0).to_numpy()]
        Ea = pb.loc[sts, expr]; Zall = (Ea - Ea.mean()) / Ea.std().replace(0, np.nan)
        maps = {"detection": det.loc[sts].mean(1).to_numpy(float), "ad_gwas": Z.mean(1, skipna=True).to_numpy(float),
                "ad_gwas_competitive": (Z.mean(1, skipna=True) - Zall.mean(1, skipna=True)).to_numpy(float)}
        for name, y in maps.items():
            r = cn.spearman_rows(x, y)[0]; assert abs(r - DT.loc[(tag, name), "r"]) < 1e-9, f"{name} not reproduced"
            rn = cn.spearman_rows(N.to_numpy(float), y)
            g = gc.gls_all(M, x, y)
            rows.append({"class": tag, "map": name, "r": float(r), "P_gls_kernel": g["P_gls_kernel"],
                         "P_donor_permutation": float((1 + np.sum(np.abs(rn) >= abs(r) - 1e-12)) / (1 + len(rn))),
                         "n_risk_genes": len(risk) if name.startswith("ad_gwas") else np.nan})
            print("   ", {k: (round(v, 4) if isinstance(v, float) else v) for k, v in rows[-1].items()}, flush=True)
    pd.DataFrame(rows).to_csv(os.path.join(TAB, "table2_extra_tests.csv"), index=False)
    print("EXIT 0")


if __name__ == "__main__":
    main()
