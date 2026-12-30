"""
build_ledger_r2.py — results ledger of revision 2: every entry of the revision-1
ledger (build_ledger.py) plus every number added in revision 2, each read from the
table that produced it:

  soma_strict_adjusted.csv     soma volume adjusted for all quality measures together
  association_uncertainty.csv  bootstrap uncertainty propagated into each association
  soma_strict_adjusted_bootstrap.csv  the same for the quality-adjusted soma association
  table2_extra_tests.csv       kernel GLS and donor permutation for complexity and risk genes
  table2_associations_r2.csv   Table 2 as printed

Output: results/tables/results_ledger_r2.csv
"""
import os, sys
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import build_ledger as r1
import ledger_core as base

TAB = base.TAB


def main():
    r1.main()                                                       # fills base.rows with the revision-1 ledger
    add, T = base.add, base.T
    f = "soma_strict_adjusted.csv"
    for _, r in T(f).iterrows():
        m = r.model.replace(" ", "_").replace("+", "plus").replace(",", "")
        for k in ("n_supertypes", "n_covariates", "r_partial", "P_naive", "P_variogram", "r_fixed_effect", "P_fixed_effect", "P_fixed_effect_kennedy", "P_combined",
                  "P_gls_kernel", "P_donor_perm_joint", "P_donor_perm_fixed_cov", "null_sd_joint"):
            if k in r and pd.notna(r[k]):
                add(f"somaq_{r['class']}_{m}_{k}", r[k], f)
    for f in ("association_uncertainty.csv", "soma_strict_adjusted_bootstrap.csv"):
      for _, r in T(f).iterrows():
          src = "insitu" if r.vulnerability.startswith("in situ") else "sn"
          t = r.target.replace(" ", "_").replace("|", "given").replace("(", "").replace(")", "").replace("+", "plus")
          for k in ("n_supertypes", "r", "boot_se", "boot_median", "ci_lo", "ci_hi", "bc_lo", "bc_hi", "share_same_sign", "share_P_lt_05",
                    "share_P_lt_01", "median_P", "n_boot"):
              add(f"bootassoc_{r['class']}_{src}_{t}_{k}", r[k], f)
    f = "table2_extra_tests.csv"
    for _, r in T(f).iterrows():
        for k in ("r", "P_gls_kernel", "P_donor_permutation", "n_risk_genes"):
            if pd.notna(r[k]):
                add(f"t2extra_{r['class']}_{r['map']}_{k}", r[k], f)
    f = "table2_associations_r2.csv"
    for i, r in T(f).iterrows():
        for k in ("r", "ci_lo", "ci_hi", "share_P_lt_05", "P_naive", "P_variogram", "P_combined", "P_gls_kernel", "P_donor_permutation"):
            if pd.notna(r[k]):
                add(f"table2r2_row{i + 1}_{k}", r[k], f)
    out = pd.DataFrame(base.rows); out.to_csv(os.path.join(TAB, "results_ledger_r2.csv"), index=False)
    print(f"{len(out)} entries")


if __name__ == "__main__":
    main()
