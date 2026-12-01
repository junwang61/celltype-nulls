"""
donor_null_by_target.py — false-positive rates of the model-free benchmark
(donor_null_benchmark.csv) broken down by target, at alpha = 0.05 and 0.01.

The 1,000 donor-permutation null vulnerability maps were tested against soma
volume, depth, transcriptional complexity (mean detection fraction) and 20
random genes. Pooled over the 23 targets, the rates are dominated by the genes;
this table reports genes and each cell-type property separately, and adds:

  combined         max(P_variogram, P_fixed_effect)
  donor_perm       two-sided leave-one-out donor-permutation P of each null
                   map: (1 + #{other null maps with |r| >= |r_i|}) / 1000.
                   Calibrated against these maps by construction (they are the
                   null distribution of that test), so its rate here is not
                   evidence of calibration, only a check of the computation.
  combined_dperm   max(combined, donor_perm), the procedure recommended for
                   donor-derived phenotypes.

Output: results/tables/donor_null_by_target.csv
"""
import os
import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); TAB = os.path.join(ROOT, "results", "tables")
METHODS = ["naive", "stratified", "fixed_effect", "msr", "variogram", "gls_kernel", "combined", "donor_perm", "combined_dperm"]


def loo_p(r):
    a = np.abs(np.asarray(r, float)); n = len(a)
    ge = (a[None, :] >= a[:, None]).sum(1) - 1                      # other null maps at least as extreme
    return (1 + ge) / n


def main():
    D = pd.read_csv(os.path.join(TAB, "donor_null_benchmark.csv"))
    D["P_combined"] = np.maximum(D.P_variogram, D.P_fixed_effect)
    D["P_donor_perm"] = np.nan
    for _, idx in D.groupby(["class", "target"]).groups.items():
        D.loc[idx, "P_donor_perm"] = loo_p(D.loc[idx, "r"])
    D["P_combined_dperm"] = np.maximum(D.P_combined, D.P_donor_perm)
    D["target_group"] = np.where(D.target.str.startswith("gene:"), "random genes", D.target)
    rows = []
    for (c, t), g in D.groupby(["class", "target_group"]):
        for a in (0.05, 0.01):
            rows.append({"class": c, "target": t, "alpha": a, "n_tests": len(g),
                         **{f"fpr_{m}": float(np.mean(g[f"P_{m}"] <= a)) for m in METHODS}})
    out = pd.DataFrame(rows)
    out.to_csv(os.path.join(TAB, "donor_null_by_target.csv"), index=False)
    pd.set_option("display.width", 250)
    print((out.set_index(["class", "target", "alpha"]).filter(like="fpr_") * 100).round(1).to_string())


if __name__ == "__main__":
    main()
