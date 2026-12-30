"""
donor_permutation_tests.py — a second, model-free test for the cell-type
associations of vulnerability (revision: reviewer 2, point 2).

The variogram surrogate test asks whether an association is stronger than
expected for maps with the autocorrelation of vulnerability on the cell-type
geometry. Vulnerability maps also inherit the covariance of supertype
abundances across donors (dissection, composition), which no geometry
represents. The donor-permutation test asks whether the association is stronger
than for vulnerability maps computed after permuting pseudo-progression across
donors (vulnerability_robustness.py, 1,000 null maps): P = (1 + #{|r_null| >=
|r_obs|}) / 1,001. An association is reported as robust when it passes both.

Output: results/tables/donor_permutation_tests.csv
"""
import os, sys
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import celltype_nulls as cn

ROOT = os.path.dirname(HERE); TAB = os.path.join(ROOT, "results", "tables")


def main():
    mer = pd.read_csv(os.path.join(TAB, "merfish_supertype_summary.csv")).set_index("supertype")
    pb = pd.read_parquet(os.path.join(TAB, "supertype_pseudobulk_mtg.parquet"))
    det = pd.read_parquet(os.path.join(TAB, "supertype_detect_frac_mtg.parquet"))
    rows = []
    for tag in ("exc", "inh"):
        N = pd.read_parquet(os.path.join(TAB, f"vulnerability_donor_null_maps_{tag}.parquet")); sts = list(N.columns)
        x = pd.read_csv(os.path.join(TAB, f"vuln_axis_full_{tag}.csv")).set_index("supertype").loc[sts, "rho_within_class"].to_numpy()
        D = pd.read_csv(os.path.join(TAB, "vulnerability_determinants.csv"))
        targets = {"soma volume (section z)": mer.loc[sts, "volume_z_median"], "depth": mer.loc[sts, "depth_median"],
                   "in situ vulnerability": mer.loc[sts, "rho_insitu"], "detection fraction": det.loc[sts].mean(1)}
        for g in ("RELN", "DAB1", "VLDLR", "RORB"):
            targets[f"gene {g}"] = pb.loc[sts, g]
        for name, y in targets.items():
            y = y.to_numpy(float); r = cn.spearman_rows(x, y)[0]; rn = cn.spearman_rows(N.to_numpy(float), y)
            rows.append({"class": tag, "target": name, "r": float(r), "null_sd": float(rn.std()),
                         "P_donor_permutation": float((1 + np.sum(np.abs(rn) >= abs(r) - 1e-12)) / (1 + len(rn)))})
            print("   ", {k: (round(v, 4) if isinstance(v, float) else v) for k, v in rows[-1].items()}, flush=True)
    pd.DataFrame(rows).to_csv(os.path.join(TAB, "donor_permutation_tests.csv"), index=False)
    print("EXIT 0")


if __name__ == "__main__":
    main()
