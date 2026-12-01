"""
insitu_determinants.py — do the cell-type correlates of vulnerability hold for
the vulnerability measured in situ?

The excitatory soma-size association (vulnerability_determinants.py) uses the
snATAC vulnerability axis, which comes from sorted nuclei. MERFISH counts cells
in tissue without sorting; its abundance trends (merfish_supertype_summary.py,
rho_insitu) give an independent vulnerability map. Each MERFISH-derived property
(section-normalised soma volume, depth) is correlated with that map under the
same nulls (naive, MSR, variogram; 10,000 surrogates of the in situ map on the
shared centroid geometry), alone and conditioned on the other property.

Caveat: here the property and the vulnerability map come from the same assay,
so assay-level confounds (e.g. segmentation of large cells) are not excluded.

Output: results/tables/insitu_determinants.csv
"""
import os, sys
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import celltype_nulls as cn

ROOT = os.path.dirname(HERE); TAB = os.path.join(ROOT, "results", "tables")
N_SUR, SEED = 10000, 0


def main():
    cent = pd.read_csv(os.path.join(TAB, "supertype_scvi_centroids_mtg.csv"), index_col=0)
    meta = pd.read_csv(os.path.join(TAB, "supertype_meta_mtg.csv")).set_index("supertype")
    mer = pd.read_csv(os.path.join(TAB, "merfish_supertype_summary.csv")).set_index("supertype")
    rows = []
    for tag, cls in (("exc", "Neuronal: Glutamatergic"), ("inh", "Neuronal: GABAergic")):
        axis = pd.read_csv(os.path.join(TAB, f"vuln_axis_full_{tag}.csv")).set_index("supertype")
        sts = [s for s in cent.index if meta.loc[s, "class"] == cls and s in axis.index and s in mer.index
               and np.isfinite(mer.loc[s, ["rho_insitu", "volume_z_median", "depth_median"]].astype(float)).all()]
        x = mer.loc[sts, "rho_insitu"].to_numpy(float); groups = meta.loc[sts, "subclass"].to_numpy()
        D = cn.distances(cent.loc[sts].to_numpy()); W = cn.knn_graph(D, 5)
        vol, dep = mer.loc[sts, "volume_z_median"].to_numpy(float), mer.loc[sts, "depth_median"].to_numpy(float)
        lin = lambda v, c: v - np.column_stack([np.ones(len(c)), c]) @ np.linalg.lstsq(np.column_stack([np.ones(len(c)), c]), v, rcond=None)[0]
        tests = [("volume_section_z", x, vol), ("depth", x, dep),                # partials: both maps residualised
                 ("partial volume_section_z|depth", lin(x, dep), lin(vol, dep)),  # linearly on the covariate, as in
                 ("partial depth|volume_section_z", lin(x, vol), lin(dep, vol))]  # vulnerability_determinants.py
        for name, xx, yy in tests:
            gens = {"msr": cn.MSR(W), "variogram": cn.Variogram(D)}
            res = cn.corr_test(xx, yy, groups, gens, n=N_SUR, rng=np.random.default_rng(SEED),
                               methods=("naive", "msr", "variogram"))
            res.update({"class": tag, "map": name, "n": len(sts), "morans_I_insitu": cn.morans_i(x, W)})
            rows.append(res); print("   ", {k: (round(v, 4) if isinstance(v, float) else v) for k, v in res.items()}, flush=True)
    pd.DataFrame(rows).to_csv(os.path.join(TAB, "insitu_determinants.csv"), index=False)
    print("EXIT 0")


if __name__ == "__main__":
    main()
