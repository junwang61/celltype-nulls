"""
moran_ablation.py — standardised Moran's I and its dependence on the graph
(revision: reviewer 3, minor points 1 and 2).

For the MTG snATAC vulnerability map of each class, Moran's I is computed on
symmetrised k-nearest-neighbour graphs of the scVI centroids (k = 2-20) and
on Gaussian-kernel weights (bandwidth 0.5 and 1 times the median distance).
Each I is standardised two ways:
  label permutation   z = (I - mean) / s.d. over 10,000 permutations of the map
                      across supertypes (the conventional z score)
  donor permutation   z and P against the Moran's I of the 1,000 null maps
                      obtained by permuting pseudo-progression across donors
                      (vulnerability_robustness.py), which keep the covariance
                      of supertypes measured in the same donors
The regional snRNA maps are standardised (label permutation) at k = 5.

Output: results/tables/moran_ablation.csv
"""
import os, sys
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import celltype_nulls as cn

ROOT = os.path.dirname(HERE); TAB = os.path.join(ROOT, "results", "tables")
KS = [2, 3, 4, 5, 6, 8, 10, 15, 20]; N_PERM, SEED = 10000, 0


def kernel_w(D, h):
    W = np.exp(-(D / h) ** 2); np.fill_diagonal(W, 0); return W


def standardise(x, W, rng, null_maps):
    I = cn.morans_i(x, W)
    lp = np.array([cn.morans_i(p, W) for p in cn.naive(x, N_PERM, rng)])
    dp = np.array([cn.morans_i(p, W) for p in null_maps])
    return {"morans_I": I, "E_I": -1 / (len(x) - 1), "perm_mean": lp.mean(), "perm_sd": lp.std(),
            "z_label_perm": (I - lp.mean()) / lp.std(), "P_label_perm": (1 + np.sum(lp >= I)) / (N_PERM + 1),
            "donor_null_mean": dp.mean(), "donor_null_sd": dp.std(), "z_donor_perm": (I - dp.mean()) / dp.std(),
            "P_donor_perm": (1 + np.sum(dp >= I)) / (len(dp) + 1)}


def main():
    cent = pd.read_csv(os.path.join(TAB, "supertype_scvi_centroids_mtg.csv"), index_col=0)
    meta = pd.read_csv(os.path.join(TAB, "supertype_meta_mtg.csv")).set_index("supertype")
    mr = pd.read_csv(os.path.join(TAB, "multiregion_abundance.csv")); rows = []
    for tag, cls in (("exc", "Neuronal: Glutamatergic"), ("inh", "Neuronal: GABAergic")):
        nulls = pd.read_parquet(os.path.join(TAB, f"vulnerability_donor_null_maps_{tag}.parquet"))
        sts = list(nulls.columns); N = nulls.to_numpy(float)
        x = pd.read_csv(os.path.join(TAB, f"vuln_axis_full_{tag}.csv")).set_index("supertype").loc[sts, "rho_within_class"].to_numpy()
        D = cn.distances(cent.loc[sts].to_numpy()); med = np.median(D[np.triu_indices(len(sts), 1)])
        graphs = [(f"knn_k{k}", k, cn.knn_graph(D, k)) for k in KS] + \
                 [(f"gauss_h{h:g}", np.nan, kernel_w(D, h * med)) for h in (0.5, 1.0)]
        for name, k, W in graphs:
            rec = {"class": tag, "map": "MTG snATAC", "graph": name, "k": k, "n": len(sts),
                   "mean_degree": float((W > 0).sum(1).mean())}
            rec.update(standardise(x, W, np.random.default_rng(SEED), N)); rows.append(rec)
            print("   ", {a: (round(b, 4) if isinstance(b, float) else b) for a, b in rec.items()}, flush=True)
        for reg, g in mr[mr.cell_class == cls].groupby("region"):
            v = g.set_index("supertype").rho_within_class.reindex(sts); ok = v.notna().to_numpy()
            if ok.sum() < 10:
                continue
            W = cn.knn_graph(D[np.ix_(ok, ok)], 5); xr = v.to_numpy()[ok]; rng = np.random.default_rng(SEED)
            I = cn.morans_i(xr, W); lp = np.array([cn.morans_i(p, W) for p in cn.naive(xr, N_PERM, rng)])
            rows.append({"class": tag, "map": f"{reg} snRNA", "graph": "knn_k5", "k": 5, "n": int(ok.sum()), "morans_I": I,
                         "E_I": -1 / (ok.sum() - 1), "perm_mean": lp.mean(), "perm_sd": lp.std(),
                         "z_label_perm": (I - lp.mean()) / lp.std(), "P_label_perm": (1 + np.sum(lp >= I)) / (N_PERM + 1)})
    pd.DataFrame(rows).to_csv(os.path.join(TAB, "moran_ablation.csv"), index=False)
    print("EXIT 0")


if __name__ == "__main__":
    main()
