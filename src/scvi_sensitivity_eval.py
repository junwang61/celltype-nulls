"""
scvi_sensitivity_eval.py — does Moran's I of vulnerability, calibration, or the
cell-type associations depend on the scVI hyperparameters behind the geometry?
(Revision: reviewer 3, minor point 3.) Reads the centroids of every retrained
latent (scvi_sensitivity_train.py) and, as reference, the atlas latent.

Per configuration and class: Spearman correlation of pairwise centroid
distances with the atlas geometry; Moran's I of vulnerability on the 5-NN
graph, with z and P against label permutation (10,000) and against the 1,000
donor-permutation null maps; the soma-volume (excitatory) and depth
(inhibitory) associations under variogram surrogates (10,000); and the
false-positive rate of naive permutation, MSR and variogram surrogates for 500
pairs of independent fields on that geometry (length scale = median distance,
500 surrogates).

Output: results/tables/scvi_sensitivity.csv
"""
import os, sys
os.environ.setdefault("OMP_NUM_THREADS", "1"); os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import numpy as np
import pandas as pd
from scipy import stats
from joblib import Parallel, delayed

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import celltype_nulls as cn

ROOT = os.path.dirname(HERE); TAB = os.path.join(ROOT, "results", "tables")
N_SUR, N_SIM, N_SIM_SUR, SEED = 10000, 500, 500, 0
N_JOBS = int(os.environ.get("N_JOBS", "40"))


def sim_one(seed, L, D, W):
    rng = np.random.default_rng(seed)
    a, b = L @ rng.standard_normal(len(D)), L @ rng.standard_normal(len(D))
    o = cn.corr_test(a, b, None, {"msr": cn.MSR(W), "variogram": cn.Variogram(D)}, n=N_SIM_SUR, rng=rng, methods=("naive", "msr", "variogram"))
    return o


def main():
    C = pd.read_csv(os.path.join(TAB, "scvi_sensitivity_centroids.csv"))
    atlas = pd.read_csv(os.path.join(TAB, "supertype_scvi_centroids_mtg.csv"), index_col=0)
    meta = pd.read_csv(os.path.join(TAB, "supertype_meta_mtg.csv")).set_index("supertype")
    mer = pd.read_csv(os.path.join(TAB, "merfish_supertype_summary.csv")).set_index("supertype")
    # configurations differ in latent dimension; columns beyond a model's dimension are empty
    cfgs = [("atlas", atlas)] + [(c, g.set_index("supertype").filter(regex=r"^z\d+$").dropna(axis=1, how="all"))
                                 for c, g in C.groupby("config", sort=False)]
    assert all(np.isfinite(c_.to_numpy(float)).all() for _, c_ in cfgs), "missing centroid coordinates"
    rows = []
    for tag, cls in (("exc", "Neuronal: Glutamatergic"), ("inh", "Neuronal: GABAergic")):
        nulls = pd.read_parquet(os.path.join(TAB, f"vulnerability_donor_null_maps_{tag}.parquet")); sts = list(nulls.columns)
        x = pd.read_csv(os.path.join(TAB, f"vuln_axis_full_{tag}.csv")).set_index("supertype").loc[sts, "rho_within_class"].to_numpy()
        groups = meta.loc[sts, "subclass"].to_numpy(); iu = np.triu_indices(len(sts), 1)
        y = (mer.loc[sts, "volume_z_median"] if tag == "exc" else mer.loc[sts, "depth_median"]).to_numpy(float)
        D0 = cn.distances(atlas.loc[sts].to_numpy())
        for name, cen in cfgs:
            D = cn.distances(cen.loc[sts].to_numpy(float)); W = cn.knn_graph(D, 5); rng = np.random.default_rng(SEED)
            I = cn.morans_i(x, W); lp = np.array([cn.morans_i(p, W) for p in cn.naive(x, N_SUR, rng)])
            dp = np.array([cn.morans_i(p, W) for p in nulls.to_numpy(float)])
            t = cn.corr_test(x, y, groups, {"variogram": cn.Variogram(D)}, n=N_SUR, rng=np.random.default_rng(SEED), methods=("naive", "variogram"))
            med = np.median(D[iu]); ev, V = np.linalg.eigh(np.exp(-(D / med) ** 2)); L = V * np.sqrt(np.clip(ev, 0, None))
            sims = pd.DataFrame(Parallel(n_jobs=N_JOBS)(delayed(sim_one)(s, L, D, W) for s in range(N_SIM)))
            rec = {"class": tag, "config": name, "n_latent": cen.shape[1], "mantel_with_atlas": float(stats.spearmanr(D[iu], D0[iu])[0]),
                   "knn_edge_overlap_with_atlas": float(((W > 0) & (cn.knn_graph(D0, 5) > 0)).sum() / max(1, (cn.knn_graph(D0, 5) > 0).sum())),
                   "morans_I": I, "z_label_perm": (I - lp.mean()) / lp.std(), "P_label_perm": (1 + np.sum(lp >= I)) / (N_SUR + 1),
                   "z_donor_perm": (I - dp.mean()) / dp.std(), "P_donor_perm": (1 + np.sum(dp >= I)) / (len(dp) + 1),
                   "assoc": "soma volume" if tag == "exc" else "depth", "assoc_r": t["r"], "assoc_P_variogram": t["P_variogram"],
                   **{f"sim_typeI_{m}": float(np.mean(sims[f"P_{m}"] <= 0.05)) for m in ("naive", "msr", "variogram")}}
            rows.append(rec); print("   ", {k: (round(v, 4) if isinstance(v, float) else v) for k, v in rec.items()}, flush=True)
            pd.DataFrame(rows).to_csv(os.path.join(TAB, "scvi_sensitivity.csv"), index=False)
    print("EXIT 0", flush=True)


if __name__ == "__main__":
    main()
