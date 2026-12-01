"""
representation_sensitivity.py — do the conclusions depend on how cell-type
relatedness is represented?

Representations of the supertype geometry (SEA-AD MTG):
  scvi_k5    scVI centroids, 5-nearest-neighbour graph (the primary analysis)
  scvi_k3    the same, k = 3
  scvi_k10   the same, k = 10
  pca        20 principal components of the supertype pseudobulk (2,000 most
             variable genes across supertypes, z-scored), k = 5
  corr       1 - Pearson correlation of the same pseudobulk profiles, k = 5

For each: Moran's I of vulnerability (class-level and subclass-preserving nulls);
type I error of naive permutation, MSR and variogram surrogates for independent
Gaussian fields on that geometry (length scale = median distance); the two
cell-type associations of the paper (excitatory soma size, inhibitory depth)
under MSR and variogram nulls; and the number of genes associated with
vulnerability under variogram surrogates.

Output: results/tables/representation_sensitivity.csv
"""
import os, sys
os.environ.setdefault("OMP_NUM_THREADS", "4")
import numpy as np
import pandas as pd
from scipy import stats
from joblib import Parallel, delayed

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import celltype_nulls as cn
from gene_vulnerability_correlates import rank_center

ROOT = os.path.dirname(HERE); TAB = os.path.join(ROOT, "results", "tables")
N_SUR, N_SIM, N_SIM_SUR, SEED = 10000, 500, 500, 0


def geometry(name, sts, cent, pb):
    if name.startswith("scvi"):
        D = cn.distances(cent.loc[sts].to_numpy()); k = int(name.split("_k")[1])
    else:
        P = pb.loc[sts]; v = P.var(0); P = P.loc[:, v.sort_values(ascending=False).index[:2000]]
        Zs = ((P - P.mean()) / P.std().replace(0, np.nan)).fillna(0).to_numpy()
        if name == "pca":
            U, S, Vt = np.linalg.svd(Zs - Zs.mean(0), full_matrices=False)
            D = cn.distances(U[:, :20] * S[:20])
        else:
            D = np.clip(1 - np.corrcoef(Zs), 0, None)
        k = 5
    return D, cn.knn_graph(D, k)


def main():
    cent = pd.read_csv(os.path.join(TAB, "supertype_scvi_centroids_mtg.csv"), index_col=0)
    meta = pd.read_csv(os.path.join(TAB, "supertype_meta_mtg.csv")).set_index("supertype")
    pb = pd.read_parquet(os.path.join(TAB, "supertype_pseudobulk_mtg.parquet"))
    det = pd.read_parquet(os.path.join(TAB, "supertype_detect_frac_mtg.parquet"))
    mer = pd.read_csv(os.path.join(TAB, "merfish_supertype_summary.csv")).set_index("supertype")
    rows = []
    for tag, cls in (("exc", "Neuronal: Glutamatergic"), ("inh", "Neuronal: GABAergic")):
        axis = pd.read_csv(os.path.join(TAB, f"vuln_axis_full_{tag}.csv")).set_index("supertype")
        sts = [s for s in cent.index if meta.loc[s, "class"] == cls and s in axis.index and s in mer.index]
        x = axis.loc[sts, "rho_within_class"].to_numpy(); groups = meta.loc[sts, "subclass"].to_numpy()
        genes = det.columns[(det.loc[sts] >= 0.10).any(axis=0).to_numpy()]
        RY = rank_center(pb.loc[sts, genes].to_numpy(dtype=float), 0)
        prop = {"exc": ("volume_section_z", mer.loc[sts, "volume_z_median"].to_numpy()),
                "inh": ("depth", mer.loc[sts, "depth_median"].to_numpy())}[tag]
        for name in ("scvi_k5", "scvi_k3", "scvi_k10", "pca", "corr"):
            D, W = geometry(name, sts, cent, pb)
            rng = np.random.default_rng(SEED)
            I = cn.morans_i(x, W)
            nc = np.array([cn.morans_i(p, W) for p in cn.naive(x, 5000, rng)])
            ns = np.array([cn.morans_i(p, W) for p in cn.stratified(x, groups, 5000, rng)])
            rec = {"class": tag, "representation": name, "morans_I": I,
                   "P_class": (1 + np.sum(nc >= I)) / 5001, "null_subclass_mean": ns.mean(), "P_subclass": (1 + np.sum(ns >= I)) / 5001}
            med = np.median(D[np.triu_indices(len(D), 1)])
            ev, V = np.linalg.eigh(np.exp(-(D / med) ** 2))      # nearest PSD factor: the correlation
            L = V * np.sqrt(np.clip(ev, 0, None))                 # distance is not Euclidean
            def one(seed):
                r_ = np.random.default_rng(seed)
                a, b = L @ r_.standard_normal(len(D)), L @ r_.standard_normal(len(D))
                o = cn.corr_test(a, b, groups, {"msr": cn.MSR(W), "variogram": cn.Variogram(D)}, n=N_SIM_SUR, rng=r_,
                                 methods=("naive", "msr", "variogram"))
                o["I"] = cn.morans_i(b, W); return o
            sim = pd.DataFrame(Parallel(n_jobs=48)(delayed(one)(s) for s in range(N_SIM)))
            rec["sim_moran"] = sim.I.mean()
            for m in ("naive", "msr", "variogram"):
                rec[f"sim_typeI_{m}"] = float(np.mean(sim[f"P_{m}"] <= 0.05))
            t = cn.corr_test(x, prop[1], groups, {"msr": cn.MSR(W), "variogram": cn.Variogram(D)}, n=N_SUR,
                             rng=np.random.default_rng(SEED), methods=("naive", "msr", "variogram"))
            rec.update({"assoc": prop[0], "assoc_r": t["r"], "assoc_P_naive": t["P_naive"], "assoc_P_msr": t["P_msr"], "assoc_P_variogram": t["P_variogram"]})
            r = rank_center(x[:, None], 0)[:, 0] @ RY; cnt = np.zeros(len(r)); gen = cn.Variogram(D); rng = np.random.default_rng(SEED)
            for _ in range(N_SUR // 1000):
                Rn = rank_center(gen(x, 1000, rng).T, 0).T @ RY
                cnt += (np.abs(Rn) >= np.abs(r)[None, :] - 1e-12).sum(0)
            rec["genes_variogram_q05"] = int((stats.false_discovery_control((1 + cnt) / (1 + N_SUR)) < 0.05).sum())
            rows.append(rec); print("   ", {k: (round(v, 4) if isinstance(v, float) else v) for k, v in rec.items()}, flush=True)
            pd.DataFrame(rows).to_csv(os.path.join(TAB, "representation_sensitivity.csv"), index=False)
    print("EXIT 0", flush=True)


if __name__ == "__main__":
    main()
