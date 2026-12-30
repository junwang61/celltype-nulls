"""
geometry_mismatch.py — calibration when the maps are NOT generated on the
geometry the surrogates are built from (revision: reviewer 2, point 2).

In simulation_celltype_nulls.py both maps are Gaussian fields over the same
scVI centroid distances that the MSR and variogram surrogates use. Here the
maps are generated on other representations of cell-type relatedness, or by
other generating models, and always analysed with the scVI geometry:

  pca         squared-exponential field over distances between the first 20
              principal components of the supertype pseudobulk
  corr        the same over 1 - Pearson correlation of the pseudobulk profiles
  chromatin   the same over distances between supertype centroids of chromVAR
              motif deviations (snATAC nuclei, a different modality; first 20
              principal components of the z-scored centroid matrix)
  taxonomy    block covariance 0.7 within subclass + 0.3 identity (no
              geometry below the subclass)
  sar_chrom   simultaneous autoregressive process (I - 0.8 W)^-1 e on the
              5-nearest-neighbour graph of the chromatin geometry (graph model,
              not a distance kernel)
  scvi        the original generating geometry, for reference

Length scale = median distance of the generating geometry. For each
geometry: x and y independent fields ("sim"), and x = real vulnerability with
y a field ("realx"); 1,000 simulations, 500 surrogates per null; kernel GLS on
the scVI geometry as well.

Outputs: results/tables/geometry_mismatch.csv, supertype_chromvar_centroids_mtg.csv
"""
import os, sys
os.environ.setdefault("OMP_NUM_THREADS", "1"); os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import numpy as np
import pandas as pd
from scipy import stats
from joblib import Parallel, delayed

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import celltype_nulls as cn
import gls_control as gc
from representation_sensitivity import geometry
from vuln_auroc_traceable import ARMS

ROOT = os.path.dirname(HERE); TAB = os.path.join(ROOT, "results", "tables")
N_SIM = int(os.environ.get("N_SIM", "1000")); N_SUR = int(os.environ.get("N_SUR", "500"))
N_JOBS = int(os.environ.get("N_JOBS", "90"))
METHODS = ["naive", "stratified", "fixed_effect", "msr", "variogram"]
GEOMS = ["scvi", "pca", "corr", "chromatin", "taxonomy", "sar_chrom"]


def chromatin_centroids():
    out = []
    for tag, arm in (("exc", "excitatory"), ("inh", "inhibitory")):
        dev = np.load(ARMS[arm]["dev"]); obs = pd.read_csv(ARMS[arm]["obs"])
        assert len(dev) == len(obs), "motif deviations and obs differ in length"
        df = pd.DataFrame(dev).groupby(obs.supertype.to_numpy()).mean()
        df.insert(0, "n_atac_nuclei", obs.supertype.value_counts().reindex(df.index).to_numpy())
        out.append(df)
    C = pd.concat(out); C.columns = ["n_atac_nuclei"] + [f"motif_{i}" for i in range(C.shape[1] - 1)]
    C.to_csv(os.path.join(TAB, "supertype_chromvar_centroids_mtg.csv"))
    return C


def chrom_distance(C, sts):
    M = C.loc[sts].drop(columns="n_atac_nuclei").to_numpy(float)
    Z = (M - M.mean(0)) / (M.std(0) + 1e-12)
    U, S, _ = np.linalg.svd(Z - Z.mean(0), full_matrices=False)
    return cn.distances(U[:, :20] * S[:20])


def psd_factor(K):
    ev, V = np.linalg.eigh(K)
    return V * np.sqrt(np.clip(ev, 0, None))


def generators(name, sts, cent, pb, C, groups):
    n = len(sts)
    if name in ("scvi", "pca", "corr"):
        D, _ = geometry({"scvi": "scvi_k5"}.get(name, name), sts, cent, pb)
    elif name == "chromatin":
        D = chrom_distance(C, sts)
    if name in ("scvi", "pca", "corr", "chromatin"):
        med = np.median(D[np.triu_indices(n, 1)]); return psd_factor(np.exp(-(D / med) ** 2)), D
    if name == "taxonomy":
        B = (groups[:, None] == groups[None, :]).astype(float)
        return psd_factor(0.7 * B + 0.3 * np.eye(n)), None
    if name == "sar_chrom":
        Dc = chrom_distance(C, sts); W = cn.knn_graph(Dc, 5); W = W / W.sum(1, keepdims=True)
        A = np.linalg.inv(np.eye(n) - 0.8 * W); return psd_factor(A @ A.T), Dc


def one(seed, kind, geom, L, x_real, groups, D, W, M):
    rng = np.random.default_rng(seed)
    y = L @ rng.standard_normal(L.shape[0])
    x = x_real if kind == "realx" else L @ rng.standard_normal(L.shape[0])
    res = cn.corr_test(x, y, groups, {"msr": cn.MSR(W), "variogram": cn.Variogram(D)}, n=N_SUR, rng=rng, methods=METHODS)
    g = gc.gls_all(M, x, y)
    res.update({"P_gls_kernel": g["P_gls_kernel"], "kind": kind, "geometry": geom,
                "morans_I_x": cn.morans_i(x, W), "morans_I_y": cn.morans_i(y, W)})
    return res


def main():
    cent = pd.read_csv(os.path.join(TAB, "supertype_scvi_centroids_mtg.csv"), index_col=0)
    meta = pd.read_csv(os.path.join(TAB, "supertype_meta_mtg.csv")).set_index("supertype")
    pb = pd.read_parquet(os.path.join(TAB, "supertype_pseudobulk_mtg.parquet"))
    C = chromatin_centroids(); rows, info = [], []
    for tag, cls in (("exc", "Neuronal: Glutamatergic"), ("inh", "Neuronal: GABAergic")):
        axis = pd.read_csv(os.path.join(TAB, f"vuln_axis_full_{tag}.csv")).set_index("supertype")
        sts = [s for s in cent.index if meta.loc[s, "class"] == cls and s in axis.index]
        assert all(s in C.index for s in sts), "chromatin centroid missing for a supertype"
        groups = meta.loc[sts, "subclass"].to_numpy(); x_real = axis.loc[sts, "rho_within_class"].to_numpy()
        D = cn.distances(cent.loc[sts].to_numpy()); W = cn.knn_graph(D, 5); M = gc.models(D, groups)
        iu = np.triu_indices(len(sts), 1)
        for gi, geom in enumerate(GEOMS):
            L, Dg = generators(geom, sts, cent, pb, C, groups)
            mantel = float(stats.spearmanr(Dg[iu], D[iu])[0]) if Dg is not None else np.nan
            jobs = [(70_000_000 + 1_000_000 * gi + 100_000 * k + s, kind) for k, kind in enumerate(("sim", "realx")) for s in range(N_SIM)]
            out = Parallel(n_jobs=N_JOBS, batch_size=8)(delayed(one)(sd, kind, geom, L, x_real, groups, D, W, M) for sd, kind in jobs)
            df = pd.DataFrame(out); df["class"] = tag; df["mantel_with_scvi"] = mantel; rows.append(df)
            pd.concat(rows).to_csv(os.path.join(TAB, "geometry_mismatch.csv"), index=False)
            s = df.groupby("kind").agg(I=("morans_I_y", "mean"), **{m: (f"P_{m}", lambda v: float(np.mean(v <= 0.05)))
                                                                    for m in METHODS + ["gls_kernel"]})
            print(f"[{tag}] {geom} (Mantel rho with scVI distances {mantel:.2f})\n{s.round(3).to_string()}", flush=True)
    print("EXIT 0", flush=True)


if __name__ == "__main__":
    main()
