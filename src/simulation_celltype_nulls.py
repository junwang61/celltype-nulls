"""
simulation_celltype_nulls.py — type I error and power of the cell-type map
correspondence tests in celltype_nulls.py, on the real supertype graphs.

Ground truth is simulated on the real geometry: the scVI centroids of the 42
excitatory and 67 inhibitory MTG supertypes (supertype_pseudobulk.py). Maps are
Gaussian random fields with squared-exponential covariance exp(-(D / l)^2) over
the centroid distances D; l sets the autocorrelation, from none (independent
values) to beyond that of real vulnerability (Moran's I up to about 0.5-0.6). For each l:

  type I (both simulated)   x and y independent fields
  type I (real x)           x = the observed vulnerability map, y a field
  power                     y = b * z(x) + sqrt(1 - b^2) * field, x a field

Each simulated pair is tested with every null (N_SUR surrogates). Moran's I of
the simulated maps is recorded so that results can be read against the
autocorrelation of real vulnerability (I = 0.38 excitatory, 0.50 inhibitory).

Output: results/tables/simulation_celltype_nulls.csv
"""
import os, sys
os.environ.setdefault("OMP_NUM_THREADS", "1"); os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import numpy as np
import pandas as pd
from joblib import Parallel, delayed

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import celltype_nulls as cn

TAB = os.path.join(os.path.dirname(HERE), "results", "tables")
N_SIM = int(os.environ.get("N_SIM", "1000"))
N_SUR = int(os.environ.get("N_SUR", "500"))
SCALES = [0.0, 0.5, 0.75, 1.0, 1.5, 2.0]     # l as a multiple of the median centroid distance
BETAS = [0.2, 0.3, 0.4, 0.5]
N_JOBS = int(os.environ.get("N_JOBS", "96"))
METHODS = ["naive", "stratified", "fixed_effect", "msr", "variogram"]


def field(L, rng):
    return L @ rng.standard_normal(L.shape[0])


def one(seed, kind, scale, beta, L, x_real, groups, D, W):
    rng = np.random.default_rng(seed)
    gens = {"msr": cn.MSR(W), "variogram": cn.Variogram(D)}
    if kind == "typeI_sim":
        x, y = field(L, rng), field(L, rng)
    elif kind == "typeI_realx":
        x, y = x_real, field(L, rng)
    else:
        x = field(L, rng); z = (x - x.mean()) / x.std()
        e = field(L, rng); e = (e - e.mean()) / e.std()
        y = beta * z + np.sqrt(1 - beta ** 2) * e
    res = cn.corr_test(x, y, groups, gens, n=N_SUR, rng=rng, methods=METHODS)
    res.update({"kind": kind, "scale": scale, "beta": beta, "morans_I_x": cn.morans_i(x, W), "morans_I_y": cn.morans_i(y, W)})
    return res


def main():
    cent = pd.read_csv(os.path.join(TAB, "supertype_scvi_centroids_mtg.csv"), index_col=0)
    meta = pd.read_csv(os.path.join(TAB, "supertype_meta_mtg.csv")).set_index("supertype")
    rows = []
    for tag, cls in (("exc", "Neuronal: Glutamatergic"), ("inh", "Neuronal: GABAergic")):
        axis = pd.read_csv(os.path.join(TAB, f"vuln_axis_full_{tag}.csv")).set_index("supertype")
        sts = [s for s in cent.index if meta.loc[s, "class"] == cls and s in axis.index]
        C = cent.loc[sts].to_numpy(); D = cn.distances(C); W = cn.knn_graph(D, 5)
        groups = meta.loc[sts, "subclass"].to_numpy(); x_real = axis.loc[sts, "rho_within_class"].to_numpy()
        med = np.median(D[np.triu_indices(len(D), 1)])
        jobs = []
        for scale in SCALES:
            K = np.eye(len(D)) if scale == 0 else np.exp(-(D / (scale * med)) ** 2)
            L = np.linalg.cholesky(K + 1e-6 * np.eye(len(D)))
            for kind in ("typeI_sim", "typeI_realx"):
                jobs += [(1_000_000 * SCALES.index(scale) + 10_000 * ("typeI_sim", "typeI_realx").index(kind) + s, kind, scale, np.nan, L)
                         for s in range(N_SIM)]
            if scale in (1.0, 1.5):
                for b in BETAS:
                    jobs += [(5_000_000 + 1_000_000 * SCALES.index(scale) + 10_000 * BETAS.index(b) + s, "power", scale, b, L)
                             for s in range(N_SIM)]
        print(f"[{tag}] n = {len(sts)} supertypes, {len(jobs)} simulations", flush=True)
        out = Parallel(n_jobs=N_JOBS, batch_size=8)(delayed(one)(sd, k, sc, b, L, x_real, groups, D, W) for sd, k, sc, b, L in jobs)
        df = pd.DataFrame(out); df["class"] = tag
        rows.append(df)
        pd.concat(rows).to_csv(os.path.join(TAB, "simulation_celltype_nulls.csv"), index=False)
        s = df.groupby(["kind", "scale", "beta"], dropna=False).agg(
            I=("morans_I_y", "mean"), **{m: (f"P_{m}", lambda v: float(np.mean(v <= 0.05))) for m in METHODS})
        print(s.round(3).to_string(), flush=True)
    print("EXIT 0", flush=True)


if __name__ == "__main__":
    main()
