"""
reproduce_fig3bc.py — worked example: type I error of five tests of correlation
between two cell-type maps, simulated on the real SEA-AD MTG supertype
geometry (manuscript Fig. 3b, c).

Needs only the small tables in example_data/ (supertype scVI centroids, subclass
labels, the MTG snATAC vulnerability maps) and celltype_nulls.py.

For each class and each length scale l (0, 0.5, 0.75, 1, 1.5, 2 x the median
centroid distance), pairs of independent Gaussian random fields with covariance
exp(-(D / l)^2) are drawn on the centroids ("sim"), or x is the real
vulnerability map and y a field ("realx"), and their Spearman correlation is
tested with naive permutation, within-subclass permutation, subclass fixed
effects, Moran spectral randomisation and variogram-matched surrogates.

Defaults run in a few minutes (200 simulations, 200 surrogates); --n-sim 1000
--n-sur 500 reproduces the manuscript's settings and random seeds exactly
(simulation_celltype_nulls.py).

  python examples/reproduce_fig3bc.py [--n-sim 200] [--n-sur 200] [--jobs 8] [--out fig3bc]
"""
import os, sys, argparse
os.environ.setdefault("OMP_NUM_THREADS", "1"); os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import numpy as np
import pandas as pd
from joblib import Parallel, delayed

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, "..", "src"))
import celltype_nulls as cn

DATA = os.path.join(HERE, "..", "example_data")
SCALES = [0.0, 0.5, 0.75, 1.0, 1.5, 2.0]
METHODS = ["naive", "stratified", "fixed_effect", "msr", "variogram"]
LABELS = {"naive": "Naive", "stratified": "Within subclass", "fixed_effect": "Fixed effects", "msr": "MSR", "variogram": "Variogram"}


def one(seed, kind, L, x_real, groups, D, W, n_sur):
    rng = np.random.default_rng(seed)
    if kind == "sim":
        x, y = L @ rng.standard_normal(len(D)), L @ rng.standard_normal(len(D))
    else:
        x, y = x_real, L @ rng.standard_normal(len(D))
    res = cn.corr_test(x, y, groups, {"msr": cn.MSR(W), "variogram": cn.Variogram(D)}, n=n_sur, rng=rng, methods=METHODS)
    res.update({"kind": kind, "morans_I_y": cn.morans_i(y, W)})
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-sim", type=int, default=200); ap.add_argument("--n-sur", type=int, default=200)
    ap.add_argument("--jobs", type=int, default=8); ap.add_argument("--out", default="fig3bc")
    a = ap.parse_args()
    cent = pd.read_csv(os.path.join(DATA, "supertype_scvi_centroids_mtg.csv"), index_col=0)
    meta = pd.read_csv(os.path.join(DATA, "supertype_meta_mtg.csv")).set_index("supertype")
    rows = []
    for tag, cls in (("exc", "Neuronal: Glutamatergic"), ("inh", "Neuronal: GABAergic")):
        axis = pd.read_csv(os.path.join(DATA, f"vuln_axis_full_{tag}.csv")).set_index("supertype")
        sts = [s for s in cent.index if meta.loc[s, "class"] == cls and s in axis.index]
        D = cn.distances(cent.loc[sts].to_numpy()); W = cn.knn_graph(D, 5)
        groups = meta.loc[sts, "subclass"].to_numpy(); x_real = axis.loc[sts, "rho_within_class"].to_numpy()
        med = np.median(D[np.triu_indices(len(D), 1)])
        print(f"[{tag}] {len(sts)} supertypes; Moran's I of real vulnerability = {cn.morans_i(x_real, W):.2f}", flush=True)
        for scale in SCALES:
            K = np.eye(len(D)) if scale == 0 else np.exp(-(D / (scale * med)) ** 2)
            L = np.linalg.cholesky(K + 1e-6 * np.eye(len(D)))
            for k, kind in enumerate(("sim", "realx")):           # seeds as in simulation_celltype_nulls.py
                seeds = [1_000_000 * SCALES.index(scale) + 10_000 * k + s for s in range(a.n_sim)]
                out = Parallel(n_jobs=a.jobs)(delayed(one)(sd, kind, L, x_real, groups, D, W, a.n_sur) for sd in seeds)
                df = pd.DataFrame(out); df["class"] = tag; df["scale"] = scale; rows.append(df)
    S = pd.concat(rows); S.to_csv(f"{a.out}_simulations.csv", index=False)
    summ = S.groupby(["class", "kind", "scale"]).agg(I=("morans_I_y", "mean"),
                                                     **{m: (f"P_{m}", lambda v: float(np.mean(v <= 0.05))) for m in METHODS}).reset_index()
    summ.to_csv(f"{a.out}_summary.csv", index=False)
    print(summ.round(3).to_string(index=False))
    try:
        import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
        fig, axes = plt.subplots(1, 2, figsize=(8, 3.2), sharey=True)
        for ax, tag in zip(axes, ("exc", "inh")):
            for m in METHODS:
                for kind, ls in (("sim", "-"), ("realx", "--")):
                    d = summ[(summ["class"] == tag) & (summ.kind == kind)]
                    ax.plot(d.I, d[m], ls, marker="o", ms=3, label=LABELS[m] if kind == "sim" else None)
            ax.axhline(0.05, color="k", lw=0.6, ls=":"); ax.set_xlabel("Moran's I of simulated maps")
            ax.set_title("Excitatory" if tag == "exc" else "Inhibitory")
        axes[0].set_ylabel("False-positive rate at 0.05"); axes[0].legend(fontsize=7, frameon=False)
        fig.tight_layout(); fig.savefig(f"{a.out}.png", dpi=150)
        print(f"wrote {a.out}.png, {a.out}_summary.csv, {a.out}_simulations.csv")
    except ImportError:
        print(f"matplotlib not available; wrote {a.out}_summary.csv")


if __name__ == "__main__":
    main()
