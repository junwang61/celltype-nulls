"""The worked example regenerates the manuscript's simulated datasets (same seeds):
Spearman r of the first five simulations of every setting must match exactly."""
import os, sys
import numpy as np, pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, "..", "src"))
import celltype_nulls as cn

DATA = os.path.join(HERE, "..", "example_data")
SCALES = [0.0, 0.5, 0.75, 1.0, 1.5, 2.0]


def test_seeds_reproduce_manuscript_simulations():
    cent = pd.read_csv(os.path.join(DATA, "supertype_scvi_centroids_mtg.csv"), index_col=0)
    meta = pd.read_csv(os.path.join(DATA, "supertype_meta_mtg.csv")).set_index("supertype")
    ref = pd.read_csv(os.path.join(DATA, "simulation_reference_r.csv"))
    for tag, cls in (("exc", "Neuronal: Glutamatergic"), ("inh", "Neuronal: GABAergic")):
        axis = pd.read_csv(os.path.join(DATA, f"vuln_axis_full_{tag}.csv")).set_index("supertype")
        sts = [s for s in cent.index if meta.loc[s, "class"] == cls and s in axis.index]
        D = cn.distances(cent.loc[sts].to_numpy()); med = np.median(D[np.triu_indices(len(D), 1)])
        x_real = axis.loc[sts, "rho_within_class"].to_numpy()
        for _, r in ref[ref["class"] == tag].iterrows():
            K = np.eye(len(D)) if r.scale == 0 else np.exp(-(D / (r.scale * med)) ** 2)
            L = np.linalg.cholesky(K + 1e-6 * np.eye(len(D))); rng = np.random.default_rng(int(r.seed))
            if r.kind == "sim":
                x, y = L @ rng.standard_normal(len(D)), L @ rng.standard_normal(len(D))
            else:
                x, y = x_real, L @ rng.standard_normal(len(D))
            assert abs(cn.spearman_rows(x, y)[0] - r.r) < 1e-9


if __name__ == "__main__":
    test_seeds_reproduce_manuscript_simulations(); print("PASS: simulated datasets reproduced")
