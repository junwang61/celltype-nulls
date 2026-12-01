"""
gcea_null_calibration.py — false discoveries of gene-level and category-level
analyses when the phenotype is unrelated to expression.

The analysis of gene_vulnerability_correlates.py is repeated with the real
vulnerability map replaced by random phenotypes: Gaussian random fields on the
supertype geometry (squared-exponential covariance over scVI centroid
distances, length scale = the median distance, which gives Moran's I close to
that of real vulnerability). These phenotypes carry no information about
expression by construction, so every gene or category declared significant at
FDR < 0.05 is a false discovery. For each phenotype and each null, the number of
significant genes and categories is recorded (rank P from N_SUR surrogates,
Benjamini-Hochberg), as in Fulcher et al. (2021) for brain-map transcriptomics.

Output: results/tables/gcea_null_calibration.csv
"""
import os, sys
os.environ.setdefault("OMP_NUM_THREADS", "4")
import numpy as np
import pandas as pd
from scipy import stats
from joblib import Parallel, delayed

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import celltype_nulls as cn
from gene_vulnerability_correlates import gene_sets, rank_center, REELIN_SETS, MIN_DET

ROOT = os.path.dirname(HERE); TAB = os.path.join(ROOT, "results", "tables")
N_PHENO = int(os.environ.get("N_PHENO", "100"))
N_SUR = int(os.environ.get("N_SUR", "10000"))      # as gene_vulnerability_correlates.py
CHUNK = 1000
N_RG = 1000
N_JOBS = int(os.environ.get("N_JOBS", "24"))


def one(seed, L, RY, Mm, groups, D, W, sizes, x=None):
    """x = None: a Gaussian random field drawn with L; otherwise the given phenotype map
    (donor_null_benchmark.py passes donor-permutation null maps)."""
    rng = np.random.default_rng(seed)
    if x is None:
        x = L @ rng.standard_normal(L.shape[0])
    rx = rank_center(x[:, None], 0)[:, 0]; r = rx @ RY; score = r @ Mm - r.mean()
    out = {"seed": seed, "morans_I": cn.morans_i(x, W)}
    # conventional random-gene null for categories
    rg = np.empty((N_RG, len(score)))
    for s_ in np.unique(sizes):
        cols = np.flatnonzero(sizes == s_)
        rg[:, cols] = np.array([r[rng.choice(len(r), s_, replace=False)].mean() - r.mean() for _ in range(N_RG)])[:, None]
    p = 2 * stats.norm.sf(np.abs(score) / rg.std(0))
    out["categories_random_genes"] = int((stats.false_discovery_control(p) < 0.05).sum())
    gens = {"naive": lambda n: cn.naive(x, n, rng), "stratified": lambda n: cn.stratified(x, groups, n, rng),
            "msr": lambda n: cn.MSR(W)(x, n, rng), "variogram": lambda n: cn.Variogram(D)(x, n, rng)}
    for m, gen in gens.items():
        cg = np.zeros(len(r)); cc = np.zeros(len(score))
        for _ in range(N_SUR // CHUNK):                       # same surrogate count as the real analysis
            Rn = rank_center(gen(CHUNK).T, 0).T @ RY
            cg += (np.abs(Rn) >= np.abs(r)[None, :] - 1e-12).sum(0)
            Cn = Rn @ Mm - Rn.mean(1, keepdims=True)
            cc += (np.abs(Cn) >= np.abs(score)[None, :] - 1e-12).sum(0)
        pg = (1 + cg) / (1 + N_SUR); pc = (1 + cc) / (1 + N_SUR)
        out[f"genes_{m}"] = int((stats.false_discovery_control(pg) < 0.05).sum())
        out[f"categories_{m}"] = int((stats.false_discovery_control(pc) < 0.05).sum())
    return out


def main():
    pb = pd.read_parquet(os.path.join(TAB, "supertype_pseudobulk_mtg.parquet"))
    det = pd.read_parquet(os.path.join(TAB, "supertype_detect_frac_mtg.parquet"))
    cent = pd.read_csv(os.path.join(TAB, "supertype_scvi_centroids_mtg.csv"), index_col=0)
    meta = pd.read_csv(os.path.join(TAB, "supertype_meta_mtg.csv")).set_index("supertype")
    sets = gene_sets(); rows = []
    for tag, cls in (("exc", "Neuronal: Glutamatergic"), ("inh", "Neuronal: GABAergic")):
        axis = pd.read_csv(os.path.join(TAB, f"vuln_axis_full_{tag}.csv")).set_index("supertype")
        sts = [s for s in cent.index if meta.loc[s, "class"] == cls and s in axis.index]
        groups = meta.loc[sts, "subclass"].to_numpy()
        genes = det.columns[(det.loc[sts] >= MIN_DET).any(axis=0).to_numpy()]
        RY = rank_center(pb.loc[sts, genes].to_numpy(dtype=float), 0)
        gi = {g: i for i, g in enumerate(genes)}
        cats = {k: [gi[g] for g in v if g in gi] for k, v in sets.items()}
        cats = {k: v for k, v in cats.items() if 10 <= len(v) <= 200 or k.split(": ", 1)[1] in REELIN_SETS}
        Mm = np.zeros((len(genes), len(cats)))
        for j, v in enumerate(cats.values()):
            Mm[v, j] = 1.0 / len(v)
        sizes = np.array([len(v) for v in cats.values()])
        D = cn.distances(cent.loc[sts].to_numpy()); W = cn.knn_graph(D, 5)
        med = np.median(D[np.triu_indices(len(D), 1)])
        L = np.linalg.cholesky(np.exp(-(D / med) ** 2) + 1e-6 * np.eye(len(D)))
        out = Parallel(n_jobs=N_JOBS)(delayed(one)(10_000 * (tag == "inh") + s, L, RY, Mm, groups, D, W, sizes) for s in range(N_PHENO))
        df = pd.DataFrame(out); df["class"] = tag; rows.append(df)
        pd.concat(rows).to_csv(os.path.join(TAB, "gcea_null_calibration.csv"), index=False)
        cols = [c for c in df.columns if c.startswith(("genes_", "categories_"))]
        print(f"[{tag}] mean Moran's I of random phenotypes {df.morans_I.mean():.2f}")
        print("  mean false discoveries:", df[cols].mean().round(1).to_dict())
        print("  fraction of phenotypes with any:", (df[cols] > 0).mean().round(2).to_dict(), flush=True)
    print("EXIT 0", flush=True)


if __name__ == "__main__":
    main()
