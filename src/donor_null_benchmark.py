"""
donor_null_benchmark.py — a model-free benchmark of calibration (revision:
reviewer 2, point 2; reviewer 1, point 2).

Null vulnerability maps are obtained without any generative model of cell-type
maps: pseudo-progression is permuted across the 84 donors and every
supertype's Spearman rho is recomputed (vulnerability_robustness.py, 1,000
permutations). The maps keep everything about how vulnerability is estimated —
compositional closure, abundance-dependent noise, the covariance of supertypes
measured in the same donors — but are unrelated to pathology, so any
association with a real cell-type property is a false positive.

Part 1 (all 1,000 null maps): association with real cell-type maps — MERFISH soma
volume (section z) and depth, transcriptional complexity (mean detection
fraction) and 20 randomly drawn expressed genes — under naive permutation,
within-subclass permutation, subclass fixed effects, MSR and variogram
surrogates (500 each) and kernel GLS.

Part 2 (first 100 null maps): the transcriptome-wide analysis of
gcea_null_calibration.py (10,000 surrogates): false genes and categories.

Outputs: results/tables/donor_null_benchmark.csv, donor_null_transcriptome.csv
"""
import os, sys
os.environ.setdefault("OMP_NUM_THREADS", "1"); os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import numpy as np
import pandas as pd
from joblib import Parallel, delayed

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import celltype_nulls as cn
import gls_control as gc
from gene_vulnerability_correlates import gene_sets, rank_center, REELIN_SETS, MIN_DET
import gcea_null_calibration as gnc

ROOT = os.path.dirname(HERE); TAB = os.path.join(ROOT, "results", "tables")
N_SUR = int(os.environ.get("N_SUR", "500")); N_TW = int(os.environ.get("N_TW", "100"))
N_JOBS = int(os.environ.get("N_JOBS", "60")); N_GENES = 20; SEED = 0
PARTS = os.environ.get("PARTS", "12")


def one(i, x, Y, names, groups, D, W, M):
    rng = np.random.default_rng(90_000_000 + i)
    out = []
    S = {"naive": cn.naive(x, N_SUR, rng), "stratified": cn.stratified(x, groups, N_SUR, rng),
         "msr": cn.MSR(W)(x, N_SUR, rng), "variogram": cn.Variogram(D)(x, N_SUR, rng)}
    xr = cn.residualise(x, groups); Sfe = cn.naive(xr, N_SUR, rng)
    for j, nm in enumerate(names):
        y = Y[:, j]; r = cn.spearman_rows(x, y)[0]
        rec = {"map": i, "target": nm, "r": float(r), "morans_I_x": cn.morans_i(x, W), "morans_I_y": cn.morans_i(y, W)}
        for m, Sx in S.items():
            rec[f"P_{m}"] = cn.p_two_sided(r, cn.spearman_rows(Sx, y))
        yr = cn.residualise(y, groups); rr = cn.spearman_rows(xr, yr)[0]
        rec["P_fixed_effect"] = cn.p_two_sided(rr, cn.spearman_rows(Sfe, yr))
        rec["P_gls_kernel"] = gc.gls_all(M, x, y)["P_gls_kernel"]
        out.append(rec)
    return out


def main():
    cent = pd.read_csv(os.path.join(TAB, "supertype_scvi_centroids_mtg.csv"), index_col=0)
    meta = pd.read_csv(os.path.join(TAB, "supertype_meta_mtg.csv")).set_index("supertype")
    mer = pd.read_csv(os.path.join(TAB, "merfish_supertype_summary.csv")).set_index("supertype")
    pb = pd.read_parquet(os.path.join(TAB, "supertype_pseudobulk_mtg.parquet"))
    det = pd.read_parquet(os.path.join(TAB, "supertype_detect_frac_mtg.parquet"))
    sets = gene_sets(); bench, tw = [], []
    for tag, cls in (("exc", "Neuronal: Glutamatergic"), ("inh", "Neuronal: GABAergic")):
        maps = pd.read_parquet(os.path.join(TAB, f"vulnerability_donor_null_maps_{tag}.parquet"))
        sts = list(maps.columns); X = maps.to_numpy(float)
        assert all(s in mer.index for s in sts)
        groups = meta.loc[sts, "subclass"].to_numpy(); D = cn.distances(cent.loc[sts].to_numpy()); W = cn.knn_graph(D, 5)
        genes = det.columns[(det.loc[sts] >= MIN_DET).any(axis=0).to_numpy()]
        if "1" in PARTS:
            pick = np.random.default_rng(SEED).choice(len(genes), N_GENES, replace=False)
            names = ["soma_volume", "depth", "detection"] + [f"gene:{g}" for g in genes[pick]]
            Y = np.column_stack([mer.loc[sts, "volume_z_median"], mer.loc[sts, "depth_median"], det.loc[sts].mean(1)]
                                + [pb.loc[sts, g] for g in genes[pick]]).astype(float)
            M = gc.models(D, groups)
            out = Parallel(n_jobs=N_JOBS, batch_size=4)(delayed(one)(i, X[i], Y, names, groups, D, W, M) for i in range(len(X)))
            df = pd.DataFrame([r for o in out for r in o]); df["class"] = tag; bench.append(df)
            pd.concat(bench).to_csv(os.path.join(TAB, "donor_null_benchmark.csv"), index=False)
            pc = [c for c in df.columns if c.startswith("P_")]
            print(f"[{tag}] null-map Moran's I: mean {df.groupby('map').morans_I_x.first().mean():.3f}", flush=True)
            print(df[pc].agg(lambda v: float(np.mean(v <= 0.05))).round(3).to_string(), flush=True)
        if "2" in PARTS:
            RY = rank_center(pb.loc[sts, genes].to_numpy(dtype=float), 0)
            gi = {g: k for k, g in enumerate(genes)}
            cats = {k: [gi[g] for g in v if g in gi] for k, v in sets.items()}
            cats = {k: v for k, v in cats.items() if 10 <= len(v) <= 200 or k.split(": ", 1)[1] in REELIN_SETS}
            Mm = np.zeros((len(genes), len(cats)))
            for j, v in enumerate(cats.values()):
                Mm[v, j] = 1.0 / len(v)
            sizes = np.array([len(v) for v in cats.values()])
            out = Parallel(n_jobs=min(N_JOBS, 25))(delayed(gnc.one)(80_000_000 + 10_000 * (tag == "inh") + i, None, RY, Mm, groups, D, W, sizes, x=X[i])
                                                  for i in range(N_TW))
            t = pd.DataFrame(out); t["class"] = tag; tw.append(t)
            pd.concat(tw).to_csv(os.path.join(TAB, "donor_null_transcriptome.csv"), index=False)
            print(f"[{tag}] transcriptome-wide mean false discoveries:", t.filter(regex="^(genes|categories)_").mean().round(2).to_dict(), flush=True)
    print("EXIT 0", flush=True)


if __name__ == "__main__":
    main()
