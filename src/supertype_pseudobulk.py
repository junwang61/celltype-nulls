"""
supertype_pseudobulk.py — per-supertype mean expression of every gene, from the
SEA-AD MTG snRNA-only nuclei (10x v3/v3.1; multiome nuclei excluded).

Up to PER_ST nuclei per neuronal supertype (fixed seed), raw UMIs normalised to
counts per 10,000 and log1p-transformed; the supertype value is the mean over
its nuclei, plus the fraction of nuclei with any count. Also the scVI centroid
of each supertype over the same nuclei, which defines the supertype graph.

Output: results/tables/supertype_pseudobulk_mtg.parquet  (supertype x gene, mean log1p CP10k)
        results/tables/supertype_detect_frac_mtg.parquet  (fraction of nuclei detecting the gene)
        results/tables/supertype_meta_mtg.csv            (class, subclass, n nuclei)
        results/tables/supertype_scvi_centroids_mtg.csv  (20-d scVI centroid)
"""
import os, sys
import numpy as np
import pandas as pd
import h5py

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from identity_matched_null import load_rna_obs
from identity_structure_test import cat_col, rows_of, RNA, TAB
from gse_supertype_mapping import read_rows, lognorm, genes

PER_ST, SEED = 1500, 0


def main():
    ro = load_rna_obs()
    with h5py.File(RNA, "r") as f:
        ro["subclass"] = cat_col(f, "Subclass")
    neu = ro.cls.isin(["Neuronal: Glutamatergic", "Neuronal: GABAergic"]).to_numpy() & ro.supertype.notna().to_numpy()
    rng = np.random.default_rng(SEED); rows = []
    for st, g in ro[neu].groupby("supertype"):
        ix = g.index.to_numpy(); rows.append(rng.choice(ix, min(len(ix), PER_ST), replace=False))
    rows = np.sort(np.concatenate(rows)); meta = ro.loc[rows, ["supertype", "subclass", "cls"]].reset_index(drop=True)
    print(f"{len(rows)} nuclei, {meta.supertype.nunique()} supertypes", flush=True)
    g = genes(RNA)
    with h5py.File(RNA, "r") as f:
        M = lognorm(read_rows(f["layers"]["UMIs"], rows, len(g))).tocsr()
        Z = rows_of(f["obsm"]["X_scVI"], rows)
    sts = sorted(meta.supertype.unique())
    mean, frac, cent, info = [], [], [], []
    for st in sts:
        m = (meta.supertype == st).to_numpy(); sub = M[m]
        mean.append(np.asarray(sub.mean(0)).ravel()); frac.append(np.asarray((sub > 0).mean(0)).ravel())
        cent.append(Z[m].mean(0))
        info.append({"supertype": st, "subclass": meta.subclass[m].iloc[0], "class": meta.cls[m].iloc[0], "n_nuclei": int(m.sum())})
    keep = np.asarray((np.array(frac) >= 0.05).any(0)).ravel()           # detected in >= 5% of some supertype's nuclei
    pd.DataFrame(np.array(mean)[:, keep], index=sts, columns=g[keep]).astype("float32").to_parquet(os.path.join(TAB, "supertype_pseudobulk_mtg.parquet"))
    pd.DataFrame(np.array(frac)[:, keep], index=sts, columns=g[keep]).astype("float32").to_parquet(os.path.join(TAB, "supertype_detect_frac_mtg.parquet"))
    pd.DataFrame(info).to_csv(os.path.join(TAB, "supertype_meta_mtg.csv"), index=False)
    pd.DataFrame(np.array(cent), index=sts, columns=[f"scvi_{i}" for i in range(Z.shape[1])]).to_csv(os.path.join(TAB, "supertype_scvi_centroids_mtg.csv"))
    print(f"genes kept {keep.sum()} of {len(g)}", flush=True)
    print("EXIT 0", flush=True)


if __name__ == "__main__":
    main()
