"""
export_sampled_nuclei.py — the snRNA nuclei behind the supertype geometry
(supertype_pseudobulk.py: up to 1,500 snRNA-only nuclei per neuronal supertype,
same seed), written as one AnnData with raw UMIs, the atlas scVI latent, and
per-nucleus QC and donor covariates. Used to retrain scVI with other
hyperparameters (scvi_sensitivity.py), for donor-split geometries and for the
QC and age analyses of the revision.

Output: data/sc/SEAAD_MTG/sampled_neuronal_nuclei.h5ad
"""
import os, sys
import numpy as np
import pandas as pd
import h5py
import anndata as ad

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from identity_matched_null import load_rna_obs
from identity_structure_test import cat_col, rows_of, RNA
from gse_supertype_mapping import read_rows, genes
from supertype_pseudobulk import PER_ST, SEED

ROOT = os.path.dirname(HERE)
OUT = os.path.join(ROOT, "data", "sc", "SEAAD_MTG", "sampled_neuronal_nuclei.h5ad")
NUM = ["Number of UMIs", "Genes detected", "Fraction mitochondrial UMIs", "Doublet score", "Continuous Pseudo-progression Score",
       "Age at Death", "PMI"]
CAT = ["Subclass", "Sex", "Donor ID", "library_prep", "method"]


def num_col(f, col):
    g = f["obs"][col]
    old_cat = "__categories" in f["obs"] and col in f["obs"]["__categories"]
    if isinstance(g, h5py.Group) or old_cat:                      # categorical (e.g. "90+" ages)
        v = pd.Series(cat_col(f, col)).astype(str).str.replace("+", "", regex=False).str.replace(" years", "", regex=False)
        return pd.to_numeric(v, errors="coerce").to_numpy()
    return np.asarray(g[:], dtype=float)


def main():
    ro = load_rna_obs()
    with h5py.File(RNA, "r") as f:
        ro["subclass"] = cat_col(f, "Subclass")
    neu = ro.cls.isin(["Neuronal: Glutamatergic", "Neuronal: GABAergic"]).to_numpy() & ro.supertype.notna().to_numpy()
    rng = np.random.default_rng(SEED); rows = []
    for st, g in ro[neu].groupby("supertype"):                       # identical sampling to supertype_pseudobulk.py
        ix = g.index.to_numpy(); rows.append(rng.choice(ix, min(len(ix), PER_ST), replace=False))
    rows = np.sort(np.concatenate(rows))
    obs = ro.loc[rows, ["supertype", "subclass", "cls"]].reset_index(drop=True)
    g = genes(RNA)
    with h5py.File(RNA, "r") as f:
        for c in NUM:
            obs[c] = num_col(f, c)[rows]
        for c in CAT:
            obs[c] = np.asarray(cat_col(f, c))[rows]
        X = read_rows(f["layers"]["UMIs"], rows, len(g)).tocsr().astype(np.float32)
        Z = rows_of(f["obsm"]["X_scVI"], rows)
    obs.index = [f"n{r}" for r in rows]; obs["row"] = rows
    A = ad.AnnData(X=X, obs=obs, var=pd.DataFrame(index=g))
    A.obsm["X_scVI_atlas"] = np.asarray(Z, dtype=np.float32)
    A.write_h5ad(OUT, compression="gzip")
    print(f"{A.n_obs} nuclei x {A.n_vars} genes, {obs.supertype.nunique()} supertypes, {obs['Donor ID'].nunique()} donors -> {OUT}")
    print(obs[NUM].describe().T.round(3).to_string())
    print("EXIT 0")


if __name__ == "__main__":
    main()
