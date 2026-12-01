"""
atlas_embedding.py — the SEA-AD atlas UMAP of every MTG snATAC nucleus
(obsm['X_umap'] of MTG_ATAC_final.h5ad, computed by the atlas authors on the
MultiVI latent space), with class, subclass and supertype, for Fig. 1.

Nothing is recomputed: coordinates and labels are the atlas's own.

Output: results/tables/atlas_umap_mtg_atac.csv.gz
"""
import os, sys
import numpy as np
import pandas as pd
import h5py

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
ROOT = os.path.dirname(HERE)
H5 = os.path.join(ROOT, "data", "sc_raw", "SEAAD_MTG", "MTG_ATAC_final.h5ad")
OUT = os.path.join(ROOT, "results", "tables", "atlas_umap_mtg_atac.csv.gz")


def cat(f, col):
    g = f["obs"][col]
    if isinstance(g, h5py.Group):                     # anndata >= 0.8 categorical
        cats = g["categories"][:].astype(str); codes = g["codes"][:]
        return np.where(codes >= 0, cats[np.clip(codes, 0, None)], None)
    return g[:].astype(str)


def main():
    with h5py.File(H5, "r") as f:
        um = f["obsm"]["X_umap"][:]
        cols = [c for c in ["Class", "Subclass", "Supertype", "Donor ID"] if c in f["obs"]]
        d = pd.DataFrame({c.lower().replace(" ", "_"): cat(f, c) for c in cols})
    d["umap1"], d["umap2"] = um[:, 0].astype("float32"), um[:, 1].astype("float32")
    d.to_csv(OUT, index=False)
    print(d.shape, d["class"].value_counts().to_dict())


if __name__ == "__main__":
    main()
