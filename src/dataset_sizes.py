"""
dataset_sizes.py — sizes of the public datasets quoted in Methods ("Data"),
read from the obs/obsm metadata of the downloaded files (no matrices loaded).

Output: results/tables/dataset_sizes.csv (item, value, file)
"""
import os
import h5py
import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); TAB = os.path.join(ROOT, "results", "tables")
RAW = os.path.join(ROOT, "data", "sc_raw")
FILES = {"atac": os.path.join(RAW, "SEAAD_MTG", "MTG_ATAC_final.h5ad"), "rna": os.path.join(RAW, "SEAAD_MTG", "MTG_RNA_final.h5ad"),
         "merfish": os.path.join(RAW, "SEAAD_MTG_MERFISH", "SEAAD_MTG_MERFISH.2024-12-11.h5ad")}


def n_obs(h):
    o = h["obs"]; return len(o[o.attrs["_index"]])


def n_levels(h, col):
    x = h["obs"][col]
    return len(x["categories"]) if isinstance(x, h5py.Group) else len(np.unique(x[:]))


def main():
    rows = []
    with h5py.File(FILES["atac"], "r") as h:
        rows += [("snATAC nuclei", n_obs(h), "atac"), ("snATAC donors", n_levels(h, "Donor ID"), "atac")]
    with h5py.File(FILES["rna"], "r") as h:
        rows += [("snRNA nuclei", n_obs(h), "rna"), ("snRNA scVI latent dimensions", h["obsm"]["X_scVI"].shape[1], "rna")]
    with h5py.File(FILES["merfish"], "r") as h:
        rows += [("MERFISH cells", n_obs(h), "merfish"), ("MERFISH donors", n_levels(h, "Donor ID"), "merfish"),
                 ("MERFISH sections", n_levels(h, "Section"), "merfish")]
    motifs = pd.read_csv(os.path.join(ROOT, "data", "sc", "SEAAD_MTG", "motif_names.csv"))
    rows.append(("JASPAR motifs scored", len(motifs), "motif_names.csv"))
    out = pd.DataFrame(rows, columns=["item", "value", "file"])
    out["file"] = out.file.map(lambda f: os.path.basename(FILES[f]) if f in FILES else f)
    out.to_csv(os.path.join(TAB, "dataset_sizes.csv"), index=False); print(out.to_string(index=False))


if __name__ == "__main__":
    main()
