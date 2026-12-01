"""
inh_chromvar.py — chromVAR TF motif activity for SEA-AD MTG INHIBITORY
(GABAergic) nuclei. Deliberately a mirror of seaad_chromvar.py so the
inhibitory arm is protocol-identical to the published excitatory arm:

  same H5, same SEED, same MAX_CELLS (30,000), same N_PEAKS (40,000 most
  variable, binarised), same numpy chromVAR (GC + accessibility-matched
  background z-scoring), same motif universe (JASPAR2020 CORE vertebrates
  restricted to human TFs).

The ONE thing that must differ: the top-40k variable peaks are recomputed
within the inhibitory nuclei, so the peak x motif match matrix is different
from the excitatory one. sc_chromvar caches that matrix under a fixed
filename, so CACHE is redirected to data/sc/SEAAD_MTG_INH — reusing the
excitatory cache here would silently score the wrong peaks.

Outputs (data/sc/SEAAD_MTG_INH/):
  inh_motif_dev.npy    30,000 x n_motifs deviation z-scores
  inh_motif_names.csv  motif -> TF
  inh_cell_obs.csv     per-nucleus donor / subclass / supertype / pseudoprog
"""
import os, sys
import numpy as np
import pandas as pd
import scipy.sparse as sp
import h5py

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import io_utils
import sc_chromvar as cv

ROOT = os.path.dirname(HERE)
H5 = os.path.join(ROOT, "data", "sc_raw", "SEAAD_MTG", "MTG_ATAC_final.h5ad")
CACHE = os.path.join(ROOT, "data", "sc", "SEAAD_MTG_INH"); os.makedirs(CACHE, exist_ok=True)
INH_CLASS = "Neuronal: GABAergic"
SEED = 0; N_PEAKS = 40000; MAX_CELLS = 30000


def _cat(f, col):
    g = f["obs"][col]
    if isinstance(g, h5py.Group) and "categories" in g:
        c = np.array([x.decode() if isinstance(x, bytes) else x for x in g["categories"][:]])
        return c[g["codes"][:]]
    return np.asarray(g[:])


def load_inhibitory():
    """Subset SEA-AD ATAC to GABAergic nuclei, deterministic MAX_CELLS subsample."""
    f = h5py.File(H5, "r")
    cls = _cat(f, "Class")
    idx = np.where(cls == INH_CLASS)[0]
    print(f"  inhibitory nuclei in file: {len(idx):,}", flush=True)
    rng = np.random.default_rng(SEED)
    if len(idx) > MAX_CELLS:
        idx = np.sort(rng.choice(idx, MAX_CELLS, replace=False))
    obs = pd.DataFrame({
        "subclass": _cat(f, "Subclass")[idx],
        "supertype": _cat(f, "Supertype")[idx],
        "donor": _cat(f, "Donor ID")[idx],
        "pseudoprog": np.asarray(f["obs"]["Continuous Pseudo-progression Score"][:])[idx],
        "braak": _cat(f, "Braak")[idx],
        "cerad": _cat(f, "CERAD score")[idx],
        "sex": _cat(f, "Sex")[idx],
        "row": idx,
    })
    peaks = np.array([x.decode() if isinstance(x, bytes) else x for x in f["var"]["_index"][:]])
    Xg = f["X"]
    n_peaks = f["var"]["_index"].shape[0]
    print("  reading CSR arrays (sequential, ~34GB) ...", flush=True)
    data = Xg["data"][:]; indices = Xg["indices"][:]; indptr = Xg["indptr"][:]
    X_full = sp.csr_matrix((data, indices, indptr), shape=(len(cls), n_peaks))
    del data, indices
    X = X_full[idx].tocsr()
    del X_full
    f.close()
    return X, peaks, obs


def _gc(pk, fa):
    c, rng = pk.split(":"); a, b = rng.split("-")
    s = str(fa[c][int(a):int(b)]).upper()
    return (s.count("G") + s.count("C")) / (len(s) + 1e-8)


def main():
    devf = os.path.join(CACHE, "inh_motif_dev.npy")
    obsf = os.path.join(CACHE, "inh_cell_obs.csv")

    X, peaks, obs = load_inhibitory()
    obs.to_csv(obsf, index=False)
    print(f"SEA-AD inhibitory: {X.shape[0]:,} nuclei x {X.shape[1]:,} peaks | "
          f"{obs['donor'].nunique()} donors | {obs['supertype'].nunique()} supertypes | "
          f"{obs['subclass'].nunique()} subclasses", flush=True)

    # most-variable peaks within inhibitory, binarised (mirrors excitatory)
    Xb = X.copy(); Xb.data[:] = 1.0
    pr = np.asarray(Xb.mean(0)).ravel(); pvar = pr * (1 - pr)
    topp = np.argsort(pvar)[-N_PEAKS:]
    Xb = Xb[:, topp].tocsr(); pk = peaks[topp]
    print(f"  top-{N_PEAKS} variable peaks selected within inhibitory", flush=True)

    if os.path.exists(devf):
        dev = np.load(devf)
        names = pd.read_csv(os.path.join(CACHE, "inh_motif_names.csv"))
        assert dev.shape[0] == X.shape[0], "cached dev row mismatch (delete cache and re-run)"
        print(f"  reusing cached motif deviations {dev.shape}", flush=True)
    else:
        # redirect the sc_chromvar cache so the excitatory peak x motif matrix
        # (built on a DIFFERENT peak set) is never reused here
        cv.CACHE = CACHE
        tfs = set(l.strip() for l in open(os.path.join(ROOT, "data", "ref", "human_tfs.txt")))
        import pyfaidx
        fa = pyfaidx.Fasta(cv.FASTA, sequence_always_upper=True)
        gc = np.array([_gc(p, fa) for p in pk], dtype="float32")
        M, names = cv.build_match_matrix(pk, expressed_tfs=sorted(tfs))
        # persist the peaks M was built on: build_match_matrix caches M under a
        # fixed filename without them, which is what let a match matrix be
        # applied to a different peak ordering elsewhere in this codebase
        np.save(os.path.join(CACHE, "peaks_for_M.npy"), pk)
        print(f"  peak x motif: {M.shape} ({M.sum(1).mean():.1f} matches/peak)", flush=True)
        acc = np.asarray(Xb.mean(0)).ravel()
        dev = cv.chromvar_deviations(Xb, M, gc, acc)
        np.save(devf, dev.astype("float32"))
        names.to_csv(os.path.join(CACHE, "inh_motif_names.csv"), index=False)
        print(f"  saved motif deviations {dev.shape}", flush=True)

    print(f"\nDONE: dev={dev.shape}, motifs={len(names)}, obs={obs.shape}")
    print(f"  {devf}")
    print(f"  {obsf}")


if __name__ == "__main__":
    main()
