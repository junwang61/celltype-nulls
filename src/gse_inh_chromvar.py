"""
gse_inh_chromvar.py — chromVAR TF motif activity for the INHIBITORY nuclei of
the GSE214979 (Anderson et al., DLPFC multiome) replication cohort.

This supplies Axis 2 (independent cross-dataset directional reproduction) for
the inhibitory arm, mirroring what sc_chromvar.main() did for the excitatory
arm: top-40,000 most-variable peaks within the cell set of interest, binarised,
numpy chromVAR with GC + accessibility-matched background z-scoring, motifs
restricted to human TFs.

GSE214979 labels inhibitory nuclei only at the class level ('Inhibitory',
16,331 nuclei), with no subtype breakdown in this prep. That matches how Axis 2
was run for excitatory neurons, where the effect was computed along Braak stage
pooled across subtypes — so the inhibitory Axis 2 is protocol-identical, not a
weaker substitute.

The peak x motif match matrix is cached under a directory of its own together
with the peak names it was built on (peaks_for_M.npy). sc_chromvar's cache
stores only M, which makes it possible to apply a match matrix to the wrong
peak set; persisting the peaks lets any consumer assert alignment.

Outputs (data/sc/GSE214979/_prep_inh/):
  inh_motif_dev.npy / inh_motif_names.csv / inh_obs.csv / peaks_for_M.npy
"""
import os, sys
import numpy as np
import pandas as pd
import scipy.sparse as sp
import h5py

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import sc_chromvar as cv

ROOT = os.path.dirname(HERE)
GSE = os.path.join(ROOT, "data", "sc", "GSE214979")
ATAC = os.path.join(GSE, "atac.h5ad")
CACHE = os.path.join(GSE, "_prep_inh"); os.makedirs(CACHE, exist_ok=True)
N_PEAKS = 40000
INH = "Inhibitory"


def _cat(f, col):
    g = f["obs"][col]
    if isinstance(g, h5py.Group) and "categories" in g:
        c = np.array([x.decode() if isinstance(x, bytes) else x for x in g["categories"][:]])
        return c[g["codes"][:]]
    return np.asarray([x.decode() if isinstance(x, bytes) else x for x in g[:]])


def _gc(pk, fa):
    c, rng = pk.split(":"); a, b = rng.split("-")
    s = str(fa[c][int(a):int(b)]).upper()
    return (s.count("G") + s.count("C")) / (len(s) + 1e-8)


def main():
    devf = os.path.join(CACHE, "inh_motif_dev.npy")

    f = h5py.File(ATAC, "r")
    ct = _cat(f, "cell_type")
    idx = np.where(ct == INH)[0]
    print(f"  GSE214979 inhibitory nuclei: {len(idx):,}", flush=True)
    obs = pd.DataFrame({
        "donor": _cat(f, "donor")[idx],
        "braak": _cat(f, "braak")[idx],
        "dx": _cat(f, "dx")[idx],
        "sex": _cat(f, "sex")[idx],
        "cell_type": ct[idx],
        "row": idx,
    })
    peaks_all = np.array([x.decode() if isinstance(x, bytes) else x
                          for x in f["var"]["_index"][:]])
    n_peaks = len(peaks_all)
    Xg = f["X"]
    print("  reading CSR arrays ...", flush=True)
    data = Xg["data"][:]; indices = Xg["indices"][:]; indptr = Xg["indptr"][:]
    X_full = sp.csr_matrix((data, indices, indptr), shape=(len(ct), n_peaks))
    del data, indices
    X = X_full[idx].tocsr(); del X_full
    f.close()

    obs.to_csv(os.path.join(CACHE, "inh_obs.csv"), index=False)

    Xb = X.copy(); Xb.data[:] = 1.0
    pr = np.asarray(Xb.mean(0)).ravel(); pvar = pr * (1 - pr)
    topp = np.argsort(pvar)[-N_PEAKS:]
    Xb = Xb[:, topp].tocsr(); pk = peaks_all[topp]
    print(f"  {X.shape[0]:,} nuclei x top-{N_PEAKS} variable peaks | "
          f"{obs['donor'].nunique()} donors", flush=True)

    if os.path.exists(devf):
        dev = np.load(devf)
        names = pd.read_csv(os.path.join(CACHE, "inh_motif_names.csv"))
        assert dev.shape[0] == X.shape[0], "cached dev row mismatch (delete cache and re-run)"
        print(f"  reusing cached deviations {dev.shape}", flush=True)
    else:
        cv.CACHE = CACHE                      # never reuse the excitatory match matrix
        tfs = set(l.strip() for l in open(os.path.join(ROOT, "data", "ref", "human_tfs.txt")))
        import pyfaidx
        fa = pyfaidx.Fasta(cv.FASTA, sequence_always_upper=True)
        gc = np.array([_gc(p, fa) for p in pk], dtype="float32")
        M, names = cv.build_match_matrix(pk, expressed_tfs=sorted(tfs))
        np.save(os.path.join(CACHE, "peaks_for_M.npy"), pk)   # alignment is checkable
        print(f"  peak x motif: {M.shape} ({M.sum(1).mean():.1f} matches/peak)", flush=True)
        acc = np.asarray(Xb.mean(0)).ravel()
        dev = cv.chromvar_deviations(Xb, M, gc, acc)
        np.save(devf, dev.astype("float32"))
        names.to_csv(os.path.join(CACHE, "inh_motif_names.csv"), index=False)

    print(f"\nDONE: dev={dev.shape}, motifs={len(names)}, donors={obs['donor'].nunique()}")
    print(f"  braak values: {sorted(obs['braak'].unique())}")


if __name__ == "__main__":
    main()
