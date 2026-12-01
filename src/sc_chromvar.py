"""
sc_chromvar.py — chromVAR-style per-cell TF motif-deviation activity from snATAC,
implemented in numpy (no chromVAR/SnapATAC2 binary; pyfaidx + pyjaspar only, both
installed --no-deps so the locked core versions are untouched).

Standard chromVAR algorithm (Schep et al. 2017):
  1. peak x motif binary match M (PWM scan of hg38 peak sequences).
  2. raw accessibility deviation per cell c, motif k:
        y_ck = sum_p M_pk * X_cp  (observed motif accessibility)
     expected from peak set's mean accessibility * cell depth.
  3. bias-correct + z-score against background motif sets matched on GC content
     and mean accessibility -> deviation z-scores (the "motif activity").

Output: cell x motif(TF) deviation matrix for the excitatory nuclei, cached.
Used by sc_vulnerability_probe2.py for the de-confounded (ATAC-independent) test.
"""
import os, sys
import numpy as np
import pandas as pd
import scipy.sparse as sp

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
SC = os.path.join(os.path.dirname(HERE), "data", "sc", "GSE214979")
CACHE = os.path.join(SC, "_prep")
# hg38 reference. Overridable so the pipeline is not tied to one filesystem:
#   export AD_HG38_FASTA=/path/to/hg38.fa
FASTA = os.environ.get("AD_HG38_FASTA", "")  # required for the motif scan
SEED = 0
N_BG = 25                # background motif sets for z-scoring
PWM_THRESH = 8.0         # log-odds score threshold for a motif "match"


def _load_motifs():
    from pyjaspar import jaspardb
    jdb = jaspardb(release="JASPAR2020")
    motifs = jdb.fetch_motifs(collection="CORE", tax_group="vertebrates")
    out = []
    for m in motifs:
        try:
            pwm = np.array([m.pwm[b] for b in "ACGT"], dtype="float64")  # 4 x L
            bg = 0.25
            llr = np.log2((pwm + 1e-3) / bg)                              # log-odds
            out.append((m.matrix_id, m.name.upper(), llr))
        except Exception:
            continue
    return out


WIN = 500   # fixed window centred on each peak (bp)


def _onehot_peaks(peaks, fa):
    """(n_peaks, WIN, 4) one-hot, centred on peak midpoint; N -> all-zero row."""
    enc = {"A": 0, "C": 1, "G": 2, "T": 3}
    oh = np.zeros((len(peaks), WIN, 4), dtype="float32")
    for i, pk in enumerate(peaks):
        c, rng = pk.split(":"); a, b = rng.split("-"); mid = (int(a) + int(b)) // 2
        s = int(mid - WIN // 2)
        try:
            seq = str(fa[c][max(s, 0):s + WIN]).upper()
        except Exception:
            continue
        for j, ch in enumerate(seq[:WIN]):
            k = enc.get(ch, -1)
            if k >= 0:
                oh[i, j, k] = 1.0
    return oh


def build_match_matrix(peaks, expressed_tfs=None):
    """peak x motif binary match via VECTORIZED PWM scan (einsum over all windows),
    motifs restricted to expressed TFs. Cached.

    M is indexed by POSITION: consumers compute `X @ M`, so row i of M must be
    peak i of the matrix it is multiplied against. The peaks M was built on are
    therefore cached alongside it and re-checked on every cache hit. Without
    that check a caller that reselects its own top-variable peaks from a
    different cell subset silently gets another peak's motif content in every
    row — which is what happened between seaad_chromvar.main() and
    preprobe_A.load_seaad() (95.7% of peaks shared, but only 7 of 40,000
    positions aligned)."""
    cache = os.path.join(CACHE, "peak_motif_match.npz")
    names_f = os.path.join(CACHE, "motif_names.csv")
    peaks_f = os.path.join(CACHE, "peaks_for_M.npy")
    peaks = np.asarray(peaks)
    if os.path.exists(cache):
        if not os.path.exists(peaks_f):
            raise RuntimeError(
                f"{cache} exists but {peaks_f} does not, so the cached match matrix "
                f"cannot be shown to belong to the {len(peaks)} peaks it is being "
                f"requested for. Regenerate the peak list for this cache, or delete "
                f"the cache and rescan.")
        cached_peaks = np.load(peaks_f, allow_pickle=True)
        if not np.array_equal(cached_peaks, peaks):
            n_shared = len(np.intersect1d(cached_peaks, peaks))
            n_pos = int((cached_peaks[:len(peaks)] == peaks).sum()) if len(cached_peaks) == len(peaks) else 0
            raise RuntimeError(
                f"cached match matrix was built on a different peak set: "
                f"{len(cached_peaks)} cached vs {len(peaks)} requested, "
                f"{n_shared} shared members, {n_pos} identical positions. "
                f"M is position-indexed — reusing it here would mis-assign motif "
                f"content. Point CACHE at a fresh directory and rescan.")
        d = np.load(cache); return d["M"], pd.read_csv(names_f)
    import pyfaidx
    from numpy.lib.stride_tricks import sliding_window_view
    fa = pyfaidx.Fasta(FASTA, sequence_always_upper=True)
    motifs = _load_motifs()
    if expressed_tfs is not None:
        ex = set(expressed_tfs)
        motifs = [m for m in motifs if m[1] in ex]
    print(f"  motifs to scan (expressed TFs): {len(motifs)}", flush=True)
    oh = _onehot_peaks(peaks, fa)                         # (P, WIN, 4)
    M = np.zeros((len(peaks), len(motifs)), dtype="float32")
    CH = 4000                                             # peak chunk
    for k, (mid, name, llr) in enumerate(motifs):
        w = llr.shape[1]; llr_f = llr.T.astype("float32")  # (w,4) forward
        llr_r = llr[::-1, ::-1].T.astype("float32")        # rev-comp
        best_all = np.zeros(len(peaks), dtype="float32")
        for c0 in range(0, len(peaks), CH):
            sub = oh[c0:c0 + CH]                            # (n, WIN, 4)
            win = sliding_window_view(sub, w, axis=1)      # (n, npos, 4, w)
            win = np.transpose(win, (0, 1, 3, 2))          # (n, npos, w, 4)
            sf = np.einsum("npwc,wc->np", win, llr_f)
            sr = np.einsum("npwc,wc->np", win, llr_r)
            best_all[c0:c0 + CH] = np.maximum(sf.max(1), sr.max(1))
        # per-motif relative threshold: top ~0.5% scoring peaks = a "match"
        # (chromVAR-style motif-specific cutoff; robust to motif length/IC)
        thr = np.quantile(best_all, 0.995)
        M[:, k] = (best_all >= thr).astype("float32")
        if k % 25 == 0:
            print(f"  scanned motif {k}/{len(motifs)} ({name}) thr={thr:.2f}", flush=True)
    names = pd.DataFrame({"matrix_id": [m[0] for m in motifs], "TF": [m[1] for m in motifs]})
    np.savez_compressed(cache, M=M); names.to_csv(names_f, index=False)
    np.save(peaks_f, peaks)          # what M's rows mean; checked on every cache hit
    return M, names


def chromvar_deviations(X, M, gc, acc):
    """X: cells x peaks (binary/counts), M: peaks x motifs, gc: peak GC, acc: peak
    mean accessibility. Returns cells x motifs deviation z-scores."""
    rng = np.random.default_rng(SEED)
    cell_depth = np.asarray(X.sum(1)).ravel() + 1e-8
    peak_mean = np.asarray(X.mean(0)).ravel()                  # expected per-peak rate
    # observed motif accessibility per cell
    obs = np.asarray(X @ M)                                    # cells x motifs
    exp = np.outer(cell_depth, (M.T @ peak_mean) / (peak_mean.sum() + 1e-8))
    raw = obs - exp
    # background: GC+accessibility-matched peak resamples -> null deviation spread
    nbins = 10
    gcb = np.minimum((gc * nbins).astype(int), nbins - 1)
    acb = np.minimum((np.argsort(np.argsort(acc)) / len(acc) * nbins).astype(int), nbins - 1)
    strata = gcb * nbins + acb
    bg_raw = np.zeros((N_BG, X.shape[0], M.shape[1]), dtype="float32")
    for s in range(N_BG):
        perm = np.zeros(M.shape[0], dtype=int)
        for st in np.unique(strata):
            idx = np.where(strata == st)[0]
            perm[idx] = rng.permutation(idx)
        Mb = M[perm]
        obs_b = np.asarray(X @ Mb)
        exp_b = np.outer(cell_depth, (Mb.T @ peak_mean) / (peak_mean.sum() + 1e-8))
        bg_raw[s] = obs_b - exp_b
    mu = bg_raw.mean(0); sd = bg_raw.std(0) + 1e-8
    return (raw - mu) / sd                                     # deviation z-scores


def main():
    import scanpy as sc
    exc = sc.read_h5ad(os.path.join(CACHE, "excitatory_subclustered.h5ad"))
    atac = sc.read_h5ad(os.path.join(SC, "atac.h5ad"))[exc.obs_names].copy()
    # restrict to variable peaks (cap cost; chromVAR uses accessible/variable peaks)
    Xb = atac.X.tocsc().copy(); Xb.data[:] = 1.0
    pr = np.asarray(Xb.mean(0)).ravel(); pvar = pr * (1 - pr)
    topp = np.argsort(pvar)[-40000:]                       # 40k most variable peaks
    atac = atac[:, topp].copy()
    peaks = atac.var_names.to_numpy().astype(str)
    tfs = set(l.strip() for l in open(os.path.join(os.path.dirname(HERE), "data", "ref", "human_tfs.txt")))
    expressed = [g for g in exc.raw.var_names.astype(str) if g in tfs]
    M, names = build_match_matrix(peaks, expressed_tfs=expressed)
    print(f"peak x motif match: {M.shape}, mean matches/peak={M.sum(1).mean():.1f}", flush=True)

    # GC content per peak (from match-matrix cache build we have seqs; recompute GC cheaply)
    import pyfaidx
    fa = pyfaidx.Fasta(FASTA, sequence_always_upper=True)
    gc = np.zeros(len(peaks), dtype="float32")
    for i, pk in enumerate(peaks):
        c, rng = pk.split(":"); a, b = rng.split("-")
        s = str(fa[c][int(a):int(b)]).upper()
        gc[i] = (s.count("G") + s.count("C")) / (len(s) + 1e-8)

    X = atac.X.tocsr(); X.data[:] = 1.0                       # binarize
    acc = np.asarray(X.mean(0)).ravel()
    dev = chromvar_deviations(X, M, gc, acc)                  # cells x motifs
    np.save(os.path.join(CACHE, "excitatory_motif_dev.npy"), dev.astype("float32"))
    names.to_csv(os.path.join(CACHE, "excitatory_motif_names.csv"), index=False)
    print(f"saved motif deviations {dev.shape} for {exc.n_obs} excitatory nuclei")


if __name__ == "__main__":
    main()
