"""
transfer_robustness.py — robustness of the chromatin transfer between
inhibitory subclasses found by transfer_conditional.py.

(1) Matching neighbourhood: the calibrated coherence-matched P (identity_null
    local_ls) for K = 25 ... 400.
(2) Nuclear depth: accessible peaks per nucleus (non-zeros of the snATAC peak
    matrix row) is used (a) as a score on its own, to see whether depth alone
    separates a subclass's vulnerable from its resistant supertypes beyond
    coherence, and (b) as a covariate regressed out of every motif deviation
    before the transfer is re-run.

Output: results/tables/transfer_robustness.csv
"""
import os, sys
os.environ.setdefault("OMP_NUM_THREADS", "1"); os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import numpy as np
import pandas as pd
import h5py
from joblib import Parallel, delayed

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from vuln_auroc_traceable import labels_from_axis, ARMS
from identity_matched_null import load_rna_obs, Coherence
from identity_structure_test import rows_of, cat_col, RNA, TAB
from cross_subclass_transfer import RNA_PER_SUBCLASS, SEED
from transfer_conditional import partitions, partition_aurocs, oof_scores
import identity_null

ATAC = os.path.join(os.path.dirname(HERE), "data", "sc_raw", "SEAAD_MTG", "MTG_ATAC_final.h5ad")
SUBS = ["Sst", "Vip", "Pvalb"]
KS = [25, 50, 100, 200, 400]


def matched_p(au, d, i, k):
    """Calibrated (location-scale adjusted) identity-matched P; see identity_null.py."""
    return identity_null.p_local(au, d, i, k, scale=True)


def main():
    cfg = ARMS["inhibitory"]
    dev = np.load(cfg["dev"]); obs = pd.read_csv(cfg["obs"]); axis = pd.read_csv(cfg["axis"])
    lab = labels_from_axis(axis, "sign_all"); sub_of = dict(zip(axis.supertype, axis.subclass))
    lab_of_st = {s: int(v == "vulnerable") for s, v in lab.items()}
    keep = obs.supertype.isin(set(lab_of_st)).to_numpy(); o = obs[keep].reset_index(drop=True); F = dev[keep]
    with h5py.File(ATAC, "r") as f:
        ip = f["X"]["indptr"]; rows = o["row"].to_numpy()
        depth = np.array([ip[r + 1] - ip[r] for r in rows], float)
    ld = np.log1p(depth)
    A = np.column_stack([np.ones(len(ld)), ld])
    F_res = F - A @ np.linalg.lstsq(A, F, rcond=None)[0]
    st = o.supertype.to_numpy(); donors = o.donor.to_numpy()
    sc = np.array([sub_of[x] for x in st]); y = np.array([lab_of_st[x] for x in st])

    # snRNA coherence of each test subclass's partitions (same draw as the transfer scripts)
    rna_obs = load_rna_obs(); rng = np.random.default_rng(SEED)
    mm = (rna_obs.supertype.isin(set(lab_of_st)) & rna_obs.donor.isin(set(o.donor))).to_numpy()
    idx = []
    for _, g in rna_obs[mm].groupby(rna_obs[mm].supertype.map(sub_of)):
        ix = g.index.to_numpy(); idx.append(rng.choice(ix, min(len(ix), RNA_PER_SUBCLASS), replace=False))
    idx = np.sort(np.concatenate(idx))
    with h5py.File(RNA, "r") as f:
        Z = rows_of(f["obsm"]["X_scVI"], idx)
    rst = rna_obs.supertype.to_numpy()[idx]

    out = []
    for b in SUBS:
        sts_b = sorted(set(st[sc == b])); obs_b = np.array([lab_of_st[x] == 1 for x in sts_b])
        P = partitions(sts_b, int(obs_b.sum()), np.random.default_rng(SEED))
        i = int(np.flatnonzero((P == obs_b).all(1))[0])
        coh = Coherence(Z[np.isin(rst, sts_b)], rst[np.isin(rst, sts_b)], sts_b)
        d = np.array([coh.d(p) for p in P]); m = sc == b
        au = partition_aurocs(P, depth[m], st[m], donors[m], sts_b)       # depth as the score
        rec = {"train": "(nuclear depth)", "test": b, "features": "depth", "auroc_obs": au[i]}
        rec.update({f"P_K{k}": matched_p(au, d, i, k) for k in KS}); out.append(rec)
        print("   ", rec, flush=True)
        jobs = [(a, feat, FF) for a in SUBS if a != b for feat, FF in (("motif", F), ("motif, depth-regressed", F_res))]
        scores = Parallel(n_jobs=len(jobs))(delayed(oof_scores)(FF, y, sc, donors, a) for a, _, FF in jobs)
        for (a, feat, _), s in zip(jobs, scores):
            mb = m & np.isfinite(s)
            au = partition_aurocs(P, s[mb], st[mb], donors[mb], sts_b)
            rec = {"train": a, "test": b, "features": feat, "auroc_obs": au[i]}
            rec.update({f"P_K{k}": matched_p(au, d, i, k) for k in KS}); out.append(rec)
            print("   ", rec, flush=True)
    pd.DataFrame(out).to_csv(os.path.join(TAB, "transfer_robustness.csv"), index=False)
    print("EXIT 0", flush=True)


if __name__ == "__main__":
    main()
