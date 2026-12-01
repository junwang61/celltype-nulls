"""
transfer_conditional.py — cross-subclass transfer, tested against equally
coherent partitions of the test subclass.

cross_subclass_transfer.py permutes labels within subclasses. The observed
vulnerable sets are more transcriptomically coherent than permuted ones, so any
fixed direction separates them more extremely (towards 0 or 1) than it
separates permuted sets; the permutation null therefore understates the spread
of the transfer statistic.

Here the model trained on subclass A's true labels is held fixed and its
out-of-fold scores on subclass B's nuclei (held-out donors) are evaluated
against EVERY partition of B's supertypes with B's label counts (sampled if
there are more than MAX_ENUM). The observed partition is ranked among the K
partitions nearest to it in snRNA coherence (LDA separation d in X_scVI, as in
identity_matched_null.py). A shared vulnerability axis predicts that A's
direction picks out B's vulnerable set rather than some other equally coherent
set of B's supertypes. AUROC is within-donor, nuclei-weighted.

Transfer AUROC spreads away from 0.5 in both directions as coherence rises, so
the raw nearest-neighbour rank is biased for partitions at the coherent edge.
The P values of identity_null.py are reported (knn, local_linear, local_ls);
local_ls, which standardises by the local spread, is the one used. With CALIB=1
each test's type I error is estimated by treating partitions of B in turn as
the observed one (all partitions, and the most coherent tenth).

Output: results/tables/transfer_conditional.csv
"""
import os, sys, itertools
from math import comb
os.environ.setdefault("OMP_NUM_THREADS", "1"); os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import numpy as np
import pandas as pd
import h5py
from joblib import Parallel, delayed
from scipy.stats import rankdata
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from vuln_auroc_traceable import labels_from_axis, ARMS
from identity_matched_null import load_rna_obs, Coherence
from identity_structure_test import rows_of, cat_col, RNA, TAB
from cross_subclass_transfer import MIN_NUC, RNA_PER_SUBCLASS, SEED
import identity_null
CALIB = os.environ.get("CALIB", "1") == "1"

MAX_ENUM = 20000
K_NN = int(os.environ.get("K_NN", "100"))
N_JOBS = int(os.environ.get("N_JOBS", "48"))


def partitions(sts, k, rng):
    if comb(len(sts), k) <= MAX_ENUM:
        return np.array([[s in c for s in sts] for c in itertools.combinations(sts, k)])
    out = set()
    while len(out) < MAX_ENUM:
        out.add(tuple(sorted(rng.choice(len(sts), k, replace=False))))
    P = np.zeros((len(out), len(sts)), bool)
    for i, c in enumerate(out):
        P[i, list(c)] = True
    return P


def partition_aurocs(P, s, st, donors, sts):
    """Within-donor nuclei-weighted AUROC of score s for every partition (rows of P)."""
    ud = np.unique(donors); S = len(sts); col = {x: i for i, x in enumerate(sts)}
    C = np.zeros((S, len(ud))); R = np.zeros((S, len(ud))); N = np.zeros(len(ud))
    for j, d in enumerate(ud):
        m = donors == d; r = rankdata(s[m]); N[j] = m.sum()
        for x, rr in zip(st[m], r):
            C[col[x], j] += 1; R[col[x], j] += rr
    Pf = P.astype(float); nV = Pf @ C; RV = Pf @ R; nR = N[None, :] - nV
    ok = (nV > 0) & (nR > 0)
    au = np.where(ok, (RV - nV * (nV + 1) / 2) / np.where(ok, nV * nR, 1), 0.0)
    w = np.where(ok, N[None, :], 0.0)
    return (au * w).sum(1) / w.sum(1)


def oof_scores(F, y, sc, donors, a):
    s = np.full(len(y), np.nan)
    for tr, te in GroupKFold(n_splits=5).split(F, y, groups=donors):
        tra = tr[sc[tr] == a]
        if y[tra].min() == y[tra].max():
            continue
        s[te] = LogisticRegression(max_iter=500, C=0.5, random_state=SEED).fit(F[tra], y[tra]).decision_function(F[te])
    return s


def pair_test(F, y, sc, st, donors, a, b, coh_b, sts_b, obs_b, rng):
    s = oof_scores(F, y, sc, donors, a)
    m = (sc == b) & np.isfinite(s)
    P = partitions(sts_b, int(obs_b.sum()), rng)
    i_obs = int(np.flatnonzero((P == obs_b).all(1))[0])
    au = partition_aurocs(P, s[m], st[m], donors[m], sts_b)
    d = np.array([coh_b.d(p) for p in P])
    nn = np.argsort(np.abs(d - d[i_obs]), kind="stable")[:K_NN + 1]
    rec = {"train": a, "test": b, "n_partitions": len(P), "auroc_obs": au[i_obs],
           "P_unconditional": float(np.mean(au >= au[i_obs] - 1e-12)),
           "d_obs_percentile": float(np.mean(d <= d[i_obs])),
           "P_coherence_matched": float(np.mean(au[nn] >= au[i_obs] - 1e-12)),
           "matched_auroc_mean": float(au[nn].mean())}
    rec.update({f"P_{k}": v for k, v in identity_null.all_p(au, d, i_obs, K_NN).items()})
    if CALIB:   # type I error of each test: every partition of B treated in turn as "observed"
        idx = np.random.default_rng(SEED).choice(len(P), min(len(P), 400), replace=False)
        top = idx[np.argsort(-d[idx])][: max(20, len(idx) // 10)]          # the most coherent tenth
        for name, sel in (("all", idx), ("top_coherence", top)):
            ps = [identity_null.all_p(au, d, j, K_NN) for j in sel]
            for k in ps[0]:
                rec[f"typeI_{k}_{name}"] = float(np.mean([q[k] <= 0.05 for q in ps]))
    return rec


def main():
    rna_obs = load_rna_obs()
    with h5py.File(RNA, "r") as f:
        rna_obs["subclass"] = cat_col(f, "Subclass")
    rows = []
    for tag, cfg in ARMS.items():
        dev = np.load(cfg["dev"]); obs = pd.read_csv(cfg["obs"]); axis = pd.read_csv(cfg["axis"])
        lab = labels_from_axis(axis, "sign_all"); sub_of = dict(zip(axis.supertype, axis.subclass))
        lab_of_st = {s: int(v == "vulnerable") for s, v in lab.items()}
        keep = obs.supertype.isin(set(lab_of_st)).to_numpy(); o = obs[keep].reset_index(drop=True)
        # snRNA nuclei: same draw as cross_subclass_transfer.py
        rng = np.random.default_rng(SEED)
        mm = (rna_obs.supertype.isin(set(lab_of_st)) & rna_obs.donor.isin(set(o.donor))).to_numpy()
        idx = []
        for sc_, g in rna_obs[mm].groupby(rna_obs[mm].supertype.map(sub_of)):
            ix = g.index.to_numpy(); idx.append(rng.choice(ix, min(len(ix), RNA_PER_SUBCLASS), replace=False))
        idx = np.sort(np.concatenate(idx))
        with h5py.File(RNA, "r") as f:
            Z = rows_of(f["obsm"]["X_scVI"], idx)
        ro = rna_obs.iloc[idx]
        data = {"motif": (dev[keep], o.supertype.to_numpy(), o.donor.to_numpy()),
                "rna": (Z, ro.supertype.to_numpy(), ro.donor.to_numpy())}
        rst = ro.supertype.to_numpy()
        for feat, (F, st, donors) in data.items():
            sc = np.array([sub_of[x] for x in st]); y = np.array([lab_of_st[x] for x in st])
            subs = [s_ for s_ in np.unique(sc) if (y[sc == s_] == 1).sum() >= MIN_NUC and (y[sc == s_] == 0).sum() >= MIN_NUC]
            jobs = []
            for b in subs:
                sts_b = sorted(set(st[sc == b]))
                if comb(len(sts_b), int(sum(lab_of_st[x] for x in sts_b))) < 20:
                    continue
                coh_b = Coherence(Z[np.isin(rst, sts_b)], rst[np.isin(rst, sts_b)], sts_b)
                obs_b = np.array([lab_of_st[x] == 1 for x in sts_b])
                for a in subs:
                    if a != b:
                        jobs.append((a, b, coh_b, sts_b, obs_b))
            res = Parallel(n_jobs=N_JOBS)(delayed(pair_test)(F, y, sc, st, donors, a, b, c, s_, ob, np.random.default_rng(SEED))
                                          for a, b, c, s_, ob in jobs)
            for r in res:
                r.update({"class": tag, "features": feat}); rows.append(r)
                print("   ", {k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()}, flush=True)
            pd.DataFrame(rows).to_csv(os.path.join(TAB, "transfer_conditional.csv"), index=False)
    print("EXIT 0", flush=True)


if __name__ == "__main__":
    main()
