"""
cross_subclass_transfer.py — is there a vulnerability axis shared across
subclasses?

Within one subclass, vulnerable and resistant supertypes differ by identity, so
separating them says little. A classifier trained to separate them in subclass A
and applied to subclass B cannot use A's identity differences — B's supertypes
are different cell types — so transfer above chance means the two subclasses
share an axis along which their vulnerable members differ from their resistant
ones.

For every ordered pair of subclasses (A, B) the model (logistic, C = 0.5) is
trained on A's nuclei from training donors and scored on B's nuclei from
held-out donors (donor-grouped 5-fold CV). AUROC is computed WITHIN each
held-out donor and averaged (nuclei-weighted), so donor-level differences —
pathology stage, data quality — cannot contribute: vulnerable supertypes'
nuclei come disproportionately from early-stage donors, and a pooled AUROC
would reward any feature that tracks the donor.

Null: labels permuted among the supertypes within A and within B (counts
fixed), N_PERM times; the statistic is the mean transfer AUROC over all ordered
pairs. Features: chromVAR motif deviations (snATAC nuclei) and the snRNA latent
(X_scVI; snRNA-only nuclei), analysed separately.

Output: results/tables/cross_subclass_transfer.csv (per pair, observed)
        results/tables/cross_subclass_transfer_summary.csv
"""
import os, sys
os.environ.setdefault("OMP_NUM_THREADS", "1"); os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import numpy as np
import pandas as pd
import h5py
from joblib import Parallel, delayed
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from vuln_auroc_traceable import labels_from_axis, ARMS
from identity_matched_null import load_rna_obs
from identity_structure_test import rows_of, RNA, TAB

SEED = 0
N_PERM = int(os.environ.get("N_PERM", "200"))
N_JOBS = int(os.environ.get("N_JOBS", "96"))
MIN_NUC = 150            # per label within a subclass
RNA_PER_SUBCLASS = 8000


def within_donor_auroc(y, s, donors):
    num = den = 0.0
    for d in np.unique(donors):
        m = donors == d
        if y[m].min() != y[m].max():
            num += roc_auc_score(y[m], s[m]) * m.sum(); den += m.sum()
    return num / den if den else np.nan


def transfer_matrix(F, sc, st, donors, lab_of_st, subs):
    """Mean within-donor transfer AUROC for every ordered pair (A -> B)."""
    y = np.array([lab_of_st[s] for s in st])
    out = {}
    folds = list(GroupKFold(n_splits=5).split(F, y, groups=donors))
    for a in subs:
        scores = {b: np.full(len(y), np.nan) for b in subs if b != a}
        for tr, te in folds:
            tra = tr[sc[tr] == a]
            if y[tra].min() == y[tra].max():
                continue
            clf = LogisticRegression(max_iter=500, C=0.5, random_state=SEED).fit(F[tra], y[tra])
            for b in scores:
                teb = te[sc[te] == b]
                scores[b][teb] = clf.decision_function(F[teb])
        for b, s in scores.items():
            m = (sc == b) & np.isfinite(s)
            out[(a, b)] = within_donor_auroc(y[m], s[m], donors[m])
    return out


def permuted_labels(lab_of_st, st_by_sub, rng):
    new = dict(lab_of_st)
    for sub, sts in st_by_sub.items():
        vals = np.array([lab_of_st[s] for s in sts]); perm = rng.permutation(vals)
        new.update(dict(zip(sts, perm)))
    return new


def run(name, F, sc, st, donors, lab_of_st):
    subs = []
    for s_ in np.unique(sc):
        m = sc == s_; yy = np.array([lab_of_st[x] for x in st[m]])
        if (yy == 1).sum() >= MIN_NUC and (yy == 0).sum() >= MIN_NUC:
            subs.append(s_)
    keep = np.isin(sc, subs); F, sc, st, donors = F[keep], sc[keep], st[keep], donors[keep]
    st_by_sub = {s_: sorted(set(st[sc == s_])) for s_ in subs}
    obs = transfer_matrix(F, sc, st, donors, lab_of_st, subs)
    rngs = [np.random.default_rng(SEED + 1 + i) for i in range(N_PERM)]
    nulls = Parallel(n_jobs=N_JOBS)(
        delayed(transfer_matrix)(F, sc, st, donors, permuted_labels(lab_of_st, st_by_sub, r), subs) for r in rngs)
    pairs = list(obs)
    obs_mean = float(np.nanmean([obs[p] for p in pairs]))
    null_means = np.array([np.nanmean([n[p] for p in pairs]) for n in nulls])
    rows = [{"features": name, "train": a, "test": b, "auroc_within_donor": obs[(a, b)],
             "null_mean": float(np.nanmean([n[(a, b)] for n in nulls])),
             "P": float((np.sum([n[(a, b)] >= obs[(a, b)] - 1e-12 for n in nulls]) + 1) / (N_PERM + 1))}
            for a, b in pairs]
    summ = {"features": name, "subclasses": ";".join(subs), "n_pairs": len(pairs),
            "mean_transfer_auroc": obs_mean, "null_mean": float(null_means.mean()),
            "null_sd": float(null_means.std()),
            "P": float((np.sum(null_means >= obs_mean - 1e-12) + 1) / (N_PERM + 1)),
            "n_pairs_above_0.5": int(np.sum([obs[p] > 0.5 for p in pairs]))}
    print("   ", summ, flush=True)
    return rows, summ


def main():
    rna_obs = load_rna_obs()
    with h5py.File(RNA, "r") as f:
        from identity_structure_test import cat_col
        rna_obs["subclass"] = cat_col(f, "Subclass")
    rows, summ = [], []
    for tag, cfg in ARMS.items():
        dev = np.load(cfg["dev"]); obs = pd.read_csv(cfg["obs"]); axis = pd.read_csv(cfg["axis"])
        lab = labels_from_axis(axis, "sign_all"); sub_of = dict(zip(axis.supertype, axis.subclass))
        lab_of_st = {s: int(v == "vulnerable") for s, v in lab.items()}
        keep = obs.supertype.isin(set(lab_of_st)).to_numpy()
        o = obs[keep].reset_index(drop=True)
        r, s = run(f"{tag} motif", dev[keep], o.supertype.map(sub_of).to_numpy(), o.supertype.to_numpy(),
                   o.donor.to_numpy(), lab_of_st)
        rows += r; summ.append(s)
        # snRNA-only nuclei of the same supertypes and donors, capped per subclass
        rng = np.random.default_rng(SEED)
        m = (rna_obs.supertype.isin(set(lab_of_st)) & rna_obs.donor.isin(set(o.donor))).to_numpy()
        idx = []
        for sc_, g in rna_obs[m].groupby(rna_obs[m].supertype.map(sub_of)):
            ix = g.index.to_numpy()
            idx.append(rng.choice(ix, min(len(ix), RNA_PER_SUBCLASS), replace=False))
        idx = np.sort(np.concatenate(idx))
        with h5py.File(RNA, "r") as f:
            Z = rows_of(f["obsm"]["X_scVI"], idx)
        ro = rna_obs.iloc[idx]
        r, s = run(f"{tag} rna", Z, ro.supertype.map(sub_of).to_numpy(), ro.supertype.to_numpy(),
                   ro.donor.to_numpy(), lab_of_st)
        rows += r; summ.append(s)
        pd.DataFrame(rows).to_csv(os.path.join(TAB, "cross_subclass_transfer.csv"), index=False)
        pd.DataFrame(summ).to_csv(os.path.join(TAB, "cross_subclass_transfer_summary.csv"), index=False)
    print("EXIT 0", flush=True)


if __name__ == "__main__":
    main()
