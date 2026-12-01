"""
gse_transfer_replication.py — does the Sst <-> Vip chromatin transfer found in
SEA-AD MTG (transfer_conditional.py, transfer_robustness.py) replicate in an
independent cohort and region?

Cohort: GSE214979 (DLPFC 10x multiome). Inhibitory nuclei were mapped to SEA-AD
supertypes from their RNA (gse_supertype_mapping.py); their motif deviations
come from the same nuclei's snATAC (gse_inh_chromvar.py, its own peak set).
Labels are the MTG snATAC-axis labels of the mapped supertype (sign_all), i.e.
fixed before looking at this cohort.

Pre-specified primary test (fixed before this cohort was analysed): motif
transfer Sst -> Vip and Vip -> Sst; within-donor nuclei-weighted AUROC on
held-out donors (donor-grouped folds); observed partition of the test subclass
ranked among the K_NN partitions nearest in SEA-AD snRNA coherence; one-sided.
P_local_ls (identity_null.py, location-scale adjusted) is the calibrated test;
the raw nearest-neighbour rank (P_coherence_matched) is kept for comparison.
Secondary: other inhibitory pairs; mapping-confidence thresholds 0.3/0.5/0.7.

Output: results/tables/gse_transfer_replication.csv
"""
import os, sys
os.environ.setdefault("OMP_NUM_THREADS", "1"); os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import numpy as np
import pandas as pd
import h5py
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from vuln_auroc_traceable import labels_from_axis, ARMS
from identity_matched_null import load_rna_obs, Coherence
from identity_structure_test import rows_of, RNA, TAB
from cross_subclass_transfer import RNA_PER_SUBCLASS, SEED
from transfer_conditional import partitions, partition_aurocs
import identity_null

ROOT = os.path.dirname(HERE)
PREP = os.path.join(ROOT, "data", "sc", "GSE214979", "_prep_inh")
K_NN, FOLDS, MIN_ST = 100, 6, 10
SUBS = ["Sst", "Vip", "Pvalb", "Lamp5"]
PRIMARY = {("Sst", "Vip"), ("Vip", "Sst")}


def oof(F, y, sc, donors, a):
    s = np.full(len(y), np.nan)
    for tr, te in GroupKFold(n_splits=FOLDS).split(F, y, groups=donors):
        tra = tr[sc[tr] == a]
        if len(tra) == 0 or y[tra].min() == y[tra].max():
            continue
        s[te] = LogisticRegression(max_iter=500, C=0.5, random_state=SEED).fit(F[tra], y[tra]).decision_function(F[te])
    return s


def main():
    axis = pd.read_csv(ARMS["inhibitory"]["axis"])
    lab = labels_from_axis(axis, "sign_all"); sub_of = dict(zip(axis.supertype, axis.subclass))
    lab_of_st = {s: int(v == "vulnerable") for s, v in lab.items()}
    q = pd.read_csv(os.path.join(PREP, "inh_supertype_pred.csv"))
    F_all = np.load(os.path.join(PREP, "inh_motif_dev.npy"))
    assert len(q) == F_all.shape[0]

    # SEA-AD snRNA coherence: the same snRNA draw as the MTG transfer scripts
    rna_obs = load_rna_obs(); rng = np.random.default_rng(SEED)
    obs_mtg = pd.read_csv(ARMS["inhibitory"]["obs"])
    mm = (rna_obs.supertype.isin(set(lab_of_st)) & rna_obs.donor.isin(set(obs_mtg.donor))).to_numpy()
    idx = []
    for _, g in rna_obs[mm].groupby(rna_obs[mm].supertype.map(sub_of)):
        ix = g.index.to_numpy(); idx.append(rng.choice(ix, min(len(ix), RNA_PER_SUBCLASS), replace=False))
    idx = np.sort(np.concatenate(idx))
    with h5py.File(RNA, "r") as f:
        Z = rows_of(f["obsm"]["X_scVI"], idx)
    rst = rna_obs.supertype.to_numpy()[idx]

    out = []
    for thr in (0.5, 0.3, 0.7):
        k = (q.pred_prob >= thr).to_numpy() & q.pred_supertype.isin(set(lab_of_st)).to_numpy()
        qq = q[k].reset_index(drop=True); F = F_all[k]
        cnt = qq.pred_supertype.value_counts(); ok = qq.pred_supertype.map(cnt).ge(MIN_ST).to_numpy()
        qq = qq[ok].reset_index(drop=True); F = F[ok]
        st = qq.pred_supertype.to_numpy(); sc = np.array([sub_of[x] for x in st])
        y = np.array([lab_of_st[x] for x in st]); donors = qq.donor.astype(str).to_numpy()
        for b in SUBS:
            sts_b = sorted(set(st[sc == b]))
            obs_b = np.array([lab_of_st[x] == 1 for x in sts_b])
            if len(sts_b) < 3 or obs_b.all() or not obs_b.any():
                continue
            P = partitions(sts_b, int(obs_b.sum()), np.random.default_rng(SEED))
            i = int(np.flatnonzero((P == obs_b).all(1))[0])
            coh = Coherence(Z[np.isin(rst, sts_b)], rst[np.isin(rst, sts_b)], sts_b)
            d = np.array([coh.d(p) for p in P])
            nn = np.argsort(np.abs(d - d[i]), kind="stable")[:K_NN + 1]
            for a in SUBS:
                if a == b or (y[sc == a].min() == y[sc == a].max() if (sc == a).any() else True):
                    continue
                s = oof(F, y, sc, donors, a); mb = (sc == b) & np.isfinite(s)
                au = partition_aurocs(P, s[mb], st[mb], donors[mb], sts_b)
                rec = {"threshold": thr, "train": a, "test": b, "primary": (a, b) in PRIMARY,
                       "n_train_nuclei": int((sc == a).sum()), "n_test_nuclei": int(mb.sum()),
                       "n_test_supertypes": len(sts_b), "n_partitions": len(P), "n_donors": len(set(donors[mb])),
                       "auroc_obs": float(au[i]), "matched_auroc_mean": float(au[nn].mean()),
                       "P_coherence_matched": float(np.mean(au[nn] >= au[i] - 1e-12)),
                       "P_unconditional": float(np.mean(au >= au[i] - 1e-12)),
                       **{f"P_{k_}": v for k_, v in identity_null.all_p(au, d, i, K_NN).items()}}
                out.append(rec); print("   ", {k_: (round(v, 4) if isinstance(v, float) else v) for k_, v in rec.items()}, flush=True)
    pd.DataFrame(out).to_csv(os.path.join(TAB, "gse_transfer_replication.csv"), index=False)
    print("EXIT 0", flush=True)


if __name__ == "__main__":
    main()
