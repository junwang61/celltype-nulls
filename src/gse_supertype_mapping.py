"""
gse_supertype_mapping.py — map GSE214979 inhibitory nuclei to SEA-AD supertypes
from their RNA (the same nuclei carry the snATAC used for motif deviations).

Reference: SEA-AD MTG snRNA-only inhibitory nuclei (10x v3/v3.1), up to
PER_ST per supertype, raw UMIs. Both sides: counts per 10k, log1p, genes matched
by name; the HVG most variable reference genes; z-scored with reference
moments; PCA (N_PC) fitted on the reference; multinomial logistic regression on
the PCs. Accuracy is estimated on reference donors held out from fitting.

Output: data/sc/GSE214979/_prep_inh/inh_supertype_pred.csv
        results/tables/gse_supertype_mapping_accuracy.csv
"""
import os, sys
import numpy as np
import pandas as pd
import h5py
import scipy.sparse as sp
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from identity_matched_null import load_rna_obs
from identity_structure_test import cat_col, RNA, TAB

ROOT = os.path.dirname(HERE)
GSE_RNA = os.path.join(ROOT, "data", "sc", "GSE214979", "rna.h5ad")
INH_OBS = os.path.join(ROOT, "data", "sc", "GSE214979", "_prep_inh", "inh_obs.csv")
OUT = os.path.join(ROOT, "data", "sc", "GSE214979", "_prep_inh", "inh_supertype_pred.csv")
PER_ST, HVG, N_PC, SEED = 1500, 3000, 50, 0


def read_rows(grp, rows, ncol):
    ip = grp["indptr"]; rows = np.asarray(rows)
    data, ind, ptr = [], [], [0]
    for r in rows:
        a, b = int(ip[r]), int(ip[r + 1])
        data.append(grp["data"][a:b]); ind.append(grp["indices"][a:b]); ptr.append(ptr[-1] + b - a)
    return sp.csr_matrix((np.concatenate(data).astype(np.float32), np.concatenate(ind), np.array(ptr)),
                         shape=(len(rows), ncol))


def lognorm(M):
    s = np.asarray(M.sum(1)).ravel(); s[s == 0] = 1
    M = sp.diags(1e4 / s) @ M
    M.data = np.log1p(M.data)
    return M


def genes(path):
    with h5py.File(path, "r") as f:
        return np.array([x.decode() if isinstance(x, bytes) else x for x in f["var"][f["var"].attrs["_index"]][:]])


def main():
    ro = load_rna_obs()
    with h5py.File(RNA, "r") as f:
        ro["subclass"] = cat_col(f, "Subclass")
    rng = np.random.default_rng(SEED)
    m = (ro.cls == "Neuronal: GABAergic").to_numpy() & ro.supertype.notna().to_numpy()
    rows = []
    for st, g in ro[m].groupby("supertype"):
        ix = g.index.to_numpy(); rows.append(rng.choice(ix, min(len(ix), PER_ST), replace=False))
    rows = np.sort(np.concatenate(rows)); print(f"reference nuclei {len(rows)}", flush=True)
    g_ref, g_gse = genes(RNA), genes(GSE_RNA)
    common = np.array(sorted(set(g_ref) & set(g_gse)))
    i_ref = pd.Series(np.arange(len(g_ref)), index=g_ref).loc[common].to_numpy()
    i_gse = pd.Series(np.arange(len(g_gse)), index=g_gse).loc[common].to_numpy()
    with h5py.File(RNA, "r") as f:
        R = lognorm(read_rows(f["layers"]["UMIs"], rows, len(g_ref)))[:, i_ref].tocsc()
    meta = ro.loc[rows, ["supertype", "subclass", "donor"]].reset_index(drop=True)
    mu = np.asarray(R.mean(0)).ravel(); var = np.asarray(R.multiply(R).mean(0)).ravel() - mu ** 2
    hv = np.argsort(-(var / (mu + 1e-3)))[:HVG]; hv = hv[mu[hv] > 0.01]
    sd = np.sqrt(var[hv]); sd[sd == 0] = 1
    Xr = (R[:, hv].toarray() - mu[hv]) / sd

    donors = meta.donor.unique(); rng.shuffle(donors); test_d = set(donors[: len(donors) // 5])
    te = meta.donor.isin(test_d).to_numpy()
    pca = PCA(N_PC, random_state=SEED).fit(Xr[~te])
    clf = LogisticRegression(max_iter=1000, C=1.0).fit(pca.transform(Xr[~te]), meta.supertype[~te])
    pred = clf.predict(pca.transform(Xr[te])); sub_of = dict(zip(meta.supertype, meta.subclass))
    acc = {"supertype_accuracy_heldout_donors": float(np.mean(pred == meta.supertype[te])),
           "subclass_accuracy_heldout_donors": float(np.mean([sub_of[p] for p in pred] == meta.subclass[te].to_numpy())),
           "n_reference": len(rows), "n_genes": len(hv)}
    print(acc, flush=True)
    pca = PCA(N_PC, random_state=SEED).fit(Xr)
    clf = LogisticRegression(max_iter=1000, C=1.0).fit(pca.transform(Xr), meta.supertype)

    q = pd.read_csv(INH_OBS)
    with h5py.File(GSE_RNA, "r") as f:
        Q = lognorm(read_rows(f["X"], q["row"].to_numpy(), len(g_gse)))[:, i_gse].tocsc()
    Xq = (Q[:, hv].toarray() - mu[hv]) / sd
    P = clf.predict_proba(pca.transform(Xq))
    q["pred_supertype"] = clf.classes_[P.argmax(1)]; q["pred_prob"] = P.max(1)
    q["pred_subclass"] = q.pred_supertype.map(sub_of)
    q.to_csv(OUT, index=False)
    acc.update({"gse_nuclei": len(q), "gse_frac_prob_ge_0.5": float(np.mean(q.pred_prob >= 0.5))})
    pd.DataFrame([acc]).to_csv(os.path.join(TAB, "gse_supertype_mapping_accuracy.csv"), index=False)
    print(acc); print(q.pred_subclass.value_counts().to_dict(), flush=True)
    print("EXIT 0", flush=True)


if __name__ == "__main__":
    main()
