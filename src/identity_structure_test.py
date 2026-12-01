"""
identity_structure_test.py — is the vulnerable/resistant partition special in
chromatin, or already special in cell identity?

The label-permutation nulls (cross-subclass: extra_panels_data.py; within
subclass: within_subclass_null.py) compare the observed partition of supertypes
with random partitions. A random partition mixes supertypes that are far apart
in identity, so it is harder to separate than any partition that groups
neighbouring supertypes. If the vulnerable supertypes are neighbours — a
coherent branch of the taxonomy — the observed partition beats the null in ANY
molecular modality, and exceeding the null says nothing specific about
chromatin.

For every partition that the nulls scored, this script scores the same
partition with two identity representations that do not use motif features:

  multivi   the atlas' 22-d joint latent (X_MultiVI), same nuclei as the motif run
  rna       the atlas' 20-d snRNA latent (X_scVI of MTG_RNA_final.h5ad), snRNA-only
            nuclei (10x v3/v3.1; multiome nuclei excluded): different nuclei,
            different assay, same donors and supertypes

with the classifier, cross-validation and AUROC definition of the original test.
It then asks (i) where the observed partition ranks in identity space, and (ii)
whether its motif AUROC exceeds what its identity separability predicts.

(ii) is answered in `conditional` mode with the tests of identity_null.py over
the K partitions nearest in logit RNA AUROC (K = 25-200): the raw nearest-
neighbour rank (knn), and the local-linear and local location-scale tests, which
remove the local trend of motif on RNA AUROC. knn is biased at the coherent edge
where real vulnerability sits (calibration_identity_null.py); local_linear is
the test reported. The quadratic residual kept in the first summary is NOT used
for inference: it is unreliable near the RNA AUROC ceiling.

X_MultiVI in MTG_ATAC_final.h5ad does not carry identity (it predicts subclass
no better than the majority class), so the multivi columns are reported but
not interpreted.

Outputs: results/tables/identity_structure_partitions.csv.gz (every partition)
         results/tables/identity_structure_test.csv          (summary)
         results/tables/identity_structure_conditional.csv   (conditional mode)

Usage:   python src/identity_structure_test.py              # score all partitions
         python src/identity_structure_test.py conditional  # identity-matched tests
"""
import os, sys, itertools
os.environ.setdefault("OMP_NUM_THREADS", "1"); os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import numpy as np
import pandas as pd
import h5py
from joblib import Parallel, delayed
from scipy import stats
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from vuln_auroc_traceable import labels_from_axis, ARMS
from within_subclass_null import auroc_grouped

ROOT = os.path.dirname(HERE)
TAB = os.path.join(ROOT, "results", "tables")
ATAC = os.path.join(ROOT, "data", "sc_raw", "SEAAD_MTG", "MTG_ATAC_final.h5ad")
RNA = os.path.join(ROOT, "data", "sc_raw", "SEAAD_MTG", "MTG_RNA_final.h5ad")
SEED = 0
N_PERM = 200                     # as extra_panels_data.py
SUBCLASSES = {"inhibitory": ["Sst", "Vip", "Pvalb", "Lamp5"], "excitatory": ["L2/3 IT", "L5 IT"]}
N_JOBS = int(os.environ.get("N_JOBS", "96"))


def cat_col(f, key):
    g = f["obs"][key]
    if "__categories" in f["obs"] and key in f["obs"]["__categories"]:      # anndata < 0.8 encoding
        cats = np.array([c.decode() if isinstance(c, bytes) else c for c in f["obs"]["__categories"][key][:]], dtype=object)
        codes = g[:]
        return np.where(codes >= 0, cats[np.clip(codes, 0, None)], None)
    if isinstance(g, h5py.Group):
        cats = np.array([c.decode() if isinstance(c, bytes) else c for c in g["categories"][:]], dtype=object)
        codes = g["codes"][:]
        out = np.where(codes >= 0, cats[np.clip(codes, 0, None)], None)
        return out
    v = g[:]
    return np.array([x.decode() if isinstance(x, bytes) else x for x in v], dtype=object)


def rows_of(ds, idx):
    order = np.argsort(idx)
    out = np.empty((len(idx), ds.shape[1]), dtype=np.float64)
    out[order] = ds[np.sort(idx)]
    return out


def pooled_auroc(X, y, groups, n_splits=5):
    """Pooled out-of-fold AUROC, as extra_panels_data.cv_scores/permutation_null."""
    s = np.full(len(y), np.nan)
    for tr, te in GroupKFold(n_splits=n_splits).split(X, y, groups=groups):
        if len(np.unique(y[tr])) < 2:
            continue
        clf = LogisticRegression(max_iter=500, C=0.5, random_state=SEED).fit(X[tr], y[tr])
        s[te] = clf.decision_function(X[te])
    ok = ~np.isnan(s)
    if len(np.unique(y[ok])) < 2:
        return np.nan
    return float(roc_auc_score(y[ok], s[ok]))


def rna_sample(rna_obs, Z, cls_mask_fn, donors, n, rng):
    m = cls_mask_fn(rna_obs) & rna_obs.donor.isin(donors).to_numpy()
    idx = np.flatnonzero(m)
    if len(idx) > n:
        idx = np.sort(rng.choice(idx, n, replace=False))
    return idx


def residual_p(motif, ident, obs_i):
    """P of the observed partition's motif AUROC given its identity AUROC:
    rank of its residual from a quadratic fit of motif on identity."""
    ok = np.isfinite(motif) & np.isfinite(ident)
    c = np.polyfit(ident[ok], motif[ok], 2)
    r = motif - np.polyval(c, ident)
    return float((r[ok] >= r[obs_i] - 1e-12).mean()), float(r[obs_i]), float(np.nanstd(r[ok]))


def summarise(rows, tag, test, motif, mv, rn, obs_i):
    def pr(v):
        ok = np.isfinite(v)
        return float((v[ok] >= v[obs_i] - 1e-12).mean())
    rec = {"class": tag, "test": test, "n_partitions": len(motif),
           "motif_obs": motif[obs_i], "motif_P": pr(motif),
           "multivi_obs": mv[obs_i], "multivi_null_mean": float(np.nanmean(np.delete(mv, obs_i))), "multivi_P": pr(mv),
           "rna_obs": rn[obs_i], "rna_null_mean": float(np.nanmean(np.delete(rn, obs_i))), "rna_P": pr(rn),
           "rho_motif_multivi": stats.spearmanr(motif, mv, nan_policy="omit")[0],
           "rho_motif_rna": stats.spearmanr(motif, rn, nan_policy="omit")[0]}
    rec["motif_given_multivi_P"], rec["motif_resid_multivi"], rec["resid_sd_multivi"] = residual_p(motif, mv, obs_i)
    rec["motif_given_rna_P"], rec["motif_resid_rna"], rec["resid_sd_rna"] = residual_p(motif, rn, obs_i)
    rows.append(rec)
    print("   ", {k: (round(v, 4) if isinstance(v, float) else v) for k, v in rec.items()}, flush=True)


def main():
    print("loading RNA obs ...", flush=True)
    with h5py.File(RNA, "r") as f:
        rna_obs = pd.DataFrame({"cls": cat_col(f, "Class"), "subclass": cat_col(f, "Subclass"),
                                "supertype": cat_col(f, "Supertype"), "donor": cat_col(f, "Donor ID")})
        rna_obs["method"] = cat_col(f, "method")
    # snRNA-only nuclei: multiome nuclei are the same nuclei as the motif run, so they are excluded
    rna_obs.loc[rna_obs.method == "10xMulti", ["cls", "supertype"]] = None
    print(rna_obs.cls.value_counts().to_dict(), flush=True)

    summary, parts = [], []
    for tag, cfg in ARMS.items():
        print(f"\n===== {tag} =====", flush=True)
        dev = np.load(cfg["dev"]); obs = pd.read_csv(cfg["obs"]); axis = pd.read_csv(cfg["axis"])
        lab = labels_from_axis(axis, "sign_all"); sub_of = dict(zip(axis.supertype, axis.subclass))
        with h5py.File(ATAC, "r") as f:
            MV = rows_of(f["obsm"]["X_MultiVI"], obs["row"].to_numpy())
        rng = np.random.default_rng(SEED)
        cls_name = "Neuronal: Glutamatergic" if tag == "excitatory" else "Neuronal: GABAergic"
        rmask_cls = lambda o: (o.cls == cls_name).to_numpy() & o.supertype.isin(set(lab)).to_numpy()
        ridx = rna_sample(rna_obs, None, rmask_cls, set(obs.donor), len(obs), rng)
        with h5py.File(RNA, "r") as f:
            ZR = rows_of(f["obsm"]["X_scVI"], ridx)
        ro = rna_obs.iloc[ridx].reset_index(drop=True)
        print(f"  RNA nuclei {len(ro)} from {ro.donor.nunique()} donors, {ro.supertype.nunique()} supertypes", flush=True)

        # ---- cross-subclass: observed + the 200 permutations of extra_panels_data.py
        keep = obs.supertype.map(lab).notna().to_numpy()
        o2 = obs[keep].reset_index(drop=True); X, M = dev[keep], MV[keep]
        y = (o2.supertype.map(lab) == "vulnerable").astype(int).to_numpy(); g = o2.donor.to_numpy()
        st = np.unique(o2.supertype.to_numpy()); st_lab = {s: y[o2.supertype.to_numpy() == s][0] for s in st}
        labels = np.array([st_lab[s] for s in st])
        prng = np.random.default_rng(SEED)
        maps = [dict(zip(st, labels))] + [dict(zip(st, prng.permutation(labels))) for _ in range(N_PERM)]
        rk = ro.supertype.isin(set(st)).to_numpy(); ro2 = ro[rk]; ZR2 = ZR[rk]; gr = ro2.donor.to_numpy()

        def score(mp):
            ya = np.array([mp[s] for s in o2.supertype]); yr = np.array([mp[s] for s in ro2.supertype])
            return (pooled_auroc(X, ya, g), pooled_auroc(M, ya, g), pooled_auroc(ZR2, yr, gr))
        res = np.array(Parallel(n_jobs=N_JOBS)(delayed(score)(mp) for mp in maps))
        summarise(summary, tag, "cross-subclass", res[:, 0], res[:, 1], res[:, 2], 0)
        parts.append(pd.DataFrame({"class": tag, "test": "cross-subclass", "partition": range(len(maps)),
                                   "observed": [True] + [False] * N_PERM,
                                   "auroc_motif": res[:, 0], "auroc_multivi": res[:, 1], "auroc_rna": res[:, 2]}))

        # ---- within subclass: every assignment, in within_subclass_null.py order
        dist = pd.read_csv(os.path.join(TAB, "within_subclass_null_distributions.csv.gz"))
        obs_l = obs.assign(lab=obs.supertype.map(lab), sc=obs.supertype.map(sub_of))
        for sc in SUBCLASSES[tag]:
            m = ((obs_l.sc == sc) & obs_l.lab.notna()).to_numpy()
            sub = obs_l[m]; sts = sorted(sub.supertype.unique())
            vul = tuple(s for s in sts if sub.loc[sub.supertype == s, "lab"].iloc[0] == "vulnerable")
            combos = list(itertools.combinations(sts, len(vul))); obs_i = combos.index(vul)
            motif = dist[(dist["class"] == tag) & (dist.subclass == sc)].auroc.to_numpy()
            assert len(motif) == len(combos), (sc, len(motif), len(combos))
            Xs, Ms, gs, stv = dev[m], MV[m], sub.donor.to_numpy(), sub.supertype.to_numpy()
            # the stored null must reproduce: re-score the observed partition
            chk = auroc_grouped(Xs, np.isin(stv, vul).astype(int), gs)
            assert abs(chk - motif[obs_i]) < 1e-9, (sc, chk, motif[obs_i])
            rsel = np.flatnonzero((rna_obs.supertype.isin(sts) & rna_obs.donor.isin(set(sub.donor))).to_numpy())
            if len(rsel) > max(len(sub), 6000):
                rsel = np.sort(rng.choice(rsel, max(len(sub), 6000), replace=False))
            with h5py.File(RNA, "r") as f:
                Zs = rows_of(f["obsm"]["X_scVI"], rsel)
            rs = rna_obs.supertype.to_numpy()[rsel]; rg = rna_obs.donor.to_numpy()[rsel]

            def score_w(a):
                return (auroc_grouped(Ms, np.isin(stv, a).astype(int), gs),
                        auroc_grouped(Zs, np.isin(rs, a).astype(int), rg))
            res = np.array(Parallel(n_jobs=N_JOBS)(delayed(score_w)(a) for a in combos), dtype=float)
            print(f"  {sc}: {len(combos)} partitions, observed #{obs_i}, RNA nuclei {len(rsel)}", flush=True)
            summarise(summary, tag, f"within {sc}", motif, res[:, 0], res[:, 1], obs_i)
            parts.append(pd.DataFrame({"class": tag, "test": f"within {sc}", "partition": range(len(combos)),
                                       "observed": np.arange(len(combos)) == obs_i,
                                       "vulnerable_set": [";".join(a) for a in combos],
                                       "auroc_motif": motif, "auroc_multivi": res[:, 0], "auroc_rna": res[:, 1]}))
            pd.DataFrame(summary).to_csv(os.path.join(TAB, "identity_structure_test.csv"), index=False)

    pd.concat(parts, ignore_index=True).to_csv(os.path.join(TAB, "identity_structure_partitions.csv.gz"), index=False)
    pd.DataFrame(summary).to_csv(os.path.join(TAB, "identity_structure_test.csv"), index=False)
    print("\nEXIT 0", flush=True)


def conditional():
    from sklearn.isotonic import IsotonicRegression
    import identity_null
    p = pd.read_csv(os.path.join(TAB, "identity_structure_partitions.csv.gz"))
    rows = []
    for (tag, test), d in p.groupby(["class", "test"], sort=False):
        d = d.reset_index(drop=True); i = int(np.flatnonzero(d.observed)[0])
        m = d.auroc_motif.to_numpy(); r = np.clip(d.auroc_rna.to_numpy(), 1e-6, 1 - 1e-6)
        lr = np.log(r / (1 - r))
        rec = {"class": tag, "test": test, "n_partitions": len(d), "motif_obs": m[i],
               "motif_P_unconditional": float(np.mean(m >= m[i] - 1e-12)),
               "rna_obs": r[i], "rna_P": float(np.mean(r >= r[i] - 1e-12)),
               "rho_motif_rna": stats.spearmanr(m, r)[0]}
        for k in (25, 50, 100, 200):
            if k < len(d):
                rec.update({f"P_{meth}_K{k}": v for meth, v in identity_null.all_p(m, lr, i, k).items()})
        res = m - IsotonicRegression(increasing=True).fit(r, m).predict(r)
        rec["motif_excess_over_identity"] = float(res[i])
        top = r >= r[i] - 1e-12
        rec["n_rna_ge_obs"] = int(top.sum()) - 1; rec["n_rna_ge_obs_and_motif_ge_obs"] = int(np.sum(m[top] >= m[i] - 1e-12)) - 1
        rows.append(rec)
    out = pd.DataFrame(rows)
    out.to_csv(os.path.join(TAB, "identity_structure_conditional.csv"), index=False)
    print(out.round(4).to_string(index=False))


if __name__ == "__main__":
    conditional() if sys.argv[1:] == ["conditional"] else main()
