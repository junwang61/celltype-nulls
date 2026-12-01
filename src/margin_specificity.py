"""
margin_specificity.py — is the narrowing of the donor margin with pathology
specific to the vulnerable/resistant contrast?

phenotype_anchoring.py scores each donor by a model fitted on every other donor
and takes the margin between that donor's vulnerable and resistant nuclei; the
margin falls with pseudo-progression. That is read as a property of the
vulnerability contrast. It would equally appear if disease (or lower data
quality in late-stage tissue) blurred the chromatin distinction between ANY two
groups of supertypes.

Here the same donor-held-out margin is computed for the observed partition and
for the label-permutation partitions of extra_panels_data.py (same seed, same
order), and for each partition the Spearman correlation of margin with
pseudo-progression is taken. The observed correlation is then compared with the
distribution over random partitions, before and after adjusting the margin for
donor-level ATAC quality (median TSS enrichment, median fragments per nucleus).

Donors are held out in FOLDS donor-grouped folds (default 10) rather than one at
a time: every donor is still scored by a model that never saw it, and the
observed and random partitions go through the identical procedure. (Leave-one-
donor-out costs 86 fits per partition, about two hours each on this data.) The
observed partition's margins are compared with the leave-one-donor-out margins
of phenotype_anchoring.py as a check.

Output: results/tables/margin_specificity_partitions.csv (one row per partition)
        results/tables/margin_specificity.csv            (summary)
"""
import os, sys
os.environ.setdefault("OMP_NUM_THREADS", "1"); os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import numpy as np
import pandas as pd
import h5py
from joblib import Parallel, delayed
from scipy import stats
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from vuln_auroc_traceable import labels_from_axis, ARMS

ROOT = os.path.dirname(HERE)
TAB = os.path.join(ROOT, "results", "tables")
ATAC = os.path.join(ROOT, "data", "sc_raw", "SEAAD_MTG", "MTG_ATAC_final.h5ad")
SEED = 0
N_PERM = int(os.environ.get("N_PERM", "95"))       # first N of the 200 permutations
FOLDS = int(os.environ.get("FOLDS", "10"))
N_JOBS = int(os.environ.get("N_JOBS", "96"))


def col(f, k):
    g = f["obs"][k]
    if isinstance(g, h5py.Group):
        c = np.array([x.decode() if isinstance(x, bytes) else x for x in g["categories"][:]], dtype=object)
        return c[g["codes"][:]]
    return g[:]


def donor_table():
    with h5py.File(ATAC, "r") as f:
        d = pd.DataFrame({"donor": col(f, "Donor ID"),
                          "cps": pd.to_numeric(col(f, "Continuous Pseudo-progression Score"), errors="coerce"),
                          "tss": pd.to_numeric(col(f, "ATAC_TSS_enrichment_score"), errors="coerce"),
                          "frag": pd.to_numeric(col(f, "ATAC_Median_high_quality_fragments_per_cell"), errors="coerce")})
    return d.groupby("donor").agg(cps=("cps", "first"), tss=("tss", "median"), frag=("frag", "median"))


def margins(X, y, donors, uds):
    s = np.full(len(y), np.nan)
    for tr, te in GroupKFold(n_splits=FOLDS).split(X, y, groups=donors):
        s[te] = LogisticRegression(max_iter=500, C=0.5, random_state=SEED).fit(X[tr], y[tr]).decision_function(X[te])
    out = np.full(len(uds), np.nan)
    for i, d in enumerate(uds):
        m = donors == d
        if y[m].min() != y[m].max():
            out[i] = s[m & (y == 1)].mean() - s[m & (y == 0)].mean()
    return out


def resid(v, Z):
    ok = np.isfinite(v) & np.all(np.isfinite(Z), axis=1)
    r = np.full(len(v), np.nan)
    A = np.column_stack([np.ones(ok.sum()), Z[ok]])
    r[ok] = v[ok] - A @ np.linalg.lstsq(A, v[ok], rcond=None)[0]
    return r


def main():
    dt = donor_table()
    summary, allrows = [], []
    for tag, cfg in ARMS.items():
        dev = np.load(cfg["dev"]); obs = pd.read_csv(cfg["obs"]); axis = pd.read_csv(cfg["axis"])
        lab = labels_from_axis(axis, "sign_all")
        keep = obs.supertype.map(lab).notna().to_numpy()
        o = obs[keep].reset_index(drop=True); X = dev[keep]
        y = (o.supertype.map(lab) == "vulnerable").astype(int).to_numpy()
        donors = o.donor.to_numpy(); uds = np.array(sorted(set(donors)))
        st = np.unique(o.supertype.to_numpy()); st_lab = {s: y[o.supertype.to_numpy() == s][0] for s in st}
        labels = np.array([st_lab[s] for s in st])
        rng = np.random.default_rng(SEED)
        maps = [dict(zip(st, labels))] + [dict(zip(st, rng.permutation(labels))) for _ in range(200)][:N_PERM]
        ys = [np.array([m[s] for s in o.supertype]) for m in maps]
        print(f"[{tag}] {len(maps)} partitions x {len(uds)} donors", flush=True)
        M = np.array(Parallel(n_jobs=N_JOBS)(delayed(margins)(X, yy, donors, uds) for yy in ys))
        d = dt.reindex(uds); cps = d.cps.to_numpy(); Z = d[["tss", "frag"]].to_numpy(float)
        pa = pd.read_csv(os.path.join(TAB, f"phenotype_anchoring_{tag[:3]}.csv")).set_index("donor").reindex(uds)
        ok2 = np.isfinite(M[0]) & np.isfinite(pa.margin.to_numpy())
        print(f"  observed margins vs leave-one-donor-out (phenotype_anchoring): "
              f"r = {np.corrcoef(M[0][ok2], pa.margin.to_numpy()[ok2])[0, 1]:.3f}", flush=True)
        ok = np.isfinite(cps)
        rho = np.array([stats.spearmanr(m[ok], cps[ok], nan_policy="omit")[0] for m in M])
        rho_adj = np.array([stats.spearmanr(resid(m, Z)[ok], cps[ok], nan_policy="omit")[0] for m in M])
        rho_q = stats.spearmanr(d.tss[ok], cps[ok])[0], stats.spearmanr(d.frag[ok], cps[ok])[0]
        for i in range(len(maps)):
            allrows.append({"class": tag, "partition": i, "observed": i == 0,
                            "rho_margin_cps": rho[i], "rho_margin_cps_qc_adjusted": rho_adj[i],
                            "mean_margin": float(np.nanmean(M[i]))})
        rec = {"class": tag, "n_partitions_random": len(maps) - 1,
               "observed_rho": rho[0], "random_rho_mean": float(rho[1:].mean()), "random_rho_sd": float(rho[1:].std()),
               "frac_random_as_negative": float((rho[1:] <= rho[0]).mean()),
               "frac_random_negative": float((rho[1:] < 0).mean()),
               "observed_rho_qc_adj": rho_adj[0], "random_rho_qc_adj_mean": float(rho_adj[1:].mean()),
               "frac_random_as_negative_qc_adj": float((rho_adj[1:] <= rho_adj[0]).mean()),
               "rho_tss_cps": rho_q[0], "rho_frag_cps": rho_q[1]}
        summary.append(rec)
        print("   ", {k: (round(v, 4) if isinstance(v, float) else v) for k, v in rec.items()}, flush=True)
        pd.DataFrame(summary).to_csv(os.path.join(TAB, "margin_specificity.csv"), index=False)
    pd.DataFrame(allrows).to_csv(os.path.join(TAB, "margin_specificity_partitions.csv"), index=False)
    pd.DataFrame(summary).to_csv(os.path.join(TAB, "margin_specificity.csv"), index=False)
    print("EXIT 0", flush=True)


if __name__ == "__main__":
    main()
