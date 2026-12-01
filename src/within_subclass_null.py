"""
within_subclass_null.py — label-permutation null for the WITHIN-subclass
classification.

The cross-subclass null showed that the reference for these AUROC values is not
0.5 but ~0.78 (excitatory) and ~0.70 (inhibitory), because chromatin encodes
cell-type identity and any partition of supertypes is partly separable. The
within-subclass analysis is the study's cleanest claim and is exposed to the
same question at a smaller scale: supertypes within one subclass also differ in
chromatin, so a random partition of them may separate too.

The permutation is done within a subclass: the vulnerable/resistant labels of
that subclass's supertypes are reassigned among themselves, holding the counts
fixed, and the donor-grouped cross-validation is repeated.

Power is the binding constraint and is reported rather than hidden. A subclass
with n supertypes split k/(n−k) admits only C(n,k) distinct assignments — 4 for
a 3/1 split, 2 for 1/1 — so the smallest attainable P value can be far above
0.05 no matter how many permutations are drawn. Where C(n,k) ≤ MAX_ENUM every
distinct assignment is enumerated and the test is exact; otherwise assignments
are sampled. Both the count of distinct assignments and the minimum attainable
P are written out, so an underpowered subclass cannot be read as a negative
result.

MAX_ENUM is set above the largest subclass in this taxonomy (Vip, 11,440
assignments), so every test is exact. An earlier run sampled 200 assignments
where C(n,k) > 300, which put a floor of 1/201 under P for Sst, Vip and Pvalb:
Sst sat on that floor (no sampled assignment reached the observed value), so its
P and every q derived from it measured the permutation budget, not the data.
Assignments are scored in parallel (N_JOBS, default all cores); each fit is
deterministic, so the result does not depend on the worker count.

Results are appended to disk as each subclass finishes, so a long run that dies
partway still leaves what it computed.

Output: results/tables/within_subclass_null.csv and
        results/tables/within_subclass_null_distributions.csv.gz (every null value)
"""
import os, sys, itertools
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import io_utils
from vuln_auroc_traceable import labels_from_axis, ARMS

from joblib import Parallel, delayed
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold

ROOT = os.path.dirname(HERE)
TAB = os.path.join(ROOT, "results", "tables")
OUT = os.path.join(TAB, "within_subclass_null.csv")
SEED = 0
N_PERM = 200            # used only if a subclass exceeds MAX_ENUM
MAX_ENUM = 20000        # enumerate exhaustively at or below this many assignments
N_JOBS = int(os.environ.get("N_JOBS", "-1"))


def auroc_grouped(X, y, groups, n_splits=5):
    y = np.asarray(y); groups = np.asarray(groups)
    if len(np.unique(y)) < 2:
        return None
    nd = min(n_splits, len(np.unique(groups[y == 1])), len(np.unique(groups[y == 0])))
    if nd < 2:
        return None
    aucs = []
    for tr, te in GroupKFold(n_splits=nd).split(X, y, groups=groups):
        if len(np.unique(y[tr])) < 2 or len(np.unique(y[te])) < 2:
            continue
        clf = LogisticRegression(max_iter=500, C=0.5, random_state=SEED).fit(X[tr], y[tr])
        aucs.append(roc_auc_score(y[te], clf.predict_proba(X[te])[:, 1]))
    return float(np.mean(aucs)) if aucs else None


def assignments(sts, k, rng):
    """Distinct vulnerable-label assignments over `sts`, choosing k of them.
    Exhaustive when the count is small, sampled otherwise."""
    from math import comb
    total = comb(len(sts), k)
    if total <= MAX_ENUM:
        return [set(c) for c in itertools.combinations(sts, k)], total, True
    seen, out = set(), []
    while len(out) < N_PERM:
        c = frozenset(rng.choice(sts, k, replace=False))
        if c not in seen:
            seen.add(c); out.append(set(c))
    return out, total, False


def main():
    rows, dist_rows = [], []
    if os.path.exists(OUT):
        os.remove(OUT)

    for tag, cfg in ARMS.items():
        if not os.path.exists(cfg["dev"]):
            print(f"[skip] {tag}"); continue
        dev = np.load(cfg["dev"])
        obs = pd.read_csv(cfg["obs"])
        axis = pd.read_csv(cfg["axis"])
        lab = labels_from_axis(axis, "sign_all")
        sub_of = dict(zip(axis["supertype"], axis["subclass"]))
        obs = obs.assign(lab=obs["supertype"].map(lab),
                         sc=obs["supertype"].map(sub_of))
        print(f"\n===== {tag} =====", flush=True)

        for sc in sorted(obs["sc"].dropna().unique()):
            m = ((obs["sc"] == sc) & obs["lab"].notna()).to_numpy()
            if m.sum() == 0:
                continue
            sub = obs[m]
            sts = sorted(sub["supertype"].unique())
            st_lab = {s: (sub.loc[sub.supertype == s, "lab"].iloc[0] == "vulnerable")
                      for s in sts}
            k = sum(st_lab.values())
            if k == 0 or k == len(sts):
                continue

            X = dev[m]; g = sub["donor"].to_numpy(); stv = sub["supertype"].to_numpy()
            y_obs = np.array([st_lab[s] for s in stv]).astype(int)
            observed = auroc_grouped(X, y_obs, g)
            if observed is None:
                continue

            rng = np.random.default_rng(SEED)
            perms, total, exact = assignments(sts, k, rng)
            vals = Parallel(n_jobs=N_JOBS)(
                delayed(auroc_grouped)(X, np.isin(stv, list(a)).astype(int), g)
                for a in perms)
            null = np.array([v for v in vals if v is not None])
            dist_rows.append(pd.DataFrame({"class": tag, "subclass": sc, "auroc": null}))
            n_ge = int((null >= observed - 1e-12).sum())
            p = n_ge / len(null) if exact else (n_ge + 1) / (len(null) + 1)
            min_p = 1.0 / total if exact else 1.0 / (N_PERM + 1)

            rows.append({
                "class": tag, "subclass": sc, "n_supertypes": len(sts),
                "n_vulnerable": int(k), "n_cells": int(m.sum()),
                "n_donors": int(sub["donor"].nunique()),
                "observed_auroc": round(observed, 4),
                "null_mean": round(float(null.mean()), 4),
                "null_sd": round(float(null.std()), 4),
                "null_max": round(float(null.max()), 4),
                "n_distinct_assignments": int(total),
                "n_tested": len(null), "exhaustive": exact,
                "n_ge_observed": n_ge, "p_value": round(float(p), 4),
                "min_attainable_p": round(float(min_p), 4),
                "z": round(float((observed - null.mean()) / (null.std() + 1e-12)), 2),
            })
            pd.DataFrame(rows).to_csv(OUT, index=False)   # incremental
            r = rows[-1]
            print(f"  {sc:12s} obs {r['observed_auroc']:.3f} | null {r['null_mean']:.3f}"
                  f" ± {r['null_sd']:.3f} | z {r['z']:+.2f} | p {r['p_value']:.3f}"
                  f" (min {r['min_attainable_p']:.3f}, {'exact' if exact else 'sampled'},"
                  f" {total} assignments)", flush=True)

    df = pd.DataFrame(rows)
    io_utils.save_table(df, "within_subclass_null")
    # every null value, for plotting the full distributions (Fig. 4)
    pd.concat(dist_rows, ignore_index=True).to_csv(
        os.path.join(TAB, "within_subclass_null_distributions.csv.gz"), index=False)
    print("\n==== summary ====")
    powered = df[df.min_attainable_p <= 0.05]
    print(f"subclasses tested: {len(df)}; adequately powered (min attainable P <= 0.05): {len(powered)}")
    if len(powered):
        sig = powered[powered.p_value < 0.05]
        print(f"  of those, observed exceeds its own null at P < 0.05: {len(sig)}/{len(powered)}")
        print(powered[["class", "subclass", "observed_auroc", "null_mean", "z",
                       "p_value", "min_attainable_p", "n_distinct_assignments"]]
              .to_string(index=False))
    under = df[df.min_attainable_p > 0.05]
    if len(under):
        print(f"\nunderpowered (cannot reach P < 0.05 by construction): "
              f"{', '.join(under['class'].str[:3] + ' ' + under.subclass)}")


if __name__ == "__main__":
    main()
