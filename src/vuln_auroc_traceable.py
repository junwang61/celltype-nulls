"""
vuln_auroc_traceable.py — chromatin-only vulnerability classifier, run for BOTH
excitatory and inhibitory nuclei, and reported under BOTH label definitions.

Why two label definitions. The published excitatory AUROC (0.900) was computed
with every supertype labelled by the SIGN of its proportion slope vs
pseudo-progression (24 vulnerable / 18 resistant of 42). The manuscript text
introduces that number immediately after describing the 7 depleted / 1 retained
supertypes that reach FDR < 0.05, so a reader reasonably assumes the classifier
separates those 8. It does not. Both contrasts are reported here so the figure
is traceable to a stated label set:

  sign_all   every supertype, labelled by slope sign          (published protocol)
  fdr_sig    only supertypes significant at FDR < 0.05        (strict contrast)

Labels come from vuln_axis_full_{exc,inh}.csv (full-nuclei proportions), not
from the 30k chromVAR subsample.

Design held identical to the published run: logistic regression (C = 0.5,
max_iter = 500) on chromVAR motif-deviation features, donor-grouped 5-fold CV
(GroupKFold on Donor ID), AUROC per fold. Within-subclass repeats use the same
model on the subset of nuclei from one subclass, which is the identity control:
it asks whether chromatin still separates vulnerable from resistant supertypes
once broad cell-type identity is held fixed.

Output: results/tables/vuln_auroc_traceable.csv
"""
import os, sys
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import io_utils

from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold

ROOT = os.path.dirname(HERE)
TAB = os.path.join(ROOT, "results", "tables")
SEED = 0

ARMS = {
    "excitatory": {
        "dev": os.path.join(ROOT, "data", "sc", "SEAAD_MTG", "exc_motif_dev.npy"),
        "obs": os.path.join(TAB, "exc_cell_obs.csv"),
        "axis": os.path.join(TAB, "vuln_axis_full_exc.csv"),
    },
    "inhibitory": {
        "dev": os.path.join(ROOT, "data", "sc", "SEAAD_MTG_INH", "inh_motif_dev.npy"),
        "obs": os.path.join(ROOT, "data", "sc", "SEAAD_MTG_INH", "inh_cell_obs.csv"),
        "axis": os.path.join(TAB, "vuln_axis_full_inh.csv"),
    },
}


def auroc(X, y, groups, n_splits=5):
    """Donor-grouped CV AUROC. Folds are capped by the number of donors that
    carry each class, so a thin subclass degrades to fewer folds rather than
    producing a leaky or undefined split."""
    y = np.asarray(y); groups = np.asarray(groups)
    if len(np.unique(y)) < 2:
        return None, None, 0
    nd = min(n_splits, len(np.unique(groups[y == 1])), len(np.unique(groups[y == 0])))
    if nd < 2:
        return None, None, 0
    aucs = []
    for tr, te in GroupKFold(n_splits=nd).split(X, y, groups=groups):
        if len(np.unique(y[tr])) < 2 or len(np.unique(y[te])) < 2:
            continue
        clf = LogisticRegression(max_iter=500, C=0.5, random_state=SEED).fit(X[tr], y[tr])
        aucs.append(roc_auc_score(y[te], clf.predict_proba(X[te])[:, 1]))
    if not aucs:
        return None, None, 0
    return float(np.mean(aucs)), float(np.std(aucs)), len(aucs)


def labels_from_axis(axis, scheme):
    """supertype -> 'vulnerable'/'resistant' under one of the two schemes."""
    a = axis.copy()
    if scheme == "fdr_sig":
        a = a[a["significant_FDR05"]]
    return dict(zip(a["supertype"],
                    np.where(a["slope_within_class"] < 0, "vulnerable", "resistant")))


def run_arm(name, cfg, rows):
    dev = np.load(cfg["dev"])
    obs = pd.read_csv(cfg["obs"])
    axis = pd.read_csv(cfg["axis"])
    assert dev.shape[0] == len(obs), f"{name}: dev rows {dev.shape[0]} != obs rows {len(obs)}"
    print(f"\n===== {name} =====", flush=True)
    print(f"  nuclei={dev.shape[0]:,} motifs={dev.shape[1]} donors={obs['donor'].nunique()}", flush=True)

    for scheme in ["sign_all", "fdr_sig"]:
        lab = labels_from_axis(axis, scheme)
        lv = obs["supertype"].map(lab)
        keep = lv.notna().to_numpy()
        y = (lv[keep] == "vulnerable").astype(int).to_numpy()
        n_v = int((np.array([v for v in lab.values()]) == "vulnerable").sum())
        n_r = len(lab) - n_v
        print(f"\n  [{scheme}] supertypes: {n_v} vulnerable / {n_r} resistant | "
              f"nuclei used: {keep.sum():,}", flush=True)

        m, s, k = auroc(dev[keep], y, obs["donor"].to_numpy()[keep])
        rows.append({"class": name, "label_scheme": scheme, "contrast": "cross-subclass (headline)",
                     "n_supertypes_vuln": n_v, "n_supertypes_resist": n_r,
                     "AUROC": None if m is None else round(m, 4),
                     "AUROC_sd": None if s is None else round(s, 4),
                     "n_folds": k, "n_cells": int(keep.sum()),
                     "n_donors": int(obs["donor"][keep].nunique())})
        print(f"    cross-subclass AUROC = {m:.3f} ± {s:.3f} ({k} folds)" if m else
              "    cross-subclass: undefined", flush=True)

        # identity control: repeat within each subclass carrying both labels
        sub_of = dict(zip(axis["supertype"], axis["subclass"]))
        obs_lab = obs.assign(lab=lv, sc=obs["supertype"].map(sub_of))
        for sc in sorted(obs_lab["sc"].dropna().unique()):
            msk = ((obs_lab["sc"] == sc) & obs_lab["lab"].notna()).to_numpy()
            if msk.sum() == 0 or obs_lab.loc[msk, "lab"].nunique() < 2:
                continue
            yy = (obs_lab.loc[msk, "lab"] == "vulnerable").astype(int).to_numpy()
            m2, s2, k2 = auroc(dev[msk], yy, obs_lab.loc[msk, "donor"].to_numpy())
            rows.append({"class": name, "label_scheme": scheme, "contrast": f"within {sc}",
                         "n_supertypes_vuln": int(obs_lab.loc[msk & (lv == "vulnerable").to_numpy(), "supertype"].nunique()),
                         "n_supertypes_resist": int(obs_lab.loc[msk & (lv == "resistant").to_numpy(), "supertype"].nunique()),
                         "AUROC": None if m2 is None else round(m2, 4),
                         "AUROC_sd": None if s2 is None else round(s2, 4),
                         "n_folds": k2, "n_cells": int(msk.sum()),
                         "n_donors": int(obs_lab.loc[msk, "donor"].nunique())})
            if m2 is not None:
                print(f"    within {sc:12s} AUROC = {m2:.3f} ± {s2:.3f} "
                      f"(n={int(msk.sum()):,}, {k2} folds)", flush=True)


def main():
    rows = []
    for name, cfg in ARMS.items():
        if not os.path.exists(cfg["dev"]):
            print(f"[skip] {name}: {cfg['dev']} not found yet")
            continue
        run_arm(name, cfg, rows)
    df = pd.DataFrame(rows)
    io_utils.save_table(df, "vuln_auroc_traceable")
    print("\n" + df.to_string(index=False))


if __name__ == "__main__":
    main()
