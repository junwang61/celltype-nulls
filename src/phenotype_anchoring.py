"""
phenotype_anchoring.py — does the chromatin vulnerability signal track a donor's
pathology and cognition?

The classifier result says chromatin separates vulnerable from resistant
supertypes. That is a statement about cell types, not about donors, and review
noted that donor-level pathological and clinical variables sit unused in the
same dataset. This script turns the cell-level signal into one number per donor
and tests it against those variables.

Per-donor score, by donor-held-out cross-validation: a logistic model is fitted
on every other donor's nuclei and applied to the held-out donor's, so a donor's
score never depends on a model that saw that donor. Two readouts are kept:

  auroc  — how separable that donor's vulnerable and resistant nuclei are
  margin — mean decision score of vulnerable nuclei minus that of resistant
           nuclei, i.e. how far apart the two populations sit on the shared axis

`margin` is the more useful of the two: AUROC saturates, while the margin keeps
moving once separation is already good.

Phenotypes are read straight from the ATAC h5ad obs (donor-level, so first value
per donor). Ordered scales (Braak, CERAD, Thal, ADNC) are mapped to ranks and
tested with Spearman; binary variables (sex, cognitive status, APOE e4 carrier)
with Mann-Whitney.

Output: results/tables/phenotype_anchoring_{exc,inh}.csv (per-donor scores) and
results/tables/phenotype_anchoring_stats.csv (associations).
"""
import os, sys
import numpy as np
import pandas as pd
import h5py

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import io_utils
from vuln_auroc_traceable import labels_from_axis

from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

ROOT = os.path.dirname(HERE)
ATAC = os.path.join(ROOT, "data", "sc_raw", "SEAAD_MTG", "MTG_ATAC_final.h5ad")
TAB = os.path.join(ROOT, "results", "tables")
SEED = 0

ARMS = {
    "exc": {"dev": os.path.join(ROOT, "data", "sc", "SEAAD_MTG", "exc_motif_dev.npy"),
            "obs": os.path.join(TAB, "exc_cell_obs.csv"),
            "axis": os.path.join(TAB, "vuln_axis_full_exc.csv")},
    "inh": {"dev": os.path.join(ROOT, "data", "sc", "SEAAD_MTG_INH", "inh_motif_dev.npy"),
            "obs": os.path.join(ROOT, "data", "sc", "SEAAD_MTG_INH", "inh_cell_obs.csv"),
            "axis": os.path.join(TAB, "vuln_axis_full_inh.csv")},
}

ORDINAL = {
    "Braak": {"Reference": 0, "Braak 0": 0, "Braak I": 1, "Braak II": 2,
              "Braak III": 3, "Braak IV": 4, "Braak V": 5, "Braak VI": 6},
    "CERAD score": {"Reference": 0, "Absent": 0, "Sparse": 1, "Moderate": 2, "Frequent": 3},
    "Thal": {"Reference": 0, "Thal 0": 0, "Thal 1": 1, "Thal 2": 2, "Thal 3": 3,
             "Thal 4": 4, "Thal 5": 5},
    "Overall AD neuropathological Change": {"Reference": 0, "Not AD": 0, "Low": 1,
                                            "Intermediate": 2, "High": 3},
}
CONTINUOUS = ["Age at Death", "Last MMSE Score", "Fresh Brain Weight", "PMI",
              "Continuous Pseudo-progression Score"]
BINARY = ["Cognitive Status", "Sex"]


def _cat(f, col):
    g = f["obs"][col]
    if isinstance(g, h5py.Group) and "categories" in g:
        c = np.array([x.decode() if isinstance(x, bytes) else x for x in g["categories"][:]])
        return c[g["codes"][:]]
    return np.asarray(g[:])


def donor_phenotypes():
    """One row per donor, from the ATAC obs (obs only — seconds, not minutes)."""
    cols = ["Donor ID"] + list(ORDINAL) + CONTINUOUS + BINARY + ["APOE Genotype"]
    with h5py.File(ATAC, "r") as f:
        data = {}
        for c in cols:
            if c not in f["obs"]:
                print(f"  [warn] obs lacks {c!r}; skipped"); continue
            v = _cat(f, c)
            data[c] = pd.to_numeric(v, errors="ignore") if v.dtype.kind not in "OUS" else v
        df = pd.DataFrame(data)
    ph = df.groupby("Donor ID", observed=True).first().reset_index()
    for c, mapping in ORDINAL.items():
        if c in ph.columns:
            ph[c + "_rank"] = ph[c].map(mapping)
    if "APOE Genotype" in ph.columns:
        ph["APOE4_carrier"] = ph["APOE Genotype"].astype(str).str.count("4").gt(0)
    for c in CONTINUOUS:
        if c in ph.columns:
            ph[c] = pd.to_numeric(ph[c], errors="coerce")
    return ph


def per_donor_scores(tag, cfg):
    dev = np.load(cfg["dev"])
    obs = pd.read_csv(cfg["obs"])
    axis = pd.read_csv(cfg["axis"])
    assert dev.shape[0] == len(obs), f"{tag}: dev/obs mismatch"

    lab = labels_from_axis(axis, "sign_all")
    lv = obs["supertype"].map(lab)
    keep = lv.notna().to_numpy()
    X = dev[keep]
    y = (lv[keep] == "vulnerable").to_numpy().astype(int)
    donors = obs["donor"].to_numpy()[keep]
    uds = np.array(sorted(set(donors)))
    print(f"[{tag}] {X.shape[0]:,} nuclei, {len(uds)} donors", flush=True)

    rows = []
    for i, d in enumerate(uds):
        te = donors == d
        tr = ~te
        if len(np.unique(y[tr])) < 2 or len(np.unique(y[te])) < 2:
            rows.append({"donor": d, "auroc": np.nan, "margin": np.nan,
                         "n_cells": int(te.sum()),
                         "n_vulnerable": int(y[te].sum()),
                         "n_resistant": int((1 - y[te]).sum())})
            continue
        clf = LogisticRegression(max_iter=500, C=0.5, random_state=SEED).fit(X[tr], y[tr])
        s = clf.decision_function(X[te])
        rows.append({"donor": d,
                     "auroc": float(roc_auc_score(y[te], s)),
                     "margin": float(s[y[te] == 1].mean() - s[y[te] == 0].mean()),
                     "n_cells": int(te.sum()),
                     "n_vulnerable": int(y[te].sum()),
                     "n_resistant": int((1 - y[te]).sum())})
        if (i + 1) % 20 == 0:
            print(f"  scored {i + 1}/{len(uds)} donors", flush=True)
    return pd.DataFrame(rows)


def associate(scores, ph, tag, out):
    from scipy.stats import spearmanr, mannwhitneyu
    m = scores.merge(ph, left_on="donor", right_on="Donor ID", how="left")
    for readout in ["margin", "auroc"]:
        v = m[readout]
        for c in [c for c in m.columns if c.endswith("_rank")] + \
                 [c for c in CONTINUOUS if c in m.columns]:
            ok = v.notna() & m[c].notna()
            if ok.sum() < 10:
                continue
            rho, p = spearmanr(m.loc[ok, c], v[ok])
            out.append({"class": tag, "readout": readout, "phenotype": c,
                        "test": "spearman", "n": int(ok.sum()),
                        "stat": round(float(rho), 4), "p": float(p)})
        for c in BINARY + (["APOE4_carrier"] if "APOE4_carrier" in m.columns else []):
            if c not in m.columns:
                continue
            g = m.loc[v.notna(), [c, readout]].dropna()
            lv = g[c].astype(str).unique()
            if len(lv) != 2:
                continue
            a = g.loc[g[c].astype(str) == lv[0], readout]
            b = g.loc[g[c].astype(str) == lv[1], readout]
            if len(a) < 5 or len(b) < 5:
                continue
            u, p = mannwhitneyu(a, b)
            out.append({"class": tag, "readout": readout, "phenotype": f"{c} ({lv[0]} vs {lv[1]})",
                        "test": "mannwhitney", "n": len(a) + len(b),
                        "stat": round(float(a.mean() - b.mean()), 4), "p": float(p)})
    return m


def main():
    ph = donor_phenotypes()
    print(f"donor phenotype table: {ph.shape[0]} donors x {ph.shape[1]} fields", flush=True)
    stats = []
    for tag, cfg in ARMS.items():
        if not os.path.exists(cfg["dev"]):
            print(f"[skip] {tag}"); continue
        sc = per_donor_scores(tag, cfg)
        merged = associate(sc, ph, tag, stats)
        io_utils.save_table(merged, f"phenotype_anchoring_{tag}")
        print(f"  {tag}: margin mean={sc.margin.mean():.3f} sd={sc.margin.std():.3f} "
              f"| auroc mean={sc.auroc.mean():.3f}", flush=True)
    st = pd.DataFrame(stats).sort_values("p")
    io_utils.save_table(st, "phenotype_anchoring_stats")
    print("\n==== associations (sorted by p) ====")
    print(st.to_string(index=False))


if __name__ == "__main__":
    main()
