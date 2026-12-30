"""
vuln_axis_fullnuclei.py — supertype vulnerability axis recomputed on the FULL
SEA-AD MTG snATAC nuclei set, for both excitatory and inhibitory classes.

Two changes vs the original excitatory axis (seaad_chromvar.vulnerability):
  1. Proportions are computed from ALL nuclei of the class (304,204 exc /
     137,530 inh), not from the 30,000-nucleus chromVAR subsample. The
     subsample gives unbiased but noisy per-donor proportions (~360 cells per
     donor spread over 42 supertypes); the full set removes that noise.
  2. Three denominators are reported, because a within-class proportion drop
     can also be produced by another population expanding (reviewer point):
       within_class  — supertype / all nuclei of its own class in that donor
       neuronal      — supertype / all neuronal (exc + inh) nuclei in that donor
       all_cell      — supertype / all nuclei in that donor
     A supertype is called depleted only if it trends down on all three.

Output: results/tables/vuln_axis_full_{exc,inh}.csv, one row per supertype,
with Spearman rho / p / BH q against Continuous Pseudo-progression Score at the
donor level, for each denominator.
"""
import os, sys
import numpy as np
import pandas as pd
import h5py
from scipy.stats import spearmanr

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import io_utils

ROOT = os.path.dirname(HERE)
H5 = os.path.join(ROOT, "data", "sc_raw", "SEAAD_MTG", "MTG_ATAC_final.h5ad")
EXC_CLASS = "Neuronal: Glutamatergic"
INH_CLASS = "Neuronal: GABAergic"


def _cat(f, col):
    g = f["obs"][col]
    if isinstance(g, h5py.Group) and "categories" in g:
        c = np.array([x.decode() if isinstance(x, bytes) else x for x in g["categories"][:]])
        return c[g["codes"][:]]
    return np.asarray(g[:])


def load_obs():
    """Donor / class / subclass / supertype / pseudo-progression for all 516,389
    nuclei. Reads obs only — no X — so this is seconds, not minutes."""
    with h5py.File(H5, "r") as f:
        obs = pd.DataFrame({
            "donor": _cat(f, "Donor ID"),
            "cls": _cat(f, "Class"),
            "subclass": _cat(f, "Subclass"),
            "supertype": _cat(f, "Supertype"),
            "pseudoprog": np.asarray(f["obs"]["Continuous Pseudo-progression Score"][:]),
            "braak": _cat(f, "Braak"),
            "sex": _cat(f, "Sex"),
            "used": _cat(f, "Used in analysis"),
        })
    return obs


def bh_fdr(p):
    p = np.asarray(p, dtype=float); n = len(p); order = np.argsort(p)
    ranked = p[order] * n / (np.arange(n) + 1)
    q = np.empty(n); q[order] = np.clip(np.minimum.accumulate(ranked[::-1])[::-1], 0, 1)
    return q


def axis_for_class(obs, cls_name, tag):
    """Per-supertype donor-level proportion trend vs pseudo-progression, under
    three denominators. Donors lacking a pseudo-progression score are dropped
    (the 2 neurotypical reference donors)."""
    sub = obs[obs["cls"] == cls_name]
    pp = obs.groupby("donor", observed=True)["pseudoprog"].first()
    pp = pp[pp.notna()]
    donors = pp.index.to_numpy()

    counts = (sub.groupby(["donor", "supertype"], observed=True).size()
                 .unstack(fill_value=0).reindex(donors, fill_value=0))
    denom = {
        "within_class": sub.groupby("donor", observed=True).size().reindex(donors, fill_value=0),
        "neuronal": (obs[obs["cls"].isin([EXC_CLASS, INH_CLASS])]
                     .groupby("donor", observed=True).size().reindex(donors, fill_value=0)),
        "all_cell": obs.groupby("donor", observed=True).size().reindex(donors, fill_value=0),
    }
    x = pp.loc[donors].to_numpy(dtype=float)

    out = {}
    for dname, dvals in denom.items():
        prop = counts.div(dvals.to_numpy()[:, None] + 1e-12)
        rows = []
        for st in prop.columns:
            y = prop[st].to_numpy(dtype=float)
            rho, p = spearmanr(x, y)
            slope = np.cov(x, y)[0, 1] / (np.var(x) + 1e-12)
            rows.append({"supertype": st, f"rho_{dname}": rho, f"p_{dname}": p,
                         f"slope_{dname}": slope, f"meanprop_{dname}": y.mean()})
        d = pd.DataFrame(rows)
        d[f"q_{dname}"] = bh_fdr(d[f"p_{dname}"].to_numpy())
        out[dname] = d

    res = out["within_class"]
    for dname in ["neuronal", "all_cell"]:
        res = res.merge(out[dname], on="supertype")

    res["n_donors"] = len(donors)
    res["n_nuclei"] = res["supertype"].map(sub["supertype"].value_counts()).fillna(0).astype(int)
    res["subclass"] = res["supertype"].map(
        sub.drop_duplicates("supertype").set_index("supertype")["subclass"])

    # direction from the primary (within-class) denominator, mirroring the
    # original pipeline; consistency flag = same sign under all three
    res["direction"] = np.where(res["slope_within_class"] < 0, "depleted(vulnerable)",
                                "retained(resistant)")
    signs = np.sign(res[["slope_within_class", "slope_neuronal", "slope_all_cell"]].to_numpy())
    res["sign_consistent_3denom"] = (np.abs(signs.sum(1)) == 3)
    res["significant_FDR05"] = res["q_within_class"] < 0.05
    res["significant_FDR05_all3"] = (res[["q_within_class", "q_neuronal", "q_all_cell"]] < 0.05).all(1)

    res = res.sort_values("slope_within_class").reset_index(drop=True)
    io_utils.save_table(res, f"vuln_axis_full_{tag}")
    return res


def report(res, tag):
    sig = res[res["significant_FDR05"]]
    dep = sig[sig["direction"].str.startswith("depleted")]
    ret = sig[sig["direction"].str.startswith("retained")]
    print(f"\n===== {tag.upper()} =====", flush=True)
    print(f"supertypes: {len(res)} | nuclei: {res['n_nuclei'].sum():,} | donors: {res['n_donors'].iloc[0]}")
    print(f"FDR<0.05 (within-class denominator): {len(dep)} depleted, {len(ret)} retained")
    print(f"FDR<0.05 under ALL THREE denominators: "
          f"{int(res['significant_FDR05_all3'].sum())} "
          f"({int((res['significant_FDR05_all3'] & res['direction'].str.startswith('depleted')).sum())} depleted)")
    cols = ["supertype", "subclass", "n_nuclei", "rho_within_class", "q_within_class",
            "rho_neuronal", "q_neuronal", "rho_all_cell", "q_all_cell", "sign_consistent_3denom"]
    if len(sig):
        print("\nsignificant supertypes:")
        print(sig[cols].to_string(index=False, float_format=lambda v: f"{v:.3g}"))


def main():
    obs = load_obs()
    print(f"loaded obs: {len(obs):,} nuclei, {obs['donor'].nunique()} donors", flush=True)
    print("nuclei by class:", obs["cls"].value_counts().to_dict(), flush=True)
    print("'Used in analysis' flag:", obs["used"].value_counts().to_dict(), flush=True)
    for cls_name, tag in [(EXC_CLASS, "exc"), (INH_CLASS, "inh")]:
        res = axis_for_class(obs, cls_name, tag)
        report(res, tag)


if __name__ == "__main__":
    main()
