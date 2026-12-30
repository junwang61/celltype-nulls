"""
age_effects.py — does donor age affect vulnerability, soma volume or cell-type
identity? (Revision: reviewer 3, point 2.) The age-adjusted vulnerability map
is computed in vulnerability_robustness.py; this script covers soma volume and
identity.

Soma volume (MERFISH, 27 donors): for every supertype, the per-donor median of
section-normalised log volume (cells with supertype confidence >= 0.5, at least
10 cells) is correlated with donor age (Spearman); the per-supertype age
effects are summarised (median rho, number at FDR < 0.05). An age-adjusted soma
map is formed by regressing every per-donor median on age and taking the
median residual over donors (plus the grand median), and the association of
excitatory vulnerability with it is re-tested (variogram surrogates).
Pseudo-progression and age are also correlated across the MERFISH donors.

Identity (snRNA): the nuclei behind the geometry (export_sampled_nuclei.py) are
split at the median donor age; supertype centroids are computed in the atlas
scVI latent from each half, and the two geometries are compared (Spearman
correlation of pairwise distances), with Moran's I of vulnerability and the
soma (excitatory) / depth (inhibitory) association recomputed on each.

Output: results/tables/age_effects.csv, age_soma_per_supertype.csv
"""
import os, sys
import numpy as np
import pandas as pd
import h5py
from scipy import stats

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import celltype_nulls as cn
from merfish_supertype_summary import H5, col, CONF

ROOT = os.path.dirname(HERE); TAB = os.path.join(ROOT, "results", "tables")
NUC = os.path.join(ROOT, "data", "sc", "SEAAD_MTG", "sampled_neuronal_nuclei.h5ad")
N_SUR, SEED = 10000, 0


def assoc(x, y, groups, D):
    """Supertypes with a missing value (e.g. too few MERFISH donors for an age effect) are dropped,
    and the surrogates are built on the geometry of the remaining ones."""
    ok = np.isfinite(np.asarray(x, float)) & np.isfinite(np.asarray(y, float))
    x, y, groups, D = np.asarray(x, float)[ok], np.asarray(y, float)[ok], np.asarray(groups)[ok], D[np.ix_(ok, ok)]
    t = cn.corr_test(x, y, groups, {"variogram": cn.Variogram(D)}, n=N_SUR, rng=np.random.default_rng(SEED), methods=("naive", "variogram"))
    return {"n": int(ok.sum()), "r": t["r"], "P_naive": t["P_naive"], "P_variogram": t["P_variogram"]}


def main():
    with h5py.File(H5, "r") as f:
        o = f["obs"]
        d = pd.DataFrame({"cls": col(o, "Class"), "supertype": col(o, "Supertype"), "donor": col(o, "Donor ID"),
                          "volume": col(o, "Cell volume"), "conf": col(o, "Supertype confidence"), "section": col(o, "Section"),
                          "age": pd.to_numeric(pd.Series(col(o, "Age at Death")).astype(str).str.replace("+", "", regex=False), errors="coerce"),
                          "cps": col(o, "Continuous Pseudo-progression Score")})
    d = d[d.cls.isin(["Neuronal: Glutamatergic", "Neuronal: GABAergic"])].copy()
    lv = np.log(d.volume.where(d.volume > 0))
    d["volume_z"] = (lv - lv.groupby(d.section).transform("mean")) / lv.groupby(d.section).transform("std")
    d = d[d.conf >= CONF]
    don = d.groupby("donor").agg(age=("age", "first"), cps=("cps", "first"))
    rows = [{"analysis": "MERFISH donors: age ~ pseudo-progression", "n": len(don),
             "r": stats.spearmanr(don.age, don.cps, nan_policy="omit")[0], "P_naive": stats.spearmanr(don.age, don.cps, nan_policy="omit")[1]}]
    med = d.groupby(["supertype", "donor"]).volume_z.agg(["median", "size"]); med = med[med["size"] >= 10]["median"].unstack()
    per = []
    for s in med.index:
        v = med.loc[s].dropna(); a = don.age.loc[v.index]
        ok = a.notna().to_numpy()
        if ok.sum() >= 10:
            r, p = stats.spearmanr(v.to_numpy()[ok], a.to_numpy()[ok]); per.append({"supertype": s, "rho_age": r, "p_age": p, "n_donors": int(ok.sum())})
    per = pd.DataFrame(per); per["q_age"] = stats.false_discovery_control(per.p_age.to_numpy())
    # age-adjusted soma map: residual of per-donor medians on age, median over donors, plus the grand median
    long = med.stack().rename("v").reset_index().merge(don.age.rename("age"), left_on="donor", right_index=True).dropna()
    b = np.polyfit(long.age, long.v, 1)
    long["adj"] = long.v - np.polyval(b, long.age) + long.v.median()
    adj = long.groupby("supertype").adj.median()
    per = per.merge(adj.rename("volume_z_age_adjusted"), left_on="supertype", right_index=True, how="left")
    per.to_csv(os.path.join(TAB, "age_soma_per_supertype.csv"), index=False)
    cent = pd.read_csv(os.path.join(TAB, "supertype_scvi_centroids_mtg.csv"), index_col=0)
    meta = pd.read_csv(os.path.join(TAB, "supertype_meta_mtg.csv")).set_index("supertype")
    mer = pd.read_csv(os.path.join(TAB, "merfish_supertype_summary.csv")).set_index("supertype")
    rows.append({"analysis": "pooled slope of soma volume z on age (per year)", "r": float(b[0]), "n": len(long)})
    nuc = None
    if os.path.exists(NUC):
        import anndata as ad
        nuc = ad.read_h5ad(NUC, backed="r"); no = nuc.obs.copy(); Z = np.asarray(nuc.obsm["X_scVI_atlas"])
    for tag, cls in (("exc", "Neuronal: Glutamatergic"), ("inh", "Neuronal: GABAergic")):
        axis = pd.read_csv(os.path.join(TAB, f"vuln_axis_full_{tag}.csv")).set_index("supertype")
        sts = [s for s in cent.index if meta.loc[s, "class"] == cls and s in axis.index]
        x = axis.loc[sts, "rho_within_class"].to_numpy(); groups = meta.loc[sts, "subclass"].to_numpy()
        D = cn.distances(cent.loc[sts].to_numpy())
        pp = per.set_index("supertype").reindex(sts)
        rows.append({"analysis": f"{tag}: supertypes with soma volume ~ age at FDR < 0.05", "n": int(pp.rho_age.notna().sum()),
                     "r": float(pp.rho_age.median()), "P_naive": float((pp.q_age < 0.05).sum())})
        if tag == "exc":
            rows.append({"analysis": "exc: vulnerability ~ soma volume (primary)", **assoc(x, mer.loc[sts, "volume_z_median"].to_numpy(float), groups, D)})
            rows.append({"analysis": "exc: vulnerability ~ age-adjusted soma volume", **assoc(x, pp.volume_z_age_adjusted.to_numpy(float), groups, D)})
            rows.append({"analysis": "exc: soma volume ~ age effect per supertype", **assoc(mer.loc[sts, "volume_z_median"].to_numpy(float), pp.rho_age.to_numpy(float), groups, D)})
            rows.append({"analysis": "exc: vulnerability ~ age effect on soma", **assoc(x, pp.rho_age.to_numpy(float), groups, D)})
        if nuc is not None:
            age_d = no.groupby("Donor ID", observed=True)["Age at Death"].first(); cut = age_d.median()
            old = no["Donor ID"].map(age_d).to_numpy() > cut
            prop = (mer.loc[sts, "volume_z_median"] if tag == "exc" else mer.loc[sts, "depth_median"]).to_numpy(float)
            iu = np.triu_indices(len(sts), 1); geos = {}
            for lab, mask in (("younger", ~old), ("older", old)):
                st = no.supertype.to_numpy()
                C = np.array([Z[mask & (st == s)].mean(0) for s in sts]); Dh = cn.distances(C); geos[lab] = Dh
                W = cn.knn_graph(Dh, 5)
                rows.append({"analysis": f"{tag}: geometry from {lab} donors (age {'>' if lab == 'older' else '<='} {cut:g})",
                             "n": int(min((mask & (st == s)).sum() for s in sts)),
                             "mantel_with_full": float(stats.spearmanr(Dh[iu], D[iu])[0]), "morans_I": cn.morans_i(x, W),
                             **{f"assoc_{k}": v for k, v in assoc(x, prop, groups, Dh).items()}})
            rows.append({"analysis": f"{tag}: younger vs older geometry", "mantel_with_full": float(stats.spearmanr(geos['younger'][iu], geos['older'][iu])[0])})
        for r_ in rows:
            print("   ", {a: (round(v, 4) if isinstance(v, float) else v) for a, v in r_.items()}, flush=True)
    pd.DataFrame(rows).to_csv(os.path.join(TAB, "age_effects.csv"), index=False)
    print("EXIT 0")


if __name__ == "__main__":
    main()
