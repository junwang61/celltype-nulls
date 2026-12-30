"""
soma_technical.py — can the soma-size association with excitatory
vulnerability be explained by a technical, pathology-dependent loss of large
nuclei? (Revision: reviewer 2, point 3.)

1. Transcriptional complexity. Per supertype: mean detection fraction (genes
   detected in >0 UMI, averaged over genes; supertype_detect_frac_mtg), median
   UMIs and median genes per snRNA nucleus. Vulnerability ~ soma volume is
   re-tested conditional on each (both maps residualised linearly; surrogates of
   the residual vulnerability map; kernel GLS with the covariate in the model),
   and conditional on complexity and depth together.
2. Pathology-dependent quality. For every supertype and donor, the median of a
   per-nucleus quality metric over that supertype's nuclei: snATAC unique
   fragments (log10; ATAC-only nuclei, the assay vulnerability is measured in),
   snRNA UMIs and genes (log10), mitochondrial fraction and doublet score
   (snRNA-only nuclei). The "quality slope" of a supertype is the Spearman rho of
   that median with pseudo-progression across donors. If large nuclei were lost
   or degraded as pathology advances, quality slopes would be more negative in
   large-soma supertypes, and would track vulnerability. Each quality-slope map
   is correlated with soma volume and with vulnerability (variogram surrogates),
   and vulnerability ~ soma volume is re-tested conditional on it.

Outputs: results/tables/soma_technical.csv, soma_quality_slopes.csv
"""
import os, sys
import numpy as np
import pandas as pd
import h5py
from scipy import stats

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import celltype_nulls as cn
import gls_control as gc
from identity_structure_test import cat_col, RNA
from vuln_axis_fullnuclei import H5 as ATAC

ROOT = os.path.dirname(HERE); TAB = os.path.join(ROOT, "results", "tables")
N_SUR, SEED, MIN_NUC = 10000, 0, 5


def read_obs(path, num, cat):
    with h5py.File(path, "r") as f:
        d = {c: np.asarray(f["obs"][c][:], dtype=float) for c in num}
        d.update({c: cat_col(f, c) for c in cat})
    return pd.DataFrame(d)


def slopes(o, metric, sts, cps):
    o = o[o.supertype.isin(sts) & np.isfinite(o[metric])]
    med = o.groupby(["supertype", "donor"], observed=True)[metric].agg(["median", "size"])
    med = med[med["size"] >= MIN_NUC]["median"].unstack()
    out = {}
    for s in sts:
        v = med.loc[s].dropna() if s in med.index else pd.Series(dtype=float)
        v = v[v.index.isin(cps.index)]
        out[s] = stats.spearmanr(v.to_numpy(), cps.loc[v.index].to_numpy())[0] if len(v) >= 20 else np.nan
    return pd.Series(out)


def lin_resid(v, C):
    A = np.column_stack([np.ones(len(v)), C]); return v - A @ np.linalg.lstsq(A, v, rcond=None)[0]


def test(x, y, groups, D, M, cov=None):
    if cov is not None:
        xr, yr = lin_resid(x, cov), lin_resid(y, cov)
    else:
        xr, yr = x, y
    t = cn.corr_test(xr, yr, groups, {"variogram": cn.Variogram(D)}, n=N_SUR, rng=np.random.default_rng(SEED),
                     methods=("naive", "variogram"))
    g = gc.gls_all(M, x, y, None if cov is None else (cov if np.ndim(cov) == 1 else cov[:, 0]))
    out = {"r": t["r"], "P_naive": t["P_naive"], "P_variogram": t["P_variogram"], "P_gls_kernel": g["P_gls_kernel"]}
    if cov is not None and np.ndim(cov) == 2:          # GLS with several covariates: refit with all of them
        Xd = np.column_stack([np.ones(len(x)), gc.inormal(y)] + [gc.inormal(c) for c in cov.T])
        ll, beta, s2, XtX = M["gls_kernel"].reml(gc.inormal(x), Xd); k = int(np.argmax(ll))
        tt = beta[k, 1] / np.sqrt(s2[k] * np.linalg.inv(XtX[k])[1, 1])
        out["P_gls_kernel"] = float(2 * stats.t.sf(abs(tt), len(x) - Xd.shape[1]))
    return out


def main():
    cent = pd.read_csv(os.path.join(TAB, "supertype_scvi_centroids_mtg.csv"), index_col=0)
    meta = pd.read_csv(os.path.join(TAB, "supertype_meta_mtg.csv")).set_index("supertype")
    mer = pd.read_csv(os.path.join(TAB, "merfish_supertype_summary.csv")).set_index("supertype")
    det = pd.read_parquet(os.path.join(TAB, "supertype_detect_frac_mtg.parquet"))
    ro = read_obs(RNA, ["Number of UMIs", "Genes detected", "Fraction mitochondrial UMIs", "Doublet score", "Continuous Pseudo-progression Score"],
                  ["Supertype", "Donor ID", "method", "Class"]).rename(columns={"Supertype": "supertype", "Donor ID": "donor"})
    ro = ro[ro.method != "10xMulti"]
    ro["log_umis"] = np.log10(ro["Number of UMIs"].clip(lower=1)); ro["log_genes"] = np.log10(ro["Genes detected"].clip(lower=1))
    ao = read_obs(ATAC, ["Number of UMIs", "Continuous Pseudo-progression Score"], ["Supertype", "Donor ID", "method", "Class"]
                  ).rename(columns={"Supertype": "supertype", "Donor ID": "donor"})
    ao = ao[ao.method == "10xATAC_v1.1"]; ao["log_fragments"] = np.log10(ao["Number of UMIs"].clip(lower=1))
    cps = ao.groupby("donor", observed=True)["Continuous Pseudo-progression Score"].first().dropna()
    rows, sl = [], []
    for tag, cls in (("exc", "Neuronal: Glutamatergic"), ("inh", "Neuronal: GABAergic")):
        axis = pd.read_csv(os.path.join(TAB, f"vuln_axis_full_{tag}.csv")).set_index("supertype")
        sts = [s for s in cent.index if meta.loc[s, "class"] == cls and s in axis.index and s in mer.index]
        x = axis.loc[sts, "rho_within_class"].to_numpy(); groups = meta.loc[sts, "subclass"].to_numpy()
        D = cn.distances(cent.loc[sts].to_numpy()); M = gc.models(D, groups)
        vol = mer.loc[sts, "volume_z_median"].to_numpy(float); dep = mer.loc[sts, "depth_median"].to_numpy(float)
        rr = ro[ro.supertype.isin(sts)]
        comp = {"detection_fraction": det.loc[sts].mean(1).to_numpy(float),
                "median_umis": rr.groupby("supertype").log_umis.median().reindex(sts).to_numpy(float),
                "median_genes": rr.groupby("supertype").log_genes.median().reindex(sts).to_numpy(float)}
        Q = pd.DataFrame({"supertype": sts, "class": tag, "soma_volume_z": vol, "vulnerability": x, **comp})
        for metric, o in (("log_fragments", ao), ("log_umis", ro), ("log_genes", ro), ("Fraction mitochondrial UMIs", ro), ("Doublet score", ro)):
            Q[f"slope_{metric}"] = slopes(o, metric, sts, cps).reindex(sts).to_numpy()
        sl.append(Q)
        rows.append({"class": tag, "analysis": "vulnerability ~ soma", **test(x, vol, groups, D, M)})
        for k, c in comp.items():
            rows.append({"class": tag, "analysis": f"complexity ({k}) ~ soma", **test(c, vol, groups, D, M)})
            rows.append({"class": tag, "analysis": f"vulnerability ~ complexity ({k})", **test(x, c, groups, D, M)})
            rows.append({"class": tag, "analysis": f"vulnerability ~ soma | {k}", **test(x, vol, groups, D, M, c)})
            rows.append({"class": tag, "analysis": f"vulnerability ~ soma | {k} + depth", **test(x, vol, groups, D, M, np.column_stack([c, dep]))})
        for metric in [c for c in Q.columns if c.startswith("slope_")]:
            q = Q[metric].to_numpy(float); ok = np.isfinite(q)
            if ok.sum() < 15:
                continue
            Dk = D[np.ix_(ok, ok)]; Mk = gc.models(Dk, groups[ok])
            rows.append({"class": tag, "analysis": f"{metric} ~ soma", "n": int(ok.sum()), **test(q[ok], vol[ok], groups[ok], Dk, Mk)})
            rows.append({"class": tag, "analysis": f"vulnerability ~ {metric}", "n": int(ok.sum()), **test(x[ok], q[ok], groups[ok], Dk, Mk)})
            rows.append({"class": tag, "analysis": f"vulnerability ~ soma | {metric}", "n": int(ok.sum()), **test(x[ok], vol[ok], groups[ok], Dk, Mk, q[ok])})
            rows.append({"class": tag, "analysis": f"{metric}: median slope", "r": float(np.nanmedian(q)), "n": int(ok.sum()),
                         "P_naive": float(stats.wilcoxon(q[ok])[1])})
        for r_ in rows[-60:]:
            if r_["class"] == tag:
                print("   ", {a: (round(b, 4) if isinstance(b, float) else b) for a, b in r_.items()}, flush=True)
    pd.concat(sl).to_csv(os.path.join(TAB, "soma_quality_slopes.csv"), index=False)
    pd.DataFrame(rows).to_csv(os.path.join(TAB, "soma_technical.csv"), index=False)
    print("EXIT 0")


if __name__ == "__main__":
    main()
