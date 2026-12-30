"""
soma_strict_adjusted.py — the soma-size association of excitatory vulnerability,
adjusted for all quality measures together and tested with the procedure the paper
recommends: the combined test (variogram surrogates and subclass fixed effects) plus
donor permutation; with its donor-bootstrap uncertainty. (Revision 2: reviewer 2,
point 1; reviewer 1.)

Quality measures (one value per supertype, as in soma_technical.py):
  complexity      mean detection fraction; median log10 UMIs and log10 genes per
                  snRNA nucleus (not pathology-dependent)
  quality slopes  Spearman rho, across donors, of pseudo-progression with the per-donor
                  median of snATAC log10 fragments (ATAC-only nuclei), snRNA log10 UMIs,
                  log10 genes, mitochondrial fraction and doublet score (snRNA-only
                  nuclei); medians over >= 5 nuclei, slopes over >= 20 donors
Models: vulnerability ~ soma volume | all eight measures, and | all eight + depth (35
supertypes with every measure: seven deep-layer supertypes with few snATAC-only nuclei
lack the snATAC fragment slope, one of them every slope); the same without the snATAC
fragment slope (41 supertypes); and without adjustment on the same supertypes.
Statistic: Spearman correlation of the linear residuals of both maps on the covariates.

Tests. With up to 17 parameters for 35 supertypes, surrogates or permutations of a
residual map are not themselves orthogonal to the covariates, which makes their
correlations with the residual property too small and the test anti-conservative
(Kennedy permutation). Every null map is therefore re-residualised on the same design
before its correlation is computed (Freedman-Lane):
  naive           10,000 permutations of residual vulnerability, each re-residualised
  variogram       10,000 variogram surrogates of residual vulnerability (scVI geometry),
                  each residualised on the covariates
  fixed effects   both maps residualised on subclass indicators and the covariates;
                  10,000 permutations of the residual, each re-residualised (Freedman-
                  Lane); the Kennedy P (no re-residualisation) is reported for comparison
  combined        the larger of the two P values
  kernel GLS      covariates in the model
  donor permutation  the 1,000 permutations of pseudo-progression across donors of
                  vulnerability_robustness.py (regenerated with the same seed and checked
                  against the saved null maps). Joint version: for each permutation the
                  vulnerability map AND the five pathology-dependent quality slopes are
                  recomputed with the permuted pseudo-progression; this is the
                  permutation distribution of the adjusted statistic. Fixed-covariate
                  version: only vulnerability is permuted.
                  P = (1 + #{|r_null| >= |r_obs|}) / (1 + #null).
Bootstrap: the 1,000 donor-bootstrap resamples of vulnerability_robustness.py (same seed;
checked against the saved bootstrap SE); in each, the vulnerability map AND the quality
slopes are recomputed from the resampled donors (the 20-donor minimum of a slope counts a
resampled donor as often as it was drawn, so that a resample has the size of the data),
the adjusted correlation recomputed, and the combined test repeated (1,000 surrogates and
permutations, as above). Resamples in which a slope is still undefined are not used.

Output: results/tables/soma_strict_adjusted.csv, soma_strict_adjusted_nulls.parquet,
        soma_strict_adjusted_bootstrap.csv
"""
import os, sys
os.environ.setdefault("OMP_NUM_THREADS", "2")
import numpy as np
import pandas as pd
from scipy import stats
from scipy.stats import norm
from joblib import Parallel, delayed

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import celltype_nulls as cn
import gls_control as gc
from soma_technical import read_obs, MIN_NUC
from identity_structure_test import RNA
from vuln_axis_fullnuclei import H5 as ATAC, load_obs
from vulnerability_robustness import donor_covariates, rho_map

ROOT = os.path.dirname(HERE); TAB = os.path.join(ROOT, "results", "tables")
N_SUR, N_PERM, N_BOOT, N_SUR_BOOT, SEED, MIN_DONORS = 10000, 1000, 1000, 1000, 0, 20
SLOPES = ["log_fragments", "log_umis", "log_genes", "Fraction mitochondrial UMIs", "Doublet score"]
COMPLEXITY = ["detection_fraction", "median_umis", "median_genes"]


class Slopes:
    """Quality slopes of every supertype for any assignment of pseudo-progression to donors
    (permutation) or any multiset of donors (bootstrap)."""
    def __init__(self, o, metric, sts, donors):
        o = o[o.supertype.isin(sts) & o.donor.isin(donors) & np.isfinite(o[metric])]
        med = o.groupby(["supertype", "donor"], observed=True)[metric].agg(["median", "size"])
        self.med = med[med["size"] >= MIN_NUC]["median"].unstack().reindex(index=sts, columns=donors).to_numpy(float)

    def __call__(self, cps, ix=None):
        ix = np.arange(self.med.shape[1]) if ix is None else ix
        out = np.full(len(self.med), np.nan); c = cps[ix]
        for i, row in enumerate(self.med):
            v = row[ix]; ok = np.isfinite(v)
            if ok.sum() >= MIN_DONORS:                          # donors counted with their multiplicity in a resample
                out[i] = stats.spearmanr(v[ok], c[ok])[0]
        return out


def projector(A):
    """I - A A+ : residual-maker for design A."""
    return np.eye(len(A)) - A @ np.linalg.pinv(A)


def design(C, n):
    return np.column_stack([np.ones(n), C]) if C.shape[1] else np.ones((n, 1))


def tests(x, y, groups, C, vg, n_sur, rng):
    """Residual correlation; variogram and fixed-effects P with re-residualised nulls; Kennedy FE P."""
    n = len(x); Rc = projector(design(C, n))
    G = (groups[:, None] == np.unique(groups)[None, :]).astype(float); Rf = projector(np.column_stack([G, C]))
    xr, yr = Rc @ x, Rc @ y; r = cn.spearman_rows(xr, yr)[0]
    S = vg(xr, n_sur, rng) @ Rc.T                                   # surrogates, re-residualised
    pv = cn.p_two_sided(r, cn.spearman_rows(S, yr))
    pn = cn.p_two_sided(r, cn.spearman_rows(cn.naive(xr, n_sur, rng) @ Rc.T, yr))
    xf, yf = Rf @ x, Rf @ y; rf = cn.spearman_rows(xf, yf)[0]
    Pm = cn.naive(xf, n_sur, rng)
    pk = cn.p_two_sided(rf, cn.spearman_rows(Pm, yf))                # Kennedy
    pfl = cn.p_two_sided(rf, cn.spearman_rows(Pm @ Rf.T, yf))        # Freedman-Lane
    return float(r), pv, float(rf), pfl, pk, pn


def gls_p(x, y, C, M):
    Xd = np.column_stack([np.ones(len(x)), gc.inormal(y)] + [gc.inormal(c) for c in C.T])
    ll, beta, s2, XtX = M["gls_kernel"].reml(gc.inormal(x), Xd); k = int(np.argmax(ll))
    t = beta[k, 1] / np.sqrt(s2[k] * np.linalg.inv(XtX[k])[1, 1])
    return float(2 * stats.t.sf(abs(t), len(x) - Xd.shape[1]))


def resid_corr(x, y, C):
    R = projector(design(C, len(x))); return cn.spearman_rows(R @ x, R @ y)[0]


def bc_interval(rb, r0, level=0.95):
    z0 = norm.ppf(np.clip(np.mean(rb < r0) + 0.5 * np.mean(rb == r0), 1e-6, 1 - 1e-6)); za = norm.ppf((1 + level) / 2)
    return float(np.quantile(rb, norm.cdf(2 * z0 - za))), float(np.quantile(rb, norm.cdf(2 * z0 + za)))


def one_boot(b, xb, yb, gb, Cb, vg):
    if not np.isfinite(Cb).all():
        return None
    r, pv, rf, pfl, pk, pn = tests(xb, yb, gb, Cb, vg, N_SUR_BOOT, np.random.default_rng(SEED + 30000 + b))
    return r, max(pv, pfl)


def main():
    obs = load_obs(); cov = donor_covariates(obs)
    donors = cov.index.to_numpy(); cps = cov.cps.to_numpy(float)
    cent = pd.read_csv(os.path.join(TAB, "supertype_scvi_centroids_mtg.csv"), index_col=0)
    meta = pd.read_csv(os.path.join(TAB, "supertype_meta_mtg.csv")).set_index("supertype")
    mer = pd.read_csv(os.path.join(TAB, "merfish_supertype_summary.csv")).set_index("supertype")
    saved = pd.read_csv(os.path.join(TAB, "soma_quality_slopes.csv")).set_index("supertype")
    ro = read_obs(RNA, ["Number of UMIs", "Genes detected", "Fraction mitochondrial UMIs", "Doublet score"],
                  ["Supertype", "Donor ID", "method"]).rename(columns={"Supertype": "supertype", "Donor ID": "donor"})
    ro = ro[ro.method != "10xMulti"]
    ro["log_umis"] = np.log10(ro["Number of UMIs"].clip(lower=1)); ro["log_genes"] = np.log10(ro["Genes detected"].clip(lower=1))
    ao = read_obs(ATAC, ["Number of UMIs", "Continuous Pseudo-progression Score"], ["Supertype", "Donor ID", "method"]
                  ).rename(columns={"Supertype": "supertype", "Donor ID": "donor"})
    ao = ao[ao.method == "10xATAC_v1.1"]; ao["log_fragments"] = np.log10(ao["Number of UMIs"].clip(lower=1))
    cps_ao = ao.groupby("donor", observed=True)["Continuous Pseudo-progression Score"].first().dropna()
    assert set(cps_ao.index) == set(donors) and np.allclose(cps_ao.loc[donors].to_numpy(), cps), "donor sets differ"

    tag, cls = "exc", "Neuronal: Glutamatergic"
    axis = pd.read_csv(os.path.join(TAB, f"vuln_axis_full_{tag}.csv")).set_index("supertype")
    vt = pd.read_csv(os.path.join(TAB, f"vulnerability_variants_{tag}.csv")).set_index("supertype")
    sts = [s for s in cent.index if meta.loc[s, "class"] == cls and s in axis.index and s in mer.index]
    assert sts == list(vt.index)
    x = axis.loc[sts, "rho_within_class"].to_numpy(); groups = meta.loc[sts, "subclass"].to_numpy()
    vol = mer.loc[sts, "volume_z_median"].to_numpy(float); dep = mer.loc[sts, "depth_median"].to_numpy(float)

    sl = {m: Slopes(ao if m == "log_fragments" else ro, m, sts, donors) for m in SLOPES}
    Qs = np.column_stack([sl[m](cps) for m in SLOPES])
    ref = saved.loc[sts, [f"slope_{m}" for m in SLOPES]].to_numpy(float)
    assert np.allclose(np.nan_to_num(Qs, nan=9), np.nan_to_num(ref, nan=9), atol=1e-10), "quality slopes not reproduced"
    Qc = saved.loc[sts, COMPLEXITY].to_numpy(float)

    sub = obs[obs.cls == cls]
    counts = (sub.groupby(["donor", "supertype"], observed=True).size().unstack(fill_value=0)
              .reindex(index=donors, columns=sts, fill_value=0).to_numpy(float))
    allc = sub.groupby("donor", observed=True).size().reindex(donors, fill_value=0).to_numpy(float)
    # donor-permutation maps and slopes (permutations of vulnerability_robustness.py)
    saved_null = pd.read_parquet(os.path.join(TAB, f"vulnerability_donor_null_maps_{tag}.parquet"))[sts].to_numpy(float)
    rngp = np.random.default_rng(SEED + 1)
    perms = [rngp.permutation(len(donors)) for _ in range(N_PERM)]
    Xn = np.array([rho_map(counts, allc, cps[p]) for p in perms])
    assert np.allclose(Xn, saved_null, atol=1e-10), "donor-permutation maps not reproduced"
    Qn = np.array([np.column_stack([sl[m](cps[p]) for m in SLOPES]) for p in perms])        # N_PERM x n x 5
    # bootstrap maps and slopes (resamples of vulnerability_robustness.py)
    rngb = np.random.default_rng(SEED)
    boots = [rngb.integers(0, len(donors), len(donors)) for _ in range(N_BOOT)]
    Xb = np.array([rho_map(counts[ix], allc[ix], cps[ix]) for ix in boots])
    assert np.isfinite(Xb).all() and np.allclose(Xb.std(0), vt["boot_se"].to_numpy(), atol=1e-10), "bootstrap not reproduced"
    Qb = np.array([np.column_stack([sl[m](cps, ix) for m in SLOPES]) for ix in boots])      # N_BOOT x n x 5
    print("permutation and bootstrap slopes computed", flush=True)

    rows, nulls, brows = [], {}, []
    specs = [("none", list(range(5)), False, False), ("all quality", list(range(5)), True, False),
             ("all quality + depth", list(range(5)), True, True), ("none, 41 supertypes", list(range(1, 5)), False, False),
             ("all quality except snATAC fragments", list(range(1, 5)), True, False),
             ("all quality except snATAC fragments + depth", list(range(1, 5)), True, True)]
    for name, sc, adj, add_dep in specs:
        ok = np.isfinite(Qs[:, sc]).all(1) & np.isfinite(Qc).all(1); n = int(ok.sum())
        xs, vs, gs = x[ok], vol[ok], groups[ok]
        D = cn.distances(cent.loc[np.array(sts)[ok]].to_numpy()); M = gc.models(D, gs); vg = cn.Variogram(D)
        fixedC = (np.column_stack([Qc, dep[:, None]]) if add_dep else Qc)[ok]
        if adj:
            C = np.column_stack([fixedC, Qs[ok][:, sc]])
            Cn = np.concatenate([np.repeat(fixedC[None], N_PERM, 0), Qn[:, ok][:, :, sc]], axis=2)
            Cb = np.concatenate([np.repeat(fixedC[None], N_BOOT, 0), Qb[:, ok][:, :, sc]], axis=2)
        else:
            C, Cn, Cb = np.empty((n, 0)), np.empty((N_PERM, n, 0)), np.empty((N_BOOT, n, 0))
        r_obs, pv, r_fe, p_fl, p_k, p_n = tests(xs, vs, gs, C, vg, N_SUR, np.random.default_rng(SEED))
        p_gls = gls_p(xs, vs, C, M)
        fin = np.isfinite(Cn).all((1, 2))
        r_joint = np.array([resid_corr(Xn[k][ok], vs, Cn[k]) if fin[k] else np.nan for k in range(N_PERM)])
        r_fixed = np.array([resid_corr(Xn[k][ok], vs, C) for k in range(N_PERM)])
        pj = lambda rn: float((1 + np.sum(np.abs(rn[np.isfinite(rn)]) >= abs(r_obs) - 1e-12)) / (1 + np.isfinite(rn).sum()))
        row = {"class": tag, "model": name, "n_supertypes": n, "n_covariates": int(C.shape[1]), "r_partial": r_obs,
               "P_naive": p_n, "P_variogram": pv, "r_fixed_effect": r_fe, "P_fixed_effect": p_fl, "P_fixed_effect_kennedy": p_k,
               "P_combined": max(pv, p_fl), "P_gls_kernel": p_gls, "P_donor_perm_joint": pj(r_joint),
               "n_perm_joint": int(np.isfinite(r_joint).sum()), "P_donor_perm_fixed_cov": pj(r_fixed),
               "null_sd_joint": float(np.nanstd(r_joint))}
        rows.append(row); nulls[f"{name}|joint"] = r_joint; nulls[f"{name}|fixed_cov"] = r_fixed
        print("   ", {k: (f"{v:.3g}" if isinstance(v, float) else v) for k, v in row.items()}, flush=True)
        # bootstrap: vulnerability and slopes recomputed in every resample
        res = Parallel(n_jobs=16)(delayed(one_boot)(b, Xb[b][ok], vs, gs, Cb[b], vg) for b in range(N_BOOT))
        res = [r_ for r_ in res if r_ is not None]
        rb = np.array([a for a, _ in res]); pb = np.array([p for _, p in res]); lo, hi = bc_interval(rb, r_obs)
        brows.append({"class": tag, "vulnerability": "single-nucleus (snATAC)", "target": f"soma volume | {name}", "n_supertypes": n,
                      "r": r_obs, "boot_se": float(rb.std()), "boot_median": float(np.median(rb)),
                      "ci_lo": float(np.quantile(rb, 0.025)), "ci_hi": float(np.quantile(rb, 0.975)), "bc_lo": lo, "bc_hi": hi,
                      "share_same_sign": float(np.mean(np.sign(rb) == np.sign(r_obs))), "share_P_lt_05": float(np.mean(pb < 0.05)),
                      "share_P_lt_01": float(np.mean(pb < 0.01)), "median_P": float(np.median(pb)), "test": "combined (Freedman-Lane)",
                      "n_boot": len(rb)})
        print("    boot:", {k: (f"{v:.3g}" if isinstance(v, float) else v) for k, v in brows[-1].items()}, flush=True)
    ok = np.isfinite(Qs).all(1) & np.isfinite(Qc).all(1)
    print("supertypes without every measure:", [s for s, o in zip(sts, ok) if not o])
    pd.DataFrame(rows).to_csv(os.path.join(TAB, "soma_strict_adjusted.csv"), index=False)
    pd.DataFrame(nulls).to_parquet(os.path.join(TAB, "soma_strict_adjusted_nulls.parquet"))
    pd.DataFrame(brows).to_csv(os.path.join(TAB, "soma_strict_adjusted_bootstrap.csv"), index=False)
    print("EXIT 0")


if __name__ == "__main__":
    main()
