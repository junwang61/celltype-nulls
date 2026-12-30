"""
association_uncertainty.py — propagation of the estimation uncertainty of
vulnerability into the cell-type associations reported in the paper. (Revision 2:
reviewer 1.)

Vulnerability of a supertype is estimated from donors; vulnerability_robustness.py
quantified its uncertainty by 1,000 bootstrap resamples of donors. Here the same
bootstrap maps (regenerated with the same seed and checked against the saved
bootstrap standard errors) are carried through each association:

  r           the association of every bootstrap map with the cell-type property:
              bootstrap SE, median and 95% percentile interval of the Spearman r
  sign        share of bootstrap maps with the sign of the observed association
  combined    for every bootstrap map, the combined test (variogram surrogates and
              subclass fixed effects, 1,000 each; P = the larger of the two):
              share of bootstrap maps with P < 0.05 and median P
  BC interval bias-corrected percentile interval (Efron): bootstrap maps are noisier
              than the map estimated from all donors (resampled donors are duplicated),
              so bootstrap correlations are pulled towards zero and the plain percentile
              interval is shifted towards zero; the BC interval corrects for this median
              bias
  (the soma-volume association adjusted for all quality measures, in which the quality
  slopes are recomputed in every resample, is bootstrapped in soma_strict_adjusted.py)

The properties (soma volume, depth, expression, complexity) are medians over many
cells or nuclei and are treated as fixed. The in situ (MERFISH) vulnerability maps
are bootstrapped in the same way over their 27 donors (variogram surrogates only, as
in Table 2).

Output: results/tables/association_uncertainty.csv
"""
import os, sys
os.environ.setdefault("OMP_NUM_THREADS", "2")
import numpy as np
import pandas as pd
import h5py
from scipy import stats
from scipy.stats import norm
from joblib import Parallel, delayed

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import celltype_nulls as cn
from vuln_axis_fullnuclei import load_obs
from vulnerability_robustness import donor_covariates, rho_map
from merfish_supertype_summary import H5 as MERFISH, col, CONF

ROOT = os.path.dirname(HERE); TAB = os.path.join(ROOT, "results", "tables")
N_BOOT, N_SUR, SEED, GWAS_THR = 1000, 1000, 0, -np.log10(5e-8)
CLASSES = (("exc", "Neuronal: Glutamatergic"), ("inh", "Neuronal: GABAergic"))


def targets(tag, sts, mer, pb, det, risk):
    E = pb.loc[sts, risk]; Z = (E - E.mean()) / E.std().replace(0, np.nan)
    expr = det.columns[(det.loc[sts] >= 0.10).any(axis=0).to_numpy()]
    Ea = pb.loc[sts, expr]; Zall = (Ea - Ea.mean()) / Ea.std().replace(0, np.nan)
    t = {"soma volume": mer.loc[sts, "volume_z_median"].to_numpy(float), "depth": mer.loc[sts, "depth_median"].to_numpy(float),
         "transcriptional complexity": det.loc[sts].mean(1).to_numpy(float),
         "AD risk-gene specificity": Z.mean(1, skipna=True).to_numpy(float),
         "AD risk-gene specificity (competitive)": (Z.mean(1, skipna=True) - Zall.mean(1, skipna=True)).to_numpy(float)}
    if tag == "exc":
        t.update({f"gene {g}": pb.loc[sts, g].to_numpy(float) for g in ("RELN", "DAB1", "VLDLR", "RORB")})
    return t


def one_boot(xb, ys, groups, vg, seed, fe=True):
    """P under variogram surrogates and subclass fixed effects for one bootstrap map and every target."""
    rng = np.random.default_rng(seed)
    S = vg(xb, N_SUR, rng); out = {}
    for k, y in ys.items():
        r = cn.spearman_rows(xb, y)[0]
        pv = cn.p_two_sided(r, cn.spearman_rows(S, y))
        if fe:
            xr, yr = cn.residualise(xb, groups), cn.residualise(y, groups)
            rr = cn.spearman_rows(xr, yr)[0]; pf = cn.p_two_sided(rr, cn.spearman_rows(cn.naive(xr, N_SUR, rng), yr))
        else:
            pf = np.nan
        out[k] = (r, pv, pf)
    return out


def bc_interval(rb, r0, level=0.95):
    """Bias-corrected percentile interval of the bootstrap distribution rb around r0."""
    z0 = norm.ppf(np.clip(np.mean(rb < r0) + 0.5 * np.mean(rb == r0), 1e-6, 1 - 1e-6)); za = norm.ppf((1 + level) / 2)
    return float(np.quantile(rb, norm.cdf(2 * z0 - za))), float(np.quantile(rb, norm.cdf(2 * z0 + za)))


def summarise(rows, tag, source, x, B, ys, res, fe, r_obs=None):
    for k, y in ys.items():
        r0 = cn.spearman_rows(x, y)[0] if r_obs is None else r_obs[k]
        rb = np.array([o[k][0] for o in res]); pv = np.array([o[k][1] for o in res]); pf = np.array([o[k][2] for o in res])
        pc = np.maximum(pv, pf) if fe else pv
        lo, hi = bc_interval(rb, r0)
        rows.append({"class": tag, "vulnerability": source, "target": k, "n_supertypes": len(x), "r": float(r0),
                     "boot_se": float(rb.std()), "boot_median": float(np.median(rb)),
                     "ci_lo": float(np.quantile(rb, 0.025)), "ci_hi": float(np.quantile(rb, 0.975)), "bc_lo": lo, "bc_hi": hi,
                     "share_same_sign": float(np.mean(np.sign(rb) == np.sign(r0))),
                     "share_P_lt_05": float(np.mean(pc < 0.05)), "share_P_lt_01": float(np.mean(pc < 0.01)), "median_P": float(np.median(pc)),
                     "test": "combined" if fe else "variogram", "n_boot": len(rb)})
        print("   ", {a: (round(b, 4) if isinstance(b, float) else b) for a, b in rows[-1].items()}, flush=True)


def merfish_counts(cls_name):
    with h5py.File(MERFISH, "r") as f:
        o = f["obs"]
        d = pd.DataFrame({"cls": col(o, "Class"), "supertype": col(o, "Supertype"), "donor": col(o, "Donor ID"),
                          "conf": col(o, "Supertype confidence"), "cps": col(o, "Continuous Pseudo-progression Score")})
    d = d[(d.cls == cls_name) & (d.conf.astype(float) >= CONF)]
    tab = pd.crosstab(d.donor, d.supertype)
    cps = d.groupby("donor").cps.first().reindex(tab.index).astype(float)
    return tab, cps


def main():
    obs = load_obs(); cov = donor_covariates(obs)
    donors = cov.index.to_numpy(); cps = cov.cps.to_numpy(float)
    cent = pd.read_csv(os.path.join(TAB, "supertype_scvi_centroids_mtg.csv"), index_col=0)
    meta = pd.read_csv(os.path.join(TAB, "supertype_meta_mtg.csv")).set_index("supertype")
    mer = pd.read_csv(os.path.join(TAB, "merfish_supertype_summary.csv")).set_index("supertype")
    pb = pd.read_parquet(os.path.join(TAB, "supertype_pseudobulk_mtg.parquet"))
    det = pd.read_parquet(os.path.join(TAB, "supertype_detect_frac_mtg.parquet"))
    gw = pd.read_parquet(os.path.join(ROOT, "data", "gwas", "bellenguez_gene_scores.parquet")).set_index("gene")
    risk = [g for g in gw.index[gw.gwas_score >= GWAS_THR] if g in pb.columns]
    T2 = pd.read_csv(os.path.join(TAB, "table2_associations.csv")).set_index("association")
    rows = []
    for tag, cls in CLASSES:
        axis = pd.read_csv(os.path.join(TAB, f"vuln_axis_full_{tag}.csv")).set_index("supertype")
        vt = pd.read_csv(os.path.join(TAB, f"vulnerability_variants_{tag}.csv")).set_index("supertype")
        sts = [s for s in cent.index if meta.loc[s, "class"] == cls and s in axis.index and s in mer.index]
        assert sts == list(vt.index), "supertype order differs from vulnerability_robustness.py"
        x = axis.loc[sts, "rho_within_class"].to_numpy(); groups = meta.loc[sts, "subclass"].to_numpy()
        sub = obs[obs.cls == cls]
        counts = (sub.groupby(["donor", "supertype"], observed=True).size().unstack(fill_value=0)
                  .reindex(index=donors, columns=sts, fill_value=0).to_numpy(float))
        allc = sub.groupby("donor", observed=True).size().reindex(donors, fill_value=0).to_numpy(float)
        rngb = np.random.default_rng(SEED)
        B = np.array([rho_map(counts[ix], allc[ix], cps[ix]) for ix in (rngb.integers(0, len(donors), len(donors)) for _ in range(N_BOOT))])
        assert np.isfinite(B).all() and np.allclose(B.std(0), vt["boot_se"].to_numpy(), atol=1e-10), "bootstrap not reproduced"
        ys = targets(tag, sts, mer, pb, det, risk)
        for lab, k in (("Excitatory ~ soma volume", "soma volume"), ("Excitatory ~ depth", "depth"), ("Inhibitory ~ depth", "depth"),
                       ("Inhibitory ~ soma volume", "soma volume"), ("Excitatory ~ RELN", "gene RELN"), ("Excitatory ~ DAB1", "gene DAB1"),
                       ("Excitatory ~ VLDLR", "gene VLDLR"), ("Excitatory ~ RORB", "gene RORB")):
            if lab.lower().startswith({"exc": "excitatory", "inh": "inhibitory"}[tag]):
                assert abs(cn.spearman_rows(x, ys[k])[0] - T2.loc[lab, "r"]) < 1e-9, f"r of {lab} not reproduced"
        vg = cn.Variogram(cn.distances(cent.loc[sts].to_numpy()))
        res = Parallel(n_jobs=16)(delayed(one_boot)(B[b], ys, groups, vg, SEED + 100 + b) for b in range(N_BOOT))
        summarise(rows, tag, "single-nucleus (snATAC)", x, B, ys, res, fe=True)
        # in situ (MERFISH) map
        tab, cpm = merfish_counts(cls)
        sti = [s for s in cent.index if meta.loc[s, "class"] == cls and s in axis.index and s in mer.index
               and np.isfinite(mer.loc[s, ["rho_insitu", "volume_z_median", "depth_median"]].astype(float)).all()]
        Cm = tab.reindex(columns=sti, fill_value=0).to_numpy(float); tot = tab.sum(1).to_numpy(float); cm = cpm.to_numpy()
        xi = rho_map(Cm, tot, cm)
        assert np.allclose(xi, mer.loc[sti, "rho_insitu"].to_numpy(float), atol=1e-3), "in situ map not reproduced"
        xi = mer.loc[sti, "rho_insitu"].to_numpy(float)
        rngm = np.random.default_rng(SEED + 2); Bi = []; redrawn = 0
        while len(Bi) < N_BOOT:                                  # a supertype absent from every resampled donor: redraw
            ix = rngm.integers(0, len(cm), len(cm)); m = rho_map(Cm[ix], tot[ix], cm[ix])
            if np.isfinite(m).all():
                Bi.append(m)
            else:
                redrawn += 1
        Bi = np.array(Bi); print(f"    in situ {tag}: {redrawn} resamples redrawn", flush=True)
        yi = {"soma volume": mer.loc[sti, "volume_z_median"].to_numpy(float), "depth": mer.loc[sti, "depth_median"].to_numpy(float)}
        lab = "Excitatory, in situ ~ soma volume" if tag == "exc" else "Inhibitory, in situ ~ depth"
        assert abs(cn.spearman_rows(xi, yi["soma volume" if tag == "exc" else "depth"])[0] - T2.loc[lab, "r"]) < 1e-9
        vgi = cn.Variogram(cn.distances(cent.loc[sti].to_numpy()))
        resi = Parallel(n_jobs=16)(delayed(one_boot)(Bi[b], yi, None, vgi, SEED + 5000 + b, False) for b in range(N_BOOT))
        summarise(rows, tag, "in situ (MERFISH)", xi, Bi, yi, resi, fe=False)
        for r_ in rows[-2:]:
            r_["n_redrawn"] = redrawn
    pd.DataFrame(rows).to_csv(os.path.join(TAB, "association_uncertainty.csv"), index=False)
    print("EXIT 0")


if __name__ == "__main__":
    main()
