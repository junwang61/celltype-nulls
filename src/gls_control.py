"""
gls_control.py — parametric alternatives to surrogate nulls: generalised least
squares with a covariance over cell types, the cell-type analogue of
phylogenetic GLS (PGLS).

For a map x (the response, as for surrogates of x) and a map y:
    x = a + b y (+ c covariate) + e,   e ~ N(0, s2 V)
  gls_kernel     V = (1 - nu) exp(-(D / l)^2) + nu I   squared-exponential kernel over
                 the centroid distances D; l and nu by REML on a grid
  pgls_tree      V = lam C + (1 - lam) I   C = Brownian-motion covariance of the UPGMA
                 dendrogram of the centroids (unit diagonal); Pagel's lambda by REML
  pgls_taxonomy  V = (1 - nu) B + nu I   B = same-subclass indicator (the taxonomy as
                 the tree: a subclass random effect); nu by REML
  ols            V = I
Both maps are rank-based inverse-normal transformed (as the other tests use
Spearman r); b is tested by t on n - p degrees of freedom.

Scenarios
  A  the simulated datasets of simulation_celltype_nulls.py, regenerated from the
     same seeds (typeI_sim, typeI_realx, power); reproduction is checked against
     the Spearman r recorded there
  B  misspecified covariance: x and y independent fields with exponential
     covariance exp(-D / l), l = 0.5, 1, 2 x median distance (rougher than the
     squared-exponential kernel the GLS assumes)
  C  real maps: x = the expression map of a randomly drawn expressed gene, y an
     independent squared-exponential field (l = median distance)
     (B and C also run naive permutation, MSR and variogram surrogates, 500 each)
  D  the 100 random phenotypes per class of gcea_null_calibration.py (same seeds):
     false genes at FDR < 0.05, transcriptome-wide, with V estimated once per
     phenotype under the null (intercept-only REML)
  E  real data: the cell-type associations of the paper and the transcriptome-wide
     gene count for real vulnerability

Outputs: results/tables/gls_simulation.csv, gls_random_phenotypes.csv,
         gls_real.csv, gls_genes.csv.gz
"""
import os, sys
os.environ.setdefault("OMP_NUM_THREADS", "1"); os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import numpy as np
import pandas as pd
from scipy import stats
from scipy.cluster.hierarchy import linkage, cophenet
from scipy.spatial.distance import squareform
from joblib import Parallel, delayed

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import celltype_nulls as cn
from simulation_celltype_nulls import SCALES, BETAS, N_SIM, N_SUR
from gene_vulnerability_correlates import MIN_DET

ROOT = os.path.dirname(HERE); TAB = os.path.join(ROOT, "results", "tables")
N_JOBS = int(os.environ.get("N_JOBS", "64"))
PARTS = os.environ.get("PARTS", "ABCDE")          # e.g. PARTS=E re-runs only the real-data part
MODELS = ("gls_kernel", "pgls_tree", "pgls_taxonomy", "ols")
L_GRID = [0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.75, 0.9, 1.0, 1.25, 1.5, 2.0, 2.5, 3.0]     # x median distance
NU_GRID = [0.001, 0.01, 0.025, 0.05, 0.1, 0.15, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]
LAM_GRID = list(np.linspace(0, 0.999, 41))


def inormal(v):
    return stats.norm.ppf((stats.rankdata(v) - 0.5) / len(v))


class GLS:
    """REML over a grid of covariance matrices; t test of the first non-intercept coefficient."""
    def __init__(self, Vs):
        self.params = [p for p, _ in Vs]
        Ls = [np.linalg.cholesky(V) for _, V in Vs]
        self.Li = np.stack([np.linalg.inv(L) for L in Ls])
        self.logdet = np.array([2 * np.log(np.diag(L)).sum() for L in Ls])

    def reml(self, x, X):
        n, p = X.shape
        xw = self.Li @ x; Xw = np.einsum("gij,jk->gik", self.Li, X)
        XtX = np.einsum("gip,giq->gpq", Xw, Xw); Xty = np.einsum("gip,gi->gp", Xw, xw)
        beta = np.linalg.solve(XtX, Xty[..., None])[..., 0]
        rss = ((xw - np.einsum("gip,gp->gi", Xw, beta)) ** 2).sum(1); s2 = rss / (n - p)
        ll = -0.5 * ((n - p) * np.log(s2) + self.logdet + np.linalg.slogdet(XtX)[1])
        return ll, beta, s2, XtX

    def test(self, x, y, cov=None):
        n = len(x); cols = [np.ones(n), y] + ([] if cov is None else [cov]); X = np.column_stack(cols)
        ll, beta, s2, XtX = self.reml(x, X); g = int(np.argmax(ll))
        se = np.sqrt(s2[g] * np.linalg.inv(XtX[g])[1, 1]); t = beta[g, 1] / se
        self.last_t = float(t)
        return float(2 * stats.t.sf(abs(t), n - X.shape[1])), self.params[g]

    def null_fit(self, x):
        """Index of the REML covariance for x alone (intercept only)."""
        ll = self.reml(x, np.ones((len(x), 1)))[0]
        return int(np.argmax(ll))


def models(D, groups):
    n = len(D); I = np.eye(n); med = np.median(D[np.triu_indices(n, 1)])
    kern = [((l, nu), (1 - nu) * np.exp(-(D / (l * med)) ** 2) + nu * I) for l in L_GRID for nu in NU_GRID if nu < 1] + [((np.nan, 1.0), I)]
    Z = linkage(squareform(D, checks=False), "average"); coph = squareform(cophenet(Z))
    C = (coph.max() - coph) / coph.max(); np.fill_diagonal(C, 1.0)
    tree = [(lam, lam * C + (1 - lam) * I) for lam in LAM_GRID]
    B = (groups[:, None] == groups[None, :]).astype(float)
    tax = [(nu, (1 - nu) * B + nu * I) for nu in NU_GRID]
    return {"gls_kernel": GLS(kern), "pgls_tree": GLS(tree), "pgls_taxonomy": GLS(tax), "ols": GLS([(0, I)])}


def gls_all(M, x, y, cov=None):
    out = {}
    xi, yi = inormal(x), inormal(y); ci = None if cov is None else inormal(cov)
    for m in MODELS:
        p, par = M[m].test(xi, yi, ci); out[f"P_{m}"] = p; out[f"par_{m}"] = str(par); out[f"t_{m}"] = M[m].last_t
    return out


def field(L, rng):
    return L @ rng.standard_normal(L.shape[0])


# ----------------------------------------------------------------------------- A: reproduced simulations
def sim_jobs(D):
    med = np.median(D[np.triu_indices(len(D), 1)]); jobs = []
    for scale in SCALES:
        K = np.eye(len(D)) if scale == 0 else np.exp(-(D / (scale * med)) ** 2)
        L = np.linalg.cholesky(K + 1e-6 * np.eye(len(D)))
        for kind in ("typeI_sim", "typeI_realx"):
            jobs += [(1_000_000 * SCALES.index(scale) + 10_000 * ("typeI_sim", "typeI_realx").index(kind) + s, kind, scale, np.nan, L)
                     for s in range(N_SIM)]
        if scale in (1.0, 1.5):
            for b in BETAS:
                jobs += [(5_000_000 + 1_000_000 * SCALES.index(scale) + 10_000 * BETAS.index(b) + s, "power", scale, b, L)
                         for s in range(N_SIM)]
    return jobs


def one_a(seed, kind, scale, beta, L, x_real, M):
    rng = np.random.default_rng(seed)
    if kind == "typeI_sim":
        x, y = field(L, rng), field(L, rng)
    elif kind == "typeI_realx":
        x, y = x_real, field(L, rng)
    else:
        x = field(L, rng); z = (x - x.mean()) / x.std()
        e = field(L, rng); e = (e - e.mean()) / e.std()
        y = beta * z + np.sqrt(1 - beta ** 2) * e
    out = {"kind": kind, "scale": scale, "beta": beta, "r": float(cn.spearman_rows(x, y)[0])}
    out.update(gls_all(M, x, y)); return out


# ----------------------------------------------------------------------------- B, C: new scenarios with surrogates
def one_bc(seed, kind, scale, Lx, Ly, gene_maps, groups, D, W, M):
    rng = np.random.default_rng(seed)
    if kind == "typeI_exp":
        x, y = field(Lx, rng), field(Ly, rng); g = ""
    else:
        j = rng.integers(gene_maps.shape[1]); x = gene_maps[:, j]; y = field(Ly, rng); g = int(j)
    res = cn.corr_test(x, y, groups, {"msr": cn.MSR(W), "variogram": cn.Variogram(D)}, n=N_SUR, rng=rng,
                       methods=("naive", "msr", "variogram"))
    res.update({"kind": kind, "scale": scale, "beta": np.nan, "gene_index": g, "morans_I_x": cn.morans_i(x, W), "morans_I_y": cn.morans_i(y, W)})
    res.update(gls_all(M, x, y)); return res


# ----------------------------------------------------------------------------- D: transcriptome-wide with fixed V
def gene_tests(Mm, x, G):
    """t test of every column of G (n x m) as predictor of x, V fixed at the REML fit of x alone."""
    n = len(x); xi = inormal(x); Gi = np.apply_along_axis(inormal, 0, G)
    g = Mm.null_fit(xi); Li = Mm.Li[g]
    xw, one_w, Gw = Li @ xi, Li @ np.ones(n), Li @ Gi
    # partial out the whitened intercept, then simple regression of xw on each whitened gene
    P1 = lambda v: v - np.outer(one_w, one_w @ v) / (one_w @ one_w) if v.ndim == 2 else v - one_w * (one_w @ v) / (one_w @ one_w)
    xr, Gr = P1(xw), P1(Gw)
    b = (Gr * xr[:, None]).sum(0) / (Gr ** 2).sum(0)
    rss = ((xr[:, None] - Gr * b) ** 2).sum(0); se = np.sqrt(rss / (n - 2) / (Gr ** 2).sum(0))
    return 2 * stats.t.sf(np.abs(b / se), n - 2)


def one_d(seed, L, G, M):
    rng = np.random.default_rng(seed); x = L @ rng.standard_normal(L.shape[0])
    out = {"seed": seed}
    for m in ("gls_kernel", "pgls_tree", "pgls_taxonomy", "ols"):
        out[f"genes_{m}"] = int((stats.false_discovery_control(gene_tests(M[m], x, G)) < 0.05).sum())
    return out


def main():
    pb = pd.read_parquet(os.path.join(TAB, "supertype_pseudobulk_mtg.parquet"))
    det = pd.read_parquet(os.path.join(TAB, "supertype_detect_frac_mtg.parquet"))
    cent = pd.read_csv(os.path.join(TAB, "supertype_scvi_centroids_mtg.csv"), index_col=0)
    meta = pd.read_csv(os.path.join(TAB, "supertype_meta_mtg.csv")).set_index("supertype")
    mer = pd.read_csv(os.path.join(TAB, "merfish_supertype_summary.csv")).set_index("supertype")
    mr = pd.read_csv(os.path.join(TAB, "multiregion_abundance.csv"))
    simtab = pd.read_csv(os.path.join(TAB, "simulation_celltype_nulls.csv"))
    sims, rps, reals, genes_out = [], [], [], []
    for tag, cls in (("exc", "Neuronal: Glutamatergic"), ("inh", "Neuronal: GABAergic")):
        axis = pd.read_csv(os.path.join(TAB, f"vuln_axis_full_{tag}.csv")).set_index("supertype")
        sts = [s for s in cent.index if meta.loc[s, "class"] == cls and s in axis.index]
        groups = meta.loc[sts, "subclass"].to_numpy(); x_real = axis.loc[sts, "rho_within_class"].to_numpy()
        D = cn.distances(cent.loc[sts].to_numpy()); W = cn.knn_graph(D, 5); M = models(D, groups)
        med = np.median(D[np.triu_indices(len(D), 1)]); n = len(sts)
        genes = det.columns[(det.loc[sts] >= MIN_DET).any(axis=0).to_numpy()]
        G = pb.loc[sts, genes].to_numpy(dtype=float)
        L1 = np.linalg.cholesky(np.exp(-(D / med) ** 2) + 1e-6 * np.eye(n))
        if "A" in PARTS:      # reproduced simulations
            jobs = sim_jobs(D)
            A = pd.DataFrame(Parallel(n_jobs=N_JOBS, batch_size=32)(delayed(one_a)(sd, k, sc, b, L, x_real, M) for sd, k, sc, b, L in jobs))
            ref = simtab[simtab["class"] == tag].reset_index(drop=True)
            assert len(ref) == len(A) and np.allclose(ref.r.to_numpy(), A.r.to_numpy()), "simulated datasets not reproduced"
            print(f"[{tag}] A: {len(A)} simulated datasets reproduced (max |dr| = {np.abs(ref.r - A.r).max():.1e})", flush=True)
            A["class"] = tag; A["morans_I_y"] = ref.morans_I_y.to_numpy(); sims.append(A)
        if "B" in PARTS:      # misspecified fields and real gene maps, with surrogates
            jobs = []
            for scale in (0.5, 1.0, 2.0):
                Le = np.linalg.cholesky(np.exp(-D / (scale * med)) + 1e-6 * np.eye(n))
                jobs += [(20_000_000 + 1_000_000 * int(scale * 10) + s, "typeI_exp", scale, Le, Le) for s in range(N_SIM)]
            jobs += [(30_000_000 + s, "typeI_gene", 1.0, None, L1) for s in range(N_SIM)]
            BC = pd.DataFrame(Parallel(n_jobs=N_JOBS, batch_size=4)(delayed(one_bc)(sd, k, sc, Lx, Ly, G, groups, D, W, M) for sd, k, sc, Lx, Ly in jobs))
            BC["class"] = tag; sims.append(BC); print(f"[{tag}] B/C done", flush=True)
        if sims and "A" in PARTS and "B" in PARTS:
            pd.concat(sims).to_csv(os.path.join(TAB, "gls_simulation.csv"), index=False)
        if "D" in PARTS:      # random phenotypes, transcriptome-wide
            Dd = pd.DataFrame(Parallel(n_jobs=N_JOBS)(delayed(one_d)(10_000 * (tag == "inh") + s, L1, G, M) for s in range(100)))
            Dd["class"] = tag; rps.append(Dd)
            pd.concat(rps).to_csv(os.path.join(TAB, "gls_random_phenotypes.csv"), index=False)
            print(f"[{tag}] D: mean false genes", Dd.filter(like="genes_").mean().round(2).to_dict(), flush=True)
        if "E" in PARTS:      # real data
            Pg = {m: gene_tests(M[m], x_real, G) for m in MODELS}
            gt = pd.DataFrame({"gene": genes, **{f"P_{m}": Pg[m] for m in MODELS}, **{f"q_{m}": stats.false_discovery_control(Pg[m]) for m in MODELS}})
            gt["class"] = tag; genes_out.append(gt)
            for m in MODELS:
                reals.append({"class": tag, "test": "genes_q05", "model": m, "value": int((gt[f"q_{m}"] < 0.05).sum())})
            st2 = [s for s in sts if s in mer.index]; ix = [sts.index(s) for s in st2]
            M2 = models(D[np.ix_(ix, ix)], groups[ix]); xv = x_real[ix]
            vol, dep, ins = (mer.loc[st2, c].to_numpy(float) for c in ("volume_z_median", "depth_median", "rho_insitu"))
            tests = [("vulnerability~volume_section_z", xv, vol, None), ("vulnerability~depth", xv, dep, None),
                     ("vulnerability~volume_section_z|depth", xv, vol, dep), ("vulnerability~depth|volume_section_z", xv, dep, vol),
                     ("vulnerability~insitu", xv, ins, None), ("insitu~volume_section_z", ins, vol, None), ("insitu~depth", ins, dep, None),
                     ("insitu~volume_section_z|depth", ins, vol, dep)]
            for gname in ("RELN", "DAB1", "VLDLR", "RORB"):
                if gname in pb.columns:
                    tests.append((f"vulnerability~{gname}", x_real, pb.loc[sts, gname].to_numpy(float), None))
            for name, xx, yy, cv in tests:
                res = gls_all(M if len(xx) == n else M2, xx, yy, cv)
                for m in MODELS:
                    reals.append({"class": tag, "test": name, "model": m, "value": res[f"P_{m}"], "t": res[f"t_{m}"], "param": res[f"par_{m}"]})
            prop = {"exc": ("volume_section_z", "volume_z_median"), "inh": ("depth", "depth_median")}[tag]
            for reg, g in mr[mr.cell_class == cls].groupby("region"):
                v = g.set_index("supertype").rho_within_class
                sr = [s for s in cent.index if meta.loc[s, "class"] == cls and s in v.index and s in mer.index and np.isfinite(v[s])]
                if len(sr) < 15:
                    continue
                Mr = models(cn.distances(cent.loc[sr].to_numpy()), meta.loc[sr, "subclass"].to_numpy())
                res = gls_all(Mr, v[sr].to_numpy(), mer.loc[sr, prop[1]].to_numpy(float))
                for m in MODELS:
                    reals.append({"class": tag, "test": f"region_{reg}~{prop[0]}", "model": m, "value": res[f"P_{m}"], "t": res[f"t_{m}"], "param": res[f"par_{m}"]})
            pd.DataFrame(reals).to_csv(os.path.join(TAB, "gls_real.csv"), index=False)
            pd.concat(genes_out).to_csv(os.path.join(TAB, "gls_genes.csv.gz"), index=False)
            print(f"[{tag}] E done", flush=True)
    if reals:
        print(pd.DataFrame(reals).pivot_table(index=["class", "test"], columns="model", values="value", aggfunc="first").round(4).to_string())
    print("EXIT 0", flush=True)


if __name__ == "__main__":
    main()
