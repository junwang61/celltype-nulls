"""
second_atlas_psychad.py — the analyses of the SEA-AD atlas repeated in an
independent atlas with an independent taxonomy: PsychAD, RADC (ROSMAP) dorsolateral
prefrontal cortex cohort (CELLxGENE; 152 donors; 18 excitatory and 21 inhibitory
neuronal subtypes from its own clustering).

  vulnerability  per subtype, Spearman correlation between its within-class
                 proportion and AD status (1 = AD, 0 = control; donors with another
                 status excluded) across donors (equivalent to a rank-biserial
                 comparison); PsychAD has no Braak or CERAD score
  geometry       up to PER_ST nuclei per neuronal subtype, log counts per 10,000,
                 2,000 most variable genes, z-scored, 30 principal components;
                 subtype centroids in PC space (the atlas provides no latent space)
  tests          Moran's I with class-level and subclass-preserving nulls;
                 simulated type I error of each null on this geometry; gene-level
                 false discoveries for random phenotypes and for AD vulnerability
                 under naive permutation and variogram surrogates

Output: results/tables/psychad_vulnerability.csv, psychad_subtype_centroids.csv,
        psychad_second_atlas.csv (summary), psychad_simulation.csv, psychad_random_phenotypes.csv
"""
import os, sys
os.environ.setdefault("OMP_NUM_THREADS", "8")
import numpy as np
import pandas as pd
import h5py
import scipy.sparse as sp
from scipy import stats
from sklearn.decomposition import PCA
from joblib import Parallel, delayed

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import celltype_nulls as cn
from gene_vulnerability_correlates import rank_center
from gse_supertype_mapping import read_rows, lognorm

ROOT = os.path.dirname(HERE); TAB = os.path.join(ROOT, "results", "tables")
H5 = os.path.join(ROOT, "data", "sc_raw", "PSYCHAD_DLPFC", "RADC_DLPFC.h5ad")
PER_ST, HVG, NPC, SEED, N_SUR, N_SIM, N_PHENO = 1000, 2000, 30, 0, 10000, 500, 100
METHODS = ("naive", "stratified", "fixed_effect", "msr", "variogram")


def col(o, k):
    g = o[k]
    if isinstance(g, h5py.Group):
        c = np.array([x.decode() if isinstance(x, bytes) else x for x in g["categories"][:]], dtype=object)
        return c[g["codes"][:]]
    return g[:]


def vulnerability(obs):
    d = obs[obs.AD_status.isin(["Yes", "No"])]
    rows = []
    for cls, g in d.groupby("cls"):
        tab = pd.crosstab(g.donor, g.subtype); prop = tab.div(tab.sum(1), axis=0)
        ad = (g.groupby("donor").AD_status.first().reindex(prop.index) == "Yes").astype(int)
        for st in prop.columns:
            r, p = stats.spearmanr(prop[st], ad)
            rows.append({"class": cls, "subtype": st, "subclass": g.loc[g.subtype == st, "subclass"].iloc[0],
                         "rho_AD": r, "p_AD": p, "n_nuclei": int(tab[st].sum())})
    v = pd.DataFrame(rows)
    v["q_AD"] = v.groupby("class").p_AD.transform(lambda p: stats.false_discovery_control(p.to_numpy()))
    return v, int(d.donor.nunique())


def main():
    with h5py.File(H5, "r") as f:
        o = f["obs"]
        obs = pd.DataFrame({"cls": col(o, "class"), "subclass": col(o, "subclass"), "subtype": col(o, "subtype"),
                            "donor": col(o, "donor_id"), "AD_status": col(o, "AD_status")})
        genes = col(f["var"], "feature_name").astype(str)
    obs = obs[obs.cls.isin(["EN", "IN"])].copy()
    v, n_donors = vulnerability(obs)
    v.to_csv(os.path.join(TAB, "psychad_vulnerability.csv"), index=False)
    print(f"donors AD/control: {n_donors}; subtypes {len(v)}", flush=True)
    # geometry and pseudobulk from sampled nuclei
    rng = np.random.default_rng(SEED); rows = []
    for st, g in obs.groupby("subtype"):
        ix = g.index.to_numpy(); rows.append(rng.choice(ix, min(len(ix), PER_ST), replace=False))
    rows = np.sort(np.concatenate(rows)); st_of = obs.loc[rows, "subtype"].to_numpy()
    with h5py.File(H5, "r") as f:
        M = lognorm(read_rows(f["X"], rows, len(genes))).tocsc()
    mu = np.asarray(M.mean(0)).ravel(); var = np.asarray(M.multiply(M).mean(0)).ravel() - mu ** 2
    hv = np.argsort(-(var / (mu + 1e-3)))[:HVG]; sd = np.sqrt(var[hv]); sd[sd == 0] = 1
    Z = PCA(NPC, random_state=SEED).fit_transform((M[:, hv].toarray() - mu[hv]) / sd)
    sts = sorted(set(st_of))
    cent = pd.DataFrame([Z[st_of == s].mean(0) for s in sts], index=sts)
    cent.to_csv(os.path.join(TAB, "psychad_subtype_centroids.csv"))
    Mr = M.tocsr()
    pb = pd.DataFrame(np.array([np.asarray(Mr[st_of == s].mean(0)).ravel() for s in sts]), index=sts, columns=genes)
    det = pd.DataFrame(np.array([np.asarray((Mr[st_of == s] > 0).mean(0)).ravel() for s in sts]), index=sts, columns=genes)
    print("geometry and pseudobulk done", flush=True)

    summ, sims, rps = [], [], []
    vv = v.set_index("subtype")
    for cls in ("EN", "IN"):
        s_ = [s for s in sts if vv.loc[s, "class"] == cls]
        x = vv.loc[s_, "rho_AD"].to_numpy(); groups = vv.loc[s_, "subclass"].to_numpy()
        D = cn.distances(cent.loc[s_].to_numpy()); W = cn.knn_graph(D, 5)
        rng = np.random.default_rng(SEED)
        I = cn.morans_i(x, W)
        nc = np.array([cn.morans_i(p, W) for p in cn.naive(x, N_SUR, rng)])
        ns = np.array([cn.morans_i(p, W) for p in cn.stratified(x, groups, N_SUR, rng)])
        rec = {"class": cls, "n_subtypes": len(s_), "n_donors": n_donors, "n_depleted_q05": int(((vv.loc[s_, "q_AD"] < 0.05) & (x < 0)).sum()),
               "n_retained_q05": int(((vv.loc[s_, "q_AD"] < 0.05) & (x > 0)).sum()),
               "morans_I": I, "null_class_mean": nc.mean(), "P_class": (1 + np.sum(nc >= I)) / (1 + N_SUR),
               "null_subclass_mean": ns.mean(), "P_subclass": (1 + np.sum(ns >= I)) / (1 + N_SUR)}
        # simulation on this geometry: independent fields at the median-distance length scale
        med = np.median(D[np.triu_indices(len(D), 1)])
        L = np.linalg.cholesky(np.exp(-(D / med) ** 2) + 1e-6 * np.eye(len(D)))
        def one(seed):
            r_ = np.random.default_rng(seed)
            a, b = L @ r_.standard_normal(len(D)), L @ r_.standard_normal(len(D))
            out = cn.corr_test(a, b, groups, {"msr": cn.MSR(W), "variogram": cn.Variogram(D)}, n=500, rng=r_, methods=METHODS)
            out["morans_I"] = cn.morans_i(b, W); return out
        sim = pd.DataFrame(Parallel(n_jobs=48)(delayed(one)(100_000 * (cls == "IN") + s) for s in range(N_SIM))); sim["class"] = cls
        sims.append(sim)
        for m in METHODS:
            rec[f"sim_typeI_{m}"] = float(np.mean(sim[f"P_{m}"] <= 0.05))
        rec["sim_moran_mean"] = sim.morans_I.mean()
        # gene level: AD vulnerability and random phenotypes
        g_ok = det.columns[(det.loc[s_] >= 0.10).any(axis=0).to_numpy()]
        RY = rank_center(pb.loc[s_, g_ok].to_numpy(dtype=float), 0)
        def count(xx, method, r_):
            r = rank_center(xx[:, None], 0)[:, 0] @ RY; cnt = np.zeros(len(r))
            gen = (lambda n: cn.naive(xx, n, r_)) if method == "naive" else (lambda n: cn.Variogram(D)(xx, n, r_))
            for _ in range(N_SUR // 1000):
                Rn = rank_center(gen(1000).T, 0).T @ RY
                cnt += (np.abs(Rn) >= np.abs(r)[None, :] - 1e-12).sum(0)
            return int((stats.false_discovery_control((1 + cnt) / (1 + N_SUR)) < 0.05).sum())
        for m in ("naive", "variogram"):
            rec[f"genes_AD_{m}"] = count(x, m, np.random.default_rng(SEED))
        def rp(seed):
            r_ = np.random.default_rng(seed); xx = L @ r_.standard_normal(len(D))
            return {"seed": seed, "morans_I": cn.morans_i(xx, W), **{f"genes_{m}": count(xx, m, r_) for m in ("naive", "variogram")}}
        rp_ = pd.DataFrame(Parallel(n_jobs=24)(delayed(rp)(200_000 * (cls == "IN") + s) for s in range(N_PHENO))); rp_["class"] = cls
        rps.append(rp_)
        for m in ("naive", "variogram"):
            rec[f"rp_genes_{m}_mean"] = rp_[f"genes_{m}"].mean(); rec[f"rp_genes_{m}_frac_any"] = float((rp_[f"genes_{m}"] > 0).mean())
        rec["n_genes"] = len(g_ok)
        summ.append(rec); print("   ", {k: (round(v_, 3) if isinstance(v_, float) else v_) for k, v_ in rec.items()}, flush=True)
        pd.DataFrame(summ).to_csv(os.path.join(TAB, "psychad_second_atlas.csv"), index=False)
    pd.concat(sims).to_csv(os.path.join(TAB, "psychad_simulation.csv"), index=False)
    pd.concat(rps).to_csv(os.path.join(TAB, "psychad_random_phenotypes.csv"), index=False)
    print("EXIT 0", flush=True)


if __name__ == "__main__":
    main()
