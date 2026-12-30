"""
gene_geometry_independence.py — transcriptome-wide correlates of vulnerability
with (i) a cell-type geometry that does not contain the tested genes, and
(ii) enough surrogates to resolve the Benjamini-Hochberg threshold
(revision: reviewer 1, points 3 and 4).

Real vulnerability (MTG snATAC) is correlated with the mean expression of every
expressed gene across supertypes; P from variogram surrogates of vulnerability,
shared across genes, Benjamini-Hochberg FDR within each run.

  mc        the primary scVI geometry, 10 independent draws of 10,000 surrogates
            (seeds 101-110): per-draw gene lists, and P pooled over 100,000
            surrogates (minimum attainable P 1e-5)
  chromatin geometry from chromVAR motif deviations of snATAC nuclei (a different
            modality; geometry_mismatch.py), 3 draws of 10,000
  genesplit expressed genes split at random into halves A and B; the geometry is
            the first 20 principal components of the z-scored pseudobulk of the
            2,000 most variable genes of A, and only genes of B are tested (then
            A and B swapped), so no tested gene enters its own geometry; 5 splits
  donorsplit donors split at random into halves; the geometry is the scVI centroids
            of nuclei from one half, the expression means come from nuclei of
            the other half (then swapped), so sampling noise is not shared
            (needs export_sampled_nuclei.py); 3 splits

Outputs: results/tables/gene_geometry_runs.csv.gz (P per gene and run),
         gene_geometry_categories.csv.gz, gene_geometry_summary.csv
"""
import os, sys
os.environ.setdefault("OMP_NUM_THREADS", "2"); os.environ.setdefault("OPENBLAS_NUM_THREADS", "2")
import numpy as np
import pandas as pd
from scipy import stats
from joblib import Parallel, delayed

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import celltype_nulls as cn
from gene_vulnerability_correlates import gene_sets, rank_center, REELIN_SETS, MIN_DET
from geometry_mismatch import chrom_distance

ROOT = os.path.dirname(HERE); TAB = os.path.join(ROOT, "results", "tables")
NUC = os.path.join(ROOT, "data", "sc", "SEAAD_MTG", "sampled_neuronal_nuclei.h5ad")
N_SUR, CHUNK = 10000, 1000
N_JOBS = int(os.environ.get("N_JOBS", "30")); PARTS = os.environ.get("PARTS", "MCGD")
TRANSLATION = r"translation|Peptide Chain Elongation|SRP-dependent|ribosom|Selenocysteine|Nonsense Mediated Decay"


def cats_matrix(genes, sets):
    gi = {g: i for i, g in enumerate(genes)}
    cats = {k: [gi[g] for g in v if g in gi] for k, v in sets.items()}
    cats = {k: v for k, v in cats.items() if 10 <= len(v) <= 200 or (k.split(": ", 1)[1] in REELIN_SETS and len(v) > 0)}
    Mm = np.zeros((len(genes), len(cats)))
    for j, v in enumerate(cats.values()):
        Mm[v, j] = 1.0 / len(v)
    return list(cats), Mm


def run(x, D, Y, Mm, seed):
    """Exceedance counts of |r| (genes) and |competitive score| (categories) over N_SUR variogram surrogates."""
    RY = rank_center(Y, 0); r = rank_center(x[:, None], 0)[:, 0] @ RY; score = r @ Mm - r.mean()
    rng = np.random.default_rng(seed); gen = cn.Variogram(D); cg = np.zeros(len(r)); cc = np.zeros(len(score))
    for _ in range(N_SUR // CHUNK):
        Rn = rank_center(gen(x, CHUNK, rng).T, 0).T @ RY
        cg += (np.abs(Rn) >= np.abs(r)[None, :] - 1e-12).sum(0)
        Cn = Rn @ Mm - Rn.mean(1, keepdims=True)
        cc += (np.abs(Cn) >= np.abs(score)[None, :] - 1e-12).sum(0)
    return r, cg, score, cc


def pca_distance(P):
    v = P.var(0); P = P[:, np.argsort(-v)[:2000]]
    Z = (P - P.mean(0)) / np.where(P.std(0) > 0, P.std(0), 1)
    U, S, _ = np.linalg.svd(Z - Z.mean(0), full_matrices=False)
    return cn.distances(U[:, :20] * S[:20])


def task(tag, geom, seed, x, D, genes, Y, sets):
    names, Mm = cats_matrix(genes, sets)
    r, cg, score, cc = run(x, D, Y, Mm, seed)
    g = pd.DataFrame({"class": tag, "geometry": geom, "seed": seed, "gene": genes, "r": r, "exceed": cg.astype(int), "n_sur": N_SUR})
    c = pd.DataFrame({"class": tag, "geometry": geom, "seed": seed, "category": names, "score": score, "exceed": cc.astype(int), "n_sur": N_SUR})
    print(f"  [{tag}] {geom} seed {seed}: {len(genes)} genes", flush=True)
    return g, c


def donor_split_inputs(sts, genes, seed):
    import anndata as ad
    A = ad.read_h5ad(NUC); A = A[A.obs.supertype.isin(sts)]
    donors = np.array(sorted(A.obs["Donor ID"].unique())); rng = np.random.default_rng(seed)
    half = set(rng.choice(donors, len(donors) // 2, replace=False))
    inA = A.obs["Donor ID"].isin(half).to_numpy()
    X = A[:, list(genes)].X.tocsr(); s = np.asarray(A.X.sum(1)).ravel(); s[s == 0] = 1
    import scipy.sparse as sp
    L = sp.diags(1e4 / s) @ X; L.data = np.log1p(L.data); L = L.tocsr()
    st = A.obs.supertype.to_numpy(); Z = A.obsm["X_scVI_atlas"]
    out = []
    for geo_mask, expr_mask, lab in ((inA, ~inA, "A->B"), (~inA, inA, "B->A")):
        C = np.array([Z[geo_mask & (st == t)].mean(0) for t in sts])
        Y = np.array([np.asarray(L[expr_mask & (st == t)].mean(0)).ravel() for t in sts])
        n_min = min(min((geo_mask & (st == t)).sum(), (expr_mask & (st == t)).sum()) for t in sts)
        out.append((lab, cn.distances(C), Y, n_min))
    return out


def main():
    pb = pd.read_parquet(os.path.join(TAB, "supertype_pseudobulk_mtg.parquet"))
    det = pd.read_parquet(os.path.join(TAB, "supertype_detect_frac_mtg.parquet"))
    cent = pd.read_csv(os.path.join(TAB, "supertype_scvi_centroids_mtg.csv"), index_col=0)
    meta = pd.read_csv(os.path.join(TAB, "supertype_meta_mtg.csv")).set_index("supertype")
    C = pd.read_csv(os.path.join(TAB, "supertype_chromvar_centroids_mtg.csv"), index_col=0)
    sets = gene_sets(); jobs = []; info = []
    for tag, cls in (("exc", "Neuronal: Glutamatergic"), ("inh", "Neuronal: GABAergic")):
        axis = pd.read_csv(os.path.join(TAB, f"vuln_axis_full_{tag}.csv")).set_index("supertype")
        sts = [s for s in cent.index if meta.loc[s, "class"] == cls and s in axis.index]
        x = axis.loc[sts, "rho_within_class"].to_numpy()
        genes = det.columns[(det.loc[sts] >= MIN_DET).any(axis=0).to_numpy()]
        Y = pb.loc[sts, genes].to_numpy(float); D = cn.distances(cent.loc[sts].to_numpy())
        if "M" in PARTS:
            jobs += [(tag, "scvi", s, x, D, genes, Y) for s in range(101, 111)]
        if "C" in PARTS:
            jobs += [(tag, "chromatin", s, x, chrom_distance(C, sts), genes, Y) for s in range(201, 204)]
        if "G" in PARTS:
            for sp_ in range(5):
                perm = np.random.default_rng(300 + sp_).permutation(len(genes)); h = len(genes) // 2
                for a, b, lab in ((perm[:h], perm[h:], "a"), (perm[h:], perm[:h], "b")):
                    Dg = pca_distance(pb.loc[sts, genes[a]].to_numpy(float))
                    info.append({"class": tag, "geometry": f"genesplit{sp_}{lab}", "mantel_with_scvi": stats.spearmanr(
                        Dg[np.triu_indices(len(sts), 1)], D[np.triu_indices(len(sts), 1)])[0]})
                    jobs.append((tag, f"genesplit{sp_}{lab}", 400 + sp_, x, Dg, genes[np.sort(b)], Y[:, np.sort(b)]))
        if "D" in PARTS and os.path.exists(NUC):
            for sp_ in range(3):
                for lab, Dd, Yd, n_min in donor_split_inputs(sts, genes, 500 + sp_):
                    info.append({"class": tag, "geometry": f"donorsplit{sp_}{lab}", "min_nuclei_per_supertype": int(n_min),
                                 "mantel_with_scvi": stats.spearmanr(Dd[np.triu_indices(len(sts), 1)], D[np.triu_indices(len(sts), 1)])[0]})
                    jobs.append((tag, f"donorsplit{sp_}{lab}", 600 + sp_, x, Dd, genes, Yd))
    print(f"{len(jobs)} runs", flush=True)
    out = Parallel(n_jobs=N_JOBS)(delayed(task)(*j, sets) for j in jobs)
    G = pd.concat([o[0] for o in out]); K = pd.concat([o[1] for o in out])
    old = os.path.join(TAB, "gene_geometry_runs.csv.gz")
    if os.path.exists(old) and PARTS != "MCGD":                 # partial re-run: keep the other geometries
        G = pd.concat([pd.read_csv(old).pipe(lambda d: d[~d.geometry.isin(G.geometry.unique()) | ~d["class"].isin(G["class"].unique())]), G])
        K = pd.concat([pd.read_csv(os.path.join(TAB, "gene_geometry_categories.csv.gz")).pipe(
            lambda d: d[~d.geometry.isin(K.geometry.unique()) | ~d["class"].isin(K["class"].unique())]), K])
    G.to_csv(old, index=False); K.to_csv(os.path.join(TAB, "gene_geometry_categories.csv.gz"), index=False)
    if info:
        I = pd.DataFrame(info); fi = os.path.join(TAB, "gene_geometry_info.csv")
        if os.path.exists(fi) and PARTS != "MCGD":                 # keep the other geometries' rows
            old_i = pd.read_csv(fi); I = pd.concat([old_i[~old_i.geometry.isin(I.geometry)], I])
        I.to_csv(fi, index=False)
    summarise(G, K)
    print("EXIT 0", flush=True)


def summarise(G, K):
    rows = []
    prim = {c: set(d.gene[d.q < 0.05]) for c, d in
            pd.concat([pd.read_csv(os.path.join(TAB, f"gene_vulnerability_correlates_{c}.csv.gz")).assign(cls=c) for c in ("exc", "inh")])
            .rename(columns={"q_variogram": "q"}).groupby("cls")}
    for (c, geom, seed), d in G.groupby(["class", "geometry", "seed"]):
        q = stats.false_discovery_control((1 + d.exceed) / (1 + d.n_sur)); sig = set(d.gene[q < 0.05])
        k = K[(K["class"] == c) & (K.geometry == geom) & (K.seed == seed)]
        qk = stats.false_discovery_control((1 + k.exceed) / (1 + k.n_sur)); ks = k[qk < 0.05]
        tested = set(d.gene); pr = prim[c] & tested
        rows.append({"class": c, "geometry": geom, "seed": seed, "n_tested": len(d), "genes_q05": len(sig),
                     "overlap_primary": len(sig & pr), "primary_in_tested": len(pr),
                     "jaccard_primary": len(sig & pr) / max(1, len(sig | pr)), "categories_q05": len(ks),
                     "translation_categories_q05": int(ks.category.str.contains(TRANSLATION, case=False, regex=True).sum()),
                     "translation_categories_tested": int(k.category.str.contains(TRANSLATION, case=False, regex=True).sum())})
    S = pd.DataFrame(rows)
    # pooled over the 10 primary-geometry draws (100,000 surrogates)
    for c, d in G[G.geometry == "scvi"].groupby("class"):
        a = d.groupby("gene").agg(exceed=("exceed", "sum"), n_sur=("n_sur", "sum"))
        q = stats.false_discovery_control((1 + a.exceed) / (1 + a.n_sur))
        per = {s: set(dd.gene[stats.false_discovery_control((1 + dd.exceed) / (1 + dd.n_sur)) < 0.05]) for s, dd in d.groupby("seed")}
        freq = pd.Series([sum(g in v for v in per.values()) for g in a.index], index=a.index)
        k = K[(K["class"] == c) & (K.geometry == "scvi")].groupby("category").agg(exceed=("exceed", "sum"), n_sur=("n_sur", "sum"))
        qk = stats.false_discovery_control((1 + k.exceed) / (1 + k.n_sur))
        sig = set(a.index[q < 0.05])
        S = pd.concat([S, pd.DataFrame([{"class": c, "geometry": "scvi_pooled_100k", "seed": -1, "n_tested": len(a),
                                          "genes_q05": int((q < 0.05).sum()), "genes_in_all_10_draws": int((freq == 10).sum()),
                                          "genes_in_any_draw": int((freq > 0).sum()), "genes_per_draw_min": min(len(v) for v in per.values()),
                                          "genes_per_draw_max": max(len(v) for v in per.values()),
                                          "overlap_primary": len(sig & prim[c]), "categories_q05": int((qk < 0.05).sum()),
                                          "translation_categories_q05": int(k.index[qk < 0.05].str.contains(TRANSLATION, case=False, regex=True).sum())}])])
        pd.DataFrame({"gene": a.index, "P_pooled_100k": (1 + a.exceed) / (1 + a.n_sur), "q_pooled_100k": q, "n_draws_q05": freq.values}).to_csv(
            os.path.join(TAB, f"gene_mc_pooled_{c}.csv.gz"), index=False)
    S.to_csv(os.path.join(TAB, "gene_geometry_summary.csv"), index=False)
    pd.set_option("display.width", 250); print(S.round(3).to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
