"""
figure_data_extra.py — data for the illustrative panels of the
figures, saved so that the figures only read tables.

  merfish_section_cells.csv   one MERFISH section (a low-pathology donor) with the
                              cells that carry a cortical depth: coordinates rotated
                              so that depth increases downwards, class, supertype,
                              depth, volume
  concept_example.csv /       two independent Gaussian random fields on the inhibitory
  concept_nulls.csv           supertype geometry (the first seed, in order, for which
                              naive permutation gives P < 0.01 and variogram
                              surrogates P > 0.2), with both null distributions
  example_gene_nulls.csv      null distributions of r for DAB1 against excitatory
                              vulnerability (naive and variogram, 10,000 each)
  surrogate_moran.csv         Moran's I of vulnerability and of 1,000 surrogates per null
  vulnerability_correlogram.csv  pairwise vulnerability similarity by centroid distance
  merfish_depth_profiles.csv  cortical depth distributions of depleted / retained /
                              unchanged supertypes (MERFISH)
  concept_variogram.csv       variogram of the concept map and of its surrogates
"""
import os, sys
import numpy as np
import pandas as pd
import h5py

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import celltype_nulls as cn

ROOT = os.path.dirname(HERE); TAB = os.path.join(ROOT, "results", "tables")
H5 = os.path.join(ROOT, "data", "sc_raw", "SEAAD_MTG_MERFISH", "SEAAD_MTG_MERFISH.2024-12-11.h5ad")
SECTION = "H21.33.001.Cx22.MTG.02.007.1.01.03"


def col(o, k):
    g = o[k]
    if isinstance(g, h5py.Group):
        c = np.array([x.decode() if isinstance(x, bytes) else x for x in g["categories"][:]], dtype=object)
        return c[g["codes"][:]]
    return g[:]


def merfish_section():
    with h5py.File(H5, "r") as f:
        o = f["obs"]; sec = col(o, "Section"); m = np.flatnonzero(sec == SECTION)
        d = pd.DataFrame({k: col(o, c)[m] for k, c in (("cls", "Class"), ("subclass", "Subclass"), ("supertype", "Supertype"),
                                                         ("depth", "Normalized depth from pia"), ("volume", "Cell volume"),
                                                         ("conf", "Supertype confidence"), ("donor", "Donor ID"),
                                                         ("cps", "Continuous Pseudo-progression Score"))})
        xy = f["obsm"]["spatial"][m[0]:m[-1] + 1][m - m[0]]
    d["x"], d["y"] = xy[:, 0], xy[:, 1]
    d = d[d.depth.notna()].copy()
    A = np.column_stack([np.ones(len(d)), d.x, d.y]); g = np.linalg.lstsq(A, d.depth, rcond=None)[0][1:]
    u = g / np.linalg.norm(g); v = np.array([-u[1], u[0]])                 # u: direction of increasing depth
    P = d[["x", "y"]].to_numpy() - d[["x", "y"]].to_numpy().mean(0)
    d["along"], d["down"] = P @ v, P @ u
    d.to_csv(os.path.join(TAB, "merfish_section_cells.csv"), index=False)
    print(f"section {SECTION}: {len(d)} cells with depth; donor {d.donor.iloc[0]}, pseudo-progression {d.cps.iloc[0]:.2f}")


def concept():
    cent = pd.read_csv(os.path.join(TAB, "supertype_scvi_centroids_mtg.csv"), index_col=0)
    meta = pd.read_csv(os.path.join(TAB, "supertype_meta_mtg.csv")).set_index("supertype")
    sts = [s for s in cent.index if meta.loc[s, "class"] == "Neuronal: GABAergic"]
    D = cn.distances(cent.loc[sts].to_numpy()); W = cn.knn_graph(D, 5)
    med = np.median(D[np.triu_indices(len(D), 1)])
    L = np.linalg.cholesky(np.exp(-(D / med) ** 2) + 1e-6 * np.eye(len(D)))
    for seed in range(1000):
        rng = np.random.default_rng(seed)
        a, b = L @ rng.standard_normal(len(D)), L @ rng.standard_normal(len(D))
        r = cn.spearman_rows(a, b)[0]
        nn = cn.spearman_rows(cn.naive(a, 10000, rng), b); pn = cn.p_two_sided(r, nn)
        if pn >= 0.01:
            continue
        nv = cn.spearman_rows(cn.Variogram(D)(a, 10000, rng), b); pv = cn.p_two_sided(r, nv)
        if pv > 0.2:
            break
    pd.DataFrame({"supertype": sts, "map_a": a, "map_b": b}).to_csv(os.path.join(TAB, "concept_example.csv"), index=False)
    pd.DataFrame({"r_naive": nn, "r_variogram": nv}).to_csv(os.path.join(TAB, "concept_nulls.csv"), index=False)
    print(f"concept: seed {seed}, r = {r:.2f}, naive P = {pn:.4f}, variogram P = {pv:.3f}, I = {cn.morans_i(a, W):.2f}/{cn.morans_i(b, W):.2f}")


def gene_example(gene="DAB1"):
    cent = pd.read_csv(os.path.join(TAB, "supertype_scvi_centroids_mtg.csv"), index_col=0)
    meta = pd.read_csv(os.path.join(TAB, "supertype_meta_mtg.csv")).set_index("supertype")
    pb = pd.read_parquet(os.path.join(TAB, "supertype_pseudobulk_mtg.parquet"))
    axis = pd.read_csv(os.path.join(TAB, "vuln_axis_full_exc.csv")).set_index("supertype")
    sts = [s for s in cent.index if meta.loc[s, "class"] == "Neuronal: Glutamatergic" and s in axis.index]
    x = axis.loc[sts, "rho_within_class"].to_numpy(); y = pb.loc[sts, gene].to_numpy()
    D = cn.distances(cent.loc[sts].to_numpy()); rng = np.random.default_rng(0)
    r = cn.spearman_rows(x, y)[0]
    nn = cn.spearman_rows(cn.naive(x, 10000, rng), y); nv = cn.spearman_rows(cn.Variogram(D)(x, 10000, rng), y)
    pd.DataFrame({"r_naive": nn, "r_variogram": nv}).to_csv(os.path.join(TAB, "example_gene_nulls.csv"), index=False)
    pd.DataFrame({"supertype": sts, "vulnerability": x, gene: y, "subclass": meta.loc[sts, "subclass"].to_numpy()}).to_csv(
        os.path.join(TAB, "example_gene_values.csv"), index=False)
    print(f"{gene}: r = {r:.2f}, naive P = {cn.p_two_sided(r, nn):.4f}, variogram P = {cn.p_two_sided(r, nv):.3f}")


def surrogate_moran():
    """Moran's I of real vulnerability and of 1,000 surrogates under each null; correlogram."""
    cent = pd.read_csv(os.path.join(TAB, "supertype_scvi_centroids_mtg.csv"), index_col=0)
    meta = pd.read_csv(os.path.join(TAB, "supertype_meta_mtg.csv")).set_index("supertype")
    rows, cor = [], []
    for tag, cls in (("exc", "Neuronal: Glutamatergic"), ("inh", "Neuronal: GABAergic")):
        axis = pd.read_csv(os.path.join(TAB, f"vuln_axis_full_{tag}.csv")).set_index("supertype")
        sts = [s for s in cent.index if meta.loc[s, "class"] == cls and s in axis.index]
        x = axis.loc[sts, "rho_within_class"].to_numpy(); g = meta.loc[sts, "subclass"].to_numpy()
        D = cn.distances(cent.loc[sts].to_numpy()); W = cn.knn_graph(D, 5); rng = np.random.default_rng(0)
        rows.append({"class": tag, "null": "observed", "morans_I": cn.morans_i(x, W)})
        for name, S in (("Naive", cn.naive(x, 1000, rng)), ("Within subclass", cn.stratified(x, g, 1000, rng)),
                        ("MSR", cn.MSR(W)(x, 1000, rng)), ("Variogram", cn.Variogram(D)(x, 1000, rng))):
            rows += [{"class": tag, "null": name, "morans_I": cn.morans_i(v, W)} for v in S]
        # correlogram: correlation of z-scored vulnerability between supertype pairs, by distance decile
        z = (x - x.mean()) / x.std(); iu = np.triu_indices(len(x), 1); d = D[iu]; prod = z[iu[0]] * z[iu[1]]
        edges = np.quantile(d, np.linspace(0, 1, 9))
        P = np.array([((z_ := rng.permutation(z))[iu[0]] * z_[iu[1]]) for _ in range(1000)])
        for b_ in range(8):
            m = (d >= edges[b_]) & (d <= edges[b_ + 1])
            nb = P[:, m].mean(1)
            cor.append({"class": tag, "bin": b_, "distance_mid": float(np.median(d[m])), "observed": float(prod[m].mean()),
                        "null_lo": float(np.quantile(nb, 0.025)), "null_hi": float(np.quantile(nb, 0.975))})
    pd.DataFrame(rows).to_csv(os.path.join(TAB, "surrogate_moran.csv"), index=False)
    pd.DataFrame(cor).to_csv(os.path.join(TAB, "vulnerability_correlogram.csv"), index=False)
    print("surrogate Moran and correlogram written")


def merfish_depth_profiles():
    """Depth distribution of cells of depleted, retained and unchanged supertypes (MERFISH, confidence >= 0.5)."""
    with h5py.File(H5, "r") as f:
        o = f["obs"]
        d = pd.DataFrame({"cls": col(o, "Class"), "supertype": col(o, "Supertype"), "depth": col(o, "Normalized depth from pia"),
                          "conf": col(o, "Supertype confidence")})
    d = d[(d.conf >= 0.5) & d.depth.notna()]
    rows = []
    for tag, cls in (("exc", "Neuronal: Glutamatergic"), ("inh", "Neuronal: GABAergic")):
        a = pd.read_csv(os.path.join(TAB, f"vuln_axis_full_{tag}.csv")).set_index("supertype")
        grp = np.where(~a.significant_FDR05, "Unchanged", np.where(a.rho_within_class < 0, "Depleted", "Retained"))
        gmap = dict(zip(a.index, grp)); dd = d[(d.cls == cls) & d.supertype.isin(a.index)]
        edges = np.linspace(0, 1, 26)
        for g_, sub in dd.groupby(dd.supertype.map(gmap)):
            h, _ = np.histogram(sub.depth.clip(0, 1), bins=edges, density=True)
            rows += [{"class": tag, "group": g_, "depth_mid": (edges[i] + edges[i + 1]) / 2, "density": h[i], "n_cells": len(sub)} for i in range(len(h))]
    pd.DataFrame(rows).to_csv(os.path.join(TAB, "merfish_depth_profiles.csv"), index=False)
    print("depth profiles written")


def concept_variogram():
    """Variogram of concept map 1 and of example surrogates (for Fig 1E-F)."""
    cent = pd.read_csv(os.path.join(TAB, "supertype_scvi_centroids_mtg.csv"), index_col=0)
    ce = pd.read_csv(os.path.join(TAB, "concept_example.csv")).set_index("supertype")
    sts = list(ce.index); D = cn.distances(cent.loc[sts].to_numpy()); V = cn.Variogram(D); rng = np.random.default_rng(1)
    a = ce.map_a.to_numpy(); nv = cn.naive(a, 200, rng); vv = V(a, 200, rng)
    mids = (V.bins[:-1] + V.bins[1:]) / 2
    pd.DataFrame({"distance": mids, "observed": V.variogram(a)[0], "naive_mean": np.nanmean(V.variogram(nv), 0),
                  "variogram_mean": np.nanmean(V.variogram(vv), 0)}).to_csv(os.path.join(TAB, "concept_variogram.csv"), index=False)
    pd.DataFrame({"supertype": sts, "naive_example": nv[0], "variogram_example": vv[0]}).to_csv(os.path.join(TAB, "concept_surrogates.csv"), index=False)
    print("concept variogram written")


if __name__ == "__main__":
    which = sys.argv[1:] or ["section", "concept", "gene", "moran", "depth", "variogram"]
    for w in which:
        {"section": merfish_section, "concept": concept, "gene": gene_example, "moran": surrogate_moran,
         "depth": merfish_depth_profiles, "variogram": concept_variogram}[w]()
