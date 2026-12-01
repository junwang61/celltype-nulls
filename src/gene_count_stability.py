"""
gene_count_stability.py — Monte Carlo stability of the transcriptome-wide counts
under variogram surrogates.

The number of genes (and categories) passing FDR < 0.05 depends on the draw of
surrogates when many P values sit near the Benjamini-Hochberg threshold. The
real-vulnerability analysis of gene_vulnerability_correlates.py is repeated with
five independent seeds (10,000 surrogates each) and the range reported.

Output: results/tables/gene_count_stability.csv
"""
import os, sys
import numpy as np
import pandas as pd
from scipy import stats

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import celltype_nulls as cn
from gene_vulnerability_correlates import gene_sets, rank_center, REELIN_SETS, MIN_DET

ROOT = os.path.dirname(HERE); TAB = os.path.join(ROOT, "results", "tables")
N_SUR, CHUNK, SEEDS = 10000, 1000, (11, 12, 13, 14, 15)


def main():
    pb = pd.read_parquet(os.path.join(TAB, "supertype_pseudobulk_mtg.parquet"))
    det = pd.read_parquet(os.path.join(TAB, "supertype_detect_frac_mtg.parquet"))
    cent = pd.read_csv(os.path.join(TAB, "supertype_scvi_centroids_mtg.csv"), index_col=0)
    meta = pd.read_csv(os.path.join(TAB, "supertype_meta_mtg.csv")).set_index("supertype")
    sets = gene_sets(); rows = []
    for tag, cls in (("exc", "Neuronal: Glutamatergic"), ("inh", "Neuronal: GABAergic")):
        axis = pd.read_csv(os.path.join(TAB, f"vuln_axis_full_{tag}.csv")).set_index("supertype")
        sts = [s for s in cent.index if meta.loc[s, "class"] == cls and s in axis.index]
        x = axis.loc[sts, "rho_within_class"].to_numpy()
        genes = det.columns[(det.loc[sts] >= MIN_DET).any(axis=0).to_numpy()]
        RY = rank_center(pb.loc[sts, genes].to_numpy(dtype=float), 0)
        r = rank_center(x[:, None], 0)[:, 0] @ RY
        gi = {g: i for i, g in enumerate(genes)}
        cats = {k: [gi[g] for g in v if g in gi] for k, v in sets.items()}
        cats = {k: v for k, v in cats.items() if 10 <= len(v) <= 200 or k.split(": ", 1)[1] in REELIN_SETS}
        Mm = np.zeros((len(genes), len(cats)))
        for j, v in enumerate(cats.values()):
            Mm[v, j] = 1.0 / len(v)
        score = r @ Mm - r.mean()
        gen = cn.Variogram(cn.distances(cent.loc[sts].to_numpy()))
        for seed in SEEDS:
            rng = np.random.default_rng(seed); cg = np.zeros(len(r)); cc = np.zeros(len(score))
            for _ in range(N_SUR // CHUNK):
                Rn = rank_center(gen(x, CHUNK, rng).T, 0).T @ RY
                cg += (np.abs(Rn) >= np.abs(r)[None, :] - 1e-12).sum(0)
                Cn = Rn @ Mm - Rn.mean(1, keepdims=True)
                cc += (np.abs(Cn) >= np.abs(score)[None, :] - 1e-12).sum(0)
            rows.append({"class": tag, "seed": seed,
                         "genes_q05": int((stats.false_discovery_control((1 + cg) / (1 + N_SUR)) < 0.05).sum()),
                         "categories_q05": int((stats.false_discovery_control((1 + cc) / (1 + N_SUR)) < 0.05).sum())})
            print("   ", rows[-1], flush=True)
    pd.DataFrame(rows).to_csv(os.path.join(TAB, "gene_count_stability.csv"), index=False)
    print("EXIT 0")


if __name__ == "__main__":
    main()
