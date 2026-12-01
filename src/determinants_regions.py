"""
determinants_regions.py — do the cell-type correlates of vulnerability found in
the middle temporal gyrus hold for the vulnerability maps of the other regions?

x: each region's supertype vulnerability (Spearman rho of within-class
abundance with pseudo-progression, SEA-AD multiregion snRNA). y: the MERFISH
cell-type properties of vulnerability_determinants.py (section-normalised soma
volume, laminar depth, transcriptional complexity), which are properties of the
supertype measured once, in MTG. Each region is tested with N_SUR surrogates of
its own vulnerability map (variogram and MSR nulls over the MTG supertype
geometry, restricted to the supertypes measured in that region), and with
naive permutation for comparison.

Output: results/tables/determinants_regions.csv
"""
import os, sys
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import celltype_nulls as cn

ROOT = os.path.dirname(HERE); TAB = os.path.join(ROOT, "results", "tables")
N_SUR, SEED = 10000, 0
MIN_N = 15        # regions with fewer supertypes of the class are not counted as replications
MIN_SHOWN = 10    # ... but are computed and reported (included = False) for completeness


def main():
    cent = pd.read_csv(os.path.join(TAB, "supertype_scvi_centroids_mtg.csv"), index_col=0)
    meta = pd.read_csv(os.path.join(TAB, "supertype_meta_mtg.csv")).set_index("supertype")
    mer = pd.read_csv(os.path.join(TAB, "merfish_supertype_summary.csv")).set_index("supertype")
    det = pd.read_parquet(os.path.join(TAB, "supertype_detect_frac_mtg.parquet"))
    mr = pd.read_csv(os.path.join(TAB, "multiregion_abundance.csv"))
    rows = []
    for tag, cls in (("exc", "Neuronal: Glutamatergic"), ("inh", "Neuronal: GABAergic")):
        for reg, g in mr[mr.cell_class == cls].groupby("region"):
            v = g.set_index("supertype").rho_within_class
            sts = [s for s in cent.index if meta.loc[s, "class"] == cls and s in v.index and s in mer.index and np.isfinite(v[s])]
            if len(sts) < MIN_SHOWN:
                continue
            x = v[sts].to_numpy(); groups = meta.loc[sts, "subclass"].to_numpy()
            D = cn.distances(cent.loc[sts].to_numpy()); W = cn.knn_graph(D, 5)
            gens = {"msr": cn.MSR(W), "variogram": cn.Variogram(D)}
            for name, y in (("volume_section_z", mer.loc[sts, "volume_z_median"].to_numpy()),
                            ("depth", mer.loc[sts, "depth_median"].to_numpy()),
                            ("detection", det.loc[sts].mean(1).to_numpy())):
                res = cn.corr_test(x, y, groups, gens, n=N_SUR, rng=np.random.default_rng(SEED),
                                   methods=("naive", "msr", "variogram"))
                res.update({"class": tag, "region": reg, "map": name, "n": len(sts), "morans_I_x": cn.morans_i(x, W),
                            "included": len(sts) >= MIN_N})
                rows.append(res)
        print(f"[{tag}] done", flush=True)
    out = pd.DataFrame(rows)
    out.to_csv(os.path.join(TAB, "determinants_regions.csv"), index=False)
    print(out.round(3).to_string(index=False))
    print("EXIT 0")


if __name__ == "__main__":
    main()
