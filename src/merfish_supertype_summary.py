"""
merfish_supertype_summary.py — per-supertype laminar depth, soma volume (raw, and
z-scored within section to remove segmentation differences between sections)
and in situ abundance trend from the SEA-AD MTG MERFISH atlas (27 donors, 69 sections).

Laminar depth: median 'Normalized depth from pia' (0 = pia, 1 = white-matter
boundary) of the supertype's cells with a depth assignment. Volume: median
'Cell volume'. In situ vulnerability: per donor, each supertype's share of its
class among MERFISH cells, Spearman-correlated with pseudo-progression across
donors. MERFISH counts cells in tissue sections without nuclear sorting, so
this trend is independent of the NeuN enrichment of the single-nucleus data.

Primary analysis uses cells with supertype confidence >= CONF; all cells are a
sensitivity analysis.

Output: results/tables/merfish_supertype_summary.csv
"""
import os, sys
import numpy as np
import pandas as pd
import h5py
from scipy import stats

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TAB = os.path.join(ROOT, "results", "tables")
H5 = os.path.join(ROOT, "data", "sc_raw", "SEAAD_MTG_MERFISH", "SEAAD_MTG_MERFISH.2024-12-11.h5ad")
CONF = 0.5
CLS = {"Neuronal: Glutamatergic": "excitatory", "Neuronal: GABAergic": "inhibitory"}


def col(o, k):
    g = o[k]
    if isinstance(g, h5py.Group):
        c = np.array([x.decode() if isinstance(x, bytes) else x for x in g["categories"][:]], dtype=object)
        return c[g["codes"][:]]
    return g[:]


def trend(d):
    rows = []
    for cls, g in d.groupby("cls"):
        tab = pd.crosstab(g.donor, g.supertype)
        prop = tab.div(tab.sum(1), axis=0)
        cps = g.groupby("donor").cps.first().reindex(prop.index)
        for st in prop.columns:
            r, p = stats.spearmanr(prop[st], cps)
            rows.append({"supertype": st, "rho_insitu": r, "p_insitu": p, "n_cells_insitu": int(tab[st].sum())})
    return pd.DataFrame(rows)


def main():
    with h5py.File(H5, "r") as f:
        o = f["obs"]
        d = pd.DataFrame({"cls": col(o, "Class"), "subclass": col(o, "Subclass"), "supertype": col(o, "Supertype"),
                          "donor": col(o, "Donor ID"), "depth": col(o, "Normalized depth from pia"),
                          "volume": col(o, "Cell volume"), "conf": col(o, "Supertype confidence"),
                          "cps": col(o, "Continuous Pseudo-progression Score"), "section": col(o, "Section")})
    d = d[d.cls.isin(CLS)].copy(); d["cls"] = d.cls.map(CLS)
    # section-normalised volume: z-score of log volume among the neurons of each section,
    # so that differences in segmentation between sections cancel
    lv = np.log(d.volume.where(d.volume > 0))
    d["volume_z"] = (lv - lv.groupby(d.section).transform("mean")) / lv.groupby(d.section).transform("std")
    hi = d[d.conf >= CONF]
    geo = hi.groupby("supertype").agg(cls=("cls", "first"), subclass=("subclass", "first"),
                                      depth_median=("depth", "median"), depth_iqr=("depth", lambda v: v.quantile(.75) - v.quantile(.25)),
                                      volume_median=("volume", "median"), volume_z_median=("volume_z", "median"),
                                      n_depth=("depth", lambda v: int(v.notna().sum())),
                                      n_cells=("depth", "size"))
    t1 = trend(hi).set_index("supertype")
    t2 = trend(d).set_index("supertype").add_suffix("_allcells")
    out = geo.join(t1).join(t2[["rho_insitu_allcells", "p_insitu_allcells"]])
    out["q_insitu"] = np.nan
    for cls in CLS.values():
        m = out.cls == cls
        out.loc[m, "q_insitu"] = stats.false_discovery_control(out.loc[m, "p_insitu"].fillna(1).to_numpy())
    out.reset_index().to_csv(os.path.join(TAB, "merfish_supertype_summary.csv"), index=False)
    print(out.describe().round(3).to_string())
    print("donors", d.donor.nunique(), "| cells", len(d), "| conf>=0.5", len(hi))
    print("EXIT 0")


if __name__ == "__main__":
    main()
