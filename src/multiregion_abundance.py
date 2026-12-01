"""
multiregion_abundance.py — does the depletion seen in MTG hold in other regions?

Chromatin replication is not possible: MTG is the only SEA-AD region with
single-nucleus ATAC (PFC has aggregated coverage tracks only). But the 2026
multiregion release profiles ten regions by RNA under the same supertype
taxonomy, with MTG, DFC and MEC covered for all 84 donors and the remaining
regions for a 43-donor subset. That supports the weaker but still useful
question of whether the abundance changes that define vulnerability in MTG are
a property of those cell types or of that one region.

Pseudo-progression is a donor-level score and is absent from the multiregion
metadata, so it is carried over from the MTG release by Donor ID.

The same three denominators used in MTG are computed here, since the artefact
they expose — a cell type that looks retained only because its class is
contracting — is if anything more likely across regions with differing
composition.

Reading is chunked: the metadata file is 8.3 GB across 128 columns, of which
three are needed.

Output: results/tables/multiregion_abundance.csv and
        results/tables/multiregion_sst_replication.csv
"""
import os, sys
import numpy as np
import pandas as pd
import h5py

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import io_utils
from vuln_axis_fullnuclei import bh_fdr

ROOT = os.path.dirname(HERE)
D = os.path.join(ROOT, "data", "sc_raw", "SEAAD_MULTIREGION")
META = os.path.join(D, "SEAAD_HIP_MEC_LEC_ITG_MTG_FI_STG_DFC_AnG_V1C_RNAseq_all-nuclei_metadata.2026-06-22.csv")
ANNO = os.path.join(D, "SEAAD_HIP_MEC_LEC_ITG_MTG_FI_STG_DFC_AnG_V1C_RNAseq_all-nuclei_cell-annotation.2026-06-22.csv")
ATAC = os.path.join(ROOT, "data", "sc_raw", "SEAAD_MTG", "MTG_ATAC_final.h5ad")
TAB = os.path.join(ROOT, "results", "tables")
KEY = "exp_component_name"
MIN_NUCLEI = 20        # per donor x region, below which a proportion is too noisy
MIN_DONORS = 20        # per region, below which a correlation is not attempted


def donor_pseudoprog():
    """Donor -> pseudo-progression, from the MTG release."""
    with h5py.File(ATAC, "r") as f:
        g = f["obs"]["Donor ID"]
        cats = np.array([x.decode() if isinstance(x, bytes) else x
                         for x in g["categories"][:]])
        donors = cats[g["codes"][:]]
        pp = np.asarray(f["obs"]["Continuous Pseudo-progression Score"][:])
    s = pd.DataFrame({"donor": donors, "pp": pp}).groupby("donor").first()["pp"]
    return s[s.notna()]


def load_joined():
    print("reading annotation ...", flush=True)
    anno = pd.read_csv(ANNO, usecols=[KEY, "Class", "Subclass", "Supertype",
                                      "Used in analysis"])
    anno = anno[anno["Used in analysis"].astype(str).str.lower().isin(["true", "1"])]
    anno = anno.drop(columns=["Used in analysis"]).set_index(KEY)
    print(f"  {len(anno):,} nuclei passing QC", flush=True)

    print("streaming metadata (8.3 GB, 3 of 128 columns) ...", flush=True)
    parts, n = [], 0
    for ch in pd.read_csv(META, usecols=[KEY, "Donor ID", "Brain Region"],
                          chunksize=2_000_000, low_memory=False):
        ch = ch.set_index(KEY)
        parts.append(ch[ch.index.isin(anno.index)])
        n += len(ch)
        print(f"  {n:,} rows scanned", flush=True)
    meta = pd.concat(parts)
    del parts
    df = anno.join(meta, how="inner").reset_index(drop=True)
    df.columns = [c.replace("Donor ID", "donor").replace("Brain Region", "region")
                  for c in df.columns]
    print(f"  joined: {len(df):,} nuclei, {df.donor.nunique()} donors, "
          f"{df.region.nunique()} regions", flush=True)
    return df


def trends(df, pp):
    """Per region x supertype Spearman correlation of relative abundance against
    pseudo-progression, under three denominators."""
    from scipy.stats import spearmanr
    rows = []
    for region, g in df.groupby("region", observed=True):
        donors = sorted(set(g.donor) & set(pp.index))
        if len(donors) < MIN_DONORS:
            print(f"  [skip] {region}: {len(donors)} donors with a score"); continue
        x = pp.loc[donors].to_numpy(dtype=float)
        gg = g[g.donor.isin(donors)]
        tot_all = gg.groupby("donor", observed=True).size().reindex(donors, fill_value=0)
        neuro = gg[gg["Class"].astype(str).str.startswith("Neuronal")]
        tot_neu = neuro.groupby("donor", observed=True).size().reindex(donors, fill_value=0)

        for cls_name, sub in gg.groupby("Class", observed=True):
            if not str(cls_name).startswith("Neuronal"):
                continue
            tot_cls = sub.groupby("donor", observed=True).size().reindex(donors, fill_value=0)
            cnt = (sub.groupby(["donor", "Supertype"], observed=True).size()
                      .unstack(fill_value=0).reindex(donors, fill_value=0))
            for st in cnt.columns:
                c = cnt[st].to_numpy(dtype=float)
                if (tot_cls.to_numpy() < MIN_NUCLEI).mean() > 0.25 or c.sum() < 100:
                    continue
                r = {"region": region, "cell_class": str(cls_name), "supertype": st,
                     "n_donors": len(donors), "n_nuclei": int(c.sum())}
                for name, den in [("within_class", tot_cls), ("neuronal", tot_neu),
                                  ("all_cell", tot_all)]:
                    y = c / (den.to_numpy(dtype=float) + 1e-12)
                    rho, p = spearmanr(x, y)
                    r[f"rho_{name}"] = rho; r[f"p_{name}"] = p
                rows.append(r)
        print(f"  {region}: {len(donors)} donors", flush=True)

    out = pd.DataFrame(rows)
    for name in ["within_class", "neuronal", "all_cell"]:
        out[f"q_{name}"] = np.nan
        for region, idx in out.groupby("region").groups.items():
            out.loc[idx, f"q_{name}"] = bh_fdr(out.loc[idx, f"p_{name}"].fillna(1).to_numpy())
    return out


def main():
    pp = donor_pseudoprog()
    print(f"donors with a pseudo-progression score: {len(pp)}", flush=True)
    df = load_joined()
    out = trends(df, pp)
    io_utils.save_table(out, "multiregion_abundance")

    # replication of the MTG-depleted inhibitory supertypes, Sst in particular
    mtg = pd.read_csv(os.path.join(TAB, "vuln_axis_full_inh.csv"))
    dep = mtg[mtg.significant_FDR05 & (mtg.slope_within_class < 0)]
    sst = dep[dep.subclass == "Sst"].supertype.tolist()
    print(f"\nMTG-depleted Sst supertypes (ATAC): {len(sst)} -> {sst}")

    rep = out[out.supertype.isin(dep.supertype)].copy()
    rep["mtg_subclass"] = rep.supertype.map(dict(zip(dep.supertype, dep.subclass)))
    io_utils.save_table(rep, "multiregion_sst_replication")

    print("\n==== replication of MTG-depleted inhibitory supertypes ====")
    for region, g in rep.groupby("region"):
        same = (g.rho_within_class < 0).sum()
        sig = ((g.rho_within_class < 0) & (g.q_within_class < 0.05)).sum()
        gs = g[g.mtg_subclass == "Sst"]
        print(f"  {region:6s} n={len(g):2d} depleted-direction {same:2d} "
              f"({100*same/max(len(g),1):3.0f}%), significant {sig:2d}"
              f" | Sst: {(gs.rho_within_class < 0).sum()}/{len(gs)} same direction")


if __name__ == "__main__":
    main()
