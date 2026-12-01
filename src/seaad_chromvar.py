"""
seaad_chromvar.py — chromVAR motif activity for SEA-AD MTG excitatory nuclei,
then powered regulatory-separability re-test. Reuses the numpy chromVAR from
sc_chromvar (PWM scan + GC/accessibility-matched background z-scoring).

Data: data/sc_raw/SEAAD_MTG/MTG_ATAC_final.h5ad (516,389 nuclei x 218,882 peaks,
86 donors, snATAC peak x cell). RNA-only CELLxGENE h5ads lack ATAC, so this is
the right file. We subset to excitatory subclasses and keep multiome+ATAC nuclei.

Vulnerability: supertype proportion vs Continuous Pseudo-progression Score
(donor-level; cross-checked vs Braak/ADNC). Donor-grouped CV AUROC on motif
activity (independent) / TF-expr (from matched RNA) / joint.

NOTE: this ATAC h5ad has no RNA. For the TF-expr arm we map the SEA-AD RNA
(CELLxGENE) by donor+supertype pseudobulk; but the DECISIVE arm is motif
activity, which is fully self-contained here. If RNA matching is unavailable the
TF arm is skipped (reported), motif-activity arm still answers the locked question.
"""
import os, sys
import numpy as np
import pandas as pd
import scipy.sparse as sp
import h5py

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import plotstyle  # noqa
from plotstyle import npg_palette
import io_utils
import sc_chromvar as cv

H5 = os.path.join(os.path.dirname(HERE), "data", "sc_raw", "SEAAD_MTG", "MTG_ATAC_final.h5ad")
CACHE = os.path.join(os.path.dirname(HERE), "data", "sc", "SEAAD_MTG"); os.makedirs(CACHE, exist_ok=True)
EXC = ["L2/3 IT", "L4 IT", "L5 IT", "L6 IT", "L5/6 NP", "L6 CT", "L6b", "L6 IT Car3", "L5 ET"]
SEED = 0; GREEN = 0.70; N_PEAKS = 40000; MAX_CELLS = 30000


def _cat(f, col):
    g = f['obs'][col]
    if isinstance(g, h5py.Group) and 'categories' in g:
        c = np.array([x.decode() if isinstance(x, bytes) else x for x in g['categories'][:]])
        return c[g['codes'][:]]
    return np.asarray(g[:])


def load_excitatory():
    """Subset SEA-AD ATAC to excitatory nuclei; return (X csr cells x peaks,
    peaks, obs df). Subsamples to MAX_CELLS for tractable chromVAR."""
    f = h5py.File(H5, "r")
    subclass = _cat(f, "Subclass")
    is_exc = np.isin(subclass, EXC)
    idx = np.where(is_exc)[0]
    rng = np.random.default_rng(SEED)
    if len(idx) > MAX_CELLS:
        idx = np.sort(rng.choice(idx, MAX_CELLS, replace=False))
    obs = pd.DataFrame({
        "subclass": subclass[idx],
        "supertype": _cat(f, "Supertype")[idx],
        "donor": _cat(f, "Donor ID")[idx],
        "pseudoprog": np.asarray(f['obs']['Continuous Pseudo-progression Score'][:])[idx],
        "braak": _cat(f, "Braak")[idx],
        "cerad": _cat(f, "CERAD score")[idx],
    })
    peaks = np.array([x.decode() if isinstance(x, bytes) else x for x in f['var']['_index'][:]])
    # 34 GB nnz fits in RAM; sequential reads of data/indices are far faster than
    # h5py fancy-indexing scattered rows. Read full arrays, build CSR, slice rows.
    Xg = f['X']
    n_rows = f['var']['_index'].shape[0]
    print("  reading CSR arrays (sequential, ~34GB) ...", flush=True)
    data = Xg['data'][:]; indices = Xg['indices'][:]; indptr = Xg['indptr'][:]
    X_full = sp.csr_matrix((data, indices, indptr),
                           shape=(len(subclass), n_rows))
    del data, indices
    X = X_full[idx].tocsr()
    del X_full
    f.close()
    return X, peaks, obs


def main():
    X, peaks, obs = load_excitatory()
    print(f"SEA-AD excitatory: {X.shape[0]} nuclei x {X.shape[1]} peaks | "
          f"{obs['donor'].nunique()} donors | {obs['supertype'].nunique()} supertypes", flush=True)

    # restrict to most-variable peaks (cap chromVAR cost), binarize
    Xb = X.copy(); Xb.data[:] = 1.0
    pr = np.asarray(Xb.mean(0)).ravel(); pvar = pr * (1 - pr)
    topp = np.argsort(pvar)[-N_PEAKS:]
    Xb = Xb[:, topp].tocsr(); pk = peaks[topp]

    # chromVAR: reuse cached deviations if present (expensive; unchanged by label fix)
    devf = os.path.join(CACHE, "exc_motif_dev.npy")
    if os.path.exists(devf):
        dev = np.load(devf); names = pd.read_csv(os.path.join(CACHE, "exc_motif_names.csv"))
        assert dev.shape[0] == X.shape[0], "cached dev row mismatch (re-run from scratch)"
        print(f"  reusing cached motif deviations {dev.shape}", flush=True)
    else:
        cv.CACHE = CACHE
        tfs = set(l.strip() for l in open(os.path.join(os.path.dirname(HERE), "data", "ref", "human_tfs.txt")))
        import pyfaidx
        fa = pyfaidx.Fasta(cv.FASTA, sequence_always_upper=True)
        gc = np.array([_gc(p, fa) for p in pk], dtype="float32")
        M, names = cv.build_match_matrix(pk, expressed_tfs=sorted(tfs))
        print(f"peak x motif: {M.shape} ({M.sum(1).mean():.1f}/peak)", flush=True)
        acc = np.asarray(Xb.mean(0)).ravel()
        dev = cv.chromvar_deviations(Xb, M, gc, acc)
        np.save(devf, dev.astype("float32")); names.to_csv(os.path.join(CACHE, "exc_motif_names.csv"), index=False)

    # vulnerability label: supertype proportion vs pseudo-progression (donor-level)
    vdf = vulnerability(obs)
    io_utils.save_table(vdf, "seaad_supertype_vulnerability")
    lab = dict(zip(vdf["supertype"], vdf["label"]))
    y = obs["supertype"].map(lab)
    keep = y.notna().values
    yv = (y[keep] == "vulnerable").astype(int).values
    donors = obs["donor"].values[keep]

    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score
    from sklearn.model_selection import GroupKFold
    gkf = GroupKFold(n_splits=5)
    rows = []
    for fname, Xf in [("motif_activity", dev[keep])]:
        aucs = []
        for tr, te in gkf.split(Xf, yv, groups=donors):
            if len(np.unique(yv[tr])) < 2 or len(np.unique(yv[te])) < 2:
                continue
            clf = LogisticRegression(max_iter=500, C=0.5).fit(Xf[tr], yv[tr])
            aucs.append(roc_auc_score(yv[te], clf.predict_proba(Xf[te])[:, 1]))
        rows.append({"feature_set": fname, "modality": "ATAC (independent)",
                     "auroc_mean": round(np.mean(aucs), 4), "auroc_sd": round(np.std(aucs), 4),
                     "n_folds": len(aucs)})
        print(f"  {fname}: AUROC={np.mean(aucs):.3f} ± {np.std(aucs):.3f}", flush=True)
    res = pd.DataFrame(rows); io_utils.save_table(res, "seaad_vulnerability_auroc")

    # differential motif activity + cross-dataset consistency
    from scipy.stats import ttest_ind
    diff = []
    for j in range(dev.shape[1]):
        a = dev[keep][yv == 1, j]; b = dev[keep][yv == 0, j]
        t, p = ttest_ind(a, b, equal_var=False)
        diff.append((names["TF"].iloc[j], a.mean() - b.mean(), t, p))
    ddf = pd.DataFrame(diff, columns=["TF", "motifdev_diff_vuln_minus_resist", "t", "p"])
    ddf = ddf.reindex(ddf["t"].abs().sort_values(ascending=False).index)
    io_utils.save_table(ddf.head(50), "seaad_vulnerability_diff_motifs")
    print("\ntop differential motif-activity TFs (SEA-AD):")
    print(ddf.head(15)[["TF", "motifdev_diff_vuln_minus_resist", "t"]].to_string(index=False))
    for tf in ["RORB", "RORA", "MEF2C", "TBR1", "FEZF2", "BCL11A"]:
        r = ddf[ddf["TF"].str.upper() == tf]
        if len(r):
            rr = r.iloc[0]; print(f"   {tf}: Δ={rr['motifdev_diff_vuln_minus_resist']:+.3f} t={rr['t']:.1f} p={rr['p']:.1e}")

    _figure(vdf, res, ddf)
    ma = res.set_index("feature_set").loc["motif_activity", "auroc_mean"]
    print("\n==== LOCKED VERDICT (powered SEA-AD) ====")
    print(f"independent-modality motif-activity AUROC = {ma:.3f} (GSE214979 was 0.646; green >= {GREEN})")
    print(f"donors={obs['donor'].nunique()} (vs 15 in GSE214979)")
    print(f">>> DECISION: {'GREEN — regulatory premise solid (powered); design perturbation framework' if ma >= GREEN else 'CREDIBLE WEAK-CHROMATIN verdict (powered, still <0.70) — report; shift perturbation to transcriptional layer'} <<<")


def _gc(pk, fa):
    c, rng = pk.split(":"); a, b = rng.split("-")
    s = str(fa[c][int(a):int(b)]).upper()
    return (s.count("G") + s.count("C")) / (len(s) + 1e-8)


def vulnerability(obs):
    from scipy.stats import spearmanr
    counts = obs.groupby(["donor", "supertype"], observed=True).size().unstack(fill_value=0)
    propmat = counts.div(counts.sum(1), axis=0)
    pp = obs.groupby("donor")["pseudoprog"].first().reindex(propmat.index).values
    m = ~np.isnan(pp)                          # drop donors with missing pseudo-prog (2/86)
    propmat = propmat.loc[m]; pp = pp[m]
    rows = []
    for st in propmat.columns:
        rho, p = spearmanr(pp, propmat[st].values)
        slope = np.cov(pp, propmat[st].values)[0, 1] / (np.var(pp) + 1e-12)
        rows.append({"supertype": st, "n_donors": len(pp), "spearman_rho_pp": round(rho, 3),
                     "spearman_p": round(p, 4), "slope_vs_pp": slope, "mean_prop": round(propmat[st].mean(), 4)})
    df = pd.DataFrame(rows)
    df["label"] = np.where(df["slope_vs_pp"] < 0, "vulnerable", "resistant")
    return df.sort_values("slope_vs_pp")


def _figure(vdf, res, ddf):
    import matplotlib.pyplot as plt
    pal = npg_palette(4)
    fig, ax = plt.subplots(1, 3, figsize=(11, 3.0))
    c = [pal[0] if l == "vulnerable" else pal[2] for l in vdf["label"]]
    ax[0].barh(range(len(vdf)), vdf["slope_vs_pp"], color=c)
    ax[0].axvline(0, lw=0.6, color="k"); ax[0].set_yticks([]); ax[0].set_xlabel("prop. slope vs pseudo-prog")
    ax[0].set_ylabel("excitatory supertype"); ax[0].set_title("(1) vulnerability trend (86 donors)")
    ma = res.set_index("feature_set").loc["motif_activity"]
    ax[1].bar([0], [ma["auroc_mean"]], yerr=[ma["auroc_sd"]], color=pal[0], capsize=4, width=0.5)
    ax[1].axhline(0.5, ls="--", lw=0.8, color="grey"); ax[1].axhline(GREEN, ls=":", lw=0.9, color="k", label=f"green {GREEN}")
    ax[1].axhline(0.646, ls="-.", lw=0.8, color=pal[1], label="GSE214979 0.646")
    ax[1].set_xticks([0]); ax[1].set_xticklabels(["motif activity\n(ATAC indep.)"], fontsize=7)
    ax[1].set_ylim(0.4, 1.0); ax[1].set_ylabel("donor-CV AUROC"); ax[1].set_title("(2) powered separability"); ax[1].legend(fontsize=5)
    top = ddf.head(12).iloc[::-1]
    ax[2].barh(top["TF"], top["motifdev_diff_vuln_minus_resist"],
               color=[pal[0] if v > 0 else pal[2] for v in top["motifdev_diff_vuln_minus_resist"]])
    ax[2].axvline(0, lw=0.6, color="k"); ax[2].set_xlabel("Δ motif activity (vuln−resist)"); ax[2].set_title("(3) differential motif TFs")
    fig.suptitle("SEA-AD MTG powered regulatory-separability re-test", fontsize=9)
    fig.tight_layout(rect=[0, 0, 1, 0.93]); io_utils.save_fig(fig, "seaad_vulnerability_chromvar", upload=True); plt.close(fig)


if __name__ == "__main__":
    main()
