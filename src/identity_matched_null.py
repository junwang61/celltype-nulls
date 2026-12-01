"""
identity_matched_null.py — a null made of partitions as transcriptomically
coherent as the observed one.

identity_structure_test.py showed that the observed vulnerable/resistant
partition of each class is more coherent in snRNA identity space than every one
of 200 random partitions, so a random-partition null cannot calibrate it. Here
partitions are sampled from the set that is at least nearly as coherent:

  coherence  LDA separation d of the two groups in the snRNA latent (X_scVI),
             computed from per-supertype counts, means and second moments of
             the same snRNA nuclei identity_structure_test.py used; validated
             against the cross-validated RNA AUROC of the stored partitions.
  sampler    a random walk over partitions (swap one vulnerable and one
             resistant supertype, label counts fixed) restricted to
             d >= d_observed - DELTA and to partitions sharing at most
             MAX_SHARE of the observed vulnerable set, thinned to N_SAMPLE
             distinct partitions.

Each sampled partition is scored with the original motif classifier and with
the RNA classifier (pooled out-of-fold AUROC, donor-grouped 5-fold CV), and the
observed motif AUROC is ranked among partitions with RNA AUROC at least the
observed one's (and, as a check, within the full matched set).

Outputs: results/tables/identity_matched_null_partitions.csv
         results/tables/identity_matched_null.csv
         results/tables/identity_coherence_partitions.csv  (d of the observed and the
                                                            200 random partitions)
"""
import os, sys
os.environ.setdefault("OMP_NUM_THREADS", "1"); os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import numpy as np
import pandas as pd
import h5py
from joblib import Parallel, delayed
from scipy import stats

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from vuln_auroc_traceable import labels_from_axis, ARMS
from identity_structure_test import cat_col, rows_of, rna_sample, pooled_auroc, RNA, TAB, SEED

N_SAMPLE = int(os.environ.get("N_SAMPLE", "192"))
DELTA = float(os.environ.get("DELTA", "0.10"))       # in units of d
MAX_SHARE = float(os.environ.get("MAX_SHARE", "0.70"))
N_JOBS = int(os.environ.get("N_JOBS", "96"))
MODE = sys.argv[1] if len(sys.argv) > 1 else "run"


def load_rna_obs():
    with h5py.File(RNA, "r") as f:
        o = pd.DataFrame({"cls": cat_col(f, "Class"), "supertype": cat_col(f, "Supertype"),
                          "donor": cat_col(f, "Donor ID"), "method": cat_col(f, "method")})
    o.loc[o.method == "10xMulti", ["cls", "supertype"]] = None
    return o


class Coherence:
    """LDA separation of a supertype partition from per-supertype moments."""
    def __init__(self, Z, st_of_row, sts):
        self.sts = list(sts); D = Z.shape[1]
        self.n = np.array([(st_of_row == s).sum() for s in sts], float)
        self.s1 = np.array([Z[st_of_row == s].sum(0) for s in sts])
        self.s2 = np.array([Z[st_of_row == s].T @ Z[st_of_row == s] for s in sts])
        self.N = self.n.sum(); self.D = D

    def d(self, lab):                       # lab: bool over self.sts
        out = []
        for g in (lab, ~lab):
            n = self.n[g].sum(); s1 = self.s1[g].sum(0); s2 = self.s2[g].sum(0)
            mu = s1 / n; out.append((n, mu, s2 - n * np.outer(mu, mu)))
        Sw = (out[0][2] + out[1][2]) / (self.N - 2)
        delta = out[0][1] - out[1][1]
        return float(np.sqrt(delta @ np.linalg.solve(Sw, delta)))


def sample(coh, obs_lab, n_sample, rng, steps_per=200):
    k = obs_lab.sum(); d_obs = coh.d(obs_lab); thr = d_obs - DELTA
    obs_set = set(np.flatnonzero(obs_lab)); cur = obs_lab.copy(); d_cur = d_obs
    seen, out, tries = {tuple(np.flatnonzero(obs_lab))}, [], 0
    while len(out) < n_sample and tries < n_sample * 2000:
        for _ in range(steps_per):
            tries += 1
            i = rng.choice(np.flatnonzero(cur)); j = rng.choice(np.flatnonzero(~cur))
            nxt = cur.copy(); nxt[i] = False; nxt[j] = True
            dn = coh.d(nxt)
            if dn >= thr:
                cur, d_cur = nxt, dn
        key = tuple(np.flatnonzero(cur))
        share = len(obs_set & set(key)) / k
        if key not in seen and share <= MAX_SHARE:
            seen.add(key); out.append((cur.copy(), d_cur, share))
    return d_obs, out


def setup(tag, cfg, rna_obs):
    dev = np.load(cfg["dev"]); obs = pd.read_csv(cfg["obs"]); axis = pd.read_csv(cfg["axis"])
    lab = labels_from_axis(axis, "sign_all")
    rng = np.random.default_rng(SEED)            # same draw as identity_structure_test.py
    cls_name = "Neuronal: Glutamatergic" if tag == "excitatory" else "Neuronal: GABAergic"
    rmask = lambda o: (o.cls == cls_name).to_numpy() & o.supertype.isin(set(lab)).to_numpy()
    ridx = rna_sample(rna_obs, None, rmask, set(obs.donor), len(obs), rng)
    with h5py.File(RNA, "r") as f:
        ZR = rows_of(f["obsm"]["X_scVI"], ridx)
    ro = rna_obs.iloc[ridx].reset_index(drop=True)
    keep = obs.supertype.map(lab).notna().to_numpy()
    o2 = obs[keep].reset_index(drop=True); X = dev[keep]
    st = np.unique(o2.supertype.to_numpy())
    rk = ro.supertype.isin(set(st)).to_numpy(); ro2 = ro[rk].reset_index(drop=True); ZR2 = ZR[rk]
    obs_lab = np.array([lab[s] == "vulnerable" for s in st])
    return dict(X=X, o2=o2, ZR2=ZR2, ro2=ro2, st=st, obs_lab=obs_lab, ridx=ridx[rk])


def score(S, labv):
    mp = dict(zip(S["st"], labv.astype(int)))
    ya = S["o2"].supertype.map(mp).to_numpy(); yr = S["ro2"].supertype.map(mp).to_numpy()
    return (pooled_auroc(S["X"], ya, S["o2"].donor.to_numpy()),
            pooled_auroc(S["ZR2"], yr, S["ro2"].donor.to_numpy()))


def validate(S, coh, tag):
    p = pd.read_csv(os.path.join(TAB, "identity_structure_partitions.csv.gz"))
    p = p[(p["class"] == tag) & (p.test == "cross-subclass")].reset_index(drop=True)
    labels = S["obs_lab"].astype(int); prng = np.random.default_rng(SEED)
    maps = [labels] + [prng.permutation(labels) for _ in range(len(p) - 1)]
    d = np.array([coh.d(m.astype(bool)) for m in maps])
    r = stats.spearmanr(d, p.auroc_rna)[0]
    out = os.path.join(TAB, "identity_coherence_partitions.csv")
    old = pd.read_csv(out) if os.path.exists(out) else pd.DataFrame()
    old = old[old["class"] != tag] if len(old) else old
    pd.concat([old, pd.DataFrame({"class": tag, "partition": range(len(d)), "observed": np.arange(len(d)) == 0,
                                  "coherence_d": d, "auroc_rna": p.auroc_rna.to_numpy(),
                                  "auroc_motif": p.auroc_motif.to_numpy()})]).to_csv(out, index=False)
    print(f"  [{tag}] coherence d vs CV RNA AUROC over {len(p)} stored partitions: rho = {r:.3f}; "
          f"d observed {d[0]:.3f}, random {d[1:].mean():.3f} +/- {d[1:].std():.3f}", flush=True)
    return r, d


def main():
    rna_obs = load_rna_obs(); rows, summ = [], []
    for tag, cfg in ARMS.items():
        S = setup(tag, cfg, rna_obs)
        coh = Coherence(S["ZR2"], S["ro2"].supertype.to_numpy(), S["st"])
        r_val, d_rand = validate(S, coh, tag)
        if MODE == "validate":
            continue
        rng = np.random.default_rng(SEED + 1)
        d_obs, samp = sample(coh, S["obs_lab"], N_SAMPLE, rng)
        print(f"  [{tag}] sampled {len(samp)} partitions, d >= {d_obs - DELTA:.3f}, share <= {MAX_SHARE}; "
              f"share mean {np.mean([s for _, _, s in samp]):.2f}", flush=True)
        labs = [S["obs_lab"]] + [l for l, _, _ in samp]
        res = np.array(Parallel(n_jobs=N_JOBS)(delayed(score)(S, l) for l in labs))
        m, r = res[:, 0], res[:, 1]
        for i, l in enumerate(labs):
            rows.append({"class": tag, "partition": i, "observed": i == 0,
                         "vulnerable_set": ";".join(S["st"][l]), "coherence_d": coh.d(l),
                         "share_with_observed": 1.0 if i == 0 else samp[i - 1][2],
                         "auroc_motif": m[i], "auroc_rna": r[i]})
        ge = r[1:] >= r[0] - 1e-12
        rec = {"class": tag, "rho_d_vs_rna_auroc_validation": r_val,
               "d_observed": d_obs, "d_random_mean": float(d_rand[1:].mean()),
               "n_matched": len(samp), "share_mean": float(np.mean([s for _, _, s in samp])),
               "motif_obs": m[0], "rna_obs": r[0],
               "matched_rna_mean": float(r[1:].mean()), "matched_motif_mean": float(m[1:].mean()),
               "P_motif_among_matched": float((np.sum(m[1:] >= m[0] - 1e-12) + 1) / (len(m[1:]) + 1)),
               "n_matched_rna_ge_obs": int(ge.sum()),
               "P_motif_among_rna_ge_obs": float((np.sum(m[1:][ge] >= m[0] - 1e-12) + 1) / (ge.sum() + 1)),
               "rho_motif_rna_matched": stats.spearmanr(m[1:], r[1:])[0]}
        summ.append(rec)
        print("   ", {k: (round(v, 4) if isinstance(v, float) else v) for k, v in rec.items()}, flush=True)
        pd.DataFrame(rows).to_csv(os.path.join(TAB, "identity_matched_null_partitions.csv"), index=False)
        pd.DataFrame(summ).to_csv(os.path.join(TAB, "identity_matched_null.csv"), index=False)
    print("EXIT 0", flush=True)


if __name__ == "__main__":
    main()
