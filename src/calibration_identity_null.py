"""
calibration_identity_null.py — type I error and power of the label-permutation
test and the identity-matched test, on real data.

Every partition of the supertypes of Sst, Vip and Pvalb has already been scored
with the motif classifier and with the snRNA classifier
(identity_structure_partitions.csv.gz). Synthetic "vulnerability" partitions
are drawn from those partitions:

  null      P(partition) ~ exp(lambda * z(logit RNA AUROC)): labels follow
            transcriptomic identity only, so chromatin carries no information
            beyond identity by construction. lambda = 0 is a random partition;
            larger lambda gives partitions as coherent as real vulnerability.
  signal    P(partition) ~ exp(lambda * z(motif residual)): labels follow the
            part of chromatin separability not predicted by identity (residual
            of motif AUROC from an isotonic fit on RNA AUROC).
  signal at high coherence
            P(partition) ~ exp(lambda * z(motif residual) + 2 * z(logit RNA AUROC)):
            chromatin signal among partitions as coherent as real vulnerability,
            where the matched tests are least powered.

For each draw, the permutation P (rank of its motif AUROC among all partitions)
and the three identity-matched P values of identity_null.py (K_NN partitions
nearest in logit RNA AUROC) are computed; the rejection rate at alpha = 0.05 is reported. The
coherence of the real vulnerable partition (its RNA AUROC percentile) is
reported alongside, to place the real data on the lambda axis, and every
scenario reports the mean motif excess (motif AUROC minus the isotonic
expectation from RNA AUROC) of its draws, to express power as an effect size.

Output: results/tables/calibration_identity_null.csv
"""
import os, sys
import numpy as np
import pandas as pd
from sklearn.isotonic import IsotonicRegression

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
TAB = os.path.join(os.path.dirname(HERE), "results", "tables")
import identity_null
METHODS = ["knn", "local_linear", "local_ls"]
EDGE_LAMBDA = 2.0        # identity weight that puts draws at the coherence of real vulnerability
LAMBDAS = [0, 1, 2, 3, 4, 6]
N_DRAW, K_NN, ALPHA, SEED = 2000, 100, 0.05, 0


def main():
    p = pd.read_csv(os.path.join(TAB, "identity_structure_partitions.csv.gz"))
    rows = []
    for test in ["within Sst", "within Vip", "within Pvalb"]:
        d = p[p.test == test].reset_index(drop=True)
        m = d.auroc_motif.to_numpy(); r = np.clip(d.auroc_rna.to_numpy(), 1e-6, 1 - 1e-6)
        lr = np.log(r / (1 - r)); zr = (lr - lr.mean()) / lr.std()
        res = m - IsotonicRegression(increasing=True).fit(r, m).predict(r); zs = (res - res.mean()) / res.std()
        perm_p = np.array([np.mean(m >= v - 1e-12) for v in m])
        P = {meth: np.empty(len(m)) for meth in METHODS}
        for i in range(len(m)):
            for meth, v in identity_null.all_p(m, lr, i, K_NN).items():
                P[meth][i] = v
        i_obs = int(np.flatnonzero(d.observed)[0])
        scenarios = (("null (identity only)", lambda lam: lam * zr),
                     ("signal (chromatin beyond identity)", lambda lam: lam * zs),
                     ("signal at high coherence", lambda lam: lam * zs + EDGE_LAMBDA * zr))
        for scen, logw in scenarios:
            for lam in LAMBDAS:
                lw = logw(lam); w = np.exp(lw - lw.max()); w /= w.sum()
                draw = np.random.default_rng(SEED).choice(len(m), N_DRAW, p=w)
                rows.append({"test": test, "scenario": scen, "lambda": lam, "n_partitions": len(m),
                             "mean_rna_auroc_percentile": float(np.mean([np.mean(r <= r[k]) for k in draw[:300]])),
                             "mean_motif_excess_auroc": float(res[draw].mean()),
                             "reject_permutation": float(np.mean(perm_p[draw] <= ALPHA)),
                             **{f"reject_{meth}": float(np.mean(P[meth][draw] <= ALPHA)) for meth in METHODS}})
                print("   ", {k: (round(v, 3) if isinstance(v, float) else v) for k, v in rows[-1].items()}, flush=True)
        rows.append({"test": test, "scenario": "observed vulnerability partition", "lambda": np.nan, "n_partitions": len(m),
                     "mean_rna_auroc_percentile": float(np.mean(r <= r[i_obs])),
                     "mean_motif_excess_auroc": float(res[i_obs]),
                     "P_permutation_observed": float(perm_p[i_obs]),
                     **{f"P_{meth}_observed": float(P[meth][i_obs]) for meth in METHODS}})
    pd.DataFrame(rows).to_csv(os.path.join(TAB, "calibration_identity_null.csv"), index=False)
    print("EXIT 0")


if __name__ == "__main__":
    main()
