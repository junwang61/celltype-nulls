"""
identity_null.py — identity-matched permutation tests.

Setting: a statistic T (e.g. chromatin classifier AUROC) has been computed for
the observed partition of cell types and for many alternative partitions, and a
covariate C (identity coherence, e.g. snRNA classifier AUROC on the logit
scale, or LDA separation in a transcriptomic latent) has been computed for the
same partitions. The question is whether the observed T is larger than
partitions of equal identity coherence achieve.

Three conditional P values, each ranking the observed partition among its K
nearest neighbours in C:

  knn            raw T among neighbours. Biased when the observed partition
                 sits at the edge of the C distribution and T rises with C:
                 neighbours are then mostly less coherent.
  local_linear   residual of T from an OLS line T ~ C fitted to the
                 neighbours (observed excluded), so the local trend is removed.
  local_ls       as local_linear, with residuals also divided by a local
                 spread (OLS of log|residual| on C), for statistics whose spread
                 changes with C (e.g. transfer AUROC, which moves away from 0.5
                 in either direction as coherence rises).

P = (1 + #{neighbours with standardised residual >= observed}) / (n + 1), with
n = min(K, number of other partitions).
"""
import numpy as np


def _neighbours(cov, i, k):
    nn = np.argsort(np.abs(cov - cov[i]), kind="stable")
    nn = nn[nn != i][:k]
    return nn


def p_knn(stat, cov, i, k=100):
    nn = _neighbours(cov, i, k)
    return float((1 + np.sum(stat[nn] >= stat[i] - 1e-12)) / (len(nn) + 1))


def _local_resid(stat, cov, i, nn, scale):
    A = np.column_stack([np.ones(len(nn)), cov[nn]])
    beta = np.linalg.lstsq(A, stat[nn], rcond=None)[0]
    e_nn = stat[nn] - A @ beta
    e_i = stat[i] - (beta[0] + beta[1] * cov[i])
    if scale:
        g = np.linalg.lstsq(A, np.log(np.abs(e_nn) + 1e-9), rcond=None)[0]
        e_nn = e_nn / np.exp(A @ g)
        e_i = e_i / np.exp(g[0] + g[1] * cov[i])
    return e_nn, e_i


def p_local(stat, cov, i, k=100, scale=False):
    nn = _neighbours(cov, i, k)
    e_nn, e_i = _local_resid(stat, cov, i, nn, scale)
    return float((1 + np.sum(e_nn >= e_i - 1e-12)) / (len(nn) + 1))


def all_p(stat, cov, i, k=100):
    return {"knn": p_knn(stat, cov, i, k), "local_linear": p_local(stat, cov, i, k),
            "local_ls": p_local(stat, cov, i, k, scale=True)}
