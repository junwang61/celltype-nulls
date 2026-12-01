"""
celltype_nulls.py — null models for correspondence between cell-type-level maps.

A "cell-type map" is one value per cell type (e.g. a supertype's vulnerability,
its mean expression of a gene, its laminar depth). Cell types are not
exchangeable: transcriptomically similar types tend to have similar values
(autocorrelation on the cell-type graph). Testing the correlation between two
such maps against shuffled values is then anti-conservative, exactly as for
spatially autocorrelated brain maps.

Null generators, all returning an (n_surrogates x n_types) array of surrogates
of a map x:

  naive        random permutation of x
  stratified   permutation of x within groups (e.g. subclasses)
  msr          Moran spectral randomisation (Wagner & Dray 2015): x is expanded
               in the eigenvectors of the doubly-centred, symmetrised kNN weight
               matrix and the coefficients' signs are randomised, preserving
               the Moran spectrum (hence Moran's I) and the norm of x
  variogram    variogram-matched surrogates (the algorithm of Burt et al. 2020,
               BrainSMASH) over the matrix of distances between cell types:
               permuted x is smoothed with a k-nearest-neighbour exponential
               kernel, and the smoothed map is rescaled to match the empirical
               variogram of x; the bandwidth with the best match is kept, and
               values are rank-matched to x

plus a regression-based alternative used in practice, 'fixed_effect': x and y are
residualised on group indicators before naive permutation.

`corr_test(x, y, ...)` returns the Spearman correlation and its P under each
null. Everything is NumPy; n (cell types) is small, so all operations are dense.
"""
import numpy as np
from scipy import stats

# ---------------------------------------------------------------- graph helpers
def distances(C):
    return np.linalg.norm(C[:, None, :] - C[None, :, :], axis=2)


def knn_graph(D, k=5):
    n = len(D); W = np.zeros((n, n))
    Dn = D.copy(); np.fill_diagonal(Dn, np.inf)
    for i in range(n):
        W[i, np.argsort(Dn[i])[:k]] = 1.0
    return ((W + W.T) > 0).astype(float)


def morans_i(x, W):
    z = x - x.mean(); Wr = W / W.sum(1, keepdims=True)
    return float(len(x) * (z @ Wr @ z) / (Wr.sum() * (z @ z)))


# ---------------------------------------------------------------- generators
def naive(x, n, rng):
    return np.array([rng.permutation(x) for _ in range(n)])


def stratified(x, groups, n, rng):
    idx = [np.flatnonzero(groups == g) for g in np.unique(groups)]
    out = np.empty((n, len(x)))
    for s in range(n):
        y = x.copy()
        for ix in idx:
            y[ix] = x[rng.permutation(ix)]
        out[s] = y
    return out


class MSR:
    """Moran spectral randomisation (Wagner & Dray 2015).

    W : (n, n) symmetric binary adjacency (e.g. knn_graph(D, 5)). The map is
        expanded in the eigenvectors of the doubly centred W and the signs of its
        coefficients are randomised, which preserves its Moran spectrum.
    Calling the object as msr(x, n, rng) returns an (n, len(x)) array of surrogates.
    """
    def __init__(self, W):
        n = len(W); H = np.eye(n) - 1.0 / n
        vals, vecs = np.linalg.eigh(H @ W @ H)
        keep = np.abs(vals) > 1e-10
        self.V = vecs[:, keep]

    def __call__(self, x, n, rng):
        mu = x.mean(); a = self.V.T @ (x - mu)
        signs = rng.choice([-1.0, 1.0], size=(n, len(a)))
        return mu + (signs * a) @ self.V.T


class Variogram:
    """Variogram-matched surrogates (Burt et al. 2020) over a distance matrix D.

    Each surrogate is a random permutation of the map, smoothed with a
    k-nearest-neighbour exponential kernel, rescaled (with added noise) so that its
    binned variogram matches that of the map by least squares; the best-matching k
    is kept and the values are rank-matched to the original map.

    D      : (n, n) distances between cell types (e.g. between latent centroids).
    ns     : neighbourhood sizes k tried for the smoothing kernel (default 5-40;
             values >= n are dropped). Smaller k preserves finer-scale structure.
    nbins  : number of distance bins of the variogram (default 12).
    pv     : percentile of pairwise distances up to which the variogram is matched
             (default 60); longer distances are not used for matching.
    deltas : accepted for compatibility with other implementations; not used.
    The defaults are those used in the manuscript. Calling the object as
    vg(x, n, rng) returns an (n, len(x)) array of surrogates.
    """
    def __init__(self, D, ns=(5, 10, 15, 20, 30, 40), nbins=12, pv=60, deltas=None):
        self.D = D; n = len(D)
        self.ks = [k for k in ns if k < n]
        iu = np.triu_indices(n, 1); self.iu = iu
        cut = np.percentile(D[iu], pv)
        self.bins = np.linspace(D[iu].min(), cut, nbins + 1)
        self.order = np.argsort(D, axis=1)
        self.kernels = {}
        for k in self.ks:
            K = np.zeros((n, n))
            for i in range(n):
                nb = self.order[i, :k]; d = D[i, nb]
                w = np.exp(-d / (d.max() + 1e-12)); K[i, nb] = w / w.sum()
            self.kernels[k] = K

    def variogram(self, X):
        """Binned semivariogram of each row of X (m x n)."""
        X = np.atleast_2d(X); dsel = self.D[self.iu]
        diff2 = 0.5 * (X[:, self.iu[0]] - X[:, self.iu[1]]) ** 2
        out = np.empty((len(X), len(self.bins) - 1))
        for b in range(len(self.bins) - 1):
            m = (dsel >= self.bins[b]) & (dsel < self.bins[b + 1])
            out[:, b] = diff2[:, m].mean(1) if m.any() else np.nan
        return out

    def __call__(self, x, n, rng):
        target = self.variogram(x)[0]; ok = np.isfinite(target); t = target[ok]; xs = np.sort(x)
        P = np.array([rng.permutation(x) for _ in range(n)])
        best = np.full(n, np.inf); out = np.empty_like(P)
        for k, K in self.kernels.items():
            S = P @ K.T                                   # smoothed permuted maps
            vs = self.variogram(S)[:, ok]
            vm = vs.mean(1, keepdims=True)
            beta = ((vs - vm) * (t - t.mean())).sum(1) / ((vs - vm) ** 2).sum(1)    # OLS of target on each variogram
            alpha = t.mean() - beta * vm[:, 0]
            sur = np.sqrt(np.abs(beta))[:, None] * S + np.sqrt(np.abs(alpha))[:, None] * rng.standard_normal(S.shape)
            sse = ((self.variogram(sur)[:, ok] - t) ** 2).sum(1)
            better = sse < best
            best[better] = sse[better]; out[better] = sur[better]
        ranks = np.argsort(np.argsort(out, axis=1), axis=1)   # rank-match to the values of x
        return xs[ranks]


def residualise(v, groups):
    G = (groups[:, None] == np.unique(groups)[None, :]).astype(float)
    return v - G @ np.linalg.lstsq(G, v, rcond=None)[0]


# ---------------------------------------------------------------- tests
def spearman_rows(X, y):
    """Spearman correlation of each row of X with y."""
    rx = np.apply_along_axis(stats.rankdata, 1, np.atleast_2d(X)); ry = stats.rankdata(y)
    rx = rx - rx.mean(1, keepdims=True); ry = ry - ry.mean()
    return (rx @ ry) / (np.sqrt((rx ** 2).sum(1)) * np.sqrt((ry ** 2).sum()))


def p_two_sided(obs, null):
    return float((1 + np.sum(np.abs(null) >= abs(obs) - 1e-12)) / (1 + len(null)))


def corr_test(x, y, groups, gens, n=1000, rng=None, methods=("naive", "stratified", "fixed_effect", "msr", "variogram")):
    """Spearman r(x, y) and two-sided P under each null; surrogates are of x."""
    rng = rng or np.random.default_rng(0)
    r = spearman_rows(x, y)[0]; out = {"r": float(r)}
    for m in methods:
        if m == "naive":
            out["P_naive"] = p_two_sided(r, spearman_rows(naive(x, n, rng), y))
        elif m == "stratified":
            out["P_stratified"] = p_two_sided(r, spearman_rows(stratified(x, groups, n, rng), y))
        elif m == "fixed_effect":
            xr, yr = residualise(x, groups), residualise(y, groups)
            rr = spearman_rows(xr, yr)[0]
            out["r_within"] = float(rr); out["P_fixed_effect"] = p_two_sided(rr, spearman_rows(naive(xr, n, rng), yr))
        elif m in gens:
            out[f"P_{m}"] = p_two_sided(r, spearman_rows(gens[m](x, n, rng), y))
    return out
