"""
peak_selection.py — the one definition of "the top-N most variable peaks".

This exists because the selection turned out to be numerically fragile, in a way
that silently breaks anything indexed by peak position.

The original selection is:

    Xb = X.copy(); Xb.data[:] = 1.0          # binarise
    pr = np.asarray(Xb.mean(0)).ravel()      # <- float32: h5ad data are float32,
                                             #    so scipy sums and divides in float32
    topp = np.argsort(pr * (1 - pr))[-N:]    # <- quicksort, not stable

Recomputing pr as int64 counts / n in float64 keeps essentially the same peaks
(39,998 of 40,000 shared) but reorders them wholesale (only 6,719 of 40,000
positions agree): float32 collapses many distinct occupancy values into exact
ties, and argsort then orders those tied groups by index rather than by value.
A match matrix indexed by position is therefore meaningless across the two.

So reconstructions must reproduce the original float32 path bit for bit, which
is what `topk_variable_peaks` does. New analyses should prefer
`topk_variable_peaks_stable`, which ranks in float64 with a stable sort and is
reproducible across dtypes — but it does NOT reproduce the existing caches, so
it must not be used to regenerate a peak list for one of them.
"""
import numpy as np


def topk_variable_peaks(Xb_binary, n_peaks):
    """Reproduce the original selection exactly, float32 quirk included.

    Xb_binary must already be binarised and must be the same CSR the original
    computed over (same rows, all peak columns)."""
    pr = np.asarray(Xb_binary.mean(0)).ravel()
    return np.argsort(pr * (1 - pr))[-n_peaks:]


def topk_variable_peaks_stable(Xb_binary, n_peaks):
    """Deterministic variant for new work: float64 occupancy, stable sort, so
    the ranking does not depend on storage dtype or on argsort's tie handling."""
    counts = np.asarray(Xb_binary.sum(0)).ravel().astype(np.float64)
    pr = counts / Xb_binary.shape[0]
    return np.argsort(pr * (1 - pr), kind="stable")[-n_peaks:]
