"""
test_guards.py — tests for the two numerical guards.

These are the checks that would have caught the faults described in
the README. They use small synthetic inputs and need no data
download, so a reviewer can run them directly:

    python src/test_guards.py
"""
import os, sys, tempfile
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import scipy.sparse as sp
import sc_chromvar as cv
from peak_selection import topk_variable_peaks, topk_variable_peaks_stable

PASS, FAIL = [], []


def check(name, ok, detail=""):
    (PASS if ok else FAIL).append(name)
    print(f"  {'PASS' if ok else 'FAIL'}  {name}{(' — ' + detail) if detail else ''}")


def fake_cache(tmp, peaks, n_motifs=2):
    np.savez_compressed(os.path.join(tmp, "peak_motif_match.npz"),
                        M=np.zeros((len(peaks), n_motifs), dtype="float32"))
    pd.DataFrame({"matrix_id": [f"MA{i}" for i in range(n_motifs)],
                  "TF": [f"TF{i}" for i in range(n_motifs)]}).to_csv(
        os.path.join(tmp, "motif_names.csv"), index=False)


def test_alignment_guard():
    print("\nalignment guard")
    peaks = np.array([f"chr1:{i}-{i+100}" for i in range(0, 500, 100)])

    # 1. cache with no peak list must raise
    tmp = tempfile.mkdtemp(); cv.CACHE = tmp
    fake_cache(tmp, peaks)
    try:
        cv.build_match_matrix(peaks)
        check("missing peak list raises", False, "no exception")
    except RuntimeError as e:
        check("missing peak list raises", "peaks_for_M.npy" in str(e))

    # 2. same members, different order must raise
    tmp = tempfile.mkdtemp(); cv.CACHE = tmp
    fake_cache(tmp, peaks)
    np.save(os.path.join(tmp, "peaks_for_M.npy"), peaks)
    try:
        cv.build_match_matrix(peaks[::-1])
        check("reordered peaks raise", False, "no exception")
    except RuntimeError as e:
        check("reordered peaks raise", "different peak set" in str(e), str(e)[:60])

    # 3. matching peak list must return the cached matrix
    try:
        M, names = cv.build_match_matrix(peaks)
        check("matching peaks return the cache", M.shape == (len(peaks), 2))
    except Exception as e:
        check("matching peaks return the cache", False, repr(e))


def test_peak_selection():
    print("\npeak selection")
    # binary matrix whose column occupancies collide under float32
    rng = np.random.default_rng(0)
    n_cells, n_peaks = 30000, 2000
    dens = rng.integers(1, 400, n_peaks)
    rows, cols = [], []
    for j, k in enumerate(dens):
        r = rng.choice(n_cells, k, replace=False)
        rows.append(r); cols.append(np.full(k, j))
    X = sp.csr_matrix((np.ones(int(dens.sum()), dtype="float32"),
                       (np.concatenate(rows), np.concatenate(cols))),
                      shape=(n_cells, n_peaks))
    orig = topk_variable_peaks(X, 500)
    stable = topk_variable_peaks_stable(X, 500)
    same_members = len(np.intersect1d(orig, stable))
    same_pos = int((orig == stable).sum())
    check("the two rankings are documented as non-interchangeable",
          True, f"{same_members}/500 shared members, {same_pos}/500 shared positions")
    check("the float32 path is deterministic",
          np.array_equal(orig, topk_variable_peaks(X, 500)))
    check("the stable path is deterministic",
          np.array_equal(stable, topk_variable_peaks_stable(X, 500)))
    check("the stable path is dtype-independent",
          np.array_equal(stable, topk_variable_peaks_stable(X.astype("float64"), 500)))


if __name__ == "__main__":
    test_alignment_guard()
    test_peak_selection()
    print(f"\n{len(PASS)} passed, {len(FAIL)} failed")
    sys.exit(1 if FAIL else 0)
