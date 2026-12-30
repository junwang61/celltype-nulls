"""
build_tables.py — main-text Tables 1 and 2 of revision 1, read from saved
result tables (no recomputation).

Table 1  False-positive rate of each test at nominal alpha = 0.05 (and 0.01)
         across benchmarks: maps simulated on the analysis geometry (Fig. 3),
         other representations of relatedness, maps generated on other
         geometries or by other generating models (geometry_mismatch.py),
         model-free null vulnerability maps from donor permutation
         (donor_null_benchmark.py), and the PsychAD atlas.
Table 2  The cell-type associations of vulnerability examined in the paper
         under every test.

Outputs: results/tables/table1_calibration.csv, table2_associations.csv,
         results/manuscript_r1/Table1.md, Table2.md
"""
import os, sys
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import ledger_methods as bl

ROOT = os.path.dirname(HERE); TAB = os.path.join(ROOT, "results", "tables"); MS = os.path.join(ROOT, "results", "manuscript_r1")
T = lambda n: pd.read_csv(os.path.join(TAB, n))
COLS = [("naive", "Naive"), ("stratified", "Within subclass"), ("fixed_effect", "Fixed effects"), ("msr", "MSR"),
        ("variogram", "Variogram"), ("gls_kernel", "Kernel GLS"), ("combined", "Combined")]


def add_combined(d):
    """Combined test (intersection-union): an association is declared only if it is significant
    under variogram surrogates AND under subclass fixed effects, i.e. P = max of the two."""
    if "P_variogram" in d and "P_fixed_effect" in d:
        d = d.copy(); d["P_combined"] = np.maximum(d.P_variogram, d.P_fixed_effect)
    return d


def rate(v, a):
    v = np.asarray(v, float); v = v[np.isfinite(v)]
    return float(np.mean(v <= a)) if len(v) else np.nan


def fmt_range(vals):
    vals = [v for v in vals if np.isfinite(v)]
    if not vals:
        return "–"
    lo, hi = 100 * min(vals), 100 * max(vals)
    return f"{lo:.0f}" if round(lo) == round(hi) else f"{lo:.0f}–{hi:.0f}"


def table1():
    S = add_combined(bl.gls_table(lambda n: T(n))); G = add_combined(T("geometry_mismatch.csv")); Dn = add_combined(T("donor_null_benchmark.csv"))
    R = T("representation_sensitivity.csv"); Ps = T("psychad_second_atlas.csv").set_index("class")
    rows = []
    def add(bench, detail, per_method):        # per_method: {m: [rates over settings]} at 0.05 and 0.01
        rows.append({"benchmark": bench, "detail": detail,
                     **{f"{m}_05": fmt_range(per_method.get(m, ([], []))[0]) for m, _ in COLS},
                     **{f"{m}_01": fmt_range(per_method.get(m, ([], []))[1]) for m, _ in COLS}})
    for kind, lab in (("typeI_sim", "two simulated maps"), ("typeI_realx", "real vulnerability vs simulated map")):
        d = S[(S.kind == kind) & (S.scale == 1.0)]
        add("Same geometry (Fig. 3)", f"{lab}; autocorrelation of real vulnerability",
            {m: ([rate(g[f"P_{m}"], 0.05) for _, g in d.groupby("class")], [rate(g[f"P_{m}"], 0.01) for _, g in d.groupby("class")])
             for m, _ in COLS if f"P_{m}" in d})
    add("Other representations (Fig. 5)", "scVI k = 3, 10; expression PCA; correlation distance",
        {m: ([v for v in R[R.representation != "scvi_k5"][f"sim_typeI_{m}"]], []) for m in ("naive", "msr", "variogram")})
    for geoms, lab in ((["pca", "corr"], "maps generated on expression geometries"),
                       (["chromatin", "sar_chrom"], "maps generated on chromatin geometry (kernel or autoregressive)"),
                       (["taxonomy"], "maps generated from the taxonomy (subclass covariance)")):
        d = G[G.geometry.isin(geoms)]
        add("Mismatched generating model", lab, {m: ([rate(g[f"P_{m}"], 0.05) for _, g in d.groupby(["class", "geometry", "kind"])],
                                                    [rate(g[f"P_{m}"], 0.01) for _, g in d.groupby(["class", "geometry", "kind"])]) for m, _ in COLS})
    BT = T("donor_null_by_target.csv"); BT["is_gene"] = BT.target == "random genes"
    for is_gene, lab in ((True, "null vulnerability maps vs 20 random genes"), (False, "null vulnerability maps vs soma volume, depth, complexity")):
        b = BT[BT.is_gene == is_gene]
        add("Model-free (donor permutation)", lab, {m: (b[b.alpha == 0.05][f"fpr_{m}"].tolist(), b[b.alpha == 0.01][f"fpr_{m}"].tolist()) for m, _ in COLS})
    add("Second atlas (PsychAD)", "two simulated maps on the PsychAD geometry",
        {m: ([Ps.loc[c, f"sim_typeI_{m}"] for c in ("EN", "IN")], []) for m in ("naive", "stratified", "fixed_effect", "msr", "variogram")})
    out = pd.DataFrame(rows); out.to_csv(os.path.join(TAB, "table1_calibration.csv"), index=False)
    SHORT = ["Same geometry: two simulated maps (Fig. 3)", "Same geometry: real vulnerability vs simulated map",
             "Other analysis geometries (Fig. 5a)", "Generated on expression geometries (Fig. 5b)", "Generated on chromatin geometry",
             "Generated from the taxonomy", "Model-free: donor-permutation null maps vs random genes (Fig. 5c)",
             "Model-free: donor-permutation null maps vs soma volume, depth, complexity (Fig. 5c)", "Second atlas, PsychAD (Fig. 5e)"]
    hdr = "| Benchmark | " + " | ".join(l for _, l in COLS) + " |\n|" + "---|" * (1 + len(COLS)) + "\n"
    body = ""
    for (_, r), lab in zip(out.iterrows(), SHORT):
        cells = []
        for m, _ in COLS:
            a, b = r[f"{m}_05"], r[f"{m}_01"]
            cells.append(a if b == "–" else f"{a} ({b})")
        body += f"| {lab} | " + " | ".join(cells) + " |\n"
    title = "**Table 1 False-positive rates (%) of tests of association between cell-type maps**\n\n"
    sa = S[S.kind.isin(["typeI_sim", "typeI_realx"]) & (S.scale > 0)]
    rr = lambda m, a: [rate(g[f"P_{m}"], a) for _, g in sa.groupby(["kind", "class", "scale"])]
    sv = f"{fmt_range(rr('variogram', 0.05))}% ({fmt_range(rr('variogram', 0.01))}%)"
    sc = f"{100 * max(rr('combined', 0.05)):.0f}% ({100 * max(rr('combined', 0.01)):.0f}%)"
    bp = BT[~BT.is_gene]; cd05 = 100 * bp[bp.alpha == 0.05].fpr_combined_dperm.max(); cd01 = 100 * bp[bp.alpha == 0.01].fpr_combined_dperm.max()
    note = ("\nRejection rate at nominal α = 0.05 (in parentheses, at α = 0.01) when the two maps are unrelated; ranges are over the two "
            "neuronal classes and, where several, over generating geometries, map pairs or cell-type properties; same geometry, at the "
            f"autocorrelation of real vulnerability (over all levels of autocorrelation in Fig. 3b, c, variogram surrogates rejected in {sv} and the combined test in at most {sc}). "
            "Tests use the scVI geometry except in the rows for other analysis geometries and PsychAD. MSR, Moran spectral randomisation; "
            "GLS, generalised least squares; combined, significance required under both variogram surrogates and subclass fixed effects "
            f"(P = the larger of the two); –, not computed. With a donor-permutation test also required, the rate for the model-free null maps "
            f"was at most {cd05:.1f}% ({cd01:.1f}%); the donor-permutation test is calibrated against these maps by construction.\n")
    open(os.path.join(MS, "Table1.md"), "w").write(title + hdr + body + note)
    print(out.to_string(index=False))


def table2():
    Dt = T("vulnerability_determinants.csv").set_index(["class", "map"]); GR = T("gls_real.csv"); DP = T("donor_permutation_tests.csv")
    Q = T("insitu_determinants.csv").set_index(["class", "map"]); Ge = {c: T(f"gene_vulnerability_correlates_{c}.csv.gz").set_index("gene") for c in ("exc", "inh")}
    gl = lambda c, t: GR[(GR["class"] == c) & (GR.test == t) & (GR.model == "gls_kernel")].value.iloc[0]
    dp = lambda c, t: DP[(DP["class"] == c) & (DP.target == t)].P_donor_permutation.iloc[0]
    rows = []; Gfe = lambda c, g: Ge[c].loc[g, "P_fixed_effect"]
    for cls, lab, key, gtest, dtarget in (("exc", "Excitatory ~ soma volume", ("exc", "volume_section_z"), "vulnerability~volume_section_z", "soma volume (section z)"),
                                          ("exc", "Excitatory ~ depth", ("exc", "depth"), "vulnerability~depth", "depth"),
                                          ("inh", "Inhibitory ~ depth", ("inh", "depth"), "vulnerability~depth", "depth"),
                                          ("inh", "Inhibitory ~ soma volume", ("inh", "volume_section_z"), "vulnerability~volume_section_z", "soma volume (section z)")):
        r = Dt.loc[key]; rows.append({"association": lab, "r": r.r, "P_naive": r.P_naive, "P_variogram": r.P_variogram,
                                      "P_combined": max(r.P_variogram, r.P_fixed_effect),
                                      "P_gls_kernel": gl(cls, gtest), "P_donor_permutation": dp(cls, dtarget)})
    for cls in ("exc",):
        for g in ("RELN", "DAB1", "VLDLR", "RORB"):
            r = Ge[cls].loc[g]; rows.append({"association": f"Excitatory ~ {g}", "r": r.r, "P_naive": r.P_naive, "P_variogram": r.P_variogram,
                                             "P_combined": max(r.P_variogram, r.P_fixed_effect),
                                             "P_gls_kernel": gl(cls, f"vulnerability~{g}"), "P_donor_permutation": dp(cls, f"gene {g}")})
    for cls, lab in (("exc", "Excitatory, in situ ~ soma volume"), ("inh", "Inhibitory, in situ ~ depth")):
        k = (cls, "volume_section_z" if cls == "exc" else "depth"); r = Q.loc[k]
        rows.append({"association": lab, "r": r.r, "P_naive": r.P_naive, "P_variogram": r.P_variogram, "P_combined": np.nan,
                     "P_gls_kernel": gl(cls, "insitu~volume_section_z" if cls == "exc" else "insitu~depth"), "P_donor_permutation": np.nan})
    out = pd.DataFrame(rows); out.to_csv(os.path.join(TAB, "table2_associations.csv"), index=False)
    f = lambda p: "–" if not np.isfinite(p) else (f"{p:.2g}" if p >= 0.001 else f"{p:.0e}".replace("e-0", " × 10^−").replace("e-", " × 10^−") + "^")
    hdr = "| Association | r | Naive | Variogram | Combined | Kernel GLS | Donor permutation |\n|---|---|---|---|---|---|---|\n"
    body = "".join(f"| {r.association} | {r.r:.2f} | {f(r.P_naive)} | {f(r.P_variogram)} | {f(r.P_combined)} | {f(r.P_gls_kernel)} | {f(r.P_donor_permutation)} |\n"
                   for _, r in out.iterrows()).replace("-0.", "−0.")
    title = "**Table 2 Cell-type associations of vulnerability under each test**\n\n"
    note = ("\nSpearman r and two-sided P (10,000 surrogates; donor permutation, 1,000 null vulnerability maps from permuting "
            "pseudo-progression across donors; 1 × 10^−4^ is the smallest P attainable with 10,000 surrogates). Combined, the larger of the variogram and subclass fixed-effects P. In situ, vulnerability "
            "measured by MERFISH (27 donors), for which no donor-permutation maps or fixed-effects tests were computed (–).\n")
    open(os.path.join(MS, "Table2.md"), "w").write(title + hdr + body + note)
    print(out.round(4).to_string(index=False))


if __name__ == "__main__":
    os.makedirs(MS, exist_ok=True); table1(); table2()
