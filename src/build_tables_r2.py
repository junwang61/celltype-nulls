"""
build_tables_r2.py — main-text Tables 1 and 2 of revision 2, read from saved result
tables (no recomputation).

Table 1  unchanged from revision 1 (build_tables.table1).
Table 2  as in revision 1, plus
         * r with its 95% bias-corrected interval from the 1,000 donor-bootstrap vulnerability maps
           (association_uncertainty.py; reviewer 1);
         * the excitatory soma-volume association adjusted for all quality measures
           together, alone and with depth, under every test including donor
           permutation (soma_strict_adjusted.py; reviewer 2, point 1);
         * the inhibitory associations with transcriptional complexity and with the
           expression specificity of AD risk genes, previously given only in the text
           (vulnerability_determinants.py, table2_extra_tests.py; reviewer 2, point 3).

Outputs: results/tables/table2_associations_r2.csv, results/manuscript_r2/Table1.md, Table2.md
"""
import os, sys
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import build_tables as b1

ROOT = os.path.dirname(HERE); TAB = os.path.join(ROOT, "results", "tables"); MS = os.path.join(ROOT, "results", "manuscript_r2")
T = lambda n: pd.read_csv(os.path.join(TAB, n))


def pf(p):
    if not np.isfinite(p):
        return "–"
    return f"{p:#.2g}" if p >= 0.001 else f"{p:.0e}".replace("e-0", " × 10^−").replace("e-", " × 10^−") + "^"   # 0.010, not 0.01


def table2():
    Dt = T("vulnerability_determinants.csv").set_index(["class", "map"]); GR = T("gls_real.csv"); DP = T("donor_permutation_tests.csv")
    Q = T("insitu_determinants.csv").set_index(["class", "map"]); X = T("table2_extra_tests.csv").set_index(["class", "map"])
    S2 = T("soma_strict_adjusted.csv").set_index("model")
    AU = pd.concat([T("association_uncertainty.csv"), T("soma_strict_adjusted_bootstrap.csv")], ignore_index=True)
    Ge = T("gene_vulnerability_correlates_exc.csv.gz").set_index("gene")
    gl = lambda c, t: GR[(GR["class"] == c) & (GR.test == t) & (GR.model == "gls_kernel")].value.iloc[0]
    dp = lambda c, t: DP[(DP["class"] == c) & (DP.target == t)].P_donor_permutation.iloc[0]

    def ci(c, target, insitu=False):
        a = AU[(AU["class"] == c) & (AU.target == target) & (AU.vulnerability.str.startswith("in situ") == insitu)]
        assert len(a) == 1, (c, target); return a.iloc[0]

    rows = []
    def add(lab, c, target, r, pn, pv, pc, pg, pd_, insitu=False):
        a = ci(c, target, insitu); assert abs(a.r - r) < 1e-9, f"r of {lab} differs between tables"
        rows.append({"association": lab, "r": r, "ci_lo": a.bc_lo, "ci_hi": a.bc_hi, "share_P_lt_05": a.share_P_lt_05, "share_P_lt_01": a.share_P_lt_01,
                     "P_naive": pn, "P_variogram": pv, "P_combined": pc, "P_gls_kernel": pg, "P_donor_permutation": pd_})

    def det(c, m, lab, target, gtest=None, dtarget=None):
        r = Dt.loc[(c, m)]
        pg = gl(c, gtest) if gtest else X.loc[(c, m), "P_gls_kernel"]
        pd_ = dp(c, dtarget) if dtarget else X.loc[(c, m), "P_donor_permutation"]
        add(lab, c, target, r.r, r.P_naive, r.P_variogram, max(r.P_variogram, r.P_fixed_effect), pg, pd_)

    det("exc", "volume_section_z", "Excitatory ~ soma volume", "soma volume", "vulnerability~volume_section_z", "soma volume (section z)")
    for m, lab in (("all quality", "Excitatory ~ soma volume, adjusted for nuclear quality^a^"),
                   ("all quality + depth", "Excitatory ~ soma volume, adjusted for nuclear quality and depth^a^")):
        s = S2.loc[m]
        add(lab, "exc", f"soma volume | {m}", s.r_partial, s.P_naive, s.P_variogram, s.P_combined, s.P_gls_kernel, s.P_donor_perm_joint)
    det("exc", "depth", "Excitatory ~ depth", "depth", "vulnerability~depth", "depth")
    det("inh", "depth", "Inhibitory ~ depth", "depth", "vulnerability~depth", "depth")
    det("inh", "volume_section_z", "Inhibitory ~ soma volume", "soma volume", "vulnerability~volume_section_z", "soma volume (section z)")
    det("inh", "detection", "Inhibitory ~ transcriptional complexity", "transcriptional complexity")
    det("inh", "ad_gwas", "Inhibitory ~ AD risk-gene specificity^b^", "AD risk-gene specificity")
    det("inh", "ad_gwas_competitive", "Inhibitory ~ AD risk-gene specificity, relative to all genes^b^", "AD risk-gene specificity (competitive)")
    for g in ("RELN", "DAB1", "VLDLR", "RORB"):
        r = Ge.loc[g]
        add(f"Excitatory ~ {g}", "exc", f"gene {g}", r.r, r.P_naive, r.P_variogram, max(r.P_variogram, r.P_fixed_effect),
            gl("exc", f"vulnerability~{g}"), dp("exc", f"gene {g}"))
    for c, lab, m, t in (("exc", "Excitatory, in situ ~ soma volume", "volume_section_z", "soma volume"),
                         ("inh", "Inhibitory, in situ ~ depth", "depth", "depth")):
        r = Q.loc[(c, m)]
        add(lab, c, t, r.r, r.P_naive, r.P_variogram, np.nan, gl(c, "insitu~volume_section_z" if c == "exc" else "insitu~depth"), np.nan, insitu=True)
    out = pd.DataFrame(rows); out.to_csv(os.path.join(TAB, "table2_associations_r2.csv"), index=False)
    # the rows carried over from revision 1 must be unchanged
    old = T("table2_associations.csv").set_index("association")
    for _, r in out.iterrows():
        if r.association in old.index:
            o = old.loc[r.association]
            for k in ("r", "P_naive", "P_variogram", "P_combined", "P_gls_kernel", "P_donor_permutation"):
                assert (np.isnan(o[k]) and np.isnan(r[k])) or abs(o[k] - r[k]) < 1e-12, (r.association, k)
    m = lambda v: f"{v:.2f}".replace("-", "−")
    hdr = "| Association | r (95% CI) | Naive | Variogram | Combined | Kernel GLS | Donor permutation |\n|---|---|---|---|---|---|---|\n"
    body = "".join(f"| {r.association} | {m(r.r)} ({m(r.ci_lo)}, {m(r.ci_hi)}) | {pf(r.P_naive)} | {pf(r.P_variogram)} | {pf(r.P_combined)} | "
                   f"{pf(r.P_gls_kernel)} | {pf(r.P_donor_permutation)} |\n" for _, r in out.iterrows())
    s35 = S2.loc["all quality"]; s35d = S2.loc["all quality + depth"]
    s41 = S2.loc["all quality except snATAC fragments"]; s41d = S2.loc["all quality except snATAC fragments + depth"]
    nrisk = int(X.loc[("inh", "ad_gwas"), "n_risk_genes"])
    title = "**Table 2 Cell-type associations of vulnerability under each test**\n\n"
    note = ("\nSpearman r and two-sided P (10,000 surrogates; donor permutation, 1,000 null vulnerability maps from permuting "
            "pseudo-progression across donors; 1 × 10^−4^ is the smallest P attainable with 10,000 surrogates). 95% CI, bias-corrected "
            "percentile interval of r over 1,000 donor-bootstrap vulnerability maps, with the cell-type property held fixed: bootstrap maps, "
            "in which donors are duplicated, are noisier than the map from all donors and their correlations are pulled towards zero, "
            "which the bias correction accounts for (plain percentile intervals in Additional file 2: Tables S21 and S22); the interval expresses "
            "the uncertainty of the vulnerability estimates, not a test against relatedness. Combined, the larger of the variogram and "
            "subclass fixed-effects P. In situ, vulnerability measured by MERFISH (27 donors; interval from bootstrap over these donors), "
            "for which no donor-permutation maps or fixed-effects tests were computed (–). "
            f"^a^ Partial correlation after adjusting both maps for all eight measures of transcriptional complexity and of the change of "
            f"nuclear quality with pathology (and for depth), in the {int(s35.n_supertypes)} excitatory supertypes with every measure (seven "
            f"deep-layer supertypes with few snATAC-only nuclei lack the snATAC measure); surrogates and permutations were re-residualised on "
            f"the covariates (Freedman–Lane), and the pathology-dependent measures were recomputed with every donor permutation and every "
            f"bootstrap resample. With them held at their observed values, donor permutation P = {pf(s35.P_donor_perm_fixed_cov)} and "
            f"{pf(s35d.P_donor_perm_fixed_cov)}; without the snATAC measure ({int(s41.n_supertypes)} supertypes), combined P = "
            f"{pf(s41.P_combined)} and {pf(s41d.P_combined)}, donor permutation P = {pf(s41.P_donor_perm_joint)} and "
            f"{pf(s41d.P_donor_perm_joint)}. "
            f"^b^ Mean expression specificity of {nrisk} genes at genome-wide significance for Alzheimer's disease; relative to all genes, "
            "minus the mean specificity of all expressed genes.\n")
    open(os.path.join(MS, "Table2.md"), "w").write(title + hdr + body + note)
    print(out.round(4).to_string(index=False))


if __name__ == "__main__":
    os.makedirs(MS, exist_ok=True)
    b1.MS = MS; b1.table1(); table2()
