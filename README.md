# celltype-nulls

Autocorrelation-preserving null models for calibrated cell-type-level association
testing in single-cell atlases, and the analyses of

> Xia J, Qin C, Liu H, Wen Y, Yang D, Zhong C, Wang J. Autocorrelation-preserving null
> models for calibrated cell-type-level association testing in single-cell atlases:
> application to selective neuronal vulnerability in Alzheimer's disease.

MIT licence. Python ≥ 3.10; NumPy, SciPy, pandas, scikit-learn, joblib (matplotlib for
figures). Every number in the manuscript is recorded, with the table it was read from, in
`results/tables/results_ledger_r2.csv`.

## Quick start: the tests

A *cell-type map* is one value per cell type (a supertype's vulnerability, its mean
expression of a gene, its laminar depth). `src/celltype_nulls.py` tests the correlation
between two such maps against nulls that preserve autocorrelation on the cell-type graph.

```python
import numpy as np, sys; sys.path.insert(0, "src")
import celltype_nulls as cn

D = cn.distances(C)                       # C: cell types x latent dimensions (e.g. scVI centroids)
W = cn.knn_graph(D, k=5)                  # symmetrised k-nearest-neighbour graph
cn.morans_i(x, W)                         # autocorrelation of map x on the graph
res = cn.corr_test(x, y, groups, {"msr": cn.MSR(W), "variogram": cn.Variogram(D)}, n=10000)
# res: Spearman r and two-sided P under naive permutation, within-group permutation,
#      group fixed effects, Moran spectral randomisation and variogram-matched surrogates
p_combined = max(res["P_variogram"], res["P_fixed_effect"])   # recommended (see below)
```

**Recommended procedure** (calibration in the manuscript, Table 1 and Fig. 5):

1. Report Moran's I of the phenotype on the cell-type graph, standardised against label
   permutation and, for phenotypes estimated from donors, against donor permutation.
2. Test associations with the **combined test**: significance under both variogram-matched
   surrogates and subclass fixed effects (P = the larger of the two), at **α = 0.01**. In the
   simulated benchmarks of the paper in which it was evaluated, and for random genes, this held
   false positives at or below 3.6% (9.4% at α = 0.05).
3. For donor-derived phenotypes, also require the association to exceed a donor-permutation
   null (`src/donor_permutation_tests.py`). This step is not optional: null vulnerability maps
   obtained by permuting donors, tested against soma volume, depth or transcriptional complexity,
   were rejected by the combined test in 3–25% of cases at α = 0.05; with the donor-permutation
   test also required, in at most 5% (`src/donor_null_by_target.py`).
4. Use kernel GLS (`src/gls_control.py`, `models` / `gls_all`) as a more powerful check;
   do not use a covariance taken from the taxonomy.
5. Check conclusions under more than one representation of relatedness, including one that
   does not contain the features being tested (`src/gene_geometry_independence.py`).
6. Transcriptome-wide: use enough surrogates to resolve the multiple-testing threshold,
   report several independent draws, and score categories against an ensemble of surrogate
   phenotypes (`src/gene_vulnerability_correlates.py`), not random gene sets.

For comparisons between *groups* of cell types (e.g. a classifier of vulnerable versus
resistant types), `src/identity_null.py` ranks the observed statistic among partitions of
equal transcriptomic coherence after removing the local trend (`p_local`);
`src/partition_validation.py` (`p_local_multi`) adds further identity covariates.

### Tuning parameters of the variogram surrogates

`cn.Variogram(D, ns=(5, 10, 15, 20, 30, 40), nbins=12, pv=60)` — `ns`, the k-nearest-
neighbour smoothing kernels tried (the best-matching one is kept per surrogate); `nbins`,
the number of distance bins of the variogram; `pv`, the percentile of pairwise distances up
to which the variogram is matched. These are the defaults used throughout the paper, and
all calibration results (Figs. 3-5, Table 1) were obtained with them; `src/representation_sensitivity.py`
and `src/scvi_sensitivity_eval.py` show calibration under other geometries.

## Worked example: Fig. 3b, c

```bash
pip install -r requirements.txt
python examples/reproduce_fig3bc.py                 # ~2-5 min: 200 simulations x 200 surrogates
python examples/reproduce_fig3bc.py --n-sim 1000 --n-sur 500 --jobs 16   # manuscript settings and seeds
python tests/test_example_reproduces.py             # checks the simulated datasets match the paper
```

The example needs only `example_data/` (supertype scVI centroids, subclass labels and the MTG
snATAC vulnerability maps of SEA-AD) and writes `fig3bc.png`, `fig3bc_summary.csv` (false-positive
rate of each test against the Moran's I of the simulated maps) and the per-simulation P values.

## Reproducing the paper

Data are public: SEA-AD MTG snATAC/snRNA (`s3://sea-ad-single-cell-profiling/MTG/`), SEA-AD
multiregion annotations, SEA-AD MTG MERFISH (`s3://sea-ad-spatial-transcriptomics/middle-temporal-gyrus/`),
PsychAD (CELLxGENE collection `84ce6837-548d-4a1f-919f-0bc0d9a3952f`) and GEO GSE214979. Layout:
`data/sc_raw/SEAAD_MTG/`, `data/sc_raw/SEAAD_MULTIREGION/`, `data/sc_raw/SEAAD_MTG_MERFISH/`,
`data/sc_raw/PSYCHAD_DLPFC/`, `data/sc/GSE214979/`; hg38 FASTA via `AD_HG38_FASTA`.

```bash
# vulnerability, chromatin, regions
python src/vuln_axis_fullnuclei.py; python src/seaad_chromvar.py; python src/inh_chromvar.py
python src/multiregion_abundance.py; python src/within_subclass_null.py; python src/phenotype_anchoring.py
python src/supertype_pseudobulk.py          # supertype expression and scVI centroids (the geometry)
python src/merfish_supertype_summary.py     # MERFISH depth, soma volume, in situ vulnerability
python src/vulnerability_coherence.py       # Moran's I (Fig. 2)
python src/vulnerability_robustness.py      # estimators, bootstrap, donor-permutation null maps (Fig. 2c, Fig. S3)
python src/moran_ablation.py                # graph ablation and standardised Moran's I (Fig. 2f)
# calibration
python src/simulation_celltype_nulls.py     # Fig. 3
python src/gls_control.py                   # covariance models, GLS/PGLS (Fig. 4)
python src/representation_sensitivity.py; python src/second_atlas_psychad.py      # Fig. 5a, e, f
python src/geometry_mismatch.py             # other generating models (Fig. 5b)
python src/donor_null_benchmark.py          # model-free benchmark (Fig. 5c)
python src/donor_null_by_target.py          # model-free benchmark by target, incl. combined + donor permutation (Fig. 5c, Table 1)
# application
python src/gene_vulnerability_correlates.py; python src/gcea_null_calibration.py; python src/gene_count_stability.py   # Fig. 6
python src/gene_geometry_independence.py    # Monte Carlo resolution and gene-independent geometries (Fig. 6i)
python src/vulnerability_determinants.py; python src/determinants_regions.py; python src/insitu_determinants.py      # Fig. 7
python src/donor_permutation_tests.py; python src/soma_technical.py               # Table 2, Fig. 7f, Fig. S4
python src/soma_strict_adjusted.py         # soma volume adjusted for all quality measures; combined test + donor permutation (Table 2, Fig. 7f)
python src/table2_extra_tests.py; python src/association_uncertainty.py          # Table 2: remaining tests; bootstrap intervals of every association
python src/export_sampled_nuclei.py; python src/age_effects.py                    # Fig. S5
python src/scvi_sensitivity_train.py        # needs scvi-tools (GPU); then:
python src/scvi_sensitivity_eval.py         # Fig. S6
python src/identity_structure_test.py; python src/identity_structure_test.py conditional
python src/identity_matched_null.py; python src/calibration_identity_null.py; python src/partition_validation.py     # Fig. 8
python src/margin_specificity.py; python src/donor_atac_quality.py                # Fig. S1
python src/transfer_conditional.py; python src/gse_supertype_mapping.py; python src/gse_transfer_replication.py      # Fig. S2
# figures, tables, ledger, manuscript
python src/figure_data_extra.py
python src/build_ledger_r2.py; python src/build_tables_r2.py
python src/figures.py; python src/figures_supp.py 3 4 5 6 7
python src/test_guards.py                   # alignment guards; no data needed
```

## Changes in 1.1.0

* `src/soma_strict_adjusted.py`: the soma-size association adjusted for all measures of transcriptional
  complexity and nuclear quality together, tested with the combined test and a donor-permutation test in which
  the pathology-dependent quality measures are recomputed with every permutation.
* `src/association_uncertainty.py`: the donor-bootstrap uncertainty of vulnerability propagated into every
  association (bootstrap intervals of r; share of bootstrap maps passing the combined test).
* `src/table2_extra_tests.py`: kernel GLS and donor-permutation P for the associations with transcriptional
  complexity and with Alzheimer's disease risk-gene specificity.
* Ledger of every number in the text: `results/tables/results_ledger_r2.csv`.

## Licence

MIT (see `LICENSE`).
