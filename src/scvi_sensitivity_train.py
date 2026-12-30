"""
scvi_sensitivity_train.py — retrain the snRNA latent space with other scVI
hyperparameters and recompute the supertype centroids (revision: reviewer 3,
minor point 3). Runs in an environment with scvi-tools (here aml_sp, GPU);
the downstream evaluation (scvi_sensitivity_eval.py) runs in the analysis
environment.

Input: the nuclei behind the supertype geometry (export_sampled_nuclei.py:
153,184 snRNA-only neuronal nuclei, raw UMIs). Configurations (batch key =
donor unless stated; highly variable genes by the Seurat v3 method on the counts of all nuclei):

  base      n_latent 20, 2 layers, 128 hidden units, 3,000 HVG, seed 0
  latent10 / latent30          n_latent 10 / 30
  layers1                      1 hidden layer
  hidden256                    256 hidden units
  hvg5000                      5,000 HVG
  nobatch                      no batch key
  seed1 / seed2                base with other seeds

Output: results/tables/scvi_sensitivity_centroids.csv (config x supertype x latent)
"""
import os, sys, time
import numpy as np
import pandas as pd
import anndata as ad
import scanpy as sc
import scvi
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
NUC = os.path.join(ROOT, "data", "sc", "SEAAD_MTG", "sampled_neuronal_nuclei.h5ad")
OUT = os.environ.get("SCVI_OUT", os.path.join(ROOT, "results", "tables", "scvi_sensitivity_centroids.csv"))
BASE = dict(n_latent=20, n_layers=2, n_hidden=128, hvg=3000, batch="Donor ID", seed=0)
CONFIGS = {"base": {}, "latent10": {"n_latent": 10}, "latent30": {"n_latent": 30}, "layers1": {"n_layers": 1},
           "hidden256": {"n_hidden": 256}, "hvg5000": {"hvg": 5000}, "nobatch": {"batch": None},
           "seed1": {"seed": 1}, "seed2": {"seed": 2}}


def main():
    only = sys.argv[1:] or list(CONFIGS)
    A0 = ad.read_h5ad(NUC); A0.layers["counts"] = A0.X.copy()
    done = pd.read_csv(OUT) if os.path.exists(OUT) else pd.DataFrame()
    torch.set_float32_matmul_precision("high")
    for name in only:
        if len(done) and name in set(done.config):
            print(f"[{name}] already done", flush=True); continue
        cfg = {**BASE, **CONFIGS[name]}; t0 = time.time()
        scvi.settings.seed = cfg["seed"]
        A = A0.copy()
        # genes selected on the pooled nuclei (a per-donor Seurat v3 fit is numerically unstable for
        # donors with few nuclei); donor is still the batch key of the model
        sc.pp.highly_variable_genes(A, n_top_genes=cfg["hvg"], flavor="seurat_v3", layer="counts", subset=True)
        scvi.model.SCVI.setup_anndata(A, layer="counts", batch_key=cfg["batch"])
        m = scvi.model.SCVI(A, n_latent=cfg["n_latent"], n_layers=cfg["n_layers"], n_hidden=cfg["n_hidden"])
        m.train(accelerator="gpu", devices=1, early_stopping=True, batch_size=256)
        Z = m.get_latent_representation()
        st = A.obs.supertype.to_numpy(); sts = sorted(np.unique(st))
        C = pd.DataFrame(np.array([Z[st == s].mean(0) for s in sts]), index=sts, columns=[f"z{i}" for i in range(Z.shape[1])])
        C.insert(0, "config", name); C.index.name = "supertype"
        hist = m.history["elbo_validation"].iloc[-1, 0] if "elbo_validation" in m.history else np.nan
        C.insert(1, "final_elbo_validation", float(hist)); C.insert(2, "epochs", len(m.history["elbo_train"]))
        done = pd.concat([done, C.reset_index()]); done.to_csv(OUT, index=False)
        print(f"[{name}] {cfg} trained in {(time.time() - t0) / 60:.1f} min, {len(m.history['elbo_train'])} epochs", flush=True)
    print("EXIT 0", flush=True)


if __name__ == "__main__":
    main()
