"""
donor_atac_quality.py — per-donor snATAC quality and pathology score, for the
donor-margin figure: median TSS enrichment and median high-quality fragments
per nucleus of the donor's libraries (MTG snATAC obs), with the continuous
pseudo-progression score. Same summary margin_specificity.py adjusts for.

Output: results/tables/donor_atac_quality.csv
"""
import os, sys
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from margin_specificity import donor_table, TAB

if __name__ == "__main__":
    d = donor_table().reset_index()
    d.to_csv(os.path.join(TAB, "donor_atac_quality.csv"), index=False)
    print(d.describe().round(3).to_string())
