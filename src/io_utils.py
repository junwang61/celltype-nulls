"""
io_utils.py — local save + S3 mirror.

Figures/tables are written under <project_root>/results/. Mirroring to object
storage is opt-in and off by default; set AD_S3_BUCKET (and optionally
AD_S3_PREFIX) to enable it.
"""
import os
import subprocess

# Mirroring to object storage is opt-in: it is off unless AD_S3_BUCKET is set,
# so a clone of this repository writes only to the local results/ tree.
S3_BUCKET = os.environ.get("AD_S3_BUCKET", "")
S3_PREFIX = os.environ.get("AD_S3_PREFIX", "")

# project root = parent of src/
PROJ_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FIG_DIR = os.path.join(PROJ_ROOT, "results", "figures")
TAB_DIR = os.path.join(PROJ_ROOT, "results", "tables")
os.makedirs(FIG_DIR, exist_ok=True)
os.makedirs(TAB_DIR, exist_ok=True)


def _s3_cp(local_path, kind):
    """Upload a single file to s3://bucket/prefix/kind/<basename>. No-op unless
    AD_S3_BUCKET is set."""
    if not S3_BUCKET:
        return None
    key = f"s3://{S3_BUCKET}/{S3_PREFIX}/{kind}/{os.path.basename(local_path)}"
    try:
        subprocess.run(["aws", "s3", "cp", local_path, key],
                       check=True, capture_output=True, text=True)
        print(f"  -> {key}")
    except FileNotFoundError:
        print("  [WARN] aws CLI not found; skipping S3 upload")
    except subprocess.CalledProcessError as e:
        print(f"  [WARN] S3 upload failed for {local_path}: {e.stderr.strip()}")
    return key


def save_fig(fig, name, formats=("pdf", "png"), upload=True, **kwargs):
    """Save a figure locally (multiple formats) and mirror each to S3."""
    paths = []
    for ext in formats:
        p = os.path.join(FIG_DIR, f"{name}.{ext}")
        fig.savefig(p, **kwargs)
        paths.append(p)
        print(f"saved {p}")
        if upload:
            _s3_cp(p, "figures")
    return paths


def save_table(df, name, index=False, excel=False, upload=True, **kwargs):
    """Save a DataFrame as CSV (and optionally xlsx) locally and mirror to S3."""
    paths = []
    csv_p = os.path.join(TAB_DIR, f"{name}.csv")
    df.to_csv(csv_p, index=index, **kwargs)
    paths.append(csv_p)
    print(f"saved {csv_p}")
    if upload:
        _s3_cp(csv_p, "tables")
    if excel:
        xlsx_p = os.path.join(TAB_DIR, f"{name}.xlsx")
        df.to_excel(xlsx_p, index=index)
        paths.append(xlsx_p)
        print(f"saved {xlsx_p}")
        if upload:
            _s3_cp(xlsx_p, "tables")
    return paths
