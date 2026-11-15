import numpy as np
import os
import pandas as pd
from scipy.io import loadmat
from data.align import load_labels, load_genotype

mat = loadmat("data/ADNIFullDataset.mat", squeeze_me=True, struct_as_record=False)
d = mat["ADNIFullData"]

# MRI: screening scan, one row per subject
tp = list(d.MRI.Tplist).index("sc")
mri_feats = d.MRI.data[tp]                                  # (805, 93)
mri_rid = np.asarray(d.RID).astype(int).ravel()
mri_df = pd.DataFrame(mri_feats, index=mri_rid)
mri_df = mri_df[~mri_df.index.duplicated(keep="first")]

# Tabular sources, keyed by RID
lab = load_labels("data/labels.csv")
g1 = load_genotype("data/merge1.csv")
g2 = load_genotype("data/merge2.csv")


print("g1:", g1.shape, "g2:", g2.shape)
print("g1 first cols:", list(g1.columns[:5]))
print("g1 NaN column names:", g1.columns.isna().sum())

# Keep only subjects present in every modality
common = lab.index.intersection(g1.index).intersection(g2.index).intersection(mri_df.index)
print("subjects in all modalities:", len(common))

y = lab.loc[common, "label"].astype(int).values
X_snp = pd.concat([g1.loc[common], g2.loc[common]], axis=1).values.astype(float)
X_mri = mri_df.loc[common].values.astype(float)
print("y:", y.shape, "X_mri:", X_mri.shape, "X_snp:", X_snp.shape)

g1 = load_genotype("data/merge1.csv")
g2 = load_genotype("data/merge2.csv")
geno = pd.concat([g1.loc[common], g2.loc[common]], axis=1)
geno = geno.apply(pd.to_numeric, errors="coerce")

# 1. Unnamed columns (names came from empty SNP-name cells)
unnamed = geno.columns.str.endswith("_nan")
print("unnamed columns:", unnamed.sum(), "of", geno.shape[1])

# 2. Missing values per column
miss = geno.isna().mean()
print("columns entirely missing:", (miss == 1).sum())
print("columns with any missing:", (miss > 0).sum())
print("overall missing fraction:", round(geno.isna().values.mean(), 4))

# 3. Constant columns (std ~0 or undefined)
std = geno.std(skipna=True)
constant = std.isna() | (std < 1e-8)
print("constant columns:", constant.sum())

# 4. Columns to drop
drop = (miss == 1) | constant
print("columns to drop:", drop.sum(), "-> remaining:", (~drop).sum())
geno_clean = geno.loc[:, ~drop]



OUT_DIR = os.environ.get("OUTPUT_DIR", "outputs")
os.makedirs(OUT_DIR, exist_ok=True)
np.savez(
    os.path.join(OUT_DIR, "aligned_cohort.npz"),
    y=y,
    X_mri=X_mri,
    X_snp=geno_clean.values,
    snp_names=np.array(geno_clean.columns.tolist()),
    rid=np.array(common),
)
print("saved to:", os.path.join(OUT_DIR, "aligned_cohort.npz"))