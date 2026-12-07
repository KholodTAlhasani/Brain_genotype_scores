"""
Association between brain-genotype scores and plasma proteomics.

For each SNP-based genotype score and each Olink protein, two nested OLS models
are fitted on NPX values:

    reduced model : NPX ~ covariates
    full model    : NPX ~ Prob_Class_1 + Prob_Class_2 + covariates

The contribution of the genotype-score class probabilities is tested with a
F-test (full vs. reduced model).

Covariates: age, sex, genotyping array, global brain volumes (head volume,
ventricular CSF volume, grey + white matter volume), assessment centre at
baseline and imaging visits, Olink batch, the first 10 genetic principal
components, sample age (days) and the blood-sampling-to-MRI interval (days).
"""

import argparse
import os

import numpy as np
import pandas as pd
import statsmodels.api as sm
from sklearn.metrics import mean_absolute_error, mean_squared_error


# ============================================================
# Configuration
# ============================================================

# Input folder and output file (defaults can be overridden on the command line,
# e.g. --data-dir test_data --output my_results.csv)
_parser = argparse.ArgumentParser()
_parser.add_argument("--data-dir", default="data")
_parser.add_argument("--output", default="results/genotype_scores_proteomics_results.csv")
_args = _parser.parse_args()

# Input files (set these to your local copies of the data)
SNP_FILE = os.path.join(_args.data_dir, "brain_genotype_scores_with_rsid.csv")
PHENO_FILE = os.path.join(_args.data_dir, "demographics.csv")
PCA_FILE = os.path.join(_args.data_dir, "genetic_pca.csv")
PROT_LONG_FILE = os.path.join(_args.data_dir, "proteins_long.csv")
IDP_FILE = os.path.join(_args.data_dir, "imaging_idps.csv")

# Output file
OUTPUT_FILE = _args.output

# Number of genetic principal components used as covariates
N_GENETIC_PCS = 10

# Assessment-centre codes with few participants, grouped into a single "Other" level
RARE_AC0 = {11006, 11020, 11004, 11002, 11003, 11022, 11023, 10003}  # baseline visit
RARE_AC2 = set()                                                     # imaging visit

# Olink batches excluded from the analysis (0 = pilot, 7 = COVID-19 cohort)
EXCLUDED_OLINK_BATCHES = [0.0, 7.0]

# Global imaging-derived phenotypes used as covariates
IDP_COLS = [
    "head_volume",
    "Volume_ventricul_cerebrospinal_fluid",
    "Brain_volume_gray_white_matter",
]

# Genotype-score predictors tested in the full model
TEST_VARS = ["Prob_Class_1", "Prob_Class_2"]

# Minimum sample size required to fit a model
MIN_SAMPLES = 20


# ============================================================
# Helper functions
# ============================================================

def group_centres(series, rare_set):
    """Convert assessment-centre codes to a categorical, merging rare centres into 'Other'."""
    s = pd.to_numeric(series, errors="coerce").astype("Int64").astype(object)
    s.loc[pd.Series(s).isin(list(rare_set))] = "Other"
    s = s.astype("string").astype("category").cat.remove_unused_categories()
    return s


# ============================================================
# 1) Phenotypes, genetic PCs, assessment centres and IDPs
# ============================================================

phen = pd.read_csv(PHENO_FILE, dtype={"f.eid": str})

# Genetic principal components and genotyping array
pca = pd.read_csv(PCA_FILE, dtype={"f.eid": str})
pca_cols = [c for c in pca.columns if c.startswith("f.22009.")]
pca_cols = sorted(pca_cols, key=lambda nm: int(nm.split(".")[-1]))[:N_GENETIC_PCS]
phen = phen.merge(
    pca[["f.eid", "genotype_array"] + pca_cols].drop_duplicates("f.eid"),
    on="f.eid", how="inner",
)
phen[pca_cols] = phen[pca_cols].apply(pd.to_numeric, errors="coerce")

# Assessment centres at baseline (instance 0) and imaging visit (instance 2)
phen["Assessment_centre_0_grouped"] = group_centres(phen["Assessment_centre_0"], RARE_AC0)
phen["Assessment_centre_2_grouped"] = group_centres(phen["Assessment_centre_2"], RARE_AC2)

ac0_dummies = pd.get_dummies(
    phen["Assessment_centre_0_grouped"],
    prefix="AC0", drop_first=True, dummy_na=True, dtype=float,
)
ac2_dummies = pd.get_dummies(
    phen["Assessment_centre_2_grouped"],
    prefix="AC2", drop_first=True, dummy_na=True, dtype=float,
)
phen = pd.concat([phen, ac0_dummies, ac2_dummies], axis=1)
ac_dummy_cols = ac0_dummies.columns.tolist() + ac2_dummies.columns.tolist()

# Global imaging-derived phenotypes
idp = pd.read_csv(IDP_FILE, dtype={"f.eid": str})
idp = idp[["f.eid"] + IDP_COLS].drop_duplicates("f.eid")
phen = phen.merge(idp, on="f.eid", how="left")

# Numeric conversion of covariates
for c in ["Age", "Sex", "genotype_array"] + IDP_COLS:
    phen[c] = pd.to_numeric(phen[c], errors="coerce").astype(float)


# ============================================================
# 2) Proteomics (long format: one row per participant x protein)
# ============================================================

prot = pd.read_csv(PROT_LONG_FILE, dtype={"eid": str})
prot = prot.rename(columns={"eid": "f.eid"})
prot["NPX_raw"] = pd.to_numeric(prot["NPX_raw"], errors="coerce")

# Olink batch dummies
prot["olink_batch"] = prot["olink_batch"].astype("category")
prot = prot[~prot["olink_batch"].isin(EXCLUDED_OLINK_BATCHES)]
prot["olink_batch"] = prot["olink_batch"].cat.remove_unused_categories()
batch_dummies = pd.get_dummies(
    prot["olink_batch"], prefix="olink_batch", drop_first=True, dtype=float,
)
prot = pd.concat([prot, batch_dummies], axis=1)
batch_dummy_cols = batch_dummies.columns.tolist()

# Sample timing covariates
for c in ["sample_age_days", "blood_to_mri_days"]:
    if c not in prot.columns:
        raise KeyError(f"Column '{c}' not found in {PROT_LONG_FILE}")
    prot[c] = pd.to_numeric(prot[c], errors="coerce")


# ============================================================
# 3) Model specification
# ============================================================

base_covars = (
    ["Age", "Sex", "genotype_array"]
    + IDP_COLS
    + ac_dummy_cols
    + batch_dummy_cols
    + pca_cols
    + ["sample_age_days", "blood_to_mri_days"]
)
full_covars = TEST_VARS + base_covars
reduced_covars = list(base_covars)


# ============================================================
# 4) Genotype scores (long format: one row per participant x SNP)
# ============================================================

snp = pd.read_csv(SNP_FILE, dtype={"Sample_ID": str})


# ============================================================
# 5) Regression: per SNP score, per protein
# ============================================================

results = []

for snp_id in snp["SNP_rsid"].unique():
    print(f"Processing SNP: {snp_id}")

    s = snp[snp["SNP_rsid"] == snp_id].rename(columns={"Sample_ID": "f.eid"})
    m = s.merge(phen, on="f.eid", how="inner").merge(prot, on="f.eid", how="inner")
    if m.empty:
        continue

    for protein, df_sub in m.groupby("protein"):
        # Drop missing outcomes (-1 codes missing NPX) and missing covariates
        df_sub = df_sub.replace({"NPX_raw": {-1: np.nan}}).dropna(
            subset=["NPX_raw"] + full_covars
        )
        n = len(df_sub)
        if n < MIN_SAMPLES:
            continue

        y = pd.to_numeric(df_sub["NPX_raw"], errors="coerce").astype(float)
        Xf = sm.add_constant(df_sub[full_covars].apply(pd.to_numeric, errors="coerce")).astype(float)
        Xr = sm.add_constant(df_sub[reduced_covars].apply(pd.to_numeric, errors="coerce")).astype(float)

        mf = sm.OLS(y, Xf).fit()
        mr = sm.OLS(y, Xr).fit()
        F_stat, p_value, _ = mf.compare_f_test(mr)

        ypf = mf.predict(Xf)
        ypr = mr.predict(Xr)

        results.append({
            "SNP_rsid":          snp_id,
            "protein":           protein,
            "n_samples":         n,
            "F_stat":            F_stat,
            "p_value":           p_value,
            "beta_Prob_Class_1": mf.params.get("Prob_Class_1", np.nan),
            "beta_Prob_Class_2": mf.params.get("Prob_Class_2", np.nan),
            "se_Prob_Class_1":   mf.bse.get("Prob_Class_1", np.nan),
            "se_Prob_Class_2":   mf.bse.get("Prob_Class_2", np.nan),
            "R2_full":           mf.rsquared,
            "R2_reduced":        mr.rsquared,
            "RMSE_full":         mean_squared_error(y, ypf, squared=False),
            "RMSE_reduced":      mean_squared_error(y, ypr, squared=False),
            "MAE_full":          mean_absolute_error(y, ypf),
            "MAE_reduced":       mean_absolute_error(y, ypr),
        })


# ============================================================
# 6) Save results (annotated with Olink panel)
# ============================================================

results_df = pd.DataFrame(results)

panel_map = (
    prot[["protein", "panel_from_assay"]]
    .dropna(subset=["panel_from_assay"])
    .drop_duplicates(subset=["protein"])
)
results_df = results_df.merge(panel_map, on="protein", how="left")

os.makedirs(os.path.dirname(OUTPUT_FILE) or ".", exist_ok=True)
results_df.to_csv(OUTPUT_FILE, index=False)
