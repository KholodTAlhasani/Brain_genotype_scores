"""
Generate fully synthetic test data for proteomic_scores_associations.py.

SYNTHETIC DATA FOR TESTING ONLY; NOT DERIVED FROM UK BIOBANK.
Every value is drawn from a random number generator with a fixed seed; no real
participant data are used. Results will not match the paper.

Writes five CSV files in the layout the pipeline reads:

    test_data/brain_genotype_scores_with_rsid.csv   (long: participant x SNP)
    test_data/demographics.csv
    test_data/genetic_pca.csv
    test_data/imaging_idps.csv
    test_data/proteins_long.csv                     (long: participant x protein)

One true association is planted: protein PROT_03 depends on the brain-genotype
score of SNP SYN_SNP_2 through both class probabilities (P0 is the reference):

    NPX = B1 * Prob_Class_1 + B2 * Prob_Class_2 + covariate effects + noise

with B2 != 2 * B1 (not purely additive). All other SNP-protein pairs are null.

Usage:
    python make_test_data.py [--out-dir test_data]
"""

import argparse
import os

import numpy as np
import pandas as pd

SEED = 2026
N_PARTICIPANTS = 300
N_SNPS = 5
N_PROTEINS = 10
N_GENETIC_PCS = 10

# Planted association
PLANTED_SNP = "SYN_SNP_2"
PLANTED_PROTEIN = "PROT_03"
B1, B2 = 1.2, 0.4          # effect of Prob_Class_1 and Prob_Class_2 (vs. class 0)

# Assessment-centre codes (UK Biobank coding scheme, used only as labels)
AC0_COMMON = [11001, 11005, 11007, 11008, 11009, 11010, 11011, 11013, 11016, 11021]
AC0_RARE = [11002, 11004]          # merged into "Other" by the pipeline
AC2_IMAGING = [11025, 11026, 11027, 11028]

OLINK_PANELS = ["Cardiometabolic", "Inflammation", "Neurology", "Oncology"]


def main(out_dir):
    rng = np.random.default_rng(SEED)
    n = N_PARTICIPANTS
    eids = [f"SYN{i:05d}" for i in range(1, n + 1)]

    # ------------------------------------------------------------------
    # demographics.csv: f.eid, Age, Sex, Assessment_centre_0, Assessment_centre_2
    # ------------------------------------------------------------------
    age = np.round(rng.uniform(47, 80, n), 1)
    sex = rng.integers(0, 2, n)                                   # 0 = female, 1 = male
    p_ac0 = np.r_[np.full(len(AC0_COMMON), 0.96 / len(AC0_COMMON)),
                  np.full(len(AC0_RARE), 0.04 / len(AC0_RARE))]
    ac0 = rng.choice(AC0_COMMON + AC0_RARE, size=n, p=p_ac0)
    ac2 = rng.choice(AC2_IMAGING, size=n, p=[0.4, 0.2, 0.3, 0.1])
    demo = pd.DataFrame({
        "f.eid": eids,
        "Age": age,
        "Sex": sex,
        "Assessment_centre_0": ac0,
        "Assessment_centre_2": ac2,
    })

    # ------------------------------------------------------------------
    # genetic_pca.csv: f.eid, genotype_array, f.22009.0.1 ... f.22009.0.10
    # ------------------------------------------------------------------
    pca = pd.DataFrame({"f.eid": eids,
                        "genotype_array": (rng.random(n) < 0.1).astype(int)})  # 0/1
    for k in range(1, N_GENETIC_PCS + 1):
        pca[f"f.22009.0.{k}"] = np.round(rng.normal(0, 10 / k, n), 4)

    # ------------------------------------------------------------------
    # imaging_idps.csv: f.eid + three global volumes (mm^3)
    # ------------------------------------------------------------------
    head = rng.normal(1.45e6, 0.10e6, n) + 0.08e6 * sex
    brain = 0.78 * head - 3000 * (age - 63) + rng.normal(0, 0.04e6, n)
    vent = np.exp(rng.normal(np.log(3.2e4), 0.45, n) + 0.02 * (age - 63))
    vent[rng.random(n) < 0.01] = np.nan                           # a few missing values
    idp = pd.DataFrame({
        "f.eid": eids,
        "head_volume": np.round(head, 0),
        "Volume_ventricul_cerebrospinal_fluid": np.round(vent, 0),
        "Brain_volume_gray_white_matter": np.round(brain, 0),
    })

    # ------------------------------------------------------------------
    # brain_genotype_scores_with_rsid.csv (long):
    #   Sample_ID, SNP_rsid, Prob_Class_0, Prob_Class_1, Prob_Class_2, genotype
    # Pipeline reads Sample_ID, SNP_rsid, Prob_Class_1, Prob_Class_2.
    # genotype follows the paper's class coding: 0 = two minor alleles,
    # 1 = heterozygous, 2 = two major alleles.
    # Probabilities are Dirichlet draws concentrated on the observed class.
    # ------------------------------------------------------------------
    snp_rows = []
    probs = {}
    for j in range(1, N_SNPS + 1):
        snp_id = f"SYN_SNP_{j}"
        maf = rng.uniform(0.2, 0.4)
        n_major = rng.binomial(2, 1 - maf, n)                     # genotype class 0/1/2
        alpha = 1.0 + 3.0 * np.eye(3)[n_major]
        p = np.vstack([rng.dirichlet(a) for a in alpha])
        p1 = np.round(p[:, 1], 6)
        p2 = np.round(p[:, 2], 6)
        p0 = np.round(1.0 - p1 - p2, 6)                           # rows sum to 1
        probs[snp_id] = (p1, p2)
        snp_rows.append(pd.DataFrame({
            "Sample_ID": eids,
            "SNP_rsid": snp_id,
            "Prob_Class_0": p0,
            "Prob_Class_1": p1,
            "Prob_Class_2": p2,
            "genotype": n_major,
        }))
    scores = pd.concat(snp_rows, ignore_index=True)

    # ------------------------------------------------------------------
    # proteins_long.csv (long):
    #   eid, protein, NPX_raw, olink_batch, sample_age_days, blood_to_mri_days,
    #   panel_from_assay
    # Per-participant sample covariates are repeated on every protein row.
    # Batches 0 (pilot) and 7 (COVID-19) are dropped by the pipeline.
    # NPX_raw == -1 codes a missing value.
    # ------------------------------------------------------------------
    batch = rng.choice([0, 1, 2, 3, 4, 5, 6, 7], size=n,
                       p=[0.02, 0.19, 0.19, 0.19, 0.19, 0.10, 0.10, 0.02])
    sample_age_days = rng.integers(4300, 5600, n)
    blood_to_mri_days = rng.integers(1800, 4400, n)

    prot_rows = []
    for k in range(1, N_PROTEINS + 1):
        protein = f"PROT_{k:02d}"
        mean = rng.uniform(0, 4)
        npx = (mean
               + 0.015 * (age - 63)                               # mild covariate effects
               + 0.15 * sex
               + 0.05 * (batch - 3)
               + rng.normal(0, 0.8, n))
        if protein == PLANTED_PROTEIN:
            p1, p2 = probs[PLANTED_SNP]
            npx = npx + B1 * p1 + B2 * p2
        npx = np.round(npx, 4)
        npx[rng.random(n) < 0.01] = -1                            # missing-value code
        prot_rows.append(pd.DataFrame({
            "eid": eids,
            "protein": protein,
            "NPX_raw": npx,
            "olink_batch": batch,
            "sample_age_days": sample_age_days,
            "blood_to_mri_days": blood_to_mri_days,
            "panel_from_assay": OLINK_PANELS[(k - 1) % len(OLINK_PANELS)],
        }))
    prot = pd.concat(prot_rows, ignore_index=True)

    os.makedirs(out_dir, exist_ok=True)
    scores.to_csv(os.path.join(out_dir, "brain_genotype_scores_with_rsid.csv"), index=False)
    demo.to_csv(os.path.join(out_dir, "demographics.csv"), index=False)
    pca.to_csv(os.path.join(out_dir, "genetic_pca.csv"), index=False)
    idp.to_csv(os.path.join(out_dir, "imaging_idps.csv"), index=False)
    prot.to_csv(os.path.join(out_dir, "proteins_long.csv"), index=False)
    print(f"Synthetic test data written to {out_dir}/ "
          f"({n} participants, {N_SNPS} SNPs, {N_PROTEINS} proteins; seed {SEED})")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    ap.add_argument("--out-dir", default="test_data")
    main(ap.parse_args().out_dir)
