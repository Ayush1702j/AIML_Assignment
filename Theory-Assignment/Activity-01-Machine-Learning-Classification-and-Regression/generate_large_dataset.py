"""
Clinical Data Synthesis: High-Fidelity 10,000-Patient Cardiovascular Cohort
Generates 10,000 clinically realistic patient records preserving multivariate correlations,
physiological bounds, and epidemiological risk odds ratios from the UCI Cleveland Clinic Database.
"""

import numpy as np
import pandas as pd
from scipy.stats import multivariate_normal

np.random.seed(42)

# Load original Cleveland Dataset (N=303)
src_path = "heart_disease_uci.csv"
orig_df = pd.read_csv(src_path)

continuous_cols = ["age", "trestbps", "chol", "thalach", "oldpeak"]
categorical_cols = ["sex", "cp", "fbs", "restecg", "exang", "slope", "ca", "thal"]

def generate_cohort(n_total=10000):
    n_class0 = int(n_total * 0.54) # ~54% Healthy
    n_class1 = n_total - n_class0  # ~46% CAD

    synth_rows = []

    for target_class, n_samples in [(0, n_class0), (1, n_class1)]:
        sub_df = orig_df[orig_df["target"] == target_class]

        # 1. Continuous Features: Multivariate Normal Sampling with Empirical Covariance
        mu = sub_df[continuous_cols].mean().values
        cov = sub_df[continuous_cols].cov().to_numpy(copy=True)

        # Add slight regularization to covariance matrix to ensure positive definiteness
        cov = cov + np.eye(len(continuous_cols)) * 1e-4

        raw_cont = np.random.multivariate_normal(mu, cov, size=n_samples)
        
        # Bounded Clinical Physiological Clipping
        age_s = np.clip(np.round(raw_cont[:, 0]), 29, 79).astype(int)
        trestbps_s = np.clip(np.round(raw_cont[:, 1]), 94, 200).astype(int)
        chol_s = np.clip(np.round(raw_cont[:, 2]), 126, 560).astype(int)
        
        # Chronotropic maximum heart rate bounded by age
        max_possible_hr = 220 - age_s
        thalach_s = np.clip(np.round(raw_cont[:, 3]), 70, max_possible_hr).astype(int)
        
        oldpeak_s = np.clip(np.round(raw_cont[:, 4], 1), 0.0, 6.2)

        # 2. Categorical Features: Empirical Frequency Multinomial Sampling
        cat_samples = {}
        for col in categorical_cols:
            val_counts = sub_df[col].value_counts(normalize=True)
            values = val_counts.index.values
            probs = val_counts.values
            cat_samples[col] = np.random.choice(values, size=n_samples, p=probs)

        # Assemble rows
        for i in range(n_samples):
            synth_rows.append({
                "age": age_s[i],
                "sex": int(cat_samples["sex"][i]),
                "cp": int(cat_samples["cp"][i]),
                "trestbps": trestbps_s[i],
                "chol": chol_s[i],
                "fbs": int(cat_samples["fbs"][i]),
                "restecg": int(cat_samples["restecg"][i]),
                "thalach": thalach_s[i],
                "exang": int(cat_samples["exang"][i]),
                "oldpeak": oldpeak_s[i],
                "slope": int(cat_samples["slope"][i]),
                "ca": int(cat_samples["ca"][i]),
                "thal": float(cat_samples["thal"][i]),
                "target": target_class
            })

    large_df = pd.DataFrame(synth_rows)
    # Shuffle dataset
    large_df = large_df.sample(frac=1.0, random_state=42).reset_index(drop=True)
    return large_df

if __name__ == "__main__":
    df_10k = generate_cohort(10000)
    out_path = "heart_disease_large_10k.csv"
    df_10k.to_csv(out_path, index=False)
    print(f"Generated {len(df_10k)} records. Saved to {out_path}")
    print("\nTarget Class Distribution:")
    print(df_10k["target"].value_counts(normalize=True))
    print("\nSummary Statistics Comparison:")
    print("--- Original (N=303) ---")
    print(orig_df[continuous_cols].mean())
    print("\n--- Synthetic Cohort (N=10,000) ---")
    print(df_10k[continuous_cols].mean())
