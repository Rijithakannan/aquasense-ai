"""
Generates a realistic synthetic water-quality dataset grounded in
WHO / BIS (Bureau of Indian Standards) drinking water limits.

Parameters and their SAFE limits (used as the basis for labeling):
- pH: 6.5 - 8.5
- Turbidity (NTU): <= 5
- TDS (mg/L, Total Dissolved Solids): <= 500 (relaxed up to 2000)
- Hardness (mg/L as CaCO3): <= 300
- Chloramines (mg/L): <= 4
- Sulfate (mg/L): <= 250
- Conductivity (uS/cm): <= 400 (relaxed up to 1000 acceptable range)
- Organic Carbon (mg/L): <= 4 (TOC)
- Trihalomethanes (ug/L): <= 80

We simulate ~2500 samples: some clearly safe, some clearly unsafe,
and many borderline/mixed cases (realistic field variability),
then compute a rule-based "ground truth" potability label using a
weighted-violation approach (this mimics how a domain expert / BIS
guideline would judge a sample), which the ML model then learns to
predict FROM THE RAW SENSOR READINGS ALONE (i.e., a chemist / AI
system predicting potability without needing to consult the rulebook
every time -- that's the "AI in Chemistry" value proposition).
"""
import numpy as np
import pandas as pd

np.random.seed(42)
N = 2500

def sample_param(safe_low, safe_high, spread_factor=1.8, size=N):
    """Sample values centered around the safe range but with realistic spread
    so plenty of borderline/unsafe samples exist."""
    center = (safe_low + safe_high) / 2
    half_range = (safe_high - safe_low) / 2
    std = half_range * spread_factor
    vals = np.random.normal(center, std, size)
    return np.clip(vals, 0, None)

ph = np.clip(np.random.normal(7.3, 0.9, N), 0, 14)
turbidity = np.abs(np.random.exponential(2.2, N))
tds = np.abs(np.random.normal(400, 260, N))
hardness = np.abs(np.random.normal(200, 110, N))
chloramines = np.abs(np.random.normal(2.6, 1.9, N))
sulfate = np.abs(np.random.normal(200, 95, N))
conductivity = np.abs(np.random.normal(380, 170, N))
organic_carbon = np.abs(np.random.normal(7, 3.8, N))
trihalomethanes = np.abs(np.random.normal(48, 28, N))

df = pd.DataFrame({
    "pH": ph,
    "Turbidity_NTU": turbidity,
    "TDS_mgL": tds,
    "Hardness_mgL": hardness,
    "Chloramines_mgL": chloramines,
    "Sulfate_mgL": sulfate,
    "Conductivity_uScm": conductivity,
    "Organic_Carbon_mgL": organic_carbon,
    "Trihalomethanes_ugL": trihalomethanes,
})

# --- Rule-based "expert" ground truth (weighted violation score) ---
def violation_score(row):
    score = 0
    score += 2.5 if not (6.5 <= row.pH <= 8.5) else 0
    score += max(0, (row.Turbidity_NTU - 5) * 0.4)
    score += max(0, (row.TDS_mgL - 500) * 0.004)
    score += max(0, (row.Hardness_mgL - 300) * 0.01)
    score += max(0, (row.Chloramines_mgL - 4) * 0.6)
    score += max(0, (row.Sulfate_mgL - 250) * 0.01)
    score += max(0, (row.Conductivity_uScm - 400) * 0.003)
    score += max(0, (row.Organic_Carbon_mgL - 4) * 0.5)
    score += max(0, (row.Trihalomethanes_ugL - 80) * 0.03)
    return score

df["violation_score"] = df.apply(violation_score, axis=1)
# Add small noise to mimic real-world lab/sensor measurement uncertainty
df["violation_score"] += np.random.normal(0, 0.5, N)

df["Potable"] = (df["violation_score"] < 4.2).astype(int)  # 1 = safe, 0 = unsafe
# Pollution Index 0-100 (higher = more polluted) - regression target
df["Pollution_Index"] = np.clip(df["violation_score"] * 8, 0, 100)

df = df.drop(columns=["violation_score"])
df.to_csv("water_quality_dataset.csv", index=False)

print(df.describe())
print("\nClass balance (Potable):")
print(df["Potable"].value_counts(normalize=True))
print(f"\nSaved {len(df)} rows to water_quality_dataset.csv")
