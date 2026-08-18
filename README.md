# AquaSense AI 💧

AI-powered water potability predictor and visual contamination checker — built for the **AI in Chemistry** track (Science for Society / Sustainable & Smarter Tomorrow theme).

**Live demo:** _add your GitHub Pages link here after deploying, e.g. `https://YOUR_USERNAME.github.io/aquasense-ai/`_

## What it does

Four AI modules running entirely client-side, no server or API calls:

1. **Sensor Reading Input** — 9 adjustable sliders (pH, turbidity, TDS, hardness, chloramines, sulfate, conductivity, organic carbon, trihalomethanes)
2. **Pollutant Level Prediction** — regression model estimating a 0–100 pollution index (R² = 0.83)
3. **Safe / Unsafe Classifier** — binary potability prediction (Logistic Regression: 81.2% accuracy, F1 = 0.858; Random Forest: 86.0% accuracy)
4. **Visual Contamination Check** — upload a water sample photo; real pixel-level RGB/turbidity analysis flags likely contamination

The logistic regression model's trained weights (scaler mean/scale, coefficients, intercept) are embedded directly in `index.html`, so predictions run live in the browser with no backend.

## Files

| File | Purpose |
|---|---|
| `index.html` | The full interactive demo — this is what GitHub Pages serves |
| `generate_dataset.py` | Generates the synthetic training dataset from WHO/BIS drinking-water limits |
| `train_model.py` | Trains the classifier + regressor and exports weights for the browser demo |
| `water_quality_dataset.csv` | The generated dataset (2,500 rows) |

## Running the training pipeline locally

```bash
pip install pandas numpy scikit-learn
python generate_dataset.py   # regenerates water_quality_dataset.csv
python train_model.py        # retrains and prints metrics + model_export.json
```

If you retrain, copy the new values from `model_export.json` into the `MODEL` object near the top of the `<script>` block in `index.html` to update the live demo.

## Deploying

This repo is set up for **GitHub Pages**, serving `index.html` from the root of the `main` branch. See the deployment steps in the PR/setup instructions, or just enable Pages in **Settings → Pages → Deploy from a branch → main / (root)**.

## Data grounding

Potability labels are derived from a weighted-violation rule based on WHO / BIS (Bureau of Indian Standards) drinking water limits — see `generate_dataset.py` for the exact thresholds and scoring.
