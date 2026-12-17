# Dataset access

**IBM HR Analytics Employee Attrition & Performance** (Kaggle)
https://www.kaggle.com/datasets/pavansubhasht/ibm-hr-analytics-attrition-dataset

## Option A: download manually
1. Sign in to Kaggle and open the link above.
2. Click **Download** and unzip it.
3. Put `WA_Fn-UseC_-HR-Employee-Attrition.csv` in this `data/` folder.

## Option B: Kaggle API
```bash
pip install kaggle
# put your kaggle.json in ~/.kaggle/ (never commit it)
kaggle datasets download -d pavansubhasht/ibm-hr-analytics-attrition-dataset -p data --unzip
```

Expected file: `data/WA_Fn-UseC_-HR-Employee-Attrition.csv` (1,470 rows × 35 columns).

The CSV and the generated `data/processed/` folder are excluded by `.gitignore` and are not uploaded to GitHub.

Note: this is a fictional dataset created by IBM data scientists, so findings may not generalize to real organizations.
