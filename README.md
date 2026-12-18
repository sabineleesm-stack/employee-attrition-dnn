# Employee Attrition Prediction with Deep Neural Networks — Reproduction & Extension

Machine Learning Final Project (individual) · CICCC Data Science · December 2026
Author: Sabine (Sun-Min) Lee · Student ID 2025016839

## Project overview
This project reproduces the deep neural network approach of Al-Darraji et al. (2021) for predicting employee attrition on the IBM HR Analytics dataset, then extends it with an independent contribution focused on evaluating and improving detection of the minority class (employees who leave).

**Research paper**
Al-Darraji, S., Honi, D. G., Fallucchi, F., Abdulsada, A. I., Giuliano, R., & Abdulmalik, H. A. (2021). *Employee Attrition Prediction Using Deep Neural Networks.* Computers, 10(11), 141. https://doi.org/10.3390/computers10110141

**Dataset**
IBM HR Analytics Employee Attrition & Performance (Kaggle). 1,470 employees, 35 columns, binary target `Attrition`. See [`data/README.md`](data/README.md) for download instructions. The raw data is not committed to this repository.

## Repository structure
```
├── README.md
├── requirements.txt
├── data/
│   └── README.md                     # how to download the dataset
├── src/
│   └── utils.py                      # shared preprocessing, paper DNN, evaluation
├── notebooks/
│   ├── 01_eda_and_split.ipynb        # EDA, train/val/test split, chi-square ranking
│   ├── 02_baseline_reproduction.ipynb  # paper's DNN (original data and ADASYN)
│   └── 03_extension.ipynb            # individual contribution and final comparison
└── results/
    ├── figures/                      # saved plots
    └── *.csv                         # metric tables
```

## How to run
```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
# put the CSV in data/ (see data/README.md), then:
jupyter notebook
```
Run the notebooks in order (01 → 02 → 03), from inside the `notebooks/` folder. Notebook 02 takes about 2 minutes and notebook 03 about 3 minutes on a laptop CPU.

## Method summary
- **Split:** stratified 70 / 15 / 15 train / validation / test (`random_state=42`). The split happens before any preprocessing is fitted to prevent data leakage.
- **Baseline (paper):** one-hot encoding + min-max scaling; DNN with 7 hidden layers × 100 softplus units, sigmoid output, binary cross-entropy, Adam (learning rate 0.01). Experiment 1 uses the original data; Experiment 2 adds ADASYN oversampling (training set only).
- **Extension:** validation search over architecture (paper vs. smaller 64-32 ReLU network), learning rate (0.01 vs. 0.001) and imbalance handling (none / ADASYN / class weights) with early stopping; decision-threshold tuning on validation; comparison with logistic regression.
- **Evaluation:** accuracy plus precision, recall and F1 for the attrition class, and ROC AUC. Neural network results are reported as mean ± standard deviation over 5 random seeds. The test set is never used to make a choice; it only reports final scores.

## Results
Test set (221 employees, 36 leavers). DNN values are the mean ± standard deviation over 5 seeds.

| Model | Accuracy | Recall (Yes) | F1 (Yes) | ROC AUC |
|---|---|---|---|---|
| Always "No" (reference) | 0.837 | 0.000 | 0.000 | 0.500 |
| Exp 1: paper DNN, original data | 0.860 ± 0.029 | 0.494 ± 0.283 | 0.481 ± 0.272 | 0.753 ± 0.148 |
| Exp 2: paper DNN + ADASYN (train only) | 0.837 ± 0.020 | 0.544 ± 0.097 | 0.519 ± 0.070 | 0.800 ± 0.042 |
| Proposed DNN, tuned threshold | 0.847 ± 0.006 | 0.578 ± 0.060 | 0.551 ± 0.020 | 0.818 ± 0.012 |
| Logistic regression, tuned threshold | 0.814 | 0.694 | 0.549 | 0.838 |

- The reproduced accuracy is below the paper's (0.9116 / 0.9416).
- The proposed DNN (2 hidden layers, learning rate 0.01, ADASYN, early stopping, threshold tuned on validation) improves attrition-class F1 and is about 14 times more stable across seeds than the paper's model.
- Logistic regression performs about as well as the DNN on this small dataset.

Full results: `results/final_comparison.csv`, `results/figures/09_final_comparison.png`.

## Deviations from the paper
- The paper uses a 70/30 train/test split. This project uses a 70/15/15 train/validation/test split, as the course requires a separate validation set.
- One-hot encoding produces 51 input features; the paper reports 53.
- The paper does not report epochs or batch size; this project uses 50 epochs and a batch size of 32 for the baseline.
- ADASYN is applied to the training set only, to avoid synthetic samples leaking into evaluation data.
- Results are averaged over 5 random seeds; the paper reports single values.

## Acknowledgements
- Dataset: IBM HR Analytics Employee Attrition & Performance, published on Kaggle.
- AI assistance: Claude (Anthropic) helped with project planning, paper search, notebook scaffolding and drafting the report. All code was reviewed, run and understood by the author, and all reported results come from the author's own runs.
