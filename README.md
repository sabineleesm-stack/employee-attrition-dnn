# Employee Attrition Prediction with Deep Neural Networks — Reproduction & Extension

Machine Learning Final Project (individual) · CICCC Data Science · December 2026
Author: Sunmin Lee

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
├── notebooks/
│   ├── 01_eda_and_split.ipynb        # EDA, train/val/test split, chi-square ranking
│   ├── 02_baseline_reproduction.ipynb  # (in progress) paper's DNN
│   └── 03_extension.ipynb            # (in progress) individual contribution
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
Run the notebooks in order (01 → 02 → 03), from inside the `notebooks/` folder.

## Method summary
- **Split:** stratified 70 / 15 / 15 train / validation / test (`random_state=42`). The split happens before any preprocessing is fitted to prevent data leakage.
- **Baseline (paper):** to be documented in notebook 02.
- **Extension:** to be documented in notebook 03.

## Results
To be added.

## Deviations from the paper
- The paper uses a 70/30 train/test split. This project uses a 70/15/15 train/validation/test split, as the course requires a separate validation set.
- More to be added as the reproduction proceeds.

## Acknowledgements
- Dataset: IBM HR Analytics Employee Attrition & Performance, published on Kaggle.
- AI assistance: Claude (Anthropic) helped with project planning, paper search and the initial notebook scaffolding. All code was reviewed, run and understood by the author, and all reported results come from the author's own runs.
