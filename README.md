# An Intelligent Clinical Decision-Support Framework for Biomarker-Based Stratification

Code for the paper's experiments: a two-stage decision support system for the follow-up of
patients with community-acquired pneumonia at risk of major adverse cardiovascular events
(MACE), based on the discretisation of fibroblast growth factor 23 (FGF-23).

## Method

FGF-23 is a little-studied biomarker for MACE, there is no established risk range for the
specific ELISA test, and cut-off points are known to vary between cohorts. The data are
high-dimensional with few patients. The system works in two stages around an FGF-23
cut-off γ, chosen from the cohort itself:

1. **Cut-off γ.** MACE risk increases with FGF-23 up to a point and then stays high. γ is
   read at the elbow of the observed MACE rate across FGF-23 deciles, for MACE at 30 days
   and at 1 year. The central value (260 RU/mL) and two sensitivity values (200 and 360
   RU/mL) are used.
2. **Stage 1: classification.** A classifier predicts from admission data whether FGF-23
   is high (> γ). High patients are referred to clinical follow-up.
3. **Stage 2: regression.** For patients classified as low, a regressor trained only on
   low patients predicts their FGF-23 value, to support the clinical decision.

Both stages compare Random Forest, XGBoost and ElasticNet with fixed hyperparameters (no
tuning), over 10 repeats of a stratified 80/20 train/test split, with all features and
with mutual-information feature selection.

## Repository structure

| Path | Content |
| --- | --- |
| `01_Preprocessing.ipynb` | Cleaning, leakage removal, encoding and KNN imputation; saves the imputed train/test splits |
| `02_Gamma_Selection.ipynb` | MACE risk across FGF-23 deciles and choice of γ |
| `03_Classification.ipynb` | Stage 1 with all features |
| `03a_Classification_FS.ipynb` | Stage 1 with feature selection |
| `04_Regression.ipynb` | Stage 2 and evaluation of the whole system, with all features |
| `04a_Regression_FS.ipynb` | Stage 2 and evaluation of the whole system, with feature selection |
| `src/nac_preprocessing.py` | Preprocessing logic used by the notebooks |
| `src/intro_risk_curve.py` | Motivation figure: P(MACE-30d \| FGF-23 > t) |
| `figures/` | Scripts that draw the paper's figures from the data and the results |
| `data/` | Input data (empty, see below) |
| `results/` | Metrics and predictions written by the notebooks (empty) |

## Data availability

The clinical data cannot be shared, so `data/` and `results/` are empty. The notebooks
expect the raw export at `data/NAC_BASE_259_COMPLETA.xlsx`; `01_Preprocessing` writes the
intermediate files to `data/outputs/`. The column names follow the schema of that export
and are listed in `src/nac_preprocessing.py`.

## Usage

```bash
pip install -r requirements.txt
```

Run the notebooks in order from the repository root: `01`, `02`, `03`, `03a`, `04`, `04a`
(`04` needs the predictions of `03`, and `04a` those of `03a`). Then, for the figures:

```bash
python -m src.intro_risk_curve
python figures/mace_by_deciles.py mace_by_deciles.pdf
python figures/confusion_matrices.py confusion_matrices.pdf
```
