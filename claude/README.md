# Diabetes classification (Claude lane)

Random Forest and XGBoost for the diabetes outcome in `MLNN_assignment_data_2026A.xlsx`.

## How to run

```bash
pip install -r requirements.txt
python3 main.py
```

Run the script from this folder. It reads `../data/MLNN_assignment_data_2026A.xlsx` (sheet `Data`), and a full run takes about 3 minutes on a laptop.

## What the script does

1. **Recovers the data.** Text numbers (units such as mg/dL, mmHg and kg/m2, comma decimals, quoted values, the word "zero") are turned into numbers. Every outcome spelling is mapped to 0/1. Missing markers (`?`, `missing`, `-999`, blanks) become NaN. Exact duplicate rows are dropped.
2. **Draws the EDA figures** in the `RdPu` palette:
   - a class bar with the negative to positive ratio
   - an ECDF grid by outcome
   - a Spearman heatmap
   - positive rate by Age and BMI quartile
3. **Splits the data.** Two stratified splits, 77/23 and 63/37, both with seed 289.
4. **Preprocesses inside the pipeline.** These steps are fitted on training data only:
   - Glucose, BloodPressure and BMI zeros and ages outside 18 to 100 become NaN.
   - SkinThickness and Insulin zeros are kept as recorded. Each of these columns gets a binary `*_zero_flag`.
   - Features are standardised, then gaps are filled by 5 nearest neighbours.
5. **Trains the models.** Random Forest and XGBoost are trained with default settings. They are then tuned by randomised search: 30 candidates, 5 stratified folds, refit on PR-AUC, with MCC tracked alongside.
6. **Evaluates on the test split.** The full metric set is computed: PR-AUC, MCC, ROC-AUC, F1, F2, recall, precision, balanced accuracy, accuracy and specificity. The run also produces:
   - confusion matrices
   - convergence curves
   - learning curves
   - feature importances
   - a false negative vs false positive comparison

## Outputs

- `figures/`: 4 EDA PNGs and 5 model PNGs, all at 300 dpi.
- `results_summary.json` contains:
  - recovery counts
  - split sizes
  - best parameters
  - the winning candidate's cross-validation mean, std and fold scores
  - test metrics and confusion counts
  - named importances
  - curves
  - TP/TN/FP/FN feature means over observed values only, each with its `n_obs` denominator

Because SkinThickness and Insulin zeros stay in the model, the error profiles also report their means with zeros included. Each of those means comes with its own denominator and the number of zeros counted.

## Fixes after testing

The audit found two defects in this lane. Both are fixed, and every output was regenerated.

- **BMI parsing (critical).** The parser removed letters but kept the `2` from `kg/m2`, so 58 BMI cells were read wrongly (28.1 became 28.12). The whole unit suffix (`mg/dL`, `mmHg`, `kg/m2`) is now removed before conversion. An independent openpyxl parse of all 6,208 feature cells now matches exactly. The counts are unchanged: 722 recovered cells, 157 missing markers and 8 duplicates, leaving 768 rows.
- **Recorded zeros at the model input (major).** Previously the whole input matrix, including SkinThickness, Insulin and the zero flags, was standardised before the KNN step, so recorded zeros and flags no longer reached the model as 0 and 0/1. Now the scaler is used only to measure KNN distances. Imputed values are converted back to original units and fill only the missing cells. Every observed value goes to the model unchanged, so recorded SkinThickness and Insulin zeros stay exactly 0 and the `*_zero_flag` columns stay binary. The scaler and imputer are still fitted on training rows only.

Because the inputs changed, the metrics differ from the first run. `results_summary.json` holds the new values.
