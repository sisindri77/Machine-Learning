# 23. Sisindri Sareddu · ChatGPT lane

Run with Python 3.12 from this directory.

```sh
python3.12 -m venv .venv
source .venv/bin/activate
python3 -m pip install -r requirements.txt
python3 main.py
```

The workbook stays at `../data/MLNN_assignment_data_2026A.xlsx` with its `Data` sheet intact. The script writes `results_summary.json` and twelve 300-DPI PNGs to `figures/`. It explicitly decodes 396 feature strings and 326 target strings, records all 157 raw missing markers and removes eight exact duplicates before splitting.

## Experiment

The two stratified splits are 77/23 and 63/37 with seed 289. Ages outside 18–100 are masked. Mask Glucose, BloodPressure and BMI zeros and invalid ages, retain raw SkinThickness and Insulin zeros with flags, divide the eight clinical columns by training-fold standard deviations without centering, preserving exact recorded zeros, then apply five-neighbour KNN. Unscaled binary flags enter KNN alongside the standardized clinical inputs. The script filters only the sklearn extmath matrix-multiplication RuntimeWarning family for KNN. An unfiltered check on the first holdout emitted that warning family, but the transformed values were finite and the recorded zeros remained exactly zero.

Random Forest and XGBoost use default estimator settings apart from reproducibility and serial execution controls. The tuned models use 30 sampled candidates per model over five shuffled stratified folds. Selection uses Average precision. Each score block leads with `pr_auc` and `mcc`. Average precision is the PR-AUC implementation. Hard-label metrics, including specificity, use each estimator’s default decision rule. CV summaries retain five individual fold scores, their mean and population standard deviation. The tuned summary indexes those scores at the winning search row. The gap is mean validation CV minus outer-test score.

The RdPu EDA charts use a separate observed descriptive copy. Training-size curves compare mean training and validation performance over three sizes across the same five inner folds, with one standard deviation bands. They reuse the selected hyperparameters, so these curves are diagnostics rather than independent performance estimates. The separate tree-round convergence figure shows the Random Forest validation selection score at each tree count and the XGBoost validation log loss at each boosting round. Both are computed from fixed model prefixes fitted on the full training part of each inner fold. The lighter lines show individual folds and the darker line shows the mean. The JSON includes both scores and log loss, fold traces, means and population standard deviations, without using the outer test set. Both holdouts are drawn from the same workbook and are not independent replications.

Confusion-cell profiles compare observed feature means without using imputed values. Each mean carries its observed denominator `n_obs`, and an empty denominator gives a null mean. SkinThickness and Insulin zeros remain included in subgroup means and `n_obs`. The JSON also reports the zero count and nonzero denominator for each of these two features, so a mean that includes recorded zeros cannot be mistaken for a mean over nonzero measurements. Treat group means as descriptions, not explanations of why individual predictions failed. Native feature importances are model-specific and are not causal.
