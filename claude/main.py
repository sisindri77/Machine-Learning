"""Diabetes classification pipeline (Sisindri Sareddu, Claude lane).

Run from this folder with ``python3 main.py``. The script:

1. Loads ``../data/MLNN_assignment_data_2026A.xlsx`` (sheet ``Data``) and
   recovers every text-formatted number (units, comma decimals, quotes,
   the word "zero") plus every spelling of the outcome label.
2. Drops exact duplicate rows and draws four EDA figures (RdPu palette).
3. Builds stratified 77/23 and 63/37 splits with seed 289.
4. After splitting, inside a scikit-learn pipeline fitted on training data
   only: zero Glucose / BloodPressure / BMI and impossible ages become NaN
   and are filled by 5 nearest neighbours (on standardised values), while
   SkinThickness and Insulin zeros are left as they are and receive binary
   zero flags.
5. Trains Random Forest and XGBoost with default settings and after a
   randomised search (30 candidates, 5 stratified folds, refit on PR-AUC).
6. Saves figures to ``figures/`` and all numbers to ``results_summary.json``.
"""

from __future__ import annotations

import json
import re
import warnings
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import seaborn as sns  # noqa: E402
from scipy.stats import randint, uniform  # noqa: E402
from sklearn.base import BaseEstimator, TransformerMixin, clone  # noqa: E402
from sklearn.ensemble import RandomForestClassifier  # noqa: E402
from sklearn.impute import KNNImputer  # noqa: E402
from sklearn.metrics import (  # noqa: E402
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    fbeta_score,
    log_loss,
    make_scorer,
    matthews_corrcoef,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import (  # noqa: E402
    RandomizedSearchCV,
    StratifiedKFold,
    learning_curve,
    train_test_split,
)
from sklearn.pipeline import Pipeline  # noqa: E402
from sklearn.preprocessing import StandardScaler  # noqa: E402
from xgboost import XGBClassifier  # noqa: E402

warnings.filterwarnings("ignore", category=UserWarning)
# numpy 2 on macOS Accelerate emits spurious matmul RuntimeWarnings inside
# the NaN-aware distance used by the KNN imputer; outputs stay finite.
warnings.filterwarnings("ignore", category=RuntimeWarning, module="sklearn.utils.extmath")

# --------------------------------------------------------------------------
# Configuration
# --------------------------------------------------------------------------
SEED = 289
SPLITS = {"split_77_23": 0.23, "split_63_37": 0.37}
DATA_PATH = Path("../data/MLNN_assignment_data_2026A.xlsx")
FIG_DIR = Path("figures")
RESULTS_PATH = Path("results_summary.json")
PALETTE = "RdPu"
N_ITER = 30
CV_FOLDS = 5

RENAME = {
    "Pregnancies": "Pregnancies",
    "glucose_level (mg/dL)": "Glucose",
    "Blood Pressure": "BloodPressure",
    "SKIN_THICKNESS": "SkinThickness",
    "Insulin (mu U/ml)": "Insulin",
    "BMI": "BMI",
    "Diabetes_Pedigree_Func": "DiabetesPedigreeFunction",
    "Age": "Age",
    "Outcome / Target": "Outcome",
}
FEATURES = [
    "Pregnancies", "Glucose", "BloodPressure", "SkinThickness",
    "Insulin", "BMI", "DiabetesPedigreeFunction", "Age",
]
ZERO_TO_NAN = ["Glucose", "BloodPressure", "BMI"]
ZERO_FLAGGED = ["SkinThickness", "Insulin"]
BIOLOGICAL = ["Glucose", "BloodPressure", "SkinThickness", "Insulin", "BMI"]
AGE_RANGE = (18, 100)

UNIT_SUFFIX = re.compile(r"\s*(mg/dl|mmhg|kg/m2)\s*$", re.IGNORECASE)
MISSING_MARKERS = {"", "?", "missing", "-999", "na", "nan", "none"}
POSITIVE_WORDS = {"1", "yes", "pos", "positive", "true"}
NEGATIVE_WORDS = {"0", "no", "neg", "negative", "false"}


# --------------------------------------------------------------------------
# 1. Loading and text recovery
# --------------------------------------------------------------------------
def classify_text_cell(text: str) -> str:
    """Return a short tag describing why a text cell needed parsing."""
    if text.lower() == "zero":
        return "zero_word"
    if text.startswith('"') and text.endswith('"'):
        return "quoted"
    if re.search(r"[a-zA-Z]", text):
        return "unit_suffix"
    if "," in text:
        return "comma_decimal"
    return "plain_text_number"


def parse_feature_cell(value):
    """Convert one raw feature cell to (float_or_nan, tag)."""
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return np.nan, "missing_marker"
    if not isinstance(value, str):
        return float(value), "numeric"
    text = value.strip()
    if text.lower() in MISSING_MARKERS:
        return np.nan, "missing_marker"
    tag = classify_text_cell(text)
    if tag == "zero_word":
        return 0.0, tag
    # Remove the whole unit first: deleting letters alone would keep the "2"
    # of "kg/m2" and turn 28.1 into 28.12.
    cleaned = UNIT_SUFFIX.sub("", text).strip().strip('"').strip()
    return float(cleaned.replace(",", ".")), tag


def parse_outcome_cell(value):
    """Map any outcome spelling to 0/1; returns (label, spelling_or_None)."""
    if not isinstance(value, str):
        return int(value), None
    token = value.strip().lower()
    if token in POSITIVE_WORDS:
        return 1, value
    if token in NEGATIVE_WORDS:
        return 0, value
    raise ValueError(f"Unrecognised outcome label: {value!r}")


def load_and_recover(path: Path):
    raw = pd.read_excel(path, sheet_name="Data", header=1)
    raw.columns = [RENAME[c.strip()] for c in raw.columns]

    clean = pd.DataFrame(index=raw.index)
    audit = {
        "rows_loaded": int(len(raw)),
        "recovered_feature_cells_by_column": {},
        "recovered_feature_cells_by_type": {},
        "missing_markers_by_column": {},
    }
    for col in FEATURES:
        parsed = raw[col].map(parse_feature_cell)
        clean[col] = parsed.map(lambda pair: pair[0]).astype(float)
        tags = parsed.map(lambda pair: pair[1])
        recovered = tags[~tags.isin(["numeric", "missing_marker"])]
        audit["recovered_feature_cells_by_column"][col] = int(len(recovered))
        for tag, count in recovered.value_counts().items():
            bucket = audit["recovered_feature_cells_by_type"]
            bucket[tag] = bucket.get(tag, 0) + int(count)
        audit["missing_markers_by_column"][col] = int((tags == "missing_marker").sum())

    outcome = raw["Outcome"].map(parse_outcome_cell)
    clean["Outcome"] = outcome.map(lambda pair: pair[0]).astype(int)
    spellings = outcome.map(lambda pair: pair[1]).dropna()

    audit["recovered_feature_cells_total"] = int(
        sum(audit["recovered_feature_cells_by_column"].values()))
    audit["recovered_outcome_text_cells"] = int(len(spellings))
    audit["outcome_text_spellings"] = {
        repr(k): int(v) for k, v in spellings.value_counts().items()}
    audit["outcome_distinct_text_spellings"] = int(spellings.nunique())
    audit["recovered_cells_total"] = (
        audit["recovered_feature_cells_total"] + audit["recovered_outcome_text_cells"])
    audit["missing_markers_total"] = int(
        sum(audit["missing_markers_by_column"].values()))

    duplicate_mask = clean.duplicated(keep="first")
    audit["exact_duplicates_removed"] = int(duplicate_mask.sum())
    clean = clean.loc[~duplicate_mask].reset_index(drop=True)
    audit["rows_after_dedup"] = int(len(clean))
    audit["zeros_after_recovery"] = {c: int((clean[c] == 0).sum()) for c in BIOLOGICAL}
    audit["impossible_ages"] = clean.loc[
        (clean["Age"] < AGE_RANGE[0]) | (clean["Age"] > AGE_RANGE[1]), "Age"
    ].tolist()
    audit["class_counts"] = {str(k): int(v) for k, v in clean["Outcome"].value_counts().items()}
    return clean, audit


# --------------------------------------------------------------------------
# 2. Exploratory figures (RdPu)
# --------------------------------------------------------------------------
def eda_view(df: pd.DataFrame) -> pd.DataFrame:
    """Copy for plotting only: biological zeros and impossible ages hidden."""
    view = df.copy()
    for col in BIOLOGICAL:
        view.loc[view[col] == 0, col] = np.nan
    bad_age = (view["Age"] < AGE_RANGE[0]) | (view["Age"] > AGE_RANGE[1])
    view.loc[bad_age, "Age"] = np.nan
    return view


def save(fig, name: str):
    fig.tight_layout()
    fig.savefig(FIG_DIR / name, dpi=300)
    plt.close(fig)


def plot_class_bar(df: pd.DataFrame):
    counts = df["Outcome"].value_counts().sort_index()
    colours = sns.color_palette(PALETTE, 6)[2::3]
    fig, ax = plt.subplots(figsize=(6, 4.5))
    bars = ax.bar(["No diabetes (0)", "Diabetes (1)"], counts.values, color=colours,
                  edgecolor="black")
    for bar, n in zip(bars, counts.values):
        ax.text(bar.get_x() + bar.get_width() / 2, n + 5,
                f"{n} ({n / counts.sum():.1%})", ha="center")
    ratio = counts[0] / counts[1]
    ax.set_title(f"Class balance after cleaning (neg:pos ratio = {ratio:.2f}:1)")
    ax.set_ylabel("Number of patients")
    ax.set_ylim(0, counts.max() * 1.15)
    save(fig, "eda_01_class_bar_ratio.png")


def plot_ecdf_grid(view: pd.DataFrame):
    fig, axes = plt.subplots(2, 4, figsize=(16, 7.5))
    colours = sns.color_palette(PALETTE, 6)[2::3]
    for ax, col in zip(axes.ravel(), FEATURES):
        for label, colour in zip([0, 1], colours):
            values = np.sort(view.loc[view["Outcome"] == label, col].dropna())
            ax.step(values, np.arange(1, len(values) + 1) / len(values),
                    where="post", color=colour, lw=1.8,
                    label="Diabetes" if label else "No diabetes")
        ax.set_title(col)
        ax.set_ylabel("Cumulative share")
        ax.grid(alpha=0.3)
    axes[0, 0].legend()
    fig.suptitle("ECDF of each feature by outcome (zeros and impossible ages hidden)")
    save(fig, "eda_02_ecdf_grid.png")


def plot_spearman(view: pd.DataFrame):
    corr = view[FEATURES + ["Outcome"]].corr(method="spearman")
    fig, ax = plt.subplots(figsize=(9, 7.5))
    sns.heatmap(corr, annot=True, fmt=".2f", cmap=PALETTE, vmin=-0.2, vmax=1,
                square=True, ax=ax, cbar_kws={"label": "Spearman rho"})
    ax.set_title("Spearman rank correlation (pairwise complete observations)")
    save(fig, "eda_03_spearman_heatmap.png")


def plot_quartile_rates(view: pd.DataFrame):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), sharey=True)
    for ax, col, unit in zip(axes, ["Age", "BMI"], ["years", "kg/m2"]):
        sub = view[[col, "Outcome"]].dropna()
        bins = pd.qcut(sub[col], 4)
        rate = sub.groupby(bins, observed=True)["Outcome"].mean()
        labels = [f"Q{i + 1}\n{iv.left:.0f} to {iv.right:.0f}" for i, iv in enumerate(rate.index)]
        ax.bar(labels, rate.values, color=sns.color_palette(PALETTE, 4), edgecolor="black")
        for i, r in enumerate(rate.values):
            ax.text(i, r + 0.01, f"{r:.0%}", ha="center")
        ax.axhline(sub["Outcome"].mean(), ls="--", color="grey", label="overall rate")
        ax.set_title(f"Positive rate by {col} quartile ({unit})")
        ax.set_xlabel(f"{col} quartile")
        ax.legend()
    axes[0].set_ylabel("Share with diabetes")
    save(fig, "eda_04_age_bmi_quartile_positive_rate.png")


# --------------------------------------------------------------------------
# 3. Leakage-safe preprocessing (fitted after the split, inside the pipeline)
# --------------------------------------------------------------------------
class ClinicalMasker(BaseEstimator, TransformerMixin):
    """Turn impossible readings into NaN and add zero flags.

    Stateless: it holds no statistics learned from data, so it cannot leak.
    Glucose, BloodPressure and BMI zeros become NaN; ages outside
    18 to 100 become NaN; SkinThickness and Insulin keep their zeros and gain
    binary ``*_zero_flag`` columns.
    """

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        out = pd.DataFrame(X, columns=FEATURES).copy()
        for col in ZERO_TO_NAN:
            out.loc[out[col] == 0, col] = np.nan
        bad_age = (out["Age"] < AGE_RANGE[0]) | (out["Age"] > AGE_RANGE[1])
        out.loc[bad_age, "Age"] = np.nan
        for col in ZERO_FLAGGED:
            out[f"{col}_zero_flag"] = (out[col] == 0).astype(float)
        return out

    def get_feature_names_out(self, input_features=None):
        return np.array(FEATURES + [f"{c}_zero_flag" for c in ZERO_FLAGGED])


FEATURE_NAMES = list(ClinicalMasker().get_feature_names_out())


class ScaledKNNFill(BaseEstimator, TransformerMixin):
    """KNN imputation (k=5) on standardised values, returned in original units.

    The scaler and the KNN imputer are fitted on the training rows only and
    are used for the neighbour distance alone. Only cells that are missing
    receive an imputed value (converted back to original units); every
    observed cell, including the recorded SkinThickness and Insulin zeros,
    reaches the estimator unchanged, and the binary zero flags pass through
    untouched.
    """

    def __init__(self, n_neighbors=5):
        self.n_neighbors = n_neighbors

    def fit(self, X, y=None):
        values = pd.DataFrame(X, columns=FEATURE_NAMES)[FEATURES]
        self.scaler_ = StandardScaler().fit(values)
        self.knn_ = KNNImputer(n_neighbors=self.n_neighbors).fit(self.scaler_.transform(values))
        return self

    def transform(self, X):
        frame = pd.DataFrame(X, columns=FEATURE_NAMES).copy()
        values = frame[FEATURES]
        filled = self.scaler_.inverse_transform(self.knn_.transform(self.scaler_.transform(values)))
        filled = pd.DataFrame(filled, columns=FEATURES, index=frame.index)
        frame[FEATURES] = values.where(values.notna(), filled)
        return frame.to_numpy(dtype=float)

    def get_feature_names_out(self, input_features=None):
        return np.array(FEATURE_NAMES)


def build_pipeline(model) -> Pipeline:
    return Pipeline([
        ("mask", ClinicalMasker()),
        ("knn_fill", ScaledKNNFill(n_neighbors=5)),
        ("model", model),
    ])


def base_models():
    return {
        "random_forest": RandomForestClassifier(random_state=SEED, n_jobs=1),
        "xgboost": XGBClassifier(random_state=SEED, n_jobs=1, eval_metric="logloss",
                                 tree_method="hist"),
    }


SEARCH_SPACES = {
    "random_forest": {
        "model__n_estimators": randint(150, 600),
        "model__max_depth": [None, 4, 6, 8, 12],
        "model__min_samples_leaf": randint(1, 9),
        "model__min_samples_split": randint(2, 12),
        "model__max_features": ["sqrt", "log2", 0.5, 0.8],
        "model__class_weight": [None, "balanced", "balanced_subsample"],
    },
    "xgboost": {
        "model__n_estimators": randint(100, 500),
        "model__max_depth": randint(2, 7),
        "model__learning_rate": uniform(0.01, 0.19),
        "model__subsample": uniform(0.6, 0.4),
        "model__colsample_bytree": uniform(0.5, 0.5),
        "model__min_child_weight": randint(1, 8),
        "model__reg_lambda": uniform(0.5, 4.5),
        "model__scale_pos_weight": [1.0, 1.5, 1.9],
    },
}

SCORING = {
    "pr_auc": "average_precision",
    "mcc": make_scorer(matthews_corrcoef),
    "roc_auc": "roc_auc",
    "f1": "f1",
}


# --------------------------------------------------------------------------
# 4. Evaluation helpers
# --------------------------------------------------------------------------
def metric_suite(y_true, proba, threshold=0.5) -> dict:
    pred = (proba >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, pred, labels=[0, 1]).ravel()
    return {
        "pr_auc": float(average_precision_score(y_true, proba)),
        "mcc": float(matthews_corrcoef(y_true, pred)),
        "roc_auc": float(roc_auc_score(y_true, proba)),
        "f1": float(f1_score(y_true, pred, zero_division=0)),
        "f2": float(fbeta_score(y_true, pred, beta=2, zero_division=0)),
        "recall": float(recall_score(y_true, pred, zero_division=0)),
        "precision": float(precision_score(y_true, pred, zero_division=0)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, pred)),
        "accuracy": float(accuracy_score(y_true, pred)),
        "specificity": float(tn / (tn + fp)) if (tn + fp) else 0.0,
        "confusion": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
    }


def winning_cv(search) -> dict:
    idx = search.best_index_
    res = search.cv_results_
    folds = [float(res[f"split{k}_test_pr_auc"][idx]) for k in range(CV_FOLDS)]
    return {
        "refit_metric": "pr_auc",
        "best_index": int(idx),
        "mean": float(res["mean_test_pr_auc"][idx]),
        "std": float(res["std_test_pr_auc"][idx]),
        "fold_scores": folds,
        "mean_mcc_same_candidate": float(res["mean_test_mcc"][idx]),
        "std_mcc_same_candidate": float(res["std_test_mcc"][idx]),
    }


def named_importances(pipe: Pipeline) -> dict:
    values = pipe.named_steps["model"].feature_importances_
    pairs = sorted(zip(FEATURE_NAMES, values), key=lambda p: -p[1])
    return {name: float(v) for name, v in pairs}


def error_group_profiles(X_test: pd.DataFrame, y_test, pred) -> dict:
    """Observed-only feature means for TP/TN/FP/FN on the raw test rows.

    Masked view: biological zeros and impossible ages are excluded, so each
    mean uses only genuinely observed values and ``n_obs`` is its denominator.
    Because this lane keeps SkinThickness and Insulin zeros in the model,
    their unmasked means (zeros counted as real values) are also reported
    with their own denominators.
    """
    masked = X_test.copy()
    for col in BIOLOGICAL:
        masked.loc[masked[col] == 0, col] = np.nan
    bad_age = (masked["Age"] < AGE_RANGE[0]) | (masked["Age"] > AGE_RANGE[1])
    masked.loc[bad_age, "Age"] = np.nan

    y_arr = np.asarray(y_test)
    groups = {
        "TP": (y_arr == 1) & (pred == 1), "TN": (y_arr == 0) & (pred == 0),
        "FP": (y_arr == 0) & (pred == 1), "FN": (y_arr == 1) & (pred == 0),
    }
    out = {}
    for name, mask in groups.items():
        block = {"n_rows": int(mask.sum()), "masked_observed_only": {},
                 "unmasked_zero_kept": {}}
        for col in FEATURES:
            vals = masked.loc[mask, col].dropna()
            block["masked_observed_only"][col] = {
                "mean": float(vals.mean()) if len(vals) else None, "n_obs": int(len(vals))}
        for col in ZERO_FLAGGED:
            vals = X_test.loc[mask, col].dropna()
            block["unmasked_zero_kept"][col] = {
                "mean": float(vals.mean()) if len(vals) else None,
                "n_obs": int(len(vals)), "n_zero_included": int((vals == 0).sum())}
        out[name] = block
    return out


def convergence_curves(pipe: Pipeline, model_key: str, X_train, y_train) -> dict:
    """Train vs validation log loss as trees are added.

    A stratified 80/20 slice of the training split is held out, the
    preprocessing is refitted on the remaining 80% only, and the tuned
    model settings are replayed tree by tree.
    """
    X_fit, X_val, y_fit, y_val = train_test_split(
        X_train, y_train, test_size=0.2, stratify=y_train, random_state=SEED)
    prep = Pipeline(pipe.steps[:-1])
    prep = clone(prep).fit(X_fit, y_fit)
    A_fit, A_val = prep.transform(X_fit), prep.transform(X_val)
    params = pipe.named_steps["model"].get_params()

    if model_key == "xgboost":
        model = XGBClassifier(**{**params, "eval_metric": "logloss"})
        model.fit(A_fit, y_fit, eval_set=[(A_fit, y_fit), (A_val, y_val)], verbose=False)
        hist = model.evals_result()
        steps = list(range(1, len(hist["validation_0"]["logloss"]) + 1))
        return {"x_label": "boosting round", "steps": steps,
                "train_logloss": [float(v) for v in hist["validation_0"]["logloss"]],
                "validation_logloss": [float(v) for v in hist["validation_1"]["logloss"]]}

    total = params["n_estimators"]
    grid = sorted(set(list(range(10, total + 1, 20)) + [total]))
    model = RandomForestClassifier(**{**params, "warm_start": True})
    train_loss, val_loss = [], []
    for n_trees in grid:
        model.set_params(n_estimators=n_trees).fit(A_fit, y_fit)
        train_loss.append(float(log_loss(y_fit, np.clip(model.predict_proba(A_fit)[:, 1], 1e-6, 1 - 1e-6))))
        val_loss.append(float(log_loss(y_val, np.clip(model.predict_proba(A_val)[:, 1], 1e-6, 1 - 1e-6))))
    return {"x_label": "number of trees", "steps": grid,
            "train_logloss": train_loss, "validation_logloss": val_loss}


def training_size_curve(pipe: Pipeline, X_train, y_train) -> dict:
    sizes, train_sc, val_sc = learning_curve(
        clone(pipe), X_train, y_train, train_sizes=np.linspace(0.2, 1.0, 5),
        cv=StratifiedKFold(CV_FOLDS, shuffle=True, random_state=SEED),
        scoring="average_precision", n_jobs=1)
    return {"scoring": "pr_auc", "train_sizes": sizes.tolist(),
            "train_mean": train_sc.mean(axis=1).tolist(), "train_std": train_sc.std(axis=1).tolist(),
            "cv_mean": val_sc.mean(axis=1).tolist(), "cv_std": val_sc.std(axis=1).tolist()}


# --------------------------------------------------------------------------
# 5. Evaluation figures
# --------------------------------------------------------------------------
def plot_confusions(results: dict):
    fig, axes = plt.subplots(2, 4, figsize=(18, 8.5))
    cells = [(s, m, v) for s in SPLITS for m in ("random_forest", "xgboost")
             for v in ("default", "tuned")]
    for ax, (split, model, variant) in zip(axes.ravel(), cells):
        c = results[split][model][variant]["test_metrics"]["confusion"]
        mat = np.array([[c["tn"], c["fp"]], [c["fn"], c["tp"]]])
        sns.heatmap(mat, annot=True, fmt="d", cmap=PALETTE, cbar=False, ax=ax,
                    xticklabels=["Pred 0", "Pred 1"], yticklabels=["True 0", "True 1"])
        ax.set_title(f"{split}\n{model} ({variant})", fontsize=10)
    fig.suptitle("Test set confusion matrices")
    save(fig, "model_01_confusion_matrices.png")


def plot_convergence(results: dict):
    fig, axes = plt.subplots(2, 2, figsize=(13, 9))
    colours = sns.color_palette(PALETTE, 6)
    for row, split in enumerate(SPLITS):
        for col, model in enumerate(("random_forest", "xgboost")):
            cur = results[split][model]["tuned"]["convergence"]
            ax = axes[row, col]
            ax.plot(cur["steps"], cur["train_logloss"], color=colours[2], label="train (80% of train split)")
            ax.plot(cur["steps"], cur["validation_logloss"], color=colours[5], label="validation (20% of train split)")
            ax.set_title(f"{split}: tuned {model}")
            ax.set_xlabel(cur["x_label"])
            ax.set_ylabel("log loss")
            ax.grid(alpha=0.3)
            ax.legend()
    fig.suptitle("Convergence of the tuned models")
    save(fig, "model_02_convergence_curves.png")


def plot_learning_curves(results: dict):
    fig, axes = plt.subplots(2, 2, figsize=(13, 9), sharey=True)
    colours = sns.color_palette(PALETTE, 6)
    for row, split in enumerate(SPLITS):
        for col, model in enumerate(("random_forest", "xgboost")):
            cur = results[split][model]["tuned"]["learning_curve"]
            ax = axes[row, col]
            for key, colour, label in (("train", colours[2], "training"), ("cv", colours[5], "5 fold CV")):
                mean, std = np.array(cur[f"{key}_mean"]), np.array(cur[f"{key}_std"])
                ax.plot(cur["train_sizes"], mean, "o-", color=colour, label=label)
                ax.fill_between(cur["train_sizes"], mean - std, mean + std, color=colour, alpha=0.2)
            ax.set_title(f"{split}: tuned {model}")
            ax.set_xlabel("training rows")
            ax.set_ylabel("PR-AUC")
            ax.grid(alpha=0.3)
            ax.legend()
    fig.suptitle("Learning curves (PR-AUC against training set size)")
    save(fig, "model_03_learning_curves.png")


def plot_importances(results: dict):
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    for row, split in enumerate(SPLITS):
        for col, model in enumerate(("random_forest", "xgboost")):
            imp = pd.Series(results[split][model]["tuned"]["feature_importances"]).sort_values()
            ax = axes[row, col]
            ax.barh(imp.index, imp.values, color=sns.color_palette(PALETTE, len(imp)))
            ax.set_title(f"{split}: tuned {model}")
            ax.set_xlabel("importance (impurity / gain based)")
    fig.suptitle("Feature importances of the tuned models")
    save(fig, "model_04_feature_importances.png")


def plot_error_comparison(results: dict):
    rows = []
    for split in SPLITS:
        for model in ("random_forest", "xgboost"):
            for variant in ("default", "tuned"):
                c = results[split][model][variant]["test_metrics"]["confusion"]
                rows.append({"setting": f"{split}\n{model}\n{variant}",
                             "False negatives (missed diabetes)": c["fn"],
                             "False positives (false alarms)": c["fp"]})
    frame = pd.DataFrame(rows).set_index("setting")
    fig, ax = plt.subplots(figsize=(14, 5.5))
    frame.plot(kind="bar", ax=ax, color=sns.color_palette(PALETTE, 6)[2::3], edgecolor="black")
    ax.set_ylabel("count on the test set")
    ax.set_xlabel("")
    ax.set_title("Clinical error comparison: missed cases vs false alarms")
    plt.setp(ax.get_xticklabels(), rotation=0, fontsize=8)
    save(fig, "model_05_fn_vs_fp.png")


# --------------------------------------------------------------------------
# 6. Main experiment loop
# --------------------------------------------------------------------------
def run_split(df: pd.DataFrame, test_size: float) -> dict:
    X, y = df[FEATURES], df["Outcome"]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, stratify=y, random_state=SEED)
    split_out = {
        "test_size": test_size,
        "n_train": int(len(X_train)), "n_test": int(len(X_test)),
        "train_positive_rate": float(y_train.mean()), "test_positive_rate": float(y_test.mean()),
    }
    folds = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=SEED)

    for key, model in base_models().items():
        default_pipe = build_pipeline(clone(model)).fit(X_train, y_train)
        default_proba = default_pipe.predict_proba(X_test)[:, 1]

        search = RandomizedSearchCV(
            build_pipeline(clone(model)), SEARCH_SPACES[key], n_iter=N_ITER,
            scoring=SCORING, refit="pr_auc", cv=folds, random_state=SEED, n_jobs=1)
        search.fit(X_train, y_train)
        tuned = search.best_estimator_
        tuned_proba = tuned.predict_proba(X_test)[:, 1]
        tuned_pred = (tuned_proba >= 0.5).astype(int)

        split_out[key] = {
            "default": {"test_metrics": metric_suite(y_test, default_proba),
                        "feature_importances": named_importances(default_pipe)},
            "tuned": {
                "best_params": {k.replace("model__", ""): (v.item() if hasattr(v, "item") else v)
                                for k, v in search.best_params_.items()},
                "winning_candidate_cv": winning_cv(search),
                "test_metrics": metric_suite(y_test, tuned_proba),
                "feature_importances": named_importances(tuned),
                "error_group_profiles": error_group_profiles(X_test, y_test, tuned_pred),
                "convergence": convergence_curves(tuned, key, X_train, y_train),
                "learning_curve": training_size_curve(tuned, X_train, y_train),
            },
        }
        print(f"  {key:13s} default PR-AUC={split_out[key]['default']['test_metrics']['pr_auc']:.3f} "
              f"tuned PR-AUC={split_out[key]['tuned']['test_metrics']['pr_auc']:.3f} "
              f"MCC={split_out[key]['tuned']['test_metrics']['mcc']:.3f}")
    return split_out


def main():
    FIG_DIR.mkdir(exist_ok=True)
    df, audit = load_and_recover(DATA_PATH)
    print(f"Recovered {audit['recovered_cells_total']} text cells "
          f"({audit['recovered_feature_cells_total']} feature + "
          f"{audit['recovered_outcome_text_cells']} outcome), "
          f"{audit['missing_markers_total']} missing markers, "
          f"{audit['exact_duplicates_removed']} duplicates removed -> {len(df)} rows")

    view = eda_view(df)
    plot_class_bar(df)
    plot_ecdf_grid(view)
    plot_spearman(view)
    plot_quartile_rates(view)

    results = {}
    for name, test_size in SPLITS.items():
        print(f"Running {name}")
        results[name] = run_split(df, test_size)

    plot_confusions(results)
    plot_convergence(results)
    plot_learning_curves(results)
    plot_importances(results)
    plot_error_comparison(results)

    summary = {
        "student": "Sisindri Sareddu",
        "lane": "claude",
        "seed": SEED,
        "lead_metrics": ["pr_auc", "mcc"],
        "tuning": {"method": "randomised search", "n_iter": N_ITER,
                   "cv": f"{CV_FOLDS} fold stratified", "refit": "pr_auc"},
        "preprocessing": {
            "zero_to_nan": ZERO_TO_NAN,
            "impossible_age_rule": f"Age < {AGE_RANGE[0]} or > {AGE_RANGE[1]} -> NaN",
            "imputer": "KNN (k=5); distances on standardised clinical columns, imputed values "
                       "returned in original units; scaler and imputer fitted on training folds only",
            "estimator_inputs": "observed values unchanged (recorded SkinThickness/Insulin zeros stay "
                                "exactly 0), zero flags stay binary 0/1",
            "zero_kept_with_flags": [f"{c}_zero_flag" for c in ZERO_FLAGGED],
            "note": "SkinThickness and Insulin zeros stay in the model inputs; error profiles "
                    "report both masked (observed only) and unmasked denominators for them.",
        },
        "data_recovery": audit,
        "feature_names_after_preprocessing": FEATURE_NAMES,
        "splits": results,
        "figures": sorted(p.name for p in FIG_DIR.glob("*.png")),
    }
    RESULTS_PATH.write_text(json.dumps(summary, indent=2, default=str))
    print(f"Saved {len(summary['figures'])} figures and {RESULTS_PATH}")


if __name__ == "__main__":
    main()
