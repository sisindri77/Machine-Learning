"""Reproduce the ChatGPT-lane diabetes experiments from the supplied workbook."""

import json
import re
import tempfile
import warnings
from collections import Counter
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import ExtraTreesRegressor, RandomForestClassifier
from sklearn.experimental import enable_iterative_imputer  # noqa: F401
from sklearn.exceptions import ConvergenceWarning
from sklearn.impute import IterativeImputer, KNNImputer, SimpleImputer
from sklearn.metrics import (
    accuracy_score, average_precision_score, balanced_accuracy_score,
    confusion_matrix, f1_score, fbeta_score, log_loss, make_scorer, matthews_corrcoef,
    precision_score, recall_score, roc_auc_score,
)
from sklearn.model_selection import (
    GridSearchCV, RandomizedSearchCV, StratifiedKFold, cross_validate,
    train_test_split,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, PowerTransformer, StandardScaler
from xgboost import XGBClassifier
SEED = 289
SPLITS = {"77/23":0.23,"63/37":0.37}
PALETTE = "RdPu"
PRIMARY = "pr_auc"
SECONDARY = "mcc"
PRIMARY_LABEL = "Average precision"
DRAWS = 30
PREP_DESCRIPTION = (
    "Mask Glucose, BloodPressure and BMI zeros and invalid ages, retain raw SkinThickness and Insulin zeros with flags, divide the eight clinical columns by training-fold standard deviations without centering, preserving exact recorded zeros, then apply five-neighbour KNN. Unscaled binary flags enter KNN alongside the standardized clinical inputs."
)

ROOT = Path(__file__).resolve().parent
DATA = ROOT.parent / "data" / "MLNN_assignment_data_2026A.xlsx"
FIGURES = ROOT / "figures"
FEATURES = [
    "Pregnancies", "Glucose", "BloodPressure", "SkinThickness", "Insulin",
    "BMI", "DiabetesPedigreeFunction", "Age",
]
HEADERS = [
    "Pregnancies", "glucose_level (mg/dL)", "Blood Pressure", "SKIN_THICKNESS",
    "Insulin (mu U/ml)", "BMI", "Diabetes_Pedigree_Func", "Age", "Outcome / Target",
]
BIOLOGICAL = ["Glucose", "BloodPressure", "SkinThickness", "Insulin", "BMI"]
MASK_ZERO = (["Glucose", "BloodPressure", "BMI"])
FLAGS = (
    ["SkinThickness_zero_flag", "Insulin_zero_flag"]
)
MISSING = {"", "?", "n/a", "none", "null", "missing", "-999"}
TARGET = dict.fromkeys(("0", "negative", "neg", "no", "false"), 0) | dict.fromkeys(
    ("1", "positive", "pos", "yes", "true"), 1
)


def load_data():
    """Recover workbook cells explicitly and fail on an unrecognised token."""
    raw = pd.read_excel(DATA, sheet_name="Data", skiprows=1, dtype=object,
                        keep_default_na=False)
    assert raw.columns.str.strip().tolist() == HEADERS
    raw.columns = FEATURES + ["Outcome"]
    audit, recovered, spellings = {}, {}, Counter()
    for col in raw:
        counts, kinds, markers = Counter(recovered=0, missing=0), Counter(), Counter()
        values = []
        for cell in raw[col]:
            token = str(cell).strip().lower()
            if token in MISSING:
                counts["missing"] += 1
                markers[token] += 1
                values.append(np.nan)
                continue
            if isinstance(cell, str):
                counts["recovered"] += 1
                if col == "Outcome":
                    spellings[token] += 1
                    kinds["target_text"] += 1
                    cell = TARGET[token]
                else:
                    quote = token[:1] in {"'", '"'}
                    token = token.strip("\"'").strip()
                    unit = re.search(r"\s+(mg/dl|mmhg|kg/m2)$", token)
                    kinds["unit" if unit else "comma_decimal" if "," in token
                          else "quoted" if quote else "zero_word" if token == "zero"
                          else "numeric_text"] += 1
                    if unit:
                        token = token[:unit.start()]
                    cell = 0 if token == "zero" else token.replace(",", ".")
            values.append(float(cell))
        recovered[col] = values
        audit[col] = dict(counts, issue_types=dict(kinds), missing_markers=dict(markers))
        print(f"{col}: {audit[col]}", flush=True)
    parsed = pd.DataFrame(recovered)
    assert set(parsed.Outcome) == {0, 1}
    clean = parsed.drop_duplicates().reset_index(drop=True)
    n_recovered = sum(x["recovered"] for x in audit.values())
    n_missing = sum(x["missing"] for x in audit.values())
    assert (n_recovered, audit["Outcome"]["recovered"], len(spellings), n_missing) == (
        722, 326, 10, 157
    )
    assert (len(parsed), len(clean), int(clean.duplicated().sum())) == (776, 768, 0)
    report = {
        "rows_before": len(parsed), "rows_after": len(clean),
        "duplicates_removed": len(parsed) - len(clean),
        "duplicates_remaining": int(clean.duplicated().sum()),
        "total_recovered": n_recovered, "feature_recovered": n_recovered - 326,
        "target_recovered": audit["Outcome"]["recovered"], "target_spellings": dict(spellings),
        "total_missing": n_missing, "per_column": audit,
        "issue_types": dict(sum((Counter(a["issue_types"]) for a in audit.values()), Counter())),
        "raw_zero_counts_deduplicated": {c: int(clean[c].eq(0).sum()) for c in FEATURES},
        "impossible_age_values": clean.loc[~clean.Age.between(18, 100), "Age"].dropna().tolist(),
        "class_counts": clean.Outcome.astype(int).value_counts().sort_index().to_dict(),
    }
    return clean[FEATURES], clean.Outcome.astype(int), report


def mask_clinical(x):
    """Leave the input intact, and distinguish observed zeros from missing input."""
    out = x.copy()
    out[MASK_ZERO] = out[MASK_ZERO].mask(out[MASK_ZERO].eq(0))
    out["Age"] = out["Age"].where(out["Age"].between(18, 100))
    for name in ("SkinThickness", "Insulin"):
        out[f"{name}_zero_flag"] = x[name].eq(0).astype(float)
    return out


def masked_pipeline():
    return Pipeline([("clinical", FunctionTransformer(mask_clinical))])


def continuous_transform(transformer):
    return ColumnTransformer(
        [("clinical", transformer, FEATURES)], remainder="passthrough",
        verbose_feature_names_out=False,
    ).set_output(transform="pandas")


def model_pipeline(model, cache):
    steps = masked_pipeline().steps
    steps += [
        ("scale", continuous_transform(StandardScaler(with_mean=False))),
        ("impute", KNNImputer(n_neighbors=5).set_output(transform="pandas")),
    ]
    return Pipeline(steps + [("model", model)], memory=cache)


def save(fig, name):
    fig.savefig(FIGURES / (name + ".png"), dpi=300, facecolor="white", bbox_inches="tight")
    plt.close(fig)


def class_counts(y):
    return y.value_counts().reindex([0, 1], fill_value=0).to_dict()


def eda(x, y, splits, audit):
    # Only a stateless policy is applied to the descriptive copy, never used by a model.
    x_train = next(iter(splits.values()))[0]
    desc = masked_pipeline().fit(x_train).transform(x)[FEATURES]
    colors = sns.color_palette(PALETTE, 7)
    shades = [colors[2], colors[-1]]
    fig, ax = plt.subplots(figsize=(11, 5), layout="constrained")
    cohorts = [("All records", y)]
    for split, (_, _, tr, te) in splits.items():
        cohorts.extend([(f"{split} train", tr), (f"{split} test", te)])
    baseline = y.mean()
    for i, (_, values) in enumerate(cohorts):
        counts = class_counts(values)
        n = len(values)
        ax.bar(i - .18, counts[0], width=.34, color=shades[0],
               label="Negative" if i == 0 else None)
        ax.bar(i + .18, counts[1], width=.34, color=shades[1],
               label="Positive" if i == 0 else None)
        ax.text(i, max(counts.values()) + 10,
                f"{counts[1]}:{counts[0]} pos:neg", ha="center")
    ax.set(xticks=range(len(cohorts)), xticklabels=[k for k, _ in cohorts],
           ylabel="Count", title="Outcome mix by partition",
           ylim=(0, 575))
    ax.legend(loc="upper center", bbox_to_anchor=(.5, -.09), ncol=3, frameon=False)
    save(fig, "01_class_balance")

    fig, axes = plt.subplots(2, 4, figsize=(14, 7), layout="constrained")
    for ax, name in zip(axes.ravel(), FEATURES):
        for label in [0, 1]:
            sns.ecdfplot(x=desc.loc[y.eq(label), name].dropna(), ax=ax,
                         color=shades[label], label=("Negative", "Positive")[label],
                         linewidth=2)
        ax.set(ylabel="Cumulative proportion")
        ax.set(title=name, xlabel="")
    axes[0, 0].legend(loc="lower right", fontsize=8)
    title = "Observed ECDFs"
    fig.suptitle(f"{title} by outcome")
    save(fig, "02_feature_distributions")

    method = "spearman"
    correlation = desc.assign(Outcome=y).corr(method=method)
    fig, ax = plt.subplots(figsize=(10, 8), layout="constrained")
    mask = None
    sns.heatmap(correlation, mask=mask, cmap=PALETTE, vmin=-1, vmax=1, center=0,
                annot=True, fmt=".2f", square=True, ax=ax, cbar_kws={"shrink": .7})
    plt.setp(ax.get_xticklabels(), rotation=38, ha="right")
    ax.set_title(f"{method.title()} association on pairwise observed values")
    save(fig, "03_correlation")
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), layout="constrained")
    for ax, name in zip(axes, ["Age", "BMI"]):
        quartiles = pd.qcut(desc[name], 4, labels=["Q1", "Q2", "Q3", "Q4"])
        rates = y.groupby(quartiles, observed=True).agg(["mean", "size"])
        bars = ax.bar(rates.index, rates["mean"], color=colors[1:5])
        ax.bar_label(bars, labels=[f"{rate:.1%} (n={n})" for rate, n in
                                   zip(rates["mean"], rates["size"])], fontsize=8, padding=3)
        ax.set(title=name, xlabel="Observed quartile", ylabel="Positive share", ylim=(0, .75))
    fig.suptitle("Outcome share across Age and BMI quartiles")
    save(fig, "04_quartile_rates")


SCORING = {
    "pr_auc": "average_precision", "mcc": make_scorer(matthews_corrcoef),
    "f1": make_scorer(f1_score, zero_division=0),
    "f2": make_scorer(fbeta_score, beta=2, zero_division=0),
    "roc_auc": "roc_auc",
    "recall": make_scorer(recall_score, zero_division=0),
    "precision": make_scorer(precision_score, zero_division=0),
    "balanced_accuracy": "balanced_accuracy", "accuracy": "accuracy",
    "specificity": make_scorer(recall_score, pos_label=0, zero_division=0),
}
SCORING = {key: SCORING[key] for key in [PRIMARY, SECONDARY, *SCORING]}


def score_prob(y, predictions, prob):
    return {
        "pr_auc": average_precision_score(y, prob),
        "mcc": matthews_corrcoef(y, predictions),
        "f1": f1_score(y, predictions, zero_division=0),
        "f2": fbeta_score(y, predictions, beta=2, zero_division=0),
        "roc_auc": roc_auc_score(y, prob),
        "recall": recall_score(y, predictions, zero_division=0),
        "precision": precision_score(y, predictions, zero_division=0),
        "balanced_accuracy": balanced_accuracy_score(y, predictions),
        "accuracy": accuracy_score(y, predictions),
        "specificity": recall_score(y, predictions, pos_label=0, zero_division=0),
    }


def model_spaces():
    """Finite spaces keep all search draws reproducible."""
    rf = {"n_estimators": [90, 135, 180], "max_depth": [4, 8, 12, None],
          "min_samples_leaf": [2, 4, 7], "max_features": ["sqrt", .65]}
    xgb = {"n_estimators": [75, 125, 175], "max_depth": [2, 3, 5],
           "learning_rate": [.025, .055, .11], "min_child_weight": [2, 5],
           "subsample": [.82, 1.0]}
    return {
        "Random Forest": (RandomForestClassifier(random_state=SEED, n_jobs=1), rf),
        "XGBoost": (XGBClassifier(random_state=SEED, n_jobs=1), xgb),
    }


def describe_scores(scores):
    return {k: {"mean": float(np.mean(v)), "std": float(np.std(v)),
                "fold_scores": [float(p) for p in v]} for k, v in scores.items()}


def metrics_fitted(pipe, x, y):
    transformed = pipe[:-1].transform(x)
    model = pipe.named_steps["model"]
    predictions = model.predict(transformed)
    prob = model.predict_proba(transformed)[:, 1]
    scores = score_prob(y, predictions, prob)
    return {k: float(scores[k]) for k in SCORING}, predictions


def evaluate(pipe, xtr, xte, ytr, yte, cv):
    train, _ = metrics_fitted(pipe, xtr, ytr)
    test, pred = metrics_fitted(pipe, xte, yte)
    matrix = confusion_matrix(yte, pred, labels=[0, 1])
    observed = pipe[:1].transform(xte)
    fitted = pipe.named_steps["model"]
    assert list(fitted.feature_names_in_) == FEATURES + FLAGS
    profile = {}
    for label, yt, yp in [("tn", 0, 0), ("fp", 0, 1), ("fn", 1, 0), ("tp", 1, 1)]:
        subset = observed.loc[yte.eq(yt) & (pred == yp), FEATURES]
        fields = {}
        for col in FEATURES:
            values = subset[col].dropna()
            fields[col] = {"mean": float(values.mean()) if len(values) else None,
                           "n_obs": len(values)}
            if col in ("SkinThickness", "Insulin"):
                fields[col]["zero_count_in_n_obs"] = int(values.eq(0).sum())
                fields[col]["nonzero_n_obs"] = int(values.ne(0).sum())
        profile[label] = {"rows": len(subset), "features": fields}
    return {
        "refit_train_metrics": train, "test_metrics": test,
        "cv_minus_test": {k: cv[k]["mean"] - test[k] for k in SCORING},
        "confusion": dict(zip(("tn", "fp", "fn", "tp"), map(int, matrix.ravel()))),
        "confusion_matrix": matrix.tolist(),
        "feature_importances": dict(zip(fitted.feature_names_in_, map(float, fitted.feature_importances_))),
        "error_profiles": profile,
    }


def tree_round_validation(pipe, x, y):
    """Evaluate full-fold fitted tree prefixes, without changing the fit."""
    design = pipe[:-1].transform(x)
    model = pipe.named_steps["model"]
    steps = list(range(1, model.n_estimators + 1))
    if isinstance(model, RandomForestClassifier):
        array = design.to_numpy(dtype=np.float32)
        probabilities = np.cumsum(
            [tree.predict_proba(array)[:, 1] for tree in model.estimators_], axis=0
        ) / np.asarray(steps)[:, None]
    else:
        # Per-round evaluation of the fixed booster on the validation fold.
        probabilities = [
            model.predict_proba(design, iteration_range=(0, n))[:, 1]
            for n in steps
        ]
    primary_scores, losses = [], []
    for prob in probabilities:
        pred = prob > .5
        if PRIMARY == "pr_auc":
            score = average_precision_score(y, prob)
        elif PRIMARY == "f1":
            score = f1_score(y, pred, zero_division=0)
        else:
            score = fbeta_score(y, pred, beta=2, zero_division=0)
        primary_scores.append(float(score))
        losses.append(float(log_loss(y, prob, labels=[0, 1])))
    return steps, primary_scores, losses


def learning_trace(estimator, x, y, splits):
    """Partition each CV training fold by size. Keep its validation rows fixed."""
    trace, tree_scores, tree_losses = [], [], []
    steps = None
    for fraction in [.4, .7, 1.0]:
        train_score, valid_score, sizes = [], [], []
        for tr, va in splits:
            xtr, ytr = x.iloc[tr], y.iloc[tr]
            if fraction < 1:
                xtr, _, ytr, _ = train_test_split(
                    xtr, ytr, train_size=fraction, stratify=ytr, random_state=SEED
                )
            pipe = clone(estimator).fit(xtr, ytr)
            sizes.append(len(xtr))
            train_score.append(metrics_fitted(pipe, xtr, ytr)[0][PRIMARY])
            xv, yv = x.iloc[va], y.iloc[va]
            valid_score.append(metrics_fitted(pipe, xv, yv)[0][PRIMARY])
            if fraction == 1.0:
                rounds, scores, losses = tree_round_validation(pipe, xv, yv)
                assert steps is None or rounds == steps
                assert np.isclose(scores[-1], valid_score[-1])
                steps = rounds
                tree_scores.append(scores)
                tree_losses.append(losses)
        trace.append({
            "train_fraction_of_fold": fraction, "fold_training_sizes": sizes,
            "train_rows_mean": float(np.mean(sizes)),
            "metrics": describe_scores({"train": train_score, "validation": valid_score}),
        })
    def aggregate(values):
        return {"mean": np.mean(values, axis=0).tolist(),
                "std": np.std(values, axis=0).tolist(),
                "fold_scores": values}

    return trace, {
        "tree_counts": steps, "validation_metric": PRIMARY,
        "validation_score": aggregate(tree_scores),
        "validation_log_loss": aggregate(tree_losses),
        "scope": "Full training part per inner fold; no outer test data.",
    }


def model_figures(split, models):
    slug = split.replace("/", "_")
    fig, axes = plt.subplots(2, 2, figsize=(9, 8), layout="constrained")
    for row, (model, records) in enumerate(models.items()):
        for col, stage in enumerate(["default", "tuned"]):
            ax = axes[row, col]
            sns.heatmap(records[stage]["confusion_matrix"], cmap=PALETTE,
                        xticklabels=["Negative", "Positive"], yticklabels=["Negative", "Positive"],
                        cbar=False, annot=True, fmt="d", square=True, ax=ax)
            ax.set(title=f"{model} · {stage}", xlabel="Predicted", ylabel="Observed")
    fig.suptitle(f"{split} · held-out confusion matrices")
    save(fig, f"05_confusion_{slug}")

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.6), layout="constrained")
    colors = sns.color_palette(PALETTE, 7)
    for ax, (model, records) in zip(axes, models.items()):
        trace = records["tuned"]["learning_curve_train_cv"]
        rows = [point["train_rows_mean"] for point in trace]
        for series, color in [("train", colors[2]), ("validation", colors[6])]:
            means = np.array([point["metrics"][series]["mean"] for point in trace])
            std = np.array([point["metrics"][series]["std"] for point in trace])
            ax.plot(rows, means, marker="o", color=color, label=series.capitalize())
            ax.fill_between(rows, np.maximum(0, means - std), np.minimum(1, means + std),
                            color=color, alpha=.17)
        ax.set(title=model, xlabel="Mean training rows per fold", ylabel=PRIMARY_LABEL)
        ax.legend(loc="upper center", bbox_to_anchor=(.5, -.16), ncol=2, frameon=False)
    fig.suptitle(f"{split} · training-size convergence on five inner folds")
    save(fig, f"06_learning_{slug}")

    fig, axes = plt.subplots(1, 2, figsize=(12, 5), layout="constrained")
    for ax, (model, records) in zip(axes, models.items()):
        importance = pd.Series(records["tuned"]["feature_importances"]).sort_values()
        c = [colors[5] if k.endswith("_flag") else colors[2] for k in importance.index]
        ax.barh(importance.index, importance, color=c)
        ax.set(title=model, xlabel="Native importance")
    fig.suptitle(f"{split} · tuned clinical feature importance")
    save(fig, f"07_importance_{slug}")


    fig, axes = plt.subplots(1, 2, figsize=(11, 4.6), layout="constrained")
    for ax, (model, records) in zip(axes, models.items()):
        curve = records["tuned"]["tree_round_convergence"]
        forest = model == "Random Forest"
        point = curve["validation_score" if forest else "validation_log_loss"]
        steps = curve["tree_counts"]
        color = colors[5] if forest else colors[6]
        for fold in point["fold_scores"]:
            ax.plot(steps, fold, color=color, alpha=.18, linewidth=.85)
        ax.plot(steps, point["mean"], color=color, linewidth=2, label="Mean across folds")
        ax.set(title=model, xlabel="Number of trees" if forest else "Boosting round",
               ylabel=PRIMARY_LABEL if forest else "Validation log loss")
        ax.legend(loc="upper center", bbox_to_anchor=(.5, -.16), frameon=False)
    fig.suptitle(f"{split} · validation by fitted tree count")
    save(fig, f"08_tree_round_{slug}")


def run_split(split, partition, cache):
    xtr, xte, ytr, yte = partition
    assert xtr.index.intersection(xte.index).empty
    folds = list(StratifiedKFold(5, shuffle=True, random_state=SEED).split(xtr, ytr))
    for tr, va in folds:
        assert len(tr) + len(va) == len(ytr)
        assert not np.intersect1d(tr, va).size
    out = {
        "train_n": len(ytr), "test_n": len(yte),
        "train_classes": class_counts(ytr), "test_classes": class_counts(yte),
        "outer_index_overlap": 0, "inner_fold_index_overlap": [0 for _ in folds],
        "models": {},
    }
    for name, (model, space) in model_spaces().items():
        print(f"{split} | {name} | fitting baseline and search", flush=True)
        base = model_pipeline(model, cache)
        default_cv = cross_validate(base, xtr, ytr, cv=folds, scoring=SCORING,
                                    n_jobs=1, error_score="raise")
        default_stats = describe_scores({k: default_cv[f"test_{k}"] for k in SCORING})
        base.fit(xtr, ytr)
        default = evaluate(base, xtr, xte, ytr, yte, default_stats)
        default["cv_validation"] = default_stats
        parameters = {f"model__{k}": v for k, v in space.items()}
        options = dict(cv=folds, scoring=SCORING, refit=PRIMARY, n_jobs=1,
                       error_score="raise", return_train_score=True)
        search = (
            RandomizedSearchCV(base, parameters, n_iter=DRAWS, random_state=SEED, **options)
        )
        search.fit(xtr, ytr)
        win = int(search.best_index_)
        cv_res = search.cv_results_
        winning_scores = {
            side: describe_scores({
                k: [cv_res[f"split{i}_{side}_{k}"][win] for i in range(5)]
                for k in SCORING
            }) for side in ("test", "train")
        }
        assert np.isclose(winning_scores["test"][PRIMARY]["mean"], search.best_score_)
        tuned = evaluate(search.best_estimator_, xtr, xte, ytr, yte, winning_scores["test"])
        trace, rounds = learning_trace(search.best_estimator_, xtr, ytr, folds)
        assert np.isclose(trace[-1]["metrics"]["validation"]["mean"], search.best_score_)
        np.testing.assert_allclose(
            [score[-1] for score in rounds["validation_score"]["fold_scores"]],
            winning_scores["test"][PRIMARY]["fold_scores"],
        )
        tuned.update({
            "best_index": win,
            "best_params": {k.removeprefix("model__"): v for k, v in search.best_params_.items()},
            "candidates_evaluated": len(cv_res["params"]),
            "winning_candidate_cv": winning_scores["test"][PRIMARY],
            "winning_candidate_cv_by_metric": winning_scores["test"],
            "winning_candidate_cv_train": winning_scores["train"],
            "learning_curve_train_cv": trace,
            "tree_round_convergence": rounds,
        })
        out["models"][name] = {"default": default, "tuned": tuned}
        print(f"  tuned CV {PRIMARY}={search.best_score_:.4f}; "
              f"test {PRIMARY}={tuned['test_metrics'][PRIMARY]:.4f}; "
              f"test {SECONDARY}={tuned['test_metrics'][SECONDARY]:.4f}", flush=True)
    model_figures(split, out["models"])
    return out


def run():
    sns.set_theme(style="whitegrid", context="notebook")
    FIGURES.mkdir(exist_ok=True)
    x, y, audit = load_data()
    splits = {
        k: train_test_split(x, y, test_size=v, stratify=y, random_state=SEED)
        for k, v in SPLITS.items()
    }
    eda(x, y, splits, audit)
    report = {
        "settings": {
            "seed": SEED, "outer_splits": SPLITS, "primary_metric": PRIMARY,
            "secondary_metric": SECONDARY, "cv_folds": 5, "n_jobs": 1, "palette": PALETTE,
            "search": "RandomizedSearchCV",
            "pr_auc_definition": "average precision", "age_valid_inclusive": [18, 100],
            "masked_zero_columns": MASK_ZERO, "indicator_features": FLAGS,
            "preprocessing_description": PREP_DESCRIPTION,
            "error_mean_policy": (
                "SkinThickness and Insulin recorded zeros count in n_obs and means; "
                "their nonzero_n_obs and zero counts are reported separately."
            ),
        },
        "data_audit": audit, "splits": {},
    }
    with tempfile.TemporaryDirectory(prefix="clinical-fold-cache-") as folder:
        for split, partition in splits.items():
            # The cache keys fitted preprocessing by its actual training inputs and settings.
            report["splits"][split] = run_split(split, partition, folder)
    (ROOT / "results_summary.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    # The iterative model has a finite cap. Its tuned refit iteration counts are saved.
    with warnings.catch_warnings(record=True) as captured:
        warnings.simplefilter("always", ConvergenceWarning)
        warnings.filterwarnings("ignore", category=RuntimeWarning,
                                message=r"(divide by zero|overflow|invalid value) encountered in matmul",
                                module=r"sklearn\.utils\.extmath")
        run()
    for spelling, count in Counter(
        str(w.message) for w in captured if issubclass(w.category, ConvergenceWarning)
    ).items():
        print(f"ConvergenceWarning ({count}): {spelling}", flush=True)
