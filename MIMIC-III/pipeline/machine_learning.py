"""Patient-grouped cross-validation for independent ML models."""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, confusion_matrix, f1_score, precision_score,
    recall_score, roc_auc_score, roc_curve,
)
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from pipeline.config import CV_SPLITS, FEATURES, OUTPUT_DIR, RANDOM_SEED

AVAILABLE_MODELS = ("logistic_regression", "random_forest", "svm")


def make_model(name: str) -> Pipeline:
    steps = [("imputer", SimpleImputer(strategy="median", keep_empty_features=True))]
    if name == "logistic_regression":
        steps.extend([
            ("scaler", StandardScaler()),
            ("estimator", LogisticRegression(
                class_weight="balanced", max_iter=2000, random_state=RANDOM_SEED
            )),
        ])
    elif name == "svm":
        steps.extend([
            ("scaler", StandardScaler()),
            ("estimator", SVC(
                probability=True, class_weight="balanced", random_state=RANDOM_SEED
            )),
        ])
    elif name == "random_forest":
        steps.append(("estimator", RandomForestClassifier(
            n_estimators=300, class_weight="balanced_subsample",
            min_samples_leaf=2, n_jobs=-1, random_state=RANDOM_SEED,
        )))
    else:
        raise ValueError(f"Unknown model '{name}'. Choose from {AVAILABLE_MODELS}.")
    return Pipeline(steps)


def _metrics(y, predicted, probability):
    tn, fp, fn, tp = confusion_matrix(y, predicted, labels=[0, 1]).ravel()
    return {
        "accuracy": float(accuracy_score(y, predicted)),
        "sensitivity": float(recall_score(y, predicted, zero_division=0)),
        "specificity": float(tn / (tn + fp)) if tn + fp else np.nan,
        "precision": float(precision_score(y, predicted, zero_division=0)),
        "f1": float(f1_score(y, predicted, zero_division=0)),
        "roc_auc": float(roc_auc_score(y, probability)) if len(np.unique(y)) == 2 else np.nan,
    }


def _save_figure(fig, output_dir: Path, stem: str):
    for extension in ("pdf", "svg", "png"):
        fig.savefig(output_dir / f"{stem}.{extension}", dpi=300, bbox_inches="tight")
    plt.close(fig)


def _plot_model(model_name, predictions, importance, output_dir):
    y = predictions.target.to_numpy(dtype=int)
    predicted = predictions.predicted_target.to_numpy(dtype=int)
    probability = predictions.probability_af.to_numpy(dtype=float)
    slug = model_name

    matrix = confusion_matrix(y, predicted, labels=[0, 1])
    fig, ax = plt.subplots(figsize=(5.5, 4.5))
    sns.heatmap(
        matrix, annot=True, fmt="d", cmap="Blues", cbar=False,
        xticklabels=["Non-AF", "AF"], yticklabels=["Non-AF", "AF"], ax=ax,
    )
    ax.set(title=f"{model_name.replace('_', ' ').title()} Confusion Matrix",
           xlabel="Predicted class", ylabel="True class")
    _save_figure(fig, output_dir, f"fig_08_confusion_matrix_{slug}")

    fpr, tpr, _ = roc_curve(y, probability)
    auc = roc_auc_score(y, probability)
    fig, ax = plt.subplots(figsize=(5.5, 4.5))
    ax.plot(fpr, tpr, color="darkorange", label=f"Out-of-fold ROC (AUC = {auc:.3f})")
    ax.plot([0, 1], [0, 1], "--", color="gray", label="Chance")
    ax.set(
        xlim=(0, 1), ylim=(0, 1.02), xlabel="False positive rate",
        ylabel="True positive rate",
        title=f"{model_name.replace('_', ' ').title()} ROC Curve",
    )
    ax.legend(loc="lower right")
    _save_figure(fig, output_dir, f"fig_10_roc_curve_{slug}")

    if importance is not None:
        ranked = importance.sort_values("mean_importance")
        fig, ax = plt.subplots(figsize=(8, 7))
        ax.barh(
            ranked.feature, ranked.mean_importance, xerr=ranked.std_importance,
            color="slateblue",
        )
        ax.set(
            title="Random Forest Feature Importance Across Patient Folds",
            xlabel="Mean feature importance", ylabel="Feature",
        )
        fig.tight_layout()
        _save_figure(fig, output_dir, "fig_11_feature_importance")


def run(frame: pd.DataFrame, output_dir: Path = OUTPUT_DIR,
        model_names: tuple[str, ...] = ("random_forest",)):
    if frame["patient_id"].nunique() < CV_SPLITS:
        raise ValueError(f"At least {CV_SPLITS} patients are required.")
    unknown = set(model_names) - set(AVAILABLE_MODELS)
    if unknown:
        raise ValueError(f"Unsupported models: {sorted(unknown)}")

    output_dir.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.family": "Arial", "font.size": 10})
    sns.set_theme(style="whitegrid", font="Arial")
    X = frame[FEATURES].astype(float)
    y = frame.target.to_numpy(dtype=int)
    groups = frame.patient_id.astype(str).to_numpy()
    splitter = StratifiedGroupKFold(
        n_splits=CV_SPLITS, shuffle=True, random_state=RANDOM_SEED
    )
    splits = list(splitter.split(X, y, groups))
    patient_rows = []
    fold_rows, prediction_tables = [], []
    importance_by_fold = []

    for fold, (train, valid) in enumerate(splits, start=1):
        train_patients, valid_patients = set(groups[train]), set(groups[valid])
        if train_patients.intersection(valid_patients):
            raise RuntimeError(f"Patient leakage detected in fold {fold}.")
        pairs = frame.iloc[valid][["patient_id", "target"]].drop_duplicates()
        patient_rows.append({
            "fold": fold,
            "patients_af": pairs.loc[pairs.target == 1, "patient_id"].nunique(),
            "patients_non_af": pairs.loc[pairs.target == 0, "patient_id"].nunique(),
            "epochs_af": int((y[valid] == 1).sum()),
            "epochs_non_af": int((y[valid] == 0).sum()),
        })

        for model_name in model_names:
            estimator = make_model(model_name).fit(X.iloc[train], y[train])
            probability = estimator.predict_proba(X.iloc[valid])[:, 1]
            predicted = (probability >= 0.5).astype(int)
            scores = _metrics(y[valid], predicted, probability)
            fold_rows.append({"model": model_name, "fold": fold, **scores})
            part = frame.iloc[valid][[
                "patient_id", "record_id", "target", "window_index", "window_start_s"
            ]].copy()
            part["model"] = model_name
            part["fold"] = fold
            part["predicted_target"] = predicted
            part["probability_af"] = probability
            prediction_tables.append(part)
            if model_name == "random_forest":
                importance_by_fold.append(
                    estimator.named_steps["estimator"].feature_importances_
                )
            print(
                f"{model_name}, fold {fold}: accuracy={scores['accuracy']:.3f}, "
                f"F1={scores['f1']:.3f}, AUC={scores['roc_auc']:.3f}"
            )

    folds = pd.DataFrame(fold_rows)
    patients = pd.DataFrame(patient_rows)
    predictions = pd.concat(prediction_tables, ignore_index=True)
    summary = folds.groupby("model")[[
        "accuracy", "sensitivity", "specificity", "precision", "f1", "roc_auc"
    ]].agg(["mean", "std"])
    summary.columns = [f"{metric}_{stat}" for metric, stat in summary.columns]
    summary = summary.reset_index()
    importance = None
    if importance_by_fold:
        importance = pd.DataFrame({
            "feature": FEATURES,
            "mean_importance": np.mean(importance_by_fold, axis=0),
            "std_importance": np.std(importance_by_fold, axis=0, ddof=1),
        }).sort_values("mean_importance", ascending=False)
        importance.to_csv(output_dir / "feature_importance.csv", index=False)

    folds.to_csv(output_dir / "cv_fold_metrics.csv", index=False)
    patients.to_csv(output_dir / "patient_fold_summary.csv", index=False)
    predictions.to_csv(output_dir / "out_of_fold_predictions.csv", index=False)
    summary.to_csv(output_dir / "cv_metrics_mean_std.csv", index=False)
    for model_name in model_names:
        model_folds = folds.loc[folds.model == model_name]
        model_predictions = predictions.loc[predictions.model == model_name]
        model_summary = summary.loc[summary.model == model_name]
        model_folds.to_csv(output_dir / f"cv_fold_metrics_{model_name}.csv", index=False)
        model_predictions.to_csv(
            output_dir / f"out_of_fold_predictions_{model_name}.csv", index=False
        )
        model_summary.to_csv(output_dir / f"cv_metrics_{model_name}.csv", index=False)
        _plot_model(
            model_name,
            model_predictions,
            importance if model_name == "random_forest" else None,
            output_dir,
        )
    return folds, patients, predictions, summary, importance


