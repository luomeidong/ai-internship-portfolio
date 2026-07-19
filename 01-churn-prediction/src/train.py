"""Train baseline + tuned LightGBM; write metrics to outputs/."""

from __future__ import annotations

import json
import warnings
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import RocCurveDisplay, classification_report, f1_score, roc_auc_score
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from preprocess import basic_features, load_raw, split_xy

OUT = Path(__file__).resolve().parents[1] / "outputs"
OUT.mkdir(parents=True, exist_ok=True)

warnings.filterwarnings("ignore", category=UserWarning, module="sklearn")


def categorical_columns(X: pd.DataFrame) -> list[str]:
    # pandas 3: include both object and str to avoid Pandas4Warning
    return X.select_dtypes(include=["object", "string", "category", "str"]).columns.tolist()


def numeric_columns(X: pd.DataFrame) -> list[str]:
    return X.select_dtypes(include=[np.number]).columns.tolist()


def build_preprocessor(X: pd.DataFrame, scale_numeric: bool = True) -> ColumnTransformer:
    cat_cols = categorical_columns(X)
    num_cols = numeric_columns(X)
    num_pipe = StandardScaler() if scale_numeric else "passthrough"
    return ColumnTransformer(
        [
            ("num", num_pipe, num_cols),
            ("cat", OneHotEncoder(handle_unknown="ignore"), cat_cols),
        ]
    )


def evaluate(name: str, y_true, proba, pred) -> dict:
    metrics = {
        "model": name,
        "roc_auc": float(roc_auc_score(y_true, proba)),
        "f1": float(f1_score(y_true, pred)),
    }
    print(name, metrics)
    print(classification_report(y_true, pred, digits=4))
    return metrics


def best_threshold(y_true, proba: np.ndarray) -> tuple[float, float]:
    thresholds = np.linspace(0.2, 0.8, 61)
    best_t, best_f1 = 0.5, -1.0
    for t in thresholds:
        score = f1_score(y_true, (proba >= t).astype(int))
        if score > best_f1:
            best_f1, best_t = score, float(t)
    return best_t, float(best_f1)


def main():
    df = basic_features(load_raw())
    X_train, X_val, y_train, y_val = split_xy(df)

    # ----- Logistic baseline -----
    logit = Pipeline(
        [
            ("pre", build_preprocessor(X_train, scale_numeric=True)),
            ("clf", LogisticRegression(max_iter=2000, class_weight="balanced")),
        ]
    )
    logit.fit(X_train, y_train)
    logit_proba = logit.predict_proba(X_val)[:, 1]
    logit_t, _ = best_threshold(y_val, logit_proba)
    m_logit = evaluate("logistic", y_val, logit_proba, (logit_proba >= logit_t).astype(int))
    m_logit["threshold"] = logit_t

    # ----- Tuned LightGBM -----
    pos = int((y_train == 1).sum())
    neg = int((y_train == 0).sum())
    spw = neg / max(pos, 1)

    lgbm_pipe = Pipeline(
        [
            ("pre", build_preprocessor(X_train, scale_numeric=False)),
            (
                "clf",
                LGBMClassifier(
                    objective="binary",
                    random_state=42,
                    n_jobs=-1,
                    verbosity=-1,
                    scale_pos_weight=spw,
                ),
            ),
        ]
    )

    param_dist = {
        "clf__n_estimators": [200, 400, 600, 800],
        "clf__learning_rate": [0.01, 0.03, 0.05, 0.08],
        "clf__num_leaves": [15, 31, 47],
        "clf__max_depth": [3, 5, 7, -1],
        "clf__min_child_samples": [20, 40, 60, 80],
        "clf__subsample": [0.7, 0.85, 1.0],
        "clf__colsample_bytree": [0.7, 0.85, 1.0],
        "clf__reg_alpha": [0.0, 0.1, 1.0],
        "clf__reg_lambda": [0.0, 1.0, 5.0],
    }

    search = RandomizedSearchCV(
        lgbm_pipe,
        param_distributions=param_dist,
        n_iter=30,
        scoring="roc_auc",
        cv=StratifiedKFold(n_splits=3, shuffle=True, random_state=42),
        random_state=42,
        n_jobs=-1,
        verbose=1,
    )
    search.fit(X_train, y_train)
    lgbm = search.best_estimator_

    lgbm_proba = lgbm.predict_proba(X_val)[:, 1]
    lgbm_t, _ = best_threshold(y_val, lgbm_proba)
    m_lgbm = evaluate("lightgbm", y_val, lgbm_proba, (lgbm_proba >= lgbm_t).astype(int))
    m_lgbm["threshold"] = lgbm_t
    m_lgbm["cv_best_auc"] = float(search.best_score_)
    m_lgbm["best_params"] = {
        k.replace("clf__", ""): v for k, v in search.best_params_.items()
    }

    best_name = "lightgbm" if m_lgbm["roc_auc"] >= m_logit["roc_auc"] else "logistic"
    best_model = lgbm if best_name == "lightgbm" else logit
    best_metrics = m_lgbm if best_name == "lightgbm" else m_logit

    joblib.dump(best_model, OUT / "best_pipeline.joblib")
    joblib.dump(lgbm, OUT / "lightgbm_pipeline.joblib")
    joblib.dump(logit, OUT / "logistic_pipeline.joblib")

    payload = {
        "baseline": m_logit,
        "lightgbm": m_lgbm,
        "best_model": best_name,
        "best": best_metrics,
        "auc_lift_vs_logistic": m_lgbm["roc_auc"] - m_logit["roc_auc"],
    }
    (OUT / "metrics.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")

    # ROC comparison figure (also copied under figures/ for GitHub README)
    fig_dir = Path(__file__).resolve().parents[1] / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(6.5, 5.5))
    RocCurveDisplay.from_predictions(
        y_val, logit_proba, name=f"Logistic (AUC={m_logit['roc_auc']:.3f})", ax=ax
    )
    RocCurveDisplay.from_predictions(
        y_val, lgbm_proba, name=f"LightGBM (AUC={m_lgbm['roc_auc']:.3f})", ax=ax
    )
    ax.plot([0, 1], [0, 1], "k--", linewidth=1, label="Random")
    ax.set_title("Telco Churn — ROC Comparison")
    ax.legend(loc="lower right")
    fig.tight_layout()
    for folder in (OUT, fig_dir):
        fig.savefig(folder / "roc_curve.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    (fig_dir / "metrics_summary.json").write_text(
        json.dumps(
            {
                "logistic_auc": m_logit["roc_auc"],
                "lightgbm_auc": m_lgbm["roc_auc"],
                "auc_lift_vs_logistic": payload["auc_lift_vs_logistic"],
                "best_model": best_name,
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    print("best_params:", m_lgbm["best_params"])
    print("auc_lift_vs_logistic:", payload["auc_lift_vs_logistic"])
    print("Wrote", OUT / "metrics.json")
    print("Wrote", fig_dir / "roc_curve.png")


if __name__ == "__main__":
    main()
