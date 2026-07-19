"""Plot ROC curves for logistic baseline vs LightGBM."""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
from sklearn.metrics import RocCurveDisplay, roc_auc_score
from sklearn.pipeline import Pipeline

from preprocess import basic_features, load_raw, split_xy
from train import build_preprocessor
from sklearn.linear_model import LogisticRegression

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs"
FIG = ROOT / "figures"
OUT.mkdir(parents=True, exist_ok=True)
FIG.mkdir(parents=True, exist_ok=True)


def load_or_fit_logistic(X_train, y_train):
    path = OUT / "logistic_pipeline.joblib"
    if path.exists():
        return joblib.load(path)
    pipe = Pipeline(
        [
            ("pre", build_preprocessor(X_train, scale_numeric=True)),
            ("clf", LogisticRegression(max_iter=2000, class_weight="balanced")),
        ]
    )
    pipe.fit(X_train, y_train)
    joblib.dump(pipe, path)
    return pipe


def main():
    lgbm_path = OUT / "lightgbm_pipeline.joblib"
    if not lgbm_path.exists():
        raise SystemExit("Missing lightgbm_pipeline.joblib. Run train.py first.")

    df = basic_features(load_raw())
    X_train, X_val, y_train, y_val = split_xy(df)
    logit = load_or_fit_logistic(X_train, y_train)
    lgbm = joblib.load(lgbm_path)

    logit_proba = logit.predict_proba(X_val)[:, 1]
    lgbm_proba = lgbm.predict_proba(X_val)[:, 1]
    auc_logit = roc_auc_score(y_val, logit_proba)
    auc_lgbm = roc_auc_score(y_val, lgbm_proba)

    fig, ax = plt.subplots(figsize=(6.5, 5.5))
    RocCurveDisplay.from_predictions(y_val, logit_proba, name=f"Logistic (AUC={auc_logit:.3f})", ax=ax)
    RocCurveDisplay.from_predictions(y_val, lgbm_proba, name=f"LightGBM (AUC={auc_lgbm:.3f})", ax=ax)
    ax.plot([0, 1], [0, 1], "k--", linewidth=1, label="Random")
    ax.set_title("Telco Churn — ROC Comparison")
    ax.legend(loc="lower right")
    fig.tight_layout()

    for folder in (OUT, FIG):
        target = folder / "roc_curve.png"
        fig.savefig(target, dpi=150, bbox_inches="tight")
        print("Saved", target)

    # keep a copy of metrics summary next to figures for README
    metrics_path = OUT / "metrics.json"
    if metrics_path.exists():
        summary = json.loads(metrics_path.read_text(encoding="utf-8"))
        (FIG / "metrics_summary.json").write_text(
            json.dumps(
                {
                    "logistic_auc": summary.get("baseline", {}).get("roc_auc"),
                    "lightgbm_auc": summary.get("lightgbm", {}).get("roc_auc"),
                    "auc_lift_vs_logistic": summary.get("auc_lift_vs_logistic"),
                    "best_model": summary.get("best_model"),
                },
                indent=2,
            ),
            encoding="utf-8",
        )


if __name__ == "__main__":
    main()
