"""Generate a simple SHAP summary plot for the trained LightGBM pipeline."""

from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import shap

from preprocess import basic_features, load_raw, split_xy

OUT = Path(__file__).resolve().parents[1] / "outputs"


def main():
    ckpt = OUT / "lightgbm_pipeline.joblib"
    if not ckpt.exists():
        raise SystemExit(f"Missing {ckpt}. Run train.py first.")

    pipe = joblib.load(ckpt)
    if "clf" not in pipe.named_steps or not hasattr(pipe.named_steps["clf"], "booster_"):
        # TreeExplainer needs a tree model; fall back if best model was logistic-only save
        raise SystemExit("lightgbm_pipeline.joblib is not a LightGBM pipeline.")

    df = basic_features(load_raw())
    _, X_val, _, _ = split_xy(df)

    pre = pipe.named_steps["pre"]
    clf = pipe.named_steps["clf"]
    X_val_t = pre.transform(X_val)
    if hasattr(X_val_t, "toarray"):
        X_val_t = X_val_t.toarray()

    try:
        feature_names = list(pre.get_feature_names_out())
    except Exception:
        feature_names = [f"f{i}" for i in range(X_val_t.shape[1])]

    explainer = shap.TreeExplainer(clf)
    shap_values = explainer.shap_values(X_val_t)
    if isinstance(shap_values, list):
        shap_values = shap_values[1]

    fig_dir = Path(__file__).resolve().parents[1] / "figures"
    OUT.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)

    plt.figure()
    shap.summary_plot(shap_values, X_val_t, feature_names=feature_names, show=False)
    plt.tight_layout()
    for folder in (OUT, fig_dir):
        path = folder / "shap_summary.png"
        plt.savefig(path, dpi=150, bbox_inches="tight")
        print("Saved", path)


if __name__ == "__main__":
    main()
