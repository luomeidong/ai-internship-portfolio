"""Load and clean Telco churn data."""

from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

RAW_PATH = Path(__file__).resolve().parents[1] / "data" / "raw" / "WA_Fn-UseC_-Telco-Customer-Churn.csv"
OUT_DIR = Path(__file__).resolve().parents[1] / "data" / "processed"

SERVICE_COLS = [
    "OnlineSecurity",
    "OnlineBackup",
    "DeviceProtection",
    "TechSupport",
    "StreamingTV",
    "StreamingMovies",
]


def load_raw(path: Path = RAW_PATH) -> pd.DataFrame:
    df = pd.read_csv(path)
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
    df = df.dropna(subset=["TotalCharges"]).copy()
    df["Churn"] = (df["Churn"] == "Yes").astype(int)
    return df


def basic_features(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["tenure_bin"] = pd.cut(
        out["tenure"],
        bins=[-1, 12, 24, 48, 72],
        labels=["0-12", "13-24", "25-48", "49-72"],
    ).astype(str)
    out["avg_monthly_charge"] = out["TotalCharges"] / out["tenure"].clip(lower=1)
    out["charge_diff"] = out["MonthlyCharges"] - out["avg_monthly_charge"]
    out["tenure_x_monthly"] = out["tenure"] * out["MonthlyCharges"]

    present = [c for c in SERVICE_COLS if c in out.columns]
    if present:
        out["num_services"] = (out[present] == "Yes").sum(axis=1)

    if "InternetService" in out.columns:
        out["has_internet"] = (out["InternetService"] != "No").astype(int)
        out["is_fiber"] = (out["InternetService"] == "Fiber optic").astype(int)
    if "Contract" in out.columns:
        out["is_month_to_month"] = (out["Contract"] == "Month-to-month").astype(int)
    if "PaymentMethod" in out.columns:
        out["is_electronic_check"] = (out["PaymentMethod"] == "Electronic check").astype(int)
    if "Partner" in out.columns and "Dependents" in out.columns:
        out["family_size_proxy"] = (out["Partner"] == "Yes").astype(int) + (
            out["Dependents"] == "Yes"
        ).astype(int)

    return out


def split_xy(df: pd.DataFrame, test_size: float = 0.2, seed: int = 42):
    y = df["Churn"]
    drop_cols = ["Churn", "customerID"]
    X = df.drop(columns=[c for c in drop_cols if c in df.columns])
    return train_test_split(X, y, test_size=test_size, random_state=seed, stratify=y)


if __name__ == "__main__":
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    df = basic_features(load_raw())
    df.to_csv(OUT_DIR / "churn_clean.csv", index=False)
    print(f"Saved {OUT_DIR / 'churn_clean.csv'} shape={df.shape}")
