
import pandas as pd

RAW_PATH = "data/telco_churn.csv"
OUT_PATH = "data/clean_data-Telco.csv"


def load_raw(path: str = RAW_PATH) -> pd.DataFrame:
    return pd.read_csv(path)


def clean(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    # TotalCharges is stored as text and has blank strings for brand-new
    # customers (tenure == 0). Convert to numeric and fill those with 0.
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
    df["TotalCharges"] = df["TotalCharges"].fillna(0)

    # Drop exact duplicate rows, if any.
    df = df.drop_duplicates()

    # customerID is a unique identifier, not a predictive feature.
    df = df.drop(columns=["customerID"])

    # Normalize target to 0/1 as well as keep the readable Yes/No column.
    df["Churn_flag"] = (df["Churn"] == "Yes").astype(int)

    # A few columns use "No internet service" / "No phone service" as a
    # third category that is functionally the same as "No" for modeling
    # purposes (customer doesn't have that add-on). Collapse them.
    replace_cols = [
        "OnlineSecurity", "OnlineBackup", "DeviceProtection",
        "TechSupport", "StreamingTV", "StreamingMovies", "MultipleLines",
    ]
    for col in replace_cols:
        df[col] = df[col].replace({"No internet service": "No", "No phone service": "No"})

    return df


def main():
    df_raw = load_raw()
    print(f"Raw shape: {df_raw.shape}")

    df_clean = clean(df_raw)
    print(f"Clean shape: {df_clean.shape}")
    print(f"Missing values after cleaning: {df_clean.isnull().sum().sum()}")

    df_clean.to_csv(OUT_PATH, index=False)
    print(f"Saved cleaned data to {OUT_PATH}")


if __name__ == "__main__":
    main()


import pandas as pd

IN_PATH = "data/clean_data-Telco.csv"
OUT_PATH = "data/features_data.csv"

SERVICE_COLS = [
    "PhoneService", "MultipleLines", "OnlineSecurity", "OnlineBackup",
    "DeviceProtection", "TechSupport", "StreamingTV", "StreamingMovies",
]


def add_tenure_bucket(df: pd.DataFrame) -> pd.DataFrame:
    bins = [0, 12, 24, 48, 72]
    labels = ["0-12m", "13-24m", "25-48m", "49-72m"]
    df["tenure_bucket"] = pd.cut(df["tenure"], bins=bins, labels=labels, include_lowest=True)
    return df


def add_service_count(df: pd.DataFrame) -> pd.DataFrame:
    df["n_services"] = (df[SERVICE_COLS] == "Yes").sum(axis=1)
    return df


def add_charges_features(df: pd.DataFrame) -> pd.DataFrame:
    safe_tenure = df["tenure"].clip(lower=1)  # avoid divide-by-zero for tenure=0
    df["avg_monthly_spend"] = (df["TotalCharges"] / safe_tenure).round(2)
    df["charges_ratio"] = (df["MonthlyCharges"] / df["avg_monthly_spend"].replace(0, 1)).round(2)
    return df


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df = add_tenure_bucket(df)
    df = add_service_count(df)
    df = add_charges_features(df)
    return df


def main():
    df = pd.read_csv(IN_PATH)
    print(f"Input shape: {df.shape}")

    df_feat = engineer_features(df)
    print(f"Output shape: {df_feat.shape}")
    print("\nNew columns preview:")
    print(df_feat[["tenure", "tenure_bucket", "n_services",
                    "avg_monthly_spend", "charges_ratio"]].head())

    df_feat.to_csv(OUT_PATH, index=False)
    print(f"\nSaved feature-engineered data to {OUT_PATH}")


if __name__ == "__main__":
    main()