
import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBClassifier

IN_PATH = "data/features_data.csv"
MODEL_OUT = "outputs/models/best_model.pkl"
COMPARISON_OUT = "outputs/models/model_comparison.csv"
SPLIT_OUT = "data/train_test_split.pkl"

TARGET = "Churn_flag"
DROP_COLS = ["Churn", "Churn_flag"]  


def build_preprocessor(X: pd.DataFrame) -> ColumnTransformer:
    categorical_cols = X.select_dtypes(include=["object", "category"]).columns.tolist()
    numeric_cols = X.select_dtypes(include=["int64", "float64"]).columns.tolist()

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), numeric_cols),
            ("cat", OneHotEncoder(handle_unknown="ignore", drop="if_binary"), categorical_cols),
        ]
    )
    return preprocessor


def main():
    df = pd.read_csv(IN_PATH)

    X = df.drop(columns=DROP_COLS)
    y = df[TARGET]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42
    )
    joblib.dump((X_train, X_test, y_train, y_test), SPLIT_OUT)
    print(f"Train shape: {X_train.shape}, Test shape: {X_test.shape}")
    print(f"Train churn rate: {y_train.mean():.3f}, Test churn rate: {y_test.mean():.3f}")

    preprocessor = build_preprocessor(X)


    neg, pos = (y_train == 0).sum(), (y_train == 1).sum()
    scale_pos_weight = neg / pos

    models = {
        "Logistic Regression": LogisticRegression(
            max_iter=1000, class_weight="balanced", random_state=42
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=300, max_depth=8, class_weight="balanced",
            random_state=42, n_jobs=-1
        ),
        "XGBoost": XGBClassifier(
            n_estimators=300, max_depth=4, learning_rate=0.05,
            scale_pos_weight=scale_pos_weight, eval_metric="logloss",
            random_state=42, n_jobs=-1
        ),
    }

    results = []
    fitted_pipelines = {}

    for name, clf in models.items():
        pipe = Pipeline(steps=[("preprocessor", preprocessor), ("classifier", clf)])
        pipe.fit(X_train, y_train)

        y_proba = pipe.predict_proba(X_test)[:, 1]
        y_pred = pipe.predict(X_test)

        auc = roc_auc_score(y_test, y_proba)
        f1 = f1_score(y_test, y_pred)

        print(f"{name:22s} | ROC-AUC: {auc:.4f} | F1: {f1:.4f}")
        results.append({"model": name, "roc_auc": auc, "f1": f1})
        fitted_pipelines[name] = pipe

    results_df = pd.DataFrame(results).sort_values("roc_auc", ascending=False)
    results_df.to_csv(COMPARISON_OUT, index=False)
    print(f"\nSaved model comparison to {COMPARISON_OUT}")
    print(results_df)

    best_name = results_df.iloc[0]["model"]
    best_pipeline = fitted_pipelines[best_name]
    joblib.dump(best_pipeline, MODEL_OUT)
    print(f"\nBest model: {best_name} -> saved to {MODEL_OUT}")


if __name__ == "__main__":
    main()