
import joblib
import pandas as pd
from scipy.stats import randint, uniform
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import f1_score, roc_auc_score
from sklearn.model_selection import RandomizedSearchCV, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBClassifier

IN_PATH = "data/features_data.csv"
MODEL_OUT = "outputs/models/best_model.pkl"
BASELINE_COMPARISON = "outputs/models/model_comparison.csv"
RESULTS_OUT = "outputs/models/optimization_results.csv"

TARGET = "Churn_flag"
DROP_COLS = ["Churn", "Churn_flag"]


def build_preprocessor(X: pd.DataFrame) -> ColumnTransformer:
    categorical_cols = X.select_dtypes(include=["object", "category"]).columns.tolist()
    numeric_cols = X.select_dtypes(include=["int64", "float64"]).columns.tolist()
    return ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), numeric_cols),
            ("cat", OneHotEncoder(handle_unknown="ignore", drop="if_binary"), categorical_cols),
        ]
    )


def main():
    df = pd.read_csv(IN_PATH)
    X = df.drop(columns=DROP_COLS)
    y = df[TARGET]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42
    )

    preprocessor = build_preprocessor(X)
    neg, pos = (y_train == 0).sum(), (y_train == 1).sum()
    scale_pos_weight = neg / pos

    search_spaces = {
        "Random Forest (tuned)": (
            RandomForestClassifier(class_weight="balanced", random_state=42, n_jobs=1),
            {
                "classifier__n_estimators": randint(150, 350),
                "classifier__max_depth": randint(4, 12),
                "classifier__min_samples_split": randint(2, 10),
                "classifier__min_samples_leaf": randint(1, 6),
                "classifier__max_features": ["sqrt", "log2", None],
            },
        ),
        "XGBoost (tuned)": (
            XGBClassifier(
                scale_pos_weight=scale_pos_weight, eval_metric="logloss",
                random_state=42, n_jobs=1
            ),
            {
                "classifier__n_estimators": randint(100, 300),
                "classifier__max_depth": randint(3, 7),
                "classifier__learning_rate": uniform(0.03, 0.17),
                "classifier__subsample": uniform(0.6, 0.4),
                "classifier__colsample_bytree": uniform(0.6, 0.4),
            },
        ),
    }

    results = []
    fitted = {}

    for name, (clf, param_dist) in search_spaces.items():
        pipe = Pipeline(steps=[("preprocessor", preprocessor), ("classifier", clf)])

        search = RandomizedSearchCV(
            pipe, param_distributions=param_dist,
            n_iter=8, cv=3, scoring="roc_auc",
            random_state=42, n_jobs=1, verbose=0,
        )
        search.fit(X_train, y_train)

        best_pipe = search.best_estimator_
        y_proba = best_pipe.predict_proba(X_test)[:, 1]
        y_pred = best_pipe.predict(X_test)

        auc = roc_auc_score(y_test, y_proba)
        f1 = f1_score(y_test, y_pred)

        print(f"{name:24s} | CV ROC-AUC: {search.best_score_:.4f} | "
              f"Test ROC-AUC: {auc:.4f} | Test F1: {f1:.4f}")
        print(f"  Best params: {search.best_params_}\n")

        results.append({
            "model": name, "cv_roc_auc": search.best_score_,
            "test_roc_auc": auc, "test_f1": f1,
        })
        fitted[name] = best_pipe

    results_df = pd.DataFrame(results).sort_values("test_roc_auc", ascending=False)
    results_df.to_csv(RESULTS_OUT, index=False)
    print(f"Saved tuning results to {RESULTS_OUT}")
    print(results_df)

    current_best_auc = None
    try:
        baseline_df = pd.read_csv(BASELINE_COMPARISON)
        current_best_auc = baseline_df["roc_auc"].max()
        print(f"\nCurrent best (untuned) ROC-AUC: {current_best_auc:.4f}")
    except FileNotFoundError:
        print("\nNo baseline comparison file found -- skipping comparison.")

    best_tuned_name = results_df.iloc[0]["model"]
    best_tuned_auc = results_df.iloc[0]["test_roc_auc"]
    best_tuned_pipe = fitted[best_tuned_name]

    if current_best_auc is None or best_tuned_auc > current_best_auc:
        joblib.dump(best_tuned_pipe, MODEL_OUT)
        print(f"\n✅ {best_tuned_name} improved ROC-AUC "
              f"({best_tuned_auc:.4f} > {current_best_auc}) -> "
              f"overwrote {MODEL_OUT}")
    else:
        print(f"\n⚠️ Tuning did not beat the existing model "
              f"({best_tuned_auc:.4f} <= {current_best_auc:.4f}) -> "
              f"keeping the original {MODEL_OUT} unchanged.")


if __name__ == "__main__":
    main()