
import joblib
import matplotlib.pyplot as plt
import shap

MODEL_PATH = "outputs/models/best_model.pkl"
SPLIT_PATH = "data/train_test_split.pkl"


def main():
    pipe = joblib.load(MODEL_PATH)
    X_train, X_test, y_train, y_test = joblib.load(SPLIT_PATH)

    preprocessor = pipe.named_steps["preprocessor"]
    classifier = pipe.named_steps["classifier"]

    # Transform a sample of the test set through the preprocessing pipeline
    # (SHAP needs to work on the numeric matrix the model actually sees).
    sample = X_test.sample(n=min(300, len(X_test)), random_state=42)
    X_transformed = preprocessor.transform(sample)

    feature_names = preprocessor.get_feature_names_out()

    # TreeExplainer works for Random Forest / XGBoost. Falls back to a
    # model-agnostic Explainer for other model types (e.g. Logistic Regression).
    try:
        explainer = shap.TreeExplainer(classifier)
        shap_values = explainer.shap_values(X_transformed)
        # Different shap versions return this differently for binary classifiers:
        #   - list of 2 arrays [class0, class1]              -> take class 1
        #   - 3D array (n_samples, n_features, n_classes)     -> take [..., 1]
        #   - 2D array (n_samples, n_features)                -> already class 1
        if isinstance(shap_values, list):
            shap_values = shap_values[1]
        elif shap_values.ndim == 3:
            shap_values = shap_values[:, :, 1]
    except Exception:
        explainer = shap.Explainer(classifier.predict_proba, X_transformed)
        shap_values = explainer(X_transformed).values[:, :, 1]

    # --- Global feature importance bar chart ---
    plt.figure(figsize=(8, 6))
    shap.summary_plot(
        shap_values, X_transformed, feature_names=feature_names,
        plot_type="bar", show=False
    )
    plt.title("Global Feature Importance (mean |SHAP value|)")
    plt.tight_layout()
    plt.savefig("outputs/figures/shap_feature_importance.png", bbox_inches="tight")
    plt.close()

    # --- Beeswarm summary plot (shows direction of effect too) ---
    plt.figure(figsize=(8, 6))
    shap.summary_plot(
        shap_values, X_transformed, feature_names=feature_names, show=False
    )
    plt.tight_layout()
    plt.savefig("outputs/figures/shap_summary.png", bbox_inches="tight")
    plt.close()

    print("Saved SHAP plots to outputs/figures/")


if __name__ == "__main__":
    main()