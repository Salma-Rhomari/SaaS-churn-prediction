"""
04_evaluation.py
------------------
Loads the best saved model + held-out test set, and produces:
    - Classification report (precision/recall/F1 per class)
    - Confusion matrix plot
    - ROC curve plot

Run:
    python src/04_evaluation.py
Input:
    outputs/models/best_model.pkl
    data/train_test_split.pkl
Output:
    outputs/figures/confusion_matrix.png
    outputs/figures/roc_curve.png
"""

import joblib
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    RocCurveDisplay,
    classification_report,
    confusion_matrix,
    roc_auc_score,
)

MODEL_PATH = "outputs/models/best_model.pkl"
SPLIT_PATH = "data/train_test_split.pkl"


def main():
    pipe = joblib.load(MODEL_PATH)
    X_train, X_test, y_train, y_test = joblib.load(SPLIT_PATH)

    y_pred = pipe.predict(X_test)
    y_proba = pipe.predict_proba(X_test)[:, 1]

    print("=== Classification report ===")
    print(classification_report(y_test, y_pred, target_names=["No churn", "Churn"]))

    auc = roc_auc_score(y_test, y_proba)
    print(f"ROC-AUC: {auc:.4f}")

    # Confusion matrix
    cm = confusion_matrix(y_test, y_pred)
    fig, ax = plt.subplots(figsize=(5, 4.5))
    ConfusionMatrixDisplay(cm, display_labels=["No churn", "Churn"]).plot(
        ax=ax, cmap="Blues", colorbar=False
    )
    ax.set_title("Confusion Matrix")
    plt.tight_layout()
    plt.savefig("outputs/figures/confusion_matrix.png", bbox_inches="tight")
    plt.close()

    # ROC curve
    fig, ax = plt.subplots(figsize=(5.5, 4.5))
    RocCurveDisplay.from_predictions(y_test, y_proba, ax=ax, name="Best model")
    ax.plot([0, 1], [0, 1], linestyle="--", color="gray", label="Random")
    ax.set_title(f"ROC Curve (AUC = {auc:.3f})")
    ax.legend()
    plt.tight_layout()
    plt.savefig("outputs/figures/roc_curve.png", bbox_inches="tight")
    plt.close()

    print("\nSaved plots to outputs/figures/")


if __name__ == "__main__":
    main()