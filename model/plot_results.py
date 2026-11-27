"""Visualise the evaluation metrics of all 5 models.

Reads results/model_comparison.csv (written by run_all_models.py) and the saved models,
and produces:
    results/metrics_bar_chart.png     - grouped bars, all 6 metrics for every model
    results/metrics_heatmap.png       - same numbers as a colour-coded table
    results/confusion_matrices.png    - test-set confusion matrix of each saved model

Run from the project folder (after run_all_models.py):
    python model/plot_results.py
"""
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from sklearn.metrics import ConfusionMatrixDisplay

from data_prep import CODED_ID_FEATURES, PROJECT_DIR, TARGET, TEST_CSV
from evaluation import SAVED_DIR

RESULTS = PROJECT_DIR / "results"
METRICS = ["Accuracy", "AUC", "Precision", "Recall", "F1", "MCC"]


def bar_chart(table):
    ax = table[METRICS].plot.bar(figsize=(13, 5.5), rot=0, width=0.82, colormap="tab10")
    for bars in ax.containers:
        ax.bar_label(bars, fmt="%.2f", fontsize=6.5, padding=1)
    ax.axhline(0, color="black", linewidth=0.6)
    ax.set_ylim(min(-0.05, table[METRICS].min().min() - 0.05), 1.05)
    ax.set_ylabel("Score (test set)")
    ax.set_xlabel("")
    ax.set_title("Diabetes 130-US Hospitals - evaluation metrics per model")
    ax.legend(ncol=6, loc="upper center", bbox_to_anchor=(0.5, -0.07), frameon=False)
    plt.tight_layout()
    plt.savefig(RESULTS / "metrics_bar_chart.png", dpi=130)
    plt.close()


def heatmap(table):
    plt.figure(figsize=(9, 4))
    sns.heatmap(table[METRICS], annot=True, fmt=".3f", cmap="YlGnBu", vmin=0, vmax=1,
                linewidths=0.5, cbar_kws={"label": "score"})
    plt.title("Diabetes - metric comparison (higher is better)")
    plt.ylabel("")
    plt.tight_layout()
    plt.savefig(RESULTS / "metrics_heatmap.png", dpi=130)
    plt.close()


def load_test_data():
    # Same reading rules as training: "None" is a real category, coded IDs are strings
    test = pd.read_csv(TEST_CSV, keep_default_na=False, na_values=[""],
                       dtype={c: str for c in CODED_ID_FEATURES})
    return test.drop(columns=TARGET), test[TARGET]


def confusion_matrices(model_names):
    X_test, y_test = load_test_data()
    fig, axes = plt.subplots(1, len(model_names), figsize=(4 * len(model_names), 3.8))
    for ax, name in zip(axes, model_names):
        stem = name.lower().replace(" ", "_").replace("(", "").replace(")", "")
        model = joblib.load(SAVED_DIR / f"{stem}.joblib")
        ConfusionMatrixDisplay.from_predictions(
            y_test, model.predict(X_test), display_labels=["No <30d", "Readmit <30d"],
            ax=ax, colorbar=False, cmap="Blues", values_format=",")
        ax.set_title(name, fontsize=10)
    fig.suptitle("Confusion matrices on test_data.csv")
    fig.tight_layout()
    fig.savefig(RESULTS / "confusion_matrices.png", dpi=120)
    plt.close(fig)


if __name__ == "__main__":
    comparison = pd.read_csv(RESULTS / "model_comparison.csv", index_col="ML Model Name")
    bar_chart(comparison)
    heatmap(comparison)
    confusion_matrices(list(comparison.index))
    print("Saved: results/metrics_bar_chart.png, results/metrics_heatmap.png, "
          "results/confusion_matrices.png")
