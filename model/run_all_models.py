"""Train and evaluate all 5 models, then write the comparison table.

Run from the project folder:
    python model/run_all_models.py
"""
import pandas as pd

import decision_tree
import knn
import logistic_regression
import naive_bayes
import random_forest
from evaluation import PROJECT_DIR, train_and_evaluate

MODELS = [
    (logistic_regression, True),
    (decision_tree, False),
    (knn, True),
    (naive_bayes, True),
    (random_forest, False),
]

if __name__ == "__main__":
    rows = []
    for module, scaled in MODELS:
        scores = train_and_evaluate(module.MODEL_NAME, module.build_model(), needs_scaling=scaled)
        rows.append({"ML Model Name": module.MODEL_NAME, **scores})

    table = pd.DataFrame(rows).set_index("ML Model Name").round(4)
    out_file = PROJECT_DIR / "results" / "model_comparison.csv"
    table.to_csv(out_file)
    print("\n=== Comparison table (test set) ===")
    print(table.to_string())
    print(f"\nSaved -> results/{out_file.name}")
