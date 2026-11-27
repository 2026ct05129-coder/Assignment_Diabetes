"""Model 5 - Random Forest ensemble (bagged decision trees, no scaling needed)."""
from sklearn.ensemble import RandomForestClassifier

from data_prep import SEED
from evaluation import train_and_evaluate

MODEL_NAME = "Random Forest (Ensemble)"


def build_model():
    return RandomForestClassifier(n_estimators=300, max_depth=12, min_samples_leaf=20,
                                  class_weight="balanced_subsample", n_jobs=-1,
                                  random_state=SEED)


if __name__ == "__main__":
    train_and_evaluate(MODEL_NAME, build_model(), needs_scaling=False)
