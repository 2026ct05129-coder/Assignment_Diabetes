"""Model 2 - Decision Tree (no scaling needed; depth limited to reduce over-fitting)."""
from sklearn.tree import DecisionTreeClassifier

from data_prep import SEED
from evaluation import train_and_evaluate

MODEL_NAME = "Decision Tree"


def build_model():
    return DecisionTreeClassifier(max_depth=8, min_samples_leaf=50, class_weight="balanced",
                                  random_state=SEED)


if __name__ == "__main__":
    train_and_evaluate(MODEL_NAME, build_model(), needs_scaling=False)
