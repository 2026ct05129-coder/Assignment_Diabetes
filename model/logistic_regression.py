"""Model 1 - Logistic Regression (scaled features, class weights for the 9% positive class)."""
from sklearn.linear_model import LogisticRegression

from data_prep import SEED
from evaluation import train_and_evaluate

MODEL_NAME = "Logistic Regression"


def build_model():
    return LogisticRegression(C=0.5, class_weight="balanced", max_iter=2000,
                              solver="lbfgs", random_state=SEED)


if __name__ == "__main__":
    train_and_evaluate(MODEL_NAME, build_model(), needs_scaling=True)
