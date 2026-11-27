"""Model 4 - Gaussian Naive Bayes (mix of scaled numeric and one-hot features)."""
from sklearn.naive_bayes import GaussianNB

from evaluation import train_and_evaluate

MODEL_NAME = "Naive Bayes"


def build_model():
    # var_smoothing raised from the default so near-constant one-hot columns do not dominate
    return GaussianNB(var_smoothing=1e-2)


if __name__ == "__main__":
    train_and_evaluate(MODEL_NAME, build_model(), needs_scaling=True)
