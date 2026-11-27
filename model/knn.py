"""Model 3 - K-Nearest Neighbour (distance based -> scaled features are required)."""
from sklearn.neighbors import KNeighborsClassifier

from evaluation import train_and_evaluate

MODEL_NAME = "kNN"


def build_model():
    # kNN has no class_weight option; distance weighting gives closer neighbours more say
    return KNeighborsClassifier(n_neighbors=25, weights="distance", n_jobs=-1)


if __name__ == "__main__":
    train_and_evaluate(MODEL_NAME, build_model(), needs_scaling=True)
