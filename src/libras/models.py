"""Modelos comparados no projeto."""

from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .config import CLASSES, FRAMES, SEED


def logistic():
    return make_pipeline(StandardScaler(), LogisticRegression(C=0.05, max_iter=400))


def random_forest():
    return RandomForestClassifier(300, n_jobs=-1, random_state=SEED)


def extra_trees():
    return ExtraTreesClassifier(300, n_jobs=-1, random_state=SEED)


def lstm(n_features: int):
    """A rede da primeira versão do projeto, com a mesma arquitetura."""
    import tensorflow as tf

    k = tf.keras.layers
    model = tf.keras.Sequential([
        k.Input((FRAMES, n_features)),
        k.LSTM(64, return_sequences=True), k.BatchNormalization(), k.Dropout(0.3),
        k.LSTM(128, return_sequences=True), k.BatchNormalization(), k.Dropout(0.3),
        k.LSTM(64), k.Dropout(0.3),
        k.Dense(64, activation="relu"), k.Dropout(0.15),
        k.Dense(len(CLASSES), activation="softmax"),
    ])
    model.compile("adam", "sparse_categorical_crossentropy", metrics=["accuracy"])
    return model
