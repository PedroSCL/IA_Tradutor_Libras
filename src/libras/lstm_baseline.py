"""Mede a LSTM da primeira versão em sessões que ela não viu.

Precisa do TensorFlow (requirements-lstm.txt). Os folds são independentes e
podem rodar em paralelo:

    python -m libras.lstm_baseline 0
    python -m libras.lstm_baseline 1
    python -m libras.lstm_baseline juntar
"""

import json
import sys

try:  # no Windows, o TensorFlow precisa ser importado antes do scikit-learn
    import tensorflow as tf
except ImportError:
    tf = None

import numpy as np
from sklearn.model_selection import train_test_split

from . import dataset, models
from .config import RAW_FEATURES, REPORTS, SEED
from .splits import session_folds

PUBLISHED = 0.9935  # acurácia da v1: divisão aleatória, com o teste usado como validação


def part(fold):
    return REPORTS / f"lstm_fold{fold}.json"


def run(fold: int):
    tf.config.threading.set_intra_op_parallelism_threads(4)
    tf.keras.utils.set_random_seed(SEED)
    x, y, df = dataset.load()
    folds = session_folds(df)
    train, val = train_test_split(
        np.flatnonzero(folds != fold), test_size=0.15, random_state=SEED, stratify=y[folds != fold]
    )
    c = tf.keras.callbacks
    model = models.lstm(RAW_FEATURES)
    history = model.fit(
        x[train], y[train], validation_data=(x[val], y[val]),
        epochs=200, batch_size=32, verbose=0,
        callbacks=[
            c.EarlyStopping(monitor="val_loss", patience=30, restore_best_weights=True),
            c.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=10),
        ],
    )
    test = folds == fold
    hits = model.predict(x[test], verbose=0).argmax(1) == y[test]
    validation = model.predict(x[val], verbose=0).argmax(1) == y[val]
    result = {
        "epochs": len(history.epoch), "hits": int(hits.sum()), "n": int(test.sum()),
        "session_accuracy": float(hits.mean()), "validation_accuracy": float(validation.mean()),
    }
    part(fold).write_text(json.dumps(result), encoding="utf-8")
    print(fold, result)


def merge():
    parts = [json.loads(part(k).read_text(encoding="utf-8")) for k in (0, 1)]
    result = {
        "random_accuracy": PUBLISHED,
        "session_accuracy": sum(p["hits"] for p in parts) / sum(p["n"] for p in parts),
        "folds": parts,
    }
    (REPORTS / "lstm_baseline.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    for k in (0, 1):
        part(k).unlink()
    print(result)


if __name__ == "__main__":
    merge() if sys.argv[1] == "juntar" else run(int(sys.argv[1]))
