"""Treina o modelo final com todos os dados e salva em models/sinais.joblib.

Uso: python -m libras.train   (rode libras.evaluate antes)
"""

import json

import joblib
import numpy as np
import sklearn

from . import dataset, features
from .config import CLASSES, MODEL_PATH, REPORTS
from .evaluate import EXPERIMENTS, FINAL


def main():
    metrics = json.loads((REPORTS / "metrics.json").read_text(encoding="utf-8"))
    x, y, _ = dataset.load()
    make, transform, copies = EXPERIMENTS[FINAL]
    data = features.augment(x, copies)
    model = make().fit(transform(data), np.tile(y, len(data) // len(x)))
    MODEL_PATH.parent.mkdir(exist_ok=True)
    bundle = {
        "model": model,
        "classes": CLASSES,
        "threshold": metrics["threshold"],
        "session_accuracy": metrics["experiments"][metrics["final_model"]]["session_accuracy"],
        "sklearn": sklearn.__version__,
    }
    joblib.dump(bundle, MODEL_PATH, compress=3)
    print(f"{MODEL_PATH.name}: {MODEL_PATH.stat().st_size / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
