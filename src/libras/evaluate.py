"""Avaliação oficial. Escreve reports/metrics.json e as figuras.

Responde a cinco perguntas:
1. quanto a divisão aleatória infla o resultado?
2. quais atributos e modelos funcionam em uma gravação nova?
3. e com outras pessoas, em outro ambiente?
4. e se o sinal não estiver no centro da janela, como acontece ao vivo?
5. qual confiança mínima o aplicativo deve exigir?

Uso: python -m libras.evaluate
"""

import json

import numpy as np
from joblib import Parallel, delayed
from sklearn.metrics import confusion_matrix, f1_score
from sklearn.model_selection import StratifiedKFold

from . import dataset, features, models
from .config import CLASSES, REPORTS, SEED
from .splits import session_folds

TARGET_PRECISION = 0.99
SHIFT = 20  # quadros, cerca de 1,3 s

# nome: (modelo, atributos, cópias deslocadas no treino). None: sem aumento de dados.
EXPERIMENTS = {
    "cena, sem mãos": (models.extra_trees, features.scene_only, None),
    "extra trees, bruto": (models.extra_trees, features.raw_tabular, None),
    "extra trees, normalizado": (models.extra_trees, features.tabular, None),
    "logística, normalizado + espelho": (models.logistic, features.tabular, 0),
    "random forest, normalizado + espelho": (models.random_forest, features.tabular, 0),
    "extra trees, normalizado + espelho": (models.extra_trees, features.tabular, 0),
    "extra trees, normalizado + espelho + deslocamento": (models.extra_trees, features.tabular, 3),
}
FINAL = "extra trees, normalizado + espelho + deslocamento"


def fit(name, x, y, rows):
    make, transform, copies = EXPERIMENTS[name]
    data = x[rows]
    if copies is not None:  # o aumento de dados acontece só dentro do treino
        data = features.augment(data, copies)
    model = make().fit(transform(data), np.tile(y[rows], len(data) // rows.sum()))
    return lambda new: model.predict_proba(transform(new))


def cross_predict(name, x, y, folds, shifts=(0,)):
    """Previsão de cada amostra por um modelo que não a viu. Fold -1 não é testado.

    Devolve (deslocamentos, amostras, sinais).
    """
    probs = np.full((len(shifts), len(x), len(CLASSES)), np.nan)
    for k in np.unique(folds[folds >= 0]):
        test = folds == k
        predict = fit(name, x, y, ~test)
        for i, frames in enumerate(shifts):
            probs[i, test] = predict(features.shift(x[test], frames))
    return probs


def random_folds(y):
    folds = np.empty(len(y), dtype=int)
    split = StratifiedKFold(5, shuffle=True, random_state=SEED).split(y, y)
    for k, (_, test) in enumerate(split):
        folds[test] = k
    return folds


def session_interval(correct, sessions, n=2000):
    """Intervalo de 95% sorteando sessões inteiras, e não amostras soltas."""
    rng = np.random.default_rng(SEED)
    groups = [correct[sessions == s] for s in np.unique(sessions)]
    draws = [
        np.concatenate([groups[i] for i in rng.integers(0, len(groups), len(groups))]).mean()
        for _ in range(n)
    ]
    return np.percentile(draws, [2.5, 97.5]).tolist()


def threshold_table(probs, y):
    best, hit = probs.max(1), probs.argmax(1) == y
    rows = []
    for t in np.arange(0.2, 0.96, 0.05):
        kept = best >= t
        rows.append({
            "threshold": round(float(t), 2),
            "coverage": float(kept.mean()),
            "precision": float(hit[kept].mean()) if kept.any() else None,
        })
    return rows


def choose_threshold(rows):
    """Menor corte a partir do qual a precisão nunca fica abaixo da meta."""
    chosen = rows[-1]["threshold"]
    for row in reversed(rows):
        if row["precision"] is not None and row["precision"] < TARGET_PRECISION:
            break
        chosen = row["threshold"]
    return chosen


def run(name, x, y, by_session, by_chance):
    webcam = by_session >= 0
    chance = cross_predict(name, x, y, by_chance)[0].argmax(1)
    probs = cross_predict(name, x, y, by_session, (0, -SHIFT, SHIFT))[:, webcam]
    hits = probs.argmax(2) == y[webcam]
    studio = fit(name, x, y, webcam)(x[~webcam]).argmax(1)
    result = {
        "random_accuracy": float((chance == y).mean()),
        "session_accuracy": float(hits[0].mean()),
        "session_macro_f1": float(f1_score(y[webcam], probs[0].argmax(1), average="macro")),
        "shifted_accuracy": float(hits[1:].mean()),
        "studio_accuracy": float((studio == y[~webcam]).mean()),
    }
    print(name, {k: round(v, 3) for k, v in result.items()}, flush=True)
    return result, probs


def main():
    from . import plots

    x, y, df = dataset.load()
    by_session, by_chance = session_folds(df), random_folds(y)
    webcam = by_session >= 0
    runs = Parallel(n_jobs=4)(
        delayed(run)(name, x, y, by_session, by_chance) for name in EXPERIMENTS
    )
    results = {name: result for name, (result, _) in zip(EXPERIMENTS, runs, strict=True)}
    probs = runs[list(EXPERIMENTS).index(FINAL)][1]

    truth, pred = y[webcam], probs[0].argmax(1)
    # O corte é escolhido com sinais centrados e deslocados, como no uso real.
    table = threshold_table(probs.reshape(-1, len(CLASSES)), np.tile(truth, len(probs)))
    matrix = confusion_matrix(truth, pred)
    metrics = {
        "samples": {"total": len(y), "webcam": int(webcam.sum()), "studio": int((~webcam).sum())},
        "experiments": results,
        "final_model": FINAL,
        "session_ci95": session_interval(pred == truth, df["session"][webcam].to_numpy()),
        "recall_by_sign": {
            sign: round(float(matrix[i, i] / matrix[i].sum()), 3) for i, sign in enumerate(CLASSES)
        },
        "threshold": choose_threshold(table),
        "threshold_table": table,
    }
    lstm = REPORTS / "lstm_baseline.json"
    if lstm.exists():
        metrics["lstm_v1"] = json.loads(lstm.read_text(encoding="utf-8"))
    text = json.dumps(metrics, indent=2, ensure_ascii=False)
    (REPORTS / "metrics.json").write_text(text + "\n", encoding="utf-8")
    plots.all_figures(metrics, matrix)
    print("IC 95%:", metrics["session_ci95"], "| confiança mínima:", metrics["threshold"])


if __name__ == "__main__":
    main()
