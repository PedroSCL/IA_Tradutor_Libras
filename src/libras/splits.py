"""Divisões de treino e teste que respeitam a sessão de gravação."""

import numpy as np
import pandas as pd


def session_folds(df: pd.DataFrame) -> np.ndarray:
    """Fold 0 ou 1 para amostras de webcam; -1 para estúdio (sempre no treino).

    Cada fold testa sessões que não aparecem no treino. Sinais gravados em uma
    sessão só (amarelo e precisar) são cortados ao meio no tempo, o que é uma
    prova mais fácil. Essa limitação é dos dados e está no README.
    """
    fold = pd.Series(-1, index=df.index)
    for _, g in df[df["source"] == "webcam"].groupby("sign"):
        g = g.sort_values(["recorded_at", "seq"])
        sessions = list(dict.fromkeys(g["session"]))
        if len(sessions) > 1:
            fold.loc[g.index] = [min(sessions.index(s), 1) for s in g["session"]]
        else:
            fold.loc[g.index] = (np.arange(len(g)) >= len(g) // 2).astype(int)
    return fold.to_numpy()
