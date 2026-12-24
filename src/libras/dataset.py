"""Catálogo (manifest) e carga dos dados.

O catálogo guarda de onde veio cada amostra. Sem ele não dá para separar treino
e teste por sessão de gravação, e a acurácia sai inflada.

Uso: python -m libras.dataset   (precisa de data/raw ou da variável LIBRAS_RAW)
"""

import json

import numpy as np
import pandas as pd

from .config import CLASSES, DATA_PROCESSED, DATA_RAW, FRAMES, LEFT_HAND, MANIFEST, POINTS, RIGHT_HAND
from .features import resample

SESSION_GAP = pd.Timedelta(minutes=8)
WEBCAM_LENGTHS = (60, 90)  # os coletores da v1 gravavam um número fixo de quadros


def assign_sessions(df: pd.DataFrame) -> pd.Series:
    """Nova sessão quando o mesmo sinal fica mais de 8 minutos sem gravação."""
    session = pd.Series(index=df.index, dtype=object)
    for (sign, source), g in df.groupby(["sign", "source"]):
        g = g.sort_values(["recorded_at", "seq"])
        number = (g["recorded_at"].diff() > SESSION_GAP).cumsum()
        session.loc[g.index] = [f"{sign}-{source}-{i}" for i in number]
    return session


def origin(folder, n_frames: int) -> tuple[str, pd.Timestamp]:
    """Fonte e horário. A coleta nova grava meta.json; na v1 isso é inferido.

    Na v1, a fonte sai da quantidade de quadros e o horário (UTC) sai da data do arquivo.
    """
    meta = folder / "meta.json"
    if meta.exists():
        info = json.loads(meta.read_text(encoding="utf-8"))
        return info["source"], pd.Timestamp(info["recorded_at"])
    saved = pd.Timestamp((folder / "keypoints.npy").stat().st_mtime, unit="s").floor("s")
    return "webcam" if n_frames in WEBCAM_LENGTHS else "estudio", saved


def build() -> tuple[np.ndarray, pd.DataFrame]:
    x, rows = [], []
    for sign in CLASSES:
        # Ordem alfabética das pastas: é a ordem do X.npy já publicado.
        for folder in sorted(p for p in (DATA_RAW / sign).iterdir() if p.name.isdigit()):
            path = folder / "keypoints.npy"
            if not path.exists():
                continue
            seq = np.load(path)
            points = seq.reshape(len(seq), POINTS, 3)
            left = points[:, LEFT_HAND].any(axis=(1, 2))
            right = points[:, RIGHT_HAND].any(axis=(1, 2))
            source, recorded_at = origin(folder, len(seq))
            x.append(resample(seq))
            rows.append({
                "sign": sign,
                "seq": int(folder.name),
                "recorded_at": recorded_at,
                "source": source,
                "n_frames": len(seq),
                "left_hand": round(left.mean(), 3),
                "right_hand": round(right.mean(), 3),
                "any_hand": round((left | right).mean(), 3),
            })
    df = pd.DataFrame(rows)
    df.insert(4, "session", assign_sessions(df))
    return np.asarray(x, dtype=np.float32), df


def validate(x: np.ndarray, y: np.ndarray, df: pd.DataFrame) -> None:
    """Falha cedo se os dados não baterem com o catálogo."""
    problems = []
    if x.shape != (len(df), FRAMES, POINTS * 3):
        problems.append(f"X tem formato {x.shape}, esperado {(len(df), FRAMES, POINTS * 3)}")
    elif not np.isfinite(x).all():
        problems.append("X contém NaN ou infinito")
    elif len(np.unique(x.reshape(len(x), -1), axis=0)) != len(x):
        problems.append("há sequências duplicadas")
    if list(np.asarray(CLASSES)[y]) != list(df["sign"]):
        problems.append("os rótulos de y não batem com o catálogo")
    if problems:
        raise ValueError("Dados inválidos: " + "; ".join(problems))


def load() -> tuple[np.ndarray, np.ndarray, pd.DataFrame]:
    if not (DATA_PROCESSED / "X.npy").exists():
        raise FileNotFoundError("Baixe X.npy e y.npy para data/processed (link no README).")
    x, y = np.load(DATA_PROCESSED / "X.npy"), np.load(DATA_PROCESSED / "y.npy")
    df = pd.read_csv(MANIFEST, parse_dates=["recorded_at"])
    validate(x, y, df)
    return x, y, df


def main():
    x, df = build()
    y = df["sign"].map(CLASSES.index).to_numpy(np.int32)
    validate(x, y, df)
    DATA_PROCESSED.mkdir(parents=True, exist_ok=True)
    np.save(DATA_PROCESSED / "X.npy", x)
    np.save(DATA_PROCESSED / "y.npy", y)
    df.to_csv(MANIFEST, index=False)
    print(df.groupby(["sign", "source"])["session"].agg(["size", "nunique"]))


if __name__ == "__main__":
    main()
