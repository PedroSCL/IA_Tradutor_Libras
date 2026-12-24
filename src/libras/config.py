"""Constantes e caminhos do projeto."""

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA_RAW = Path(os.environ.get("LIBRAS_RAW", ROOT / "data" / "raw"))
DATA_PROCESSED = ROOT / "data" / "processed"
MANIFEST = ROOT / "data" / "manifest.csv"
MODEL_PATH = ROOT / "models" / "sinais.joblib"
REPORTS = ROOT / "reports"
FIGURES = REPORTS / "figures"

CLASSES = [
    "abacaxi", "ajuda", "amarelo", "cachorro", "casa", "cinco",
    "desculpa", "obrigado", "precisar", "sapo", "vacina",
]

# Cada quadro: pose (33) + mão esquerda (21) + mão direita (21), com x, y e z.
FRAMES = 60
POINTS = 75
RAW_FEATURES = POINTS * 3
# As gravações levavam cerca de 4 s para 60 quadros. O app usa o mesmo tempo,
# em vez de contar quadros, para não depender da velocidade do computador.
WINDOW_SECONDS = 4.0
POSE = slice(0, 33)
LEFT_HAND = slice(33, 54)
RIGHT_HAND = slice(54, 75)

SEED = 42
