"""Exporta o modelo e um exemplo de cada sinal para a demo no navegador (pasta web).

modelo.bin    nós das árvores: corte (float32), atributo (int16) e filho direito (uint16)
exemplos.bin  um sinal de cada classe: x e y em uint16, na ordem de modelo.json

Uso: python -m libras.export_web   (rode libras.train antes)
"""

import json

import joblib
import numpy as np

from . import dataset, features
from .config import CLASSES, FRAMES, MODEL_PATH, POINTS, REPORTS, ROOT

WEB = ROOT / "web"
# Exemplos escolhidos à mão. Em "vacina", a gravação que a regra geral escolheria (seq 0) mostra "sapo".
EXAMPLES = {"vacina": 13}
SCALE = 16384  # permite coordenadas de -1 a 3; o MediaPipe às vezes sai da imagem


def round_down(values: np.ndarray) -> np.ndarray:
    """float64 -> float32 sem passar do valor, para `x <= corte` dar o mesmo resultado."""
    out = values.astype(np.float32)
    return np.where(out > values, np.nextafter(out, np.float32(-np.inf)), out).astype(np.float32)


def pack_forest(model) -> tuple[bytes, list[int]]:
    """O filho esquerdo é sempre o nó seguinte. Uma folha guarda -(classe + 1)."""
    thresholds, columns, rights, sizes = [], [], [], []
    for tree in (e.tree_ for e in model.estimators_):
        leaf = tree.children_left < 0
        votes = tree.value.reshape(tree.node_count, -1)
        inner = np.flatnonzero(~leaf)
        if not np.array_equal(tree.children_left[inner], inner + 1):
            raise ValueError("a ordem dos nós mudou nesta versão do scikit-learn")
        if not np.allclose(votes[leaf].max(1), votes[leaf].sum(1)):
            raise ValueError("há folhas com mais de um sinal; o formato não guarda isso")
        thresholds.append(np.where(leaf, 0, round_down(tree.threshold)).astype("<f4"))
        columns.append(np.where(leaf, -(votes.argmax(1) + 1), tree.feature).astype("<i2"))
        rights.append(np.where(leaf, 0, tree.children_right).astype("<u2"))
        sizes.append(tree.node_count)
    return b"".join(np.concatenate(part).tobytes() for part in (thresholds, columns, rights)), sizes


def pick_examples(x, df) -> list[int]:
    """Gravação de webcam com as mãos visíveis por mais tempo, uma por sinal."""
    picked = []
    for sign in CLASSES:
        rows = df[(df["source"] == "webcam") & (df["sign"] == sign)]
        if sign in EXAMPLES:
            rows = rows[rows["seq"] == EXAMPLES[sign]]
        picked.append(int(rows["any_hand"].idxmax()))
    return picked


def main():
    bundle = joblib.load(MODEL_PATH)
    x, _, df = dataset.load()
    data, sizes = pack_forest(bundle["model"])

    points = x[pick_examples(x, df)].reshape(len(CLASSES), FRAMES, POINTS, 3)
    seen = points.any(axis=-1)
    packed = np.clip(np.round((points[..., :2] + 1) * SCALE), 1, 65535)
    packed = np.where(seen[..., None], packed, 0).astype("<u2")  # zero = ponto ausente

    # A conferência usa exatamente o que o navegador vai ler.
    restored = np.zeros_like(points)
    restored[..., :2] = np.where(seen[..., None], packed / SCALE - 1, 0)
    probs = bundle["model"].predict_proba(features.tabular(restored.reshape(len(CLASSES), FRAMES, -1)))

    metrics = json.loads((REPORTS / "metrics.json").read_text(encoding="utf-8"))
    info = {
        "classes": CLASSES,
        "threshold": bundle["threshold"],
        "trees": sizes,
        "scale": SCALE,
        "session_accuracy": metrics["experiments"][metrics["final_model"]]["session_accuracy"],
        "expected": probs.round(6).tolist(),
    }
    WEB.mkdir(exist_ok=True)
    (WEB / "modelo.bin").write_bytes(data)
    (WEB / "exemplos.bin").write_bytes(packed.tobytes())
    (WEB / "modelo.json").write_text(json.dumps(info, ensure_ascii=False) + "\n", encoding="utf-8")
    print("acerto nos exemplos:", (probs.argmax(1) == np.arange(len(CLASSES))).mean(), probs.max(1).round(2))
    print(f"modelo.bin: {len(data) / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
