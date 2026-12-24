"""Transforma landmarks brutos em atributos que descrevem o sinal, não a cena.

As coordenadas do MediaPipe são relativas à imagem. Se a pessoa senta mais perto
da câmera ou mais para o lado, os números mudam mesmo com o sinal igual. Aqui
tudo passa a ser medido em relação ao corpo.
"""

import numpy as np

from .config import FRAMES, LEFT_HAND, POINTS, POSE, RIGHT_HAND, SEED

L_SHOULDER, R_SHOULDER = 11, 12
UPPER_BODY = [0, 11, 12, 13, 14, 15, 16]  # nariz, ombros, cotovelos e pulsos
STEP = 5  # usa 1 a cada 5 quadros: 12 instantes por sinal


def resample(seq: np.ndarray, n: int = FRAMES) -> np.ndarray:
    """Deixa a sequência com exatamente `n` quadros, igualmente espaçados."""
    return seq[np.linspace(0, len(seq) - 1, n).astype(int)]


def _body_frame(points: np.ndarray) -> np.ndarray:
    """Centraliza entre os ombros e divide pela largura deles (por sequência)."""
    shoulders = points[:, :, [L_SHOULDER, R_SHOULDER], :2]
    seen = shoulders.any(axis=(2, 3))
    center = np.zeros((len(points), 2), dtype=np.float32)
    width = np.ones(len(points), dtype=np.float32)
    for i, ok in enumerate(seen):
        if ok.any():
            s = shoulders[i, ok]
            center[i] = np.median(s.mean(axis=1), axis=0)
            width[i] = max(np.median(np.linalg.norm(s[:, 0] - s[:, 1], axis=-1)), 1e-3)
    xy = (points[..., :2] - center[:, None, None]) / width[:, None, None, None]
    out = np.zeros_like(xy)
    for part in (POSE, LEFT_HAND, RIGHT_HAND):  # parte ausente continua zerada
        present = points[:, :, part].any(axis=(2, 3))[..., None, None]
        out[:, :, part] = xy[:, :, part] * present
    return out


def sequence_features(x: np.ndarray) -> np.ndarray:
    """(n, 60, 225) -> (n, 60, 104): tronco, posição, forma e presença das mãos."""
    points = x.reshape(len(x), -1, POINTS, 3).astype(np.float32)
    body = _body_frame(points)
    n, t = body.shape[:2]
    blocks = [body[:, :, UPPER_BODY].reshape(n, t, -1)]
    for part in (LEFT_HAND, RIGHT_HAND):
        hand = body[:, :, part]
        present = points[:, :, part].any(axis=(2, 3))[..., None].astype(np.float32)
        shape = hand - hand[:, :, :1]  # dedos em relação ao pulso
        shape = shape / (np.abs(shape).max(axis=(2, 3), keepdims=True) + 1e-6)
        blocks += [hand[:, :, 0], shape.reshape(n, t, -1), present]
    return np.concatenate(blocks, axis=-1).astype(np.float32)


def tabular(x: np.ndarray) -> np.ndarray:
    """Uma linha por sinal, para modelos clássicos."""
    return sequence_features(x)[:, ::STEP].reshape(len(x), -1)


def raw_tabular(x: np.ndarray) -> np.ndarray:
    """As mesmas amostras no tempo, mas com as coordenadas originais."""
    return x[:, ::STEP].reshape(len(x), -1)


def scene_only(x: np.ndarray) -> np.ndarray:
    """Só a posição mediana de nariz e ombros. Não contém nenhuma mão.

    Serve de teste: um modelo que acerta com isto está reconhecendo a gravação.
    """
    points = x.reshape(len(x), -1, POINTS, 3)
    return np.median(points[:, :, [0, L_SHOULDER, R_SHOULDER], :2], axis=1).reshape(len(x), -1)


def mirror(x: np.ndarray) -> np.ndarray:
    """Simula a imagem espelhada: inverte x e troca esquerda com direita."""
    p = x.reshape(len(x), -1, POINTS, 3).copy()
    p[..., 0] = np.where(p.any(axis=-1), 1 - p[..., 0], 0)
    swap = [0, 4, 5, 6, 1, 2, 3, 8, 7, 10, 9]
    swap += [j for a in range(11, 33, 2) for j in (a + 1, a)]
    swapped = [p[:, :, swap], p[:, :, RIGHT_HAND], p[:, :, LEFT_HAND]]
    return np.concatenate(swapped, axis=2).reshape(x.shape)


def shift(x: np.ndarray, frames) -> np.ndarray:
    """Adianta ou atrasa cada sequência. O vão vira corpo parado, sem mãos.

    Ao vivo o sinal cai em qualquer ponto da janela; nas gravações, quase sempre no meio.
    """
    source = np.arange(FRAMES) - np.broadcast_to(frames, len(x))[:, None]
    out = x[np.arange(len(x))[:, None], source.clip(0, FRAMES - 1)]
    out[(source < 0) | (source >= FRAMES), LEFT_HAND.start * 3 :] = 0
    return out


def augment(x: np.ndarray, shifted_copies: int = 0) -> np.ndarray:
    """Original, cópias deslocadas em até 25 quadros e a versão espelhada de todas."""
    rng = np.random.default_rng(SEED)
    moved = [shift(x, rng.integers(-25, 26, len(x))) for _ in range(shifted_copies)]
    data = np.concatenate([x, *moved])
    return np.concatenate([data, mirror(data)])
