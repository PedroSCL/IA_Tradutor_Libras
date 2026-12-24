"""Ponte com o MediaPipe. É o único lugar do projeto que extrai landmarks.

O quadro deve chegar aqui SEM espelhamento, tanto na coleta quanto no app.
Espelhar troca a mão esquerda pela direita e muda o que o modelo recebe.
"""

import numpy as np

from .config import LEFT_HAND, POINTS, POSE, RIGHT_HAND


def to_vector(results) -> np.ndarray:
    """Converte o resultado do MediaPipe em um vetor de 225 valores.

    Pontos não detectados ficam zerados.
    """
    out = np.zeros((POINTS, 3), dtype=np.float32)
    for part, landmarks in (
        (POSE, results.pose_landmarks),
        (LEFT_HAND, results.left_hand_landmarks),
        (RIGHT_HAND, results.right_hand_landmarks),
    ):
        if landmarks:
            out[part] = [[p.x, p.y, p.z] for p in landmarks.landmark]
    return out.reshape(-1)


def has_hand(vector: np.ndarray) -> bool:
    points = vector.reshape(POINTS, 3)
    return bool(points[LEFT_HAND].any() or points[RIGHT_HAND].any())


def crop_4_3(frame: np.ndarray) -> np.ndarray:
    """Recorta o centro em 4:3, a proporção das gravações de webcam.

    O MediaPipe mede x pela largura e y pela altura. Em 16:9 o mesmo corpo
    sairia mais estreito do que nos dados de treino.
    """
    height, width = frame.shape[:2]
    target = min(width, round(height * 4 / 3))
    left = (width - target) // 2
    return frame[:, left : left + target]


class Extractor:
    """Envolve o MediaPipe Holistic. Use com `with`."""

    def __init__(self, confidence: float = 0.5):
        import mediapipe as mp

        self._mp = mp.solutions
        self._holistic = self._mp.holistic.Holistic(
            min_detection_confidence=confidence, min_tracking_confidence=confidence
        )
        self.results = None

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self._holistic.close()

    def __call__(self, frame_bgr: np.ndarray) -> np.ndarray:
        self.results = self._holistic.process(frame_bgr[:, :, ::-1].copy())
        return to_vector(self.results)

    def draw(self, frame: np.ndarray) -> None:
        holistic, drawing, r = self._mp.holistic, self._mp.drawing_utils, self.results
        for landmarks, links in (
            (r.pose_landmarks, holistic.POSE_CONNECTIONS),
            (r.left_hand_landmarks, holistic.HAND_CONNECTIONS),
            (r.right_hand_landmarks, holistic.HAND_CONNECTIONS),
        ):
            if landmarks:
                drawing.draw_landmarks(frame, landmarks, links)
