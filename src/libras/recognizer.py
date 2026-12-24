"""Decide quando um sinal foi reconhecido. Não depende de câmera nem de tela."""

from collections import deque
from dataclasses import dataclass

import numpy as np

from .config import CLASSES, WINDOW_SECONDS
from .features import resample
from .keypoints import has_hand


@dataclass
class Detection:
    sign: str
    confidence: float


class Recognizer:
    """Janela deslizante com três filtros contra falso positivo.

    1. só prevê se houver mão em parte suficiente da janela;
    2. ignora previsões abaixo da confiança mínima;
    3. exige o mesmo sinal em previsões seguidas.

    Depois de cada detecção a janela esvazia e o resto do gesto é ignorado, até as
    mãos sumirem por um instante (PAUSE) ou passar o tempo limite (MAX_WAIT).
    Sem isso, o fim do gesto contaria como um segundo sinal.
    """

    PAUSE, MAX_WAIT = 0.7, 3.0  # segundos

    def __init__(self, predict_proba, threshold=0.6, votes=3, min_hand=0.25, every=0.25):
        self.predict_proba = predict_proba
        self.threshold, self.votes = threshold, votes
        self.min_hand, self.every = min_hand, every
        self.reset()

    def reset(self):
        self._frames = deque()  # pares (instante, landmarks)
        self._votes = deque(maxlen=self.votes)
        self._next_prediction = float("-inf")
        self._detected_at = self._last_hand = None

    @property
    def hand_ratio(self) -> float:
        return sum(has_hand(v) for _, v in self._frames) / max(len(self._frames), 1)

    @property
    def status(self) -> str:
        if self._detected_at is not None:
            return "Abaixe as mãos"
        if self._frames and has_hand(self._frames[-1][1]):
            return "Lendo o sinal"
        return "Faça um sinal"

    def update(self, vector: np.ndarray, now: float) -> Detection | None:
        if self._detected_at is not None:
            if has_hand(vector):
                self._last_hand = now
            if now - self._last_hand < self.PAUSE and now - self._detected_at < self.MAX_WAIT:
                return None
            self._detected_at = None

        self._frames.append((now, vector))
        while now - self._frames[0][0] > WINDOW_SECONDS:
            self._frames.popleft()
        full = now - self._frames[0][0] > 0.9 * WINDOW_SECONDS
        if not full or now < self._next_prediction:
            return None
        self._next_prediction = now + self.every
        if self.hand_ratio < self.min_hand:
            self._votes.clear()
            return None

        window = resample(np.asarray([v for _, v in self._frames], dtype=np.float32))
        probs = self.predict_proba(window[None])[0]
        best = int(np.argmax(probs))
        if probs[best] < self.threshold:
            self._votes.clear()
            return None
        self._votes.append(best)
        if len(self._votes) < self.votes or len(set(self._votes)) > 1:
            return None

        self.reset()
        self._detected_at = self._last_hand = now
        return Detection(CLASSES[best], float(probs[best]))
