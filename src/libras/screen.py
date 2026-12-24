"""Desenha a tela do aplicativo. Recebe tudo pronto e não sabe nada de câmera."""

from functools import lru_cache
from pathlib import Path

import cv2
import matplotlib
import numpy as np
from PIL import Image, ImageDraw, ImageFont

PAPER, INK, MUTED, ORANGE = (253, 251, 247), (42, 34, 27), (92, 82, 72), (196, 73, 8)
LINE, BACKGROUND = (226, 217, 205), (24, 20, 17)
KEYS = [("F", "tela cheia"), ("R", "limpar"), ("Espaço", "repetir a voz"), ("Q", "sair")]
FONTS = Path(matplotlib.get_data_path()) / "fonts" / "ttf"


@lru_cache(maxsize=64)
def font(size: int, bold: bool = False):
    name = "DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf"
    return ImageFont.truetype(str(FONTS / name), max(size, 8))


def fit(text: str, size: int, width: int):
    """Maior fonte em negrito com que o texto cabe na largura."""
    while size > 10 and font(size, True).getlength(text) > width:
        size -= 2
    return font(size, True)


def panel(width: int, height: int, sign, confidence, status: str, history: list[str]) -> np.ndarray:
    image = Image.new("RGB", (width, height), PAPER)
    draw = ImageDraw.Draw(image)
    unit = min(width / 320, height / 720)  # tudo cresce junto com a janela
    s = lambda value: round(value * unit)  # noqa: E731
    left, inner = s(24), width - 2 * s(24)

    draw.text((left, s(26)), "Tradutor de Libras", INK, fit("Tradutor de Libras", s(24), inner))
    draw.text((left, s(68)), status, ORANGE, fit(status, s(18), inner))
    draw.line((left, s(108), width - left, s(108)), LINE, max(s(2), 1))

    draw.text((left, s(132)), "Sinal reconhecido", MUTED, font(s(17)))
    if sign:
        word = sign.capitalize()
        draw.text((left, s(160)), word, INK, fit(word, s(58), inner))
        top, bottom = s(250), s(264)
        draw.rectangle((left, top, left + inner, bottom), LINE)
        draw.rectangle((left, top, left + round(inner * confidence), bottom), ORANGE)
        draw.text((left, s(274)), f"Confiança: {confidence:.0%}", INK, font(s(19)))
    else:
        draw.text((left, s(164)), "Nenhum ainda", MUTED, fit("Nenhum ainda", s(30), inner))

    draw.text((left, s(334)), "Últimos sinais", MUTED, font(s(17)))
    for i, item in enumerate(reversed(history[-5:])):
        draw.text((left, s(362) + i * s(29)), item.capitalize(), INK, font(s(20)))

    y = height - s(24) - len(KEYS) * s(29)
    for i, (key, action) in enumerate(KEYS):
        draw.text((left, y + i * s(29)), key, INK, font(s(17), True))
        draw.text((left + s(84), y + i * s(29)), action, INK, font(s(17)))
    return np.asarray(image)[:, :, ::-1]


def compose(video: np.ndarray, width: int, height: int, **info) -> np.ndarray:
    """Vídeo à esquerda, no maior tamanho possível, e painel à direita."""
    width, height = max(width, 480), max(height, 270)
    canvas = np.full((height, width, 3), BACKGROUND[::-1], dtype=np.uint8)
    side = max(width // 4, width - round(height * 4 / 3))
    side = min(side, round(width * 0.36))
    area = width - side
    scale = min(area / video.shape[1], height / video.shape[0])
    w, h = round(video.shape[1] * scale), round(video.shape[0] * scale)
    x, y = (area - w) // 2, (height - h) // 2
    canvas[y : y + h, x : x + w] = cv2.resize(video, (w, h), interpolation=cv2.INTER_LINEAR)
    canvas[:, area:] = panel(side, height, **info)
    return canvas
