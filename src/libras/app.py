"""Aplicativo em tempo real: câmera -> sinal -> texto e voz.

Uso: python -m libras.app [--camera 0] [--sem-voz]
Teclas: F liga a tela cheia, R limpa, ESPAÇO repete a voz e Q sai.
"""

import argparse
import queue
import threading
import time

import cv2
import joblib

from . import screen
from .config import MODEL_PATH
from .features import tabular
from .keypoints import Extractor, crop_4_3
from .recognizer import Recognizer


class Voice:
    """Fala em uma thread separada, para o vídeo não travar durante o áudio."""

    def __init__(self, enabled=True):
        self._queue = queue.Queue()
        if enabled:
            threading.Thread(target=self._run, daemon=True).start()

    def say(self, text: str):
        self._queue.put(text)

    def _run(self):
        while True:
            text = self._queue.get()
            try:
                import pyttsx3

                engine = pyttsx3.init()
                for voice in engine.getProperty("voices"):
                    if "brazil" in voice.name.lower() or "pt-br" in voice.id.lower():
                        engine.setProperty("voice", voice.id)
                        break
                engine.setProperty("rate", 150)
                engine.say(text)
                engine.runAndWait()
            except Exception as error:  # sem voz instalada, o texto continua na tela
                print(f"[aviso] não consegui falar '{text}': {error}")


class Window:
    """Janela que pode ser esticada, maximizada ou posta em tela cheia."""

    NAME = "Tradutor de Libras"

    def __init__(self):
        cv2.namedWindow(self.NAME, cv2.WINDOW_NORMAL | cv2.WINDOW_GUI_NORMAL)
        cv2.resizeWindow(self.NAME, 1280, 720)
        self.full = False

    def toggle(self):
        self.full = not self.full
        mode = cv2.WINDOW_FULLSCREEN if self.full else cv2.WINDOW_NORMAL
        cv2.setWindowProperty(self.NAME, cv2.WND_PROP_FULLSCREEN, mode)

    def show(self, frame, **info):
        _, _, width, height = cv2.getWindowImageRect(self.NAME)
        if width <= 0 or height <= 0:  # ainda abrindo ou minimizada
            width, height = 1280, 720
        cv2.imshow(self.NAME, screen.compose(frame, width, height, **info))

    @property
    def closed(self) -> bool:
        return cv2.getWindowProperty(self.NAME, cv2.WND_PROP_VISIBLE) < 1


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--camera", default="0", help="índice da câmera ou caminho de um vídeo")
    parser.add_argument("--sem-voz", action="store_true")
    args = parser.parse_args()

    # No Windows, o MediaPipe precisa ser carregado antes do scikit-learn (que vem
    # junto com o modelo). Na ordem inversa, a DLL dele não inicializa.
    extractor = Extractor()
    bundle = joblib.load(MODEL_PATH)
    model = bundle["model"].set_params(n_jobs=1)  # em uma amostra, threads só atrasam
    recognizer = Recognizer(lambda x: model.predict_proba(tabular(x)), bundle["threshold"])
    voice = Voice(not args.sem_voz)
    live = args.camera.isdigit()
    camera = cv2.VideoCapture(int(args.camera) if live else args.camera)
    if not camera.isOpened():
        raise SystemExit("Não consegui abrir a câmera. Tente --camera 1.")

    camera.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    camera.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

    last, history = None, []
    window = Window()
    with extractor as extract:
        while True:
            ok, frame = camera.read()
            if not ok:
                break
            frame = crop_4_3(frame).copy()
            now = time.monotonic() if live else camera.get(cv2.CAP_PROP_POS_MSEC) / 1000
            detection = recognizer.update(extract(frame), now)
            extract.draw(frame)
            frame = cv2.flip(frame, 1)  # só a exibição é espelhada

            if detection:
                last = detection
                print(f"{detection.sign} ({detection.confidence:.0%})", flush=True)
                history = (history + [detection.sign])[-5:]
                voice.say(detection.sign)

            window.show(
                frame,
                sign=last.sign if last else None,
                confidence=last.confidence if last else 0.0,
                status=recognizer.status,
                history=history,
            )

            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), ord("Q")) or window.closed:
                break
            if key in (ord("f"), ord("F")):
                window.toggle()
            if key == 27 and window.full:  # Esc
                window.toggle()
            if key in (ord("r"), ord("R")):
                recognizer.reset()
                last, history = None, []
            if key == ord(" ") and last:
                voice.say(last.sign)
    camera.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
