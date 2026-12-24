"""Aplicativo em tempo real: câmera -> sinal -> texto e voz.

Uso: python -m libras.app [--camera 0] [--sem-voz]
Teclas: Q sai, R limpa a janela, ESPAÇO repete o último sinal.
"""

import argparse
import queue
import threading
import time

import cv2
import joblib

from .config import MODEL_PATH
from .features import tabular
from .keypoints import Extractor, crop_4_3
from .recognizer import Recognizer

GREEN, GRAY, WHITE = (90, 220, 90), (170, 170, 170), (255, 255, 255)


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


def write(frame, text, origin, scale=0.6, color=WHITE, thickness=1):
    cv2.putText(frame, text, origin, cv2.FONT_HERSHEY_SIMPLEX, scale, color, thickness, cv2.LINE_AA)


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

            height = frame.shape[0]
            write(frame, "[Q] sair  [R] limpar  [ESPACO] repetir", (12, 26), 0.5, GRAY)
            write(frame, f"maos na janela: {recognizer.hand_ratio:.0%}", (12, 50), 0.5, GRAY)
            if last:
                write(frame, last.sign.capitalize(), (12, height - 56), 1.4, GREEN, 3)
                write(frame, f"{last.confidence:.0%}   {' | '.join(history)}", (12, height - 20))
            cv2.imshow("Tradutor de Libras", frame)

            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
            if key == ord("r"):
                recognizer.reset()
            if key == ord(" ") and last:
                voice.say(last.sign)
    camera.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
