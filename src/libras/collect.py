"""Coleta de novas sequências, pela webcam ou a partir de vídeos.

    python -m libras.collect webcam --sinais casa ajuda --quantidade 10
    python -m libras.collect videos --sinal vacina --pasta caminho/dos/videos

Rode `python -m libras.dataset` depois, para atualizar o catálogo. Para o teste
por sessão ter valor, grave em dias e lugares diferentes e alterne os sinais.
"""

import argparse
import json
import time
from datetime import datetime, timezone
from pathlib import Path

import cv2
import numpy as np

from .config import CLASSES, DATA_RAW, WINDOW_SECONDS
from .keypoints import Extractor, crop_4_3

VIDEO_TYPES = {".mp4", ".avi", ".mov"}


def next_index(folder: Path) -> int:
    used = [int(p.name) for p in folder.glob("*") if p.name.isdigit()]
    return max(used, default=-1) + 1


def save(sign: str, frames: list[np.ndarray], source: str) -> Path:
    folder = DATA_RAW / sign / str(next_index(DATA_RAW / sign))
    folder.mkdir(parents=True)
    np.save(folder / "keypoints.npy", np.asarray(frames, dtype=np.float32))
    now = datetime.now(timezone.utc).replace(tzinfo=None, microsecond=0)
    meta = {"source": source, "recorded_at": now.isoformat(sep=" ")}
    (folder / "meta.json").write_text(json.dumps(meta), encoding="utf-8")
    return folder


def show(frame, text) -> bool:
    """Mostra o quadro espelhado. Devolve True se a pessoa apertou Q."""
    view = cv2.flip(frame, 1)
    cv2.putText(view, text, (12, 34), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (90, 220, 90), 2)
    cv2.imshow("Coleta", view)
    return cv2.waitKey(1) & 0xFF == ord("q")


def from_webcam(signs: list[str], amount: int, camera_index: int) -> None:
    camera = cv2.VideoCapture(camera_index)
    if not camera.isOpened():
        raise SystemExit("Não consegui abrir a câmera.")
    with Extractor() as extract:
        for round_number in range(amount):  # alterna os sinais a cada rodada
            for sign in signs:
                start, frames = time.monotonic() + 2, []  # 2 s para se preparar
                while (elapsed := time.monotonic() - start) < WINDOW_SECONDS:
                    ok, frame = camera.read()
                    if not ok:
                        raise SystemExit("A câmera parou de responder.")
                    frame = crop_4_3(frame)
                    if elapsed >= 0:
                        frames.append(extract(frame))
                    label = "prepare" if elapsed < 0 else f"{elapsed:.1f} s"
                    if show(frame, f"{sign} ({round_number + 1}/{amount}) {label}"):
                        return
                print("salvo em", save(sign, frames, "webcam"))


def from_videos(sign: str, folder: Path) -> None:
    for path in sorted(p for p in folder.iterdir() if p.suffix.lower() in VIDEO_TYPES):
        video, frames = cv2.VideoCapture(str(path)), []
        with Extractor() as extract:  # um rastreador novo por vídeo
            while True:
                ok, frame = video.read()
                if not ok:
                    break
                frames.append(extract(frame))
        if frames:
            print(path.name, "->", save(sign, frames, "estudio"))


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="mode", required=True)
    webcam = sub.add_parser("webcam")
    webcam.add_argument("--sinais", nargs="+", choices=CLASSES, default=CLASSES)
    webcam.add_argument("--quantidade", type=int, default=10)
    webcam.add_argument("--camera", type=int, default=0)
    videos = sub.add_parser("videos")
    videos.add_argument("--sinal", choices=CLASSES, required=True)
    videos.add_argument("--pasta", type=Path, required=True)
    args = parser.parse_args()
    if args.mode == "webcam":
        from_webcam(args.sinais, args.quantidade, args.camera)
    else:
        from_videos(args.sinal, args.pasta)


if __name__ == "__main__":
    main()
