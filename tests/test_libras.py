import json

import joblib
import numpy as np
import pandas as pd
import pytest

from libras import dataset, evaluate, features
from libras.config import CLASSES, FRAMES, LEFT_HAND, MANIFEST, MODEL_PATH, POINTS, REPORTS, RIGHT_HAND
from libras.keypoints import crop_4_3, has_hand
from libras.recognizer import Recognizer
from libras.splits import session_folds


@pytest.fixture
def x():
    """Três sequências sintéticas, com a mão esquerda ausente na primeira."""
    data = np.random.default_rng(0).uniform(0.2, 0.8, (3, FRAMES, POINTS, 3)).astype(np.float32)
    data[:, :, 11, :2] = [0.6, 0.5]
    data[:, :, 12, :2] = [0.4, 0.5]
    data[0, :, LEFT_HAND] = 0
    return data.reshape(3, FRAMES, -1)


@pytest.fixture
def manifest():
    return pd.read_csv(MANIFEST, parse_dates=["recorded_at"])


# Atributos

def test_position_and_distance_to_camera_do_not_matter(x):
    points = x.reshape(3, FRAMES, POINTS, 3).copy()
    seen = points.any(axis=-1)
    points[..., :2] = points[..., :2] * 0.7 + 0.13
    points[~seen] = 0
    moved = features.sequence_features(points.reshape(x.shape))
    np.testing.assert_allclose(moved, features.sequence_features(x), atol=1e-4)


def test_mirror_twice_returns_the_original(x):
    np.testing.assert_allclose(features.mirror(features.mirror(x)), x, atol=1e-6)


def test_mirror_swaps_hands(x):
    points = features.mirror(x).reshape(3, FRAMES, POINTS, 3)
    assert not points[0, :, RIGHT_HAND].any()
    assert points[0, :, LEFT_HAND].any()


def test_shift_moves_and_hides_hands(x):
    later = features.shift(x, 10)
    np.testing.assert_array_equal(later[:, 10:], x[:, :50])
    assert not later[:, :10, 99:].any() and later[:, :10, :99].any()
    np.testing.assert_array_equal(features.shift(x, 0), x)


def test_augment_keeps_label_order(x):
    out = features.augment(x, 2)
    assert len(out) == 6 * len(x)
    np.testing.assert_array_equal(out[:3], x)
    np.testing.assert_allclose(out[9:12], features.mirror(x))


def test_missing_body_does_not_break(x):
    assert np.isfinite(features.tabular(np.zeros_like(x))).all()


def test_scene_only_ignores_hands(x):
    points = x.reshape(3, FRAMES, POINTS, 3).copy()
    points[:, :, 33:] = 0
    np.testing.assert_array_equal(features.scene_only(points.reshape(x.shape)), features.scene_only(x))


@pytest.mark.parametrize("length", [1, 30, 60, 200])
def test_resample_length(length):
    seq = np.arange(length)[:, None]
    out = features.resample(seq)
    assert len(out) == FRAMES and out[0] == 0 and out[-1] == length - 1


def test_crop_keeps_center_in_4_3():
    frame = np.arange(1280)[None, :, None].repeat(720, 0)
    assert crop_4_3(frame).shape == (720, 960, 1)
    assert crop_4_3(frame)[0, 0, 0] == 160
    assert crop_4_3(frame[:480, :640]).shape == (480, 640, 1)


# Dados e divisões

def test_no_session_in_train_and_test(manifest):
    folds = session_folds(manifest)
    single = {"amarelo", "precisar"}  # gravados em uma sessão só
    for session, g in manifest.assign(fold=folds).groupby("session"):
        if g["sign"].iloc[0] not in single:
            assert g["fold"].nunique() == 1, session


def test_every_sign_is_tested_in_both_folds(manifest):
    folds = session_folds(manifest)
    for k in (0, 1):
        assert set(manifest["sign"][folds == k]) == set(CLASSES)
    assert (manifest["source"][folds == -1] == "estudio").all()


def test_manifest_is_balanced(manifest):
    assert manifest["sign"].value_counts().to_dict() == dict.fromkeys(CLASSES, 70)


def test_session_gap():
    times = pd.to_datetime(["2026-01-01 10:00", "2026-01-01 10:05", "2026-01-01 10:30"])
    df = pd.DataFrame({"sign": "casa", "source": "webcam", "seq": range(3), "recorded_at": times})
    assert list(dataset.assign_sessions(df)) == ["casa-webcam-0", "casa-webcam-0", "casa-webcam-1"]


def test_validate_rejects_wrong_labels(x):
    df = pd.DataFrame({"sign": ["casa"] * 3})
    with pytest.raises(ValueError, match="rótulos"):
        dataset.validate(x, np.zeros(3, dtype=int), df)


def test_threshold_choice():
    rows = [{"threshold": t, "coverage": 1, "precision": p}
            for t, p in [(0.2, 0.995), (0.3, 0.95), (0.4, 0.99), (0.5, 1.0), (0.6, None)]]
    assert evaluate.choose_threshold(rows) == 0.4


# Reconhecedor

def feed(recognizer, frames, vector, start=0.0):
    found = [recognizer.update(vector, start + i / 30) for i in range(frames)]
    return [d.sign for d in found if d]


def always(index, confidence=0.9):
    probs = np.full((1, len(CLASSES)), (1 - confidence) / (len(CLASSES) - 1))
    probs[0, index] = confidence
    return lambda _: probs


HAND = np.ones(POINTS * 3, dtype=np.float32)
NO_HAND = np.where(np.arange(POINTS * 3) < 99, 1, 0).astype(np.float32)


@pytest.mark.parametrize("fps", [10, 30])
def test_detects_sign_at_any_frame_rate(fps):
    recognizer = Recognizer(always(4))
    times = [i / fps for i in range(5 * fps)]
    found = [t for t in times if recognizer.update(HAND, t)]
    assert len(found) == 1 and 3.6 < found[0] < 4.6


def test_silent_without_hands():
    assert not has_hand(NO_HAND)
    assert feed(Recognizer(always(4)), 200, NO_HAND) == []


def test_silent_below_threshold():
    assert feed(Recognizer(always(4, 0.5), threshold=0.6), 200, HAND) == []


def test_votes_must_agree():
    calls = iter(range(10_000))
    recognizer = Recognizer(lambda _: always(next(calls) % 2)(None), votes=3)
    assert feed(recognizer, 300, HAND) == []


def detection_times(recognizer, seconds, hand_until):
    times = [i / 30 for i in range(seconds * 30)]
    return [t for t in times if recognizer.update(HAND if t < hand_until else NO_HAND, t)]


def test_end_of_gesture_is_not_a_second_sign():
    # O sinal dura 5,5 s: é detectado perto de 4 s e ainda sobra mão na imagem.
    assert len(detection_times(Recognizer(always(4)), 15, hand_until=5.5)) == 1


def test_held_sign_repeats_only_after_the_wait():
    found = detection_times(Recognizer(always(4)), 12, hand_until=99)
    assert len(found) == 2 and found[1] - found[0] > 6


# Modelo publicado

def test_published_model_matches_report(x):
    bundle = joblib.load(MODEL_PATH)
    metrics = json.loads((REPORTS / "metrics.json").read_text(encoding="utf-8"))
    assert bundle["classes"] == CLASSES
    assert bundle["threshold"] == metrics["threshold"]
    probs = bundle["model"].predict_proba(features.tabular(x))
    np.testing.assert_allclose(probs.sum(1), 1)


def test_web_model_is_the_published_model():
    from libras.export_web import WEB, pack_forest

    bundle = joblib.load(MODEL_PATH)
    data, sizes = pack_forest(bundle["model"])
    info = json.loads((WEB / "modelo.json").read_text(encoding="utf-8"))
    assert (WEB / "modelo.bin").read_bytes() == data
    assert info["trees"] == sizes and info["threshold"] == bundle["threshold"]


# Tela do aplicativo

@pytest.mark.parametrize("size", [(1280, 720), (1920, 1080), (700, 900), (500, 300)])
def test_screen_fills_the_window(size):
    pytest.importorskip("cv2")
    from libras import screen

    width, height = size
    video = np.full((480, 640, 3), 255, dtype=np.uint8)
    info = {"confidence": 0.8, "status": "Abaixe as mãos", "history": CLASSES}
    for sign in (None, "obrigado"):
        assert screen.compose(video, width, height, sign=sign, **info).shape == (height, width, 3)
