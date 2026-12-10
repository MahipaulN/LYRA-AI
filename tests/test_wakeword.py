import numpy as np
import pytest

from lyra.config import VoiceConfig
from lyra.voice import wakeword_train as wt
from lyra.voice.wakeword import (
    EMBED_DIM,
    FRAME,
    WINDOW,
    LyraClassifier,
    WakeModelMissingError,
    WakeWordDetector,
    match_wake_word,
    to_int16,
)

# --- matching Whisper's transcript -------------------------------------------


@pytest.mark.parametrize(
    ("text", "rest"),
    [
        ("Lyra.", ""),
        ("Lyra, open notepad.", "open notepad."),
        ("Hey Lyra, what's the time?", "what's the time?"),
        ("Okay, Lyra. Stop.", "Stop."),
        ("lira open chrome", "open chrome"),
        ("  ...Lyra!", ""),
        ("It's sunny today. Lyra, stop.", "stop."),  # her voice, then the user barging in
    ],
)
def test_wake_word_matches(text, rest):
    m = match_wake_word(text)
    assert m.matched
    assert m.rest == rest


@pytest.mark.parametrize(
    "text",
    ["", "Laura, come here.", "Lyran rules", "Open notepad.", "Hey, are you there?"],
)
def test_not_a_wake(text):
    assert not match_wake_word(text).matched


# --- classifier ----------------------------------------------------------------


def tiny_classifier(sign: float = 1.0) -> LyraClassifier:
    """Fires when the mean feature is positive (sign=1) or negative (sign=-1)."""
    n = WINDOW * EMBED_DIM
    w1 = np.full((n, 1), sign / n, dtype=np.float32) * 100
    return LyraClassifier(
        [w1, np.ones((1, 1), dtype=np.float32)],
        [np.zeros(1), np.array([-0.5])],
        mean=np.zeros(n),
        std=np.ones(n),
    )


def test_classifier_predicts_and_round_trips(tmp_path):
    clf = tiny_classifier()
    feats = np.stack([np.ones((WINDOW, EMBED_DIM)), -np.ones((WINDOW, EMBED_DIM))])
    scores = clf.predict(feats)
    assert scores[0] > 0.9
    assert scores[1] < 0.5
    loaded = LyraClassifier.load(clf.save(tmp_path / "m.npz"))
    np.testing.assert_allclose(loaded.predict(feats), scores, rtol=1e-6)


# --- streaming detector ------------------------------------------------------------


class FakeFeatures:
    """Stands in for openWakeWord's AudioFeatures: the embedding is the frame's mean level."""

    def __init__(self):
        self.buffer = np.zeros((WINDOW, EMBED_DIM), dtype=np.float32) - 1
        self.frames: list[int] = []

    def __call__(self, frame):
        self.frames.append(len(frame))
        level = 1.0 if np.mean(frame) > 1000 else -1.0
        self.buffer = np.vstack([self.buffer, np.full((1, EMBED_DIM), level)])[-WINDOW:]

    def get_features(self, n):
        return self.buffer[-n:][None]


def loud(seconds: float) -> np.ndarray:
    return np.full(int(seconds * 16000), 0.5, dtype=np.float32)


def quiet(seconds: float) -> np.ndarray:
    return np.zeros(int(seconds * 16000), dtype=np.float32)


def detector(**kw) -> WakeWordDetector:
    return WakeWordDetector(tiny_classifier(), features=FakeFeatures(), **kw)


def feed_blocks(det, audio, block=512):
    return [det.feed(audio[i : i + block]) for i in range(0, audio.size, block)]


def test_detector_steps_in_80ms_frames():
    det = detector()
    det.feed(quiet(0.2))
    assert det.features.frames == [FRAME, FRAME]  # 3200 samples: two frames, rest pending


def test_detector_fires_once_per_wake():
    det = detector(refractory_s=1.0)
    hits = feed_blocks(det, np.concatenate([quiet(1.5), loud(2.0)]))
    assert sum(hits) == 1


def test_detector_ignores_startup_and_quiet():
    det = detector()
    assert not any(feed_blocks(det, quiet(3.0)))


def test_patience_needs_consecutive_hits():
    det = detector(patience=100)
    assert not any(feed_blocks(det, np.concatenate([quiet(1.5), loud(1.0)])))


def test_detector_reset_clears_pending():
    det = detector()
    det.feed(quiet(0.05))
    det.reset()
    assert det._pending.size == 0


def test_missing_model_says_how_to_train(tmp_path):
    with pytest.raises(WakeModelMissingError, match="wakeword train"):
        WakeWordDetector.from_config(VoiceConfig(), tmp_path / "none.npz")


def test_to_int16():
    out = to_int16(np.array([0.0, 1.0, -2.0], dtype=np.float32))
    assert out.dtype == np.int16
    assert list(out) == [0, 32767, -32767]


# --- training helpers ------------------------------------------------------------------


def test_trim_silence():
    audio = np.concatenate([np.zeros(1000), np.full(500, 0.5), np.zeros(1000)])
    trimmed = wt.trim_silence(audio)
    assert 500 <= trimmed.size <= 500 + 2 * 160


def test_place_at_end_puts_word_at_clip_end():
    rng = np.random.default_rng(0)
    clip = wt.place_at_end(np.ones(8000, dtype=np.float32), rng, np.zeros(wt.CLIP, np.float32))
    assert clip.size == wt.CLIP
    loud_idx = np.flatnonzero(clip)
    assert loud_idx[-1] >= wt.CLIP - 0.25 * 16000 - 1
    assert loud_idx.size == 8000


def test_place_at_end_keeps_tail_of_long_speech():
    rng = np.random.default_rng(1)
    speech = np.arange(1, 3 * 16000 + 1, dtype=np.float32)
    clip = wt.place_at_end(speech, rng, np.zeros(wt.CLIP, np.float32))
    assert clip.max() == speech[-1]


def test_augment_keeps_shape_and_range():
    rng = np.random.default_rng(2)
    out = wt.augment(np.sin(np.arange(wt.CLIP) / 10).astype(np.float32), rng)
    assert out.shape == (wt.CLIP,)
    assert np.abs(out).max() <= 1.0


def test_build_dataset_with_fake_synth():
    def synth(text, voice, rng):
        level = 0.8 if "Lyra" in text else 0.2
        return np.full(4000, level, dtype=np.float32)

    data = wt.build_dataset(
        synth, lambda rng: "v", n_pos=20, n_neg=60, user_samples=[np.full(3000, 0.5)], log=lambda _: None
    )
    assert len(data.positives) == 20 + 30
    assert len(data.negatives) == 60
    assert all(c.shape == (wt.CLIP,) for c in data.positives + data.negatives)


def test_train_classifier_separates_easy_data():
    rng = np.random.default_rng(3)
    pos = rng.normal(1.0, 0.3, (150, WINDOW, EMBED_DIM))
    neg = rng.normal(-1.0, 0.3, (300, WINDOW, EMBED_DIM))
    result = wt.train_classifier(pos, neg, hidden=8)
    assert result.recall > 0.95
    assert result.false_accepts < 0.05


def test_detector_rearms_after_score_drops():
    det = detector(refractory_s=0.2)
    audio = np.concatenate([quiet(1.5), loud(1.0), quiet(1.5), loud(1.0)])
    assert sum(feed_blocks(det, audio)) == 2


def test_sample_paths_count_up(tmp_path):
    from lyra.voice.wakeword_cli import next_sample_path, save_wav

    first = next_sample_path(tmp_path)
    assert first.name == "lyra_001.wav"
    save_wav(np.zeros(1600, dtype=np.float32), first)
    assert next_sample_path(tmp_path).name == "lyra_002.wav"


def test_cli_dispatches_wakeword(monkeypatch):
    from lyra import main as entry
    from lyra.voice import wakeword_cli

    calls = []
    monkeypatch.setattr(wakeword_cli, "train_cmd", lambda c, p, n: calls.append(("train", p, n)))
    monkeypatch.setattr(wakeword_cli, "record_cmd", lambda cfg, c, n: calls.append(("record", n)))
    monkeypatch.setattr(wakeword_cli, "test_cmd", lambda cfg, c: calls.append(("test",)))
    entry.main(["wakeword", "train", "--positives", "10"])
    entry.main(["wakeword", "record", "--count", "3"])
    entry.main(["wakeword", "test"])
    assert calls == [("train", 10, 8000), ("record", 3), ("test",)]


def test_make_streams_joins_clips_into_noisy_segments():
    rng = np.random.default_rng(4)
    clips = [np.full(8000, 0.5, dtype=np.float32) for _ in range(30)]  # 15 s of "speech"
    streams = wt.make_streams(clips, rng, segment_s=5.0)
    assert len(streams) >= 2
    assert all(np.abs(s).max() <= 1.0 for s in streams)
    total = sum(s.size for s in streams)
    assert total > 30 * 8000  # clips plus the gaps between them


def test_stream_windows_slide_over_real_embeddings():
    audio = np.random.default_rng(5).normal(0, 0.1, 4 * 16000).astype(np.float32)
    windows = wt.stream_windows([audio], stride=2)
    assert windows.shape[1:] == (WINDOW, EMBED_DIM)
    assert len(windows) > 10  # ~4 s of audio at one window per 160 ms
