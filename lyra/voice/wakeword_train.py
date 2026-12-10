"""Train the "Lyra" wake-word classifier (``uv run lyra wakeword train``).

The openWakeWord recipe at a laptop-sized scale: synthesize the wake word with
many Piper speakers, put each one at the end of a 2 s clip (the detector's window),
mix in noise, and train a small classifier on openWakeWord's speech embeddings
against negatives:

- look-alike words ("Laura", "liar", "Myra", ...) placed exactly like the positives
- everyday speech from the same speakers
- Lyra's own voice saying typical replies (so she doesn't wake herself)
- noise and silence
- every window of long, continuous streams of that speech: the detector scores a
  window every 80 ms, so it must stay quiet across word boundaries, not just on
  neatly cut clips (this is what keeps her from cutting herself off mid-reply)

The user's own recordings in ``models/wakeword/samples/*.wav`` (``lyra wakeword
record``) are added as extra positives; they matter most for a real accent.
"""

from __future__ import annotations

import random
import time
import warnings
import wave
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from lyra.voice.stt import SAMPLE_RATE, to_mono_16k
from lyra.voice.tts import MODELS_DIR as PIPER_DIR
from lyra.voice.wakeword import DEFAULT_MODEL, SAMPLES_DIR, WINDOW, LyraClassifier

CLIP = 2 * SAMPLE_RATE  # 2 s = exactly WINDOW embedding frames

# (voice, weight). Multi-speaker voices give accent and pitch variety.
TRAIN_VOICES = [
    ("en_US-libritts_r-medium", 0.7),
    ("en_GB-vctk-medium", 0.25),
    ("en_US-lessac-medium", 0.05),
]
LYRA_VOICE = "en_US-lessac-medium"  # what Lyra herself sounds like

POSITIVE_PHRASES = [
    "Lyra", "Lyra.", "Lyra!", "Lyra?", "Lyra,", "Hey Lyra.", "Hey Lyra!", "Okay Lyra.",
    "Hi Lyra.", "Hey, Lyra?",
]
CONFUSABLE_WORDS = [
    "Laura", "Lara", "liar", "lyre", "Myra", "Ira", "Tyra", "Libra", "Lydia", "Lila",
    "Clara", "Moira", "Leila", "Laila", "Lyla", "Ryan", "later", "lighter", "rider",
    "dryer", "Hydra", "Viral", "spiral", "Lisa", "Nyra", "lying", "Lear", "Lara Croft",
    "Hey Laura.", "Hey Myra.", "Okay later.", "the river", "a lira", "Leonard",
]
EVERYDAY = [
    "Can you pass me the water bottle?", "I'll be home by seven tonight.",
    "What time is the meeting tomorrow?", "Let's order some food, I'm hungry.",
    "The weather is really nice today.", "Did you see the match last night?",
    "I need to finish this report before lunch.", "Turn left at the next signal.",
    "My phone battery is almost dead.", "We should go for a walk later.",
    "This song is stuck in my head.", "Please call me when you reach.",
    "I'm working on a new project this week.", "How much does this one cost?",
    "Open the window, it's getting hot.", "That movie was better than I expected.",
    "I think the internet is down again.", "Remind me to buy milk.",
    "Where did I keep my keys?", "The train is running ten minutes late.",
    "Let me check my calendar first.", "She said she would be here soon.",
    "Can you play some music?", "I really like this coffee.",
    "Mom is calling, I'll talk to you later.", "We won the game yesterday!",
    "The library opens at nine.", "I'm going to the lab tomorrow morning.",
    "Light a candle, the power went out.", "Write it down so you don't forget.",
    "Do you want rice or rotis tonight?", "The rider was very late today.",
    "My sister Laura is visiting next week.", "That liar never tells the truth.",
    "Hey, are you listening to me?", "Okay, let's get started.",
    "I have a lot of work to do.", "Send me the file on WhatsApp.",
    "This laptop is getting really slow.", "Close all the tabs please.",
]
LYRA_REPLIES = [
    "Notepad is open, Boss.", "Sure, Boss. Playing your music now.",
    "I couldn't find that app on your laptop.", "Done. Anything else?",
    "It's twenty five degrees and sunny right now.", "Yes, Boss?",
    "Your meeting starts in ten minutes.", "I've set a reminder for six PM.",
    "Okay, I've stopped.", "I can't do that yet, Boss.",
    "Opening Chrome for you.", "The volume is now at fifty percent.",
    "Here's what I found about that.", "Calling Mom now. Should I go ahead?",
    "Your order is ready for checkout. Tap pay when you're ready.",
    "I'm on it, Boss.", "That file is in your Downloads folder.",
]


@dataclass
class Dataset:
    positives: list[np.ndarray]
    negatives: list[np.ndarray]
    streams: list[np.ndarray]  # long continuous negative audio, for streaming windows


def trim_silence(audio: np.ndarray, threshold: float = 0.02) -> np.ndarray:
    """Cut leading/trailing near-silence (Piper pads its output)."""
    loud = np.flatnonzero(np.abs(audio) > threshold)
    if loud.size == 0:
        return audio[:0]
    pad = SAMPLE_RATE // 100  # keep 10 ms either side
    return audio[max(0, loud[0] - pad) : loud[-1] + pad]


def noise(n: int, rng: np.random.Generator) -> np.ndarray:
    kind = rng.integers(3)
    white = rng.standard_normal(n).astype(np.float32)
    if kind == 0:
        return white
    if kind == 1:  # brown-ish: rumble, fans, traffic
        brown = np.cumsum(white)
        brown -= np.convolve(brown, np.ones(400) / 400, mode="same")
        return (brown / (np.std(brown) + 1e-9)).astype(np.float32)
    hum = np.sin(2 * np.pi * rng.choice([50.0, 100.0]) * np.arange(n) / SAMPLE_RATE)
    return (0.5 * white + hum).astype(np.float32)


def place_at_end(speech: np.ndarray, rng: np.random.Generator, background: np.ndarray) -> np.ndarray:
    """2 s clip with ``speech`` ending 0-0.25 s before the end, over ``background``."""
    clip = background.copy()
    end = CLIP - int(rng.uniform(0, 0.25) * SAMPLE_RATE)
    speech = speech[-end:]  # if it's too long, keep the part that ends with the word
    clip[end - speech.size : end] += speech
    return clip


def random_window(audio: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    if audio.size >= CLIP:
        start = rng.integers(0, audio.size - CLIP + 1)
        return audio[start : start + CLIP].copy()
    clip = np.zeros(CLIP, dtype=np.float32)
    start = rng.integers(0, CLIP - audio.size + 1)
    clip[start : start + audio.size] = audio
    return clip


def augment(clip: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Random loudness plus background noise at 5-35 dB SNR (sometimes none)."""
    peak = np.max(np.abs(clip)) + 1e-9
    clip = clip / peak * rng.uniform(0.1, 0.9)
    if rng.random() < 0.8:
        n = noise(clip.size, rng)
        signal_rms = np.sqrt(np.mean(clip**2)) + 1e-9
        snr_db = rng.uniform(5, 35)
        n *= signal_rms / (np.sqrt(np.mean(n**2)) + 1e-9) / (10 ** (snr_db / 20))
        clip = clip + n
    return np.clip(clip, -1, 1).astype(np.float32)


class Synth:
    """Piper voices for training data, 16 kHz float32 out."""

    def __init__(self, models_dir: Path = PIPER_DIR) -> None:
        from piper_tts import PiperVoice

        from lyra.voice.tts import PiperTTS

        self.voices = {}
        for name, _ in TRAIN_VOICES:
            path = PiperTTS(name, models_dir).ensure_model()
            self.voices[name] = PiperVoice.load(path)

    def __call__(self, text: str, voice: str, rng: np.random.Generator) -> np.ndarray:
        from piper_tts import SynthesisConfig

        v = self.voices[voice]
        speakers = v.config.num_speakers
        cfg = SynthesisConfig(
            speaker_id=int(rng.integers(speakers)) if speakers > 1 else None,
            length_scale=float(rng.uniform(0.75, 1.35)),
            noise_scale=float(rng.uniform(0.5, 0.9)),
            noise_w_scale=float(rng.uniform(0.6, 1.0)),
        )
        chunks = [c.audio_int16_array for c in v.synthesize(text, syn_config=cfg)]
        audio = np.concatenate(chunks) if chunks else np.zeros(0, dtype=np.int16)
        return to_mono_16k(audio, v.config.sample_rate)

    @staticmethod
    def pick_voice(rng: np.random.Generator) -> str:
        names, weights = zip(*TRAIN_VOICES, strict=True)
        return str(rng.choice(names, p=np.array(weights) / sum(weights)))


def load_user_samples(samples_dir: Path = SAMPLES_DIR) -> list[np.ndarray]:
    out = []
    for path in sorted(samples_dir.glob("*.wav")):
        with wave.open(str(path)) as w:
            raw = np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16)
            audio = to_mono_16k(raw.reshape(-1, w.getnchannels()), w.getframerate())
        audio = trim_silence(audio)
        if audio.size:
            out.append(audio)
    return out


def build_dataset(
    synth: Callable[[str, str, np.random.Generator], np.ndarray],
    pick_voice: Callable[[np.random.Generator], str],
    n_pos: int = 2500,
    n_neg: int = 6000,
    user_samples: list[np.ndarray] | None = None,
    seed: int = 0,
    workers: int = 4,
    log: Callable[[str], None] = print,
) -> Dataset:
    rng = np.random.default_rng(seed)
    py_rng = random.Random(seed)

    def jobs(count: int, phrases: list[str], voice: str | None = None):
        return [
            (py_rng.choice(phrases), voice or pick_voice(rng), np.random.default_rng(rng.integers(1 << 32)))
            for _ in range(count)
        ]

    def run(job_list):
        with ThreadPoolExecutor(workers) as pool:
            return list(pool.map(lambda j: synth(*j), job_list))

    def background() -> np.ndarray:
        bg = np.zeros(CLIP, dtype=np.float32)
        if rng.random() < 0.3 and everyday_audio:  # someone was talking before
            bg += random_window(everyday_audio[rng.integers(len(everyday_audio))], rng) * 0.6
        return bg

    t0 = time.perf_counter()
    everyday_audio = run(jobs(max(200, n_neg // 4), EVERYDAY))
    log(f"everyday speech: {len(everyday_audio)} clips ({time.perf_counter() - t0:.0f} s)")
    lyra_audio = run(jobs(max(60, n_neg // 12), LYRA_REPLIES, LYRA_VOICE))
    log(f"Lyra's own voice: {len(lyra_audio)} clips")
    pos_audio = [trim_silence(a) for a in run(jobs(n_pos, POSITIVE_PHRASES))]
    log(f"'Lyra' positives: {len(pos_audio)} clips ({time.perf_counter() - t0:.0f} s)")
    hard_audio = [trim_silence(a) for a in run(jobs(n_neg // 3, CONFUSABLE_WORDS))]
    log(f"look-alike words: {len(hard_audio)} clips ({time.perf_counter() - t0:.0f} s)")

    positives = [augment(place_at_end(a, rng, background()), rng) for a in pos_audio if a.size]
    for sample in user_samples or []:  # the user's own voice counts most
        for _ in range(30):
            stretched = sample * rng.uniform(0.6, 1.4)
            positives.append(augment(place_at_end(stretched, rng, background()), rng))

    negatives = [augment(place_at_end(a, rng, background()), rng) for a in hard_audio if a.size]
    pool = everyday_audio + lyra_audio
    while len(negatives) < n_neg * 0.9:
        negatives.append(augment(random_window(pool[rng.integers(len(pool))], rng), rng))
    while len(negatives) < n_neg:  # pure noise / silence
        quiet = noise(CLIP, rng) * rng.uniform(0.0, 0.05)
        negatives.append(np.clip(quiet, -1, 1).astype(np.float32))
    # Lyra's own voice twice: not waking herself matters most.
    streams = make_streams(everyday_audio + hard_audio + lyra_audio + lyra_audio, rng)
    return Dataset(positives, negatives, streams)


def make_streams(
    audios: list[np.ndarray], rng: np.random.Generator, segment_s: float = 60.0
) -> list[np.ndarray]:
    """Join clips into ~60 s noisy streams with short random gaps, like real talk."""
    order = rng.permutation(len(audios))
    streams, current, length = [], [], 0
    for i in order:
        clip = audios[i] / (np.max(np.abs(audios[i])) + 1e-9) * rng.uniform(0.1, 0.9)
        gap = np.zeros(int(rng.uniform(0.05, 0.8) * SAMPLE_RATE), dtype=np.float32)
        current += [clip.astype(np.float32), gap]
        length += clip.size + gap.size
        if length >= segment_s * SAMPLE_RATE:
            streams.append(np.concatenate(current))
            current, length = [], 0
    if current:
        streams.append(np.concatenate(current))
    out = []
    for audio in streams:
        n = noise(audio.size, rng) * rng.uniform(0.002, 0.03)
        out.append(np.clip(audio + n, -1, 1).astype(np.float32))
    return out


def embed(clips: list[np.ndarray], batch_size: int = 256) -> np.ndarray:
    """2 s clips -> (N, 16, 96) openWakeWord embeddings."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # onnxruntime: no CUDA provider (CPU is fine)
        from openwakeword.utils import AudioFeatures

        features = AudioFeatures()
    x = (np.clip(np.stack(clips), -1, 1) * 32767).astype(np.int16)
    out = features.embed_clips(x, batch_size=batch_size)
    return out[:, -WINDOW:, :]


def stream_windows(streams: list[np.ndarray], stride: int = 2) -> np.ndarray:
    """Every ``stride``-th 16-frame window of each stream's embeddings: (M, 16, 96)."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        from openwakeword.utils import AudioFeatures

        features = AudioFeatures()
    windows = []
    for audio in streams:
        pcm = (np.clip(audio, -1, 1) * 32767).astype(np.int16)
        emb = features._get_embeddings(pcm)  # (frames, 96), one frame per 80 ms
        if emb.ndim != 2 or len(emb) < WINDOW:
            continue
        idx = np.arange(0, len(emb) - WINDOW + 1, stride)
        windows.append(np.stack([emb[i : i + WINDOW] for i in idx]))
    return np.concatenate(windows) if windows else np.zeros((0, WINDOW, 96), np.float32)


@dataclass
class TrainResult:
    classifier: LyraClassifier
    recall: float  # held-out positives detected at the threshold
    false_accepts: float  # held-out negatives wrongly accepted


def train_classifier(
    pos: np.ndarray,
    neg: np.ndarray,
    threshold: float = 0.5,
    hidden: int = 64,
    seed: int = 0,
) -> TrainResult:
    from sklearn.neural_network import MLPClassifier

    x = np.concatenate([pos, neg]).reshape(len(pos) + len(neg), -1).astype(np.float32)
    y = np.concatenate([np.ones(len(pos)), np.zeros(len(neg))])
    order = np.random.default_rng(seed).permutation(len(x))
    x, y = x[order], y[order]
    split = int(len(x) * 0.85)
    # Balance the classes: there are many more negatives than positives.
    weights = np.where(y[:split] == 1, len(neg) / max(1, len(pos)), 1.0)
    mean = x[:split].mean(axis=0)
    std = x[:split].std(axis=0) + 1e-6
    mlp = MLPClassifier(
        hidden_layer_sizes=(hidden,),
        alpha=1e-3,
        max_iter=300,
        early_stopping=True,
        random_state=seed,
    )
    mlp.fit((x[:split] - mean) / std, y[:split], sample_weight=weights)
    clf = LyraClassifier(mlp.coefs_, mlp.intercepts_, mean, std)
    scores = clf.predict(x[split:])
    test_y = y[split:]
    recall = float(np.mean(scores[test_y == 1] >= threshold)) if np.any(test_y == 1) else 0.0
    false_acc = float(np.mean(scores[test_y == 0] >= threshold)) if np.any(test_y == 0) else 0.0
    return TrainResult(clf, recall, false_acc)


def train(
    out: Path = DEFAULT_MODEL,
    n_pos: int = 2500,
    n_neg: int = 6000,
    seed: int = 0,
    log: Callable[[str], None] = print,
) -> TrainResult:
    synth = Synth()
    user = load_user_samples()
    log(f"your recordings: {len(user)} (in {SAMPLES_DIR})")
    data = build_dataset(synth, synth.pick_voice, n_pos, n_neg, user, seed, log=log)
    t0 = time.perf_counter()
    pos, neg = embed(data.positives), embed(data.negatives)
    log(f"embedded {len(pos)} + {len(neg)} clips ({time.perf_counter() - t0:.0f} s)")
    streamed = stream_windows(data.streams)
    minutes = sum(a.size for a in data.streams) / SAMPLE_RATE / 60
    log(f"continuous-speech negatives: {len(streamed)} windows from {minutes:.0f} min of talk")
    neg = np.concatenate([neg, streamed])
    result = train_classifier(pos, neg, seed=seed)
    result.classifier.save(out)
    log(
        f"saved {out}: recall {result.recall:.1%}, false accepts {result.false_accepts:.2%} "
        "(held-out clips; Whisper double-checks every wake)"
    )
    return result
