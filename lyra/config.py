"""Configuration: non-secret settings from config.yaml, secrets from .env / environment."""

from __future__ import annotations

from pathlib import Path

import yaml
from pydantic import BaseModel, Field
from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "config.yaml"


class AssistantConfig(BaseModel):
    name: str = "Lyra"
    wake_word: str = "lyra"
    user_title: str = "Boss"


class ModelsConfig(BaseModel):
    fast: str = "claude-haiku-5-5"
    smart: str = "claude-sonnet-5-5"


class VoiceConfig(BaseModel):
    stt_model: str = "medium"  # medium hears an Indian-accent "Lyra"; small often doesn't
    stt_device: str = "cuda"
    stt_language: str | None = "en"  # None = auto-detect (slower)
    tts_engine: str = "piper"
    tts_voice: str = "en_US-lessac-medium"  # any voice from rhasspy/piper-voices
    tts_speed: float = 1.1  # 1.2 = 20% faster speech
    speak_replies: bool = True  # chat reads every reply aloud
    vad_threshold: float = 0.5  # Silero speech probability that counts as talking
    end_silence_ms: int = 700  # quiet this long after speaking = end of request
    max_utterance_s: float = 15.0
    no_speech_timeout_s: float = 8.0
    wake_model: str | None = None  # default models/wakeword/lyra.npz
    wake_threshold: float = 0.5  # detector score that counts as "Lyra" (Whisper then confirms)
    wake_patience: int = 1  # consecutive 80 ms steps above the threshold
    wake_threshold_speaking: float = 0.35  # while Lyra talks (Whisper checks before cutting)


class UiConfig(BaseModel):
    enabled: bool = True  # tray icon + transcript overlay in voice mode
    listen_toggle: str = "<ctrl>+l"  # listen mode on/off: hears everything, no wake word
    listen_parallel: int = 3  # listen mode: requests worked on at the same time
    push_to_talk: str = "<ctrl>+<alt>+<space>"  # talk without the wake word (pynput syntax)
    stop_hotkey: str = "<ctrl>+<alt>+x"  # stop talking / cancel the task
    typed_input: bool = True  # type requests in the terminal while voice mode runs
    latency_log: str | None = "logs/latency.jsonl"  # one line per request; None = off


class SafetyConfig(BaseModel):
    allowed_folders: list[str] = Field(default_factory=list)
    confirm_tools: list[str] = Field(default_factory=list)

    def resolved_folders(self) -> list[Path]:
        """Real paths: ``~/Desktop`` follows Windows to OneDrive\\Desktop if it moved."""
        from lyra.winpaths import expand_user_path

        return [expand_user_path(p).resolve() for p in self.allowed_folders]


class Secrets(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=PROJECT_ROOT / ".env", env_file_encoding="utf-8", extra="ignore"
    )

    anthropic_api_key: str | None = None
    elevenlabs_api_key: str | None = None


class Config(BaseModel):
    assistant: AssistantConfig = Field(default_factory=AssistantConfig)
    models: ModelsConfig = Field(default_factory=ModelsConfig)
    voice: VoiceConfig = Field(default_factory=VoiceConfig)
    ui: UiConfig = Field(default_factory=UiConfig)
    safety: SafetyConfig = Field(default_factory=SafetyConfig)
    secrets: Secrets = Field(default_factory=Secrets, exclude=True)


def load_config(path: Path | str | None = None) -> Config:
    """Load config.yaml (if present) and merge secrets from the environment."""
    config_path = Path(path) if path else DEFAULT_CONFIG_PATH
    data: dict = {}
    if config_path.exists():
        data = yaml.safe_load(config_path.read_text(encoding="utf-8")) or {}
    return Config(**data, secrets=Secrets())
