from pathlib import Path

from lyra.config import load_config


def test_loads_project_config():
    config = load_config()
    assert config.assistant.name == "Lyra"
    assert config.assistant.wake_word == "lyra"
    assert "phone_call" in config.safety.confirm_tools


def test_missing_file_falls_back_to_defaults(tmp_path: Path):
    config = load_config(tmp_path / "missing.yaml")
    assert config.models.fast.startswith("claude-")
    assert config.voice.stt_device == "cuda"


def test_custom_file_overrides(tmp_path: Path):
    custom = tmp_path / "config.yaml"
    custom.write_text("assistant:\n  name: Test\n  wake_word: test\n", encoding="utf-8")
    config = load_config(custom)
    assert config.assistant.name == "Test"
    assert config.assistant.user_title == "Boss"


def test_allowed_folders_expand_home():
    config = load_config()
    assert all(p.is_absolute() for p in config.safety.resolved_folders())
