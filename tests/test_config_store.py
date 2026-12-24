from pathlib import Path

from chzzk_script_maker.config_store import (
    ConfigStore,
    default_config,
    effective_save_audio,
    effective_snapshots_enabled,
    normalize_config,
    resolve_output_dir,
    sanitize_cookie,
    sanitize_filename_part,
)


def test_default_config_and_atomic_save_load(tmp_path: Path):
    store = ConfigStore(tmp_path / "config.json")
    cfg = store.load()
    assert cfg["output_dir"] == "scripts"
    assert cfg["output_formats"] == ["txt", "srt"]
    assert cfg["whisper"]["beam_size"] == 5
    assert cfg["vad"]["max_speech_s"] == 20.0

    cfg["channels"].append(
        {"id": "abcdef1234567890abcdef1234567890", "name": "테스터", "custom_prompt": "게임명"}
    )
    cfg["cookies"]["NID_AUT"] = " abc;def\r\n "
    store.save(cfg)

    reloaded = store.load()
    assert len(reloaded["channels"]) == 1
    assert reloaded["channels"][0]["name"] == "테스터"
    assert reloaded["cookies"]["NID_AUT"] == "abcdef"
    assert reloaded["channels"][0]["save_audio"] is None


def test_normalize_clamps_and_deduplicates():
    raw = {
        "channels": [
            {"id": "ch_12345678", "name": "A"},
            {"id": "ch_12345678", "name": "Duplicate"},
            {"id": "bad id!", "name": "Invalid"},
        ],
        "poll_interval_sec": 1,
        "output_formats": ["invalid"],
        "whisper": {"beam_size": 99, "device": "quantum"},
        "vad": {"threshold": 5.0, "max_speech_s": 10.0, "soft_split_s": 25.0},
    }
    norm = normalize_config(raw)
    assert len(norm["channels"]) == 1
    assert norm["poll_interval_sec"] == 5
    assert norm["output_formats"] == ["txt", "srt"]
    assert norm["whisper"]["beam_size"] == 10
    assert norm["whisper"]["device"] == "auto"
    assert norm["vad"]["threshold"] == 0.95
    assert norm["vad"]["max_speech_s"] == 10.0
    assert norm["vad"]["soft_split_s"] == 10.0


def test_sanitization_and_effective_save_audio(tmp_path: Path):
    assert sanitize_cookie(" val\r\n;ue ") == "value"
    assert sanitize_filename_part("CON", "fb") == "_CON"
    assert sanitize_filename_part('a<>:"/\\|?*b', "fb") == "a_b"
    assert resolve_output_dir("scripts", tmp_path) == (tmp_path / "scripts").resolve()

    cfg = default_config()
    cfg["save_audio"] = True
    assert effective_save_audio(cfg, {"save_audio": None}) is True
    assert effective_save_audio(cfg, {"save_audio": False}) is False
    cfg["save_audio"] = False
    assert effective_save_audio(cfg, {"save_audio": True}) is True

    assert cfg["snapshots"]["enabled"] is False
    assert cfg["chat"]["enabled"] is True
    assert effective_snapshots_enabled(cfg, {"snapshots": None}) is False
    assert effective_snapshots_enabled(cfg, {"snapshots": True}) is True
    cfg["snapshots"]["enabled"] = True
    assert effective_snapshots_enabled(cfg, {"snapshots": None}) is True
    assert effective_snapshots_enabled(cfg, {"snapshots": False}) is False
