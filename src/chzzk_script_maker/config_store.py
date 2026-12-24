"""Atomic JSON configuration store, defaults, validation, and sanitization."""

from __future__ import annotations

import json
import os
import re
import tempfile
import time
from copy import deepcopy
from pathlib import Path
from typing import Any, Dict, List, Optional

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "config.json"

DEFAULT_MODEL = "deepdml/faster-whisper-large-v3-turbo-ct2"
ALLOWED_DEVICES = {"auto", "cuda", "cpu"}
ALLOWED_COMPUTE_TYPES = {"auto", "int8", "int8_float16", "float16", "float32"}
ALLOWED_OUTPUT_FORMATS = {"txt", "srt"}
ALLOWED_AUDIO_FORMATS = {"m4a", "opus"}
AUTH_COOKIE_NAMES = ("NID_AUT", "NID_SES")

CONTROL_CHARS_RE = re.compile(r"[\x00-\x1f\x7f]")
INVALID_FILENAME_CHARS_RE = re.compile(r'[<>:"/\\|?*\x00-\x1f\r\n]+')
SAFE_CHANNEL_ID_RE = re.compile(r"^[A-Za-z0-9_-]{1,128}$")

WINDOWS_RESERVED_NAMES = {
    "CON",
    "PRN",
    "AUX",
    "NUL",
    *(f"COM{i}" for i in range(1, 10)),
    *(f"LPT{i}" for i in range(1, 10)),
}

WHISPER_MODEL_PRESETS = [
    ("deepdml/faster-whisper-large-v3-turbo-ct2", "large-v3-turbo (권장 · 고속/고정확)"),
    ("large-v3", "large-v3 풀모델 (최고 정확도 · VRAM/시간 증가)"),
    ("medium", "medium (경량 · 저사양/CPU 권장)"),
    ("small", "small (초경량 · CPU 테스트용)"),
]


def default_config() -> Dict[str, Any]:
    return {
        "channels": [],
        "poll_interval_sec": 30,
        "meta_poll_interval_sec": 60,
        "output_dir": "scripts",
        "output_formats": ["txt", "srt"],
        "save_audio": False,
        "audio_format": "m4a",
        "whisper": {
            "model": DEFAULT_MODEL,
            "device": "auto",
            "compute_type": "auto",
            "language": "ko",
            "beam_size": 5,
            "best_of": 5,
            "global_prompt": "",
        },
        "vad": {
            "threshold": 0.5,
            "min_silence_ms": 700,
            "min_speech_ms": 250,
            "soft_split_s": 12.0,
            "soft_silence_ms": 250,
            "max_speech_s": 20.0,
            "audio_marker_min_sec": 25.0,
        },
        "chat": {
            "enabled": True,
            "save_raw_chat": True,
            "spike_multiplier": 2.8,
            "spike_min_msgs_30s": 25,
            "max_digest_chats_per_min": 3,
        },
        "snapshots": {
            "enabled": False,
            "interval_minutes": 10,
            "on_meta_change": True,
            "on_chat_spike": True,
            "cooldown_sec": 30,
            "max_per_broadcast": 200,
        },
        "cookies": {"NID_AUT": "", "NID_SES": ""},
        "log_enabled": True,
    }


def sanitize_cookie(value: Any) -> str:
    """Strip whitespace and control/header-injection characters from a cookie value."""
    if value is None:
        return ""
    cleaned = CONTROL_CHARS_RE.sub("", str(value)).strip()
    cleaned = cleaned.replace(";", "")
    return cleaned


def sanitize_filename_part(name: str, fallback: str, max_len: int = 80) -> str:
    cleaned = INVALID_FILENAME_CHARS_RE.sub("_", (name or "").strip())
    cleaned = re.sub(r"\s+", " ", cleaned).strip(" .")
    if not cleaned:
        return fallback
    stem = cleaned.split(".", 1)[0].upper()
    if stem in WINDOWS_RESERVED_NAMES:
        cleaned = f"_{cleaned}"
    return cleaned[:max_len].strip(" .") or fallback


def clamp_int(value: Any, default: int, min_val: int, max_val: int) -> int:
    try:
        num = int(value)
    except (TypeError, ValueError):
        return default
    return max(min_val, min(max_val, num))


def clamp_float(value: Any, default: float, min_val: float, max_val: float) -> float:
    try:
        num = float(value)
    except (TypeError, ValueError):
        return default
    if num != num:  # NaN check
        return default
    return max(min_val, min(max_val, num))


def normalize_output_formats(value: Any) -> List[str]:
    if isinstance(value, str):
        items = [part.strip().lower() for part in value.split(",")]
    elif isinstance(value, (list, tuple, set)):
        items = [str(part).strip().lower() for part in value]
    else:
        return ["txt", "srt"]
    filtered = []
    for fmt in ("txt", "srt"):
        if fmt in items and fmt not in filtered:
            filtered.append(fmt)
    return filtered or ["txt", "srt"]


def normalize_channel(item: Any) -> Optional[Dict[str, Any]]:
    if not isinstance(item, dict):
        return None
    channel_id = CONTROL_CHARS_RE.sub("", str(item.get("id", ""))).strip()
    if not SAFE_CHANNEL_ID_RE.fullmatch(channel_id):
        return None
    name = CONTROL_CHARS_RE.sub("", str(item.get("name", ""))).strip() or channel_id
    enabled = bool(item.get("enabled", True))
    custom_prompt = CONTROL_CHARS_RE.sub(
        "", str(item.get("custom_prompt", "") or "")
    ).strip()[:200]
    language = CONTROL_CHARS_RE.sub("", str(item.get("language", "") or "")).strip().lower()[:16]
    save_audio_raw = item.get("save_audio")
    if save_audio_raw is None:
        save_audio: Optional[bool] = None
    else:
        save_audio = bool(save_audio_raw)
    snapshots_raw = item.get("snapshots")
    if snapshots_raw is None:
        snapshots: Optional[bool] = None
    else:
        snapshots = bool(snapshots_raw)
    return {
        "id": channel_id,
        "name": name[:80],
        "enabled": enabled,
        "custom_prompt": custom_prompt,
        "language": language,
        "save_audio": save_audio,
        "snapshots": snapshots,
    }


def normalize_config(raw: Any) -> Dict[str, Any]:
    cfg = default_config()
    if not isinstance(raw, dict):
        return cfg

    # Channels (deduplicated by id)
    seen_ids = set()
    channels = []
    raw_channels = raw.get("channels")
    if isinstance(raw_channels, list):
        for item in raw_channels:
            ch = normalize_channel(item)
            if ch and ch["id"] not in seen_ids:
                seen_ids.add(ch["id"])
                channels.append(ch)
    cfg["channels"] = channels

    cfg["poll_interval_sec"] = clamp_int(raw.get("poll_interval_sec"), 30, 5, 3600)
    cfg["meta_poll_interval_sec"] = clamp_int(raw.get("meta_poll_interval_sec"), 60, 15, 300)

    out_dir = CONTROL_CHARS_RE.sub("", str(raw.get("output_dir") or "scripts")).strip()
    cfg["output_dir"] = out_dir or "scripts"

    cfg["output_formats"] = normalize_output_formats(raw.get("output_formats"))
    cfg["save_audio"] = bool(raw.get("save_audio", False))

    audio_fmt = str(raw.get("audio_format") or "m4a").strip().lower()
    cfg["audio_format"] = audio_fmt if audio_fmt in ALLOWED_AUDIO_FORMATS else "m4a"

    # Whisper settings
    raw_w = raw.get("whisper") if isinstance(raw.get("whisper"), dict) else {}
    w_def = cfg["whisper"]
    model = CONTROL_CHARS_RE.sub("", str(raw_w.get("model") or w_def["model"])).strip()
    w_def["model"] = model or DEFAULT_MODEL
    device = str(raw_w.get("device") or "auto").strip().lower()
    w_def["device"] = device if device in ALLOWED_DEVICES else "auto"
    compute_type = str(raw_w.get("compute_type") or "auto").strip().lower()
    w_def["compute_type"] = compute_type if compute_type in ALLOWED_COMPUTE_TYPES else "auto"
    lang = CONTROL_CHARS_RE.sub("", str(raw_w.get("language") or "ko")).strip().lower()
    w_def["language"] = lang or "ko"
    w_def["beam_size"] = clamp_int(raw_w.get("beam_size"), 5, 1, 10)
    w_def["best_of"] = clamp_int(raw_w.get("best_of"), 5, 1, 10)
    w_def["global_prompt"] = CONTROL_CHARS_RE.sub(
        "", str(raw_w.get("global_prompt") or "")
    ).strip()[:200]

    # VAD settings
    raw_v = raw.get("vad") if isinstance(raw.get("vad"), dict) else {}
    v_def = cfg["vad"]
    v_def["threshold"] = clamp_float(raw_v.get("threshold"), 0.5, 0.1, 0.95)
    v_def["min_silence_ms"] = clamp_int(raw_v.get("min_silence_ms"), 700, 200, 3000)
    v_def["min_speech_ms"] = clamp_int(raw_v.get("min_speech_ms"), 250, 100, 2000)
    v_def["max_speech_s"] = clamp_float(raw_v.get("max_speech_s"), 20.0, 6.0, 28.0)
    v_def["soft_split_s"] = clamp_float(
        raw_v.get("soft_split_s"), 12.0, 4.0, min(25.0, v_def["max_speech_s"])
    )
    v_def["soft_silence_ms"] = clamp_int(raw_v.get("soft_silence_ms"), 250, 100, 1000)
    v_def["audio_marker_min_sec"] = clamp_float(
        raw_v.get("audio_marker_min_sec"), 25.0, 10.0, 300.0
    )

    # Chat settings (Tier 2)
    raw_chat = raw.get("chat") if isinstance(raw.get("chat"), dict) else {}
    c_def = cfg["chat"]
    c_def["enabled"] = bool(raw_chat.get("enabled", True))
    c_def["save_raw_chat"] = bool(raw_chat.get("save_raw_chat", True))
    c_def["spike_multiplier"] = clamp_float(raw_chat.get("spike_multiplier"), 2.8, 1.5, 10.0)
    c_def["spike_min_msgs_30s"] = clamp_int(raw_chat.get("spike_min_msgs_30s"), 25, 5, 500)
    c_def["max_digest_chats_per_min"] = clamp_int(
        raw_chat.get("max_digest_chats_per_min"), 3, 0, 20
    )

    # Snapshot settings (Tier 3, default OFF)
    raw_snap = raw.get("snapshots") if isinstance(raw.get("snapshots"), dict) else {}
    s_def = cfg["snapshots"]
    s_def["enabled"] = bool(raw_snap.get("enabled", False))
    s_def["interval_minutes"] = clamp_int(raw_snap.get("interval_minutes"), 10, 0, 120)
    s_def["on_meta_change"] = bool(raw_snap.get("on_meta_change", True))
    s_def["on_chat_spike"] = bool(raw_snap.get("on_chat_spike", True))
    s_def["cooldown_sec"] = clamp_int(raw_snap.get("cooldown_sec"), 30, 10, 300)
    s_def["max_per_broadcast"] = clamp_int(raw_snap.get("max_per_broadcast"), 200, 10, 1000)

    # Cookies
    raw_c = raw.get("cookies") if isinstance(raw.get("cookies"), dict) else {}
    cfg["cookies"] = {name: sanitize_cookie(raw_c.get(name, "")) for name in AUTH_COOKIE_NAMES}

    cfg["log_enabled"] = bool(raw.get("log_enabled", True))
    return cfg


def resolve_output_dir(output_dir: str, base_dir: Optional[Path] = None) -> Path:
    root = Path(base_dir) if base_dir is not None else PROJECT_ROOT
    expanded = os.path.expanduser((output_dir or "scripts").strip() or "scripts")
    p = Path(expanded)
    if not p.is_absolute():
        p = root / p
    return p.resolve()


def effective_save_audio(cfg: Dict[str, Any], channel: Dict[str, Any]) -> bool:
    override = channel.get("save_audio")
    if override is None:
        return bool(cfg.get("save_audio", False))
    return bool(override)


def effective_snapshots_enabled(cfg: Dict[str, Any], channel: Dict[str, Any]) -> bool:
    override = channel.get("snapshots")
    if override is None:
        snap_cfg = cfg.get("snapshots")
        return bool(snap_cfg.get("enabled", False)) if isinstance(snap_cfg, dict) else False
    return bool(override)


class ConfigStore:
    """Thread-safe atomic JSON configuration loader/saver."""

    def __init__(self, path: Optional[Path] = None) -> None:
        self.path = Path(path) if path is not None else DEFAULT_CONFIG_PATH

    def load(self) -> Dict[str, Any]:
        if not self.path.is_file():
            return default_config()
        try:
            with open(self.path, "r", encoding="utf-8") as f:
                raw = json.load(f)
        except (OSError, json.JSONDecodeError, UnicodeError):
            return default_config()
        return normalize_config(raw)

    def save(self, config: Dict[str, Any]) -> Dict[str, Any]:
        normalized = normalize_config(config)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        payload = json.dumps(normalized, ensure_ascii=False, indent=2) + "\n"

        fd, tmp_name = tempfile.mkstemp(
            prefix=".config_", suffix=".tmp", dir=str(self.path.parent)
        )
        try:
            with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as f:
                f.write(payload)
                f.flush()
                os.fsync(f.fileno())

            last_err: Optional[OSError] = None
            for attempt in range(5):
                try:
                    os.replace(tmp_name, self.path)
                    last_err = None
                    break
                except OSError as err:
                    last_err = err
                    time.sleep(0.1 * (attempt + 1))
            if last_err is not None:
                raise last_err
        except Exception:
            try:
                if os.path.exists(tmp_name):
                    os.remove(tmp_name)
            except OSError:
                pass
            raise
        return deepcopy(normalized)

    def mtime_ns(self) -> Optional[int]:
        try:
            return self.path.stat().st_mtime_ns
        except OSError:
            return None
