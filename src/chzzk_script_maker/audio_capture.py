"""FFmpeg HLS audio capture (16kHz s16le PCM pipe + optional fragmented audio archive)."""

from __future__ import annotations

import logging
import os
import shutil
import subprocess
from pathlib import Path
from typing import Dict, List, Optional

logger = logging.getLogger("chzzk-script-maker")


def find_ffmpeg_executable(base_dir: Optional[Path] = None) -> Optional[Path]:
    """Locate bundled ./ffmpeg/bin/ffmpeg(.exe) first, then system PATH."""
    exe_name = "ffmpeg.exe" if os.name == "nt" else "ffmpeg"
    if base_dir is not None:
        bundled = Path(base_dir) / "ffmpeg" / "bin" / exe_name
        if bundled.is_file():
            return bundled
    found = shutil.which("ffmpeg")
    return Path(found) if found else None


def format_ffmpeg_headers(headers: Optional[Dict[str, str]]) -> str:
    """Format HTTP headers for FFmpeg -headers flag (CRLF-delimited)."""
    if not headers:
        return ""
    lines = []
    for key, value in headers.items():
        k = str(key).strip()
        v = str(value).replace("\r", "").replace("\n", "").strip()
        if not k or not v:
            continue
        if k.lower() in {"referer", "origin", "user-agent", "cookie", "accept-language"}:
            lines.append(f"{k}: {v}")
    if not lines:
        return ""
    return "\r\n".join(lines) + "\r\n"


def audio_extension(audio_format: str) -> str:
    return ".ogg" if (audio_format or "").strip().lower() == "opus" else ".m4a"


def build_ffmpeg_command(
    ffmpeg_path: Path,
    hls_url: str,
    headers: Optional[Dict[str, str]] = None,
    audio_output_path: Optional[Path] = None,
    audio_format: str = "m4a",
) -> List[str]:
    """Build FFmpeg command reading HLS and outputting 16kHz mono s16le PCM to stdout."""
    cmd: List[str] = [
        str(ffmpeg_path),
        "-hide_banner",
        "-loglevel",
        "warning",
        "-nostats",
        "-rw_timeout",
        "15000000",
        "-reconnect",
        "1",
        "-reconnect_streamed",
        "1",
        "-reconnect_delay_max",
        "5",
    ]
    hdr_str = format_ffmpeg_headers(headers)
    if hdr_str:
        cmd.extend(["-headers", hdr_str])

    cmd.extend(["-i", hls_url])

    # Output 1: 16kHz mono PCM int16 to stdout for Silero VAD + Whisper
    cmd.extend(
        [
            "-map",
            "0:a:0",
            "-vn",
            "-ac",
            "1",
            "-ar",
            "16000",
            "-f",
            "s16le",
            "pipe:1",
        ]
    )

    # Output 2 (optional): crash-safe fragmented audio archive
    if audio_output_path is not None:
        out_path = Path(audio_output_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        fmt = (audio_format or "m4a").strip().lower()
        if fmt == "opus":
            cmd.extend(
                [
                    "-map",
                    "0:a:0",
                    "-vn",
                    "-c:a",
                    "libopus",
                    "-b:a",
                    "64k",
                    str(out_path),
                ]
            )
        else:
            cmd.extend(
                [
                    "-map",
                    "0:a:0",
                    "-vn",
                    "-c:a",
                    "aac",
                    "-b:a",
                    "96k",
                    "-movflags",
                    "+frag_keyframe+empty_moov+default_base_moof",
                    str(out_path),
                ]
            )
    return cmd


def _next_available_path(target: Path) -> Path:
    if not target.exists():
        return target
    idx = 1
    while True:
        candidate = target.with_name(f"{target.stem}_{idx:02d}{target.suffix}")
        if not candidate.exists():
            return candidate
        idx += 1


def _escape_concat_path(path: Path) -> str:
    return path.resolve().as_posix().replace("'", "'\\''")


def finalize_audio_parts(
    ffmpeg_path: Path,
    part_paths: List[Path],
    final_path: Path,
) -> Optional[Path]:
    """Merge numbered audio part files into final_path; keeps parts safely on concat error."""
    valid_parts = [p for p in part_paths if p.is_file() and p.stat().st_size > 0]
    if not valid_parts:
        # Clean up empty 0-byte part files
        for p in part_paths:
            try:
                if p.is_file() and p.stat().st_size == 0:
                    p.unlink()
            except OSError:
                pass
        return None

    target = _next_available_path(final_path)
    target.parent.mkdir(parents=True, exist_ok=True)

    if len(valid_parts) == 1:
        try:
            shutil.move(str(valid_parts[0]), str(target))
            return target
        except OSError as err:
            logger.warning("오디오 파일 이동 실패 (%s): %s", valid_parts[0], err)
            return valid_parts[0]

    list_file = target.with_suffix(".concat.txt")
    try:
        lines = [f"file '{_escape_concat_path(p)}'" for p in valid_parts]
        list_file.write_text("\n".join(lines) + "\n", encoding="utf-8")
        proc = subprocess.run(
            [
                str(ffmpeg_path),
                "-hide_banner",
                "-loglevel",
                "warning",
                "-f",
                "concat",
                "-safe",
                "0",
                "-i",
                str(list_file),
                "-c",
                "copy",
                str(target),
            ],
            capture_output=True,
            text=True,
            timeout=180,
            check=False,
        )
        if proc.returncode == 0 and target.is_file() and target.stat().st_size > 0:
            for p in part_paths:
                try:
                    if p.is_file():
                        p.unlink()
                except OSError:
                    pass
            try:
                list_file.unlink()
            except OSError:
                pass
            return target
        logger.warning(
            "오디오 병합 실패(원본 파트 보존됨, rc=%s): %s",
            proc.returncode,
            (proc.stderr or "").strip()[:300],
        )
        return None
    except Exception as err:
        logger.warning("오디오 병합 예외(원본 파트 보존됨): %s", err)
        return None
    finally:
        if list_file.is_file() and target.is_file() and target.stat().st_size > 0:
            try:
                list_file.unlink()
            except OSError:
                pass
