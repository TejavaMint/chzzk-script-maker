"""Optional Tier 3 event-triggered 360p JPEG snapshot capture (isolated FFmpeg subprocess)."""

from __future__ import annotations

import asyncio
import logging
import re
import time
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional

from chzzk_script_maker.audio_capture import format_ffmpeg_headers
from chzzk_script_maker.script_writer import BroadcastScriptWriter, format_hms

logger = logging.getLogger("chzzk-script-maker")
_SAFE_REASON_RE = re.compile(r"[^a-zA-Z0-9_-]+")


def build_snapshot_command(
    ffmpeg_path: Path,
    video_hls_url: str,
    headers: Optional[Dict[str, str]],
    output_jpg: Path,
) -> List[str]:
    """Build a lightweight single-frame 360p-wide JPEG FFmpeg command."""
    cmd: List[str] = [
        str(ffmpeg_path),
        "-hide_banner",
        "-loglevel",
        "error",
        "-rw_timeout",
        "10000000",
    ]
    hdr_str = format_ffmpeg_headers(headers)
    if hdr_str:
        cmd.extend(["-headers", hdr_str])
    cmd.extend(
        [
            "-i",
            video_hls_url,
            "-frames:v",
            "1",
            "-vf",
            "scale='min(640,iw)':-2",
            "-q:v",
            "6",
            "-y",
            str(output_jpg),
        ]
    )
    return cmd


class SnapshotManager:
    """Rate-limited, single-flight snapshot capturer for one broadcast session."""

    def __init__(
        self,
        ffmpeg_path: Path,
        writer: BroadcastScriptWriter,
        enabled: bool = False,
        cooldown_sec: float = 30.0,
        max_per_broadcast: int = 200,
    ) -> None:
        self.ffmpeg_path = ffmpeg_path
        self.writer = writer
        self.enabled = bool(enabled)
        self.cooldown_sec = max(10.0, float(cooldown_sec))
        self.max_per_broadcast = max(1, int(max_per_broadcast))
        self.captured_count = 0
        self._last_capture_mono = -10_000.0
        self._lock = asyncio.Lock()

    async def trigger(
        self,
        reason: str,
        note: str,
        video_hls_url: Optional[str],
        headers: Dict[str, str],
        wall_dt: Optional[datetime] = None,
        force: bool = False,
    ) -> Optional[Path]:
        if not self.enabled or not video_hls_url:
            return None
        if self.captured_count >= self.max_per_broadcast:
            return None

        now_mono = time.monotonic()
        if not force and (now_mono - self._last_capture_mono) < self.cooldown_sec:
            return None

        async with self._lock:
            now_mono = time.monotonic()
            if self.captured_count >= self.max_per_broadcast:
                return None
            if not force and (now_mono - self._last_capture_mono) < self.cooldown_sec:
                return None

            dt = wall_dt or datetime.now()
            elapsed_s = max(0.0, (dt - self.writer.open_datetime).total_seconds())
            hms_file = format_hms(elapsed_s).replace(":", "_")
            safe_reason = _SAFE_REASON_RE.sub("_", reason or "event").strip("_")[:24] or "event"

            self.writer.snapshots_dir.mkdir(parents=True, exist_ok=True)
            out_jpg = self.writer.snapshots_dir / f"{hms_file}_{safe_reason}.jpg"
            cmd = build_snapshot_command(self.ffmpeg_path, video_hls_url, headers, out_jpg)

            try:
                proc = await asyncio.create_subprocess_exec(
                    *cmd,
                    stdout=asyncio.subprocess.DEVNULL,
                    stderr=asyncio.subprocess.PIPE,
                )
                try:
                    await asyncio.wait_for(proc.wait(), timeout=20.0)
                except asyncio.TimeoutError:
                    proc.kill()
                    await proc.wait()
                    logger.debug("스냅샷 캡처 시간 초과 (%s)", reason)
                    return None
            except Exception as err:
                logger.debug("스냅샷 캡처 실행 실패 (%s): %s", reason, err)
                return None

            if out_jpg.is_file() and out_jpg.stat().st_size > 0:
                self._last_capture_mono = time.monotonic()
                self.captured_count += 1
                rel_path = f"snapshots/{out_jpg.name}"
                await asyncio.to_thread(
                    self.writer.append_event,
                    "snapshot",
                    dt,
                    {
                        "path": rel_path,
                        "reason": reason,
                        "note": (note or "")[:120],
                    },
                )
                return out_jpg
            return None
