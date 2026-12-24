"""Broadcast folder writer (.txt, .srt, events.jsonl, chat.jsonl) with resume & SRT continuity."""

from __future__ import annotations

import json
import os
import re
import threading
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

from chzzk_script_maker.config_store import normalize_output_formats, sanitize_filename_part

_BROADCAST_DIR_RE = re.compile(
    r"^(\d{4})-(\d{2})-(\d{2}) (\d{2})[\u2236:](\d{2})[\u2236:](\d{2}), (.*)$"
)
_BROADCAST_FILE_RE = re.compile(
    r"^(\d{4})-(\d{2})-(\d{2}) (\d{2})[\u2236:](\d{2})[\u2236:](\d{2}), (.*)\.(txt|srt)$",
    re.IGNORECASE,
)
_SRT_TIME_LINE_RE = re.compile(
    r"^\d{2,}:\d{2}:\d{2},\d{3}\s*-->\s*(\d{2,}):(\d{2}):(\d{2}),(\d{3})"
)


def parse_open_datetime(open_date_str: str, fallback: Optional[datetime] = None) -> datetime:
    raw = (open_date_str or "").strip()
    for fmt in ("%Y-%m-%d %H:%M:%S", "%Y-%m-%dT%H:%M:%S"):
        try:
            return datetime.strptime(raw[:19], fmt)
        except ValueError:
            continue
    return fallback or datetime.now()


def format_hms(seconds: float) -> str:
    total = max(0, int(seconds))
    hours, rem = divmod(total, 3600)
    minutes, secs = divmod(rem, 60)
    return f"{hours:02d}:{minutes:02d}:{secs:02d}"


def format_srt_timestamp(seconds: float) -> str:
    total_ms = max(0, int(round(seconds * 1000.0)))
    hours, rem = divmod(total_ms, 3_600_000)
    minutes, rem = divmod(rem, 60_000)
    secs, ms = divmod(rem, 1000)
    return f"{hours:02d}:{minutes:02d}:{secs:02d},{ms:03d}"


def find_existing_broadcast_dir(
    streamer_dir: Path,
    target_dt: datetime,
    safe_title: str,
    tolerance_sec: int = 300,
) -> Optional[Tuple[datetime, Path]]:
    """Find an existing broadcast subdirectory matching the same start time (±tolerance_sec)."""
    if not streamer_dir.is_dir():
        return None
    best: Optional[Tuple[float, datetime, Path]] = None
    try:
        entries = list(streamer_dir.iterdir())
    except OSError:
        return None

    for entry in entries:
        if not entry.is_dir():
            continue
        m = _BROADCAST_DIR_RE.match(entry.name)
        if not m:
            continue
        if safe_title != "제목없음" and "제목없음" in entry.name:
            continue
        try:
            dir_dt = datetime(
                int(m.group(1)),
                int(m.group(2)),
                int(m.group(3)),
                int(m.group(4)),
                int(m.group(5)),
                int(m.group(6)),
            )
        except ValueError:
            continue
        diff = abs((dir_dt - target_dt).total_seconds())
        if diff <= tolerance_sec and (best is None or diff < best[0]):
            best = (diff, dir_dt, entry)

    if best is None:
        return None
    return best[1], best[2]


def find_existing_broadcast_base(
    search_dir: Path,
    target_dt: datetime,
    safe_streamer: str,
    safe_title: str,
    tolerance_sec: int = 300,
) -> Optional[Tuple[datetime, Path]]:
    """Find an existing .txt or .srt stem inside search_dir matching the broadcast start time."""
    if not search_dir.is_dir():
        return None
    best: Optional[Tuple[float, datetime, Path]] = None
    try:
        entries = os.listdir(search_dir)
    except OSError:
        return None

    for fname in entries:
        m = _BROADCAST_FILE_RE.match(fname)
        if not m:
            continue
        if safe_streamer != "미상_스트리머" and "미상_스트리머" in fname:
            continue
        if safe_title != "제목없음" and "제목없음" in fname:
            continue
        try:
            file_dt = datetime(
                int(m.group(1)),
                int(m.group(2)),
                int(m.group(3)),
                int(m.group(4)),
                int(m.group(5)),
                int(m.group(6)),
            )
        except ValueError:
            continue
        diff = abs((file_dt - target_dt).total_seconds())
        if diff <= tolerance_sec:
            stem = Path(fname).stem
            base_path = search_dir / stem
            if best is None or diff < best[0]:
                best = (diff, file_dt, base_path)

    if best is None:
        return None
    return best[1], best[2]


def parse_last_srt_state(srt_path: Path) -> Tuple[int, float]:
    """Recover (last_cue_index, last_end_seconds) from an existing SRT file."""
    if not srt_path.is_file():
        return 0, 0.0
    try:
        content = srt_path.read_text(encoding="utf-8", errors="ignore")
    except OSError:
        return 0, 0.0

    last_index = 0
    last_end_s = 0.0
    lines = [line.strip() for line in content.splitlines()]
    for i, line in enumerate(lines):
        m = _SRT_TIME_LINE_RE.match(line)
        if not m:
            continue
        h, mi, s, ms = (int(m.group(1)), int(m.group(2)), int(m.group(3)), int(m.group(4)))
        end_s = h * 3600 + mi * 60 + s + ms / 1000.0
        if end_s >= last_end_s:
            last_end_s = end_s
        if i > 0 and lines[i - 1].isdigit():
            last_index = max(last_index, int(lines[i - 1]))
        else:
            last_index += 1
    return last_index, last_end_s


def count_existing_lines(txt_path: Path) -> int:
    if not txt_path.is_file():
        return 0
    try:
        with open(txt_path, "r", encoding="utf-8", errors="ignore") as f:
            return sum(1 for line in f if line.strip())
    except OSError:
        return 0


class BroadcastScriptWriter:
    """Writes .txt, .srt, events.jsonl, and chat.jsonl inside a per-broadcast folder."""

    def __init__(
        self,
        output_root: Path,
        streamer_name: str,
        broadcast_title: str,
        open_datetime: datetime,
        output_formats: Iterable[str] = ("txt", "srt"),
        resume_tolerance_sec: int = 300,
    ) -> None:
        self._lock = threading.Lock()
        self.output_root = Path(output_root)
        self.safe_streamer = sanitize_filename_part(streamer_name, "미상_스트리머", max_len=40)
        self.safe_title = sanitize_filename_part(broadcast_title, "제목없음", max_len=60)
        self.output_formats: List[str] = normalize_output_formats(list(output_formats))

        self.streamer_dir = self.output_root / self.safe_streamer
        self.streamer_dir.mkdir(parents=True, exist_ok=True)

        matched_dir = None
        if self.safe_streamer != "미상_스트리머":
            matched_dir = find_existing_broadcast_dir(
                self.streamer_dir,
                open_datetime,
                self.safe_title,
                tolerance_sec=resume_tolerance_sec,
            )

        if matched_dir is not None:
            self.open_datetime, self.broadcast_dir = matched_dir
            self.resumed = True
            matched_base = find_existing_broadcast_base(
                self.broadcast_dir,
                self.open_datetime,
                self.safe_streamer,
                self.safe_title,
                tolerance_sec=resume_tolerance_sec,
            )
            if matched_base is not None:
                _, self.base_path = matched_base
            else:
                dt = self.open_datetime
                open_dt_part = (
                    f"{dt.year:04d}-{dt.month:02d}-{dt.day:02d} "
                    f"{dt.hour:02d}\u2236{dt.minute:02d}\u2236{dt.second:02d}"
                )
                self.base_path = self.broadcast_dir / (
                    f"{open_dt_part}, {self.safe_streamer}, {self.safe_title}"
                )
        else:
            self.open_datetime = open_datetime
            dt = self.open_datetime
            open_dt_part = (
                f"{dt.year:04d}-{dt.month:02d}-{dt.day:02d} "
                f"{dt.hour:02d}\u2236{dt.minute:02d}\u2236{dt.second:02d}"
            )
            self.broadcast_dir = self.streamer_dir / f"{open_dt_part}, {self.safe_title}"
            self.broadcast_dir.mkdir(parents=True, exist_ok=True)
            self.base_path = self.broadcast_dir / (
                f"{open_dt_part}, {self.safe_streamer}, {self.safe_title}"
            )
            self.resumed = False

        self.txt_path: Path = self.base_path.with_suffix(".txt")
        self.srt_path: Path = self.base_path.with_suffix(".srt")
        self.events_path: Path = self.broadcast_dir / "events.jsonl"
        self.chat_path: Path = self.broadcast_dir / "chat.jsonl"
        self.digest_path: Path = self.broadcast_dir / "digest.md"
        self.prompt_path: Path = self.broadcast_dir / "prompt_timeline.md"
        self.snapshots_dir: Path = self.broadcast_dir / "snapshots"

        self._srt_index, self._last_srt_end_s = (
            parse_last_srt_state(self.srt_path) if self.resumed else (0, 0.0)
        )
        self._line_count = (
            count_existing_lines(self.txt_path)
            if (self.resumed and self.txt_path.is_file())
            else self._srt_index
        )

    @property
    def line_count(self) -> int:
        with self._lock:
            return self._line_count

    @property
    def primary_path(self) -> Path:
        if "srt" in self.output_formats:
            return self.srt_path
        return self.txt_path

    def update_output_formats(self, output_formats: Iterable[str]) -> None:
        with self._lock:
            self.output_formats = normalize_output_formats(list(output_formats))

    def _append_event_unlocked(
        self,
        event_type: str,
        wall_dt: datetime,
        payload: Dict[str, Any],
    ) -> None:
        elapsed_s = max(0.0, (wall_dt - self.open_datetime).total_seconds())
        record: Dict[str, Any] = {
            "type": event_type,
            "wall_time": wall_dt.strftime("%H:%M:%S"),
            "wall_iso": wall_dt.isoformat(timespec="seconds"),
            "elapsed_s": round(elapsed_s, 2),
            "elapsed_hms": format_hms(elapsed_s),
        }
        record.update(payload)
        line = json.dumps(record, ensure_ascii=False) + "\n"
        with open(self.events_path, mode="a", encoding="utf-8", newline="\n") as f:
            f.write(line)
            f.flush()

    def append_event(
        self,
        event_type: str,
        wall_dt: datetime,
        payload: Dict[str, Any],
    ) -> None:
        with self._lock:
            self._append_event_unlocked(event_type, wall_dt, payload)

    def append_chat_raw(self, record: Dict[str, Any]) -> None:
        line = json.dumps(record, ensure_ascii=False) + "\n"
        with self._lock:
            with open(self.chat_path, mode="a", encoding="utf-8", newline="\n") as f:
                f.write(line)
                f.flush()

    def append_utterance(
        self,
        text: str,
        start_wall_dt: datetime,
        end_wall_dt: datetime,
        duration_sec: float = 0.0,
    ) -> Dict[str, Any]:
        cleaned = (text or "").strip()
        if not cleaned:
            return {
                "line_count": self.line_count,
                "txt_path": str(self.txt_path),
                "srt_path": str(self.srt_path),
                "events_path": str(self.events_path),
            }

        with self._lock:
            raw_start_s = max(0.0, (start_wall_dt - self.open_datetime).total_seconds())
            raw_end_s = max(
                raw_start_s + max(0.2, duration_sec),
                (end_wall_dt - self.open_datetime).total_seconds(),
            )

            if "txt" in self.output_formats:
                wall_hms = start_wall_dt.strftime("%H:%M:%S")
                elapsed_hms = format_hms(raw_start_s)
                line = f"{wall_hms}-{elapsed_hms}-{cleaned}\n"
                with open(self.txt_path, mode="a", encoding="utf-8", newline="\n") as f:
                    f.write(line)
                    f.flush()

            if "srt" in self.output_formats:
                srt_start_s = max(self._last_srt_end_s, raw_start_s)
                srt_end_s = max(srt_start_s + 0.2, raw_end_s)
                self._srt_index += 1
                self._last_srt_end_s = srt_end_s
                block = (
                    f"{self._srt_index}\n"
                    f"{format_srt_timestamp(srt_start_s)} --> {format_srt_timestamp(srt_end_s)}\n"
                    f"{cleaned}\n\n"
                )
                with open(self.srt_path, mode="a", encoding="utf-8", newline="\n") as f:
                    f.write(block)
                    f.flush()

            self._append_event_unlocked(
                "subtitle",
                start_wall_dt,
                {
                    "text": cleaned,
                    "end_s": round(raw_end_s, 2),
                    "duration_s": round(max(0.0, raw_end_s - raw_start_s), 2),
                },
            )

            self._line_count += 1
            return {
                "line_count": self._line_count,
                "srt_index": self._srt_index,
                "txt_path": str(self.txt_path),
                "srt_path": str(self.srt_path),
                "events_path": str(self.events_path),
            }
