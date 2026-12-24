"""Live CHZZK channel monitor, FFmpeg capture, chat/meta/snapshot tracking, and Rich TUI."""

from __future__ import annotations

import argparse
import asyncio
import collections
import contextlib
import logging
import re
import signal
import sys
import time
from dataclasses import dataclass, field
from datetime import datetime
from logging.handlers import RotatingFileHandler
from pathlib import Path
from typing import Any, Deque, Dict, List, Optional

import aiohttp
from rich.console import Console, Group
from rich.live import Live
from rich.panel import Panel
from rich.table import Table
from rich.text import Text

from chzzk_script_maker.audio_capture import (
    audio_extension,
    build_ffmpeg_command,
    finalize_audio_parts,
    find_ffmpeg_executable,
)
from chzzk_script_maker.chat_collector import ChatSpikeEvent, ChzzkChatCollector
from chzzk_script_maker.chzzk_api import (
    LiveDetailResult,
    build_chzzk_headers,
    fetch_live_detail,
)
from chzzk_script_maker.config_store import (
    DEFAULT_CONFIG_PATH,
    PROJECT_ROOT,
    ConfigStore,
    effective_save_audio,
    effective_snapshots_enabled,
    resolve_output_dir,
)
from chzzk_script_maker.digest_builder import build_broadcast_digest
from chzzk_script_maker.hls_resolver import resolve_hls_streams
from chzzk_script_maker.inference_queue import InferenceCoordinator, InferenceJob
from chzzk_script_maker.script_writer import (
    BroadcastScriptWriter,
    format_hms,
    parse_open_datetime,
)
from chzzk_script_maker.snapshot_capture import SnapshotManager
from chzzk_script_maker.transcriber import ChannelContext, TranscriptionResult, WhisperEngine
from chzzk_script_maker.vad_segmenter import AudioMarker, SileroStreamSegmenter, VadConfig

logger = logging.getLogger("chzzk-script-maker")
LOG_FILE_PATH = PROJECT_ROOT / "app.log"
PCM_READ_BYTES = 8192  # ~256ms @ 16kHz mono int16
UI_LOG_MAX = 14
_URL_REDACT_RE = re.compile(r"https?://\S+")


class DequeLogHandler(logging.Handler):
    def __init__(self, target: Deque[str]) -> None:
        super().__init__()
        self.target = target

    def emit(self, record: logging.LogRecord) -> None:
        try:
            self.target.append(self.format(record))
        except Exception:
            pass


def configure_logging(log_enabled: bool, ui_logs: Optional[Deque[str]] = None) -> None:
    logger.setLevel(logging.INFO)
    logger.propagate = False
    for h in list(logger.handlers):
        logger.removeHandler(h)

    fmt = logging.Formatter("%(asctime)s [%(levelname)s] %(message)s", datefmt="%H:%M:%S")
    if log_enabled:
        fh = RotatingFileHandler(
            LOG_FILE_PATH,
            maxBytes=5 * 1024 * 1024,
            backupCount=2,
            encoding="utf-8",
        )
        fh.setFormatter(fmt)
        logger.addHandler(fh)

    if ui_logs is not None:
        dh = DequeLogHandler(ui_logs)
        dh.setLevel(logging.INFO)
        dh.setFormatter(fmt)
        logger.addHandler(dh)
    else:
        sh = logging.StreamHandler(sys.stderr)
        sh.setFormatter(fmt)
        logger.addHandler(sh)


def redact_ffmpeg_line(line: str) -> str:
    return _URL_REDACT_RE.sub("<url>", (line or "").strip())


def reconnect_delay_sec(attempt: int) -> float:
    delays = (2.0, 5.0, 10.0, 20.0, 30.0)
    idx = max(0, min(attempt, len(delays) - 1))
    return delays[idx]


@dataclass
class ChannelRuntimeState:
    channel_id: str
    name: str
    enabled: bool = True
    status: str = "대기 중"
    title: str = ""
    category: str = ""
    open_datetime: Optional[datetime] = None
    viewers: int = 0
    line_count: int = 0
    chat_count: int = 0
    donation_count: int = 0
    snapshot_count: int = 0
    last_subtitle: str = ""
    last_latency_ms: int = 0
    save_audio: bool = False
    snapshots_enabled: bool = False
    current_script_path: str = ""
    reconnect_attempts: int = 0


@dataclass
class BroadcastSession:
    session_id: str
    live_id: Optional[int]
    open_datetime: datetime
    context: ChannelContext
    writer: BroadcastScriptWriter
    segmenter: SileroStreamSegmenter
    audio_enabled: bool
    audio_format: str
    chat_channel_id: str = ""
    current_title: str = ""
    current_category: str = ""
    current_tags: List[str] = field(default_factory=list)
    latest_video_hls_url: Optional[str] = None
    snapshot_manager: Optional[SnapshotManager] = None
    chat_collector: Optional[ChzzkChatCollector] = None
    audio_part_paths: List[Path] = field(default_factory=list)
    part_counter: int = 0
    stop_bg_event: asyncio.Event = field(default_factory=asyncio.Event)
    meta_poller_task: Optional[asyncio.Task] = None
    chat_task: Optional[asyncio.Task] = None
    periodic_snapshot_task: Optional[asyncio.Task] = None
    bg_tasks: List[asyncio.Task] = field(default_factory=list)


class ChannelWorker:
    def __init__(
        self,
        channel_cfg: Dict[str, Any],
        runner: "AppRunner",
        startup_delay: float = 0.0,
    ) -> None:
        self.channel_cfg = dict(channel_cfg)
        self.channel_id: str = self.channel_cfg["id"]
        self.runner = runner
        self.startup_delay = startup_delay
        self.stop_event = asyncio.Event()
        self.state = ChannelRuntimeState(
            channel_id=self.channel_id,
            name=self.channel_cfg.get("name", self.channel_id),
            enabled=bool(self.channel_cfg.get("enabled", True)),
            save_audio=effective_save_audio(runner.config, self.channel_cfg),
            snapshots_enabled=effective_snapshots_enabled(runner.config, self.channel_cfg),
        )
        self.current_session: Optional[BroadcastSession] = None
        self._active_proc: Optional[asyncio.subprocess.Process] = None
        self.task: Optional[asyncio.Task] = None

    def update_config(self, channel_cfg: Dict[str, Any]) -> None:
        self.channel_cfg = dict(channel_cfg)
        self.state.name = self.channel_cfg.get("name", self.channel_id)
        self.state.enabled = bool(self.channel_cfg.get("enabled", True))
        self.state.save_audio = effective_save_audio(self.runner.config, self.channel_cfg)
        self.state.snapshots_enabled = effective_snapshots_enabled(
            self.runner.config, self.channel_cfg
        )
        if self.current_session is not None:
            w_cfg = self.runner.config["whisper"]
            lang = self.channel_cfg.get("language") or w_cfg["language"]
            self.current_session.context.update_metadata(
                custom_prompt=self.channel_cfg.get("custom_prompt", ""),
                global_prompt=w_cfg.get("global_prompt", ""),
                language=lang,
            )
            self.current_session.writer.update_output_formats(
                self.runner.config["output_formats"]
            )
            self.current_session.segmenter.update_config(
                VadConfig.from_dict(self.runner.config["vad"])
            )
            if self.current_session.snapshot_manager is not None:
                snap_cfg = self.runner.config.get("snapshots", {})
                self.current_session.snapshot_manager.enabled = self.state.snapshots_enabled
                self.current_session.snapshot_manager.cooldown_sec = float(
                    snap_cfg.get("cooldown_sec", 30)
                )
                self.current_session.snapshot_manager.max_per_broadcast = int(
                    snap_cfg.get("max_per_broadcast", 200)
                )

    def start(self) -> None:
        if self.task is None or self.task.done():
            self.stop_event.clear()
            self.task = asyncio.create_task(self._run(), name=f"ch-{self.channel_id[:8]}")

    def request_stop(self) -> None:
        self.stop_event.set()
        proc = self._active_proc
        if proc is not None and proc.returncode is None:
            with contextlib.suppress(ProcessLookupError, OSError):
                proc.terminate()

    async def _sleep_interruptible(self, seconds: float) -> bool:
        try:
            await asyncio.wait_for(self.stop_event.wait(), timeout=max(0.1, seconds))
            return True
        except asyncio.TimeoutError:
            return False

    async def _run(self) -> None:
        if self.startup_delay > 0:
            if await self._sleep_interruptible(self.startup_delay):
                return

        while not self.stop_event.is_set():
            cfg = self.runner.config
            if not self.state.enabled:
                self.state.status = "비활성"
                await self._sleep_interruptible(2.0)
                continue

            cookies = cfg.get("cookies", {})
            detail = await fetch_live_detail(self.runner.http_session, self.channel_id, cookies)

            if detail.streamer_name:
                self.state.name = detail.streamer_name

            if detail.status == "OPEN" and detail.playback_json is not None:
                await self._handle_live_broadcast(detail)
                continue

            if self.current_session is not None:
                await self._finalize_current_session()

            if detail.status == "MEMBER_ONLY_AUTH_REQUIRED":
                self.state.status = "멤버십 인증 필요"
            elif detail.status == "MEMBER_ONLY_ACCESS_REQUIRED":
                self.state.status = "멤버십 권한 없음"
            elif detail.status == "ADULT_AUTH_REQUIRED":
                self.state.status = "성인 인증 필요"
            elif detail.status == "BLOCK":
                self.state.status = "차단됨"
            elif detail.status == "ERROR":
                self.state.status = "API 오류"
                logger.warning("[%s] live-detail 조회 실패: %s", self.state.name, detail.error)
            else:
                self.state.status = "대기 중"
                self.state.title = ""
                self.state.category = ""
                self.state.viewers = 0
                self.state.open_datetime = None
                self.state.reconnect_attempts = 0

            poll_sec = float(cfg.get("poll_interval_sec", 30))
            if await self._sleep_interruptible(poll_sec):
                break

        if self.current_session is not None:
            await self._finalize_current_session()

    def _schedule_snapshot(
        self,
        session: BroadcastSession,
        reason: str,
        note: str,
        delay_sec: float = 0.0,
        force: bool = False,
    ) -> None:
        mgr = session.snapshot_manager
        if mgr is None or not mgr.enabled:
            return

        async def _runner() -> None:
            if delay_sec > 0:
                try:
                    await asyncio.wait_for(session.stop_bg_event.wait(), timeout=delay_sec)
                    return
                except asyncio.TimeoutError:
                    pass
            headers = build_chzzk_headers(
                cookies=self.runner.config.get("cookies", {}),
                channel_id=self.channel_id,
            )
            saved = await mgr.trigger(
                reason=reason,
                note=note,
                video_hls_url=session.latest_video_hls_url,
                headers=headers,
                wall_dt=datetime.now(),
                force=force,
            )
            if saved is not None:
                self.state.snapshot_count = mgr.captured_count
                logger.debug("[%s] 스냅샷 저장: %s", self.state.name, saved.name)

        t = asyncio.create_task(_runner())
        session.bg_tasks = [x for x in session.bg_tasks if not x.done()]
        session.bg_tasks.append(t)

    def _start_chat_collector(self, session: BroadcastSession) -> None:
        chat_cfg = self.runner.config.get("chat", {})
        if not chat_cfg.get("enabled", True) or not session.chat_channel_id:
            return
        if session.chat_task is not None and not session.chat_task.done():
            return

        def _on_chat_count(total_chats: int, total_donations: int) -> None:
            self.state.chat_count = total_chats
            self.state.donation_count = total_donations

        def _on_spike(spike: ChatSpikeEvent) -> None:
            logger.info(
                "[%s] 채팅 화력 급증 %.1fx (%d채팅/분)",
                self.state.name,
                spike.ratio,
                spike.cpm,
            )
            snap_cfg = self.runner.config.get("snapshots", {})
            if snap_cfg.get("on_chat_spike", True):
                self._schedule_snapshot(
                    session,
                    reason="chat_spike",
                    note=f"화력 급증 {spike.ratio:.1f}x ({spike.cpm}CPM)",
                )

        collector = ChzzkChatCollector(
            http_session=self.runner.http_session,
            chat_channel_id=session.chat_channel_id,
            writer=session.writer,
            cookies=self.runner.config.get("cookies", {}),
            chat_config=chat_cfg,
            on_chat_count=_on_chat_count,
            on_spike=_on_spike,
        )
        session.chat_collector = collector
        session.chat_task = asyncio.create_task(
            collector.run(), name=f"chat-{self.channel_id[:8]}"
        )

    async def _meta_poll_loop(self, session: BroadcastSession) -> None:
        while not session.stop_bg_event.is_set() and not self.stop_event.is_set():
            interval = float(self.runner.config.get("meta_poll_interval_sec", 60))
            try:
                await asyncio.wait_for(session.stop_bg_event.wait(), timeout=max(15.0, interval))
                return
            except asyncio.TimeoutError:
                pass

            if self.stop_event.is_set() or session.stop_bg_event.is_set():
                return

            cookies = self.runner.config.get("cookies", {})
            detail = await fetch_live_detail(self.runner.http_session, self.channel_id, cookies)
            if detail.status != "OPEN":
                continue

            now_dt = datetime.now()
            if detail.concurrent_user_count > 0:
                self.state.viewers = detail.concurrent_user_count
                await asyncio.to_thread(
                    session.writer.append_event,
                    "viewer_sample",
                    now_dt,
                    {"viewers": detail.concurrent_user_count},
                )

            new_title = detail.title or session.current_title
            new_cat = detail.category or session.current_category
            new_tags = detail.tags if detail.tags else session.current_tags

            if (
                new_title != session.current_title
                or new_cat != session.current_category
                or new_tags != session.current_tags
            ):
                prev_cat = session.current_category
                prev_title = session.current_title
                session.current_title = new_title
                session.current_category = new_cat
                session.current_tags = list(new_tags)
                self.state.title = new_title
                self.state.category = new_cat

                # Live-update Whisper prompt context immediately
                session.context.update_metadata(
                    broadcast_title=new_title,
                    category=new_cat,
                    tags=new_tags,
                )
                await asyncio.to_thread(
                    session.writer.append_event,
                    "meta_change",
                    now_dt,
                    {
                        "streamer": detail.streamer_name or self.state.name,
                        "prev_category": prev_cat,
                        "category": new_cat,
                        "prev_title": prev_title,
                        "title": new_title,
                        "tags": new_tags,
                        "viewers": detail.concurrent_user_count,
                    },
                )
                logger.info(
                    "[%s] 메타 변경 감지 | 카테고리: %s -> %s | 방제: %s",
                    self.state.name,
                    prev_cat or "-",
                    new_cat or "-",
                    new_title,
                )
                if self.runner.config.get("snapshots", {}).get("on_meta_change", True):
                    self._schedule_snapshot(
                        session,
                        reason="meta_change",
                        note=f"{prev_cat}->{new_cat} | {new_title}",
                        delay_sec=15.0,
                    )

            # Start chat collector if chatChannelId appeared later
            if detail.chat_channel_id and detail.chat_channel_id != session.chat_channel_id:
                session.chat_channel_id = detail.chat_channel_id
                if session.chat_collector is not None:
                    session.chat_collector.stop()
                self._start_chat_collector(session)

    async def _periodic_snapshot_loop(self, session: BroadcastSession) -> None:
        while not session.stop_bg_event.is_set() and not self.stop_event.is_set():
            snap_cfg = self.runner.config.get("snapshots", {})
            mins = int(snap_cfg.get("interval_minutes", 10))
            if mins <= 0:
                try:
                    await asyncio.wait_for(session.stop_bg_event.wait(), timeout=30.0)
                    return
                except asyncio.TimeoutError:
                    continue
            try:
                await asyncio.wait_for(
                    session.stop_bg_event.wait(), timeout=float(mins * 60)
                )
                return
            except asyncio.TimeoutError:
                pass
            if session.snapshot_manager and session.snapshot_manager.enabled:
                self._schedule_snapshot(
                    session,
                    reason="periodic",
                    note=f"정기 캡처 ({mins}분 간격)",
                )

    def _ensure_session(self, detail: LiveDetailResult) -> BroadcastSession:
        cfg = self.runner.config
        w_cfg = cfg["whisper"]
        snap_cfg = cfg.get("snapshots", {})
        open_dt = parse_open_datetime(detail.open_date)
        lang = self.channel_cfg.get("language") or w_cfg["language"]
        streamer = detail.streamer_name or self.state.name or self.channel_id
        title = detail.title or "제목없음"

        if self.current_session is not None and (
            detail.live_id is None or self.current_session.live_id == detail.live_id
        ):
            self.current_session.context.update_metadata(
                streamer_name=streamer,
                broadcast_title=title,
                category=detail.category,
                tags=detail.tags,
                custom_prompt=self.channel_cfg.get("custom_prompt", ""),
                global_prompt=w_cfg.get("global_prompt", ""),
                language=lang,
            )
            if detail.chat_channel_id and not self.current_session.chat_channel_id:
                self.current_session.chat_channel_id = detail.chat_channel_id
                self._start_chat_collector(self.current_session)
            return self.current_session

        out_root = resolve_output_dir(cfg.get("output_dir", "scripts"), PROJECT_ROOT)
        writer = BroadcastScriptWriter(
            output_root=out_root,
            streamer_name=streamer,
            broadcast_title=title,
            open_datetime=open_dt,
            output_formats=cfg.get("output_formats", ["txt", "srt"]),
        )
        ctx = ChannelContext(
            channel_id=self.channel_id,
            streamer_name=streamer,
            broadcast_title=title,
            category=detail.category,
            tags=detail.tags,
            custom_prompt=self.channel_cfg.get("custom_prompt", ""),
            global_prompt=w_cfg.get("global_prompt", ""),
            language=lang,
        )
        segmenter = SileroStreamSegmenter(
            config=VadConfig.from_dict(cfg.get("vad")),
            vad_session=self.runner.shared_vad_session,
        )
        audio_on = effective_save_audio(cfg, self.channel_cfg)
        audio_fmt = cfg.get("audio_format", "m4a")
        snap_on = effective_snapshots_enabled(cfg, self.channel_cfg)
        snapshot_mgr = SnapshotManager(
            ffmpeg_path=self.runner.ffmpeg_path,
            writer=writer,
            enabled=snap_on,
            cooldown_sec=float(snap_cfg.get("cooldown_sec", 30)),
            max_per_broadcast=int(snap_cfg.get("max_per_broadcast", 200)),
        )
        session_id = f"{self.channel_id}:{detail.live_id or int(time.time())}"
        session = BroadcastSession(
            session_id=session_id,
            live_id=detail.live_id,
            open_datetime=writer.open_datetime,
            context=ctx,
            writer=writer,
            segmenter=segmenter,
            audio_enabled=audio_on,
            audio_format=audio_fmt,
            chat_channel_id=detail.chat_channel_id,
            current_title=title,
            current_category=detail.category,
            current_tags=list(detail.tags),
            snapshot_manager=snapshot_mgr,
        )
        self.current_session = session
        self.state.line_count = writer.line_count
        self.state.chat_count = 0
        self.state.donation_count = 0
        self.state.snapshot_count = 0
        self.state.viewers = detail.concurrent_user_count
        self.state.current_script_path = str(writer.primary_path)
        self.state.open_datetime = writer.open_datetime

        # Record broadcast start metadata immediately
        writer.append_event(
            "meta_start",
            datetime.now(),
            {
                "streamer": streamer,
                "live_id": detail.live_id,
                "title": title,
                "category": detail.category,
                "tags": list(detail.tags),
                "open_iso": open_dt.isoformat(timespec="seconds"),
                "viewers": detail.concurrent_user_count,
            },
        )

        # Launch background Tier 1, 2, 3 tasks
        session.meta_poller_task = asyncio.create_task(
            self._meta_poll_loop(session), name=f"meta-{self.channel_id[:8]}"
        )
        self._start_chat_collector(session)
        session.periodic_snapshot_task = asyncio.create_task(
            self._periodic_snapshot_loop(session), name=f"snap-{self.channel_id[:8]}"
        )

        action_label = "이어쓰기" if writer.resumed else "새 방송 폴더"
        logger.info(
            "[%s] 방송 감지 (%s): %s -> %s",
            streamer,
            action_label,
            title,
            writer.broadcast_dir.name,
        )
        return session

    async def _flush_audio_markers(self, session: BroadcastSession) -> None:
        markers: List[AudioMarker] = session.segmenter.drain_audio_markers()
        for m in markers:
            await asyncio.to_thread(
                session.writer.append_event,
                "audio_state",
                m.start_wall_dt,
                {
                    "kind": m.kind,
                    "duration_s": m.duration_sec,
                    "avg_rms": m.avg_rms,
                    "start_hms": format_hms(
                        max(0.0, (m.start_wall_dt - session.open_datetime).total_seconds())
                    ),
                    "end_hms": format_hms(
                        max(0.0, (m.end_wall_dt - session.open_datetime).total_seconds())
                    ),
                },
            )

    async def _handle_live_broadcast(self, detail: LiveDetailResult) -> None:
        is_new_session = (
            self.current_session is None
            or (detail.live_id is not None and self.current_session.live_id != detail.live_id)
        )
        session = self._ensure_session(detail)
        self.state.title = detail.title
        self.state.category = detail.category
        self.state.status = "방송 감지됨"

        cfg = self.runner.config
        headers = build_chzzk_headers(cookies=cfg.get("cookies", {}), channel_id=self.channel_id)
        resolved = await resolve_hls_streams(
            self.runner.http_session,
            detail.playback_json,
            headers=headers,
        )
        if resolved is None:
            self.state.status = "스트림 주소 오류"
            self.state.reconnect_attempts += 1
            await self._sleep_interruptible(reconnect_delay_sec(self.state.reconnect_attempts))
            return

        session.latest_video_hls_url = resolved.video_url or resolved.audio_url
        if is_new_session:
            self._schedule_snapshot(
                session,
                reason="start",
                note=f"방송 시작 | {detail.category} | {detail.title}",
                delay_sec=15.0,
                force=True,
            )

        audio_part_path: Optional[Path] = None
        if session.audio_enabled:
            session.part_counter += 1
            ext = audio_extension(session.audio_format)
            audio_part_path = session.writer.base_path.with_name(
                f"{session.writer.base_path.name}.part{session.part_counter:03d}{ext}"
            )
            session.audio_part_paths.append(audio_part_path)

        cmd = build_ffmpeg_command(
            ffmpeg_path=self.runner.ffmpeg_path,
            hls_url=resolved.audio_url,
            headers=headers,
            audio_output_path=audio_part_path,
            audio_format=session.audio_format,
        )

        self.state.status = "자막 생성 중"
        started_at = time.monotonic()

        try:
            proc = await asyncio.create_subprocess_exec(
                *cmd,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
            )
        except Exception as err:
            self.state.status = "FFmpeg 오류"
            logger.error("[%s] FFmpeg 실행 실패: %s", self.state.name, err)
            self.state.reconnect_attempts += 1
            await self._sleep_interruptible(reconnect_delay_sec(self.state.reconnect_attempts))
            return

        self._active_proc = proc

        async def _drain_stderr() -> None:
            assert proc.stderr is not None
            while True:
                line = await proc.stderr.readline()
                if not line:
                    break
                text = redact_ffmpeg_line(line.decode("utf-8", errors="ignore"))
                if text:
                    logger.debug("[%s FFmpeg] %s", self.state.name, text)

        stderr_task = asyncio.create_task(_drain_stderr())

        try:
            assert proc.stdout is not None
            while not self.stop_event.is_set():
                chunk = await proc.stdout.read(PCM_READ_BYTES)
                if not chunk:
                    break
                now_dt = datetime.now()
                segments = await asyncio.to_thread(
                    session.segmenter.process_pcm_int16, chunk, now_dt
                )
                await self._flush_audio_markers(session)
                for seg in segments:
                    w_cfg = self.runner.config["whisper"]
                    await self.runner.coordinator.enqueue(
                        InferenceJob(
                            channel_id=self.channel_id,
                            session_id=session.session_id,
                            segment=seg,
                            context=session.context,
                            writer=session.writer,
                            beam_size=int(w_cfg.get("beam_size", 5)),
                            best_of=int(w_cfg.get("best_of", 5)),
                            on_result=self._on_transcription_result,
                        )
                    )
        finally:
            if proc.returncode is None:
                with contextlib.suppress(ProcessLookupError, OSError):
                    proc.terminate()
                try:
                    await asyncio.wait_for(proc.wait(), timeout=5.0)
                except asyncio.TimeoutError:
                    with contextlib.suppress(ProcessLookupError, OSError):
                        proc.kill()
                    await proc.wait()
            stderr_task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await stderr_task
            self._active_proc = None

        if self.stop_event.is_set():
            return

        tail = session.segmenter.flush(datetime.now())
        await self._flush_audio_markers(session)
        if tail is not None:
            w_cfg = self.runner.config["whisper"]
            await self.runner.coordinator.enqueue(
                InferenceJob(
                    channel_id=self.channel_id,
                    session_id=session.session_id,
                    segment=tail,
                    context=session.context,
                    writer=session.writer,
                    beam_size=int(w_cfg.get("beam_size", 5)),
                    best_of=int(w_cfg.get("best_of", 5)),
                    on_result=self._on_transcription_result,
                )
            )

        ran_sec = time.monotonic() - started_at
        if ran_sec >= 60.0:
            self.state.reconnect_attempts = 0
        else:
            self.state.reconnect_attempts += 1

        delay = reconnect_delay_sec(self.state.reconnect_attempts)
        self.state.status = "재연결 확인 중"
        logger.info(
            "[%s] 스트림 연결 종료 (%.0fs 실행) — %.0f초 후 방송 상태 재확인",
            self.state.name,
            ran_sec,
            delay,
        )
        await self._sleep_interruptible(delay)

    def _on_transcription_result(self, result: TranscriptionResult, stats: Dict[str, Any]) -> None:
        self.state.line_count = int(stats.get("line_count", self.state.line_count))
        self.state.last_subtitle = result.text
        self.state.last_latency_ms = result.latency_ms

    async def _finalize_current_session(self) -> None:
        session = self.current_session
        if session is None:
            return
        self.current_session = None
        session.stop_bg_event.set()
        if session.chat_collector is not None:
            session.chat_collector.stop()

        bg = [
            t
            for t in (
                session.meta_poller_task,
                session.chat_task,
                session.periodic_snapshot_task,
                *session.bg_tasks,
            )
            if t is not None and not t.done()
        ]
        for t in bg:
            t.cancel()
        if bg:
            await asyncio.gather(*bg, return_exceptions=True)

        tail = session.segmenter.flush(datetime.now())
        await self._flush_audio_markers(session)
        if tail is not None:
            w_cfg = self.runner.config["whisper"]
            await self.runner.coordinator.enqueue(
                InferenceJob(
                    channel_id=self.channel_id,
                    session_id=session.session_id,
                    segment=tail,
                    context=session.context,
                    writer=session.writer,
                    beam_size=int(w_cfg.get("beam_size", 5)),
                    best_of=int(w_cfg.get("best_of", 5)),
                    on_result=self._on_transcription_result,
                )
            )

        pending = self.runner.coordinator.pending_for_session(session.session_id)
        if pending > 0:
            self.state.status = f"잔여 자막 처리 중 ({pending})"
            await self.runner.coordinator.wait_for_session(session.session_id)

        if session.audio_enabled and session.audio_part_paths:
            ext = audio_extension(session.audio_format)
            final_audio = session.writer.base_path.with_suffix(ext)
            merged = await asyncio.to_thread(
                finalize_audio_parts,
                self.runner.ffmpeg_path,
                session.audio_part_paths,
                final_audio,
            )
            if merged is not None:
                logger.info("[%s] 오디오 저장 완료: %s", self.state.name, merged.name)

        # Build LLM-ready digest.md and prompt_timeline.md
        chat_cfg = self.runner.config.get("chat", {})
        try:
            digest_path, _ = await asyncio.to_thread(
                build_broadcast_digest,
                session.writer.broadcast_dir,
                self.state.name,
                session.current_title,
                int(chat_cfg.get("max_digest_chats_per_min", 3)),
                float(chat_cfg.get("spike_multiplier", 2.8)),
                int(chat_cfg.get("spike_min_msgs_30s", 25)),
            )
            logger.info(
                "[%s] LLM 다이제스트 생성 완료: %s",
                self.state.name,
                digest_path.name,
            )
        except Exception as err:
            logger.error("[%s] 다이제스트 생성 실패: %s", self.state.name, err)

        logger.info(
            "[%s] 방송 스크립트 완료 (자막 %d줄 / 채팅 %d건 / 스냅샷 %d장): %s",
            self.state.name,
            session.writer.line_count,
            self.state.chat_count,
            self.state.snapshot_count,
            session.writer.broadcast_dir.name,
        )
        self.state.status = "대기 중"
        self.state.open_datetime = None
        self.state.viewers = 0
        self.state.reconnect_attempts = 0


def _status_style(status: str) -> str:
    if "자막 생성" in status:
        return "bold green"
    if "잔여 자막" in status:
        return "bold cyan"
    if "감지" in status or "재연결" in status:
        return "yellow"
    if "인증" in status or "권한" in status or "오류" in status or "차단" in status:
        return "bold red"
    if "비활성" in status:
        return "dim"
    return "white"


class AppRunner:
    def __init__(
        self,
        config_store: ConfigStore,
        ffmpeg_path: Path,
        model_override: Optional[str] = None,
        device_override: Optional[str] = None,
        compute_override: Optional[str] = None,
    ) -> None:
        self.config_store = config_store
        self.config = config_store.load()
        self._last_mtime = config_store.mtime_ns()
        self.ffmpeg_path = ffmpeg_path
        self.model_override = model_override
        self.device_override = device_override
        self.compute_override = compute_override
        self.ui_logs: Deque[str] = collections.deque(maxlen=UI_LOG_MAX)
        self.workers: Dict[str, ChannelWorker] = {}
        self.http_session: Optional[aiohttp.ClientSession] = None
        self.shared_vad_session = None
        self.engine: Optional[WhisperEngine] = None
        self.coordinator: Optional[InferenceCoordinator] = None
        self.stop_event = asyncio.Event()
        self._interrupt_count = 0

    def _sync_workers(self) -> None:
        channels = self.config.get("channels", [])
        desired: Dict[str, Dict[str, Any]] = {ch["id"]: ch for ch in channels}

        for ch_id in list(self.workers.keys()):
            if ch_id not in desired:
                worker = self.workers.pop(ch_id)
                worker.request_stop()

        for idx, (ch_id, ch_cfg) in enumerate(desired.items()):
            if ch_id in self.workers:
                self.workers[ch_id].update_config(ch_cfg)
            else:
                worker = ChannelWorker(
                    channel_cfg=ch_cfg,
                    runner=self,
                    startup_delay=min(idx * 0.5, 5.0),
                )
                self.workers[ch_id] = worker
                worker.start()

    def _build_dashboard(self) -> Group:
        w_cfg = self.config.get("whisper", {})
        c_cfg = self.config.get("chat", {})
        s_cfg = self.config.get("snapshots", {})
        active_cnt = sum(1 for w in self.workers.values() if "자막 생성" in w.state.status)
        total_lines = sum(w.state.line_count for w in self.workers.values())
        qsize = self.coordinator.qsize if self.coordinator else 0
        dev_str = (
            f"{self.engine.device.upper()} / {self.engine.compute_type}"
            if self.engine
            else "로딩 중"
        )
        out_dir = resolve_output_dir(self.config.get("output_dir", "scripts"), PROJECT_ROOT)
        chat_flag = "ON" if c_cfg.get("enabled", True) else "OFF"
        snap_flag = "ON" if s_cfg.get("enabled", False) else "OFF"

        header = Text()
        header.append("CHZZK Script Maker v0.2.0  ", style="bold cyan")
        header.append(f"모델: {self.engine.model_id if self.engine else w_cfg.get('model')}  ")
        header.append(f"장치: {dev_str}  ", style="bold green")
        header.append(f"beam={w_cfg.get('beam_size', 5)}\n")
        header.append(
            f"감지 채널: {len(self.workers)}개 | 방송 중: {active_cnt}개 | "
            f"대기 큐: {qsize} | 누적 자막: {total_lines}줄 | 채팅: {chat_flag} | 스냅샷: {snap_flag}\n"
        )
        header.append(f"저장 위치: {out_dir}   ", style="dim")
        header.append("(종료: Ctrl+C — 잔여 자막 처리 및 digest.md 생성 후 종료)", style="dim yellow")

        table = Table(expand=True, show_header=True, header_style="bold magenta")
        table.add_column("채널명", width=14, no_wrap=True)
        table.add_column("상태", width=15, no_wrap=True)
        table.add_column("카테고리", width=12, no_wrap=True, overflow="ellipsis")
        table.add_column("시청자", width=7, justify="right")
        table.add_column("업타임", width=9, no_wrap=True)
        table.add_column("자막/채팅", width=11, justify="right")
        table.add_column("최근 자막", ratio=1, no_wrap=True, overflow="ellipsis")

        if not self.workers:
            table.add_row(
                "-",
                "[yellow]등록 채널 없음[/yellow]",
                "-",
                "-",
                "-",
                "0/0",
                "settings.bat에서 채널을 추가해 주세요.",
            )
        else:
            now = datetime.now()
            for worker in self.workers.values():
                st = worker.state
                style = _status_style(st.status)
                uptime = (
                    format_hms((now - st.open_datetime).total_seconds())
                    if st.open_datetime
                    else "-"
                )
                viewers_s = f"{st.viewers:,}" if st.viewers > 0 else "-"
                table.add_row(
                    st.name,
                    f"[{style}]{st.status}[/{style}]",
                    st.category or "-",
                    viewers_s,
                    uptime,
                    f"{st.line_count}/{st.chat_count}",
                    st.last_subtitle or "-",
                )

        log_text = "\n".join(self.ui_logs) if self.ui_logs else "(로그 대기 중)"
        return Group(
            Panel(header, border_style="cyan"),
            table,
            Panel(log_text, title="최근 로그", border_style="dim"),
        )

    async def _config_reload_loop(self) -> None:
        while not self.stop_event.is_set():
            try:
                await asyncio.wait_for(self.stop_event.wait(), timeout=2.0)
                return
            except asyncio.TimeoutError:
                pass
            cur_mtime = self.config_store.mtime_ns()
            if cur_mtime is not None and cur_mtime != self._last_mtime:
                self._last_mtime = cur_mtime
                self.config = self.config_store.load()
                self._sync_workers()
                logger.info("config.json 변경 감지 — 채널/설정 자동 반영됨")

    def request_shutdown(self) -> None:
        self._interrupt_count += 1
        if self._interrupt_count >= 2:
            logger.warning("강제 종료 요청 수신")
            raise KeyboardInterrupt
        logger.info("종료 요청 수신 — 잔여 자막 처리 및 digest.md 생성을 진행합니다...")
        self.stop_event.set()
        for w in self.workers.values():
            w.request_stop()

    async def run(self) -> int:
        from faster_whisper.vad import get_vad_model

        configure_logging(bool(self.config.get("log_enabled", True)), self.ui_logs)
        w_cfg = self.config["whisper"]
        model_id = self.model_override or w_cfg["model"]
        device = self.device_override or w_cfg["device"]
        compute_type = self.compute_override or w_cfg["compute_type"]

        console = Console()
        console.print("[cyan]Silero VAD ONNX 세션 및 Whisper 모델을 준비 중입니다...[/cyan]")
        console.print(f"[dim]모델: {model_id} (최초 실행 시 다운로드가 진행됩니다)[/dim]")

        self.shared_vad_session = get_vad_model().session
        self.engine = WhisperEngine(
            model_id=model_id,
            device=device,
            compute_type=compute_type,
        )
        self.coordinator = InferenceCoordinator(self.engine, maxsize=300)
        self.coordinator.start()

        timeout = aiohttp.ClientTimeout(total=15)
        self.http_session = aiohttp.ClientSession(timeout=timeout)

        loop = asyncio.get_running_loop()
        for sig_name in ("SIGINT", "SIGTERM"):
            sig = getattr(signal, sig_name, None)
            if sig is not None:
                with contextlib.suppress(NotImplementedError):
                    loop.add_signal_handler(sig, self.request_shutdown)

        self._sync_workers()
        reload_task = asyncio.create_task(self._config_reload_loop(), name="config-reload")

        try:
            with Live(
                self._build_dashboard(),
                console=console,
                refresh_per_second=1,
                screen=False,
            ) as live:
                while not self.stop_event.is_set():
                    live.update(self._build_dashboard())
                    try:
                        await asyncio.wait_for(self.stop_event.wait(), timeout=1.0)
                    except asyncio.TimeoutError:
                        pass
                live.update(self._build_dashboard())
        except KeyboardInterrupt:
            self.request_shutdown()
        finally:
            reload_task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await reload_task
            worker_tasks = [w.task for w in self.workers.values() if w.task is not None]
            if worker_tasks:
                await asyncio.gather(*worker_tasks, return_exceptions=True)
            if self.coordinator is not None:
                drain = self._interrupt_count < 2
                await self.coordinator.shutdown(drain=drain)
            if self.http_session is not None:
                await self.http_session.close()
        return 0


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="CHZZK Script Maker — 방송 자동 감지 AI 자막/타임라인 스크립트 생성기"
    )
    parser.add_argument(
        "--config",
        type=str,
        default=str(DEFAULT_CONFIG_PATH),
        help="설정 파일 경로 (기본값: ./config.json)",
    )
    parser.add_argument("--model", type=str, default=None, help="Whisper 모델 ID 덮어쓰기")
    parser.add_argument(
        "--device",
        type=str,
        choices=["auto", "cuda", "cpu"],
        default=None,
        help="추론 디바이스 덮어쓰기",
    )
    parser.add_argument(
        "--compute-type",
        type=str,
        default=None,
        help="CTranslate2 연산 정밀도 덮어쓰기 (예: int8_float16, int8)",
    )
    parser.add_argument(
        "--rebuild-digest",
        type=str,
        default=None,
        help="지정한 방송 폴더의 digest.md 및 prompt_timeline.md를 다시 생성하고 종료",
    )
    parser.add_argument(
        "--check-only",
        action="store_true",
        help="모델 다운로드 없이 환경/설정/FFmpeg 상태만 확인하고 종료",
    )
    return parser.parse_args(argv)


def main(argv: Optional[List[str]] = None) -> int:
    args = parse_args(argv)
    store = ConfigStore(Path(args.config))
    cfg = store.load()

    if args.rebuild_digest:
        target_dir = Path(args.rebuild_digest)
        if not target_dir.is_dir():
            print(f"[오류] 방송 폴더를 찾을 수 없습니다: {target_dir}")
            return 1
        chat_cfg = cfg.get("chat", {})
        digest_path, prompt_path = build_broadcast_digest(
            target_dir,
            max_digest_chats_per_min=int(chat_cfg.get("max_digest_chats_per_min", 3)),
            spike_multiplier=float(chat_cfg.get("spike_multiplier", 2.8)),
            spike_min_msgs_30s=int(chat_cfg.get("spike_min_msgs_30s", 25)),
        )
        print(f"다이제스트 재생성 완료: {digest_path}")
        print(f"프롬프트 템플릿 생성 완료: {prompt_path}")
        return 0

    ffmpeg_path = find_ffmpeg_executable(PROJECT_ROOT)

    if args.check_only:
        out_dir = resolve_output_dir(cfg.get("output_dir", "scripts"), PROJECT_ROOT)
        print("CHZZK Script Maker v0.2.0 환경 확인")
        print(f"- Config: {store.path} (channels={len(cfg.get('channels', []))})")
        print(f"- Output dir: {out_dir}")
        print(f"- Output formats: {cfg.get('output_formats')}")
        print(f"- Save audio: {cfg.get('save_audio')} ({cfg.get('audio_format')})")
        print(
            f"- Chat collector: {cfg.get('chat', {}).get('enabled')} "
            f"(raw={cfg.get('chat', {}).get('save_raw_chat')})"
        )
        print(
            f"- Snapshots: {cfg.get('snapshots', {}).get('enabled')} "
            f"(interval={cfg.get('snapshots', {}).get('interval_minutes')}m)"
        )
        print(f"- Whisper model: {args.model or cfg['whisper']['model']}")
        print(f"- FFmpeg: {ffmpeg_path if ffmpeg_path else 'NOT FOUND'}")
        return 0

    if ffmpeg_path is None:
        print("[오류] FFmpeg를 찾을 수 없습니다.")
        print("install.bat을 실행하거나 FFmpeg를 PATH에 추가해 주세요.")
        return 1

    runner = AppRunner(
        config_store=store,
        ffmpeg_path=ffmpeg_path,
        model_override=args.model,
        device_override=args.device,
        compute_override=args.compute_type,
    )
    try:
        return asyncio.run(runner.run())
    except KeyboardInterrupt:
        return 0


if __name__ == "__main__":
    raise SystemExit(main())
