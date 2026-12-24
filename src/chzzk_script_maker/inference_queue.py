"""Global multi-channel inference queue with sequential Whisper execution (no drops)."""

from __future__ import annotations

import asyncio
import logging
from dataclasses import dataclass
from typing import Any, Callable, Dict, Optional

from chzzk_script_maker.script_writer import BroadcastScriptWriter
from chzzk_script_maker.transcriber import ChannelContext, TranscriptionResult, WhisperEngine
from chzzk_script_maker.vad_segmenter import SpeechSegment

logger = logging.getLogger("chzzk-script-maker")


@dataclass
class InferenceJob:
    channel_id: str
    session_id: str
    segment: SpeechSegment
    context: ChannelContext
    writer: BroadcastScriptWriter
    beam_size: int = 5
    best_of: int = 5
    on_result: Optional[Callable[[TranscriptionResult, Dict[str, Any]], None]] = None


class InferenceCoordinator:
    """Queues speech segments from any number of live channels and processes them sequentially."""

    def __init__(self, engine: WhisperEngine, maxsize: int = 300) -> None:
        self.engine = engine
        self.queue: asyncio.Queue[Optional[InferenceJob]] = asyncio.Queue(maxsize=maxsize)
        self._worker_task: Optional[asyncio.Task] = None
        self._session_pending: Dict[str, int] = {}
        self._session_idle_events: Dict[str, asyncio.Event] = {}
        self._closed = False
        self.processed_count = 0

    def start(self) -> None:
        if self._worker_task is None or self._worker_task.done():
            self._closed = False
            self._worker_task = asyncio.create_task(self._worker_loop(), name="whisper-worker")

    @property
    def qsize(self) -> int:
        return self.queue.qsize()

    def pending_for_session(self, session_id: str) -> int:
        return self._session_pending.get(session_id, 0)

    def _increment_session(self, session_id: str) -> None:
        self._session_pending[session_id] = self._session_pending.get(session_id, 0) + 1
        evt = self._session_idle_events.get(session_id)
        if evt is None:
            evt = asyncio.Event()
            self._session_idle_events[session_id] = evt
        evt.clear()

    def _decrement_session(self, session_id: str) -> None:
        rem = self._session_pending.get(session_id, 0) - 1
        if rem <= 0:
            self._session_pending.pop(session_id, None)
            evt = self._session_idle_events.get(session_id)
            if evt is not None:
                evt.set()
        else:
            self._session_pending[session_id] = rem

    async def enqueue(self, job: InferenceJob) -> None:
        if self._closed:
            return
        self._increment_session(job.session_id)
        try:
            await self.queue.put(job)
        except Exception:
            self._decrement_session(job.session_id)
            raise

    async def wait_for_session(self, session_id: str, timeout: Optional[float] = None) -> None:
        if self._session_pending.get(session_id, 0) <= 0:
            self._session_idle_events.pop(session_id, None)
            return
        evt = self._session_idle_events.setdefault(session_id, asyncio.Event())
        if timeout is None:
            await evt.wait()
        else:
            await asyncio.wait_for(evt.wait(), timeout=timeout)
        if self._session_pending.get(session_id, 0) <= 0:
            self._session_idle_events.pop(session_id, None)

    async def _worker_loop(self) -> None:
        while True:
            job = await self.queue.get()
            if job is None:
                self.queue.task_done()
                break
            try:
                result = await asyncio.to_thread(
                    self.engine.transcribe_sync,
                    job.segment.audio,
                    job.context,
                    job.beam_size,
                    job.best_of,
                )
                if result is not None:
                    self.engine.add_final_sentence_to_context(job.context, result.text)
                    stats = await asyncio.to_thread(
                        job.writer.append_utterance,
                        result.text,
                        job.segment.start_wall_dt,
                        job.segment.end_wall_dt,
                        job.segment.duration_sec,
                    )
                    self.processed_count += 1
                    logger.info(
                        "[%s #%d] (%.1fs -> %dms) %s",
                        job.context.streamer_name or job.channel_id,
                        job.segment.utterance_id,
                        result.audio_sec,
                        result.latency_ms,
                        result.text,
                    )
                    if job.on_result is not None:
                        job.on_result(result, stats)
            except Exception as err:
                logger.error("자막 추론/저장 오류 (%s): %s", job.channel_id, err)
            finally:
                self._decrement_session(job.session_id)
                self.queue.task_done()

    async def shutdown(self, drain: bool = True) -> None:
        self._closed = True
        if self._worker_task is None or self._worker_task.done():
            return
        if not drain:
            while not self.queue.empty():
                try:
                    item = self.queue.get_nowait()
                    if item is not None:
                        self._decrement_session(item.session_id)
                    self.queue.task_done()
                except asyncio.QueueEmpty:
                    break
        await self.queue.put(None)
        await self._worker_task
