import time
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np

from chzzk_script_maker.inference_queue import InferenceCoordinator, InferenceJob
from chzzk_script_maker.script_writer import BroadcastScriptWriter
from chzzk_script_maker.transcriber import ChannelContext, TranscriptionResult
from chzzk_script_maker.vad_segmenter import SpeechSegment


class _FakeEngine:
    def __init__(self) -> None:
        self.calls = []

    def transcribe_sync(self, audio, ctx, beam_size=5, best_of=5):
        time.sleep(0.02)
        text = f"{ctx.streamer_name}:{len(self.calls) + 1}"
        self.calls.append((ctx.channel_id, beam_size, text))
        return TranscriptionResult(
            text=text,
            language="ko",
            latency_ms=20,
            audio_sec=1.0,
            avg_no_speech_prob=0.1,
        )

    def add_final_sentence_to_context(self, ctx, text):
        ctx.context_sentences.append(text)


async def test_multi_channel_sequential_queue_and_session_wait(tmp_path: Path):
    engine = _FakeEngine()
    coord = InferenceCoordinator(engine, maxsize=20)
    coord.start()

    open_dt = datetime(2026, 12, 24, 16, 0, 0)
    writer_a = BroadcastScriptWriter(tmp_path, "알파", "방A", open_dt, ["txt", "srt"])
    writer_b = BroadcastScriptWriter(tmp_path, "베타", "방B", open_dt, ["txt", "srt"])
    ctx_a = ChannelContext("ch_a", streamer_name="알파")
    ctx_b = ChannelContext("ch_b", streamer_name="베타")

    for i in range(2):
        seg = SpeechSegment(
            utterance_id=i + 1,
            audio=np.full(1600, 0.1, dtype=np.float32),
            start_wall_dt=open_dt + timedelta(seconds=i * 3),
            end_wall_dt=open_dt + timedelta(seconds=i * 3 + 2),
            duration_sec=2.0,
        )
        await coord.enqueue(InferenceJob("ch_a", "sess_a", seg, ctx_a, writer_a))
        await coord.enqueue(InferenceJob("ch_b", "sess_b", seg, ctx_b, writer_b))

    await coord.wait_for_session("sess_a", timeout=5.0)
    await coord.wait_for_session("sess_b", timeout=5.0)
    await coord.shutdown(drain=True)

    assert coord.processed_count == 4
    assert writer_a.line_count == 2
    assert writer_b.line_count == 2
