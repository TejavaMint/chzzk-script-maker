"""Silero ONNX streaming VAD segmenter tuned for high-accuracy offline script making."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import Deque, List, Optional, Tuple

import numpy as np

from faster_whisper.vad import get_vad_model

SAMPLE_RATE = 16000
VAD_WINDOW_SAMPLES = 512  # 32ms @ 16kHz (Silero VAD v5/v6 standard window)
VAD_CONTEXT_SAMPLES = 64
CHUNK_MS = (VAD_WINDOW_SAMPLES / SAMPLE_RATE) * 1000.0  # 32.0ms


@dataclass
class VadConfig:
    threshold: float = 0.5
    min_silence_ms: int = 700
    min_speech_ms: int = 250
    soft_split_s: float = 12.0
    soft_silence_ms: int = 250
    max_speech_s: float = 20.0
    pre_roll_chunks: int = 10  # 320ms lead-in
    hard_split_search_chunks: int = 50  # ~1.6s search window for lowest-energy cut

    @classmethod
    def from_dict(cls, data: Optional[dict]) -> "VadConfig":
        if not isinstance(data, dict):
            return cls()
        return cls(
            threshold=float(data.get("threshold", 0.5)),
            min_silence_ms=int(data.get("min_silence_ms", 700)),
            min_speech_ms=int(data.get("min_speech_ms", 250)),
            soft_split_s=float(data.get("soft_split_s", 12.0)),
            soft_silence_ms=int(data.get("soft_silence_ms", 250)),
            max_speech_s=float(data.get("max_speech_s", 20.0)),
        )


@dataclass
class SpeechSegment:
    utterance_id: int
    audio: np.ndarray  # float32 mono @ 16kHz
    start_wall_dt: datetime
    end_wall_dt: datetime
    duration_sec: float


class SileroOnnxStreamingVad:
    """Shares faster-whisper's bundled Silero ONNX session while isolating LSTM state."""

    def __init__(self, session=None) -> None:
        if session is None:
            session = get_vad_model().session
        self.session = session
        input_names = [inp.name for inp in self.session.get_inputs()]
        self._is_v6 = "h" in input_names and "c" in input_names
        self.reset_states()

    def reset_states(self) -> None:
        self._h = np.zeros((1, 1, 128), dtype=np.float32)
        self._c = np.zeros((1, 1, 128), dtype=np.float32)
        self._state = np.zeros((2, 1, 128), dtype=np.float32)
        self._context = np.zeros((1, VAD_CONTEXT_SAMPLES), dtype=np.float32)

    def predict(self, chunk: np.ndarray, sample_rate: int = SAMPLE_RATE) -> float:
        x = np.asarray(chunk, dtype=np.float32).reshape(1, -1)
        if x.shape[1] != VAD_WINDOW_SAMPLES:
            raise ValueError(
                f"Expected {VAD_WINDOW_SAMPLES} samples, got {x.shape[1]}"
            )
        inp = np.concatenate([self._context, x], axis=1)
        if self._is_v6:
            out, h_next, c_next = self.session.run(
                None,
                {"input": inp, "h": self._h, "c": self._c},
            )
            self._h = h_next
            self._c = c_next
        else:
            out, state_next = self.session.run(
                None,
                {
                    "input": inp,
                    "state": self._state,
                    "sr": np.array(sample_rate, dtype=np.int64),
                },
            )
            self._state = state_next
        self._context = inp[:, -VAD_CONTEXT_SAMPLES:]
        return float(np.asarray(out).ravel()[0])


class SileroStreamSegmenter:
    """Segments 16kHz mono s16le PCM into high-accuracy final utterances (no partials)."""

    def __init__(self, config: Optional[VadConfig] = None, vad_session=None) -> None:
        self.config = config or VadConfig()
        self.vad_model = SileroOnnxStreamingVad(session=vad_session)
        self.utterance_id: int = 0
        self.reset()

    def update_config(self, config: VadConfig) -> None:
        self.config = config
        if self.pre_roll.maxlen != config.pre_roll_chunks:
            new_pre_roll: Deque[np.ndarray] = deque(
                self.pre_roll, maxlen=config.pre_roll_chunks
            )
            new_probs: Deque[float] = deque(
                self.pre_roll_probs, maxlen=config.pre_roll_chunks
            )
            self.pre_roll = new_pre_roll
            self.pre_roll_probs = new_probs

    def reset(self) -> None:
        self.vad_model.reset_states()
        self.remainder = np.zeros(0, dtype=np.float32)
        self.pre_roll: Deque[np.ndarray] = deque(maxlen=self.config.pre_roll_chunks)
        self.pre_roll_probs: Deque[float] = deque(maxlen=self.config.pre_roll_chunks)
        self.speech_chunks: List[np.ndarray] = []
        self.speech_probs: List[float] = []
        self.in_speech: bool = False
        self.silence_chunks: int = 0
        self.active_speech_chunks: int = 0
        self.utterance_start_dt: Optional[datetime] = None
        self.last_window_end_dt: Optional[datetime] = None

    def process_pcm_int16(
        self,
        raw_bytes: bytes,
        chunk_end_dt: Optional[datetime] = None,
    ) -> List[SpeechSegment]:
        if not raw_bytes:
            return []
        end_dt = chunk_end_dt or datetime.now()
        usable_len = len(raw_bytes) - (len(raw_bytes) % 2)
        if usable_len <= 0:
            return []
        pcm_int16 = np.frombuffer(raw_bytes[:usable_len], dtype=np.int16)
        samples = pcm_int16.astype(np.float32) / 32768.0
        if self.remainder.size > 0:
            samples = np.concatenate([self.remainder, samples])

        total = samples.size
        n_windows = total // VAD_WINDOW_SAMPLES
        events: List[SpeechSegment] = []

        for w_idx in range(n_windows):
            start = w_idx * VAD_WINDOW_SAMPLES
            end = start + VAD_WINDOW_SAMPLES
            chunk = samples[start:end]
            trailing_samples = total - end
            win_end_dt = end_dt - timedelta(seconds=trailing_samples / SAMPLE_RATE)
            self.last_window_end_dt = win_end_dt
            seg = self._process_window(chunk, win_end_dt)
            if seg is not None:
                events.append(seg)

        self.remainder = samples[n_windows * VAD_WINDOW_SAMPLES :]
        return events

    def _process_window(
        self,
        chunk: np.ndarray,
        window_end_dt: datetime,
    ) -> Optional[SpeechSegment]:
        speech_prob = self.vad_model.predict(chunk, SAMPLE_RATE)
        cfg = self.config
        start_th = cfg.threshold
        stop_th = max(0.15, start_th - 0.15)

        if not self.in_speech:
            self.pre_roll.append(chunk)
            self.pre_roll_probs.append(speech_prob)
            if speech_prob >= start_th:
                self.in_speech = True
                self.utterance_id += 1
                self.speech_chunks = list(self.pre_roll)
                self.speech_probs = list(self.pre_roll_probs)
                self.pre_roll.clear()
                self.pre_roll_probs.clear()
                self.silence_chunks = 0
                self.active_speech_chunks = 1
                self.utterance_start_dt = window_end_dt - timedelta(
                    milliseconds=len(self.speech_chunks) * CHUNK_MS
                )
            return None

        self.speech_chunks.append(chunk)
        self.speech_probs.append(speech_prob)

        if speech_prob >= stop_th:
            self.silence_chunks = 0
            self.active_speech_chunks += 1
        else:
            self.silence_chunks += 1

        total_chunks = len(self.speech_chunks)
        total_duration_ms = total_chunks * CHUNK_MS
        silence_duration_ms = self.silence_chunks * CHUNK_MS
        active_speech_ms = self.active_speech_chunks * CHUNK_MS

        is_silence_end = silence_duration_ms >= cfg.min_silence_ms
        is_soft_split = (
            total_duration_ms >= cfg.soft_split_s * 1000.0
            and silence_duration_ms >= cfg.soft_silence_ms
        )
        is_hard_split = total_duration_ms >= cfg.max_speech_s * 1000.0

        if is_hard_split and not is_silence_end and not is_soft_split:
            search_start = max(1, total_chunks - cfg.hard_split_search_chunks)
            search_end = max(search_start + 1, total_chunks - 1)
            best_idx = search_start
            best_key: Optional[Tuple[float, float]] = None
            for idx in range(search_start, search_end):
                c = self.speech_chunks[idx]
                rms = float(np.sqrt(np.mean(np.square(c))))
                key = (self.speech_probs[idx], rms)
                if best_key is None or key < best_key:
                    best_key = key
                    best_idx = idx

            left_chunks = self.speech_chunks[:best_idx]
            left_probs = self.speech_probs[:best_idx]
            tail_chunks = self.speech_chunks[best_idx:]
            tail_probs = self.speech_probs[best_idx:]

            left_active_ms = sum(1 for p in left_probs if p >= stop_th) * CHUNK_MS
            left_dur_s = (len(left_chunks) * VAD_WINDOW_SAMPLES) / SAMPLE_RATE
            tail_dur_s = (len(tail_chunks) * VAD_WINDOW_SAMPLES) / SAMPLE_RATE

            split_dt = window_end_dt - timedelta(seconds=tail_dur_s)
            utt_start = self.utterance_start_dt or (split_dt - timedelta(seconds=left_dur_s))
            utt_id = self.utterance_id

            # Advance state to tail while preserving VAD LSTM state across forced split
            self.utterance_id += 1
            self.in_speech = True
            self.speech_chunks = tail_chunks
            self.speech_probs = tail_probs
            self.active_speech_chunks = sum(1 for p in tail_probs if p >= stop_th)
            trailing_silence = 0
            for p in reversed(tail_probs):
                if p < stop_th:
                    trailing_silence += 1
                else:
                    break
            self.silence_chunks = trailing_silence
            self.utterance_start_dt = split_dt
            self.pre_roll.clear()
            self.pre_roll_probs.clear()

            if left_active_ms < cfg.min_speech_ms:
                return None
            segment = np.concatenate(left_chunks)
            return SpeechSegment(
                utterance_id=utt_id,
                audio=segment,
                start_wall_dt=utt_start,
                end_wall_dt=split_dt,
                duration_sec=round(left_dur_s, 3),
            )

        if is_silence_end or is_soft_split:
            chunks = self.speech_chunks
            dur_s = (len(chunks) * VAD_WINDOW_SAMPLES) / SAMPLE_RATE
            utt_start = self.utterance_start_dt or (window_end_dt - timedelta(seconds=dur_s))
            utt_id = self.utterance_id

            self.in_speech = False
            self.speech_chunks = []
            self.speech_probs = []
            self.silence_chunks = 0
            self.active_speech_chunks = 0
            self.utterance_start_dt = None
            self.pre_roll.clear()
            self.pre_roll_probs.clear()
            if is_silence_end:
                self.vad_model.reset_states()

            if active_speech_ms < cfg.min_speech_ms:
                return None
            segment = np.concatenate(chunks)
            return SpeechSegment(
                utterance_id=utt_id,
                audio=segment,
                start_wall_dt=utt_start,
                end_wall_dt=window_end_dt,
                duration_sec=round(dur_s, 3),
            )

        return None

    def flush(self, end_dt: Optional[datetime] = None) -> Optional[SpeechSegment]:
        """Emit any buffered speech when a stream closes, then reset state."""
        result: Optional[SpeechSegment] = None
        if self.in_speech and self.speech_chunks:
            active_speech_ms = self.active_speech_chunks * CHUNK_MS
            if active_speech_ms >= self.config.min_speech_ms:
                chunks = self.speech_chunks
                dur_s = (len(chunks) * VAD_WINDOW_SAMPLES) / SAMPLE_RATE
                utt_end = end_dt or self.last_window_end_dt or datetime.now()
                utt_start = self.utterance_start_dt or (utt_end - timedelta(seconds=dur_s))
                segment = np.concatenate(chunks)
                result = SpeechSegment(
                    utterance_id=self.utterance_id,
                    audio=segment,
                    start_wall_dt=utt_start,
                    end_wall_dt=utt_end,
                    duration_sec=round(dur_s, 3),
                )
        self.reset()
        return result
