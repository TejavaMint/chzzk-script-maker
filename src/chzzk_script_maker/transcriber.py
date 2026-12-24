"""High-accuracy faster-whisper transcription engine with hallucination/echo filtering."""

from __future__ import annotations

import logging
import os
import re
import sys
import threading
import time
from collections import deque
from dataclasses import dataclass
from typing import Deque, List, Optional, Tuple

import numpy as np

# Register pip-installed NVIDIA CUDA DLL directories on Windows before importing CTranslate2.
if sys.platform == "win32":
    for _sub in ("cublas", "cudnn"):
        _bin = os.path.join(sys.prefix, "Lib", "site-packages", "nvidia", _sub, "bin")
        if os.path.isdir(_bin):
            try:
                os.add_dll_directory(_bin)
            except OSError:
                pass
            if _bin not in os.environ.get("PATH", ""):
                os.environ["PATH"] = _bin + os.pathsep + os.environ.get("PATH", "")

import ctranslate2
from faster_whisper import WhisperModel

logger = logging.getLogger("chzzk-script-maker")

SAMPLE_RATE = 16000
MAX_PROMPT_TOKENS = 150

# Common Korean / multilingual Whisper hallucination phrases
HALLUCINATION_PHRASES = [
    "시청해주셔서 감사합니다",
    "시청해 주셔서 감사합니다",
    "구독과 좋아요",
    "좋아요와 구독",
    "알림 설정",
    "MBC 뉴스",
    "KBS 뉴스",
    "SBS 뉴스",
    "YTN 뉴스",
    "자막 제공",
    "자막제작",
    "한글자막",
    "번역 및 자막",
    "다음 영상에서 만나요",
    "끝까지 시청",
    "thank you for watching",
    "thanks for watching",
    "subtitles by",
    "translated by",
    "이 시각",
    "뉴스데스크",
]

SHORT_EXACT_HALLUCINATIONS = {"mbc", "kbs", "sbs", "ytn"}


def is_hallucination(text: str) -> bool:
    cleaned = (text or "").strip()
    if not cleaned:
        return True
    if not re.search(r"[가-힣a-zA-Z0-9]", cleaned):
        return True
    if re.search(r"(.)\1{6,}", cleaned) or re.search(r"(.{2,4})\1{4,}", cleaned):
        return True
    lowered = cleaned.lower()
    compact = re.sub(r"[^가-힣a-z0-9]", "", lowered)
    if compact in SHORT_EXACT_HALLUCINATIONS:
        return True
    for phrase in HALLUCINATION_PHRASES:
        if phrase.lower() in lowered and len(cleaned) <= len(phrase) + 12:
            return True
    return False


def _normalize_echo_text(text: str) -> str:
    return re.sub(r"[^가-힣a-z0-9\s]", " ", (text or "").lower()).strip()


def is_prompt_echo(text: str, base_prompt: str, avg_no_speech_prob: float) -> bool:
    """Suppress BGM/low-volume hallucinations that echo initial_prompt tokens."""
    if not text or not base_prompt or avg_no_speech_prob < 0.35:
        return False
    norm_text = _normalize_echo_text(text)
    norm_prompt = _normalize_echo_text(base_prompt)
    if not norm_text or not norm_prompt:
        return False

    compact_text = norm_text.replace(" ", "")
    compact_prompt = norm_prompt.replace(" ", "")
    if len(compact_text) >= 2 and compact_text in compact_prompt:
        return True

    text_tokens = [tok for tok in norm_text.split() if tok]
    prompt_tokens = {tok for tok in norm_prompt.split() if tok}
    if text_tokens and prompt_tokens and all(tok in prompt_tokens for tok in text_tokens):
        return True
    return False


def detect_default_device() -> str:
    try:
        if ctranslate2.get_cuda_device_count() > 0:
            return "cuda"
    except Exception:
        pass
    return "cpu"


def resolve_device_and_compute_type(
    device: str = "auto",
    compute_type: str = "auto",
) -> Tuple[str, str]:
    dev = (device or "auto").strip().lower()
    if dev == "auto":
        dev = detect_default_device()
    if dev not in {"cuda", "cpu"}:
        dev = "cpu"

    ctype = (compute_type or "auto").strip().lower()
    if ctype == "auto":
        ctype = "int8_float16" if dev == "cuda" else "int8"
    return dev, ctype


@dataclass
class TranscriptionResult:
    text: str
    language: str
    latency_ms: int
    audio_sec: float
    avg_no_speech_prob: float


class ChannelContext:
    """Thread-safe prompt & rolling context state for a single live broadcast."""

    def __init__(
        self,
        channel_id: str,
        streamer_name: str = "",
        broadcast_title: str = "",
        category: str = "",
        custom_prompt: str = "",
        global_prompt: str = "",
        language: str = "ko",
        tags: Optional[List[str]] = None,
    ) -> None:
        self._lock = threading.RLock()
        self.channel_id = channel_id
        self.streamer_name = streamer_name
        self.broadcast_title = broadcast_title
        self.category = category
        self.tags: List[str] = [str(t).strip() for t in (tags or []) if str(t).strip()]
        self.custom_prompt = custom_prompt
        self.global_prompt = global_prompt
        self.language = language or "ko"
        self.context_sentences: Deque[str] = deque()
        self._prompt_version: int = 0
        self._trimmed_version: int = -1
        self._cached_prompt: Optional[str] = None

    def update_metadata(
        self,
        streamer_name: Optional[str] = None,
        broadcast_title: Optional[str] = None,
        category: Optional[str] = None,
        custom_prompt: Optional[str] = None,
        global_prompt: Optional[str] = None,
        language: Optional[str] = None,
        tags: Optional[List[str]] = None,
    ) -> None:
        with self._lock:
            changed = False
            if streamer_name is not None and streamer_name != self.streamer_name:
                self.streamer_name = streamer_name
                changed = True
            if broadcast_title is not None and broadcast_title != self.broadcast_title:
                self.broadcast_title = broadcast_title
                changed = True
            if category is not None and category != self.category:
                self.category = category
                changed = True
            if tags is not None:
                cleaned_tags = [str(t).strip() for t in tags if str(t).strip()]
                if cleaned_tags != self.tags:
                    self.tags = cleaned_tags
                    changed = True
            if custom_prompt is not None and custom_prompt != self.custom_prompt:
                self.custom_prompt = custom_prompt
                changed = True
            if global_prompt is not None and global_prompt != self.global_prompt:
                self.global_prompt = global_prompt
                changed = True
            if language is not None and language != self.language:
                self.language = language or "ko"
            if changed:
                self._prompt_version += 1

    def get_base_prompt(self) -> str:
        with self._lock:
            tag_str = " ".join(self.tags[:6])
            parts = [
                p.strip()
                for p in (
                    self.streamer_name,
                    self.category,
                    self.broadcast_title,
                    tag_str,
                    self.custom_prompt,
                    self.global_prompt,
                )
                if p and p.strip()
            ]
            return ", ".join(parts)[:300]

    def build_combined_prompt(self) -> Optional[str]:
        with self._lock:
            base = self.get_base_prompt()
            history = " ".join(self.context_sentences).strip()
            if base and history:
                return f"{base}. {history}"
            if base:
                return base
            if history:
                return history
            return None


class WhisperEngine:
    def __init__(
        self,
        model_id: str = "deepdml/faster-whisper-large-v3-turbo-ct2",
        device: str = "auto",
        compute_type: str = "auto",
    ) -> None:
        self.model_id = model_id
        resolved_device, resolved_compute = resolve_device_and_compute_type(
            device, compute_type
        )
        self.device = resolved_device
        self.compute_type = resolved_compute

        logger.info(
            "Whisper 모델 로딩 중... (model=%s, device=%s, compute_type=%s)",
            model_id,
            self.device,
            self.compute_type,
        )
        t0 = time.perf_counter()
        self.model = self._load_with_fallback(model_id, self.device, self.compute_type)
        elapsed = time.perf_counter() - t0
        logger.info(
            "Whisper 모델 로딩 완료 (%.2f초, active_device=%s, compute_type=%s)",
            elapsed,
            self.device,
            self.compute_type,
        )

    def _load_with_fallback(
        self,
        model_id: str,
        device: str,
        compute_type: str,
    ) -> WhisperModel:
        if device == "cuda":
            candidates = [compute_type]
            if compute_type != "int8":
                candidates.append("int8")
            last_err: Optional[Exception] = None
            for ct in candidates:
                try:
                    self.device = "cuda"
                    self.compute_type = ct
                    return WhisperModel(model_id, device="cuda", compute_type=ct)
                except Exception as err:
                    last_err = err
                    logger.warning(
                        "CUDA 초기화 실패 (compute_type=%s): %s", ct, err
                    )
            logger.warning(
                "CUDA 사용에 실패하여 CPU (int8) 모드로 자동 전환합니다. "
                "NVIDIA GPU 사용 시 install.bat --cuda 로 CUDA 런타임을 설치해 주세요. (%s)",
                last_err,
            )
            self.device = "cpu"
            self.compute_type = "int8"
            return WhisperModel(model_id, device="cpu", compute_type="int8")

        return WhisperModel(model_id, device="cpu", compute_type=compute_type)

    def count_tokens(self, text: str) -> int:
        if not text:
            return 0
        return len(self.model.hf_tokenizer.encode(text, add_special_tokens=False).ids)

    def trim_context_to_budget(
        self,
        ctx: ChannelContext,
        max_tokens: int = MAX_PROMPT_TOKENS,
    ) -> Optional[str]:
        with ctx._lock:
            if ctx._trimmed_version == ctx._prompt_version:
                return ctx._cached_prompt
            while ctx.context_sentences:
                prompt = ctx.build_combined_prompt()
                if not prompt or self.count_tokens(prompt) <= max_tokens:
                    break
                ctx.context_sentences.popleft()
            cached = ctx.build_combined_prompt()
            ctx._cached_prompt = cached
            ctx._trimmed_version = ctx._prompt_version
            return cached

    def add_final_sentence_to_context(
        self,
        ctx: ChannelContext,
        text: str,
    ) -> None:
        cleaned = (text or "").strip()
        if not cleaned:
            return
        with ctx._lock:
            if ctx.context_sentences and ctx.context_sentences[-1] == cleaned:
                return
            ctx.context_sentences.append(cleaned)
            ctx._prompt_version += 1
            self.trim_context_to_budget(ctx, MAX_PROMPT_TOKENS)

    def transcribe_sync(
        self,
        audio: np.ndarray,
        ctx: ChannelContext,
        beam_size: int = 5,
        best_of: int = 5,
    ) -> Optional[TranscriptionResult]:
        if audio.size == 0:
            return None
        rms = float(np.sqrt(np.mean(np.square(audio))))
        if rms < 0.002:
            return None

        t0 = time.perf_counter()
        with ctx._lock:
            lang = ctx.language if ctx.language and ctx.language != "auto" else None
            base_prompt = ctx.get_base_prompt()
            prompt = self.trim_context_to_budget(ctx, MAX_PROMPT_TOKENS)

        segments, info = self.model.transcribe(
            audio,
            language=lang,
            task="transcribe",
            beam_size=max(1, int(beam_size)),
            best_of=max(1, int(best_of)),
            temperature=(0.0, 0.2),
            repetition_penalty=1.15,
            no_repeat_ngram_size=3,
            condition_on_previous_text=False,
            initial_prompt=prompt,
            no_speech_threshold=0.6,
            log_prob_threshold=-1.0,
            compression_ratio_threshold=2.2,
            vad_filter=False,
        )

        texts = []
        no_speech_probs = []
        for seg in segments:
            if seg.no_speech_prob > 0.70:
                continue
            t = seg.text.strip()
            if t and not is_hallucination(t):
                texts.append(t)
                no_speech_probs.append(float(seg.no_speech_prob))

        final_text = " ".join(texts).strip()
        if not final_text or is_hallucination(final_text):
            return None

        avg_no_speech = (
            sum(no_speech_probs) / len(no_speech_probs) if no_speech_probs else 0.0
        )
        if is_prompt_echo(final_text, base_prompt, avg_no_speech):
            logger.debug(
                "프롬프트 에코 환각 필터링 (no_speech=%.2f): %s",
                avg_no_speech,
                final_text,
            )
            return None

        latency_ms = int((time.perf_counter() - t0) * 1000)
        audio_sec = round(len(audio) / SAMPLE_RATE, 2)
        return TranscriptionResult(
            text=final_text,
            language=str(getattr(info, "language", "") or (lang or "")),
            latency_ms=latency_ms,
            audio_sec=audio_sec,
            avg_no_speech_prob=avg_no_speech,
        )
