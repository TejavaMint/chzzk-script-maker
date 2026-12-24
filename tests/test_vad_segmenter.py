from datetime import datetime, timedelta

import numpy as np

from chzzk_script_maker.vad_segmenter import (
    SAMPLE_RATE,
    VAD_WINDOW_SAMPLES,
    SileroOnnxStreamingVad,
    SileroStreamSegmenter,
    VadConfig,
)


def test_silero_onnx_streaming_vad_runs_and_resets():
    vad = SileroOnnxStreamingVad()
    silence = np.zeros(VAD_WINDOW_SAMPLES, dtype=np.float32)
    p1 = vad.predict(silence, SAMPLE_RATE)
    assert 0.0 <= p1 <= 1.0
    p2 = vad.predict(silence, SAMPLE_RATE)
    assert 0.0 <= p2 <= 1.0
    vad.reset_states()
    p3 = vad.predict(silence, SAMPLE_RATE)
    assert abs(p3 - p1) < 1e-5


def test_hard_split_keeps_vad_state_and_picks_min_energy():
    cfg = VadConfig(
        threshold=0.5,
        min_silence_ms=3000,
        min_speech_ms=250,
        soft_split_s=30.0,
        max_speech_s=1.6,  # 50 chunks for quick unit test
        hard_split_search_chunks=25,
    )
    seg = SileroStreamSegmenter(cfg)
    reset_calls = 0
    orig_reset = seg.vad_model.reset_states

    def spy_reset():
        nonlocal reset_calls
        reset_calls += 1
        orig_reset()

    seg.vad_model.reset_states = spy_reset

    step = 0
    probs = [0.95] * 60
    probs[40] = 0.36  # >= stop_th (0.35), minimum energy split target

    def fake_predict(_chunk, sr=SAMPLE_RATE):
        nonlocal step
        val = probs[min(step, len(probs) - 1)]
        step += 1
        return val

    seg.vad_model.predict = fake_predict

    base_dt = datetime(2026, 12, 24, 16, 0, 0)
    emitted = []
    for i in range(52):
        chunk = np.full(VAD_WINDOW_SAMPLES, 0.05, dtype=np.float32)
        ev = seg._process_window(chunk, base_dt + timedelta(milliseconds=32 * (i + 1)))
        if ev is not None:
            emitted.append(ev)

    assert len(emitted) == 1
    assert emitted[0].utterance_id == 1
    assert seg.in_speech is True
    assert seg.utterance_id == 2
    assert reset_calls == 0


def test_flush_emits_pending_speech():
    cfg = VadConfig(threshold=0.5, min_silence_ms=2000, min_speech_ms=100)
    seg = SileroStreamSegmenter(cfg)
    seg.vad_model.predict = lambda _chunk, sr=SAMPLE_RATE: 0.9

    pcm = (np.full(VAD_WINDOW_SAMPLES * 10, 0.1, dtype=np.float32) * 32767).astype(np.int16)
    now = datetime(2026, 12, 24, 16, 1, 0)
    events = seg.process_pcm_int16(pcm.tobytes(), now)
    assert events == []

    flushed = seg.flush(now)
    assert flushed is not None
    assert flushed.duration_sec > 0.2
    assert seg.in_speech is False


def test_nonspeech_audio_and_silence_markers():
    cfg = VadConfig(
        threshold=0.5,
        min_silence_ms=700,
        min_speech_ms=100,
        audio_marker_min_sec=1.0,
        silence_rms_threshold=0.01,
    )
    seg = SileroStreamSegmenter(cfg)
    seg.vad_model.predict = lambda _chunk, sr=SAMPLE_RATE: 0.05

    now = datetime(2026, 12, 24, 16, 2, 0)
    # 40 windows = 1.28s of loud non-speech audio (BGM/singing)
    bgm = (np.full(VAD_WINDOW_SAMPLES * 40, 0.05, dtype=np.float32) * 32767).astype(np.int16)
    assert seg.process_pcm_int16(bgm.tobytes(), now) == []
    assert seg.flush(now) is None
    markers = seg.drain_audio_markers()
    assert len(markers) == 1
    assert markers[0].kind == "non_speech_audio"
    assert markers[0].duration_sec >= 1.0

    # Silence span
    silent = np.zeros(VAD_WINDOW_SAMPLES * 40, dtype=np.int16)
    seg.process_pcm_int16(silent.tobytes(), now + timedelta(seconds=10))
    seg.flush(now + timedelta(seconds=10))
    markers2 = seg.drain_audio_markers()
    assert len(markers2) == 1
    assert markers2[0].kind == "silence"
