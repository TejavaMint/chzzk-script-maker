from datetime import datetime, timedelta
from pathlib import Path

from chzzk_script_maker.script_writer import (
    BroadcastScriptWriter,
    format_srt_timestamp,
    parse_last_srt_state,
)


def test_format_srt_timestamp():
    assert format_srt_timestamp(0.0) == "00:00:00,000"
    assert format_srt_timestamp(3661.256) == "01:01:01,256"


def test_writer_creates_txt_and_srt_and_resumes_cue_index(tmp_path: Path):
    open_dt = datetime(2026, 12, 24, 16, 0, 0)
    w1 = BroadcastScriptWriter(
        output_root=tmp_path,
        streamer_name="김스트리머",
        broadcast_title="테스트 방송",
        open_datetime=open_dt,
        output_formats=["txt", "srt"],
    )
    w1.append_utterance(
        "안녕하세요",
        open_dt + timedelta(seconds=5),
        open_dt + timedelta(seconds=7),
        2.0,
    )
    w1.append_utterance(
        "반갑습니다",
        open_dt + timedelta(seconds=6),  # overlapping start -> clamped monotonically
        open_dt + timedelta(seconds=9),
        3.0,
    )

    txt_lines = w1.txt_path.read_text(encoding="utf-8").strip().splitlines()
    assert len(txt_lines) == 2
    assert txt_lines[0] == "16:00:05-00:00:05-안녕하세요"

    last_idx, last_end = parse_last_srt_state(w1.srt_path)
    assert last_idx == 2
    assert abs(last_end - 9.0) < 0.01

    # Resume within 5 minutes of original broadcast start
    w2 = BroadcastScriptWriter(
        output_root=tmp_path,
        streamer_name="김스트리머",
        broadcast_title="테스트 방송",
        open_datetime=open_dt + timedelta(seconds=60),
        output_formats=["txt", "srt"],
    )
    assert w2.resumed is True
    assert w2.broadcast_dir == w1.broadcast_dir
    assert w2.txt_path == w1.txt_path
    assert w2.srt_path == w1.srt_path
    w2.append_utterance(
        "재연결 후 문장",
        open_dt + timedelta(seconds=12),
        open_dt + timedelta(seconds=15),
        3.0,
    )
    srt_text = w2.srt_path.read_text(encoding="utf-8")
    assert "\n3\n00:00:12,000 --> 00:00:15,000\n재연결 후 문장\n" in srt_text
    assert w2.line_count == 3
    event_lines = w2.events_path.read_text(encoding="utf-8").strip().splitlines()
    assert len(event_lines) == 3
