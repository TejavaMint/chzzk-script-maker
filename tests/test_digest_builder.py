from datetime import datetime, timedelta
from pathlib import Path

from chzzk_script_maker.digest_builder import build_broadcast_digest
from chzzk_script_maker.script_writer import BroadcastScriptWriter


def test_build_broadcast_digest_merges_and_deduplicates(tmp_path: Path):
    open_dt = datetime(2026, 12, 24, 19, 0, 0)
    writer = BroadcastScriptWriter(
        output_root=tmp_path,
        streamer_name="테스트스트리머",
        broadcast_title="잡담 후 발로란트",
        open_datetime=open_dt,
        output_formats=["txt", "srt"],
    )

    writer.append_event(
        "meta_start",
        open_dt,
        {
            "streamer": "테스트스트리머",
            "title": "잡담 후 발로란트",
            "category": "Talk",
            "tags": ["잡담", "발로란트"],
            "open_iso": open_dt.isoformat(timespec="seconds"),
            "viewers": 1000,
        },
    )
    writer.append_utterance(
        "안녕하세요 오늘 방송 켰습니다",
        open_dt + timedelta(seconds=10),
        open_dt + timedelta(seconds=14),
        4.0,
    )
    writer.append_event(
        "meta_change",
        open_dt + timedelta(seconds=120),
        {
            "streamer": "테스트스트리머",
            "prev_category": "Talk",
            "category": "VALORANT",
            "prev_title": "잡담 후 발로란트",
            "title": "발로란트 랭크 갑니다",
            "tags": ["발로란트", "랭크"],
            "viewers": 1500,
        },
    )
    writer.append_event(
        "audio_state",
        open_dt + timedelta(seconds=200),
        {
            "kind": "non_speech_audio",
            "duration_s": 125.0,
            "start_hms": "00:03:20",
            "end_hms": "00:05:25",
        },
    )
    writer.append_event(
        "video_donation",
        open_dt + timedelta(seconds=240),
        {
            "nickname": "후원자",
            "role": "user",
            "text": "이 영상 보세요",
            "pay_amount": 3000,
            "extra_title": "명장면 모음",
        },
    )
    writer.append_event(
        "snapshot",
        open_dt + timedelta(seconds=135),
        {
            "path": "snapshots/00_02_15_meta_change.jpg",
            "reason": "meta_change",
            "note": "Talk->VALORANT",
        },
    )

    # Raw chats: spam + informative + duplicate of donation (must NOT duplicate in digest.md)
    writer.append_chat_raw(
        {
            "elapsed_s": 15.0,
            "elapsed_hms": "00:00:15",
            "msg_type": "chat",
            "nickname": "스팸",
            "role": "user",
            "text": "ㅋㅋㅋㅋㅋㅋ",
        }
    )
    writer.append_chat_raw(
        {
            "elapsed_s": 18.0,
            "elapsed_hms": "00:00:18",
            "msg_type": "chat",
            "nickname": "정보봇",
            "role": "user",
            "text": "오늘 노래 제목 아이유 밤편지임",
        }
    )
    writer.append_chat_raw(
        {
            "elapsed_s": 240.0,
            "elapsed_hms": "00:04:00",
            "msg_type": "video_donation",
            "nickname": "후원자",
            "role": "user",
            "text": "이 영상 보세요",
        }
    )

    digest_path, prompt_path = build_broadcast_digest(writer.broadcast_dir)
    digest = digest_path.read_text(encoding="utf-8")
    prompt = prompt_path.read_text(encoding="utf-8")

    assert "테스트스트리머" in digest
    assert "평균 1,250명 / 최고 1,500명" in digest
    assert "Talk -> VALORANT" in digest
    assert "비음성(BGM/노래/영상)" in digest
    assert "snapshots/00_02_15_meta_change.jpg" in digest
    assert "오늘 노래 제목 아이유 밤편지임" in digest
    assert "ㅋㅋㅋㅋㅋㅋ" not in digest
    assert digest.count("이 영상 보세요") == 1  # No duplicate video donation
    assert "[SNAPSHOT]" in prompt
    assert "HH:MM:SS" in prompt
