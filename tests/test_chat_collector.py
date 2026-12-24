import json
from datetime import datetime, timedelta

from chzzk_script_maker.chat_collector import (
    CMD_CHAT,
    CMD_DONATION,
    ChatMessage,
    ChatSpikeDetector,
    chat_ws_url_for_channel,
    is_low_info_chat,
    parse_chat_packet,
    score_chat_informativeness,
)


def test_chat_ws_url_format():
    url = chat_ws_url_for_channel("N123456")
    assert url.startswith("wss://kr-ss") and url.endswith(".chat.naver.com/chat")


def test_parse_chat_and_video_donation_packets():
    open_dt = datetime(2026, 12, 24, 16, 0, 0)
    ts_ms = int((open_dt + timedelta(seconds=90)).timestamp() * 1000)

    chat_pkt = {
        "cmd": CMD_CHAT,
        "bdy": [
            {
                "msg": "드디어 발로란트 간다!",
                "msgTime": ts_ms,
                "msgTypeCode": 1,
                "profile": json.dumps({"nickname": "시청자1", "userRoleCode": "common_user"}),
                "extras": "{}",
            },
            {
                "msg": "잠시만요 화장실 좀",
                "msgTime": ts_ms,
                "msgTypeCode": 1,
                "profile": json.dumps({"nickname": "스트리머", "userRoleCode": "streamer"}),
                "extras": "{}",
            },
        ],
    }
    msgs = parse_chat_packet(chat_pkt, open_dt)
    assert len(msgs) == 2
    assert msgs[0].msg_type == "chat"
    assert msgs[0].role == "user"
    assert msgs[1].role == "streamer"

    don_pkt = {
        "cmd": CMD_DONATION,
        "bdy": [
            {
                "msg": "이 영상 봐주세요",
                "msgTime": ts_ms,
                "msgTypeCode": 10,
                "profile": json.dumps({"nickname": "후원자"}),
                "extras": json.dumps(
                    {
                        "payAmount": 3000,
                        "donationType": "VIDEO",
                        "videoTitle": "레전드 클립",
                    }
                ),
            }
        ],
    }
    dons = parse_chat_packet(don_pkt, open_dt)
    assert len(dons) == 1
    assert dons[0].msg_type == "video_donation"
    assert dons[0].pay_amount == 3000
    assert dons[0].extra_title == "레전드 클립"


def test_low_info_filter_and_spike_detector():
    assert is_low_info_chat("ㅋㅋㅋㅋㅋㅋㅋ") is True
    assert is_low_info_chat("{:smile:}{:cry:}") is True
    assert is_low_info_chat("이 노래 제목 뭔가요?") is False

    assert score_chat_informativeness(
        {"msg_type": "chat", "role": "user", "text": "이 노래 제목 뭔가요?"}
    ) > score_chat_informativeness(
        {"msg_type": "chat", "role": "user", "text": "ㅋㅋㅋㅋㅋ"}
    )

    det = ChatSpikeDetector(bucket_sec=30.0, multiplier=2.5, min_msgs_30s=10, cooldown_sec=60.0)
    base = datetime(2026, 12, 24, 16, 0, 0)
    spike = None
    for i in range(12):
        msg = ChatMessage(
            wall_dt=base + timedelta(seconds=i),
            elapsed_s=float(i),
            msg_type="chat",
            nickname=f"u{i}",
            role="user",
            text="ㅋㅋㅋ 레전드 장면이다" if i % 2 == 0 else "ㅋㅋㅋㅋ",
        )
        ev = det.feed(msg)
        if ev is not None:
            spike = ev
    assert spike is not None
    assert spike.count_30s >= 10
    assert spike.cpm >= 20
