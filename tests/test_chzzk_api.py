import json

from chzzk_script_maker.chzzk_api import (
    build_chzzk_headers,
    has_auth_cookies,
    parse_chzzk_channel_input,
    parse_live_detail_content,
    redact_headers,
)


def test_parse_chzzk_channel_input_variants():
    hex_id = "0123456789abcdef0123456789abcdef"
    assert parse_chzzk_channel_input(f"https://chzzk.naver.com/live/{hex_id}") == hex_id
    assert parse_chzzk_channel_input(f"https://chzzk.naver.com/{hex_id}?tab=live") == hex_id
    assert parse_chzzk_channel_input(f"m.chzzk.naver.com/live/{hex_id}/") == hex_id
    assert parse_chzzk_channel_input(hex_id) == hex_id
    assert parse_chzzk_channel_input("https://chzzk.naver.com/lives") is None
    assert parse_chzzk_channel_input("https://example.com/live/" + hex_id) is None
    assert parse_chzzk_channel_input("   ") is None


def test_headers_and_redaction():
    cookies = {"NID_AUT": "secret_aut", "NID_SES": "secret_ses"}
    assert has_auth_cookies(cookies) is True
    assert has_auth_cookies({"NID_AUT": "only_one", "NID_SES": ""}) is False
    headers = build_chzzk_headers(cookies, channel_id="ch123")
    assert "NID_AUT=secret_aut" in headers["Cookie"]
    redacted = redact_headers(headers)
    assert redacted["Cookie"] == "<redacted>"
    assert "secret_aut" not in str(redacted)


def test_parse_live_detail_member_and_adult():
    base = {
        "status": "OPEN",
        "liveId": 999,
        "liveTitle": "테스트 방송",
        "liveCategoryValue": "종합 게임",
        "openDate": "2026-12-24 16:00:00",
        "channel": {"channelName": "스트리머"},
    }
    res_mem = parse_live_detail_content("ch1", {**base, "membershipBenefitType": "MEMBER_ONLY"})
    assert res_mem.status == "MEMBER_ONLY_AUTH_REQUIRED"

    res_adult = parse_live_detail_content(
        "ch1", {**base, "adult": True, "livePlaybackJson": None}
    )
    assert res_adult.status == "ADULT_AUTH_REQUIRED"

    pb = json.dumps({"media": [{"mediaId": "HLS", "protocol": "HLS", "path": "https://cdn/master.m3u8"}]})
    res_ok = parse_live_detail_content(
        "ch1",
        {
            **base,
            "chatChannelId": "N123456",
            "tags": ["발로란트", "합방"],
            "concurrentUserCount": 1420,
            "livePlaybackJson": pb,
        },
    )
    assert res_ok.status == "OPEN"
    assert res_ok.live_id == 999
    assert res_ok.chat_channel_id == "N123456"
    assert res_ok.tags == ["발로란트", "합방"]
    assert res_ok.concurrent_user_count == 1420
    assert res_ok.playback_json is not None
