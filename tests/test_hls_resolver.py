from chzzk_script_maker.hls_resolver import (
    extract_hls_master_urls,
    parse_master_m3u8,
    select_audio_efficient_variant,
    select_streams_from_master,
)


def test_extract_hls_master_urls_prefers_hls_over_llhls():
    playback = {
        "media": [
            {"mediaId": "LLHLS", "protocol": "HLS", "path": "https://cdn.example/ll.m3u8"},
            {"mediaId": "HLS", "protocol": "HLS", "path": "https://cdn.example/std.m3u8"},
            {"mediaId": "DASH", "protocol": "DASH", "path": "https://cdn.example/mpd"},
        ]
    }
    assert extract_hls_master_urls(playback) == [
        "https://cdn.example/std.m3u8",
        "https://cdn.example/ll.m3u8",
    ]


def test_select_audio_only_when_present():
    master = """#EXTM3U
#EXT-X-MEDIA:TYPE=AUDIO,GROUP-ID="aud",NAME="audio",DEFAULT=YES,URI="audio/index.m3u8"
#EXT-X-STREAM-INF:BANDWIDTH=8000000,RESOLUTION=1920x1080,AUDIO="aud"
1080p/index.m3u8
"""
    chosen = select_audio_efficient_variant(master, "https://cdn.example/live/master.m3u8")
    assert chosen == "https://cdn.example/live/audio/index.m3u8"
    streams = select_streams_from_master(master, "https://cdn.example/live/master.m3u8")
    assert streams.audio_url == "https://cdn.example/live/audio/index.m3u8"
    assert streams.video_url == "https://cdn.example/live/1080p/index.m3u8"


def test_select_lowest_bandwidth_variant_fallback():
    master = """#EXTM3U
#EXT-X-STREAM-INF:BANDWIDTH=8000000,RESOLUTION=1920x1080,CODECS="avc1.64002a,mp4a.40.2"
1080p.m3u8
#EXT-X-STREAM-INF:BANDWIDTH=600000,RESOLUTION=640x360,CODECS="avc1.4d401e,mp4a.40.2"
360p.m3u8
#EXT-X-STREAM-INF:BANDWIDTH=2500000,RESOLUTION=1280x720,CODECS="avc1.4d401f,mp4a.40.2"
720p.m3u8
"""
    tracks, variants = parse_master_m3u8(master, "https://cdn.example/live/master.m3u8")
    assert tracks == []
    assert len(variants) == 3
    chosen = select_audio_efficient_variant(master, "https://cdn.example/live/master.m3u8")
    assert chosen == "https://cdn.example/live/360p.m3u8"
