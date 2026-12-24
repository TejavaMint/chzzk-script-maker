from pathlib import Path

from chzzk_script_maker.audio_capture import (
    build_ffmpeg_command,
    finalize_audio_parts,
    format_ffmpeg_headers,
)


def test_format_ffmpeg_headers():
    hdrs = format_ffmpeg_headers(
        {
            "Referer": "https://chzzk.naver.com/live/abc",
            "User-Agent": "UA\r\nInjected",
            "X-Ignored": "nope",
        }
    )
    assert "Referer: https://chzzk.naver.com/live/abc\r\n" in hdrs
    assert "User-Agent: UAInjected\r\n" in hdrs
    assert "X-Ignored" not in hdrs


def test_build_ffmpeg_command_pcm_and_audio_archive(tmp_path: Path):
    ffmpeg = Path("ffmpeg.exe")
    cmd_only = build_ffmpeg_command(ffmpeg, "https://cdn/live.m3u8")
    assert "pipe:1" in cmd_only
    assert "-reconnect_at_eof" not in cmd_only

    out_m4a = tmp_path / "rec.part001.m4a"
    cmd_m4a = build_ffmpeg_command(
        ffmpeg, "https://cdn/live.m3u8", audio_output_path=out_m4a, audio_format="m4a"
    )
    assert "aac" in cmd_m4a
    assert "+frag_keyframe+empty_moov+default_base_moof" in cmd_m4a
    assert str(out_m4a) in cmd_m4a

    out_ogg = tmp_path / "rec.part001.ogg"
    cmd_ogg = build_ffmpeg_command(
        ffmpeg, "https://cdn/live.m3u8", audio_output_path=out_ogg, audio_format="opus"
    )
    assert "libopus" in cmd_ogg
    assert str(out_ogg) in cmd_ogg


def test_finalize_single_audio_part_moves(tmp_path: Path):
    part = tmp_path / "a.part001.m4a"
    part.write_bytes(b"fake-audio-bytes")
    final = tmp_path / "a.m4a"
    result = finalize_audio_parts(Path("ffmpeg"), [part], final)
    assert result == final
    assert final.is_file()
    assert not part.exists()
