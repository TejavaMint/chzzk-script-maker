from pathlib import Path

from chzzk_script_maker.snapshot_capture import build_snapshot_command


def test_build_snapshot_command_is_low_res_single_frame(tmp_path: Path):
    out_jpg = tmp_path / "00_10_00_meta_change.jpg"
    cmd = build_snapshot_command(
        Path("ffmpeg.exe"),
        "https://cdn.example/360p.m3u8",
        {"Referer": "https://chzzk.naver.com/"},
        out_jpg,
    )
    assert "-frames:v" in cmd and "1" in cmd
    assert "scale='min(640,iw)':-2" in cmd
    assert str(out_jpg) in cmd
    assert "-headers" in cmd
