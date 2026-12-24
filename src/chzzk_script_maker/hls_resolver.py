"""CHZZK livePlaybackJson / HLS master playlist resolver favoring low bandwidth."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple
from urllib.parse import urljoin


@dataclass
class ResolvedHlsStreams:
    audio_url: str
    video_url: Optional[str] = None

_ATTR_RE = re.compile(r'([A-Z0-9-]+)=("[^"]*"|[^,]*)')


def _parse_attributes(attr_text: str) -> Dict[str, str]:
    attrs: Dict[str, str] = {}
    for key, raw_val in _ATTR_RE.findall(attr_text or ""):
        val = raw_val.strip()
        if len(val) >= 2 and val.startswith('"') and val.endswith('"'):
            val = val[1:-1]
        attrs[key.upper()] = val
    return attrs


def extract_hls_master_urls(playback_json: Optional[Dict[str, Any]]) -> List[str]:
    """Return HLS master URLs from CHZZK livePlaybackJson (standard HLS before LLHLS)."""
    if not isinstance(playback_json, dict):
        return []
    media = playback_json.get("media")
    if not isinstance(media, list):
        return []

    hls_urls: List[str] = []
    llhls_urls: List[str] = []
    for item in media:
        if not isinstance(item, dict):
            continue
        protocol = str(item.get("protocol") or "").upper()
        media_id = str(item.get("mediaId") or "").upper()
        path = str(item.get("path") or "").strip()
        if protocol != "HLS" or not path.startswith(("http://", "https://")):
            continue
        if media_id == "HLS":
            if path not in hls_urls:
                hls_urls.append(path)
        elif media_id == "LLHLS":
            if path not in llhls_urls:
                llhls_urls.append(path)
    return hls_urls + llhls_urls


def parse_master_m3u8(
    text: str,
    base_url: str,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Parse #EXT-X-MEDIA audio tracks and #EXT-X-STREAM-INF variants."""
    audio_tracks: List[Dict[str, Any]] = []
    variants: List[Dict[str, Any]] = []

    lines = [line.strip() for line in (text or "").splitlines()]
    idx = 0
    while idx < len(lines):
        line = lines[idx]
        if line.startswith("#EXT-X-MEDIA:"):
            attrs = _parse_attributes(line[len("#EXT-X-MEDIA:") :])
            if attrs.get("TYPE", "").upper() == "AUDIO" and attrs.get("URI"):
                audio_tracks.append(
                    {
                        "uri": urljoin(base_url, attrs["URI"]),
                        "group_id": attrs.get("GROUP-ID", ""),
                        "name": attrs.get("NAME", ""),
                        "default": attrs.get("DEFAULT", "").upper() == "YES",
                    }
                )
        elif line.startswith("#EXT-X-STREAM-INF:"):
            attrs = _parse_attributes(line[len("#EXT-X-STREAM-INF:") :])
            bw_raw = attrs.get("AVERAGE-BANDWIDTH") or attrs.get("BANDWIDTH") or "0"
            try:
                bandwidth = int(bw_raw)
            except ValueError:
                bandwidth = 0
            next_idx = idx + 1
            uri = ""
            while next_idx < len(lines):
                cand = lines[next_idx]
                if not cand or cand.startswith("#"):
                    next_idx += 1
                    continue
                uri = urljoin(base_url, cand)
                break
            if uri:
                variants.append(
                    {
                        "uri": uri,
                        "bandwidth": bandwidth,
                        "resolution": attrs.get("RESOLUTION", ""),
                        "codecs": attrs.get("CODECS", ""),
                        "audio": attrs.get("AUDIO", ""),
                    }
                )
            idx = next_idx
        idx += 1

    return audio_tracks, variants


def select_streams_from_master(master_text: str, master_url: str) -> ResolvedHlsStreams:
    """Resolve both audio-efficient URL and lowest-bandwidth video URL (for optional snapshots)."""
    audio_tracks, variants = parse_master_m3u8(master_text, master_url)

    lowest_video_url: Optional[str] = None
    if variants:
        ranked_all = sorted(
            variants,
            key=lambda v: (v["bandwidth"] if v["bandwidth"] > 0 else 10**12),
        )
        lowest_video_url = str(ranked_all[0]["uri"])

    if audio_tracks:
        default_audio = [t for t in audio_tracks if t.get("default")]
        chosen = default_audio[0] if default_audio else audio_tracks[0]
        return ResolvedHlsStreams(
            audio_url=str(chosen["uri"]),
            video_url=lowest_video_url or master_url,
        )

    if variants:
        with_audio_codec = [
            v
            for v in variants
            if "mp4a" in v.get("codecs", "").lower()
            or "opus" in v.get("codecs", "").lower()
            or not v.get("codecs")
        ]
        pool = with_audio_codec or variants
        ranked = sorted(
            pool,
            key=lambda v: (v["bandwidth"] if v["bandwidth"] > 0 else 10**12),
        )
        chosen_url = str(ranked[0]["uri"])
        return ResolvedHlsStreams(
            audio_url=chosen_url,
            video_url=lowest_video_url or chosen_url,
        )

    return ResolvedHlsStreams(audio_url=master_url, video_url=master_url)


def select_audio_efficient_variant(master_text: str, master_url: str) -> str:
    """Select audio-only rendition if present, else lowest-bandwidth variant with audio."""
    return select_streams_from_master(master_text, master_url).audio_url


async def resolve_hls_streams(
    session: Any,
    playback_json: Optional[Dict[str, Any]],
    headers: Dict[str, str],
) -> Optional[ResolvedHlsStreams]:
    """Resolve both audio and low-bandwidth video HLS playlist URLs."""
    candidates = extract_hls_master_urls(playback_json)
    for master_url in candidates:
        try:
            async with session.get(master_url, headers=headers) as resp:
                if resp.status != 200:
                    continue
                body = await resp.text(encoding="utf-8", errors="ignore")
                if "#EXTM3U" not in body:
                    continue
                return select_streams_from_master(body, master_url)
        except Exception:
            continue
    if candidates:
        return ResolvedHlsStreams(audio_url=candidates[0], video_url=candidates[0])
    return None


async def resolve_hls_stream_url(
    session: Any,
    playback_json: Optional[Dict[str, Any]],
    headers: Dict[str, str],
) -> Optional[str]:
    """Resolve the best low-bandwidth HLS playlist URL for audio transcription."""
    resolved = await resolve_hls_streams(session, playback_json, headers)
    return resolved.audio_url if resolved is not None else None
