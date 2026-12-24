"""CHZZK public/authenticated API client and channel URL/ID parser."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple
from urllib.error import HTTPError, URLError
from urllib.parse import unquote, urlencode, urlparse
from urllib.request import Request, urlopen

from chzzk_script_maker.config_store import (
    AUTH_COOKIE_NAMES,
    CONTROL_CHARS_RE,
    SAFE_CHANNEL_ID_RE,
    sanitize_cookie,
)

USER_AGENT = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
    "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/126.0.0.0 Safari/537.36"
)
CHZZK_CHANNEL_SEARCH_URL = "https://api.chzzk.naver.com/service/v1/search/channels"
CHZZK_CHANNEL_DETAIL_URL = "https://api.chzzk.naver.com/service/v1/channels/{channel_id}"
CHZZK_LIVE_DETAIL_URL = "https://api.chzzk.naver.com/service/{ver}/channels/{channel_id}/live-detail"
CHAT_ACCESS_TOKEN_URL = "https://comm-api.game.naver.com/nng_main/v1/chats/access-token"
API_TIMEOUT_SECONDS = 10

_SCHEME_RE = re.compile(r"^[a-zA-Z][a-zA-Z0-9+.-]*://")
_RESERVED_PATHS = {
    "live",
    "lives",
    "category",
    "categories",
    "following",
    "clips",
    "video",
    "search",
    "ranking",
    "lounges",
    "settings",
    "discover",
}


@dataclass
class LiveDetailResult:
    status: str  # OPEN, CLOSE, BLOCK, MEMBER_ONLY_AUTH_REQUIRED, MEMBER_ONLY_ACCESS_REQUIRED, ADULT_AUTH_REQUIRED, ERROR
    channel_id: str
    live_id: Optional[int] = None
    streamer_name: str = ""
    title: str = ""
    category: str = ""
    open_date: str = ""
    adult: bool = False
    membership_benefit_type: str = ""
    playback_json: Optional[Dict[str, Any]] = None
    chat_channel_id: str = ""
    tags: List[str] = field(default_factory=list)
    concurrent_user_count: int = 0
    error: str = ""


def has_auth_cookies(cookies: Optional[Dict[str, Any]]) -> bool:
    if not isinstance(cookies, dict):
        return False
    return all(bool(sanitize_cookie(cookies.get(name, ""))) for name in AUTH_COOKIE_NAMES)


def build_chzzk_headers(
    cookies: Optional[Dict[str, Any]] = None,
    channel_id: str = "",
) -> Dict[str, str]:
    referer = (
        f"https://chzzk.naver.com/live/{channel_id}"
        if channel_id
        else "https://chzzk.naver.com/"
    )
    headers: Dict[str, str] = {
        "User-Agent": USER_AGENT,
        "Accept": "application/json",
        "Accept-Language": "ko-KR,ko;q=0.9,en-US;q=0.8",
        "Origin": "https://chzzk.naver.com",
        "Referer": referer,
    }
    if isinstance(cookies, dict):
        pairs = []
        for name in AUTH_COOKIE_NAMES:
            val = sanitize_cookie(cookies.get(name, ""))
            if val:
                pairs.append(f"{name}={val}")
        if pairs:
            headers["Cookie"] = "; ".join(pairs)
    return headers


def redact_headers(headers: Optional[Dict[str, str]]) -> Dict[str, str]:
    """Return a copy of headers safe for logging (Cookie/Authorization redacted)."""
    if not headers:
        return {}
    redacted: Dict[str, str] = {}
    for k, v in headers.items():
        if k.lower() in {"cookie", "authorization", "set-cookie"}:
            redacted[k] = "<redacted>"
        else:
            redacted[k] = v
    return redacted


def parse_chzzk_channel_input(raw_text: str) -> Optional[str]:
    """Parse a CHZZK URL (live or channel page) or raw channel ID."""
    text = CONTROL_CHARS_RE.sub("", str(raw_text or "")).strip()
    if not text:
        return None

    looks_like_url = (
        bool(_SCHEME_RE.match(text))
        or "chzzk.naver.com" in text.lower()
        or "/" in text
    )
    if looks_like_url:
        url_text = text if _SCHEME_RE.match(text) else f"https://{text}"
        try:
            parsed = urlparse(url_text)
        except ValueError:
            return None
        if parsed.scheme not in {"http", "https"}:
            return None
        host = (parsed.hostname or "").lower()
        if host not in {"chzzk.naver.com", "m.chzzk.naver.com"}:
            return None
        segments = [
            unquote(seg).strip() for seg in parsed.path.split("/") if seg.strip()
        ]
        if not segments:
            return None
        if len(segments) >= 2 and segments[0].lower() == "live":
            candidate = segments[1]
        elif segments[0].lower() in _RESERVED_PATHS:
            return None
        else:
            candidate = segments[0]
        if SAFE_CHANNEL_ID_RE.fullmatch(candidate):
            return candidate
        return None

    candidate = text.lstrip("@")
    if SAFE_CHANNEL_ID_RE.fullmatch(candidate) and candidate.lower() not in _RESERVED_PATHS:
        # Must look like a hex/alphanumeric CHZZK ID (at least 8 chars to avoid accidental words)
        if re.fullmatch(r"[0-9a-fA-F]{32}", candidate) or (
            len(candidate) >= 8 and re.fullmatch(r"[A-Za-z0-9_-]{8,128}", candidate)
        ):
            return candidate
    return None


def _sync_request_json(
    url: str,
    params: Optional[Dict[str, Any]] = None,
    cookies: Optional[Dict[str, Any]] = None,
) -> Tuple[Optional[Dict[str, Any]], Optional[str]]:
    if params:
        url = f"{url}?{urlencode(params)}"
    req = Request(url, headers=build_chzzk_headers(cookies))
    try:
        with urlopen(req, timeout=API_TIMEOUT_SECONDS) as resp:
            data = resp.read(2 * 1024 * 1024 + 1)
            if len(data) > 2 * 1024 * 1024:
                return None, "API 응답 크기가 너무 큽니다."
            payload = json.loads(data.decode("utf-8"))
    except (HTTPError, URLError, TimeoutError, OSError, UnicodeError, json.JSONDecodeError) as err:
        msg = str(err).strip().splitlines()[0] if str(err).strip() else type(err).__name__
        return None, msg

    if not isinstance(payload, dict) or payload.get("code") != 200:
        msg = payload.get("message") if isinstance(payload, dict) else None
        return None, str(msg or "유효하지 않은 API 응답입니다.")

    content = payload.get("content")
    if not isinstance(content, dict):
        return None, "API 응답에 content가 없습니다."
    return content, None


def search_chzzk_channels(
    keyword: str,
    limit: int = 20,
    cookies: Optional[Dict[str, Any]] = None,
) -> Tuple[List[Dict[str, Any]], Optional[str]]:
    kw = (keyword or "").strip()
    if not kw:
        return [], "검색어를 입력해 주세요."
    content, error = _sync_request_json(
        CHZZK_CHANNEL_SEARCH_URL,
        params={
            "keyword": kw,
            "offset": 0,
            "size": max(1, min(50, int(limit))),
            "withFirstChannelContent": "false",
        },
        cookies=cookies,
    )
    if error or content is None:
        return [], error or "검색 실패"

    data = content.get("data")
    if not isinstance(data, list):
        return [], "유효하지 않은 검색 응답입니다."

    results: List[Dict[str, Any]] = []
    seen = set()
    for item in data:
        if not isinstance(item, dict):
            continue
        channel = item.get("channel")
        if not isinstance(channel, dict):
            continue
        channel_id = CONTROL_CHARS_RE.sub("", str(channel.get("channelId", ""))).strip()
        name = CONTROL_CHARS_RE.sub("", str(channel.get("channelName", ""))).strip()
        if not SAFE_CHANNEL_ID_RE.fullmatch(channel_id) or not name or channel_id in seen:
            continue
        seen.add(channel_id)
        results.append(
            {
                "id": channel_id,
                "name": name,
                "follower_count": int(channel.get("followerCount") or 0),
                "open_live": bool(channel.get("openLive", False)),
            }
        )
    return results, None


def fetch_chzzk_channel(
    channel_id: str,
    cookies: Optional[Dict[str, Any]] = None,
) -> Tuple[Optional[Dict[str, Any]], Optional[str]]:
    if not SAFE_CHANNEL_ID_RE.fullmatch(channel_id or ""):
        return None, "유효하지 않은 채널 ID 형식입니다."
    content, error = _sync_request_json(
        CHZZK_CHANNEL_DETAIL_URL.format(channel_id=channel_id),
        cookies=cookies,
    )
    if error or content is None:
        return None, error or "채널 정보 조회 실패"

    returned_id = CONTROL_CHARS_RE.sub("", str(content.get("channelId", ""))).strip()
    name = CONTROL_CHARS_RE.sub("", str(content.get("channelName", ""))).strip()
    if not returned_id or not name:
        return None, "API에서 올바른 채널 정보를 받지 못했습니다."
    return {
        "id": returned_id,
        "name": name,
        "follower_count": int(content.get("followerCount") or 0),
        "open_live": bool(content.get("openLive", False)),
    }, None


def parse_live_detail_content(
    channel_id: str,
    content: Optional[Dict[str, Any]],
    cookies: Optional[Dict[str, Any]] = None,
) -> LiveDetailResult:
    if not isinstance(content, dict) or not content:
        return LiveDetailResult(status="CLOSE", channel_id=channel_id)

    status = str(content.get("status") or "").strip().upper() or "CLOSE"
    channel_info = content.get("channel") if isinstance(content.get("channel"), dict) else {}
    streamer_name = CONTROL_CHARS_RE.sub("", str(channel_info.get("channelName") or "")).strip()
    title = CONTROL_CHARS_RE.sub("", str(content.get("liveTitle") or "")).strip()
    category = CONTROL_CHARS_RE.sub(
        "", str(content.get("liveCategoryValue") or content.get("liveCategory") or "")
    ).strip()
    open_date = CONTROL_CHARS_RE.sub("", str(content.get("openDate") or "")).strip()
    adult = bool(content.get("adult", False))
    membership = str(content.get("membershipBenefitType") or "").strip().upper()
    live_id_raw = content.get("liveId")
    live_id = int(live_id_raw) if isinstance(live_id_raw, int) else None
    chat_channel_id = CONTROL_CHARS_RE.sub("", str(content.get("chatChannelId") or "")).strip()

    raw_tags = content.get("tags")
    tags: List[str] = []
    if isinstance(raw_tags, list):
        for t in raw_tags:
            cleaned_tag = CONTROL_CHARS_RE.sub("", str(t or "")).strip()
            if cleaned_tag and cleaned_tag not in tags:
                tags.append(cleaned_tag[:40])
            if len(tags) >= 20:
                break

    viewers_raw = content.get("concurrentUserCount")
    try:
        concurrent_user_count = max(0, int(viewers_raw or 0))
    except (TypeError, ValueError):
        concurrent_user_count = 0

    playback_raw = content.get("livePlaybackJson")
    playback_json: Optional[Dict[str, Any]] = None
    if isinstance(playback_raw, str) and playback_raw.strip():
        try:
            parsed = json.loads(playback_raw)
            if isinstance(parsed, dict):
                playback_json = parsed
        except json.JSONDecodeError:
            playback_json = None
    elif isinstance(playback_raw, dict):
        playback_json = playback_raw

    if status == "OPEN":
        if membership == "MEMBER_ONLY" and not has_auth_cookies(cookies):
            return LiveDetailResult(
                status="MEMBER_ONLY_AUTH_REQUIRED",
                channel_id=channel_id,
                live_id=live_id,
                streamer_name=streamer_name,
                title=title,
                category=category,
                open_date=open_date,
                adult=adult,
                membership_benefit_type=membership,
                chat_channel_id=chat_channel_id,
                tags=tags,
                concurrent_user_count=concurrent_user_count,
            )
        if membership == "MEMBER_ONLY" and playback_json is None:
            return LiveDetailResult(
                status="MEMBER_ONLY_ACCESS_REQUIRED",
                channel_id=channel_id,
                live_id=live_id,
                streamer_name=streamer_name,
                title=title,
                category=category,
                open_date=open_date,
                adult=adult,
                membership_benefit_type=membership,
                chat_channel_id=chat_channel_id,
                tags=tags,
                concurrent_user_count=concurrent_user_count,
            )
        if adult and playback_json is None:
            return LiveDetailResult(
                status="ADULT_AUTH_REQUIRED",
                channel_id=channel_id,
                live_id=live_id,
                streamer_name=streamer_name,
                title=title,
                category=category,
                open_date=open_date,
                adult=adult,
                membership_benefit_type=membership,
                chat_channel_id=chat_channel_id,
                tags=tags,
                concurrent_user_count=concurrent_user_count,
            )

    return LiveDetailResult(
        status=status,
        channel_id=channel_id,
        live_id=live_id,
        streamer_name=streamer_name,
        title=title,
        category=category,
        open_date=open_date,
        adult=adult,
        membership_benefit_type=membership,
        playback_json=playback_json,
        chat_channel_id=chat_channel_id,
        tags=tags,
        concurrent_user_count=concurrent_user_count,
    )


async def fetch_live_detail(
    session: Any,
    channel_id: str,
    cookies: Optional[Dict[str, Any]] = None,
) -> LiveDetailResult:
    """Query CHZZK live-detail trying v3 -> v2 -> v1 with graceful fallback."""
    headers = build_chzzk_headers(cookies=cookies, channel_id=channel_id)
    last_error = ""

    for ver in ("v3", "v2", "v1"):
        url = CHZZK_LIVE_DETAIL_URL.format(ver=ver, channel_id=channel_id)
        try:
            async with session.get(url, headers=headers) as resp:
                if resp.status == 404:
                    return LiveDetailResult(status="CLOSE", channel_id=channel_id)
                if resp.status != 200:
                    last_error = f"HTTP {resp.status} ({ver})"
                    continue
                payload = await resp.json(content_type=None)
        except Exception as err:
            last_error = f"{type(err).__name__} ({ver})"
            continue

        if not isinstance(payload, dict) or payload.get("code") != 200:
            last_error = str(payload.get("message") if isinstance(payload, dict) else "invalid payload")
            continue

        content = payload.get("content")
        return parse_live_detail_content(channel_id, content, cookies=cookies)

    return LiveDetailResult(status="ERROR", channel_id=channel_id, error=last_error or "live-detail failed")


async def fetch_chat_access_token(
    session: Any,
    chat_channel_id: str,
    cookies: Optional[Dict[str, Any]] = None,
) -> Optional[str]:
    """Fetch a read-only CHZZK chat access token for the given chatChannelId."""
    cid = (chat_channel_id or "").strip()
    if not cid:
        return None
    url = f"{CHAT_ACCESS_TOKEN_URL}?{urlencode({'channelId': cid, 'chatType': 'STREAMING'})}"
    headers = build_chzzk_headers(cookies=cookies)
    try:
        async with session.get(url, headers=headers) as resp:
            if resp.status != 200:
                return None
            payload = await resp.json(content_type=None)
    except Exception:
        return None
    if not isinstance(payload, dict) or payload.get("code") != 200:
        return None
    content = payload.get("content")
    if not isinstance(content, dict):
        return None
    token = str(content.get("accessToken") or "").strip()
    return token or None
