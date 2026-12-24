"""CHZZK live WebSocket chat collector, donation parser, and CPM spike detector."""

from __future__ import annotations

import asyncio
import collections
import contextlib
import json
import logging
import re
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Callable, Deque, Dict, List, Optional

import aiohttp

from chzzk_script_maker.chzzk_api import USER_AGENT, fetch_chat_access_token
from chzzk_script_maker.script_writer import BroadcastScriptWriter, format_hms

logger = logging.getLogger("chzzk-script-maker")

CMD_PING = 0
CMD_CONNECT = 100
CMD_PONG = 10000
CMD_CONNECT_ACK = 10100
CMD_CHAT = 93101
CMD_DONATION = 93102

_EMOTE_TAG_RE = re.compile(r"\{:[^:]+:\}")
_LAUGH_ONLY_RE = re.compile(r"^[ㅋㅎㅠㅜㅇㄷㄱㄴㅅㅈㅂㅁㄹㅊㅍㅌㅏㅓㅗㅓㅡㅣ?!.~,\s0-9]+$")
_TOKEN_RE = re.compile(r"[가-힣a-zA-Z0-9]+")

_SHORT_LOW_INFO = {
    "ㅎㅇ", "하이", "ㅇㅇ", "ㄴㅇㅅ", "ㄱㄱ", "굿", "와", "헐", "오", "아",
    "응", "네", "예", "아니", "진짜", "대박", "gg", "lol", "nice", "wp",
}

_INFO_KEYWORDS = (
    "노래", "제목", "곡", "브금", "bgm", "가수", "신곡",
    "게임", "영도", "합방", "시작", "엔딩", "클리어", "드디어",
    "스토리", "보스", "패치", "랭크", "승급", "카테고리", "방제",
    "공지", "휴방", "몇시", "언제", "어디", "누구",
)

_STOPWORDS = {
    "그", "이", "저", "거", "것", "수", "좀", "잘", "다", "더",
    "안", "못", "왜", "뭐", "야", "아", "오", "음", "어", "그냥",
    "진짜", "오늘", "지금", "너무", "완전",
}


@dataclass
class ChatMessage:
    wall_dt: datetime
    elapsed_s: float
    msg_type: str  # chat, donation, video_donation, mission, subscription, system
    nickname: str
    role: str  # streamer, manager, user
    text: str
    pay_amount: int = 0
    donation_type: str = ""
    extra_title: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return {
            "wall_time": self.wall_dt.strftime("%H:%M:%S"),
            "wall_iso": self.wall_dt.isoformat(timespec="seconds"),
            "elapsed_s": round(self.elapsed_s, 2),
            "elapsed_hms": format_hms(self.elapsed_s),
            "msg_type": self.msg_type,
            "nickname": self.nickname,
            "role": self.role,
            "text": self.text,
            "pay_amount": self.pay_amount,
            "donation_type": self.donation_type,
            "extra_title": self.extra_title,
        }


@dataclass
class ChatSpikeEvent:
    wall_dt: datetime
    elapsed_s: float
    count_30s: int
    cpm: int
    ratio: float
    top_keywords: List[str] = field(default_factory=list)
    samples: List[str] = field(default_factory=list)

    def to_payload(self) -> Dict[str, Any]:
        return {
            "count_30s": self.count_30s,
            "cpm": self.cpm,
            "ratio": round(self.ratio, 2),
            "top_keywords": self.top_keywords,
            "samples": self.samples,
        }


def chat_ws_url_for_channel(chat_channel_id: str) -> str:
    server_id = abs(sum(ord(ch) for ch in (chat_channel_id or ""))) % 9 + 1
    return f"wss://kr-ss{server_id}.chat.naver.com/chat"


def _safe_json_loads(raw: Any) -> Dict[str, Any]:
    if isinstance(raw, dict):
        return raw
    if isinstance(raw, str) and raw.strip():
        try:
            parsed = json.loads(raw)
            if isinstance(parsed, dict):
                return parsed
        except json.JSONDecodeError:
            return {}
    return {}


def _detect_role(profile: Dict[str, Any]) -> str:
    role_code = str(profile.get("userRoleCode") or "").lower()
    if role_code == "streamer":
        return "streamer"
    if "manager" in role_code:
        return "manager"
    return "user"


def is_low_info_chat(text: str) -> bool:
    """Return True if text is pure emotes, laugh bursts, or ultra-short reactions."""
    cleaned = _EMOTE_TAG_RE.sub("", text or "").strip()
    if not cleaned:
        return True
    compact = re.sub(r"\s+", "", cleaned).lower()
    if len(compact) <= 2 and compact in _SHORT_LOW_INFO:
        return True
    if compact in _SHORT_LOW_INFO:
        return True
    if _LAUGH_ONLY_RE.fullmatch(cleaned):
        return True
    if len(compact) <= 1:
        return True
    return False


def score_chat_informativeness(record: Dict[str, Any]) -> float:
    """Score a chat dict for inclusion in LLM digest.md."""
    msg_type = str(record.get("msg_type") or "chat")
    role = str(record.get("role") or "user")
    text = _EMOTE_TAG_RE.sub("", str(record.get("text") or "")).strip()
    if not text:
        return 0.0

    score = 0.0
    if msg_type in {"donation", "video_donation", "mission"}:
        score += 100.0
    elif role == "streamer":
        score += 80.0
    elif role == "manager":
        score += 60.0

    if is_low_info_chat(text) and score == 0.0:
        return 0.0

    lowered = text.lower()
    for kw in _INFO_KEYWORDS:
        if kw in lowered:
            score += 4.0

    if "?" in text:
        score += 2.5
    if any(ch.isdigit() for ch in text):
        score += 1.0

    length = len(text)
    if 8 <= length <= 80:
        score += 2.5
    elif 5 <= length < 8:
        score += 1.2
    elif length > 80:
        score += 1.0

    words = text.split()
    if len(words) >= 3:
        score += 1.5
    return score


def extract_top_keywords(texts: List[str], limit: int = 5) -> List[str]:
    counts: collections.Counter[str] = collections.Counter()
    for raw in texts:
        cleaned = _EMOTE_TAG_RE.sub(" ", raw or "")
        for tok in _TOKEN_RE.findall(cleaned):
            if len(tok) < 2:
                continue
            low = tok.lower()
            if low in _STOPWORDS:
                continue
            if re.fullmatch(r"[ㅋㅎㅠㅜ]+", tok):
                # Normalize long laugh bursts
                key = tok[:3]
                counts[key] += 1
            else:
                counts[tok] += 1
    return [f"{word}({cnt})" for word, cnt in counts.most_common(limit)]


def parse_chat_packet(packet: Dict[str, Any], open_datetime: datetime) -> List[ChatMessage]:
    """Parse a CHZZK WebSocket chat/donation frame (cmd 93101 / 93102)."""
    if not isinstance(packet, dict):
        return []
    cmd = packet.get("cmd")
    if cmd not in (CMD_CHAT, CMD_DONATION):
        return []

    raw_bdy = packet.get("bdy")
    items: List[Any]
    if isinstance(raw_bdy, list):
        items = raw_bdy
    elif isinstance(raw_bdy, dict) and isinstance(raw_bdy.get("messageList"), list):
        items = raw_bdy["messageList"]
    else:
        return []

    parsed: List[ChatMessage] = []
    for item in items:
        if not isinstance(item, dict):
            continue
        profile = _safe_json_loads(item.get("profile"))
        extras = _safe_json_loads(item.get("extras"))

        nickname = str(profile.get("nickname") or "익명").strip()[:40]
        role = _detect_role(profile)
        text = str(item.get("msg") if "msg" in item else item.get("content") or "").strip()

        ts_ms = item.get("msgTime") or item.get("time") or item.get("ctime")
        if isinstance(ts_ms, (int, float)) and ts_ms > 1_000_000_000:
            wall_dt = datetime.fromtimestamp(float(ts_ms) / 1000.0)
        else:
            wall_dt = datetime.now()
        elapsed_s = max(0.0, (wall_dt - open_datetime).total_seconds())

        type_code = item.get("msgTypeCode") or item.get("messageTypeCode") or 1
        try:
            type_code_int = int(type_code)
        except (TypeError, ValueError):
            type_code_int = 1

        pay_amount_raw = extras.get("payAmount") or 0
        try:
            pay_amount = max(0, int(pay_amount_raw))
        except (TypeError, ValueError):
            pay_amount = 0

        donation_type = str(extras.get("donationType") or "").strip().upper()
        extra_title = str(
            extras.get("videoTitle")
            or extras.get("clipTitle")
            or extras.get("missionText")
            or ""
        ).strip()[:120]

        if cmd == CMD_DONATION or type_code_int == 10 or pay_amount > 0:
            if donation_type == "VIDEO" or extras.get("videoTitle") or extras.get("clipTitle"):
                msg_type = "video_donation"
            elif donation_type == "MISSION" or extras.get("missionText"):
                msg_type = "mission"
            else:
                msg_type = "donation"
        elif type_code_int == 11:
            msg_type = "subscription"
        elif type_code_int == 30:
            msg_type = "system"
        else:
            msg_type = "chat"

        if not text and not extra_title and msg_type == "chat":
            continue

        parsed.append(
            ChatMessage(
                wall_dt=wall_dt,
                elapsed_s=elapsed_s,
                msg_type=msg_type,
                nickname=nickname,
                role=role,
                text=text,
                pay_amount=pay_amount,
                donation_type=donation_type,
                extra_title=extra_title,
            )
        )
    return parsed


class ChatSpikeDetector:
    """Detects 30-second chat-rate (CPM) spikes against a rolling baseline."""

    def __init__(
        self,
        bucket_sec: float = 30.0,
        multiplier: float = 2.8,
        min_msgs_30s: int = 25,
        cooldown_sec: float = 60.0,
    ) -> None:
        self.bucket_sec = max(10.0, float(bucket_sec))
        self.multiplier = max(1.5, float(multiplier))
        self.min_msgs_30s = max(5, int(min_msgs_30s))
        self.cooldown_sec = max(20.0, float(cooldown_sec))

        self._history_counts: Deque[int] = collections.deque(maxlen=30)
        self._cur_bucket_idx: Optional[int] = None
        self._cur_count: int = 0
        self._cur_texts: List[str] = []
        self._cur_scored_samples: List[tuple[float, str]] = []
        self._cur_wall_dt: Optional[datetime] = None
        self._cur_elapsed_s: float = 0.0
        self._last_spike_elapsed_s: float = -10_000.0

    def _baseline(self) -> float:
        if not self._history_counts:
            return float(self.min_msgs_30s) / max(1.5, self.multiplier)
        avg = sum(self._history_counts) / len(self._history_counts)
        return max(3.0, avg)

    def _build_spike(self) -> Optional[ChatSpikeEvent]:
        baseline = self._baseline()
        threshold = max(float(self.min_msgs_30s), baseline * self.multiplier)
        if self._cur_count < threshold:
            return None
        if (self._cur_elapsed_s - self._last_spike_elapsed_s) < self.cooldown_sec:
            return None
        self._last_spike_elapsed_s = self._cur_elapsed_s
        ratio = self._cur_count / baseline
        cpm = int(round(self._cur_count * (60.0 / self.bucket_sec)))
        top_samples = [
            txt for _, txt in sorted(self._cur_scored_samples, key=lambda x: -x[0])[:3]
        ]
        return ChatSpikeEvent(
            wall_dt=self._cur_wall_dt or datetime.now(),
            elapsed_s=self._cur_elapsed_s,
            count_30s=self._cur_count,
            cpm=cpm,
            ratio=ratio,
            top_keywords=extract_top_keywords(self._cur_texts, limit=5),
            samples=top_samples,
        )

    def feed(self, msg: ChatMessage) -> Optional[ChatSpikeEvent]:
        bucket_idx = int(msg.elapsed_s // self.bucket_sec)
        emitted: Optional[ChatSpikeEvent] = None

        if self._cur_bucket_idx is not None and bucket_idx > self._cur_bucket_idx:
            # Finalize previous bucket if it spiked right at the end
            emitted = self._build_spike()
            self._history_counts.append(self._cur_count)
            self._cur_count = 0
            self._cur_texts.clear()
            self._cur_scored_samples.clear()

        self._cur_bucket_idx = bucket_idx
        self._cur_count += 1
        self._cur_wall_dt = msg.wall_dt
        self._cur_elapsed_s = bucket_idx * self.bucket_sec
        if msg.text:
            self._cur_texts.append(msg.text)
            sc = score_chat_informativeness(msg.to_dict())
            if sc > 0:
                short = msg.text[:60]
                if not any(s == short for _, s in self._cur_scored_samples):
                    self._cur_scored_samples.append((sc, short))
                    self._cur_scored_samples.sort(key=lambda x: -x[0])
                    if len(self._cur_scored_samples) > 10:
                        self._cur_scored_samples.pop()

        # Also emit live inside the current bucket once threshold is crossed
        if emitted is None:
            emitted = self._build_spike()
        return emitted


class ChzzkChatCollector:
    """Isolated async WebSocket client collecting chat, donations, and spike events."""

    def __init__(
        self,
        http_session: aiohttp.ClientSession,
        chat_channel_id: str,
        writer: BroadcastScriptWriter,
        cookies: Optional[Dict[str, Any]] = None,
        chat_config: Optional[Dict[str, Any]] = None,
        on_chat_count: Optional[Callable[[int, int], None]] = None,
        on_spike: Optional[Callable[[ChatSpikeEvent], None]] = None,
    ) -> None:
        self.http_session = http_session
        self.chat_channel_id = chat_channel_id
        self.writer = writer
        self.cookies = cookies or {}
        cfg = chat_config or {}
        self.save_raw_chat = bool(cfg.get("save_raw_chat", True))
        self.on_chat_count = on_chat_count
        self.on_spike = on_spike
        self.chat_count = 0
        self.donation_count = 0
        self.spike_detector = ChatSpikeDetector(
            bucket_sec=30.0,
            multiplier=float(cfg.get("spike_multiplier", 2.8)),
            min_msgs_30s=int(cfg.get("spike_min_msgs_30s", 25)),
        )
        self._stop_event = asyncio.Event()

    def stop(self) -> None:
        self._stop_event.set()

    async def _heartbeat_loop(self, ws: aiohttp.ClientWebSocketResponse) -> None:
        while not self._stop_event.is_set() and not ws.closed:
            try:
                await asyncio.wait_for(self._stop_event.wait(), timeout=20.0)
                return
            except asyncio.TimeoutError:
                pass
            try:
                await ws.send_json({"ver": "3", "cmd": CMD_PING})
            except Exception:
                return

    async def run(self) -> None:
        backoff = 2.0
        while not self._stop_event.is_set():
            try:
                token = await fetch_chat_access_token(
                    self.http_session, self.chat_channel_id, cookies=self.cookies
                )
                if not token:
                    logger.debug("채팅 access token 발급 실패 (%s), 재시도 대기", self.chat_channel_id)
                    await asyncio.wait_for(self._stop_event.wait(), timeout=min(30.0, backoff))
                    backoff = min(30.0, backoff * 1.8)
                    continue

                ws_url = chat_ws_url_for_channel(self.chat_channel_id)
                headers = {
                    "Origin": "https://chzzk.naver.com",
                    "User-Agent": USER_AGENT,
                }
                async with self.http_session.ws_connect(
                    ws_url, headers=headers, heartbeat=25.0, max_msg_size=4 * 1024 * 1024
                ) as ws:
                    connect_pkt = {
                        "ver": "3",
                        "cmd": CMD_CONNECT,
                        "svcid": "game",
                        "cid": self.chat_channel_id,
                        "bdy": {
                            "uid": None,
                            "devType": 2001,
                            "accTkn": token,
                            "auth": "READ",
                        },
                        "tid": 1,
                    }
                    await ws.send_json(connect_pkt)
                    backoff = 2.0
                    hb_task = asyncio.create_task(self._heartbeat_loop(ws))
                    try:
                        async for ws_msg in ws:
                            if self._stop_event.is_set():
                                break
                            if ws_msg.type != aiohttp.WSMsgType.TEXT:
                                continue
                            try:
                                packet = json.loads(ws_msg.data)
                            except json.JSONDecodeError:
                                continue

                            cmd = packet.get("cmd")
                            if cmd == CMD_PING:
                                await ws.send_json({"ver": "3", "cmd": CMD_PONG})
                                continue
                            if cmd == CMD_CONNECT_ACK:
                                continue

                            messages = parse_chat_packet(packet, self.writer.open_datetime)
                            for chat_msg in messages:
                                await self._handle_message(chat_msg)
                    finally:
                        hb_task.cancel()
                        with contextlib.suppress(asyncio.CancelledError):
                            await hb_task
            except asyncio.TimeoutError:
                continue
            except asyncio.CancelledError:
                return
            except Exception as err:
                logger.debug("채팅 WebSocket 오류 (%s): %s", self.chat_channel_id, type(err).__name__)
                try:
                    await asyncio.wait_for(self._stop_event.wait(), timeout=backoff)
                    return
                except asyncio.TimeoutError:
                    backoff = min(30.0, backoff * 1.8)

    async def _handle_message(self, msg: ChatMessage) -> None:
        self.chat_count += 1
        rec = msg.to_dict()
        if self.save_raw_chat:
            await asyncio.to_thread(self.writer.append_chat_raw, rec)

        if msg.msg_type in {"donation", "video_donation", "mission"}:
            self.donation_count += 1
            await asyncio.to_thread(
                self.writer.append_event,
                msg.msg_type,
                msg.wall_dt,
                {
                    "nickname": msg.nickname,
                    "role": msg.role,
                    "text": msg.text,
                    "pay_amount": msg.pay_amount,
                    "donation_type": msg.donation_type,
                    "extra_title": msg.extra_title,
                },
            )
        elif msg.role in {"streamer", "manager"} and msg.text:
            await asyncio.to_thread(
                self.writer.append_event,
                "important_chat",
                msg.wall_dt,
                {
                    "nickname": msg.nickname,
                    "role": msg.role,
                    "text": msg.text,
                },
            )

        spike = self.spike_detector.feed(msg)
        if spike is not None:
            await asyncio.to_thread(
                self.writer.append_event,
                "chat_spike",
                spike.wall_dt,
                spike.to_payload(),
            )
            if self.on_spike is not None:
                self.on_spike(spike)

        if self.on_chat_count is not None:
            self.on_chat_count(self.chat_count, self.donation_count)
