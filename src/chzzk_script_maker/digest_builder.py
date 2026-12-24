"""Build LLM-ready broadcast digest.md and prompt_timeline.md from events/chat logs."""

from __future__ import annotations

import collections
import json
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from chzzk_script_maker.chat_collector import (
    extract_top_keywords,
    is_low_info_chat,
    score_chat_informativeness,
)
from chzzk_script_maker.script_writer import format_hms

_FALLBACK_TXT_RE = re.compile(r"^(\d{2}:\d{2}:\d{2})-(\d{2}:\d{2}:\d{2})-(.+)$")


def _hms_to_seconds(hms: str) -> float:
    parts = hms.split(":")
    if len(parts) != 3:
        return 0.0
    try:
        return int(parts[0]) * 3600 + int(parts[1]) * 60 + int(parts[2])
    except ValueError:
        return 0.0


def _format_duration_ko(seconds: float) -> str:
    total = max(0, int(round(seconds)))
    h, rem = divmod(total, 3600)
    m, s = divmod(rem, 60)
    if h > 0:
        return f"{h}시간 {m}분 {s}초"
    if m > 0:
        return f"{m}분 {s}초"
    return f"{s}초"


def _load_jsonl(path: Path) -> List[Dict[str, Any]]:
    if not path.is_file():
        return []
    records: List[Dict[str, Any]] = []
    try:
        with open(path, "r", encoding="utf-8", errors="ignore") as f:
            for line in f:
                s = line.strip()
                if not s:
                    continue
                try:
                    obj = json.loads(s)
                    if isinstance(obj, dict):
                        records.append(obj)
                except json.JSONDecodeError:
                    continue
    except OSError:
        return []
    return records


def _load_fallback_subtitles(broadcast_dir: Path) -> List[Dict[str, Any]]:
    txt_files = sorted(broadcast_dir.glob("*.txt"))
    if not txt_files:
        return []
    events: List[Dict[str, Any]] = []
    try:
        for line in txt_files[0].read_text(encoding="utf-8", errors="ignore").splitlines():
            m = _FALLBACK_TXT_RE.match(line.strip())
            if not m:
                continue
            elapsed_s = _hms_to_seconds(m.group(2))
            events.append(
                {
                    "type": "subtitle",
                    "wall_time": m.group(1),
                    "elapsed_s": elapsed_s,
                    "elapsed_hms": m.group(2),
                    "text": m.group(3).strip(),
                }
            )
    except OSError:
        return []
    return events


def _select_digest_chats(
    chat_records: List[Dict[str, Any]],
    max_per_minute: int = 3,
) -> List[Dict[str, Any]]:
    """Select high-signal viewer chats per minute, excluding donations/streamer/manager dupes."""
    if max_per_minute <= 0 or not chat_records:
        return []

    buckets: Dict[int, List[Tuple[float, Dict[str, Any]]]] = collections.defaultdict(list)
    for rec in chat_records:
        msg_type = str(rec.get("msg_type") or "chat")
        role = str(rec.get("role") or "user")
        # Donations, missions, streamer/manager chats are already recorded in events.jsonl
        if msg_type in {"donation", "video_donation", "mission"}:
            continue
        if role in {"streamer", "manager"}:
            continue
        text = str(rec.get("text") or "").strip()
        if not text or is_low_info_chat(text):
            continue
        score = score_chat_informativeness(rec)
        if score <= 0.0:
            continue
        minute_idx = int(float(rec.get("elapsed_s") or 0.0) // 60)
        buckets[minute_idx].append((score, rec))

    selected: List[Dict[str, Any]] = []
    for minute_idx in sorted(buckets.keys()):
        candidates = sorted(buckets[minute_idx], key=lambda item: -item[0])
        seen_norm = set()
        picked = 0
        for _, rec in candidates:
            norm = re.sub(r"\s+", "", str(rec.get("text") or "").lower())
            if norm in seen_norm:
                continue
            seen_norm.add(norm)
            selected.append(rec)
            picked += 1
            if picked >= max_per_minute:
                break
    return selected


def _compute_offline_spikes(
    chat_records: List[Dict[str, Any]],
    multiplier: float = 2.8,
    min_msgs_30s: int = 25,
) -> List[Dict[str, Any]]:
    """Fallback spike detection directly from chat.jsonl when events lack chat_spike entries."""
    if not chat_records:
        return []
    bucket_msgs: Dict[int, List[Dict[str, Any]]] = collections.defaultdict(list)
    for rec in chat_records:
        b = int(float(rec.get("elapsed_s") or 0.0) // 30)
        bucket_msgs[b].append(rec)
    counts = [len(v) for v in bucket_msgs.values()]
    avg = max(3.0, sum(counts) / max(1, len(counts)))
    threshold = max(float(min_msgs_30s), avg * multiplier)

    spikes: List[Dict[str, Any]] = []
    for b in sorted(bucket_msgs.keys()):
        msgs = bucket_msgs[b]
        if len(msgs) < threshold:
            continue
        elapsed_s = b * 30.0
        texts = [str(m.get("text") or "") for m in msgs if m.get("text")]
        samples = [
            str(m.get("text") or "")[:60]
            for m in sorted(msgs, key=score_chat_informativeness, reverse=True)[:3]
            if not is_low_info_chat(str(m.get("text") or ""))
        ]
        spikes.append(
            {
                "type": "chat_spike",
                "elapsed_s": elapsed_s,
                "elapsed_hms": format_hms(elapsed_s),
                "count_30s": len(msgs),
                "cpm": len(msgs) * 2,
                "ratio": round(len(msgs) / avg, 2),
                "top_keywords": extract_top_keywords(texts, limit=5),
                "samples": samples,
            }
        )
    return spikes


def _format_timeline_line(ev: Dict[str, Any]) -> Optional[str]:
    hms = str(ev.get("elapsed_hms") or format_hms(float(ev.get("elapsed_s") or 0.0)))
    etype = str(ev.get("type") or "")

    if etype in {"meta_start", "meta_change"}:
        label = "시작" if etype == "meta_start" else "변경"
        parts = [f"[{hms}] [META] {label}"]
        cat = str(ev.get("category") or "").strip()
        prev_cat = str(ev.get("prev_category") or "").strip()
        title = str(ev.get("title") or "").strip()
        tags = ev.get("tags") if isinstance(ev.get("tags"), list) else []
        if etype == "meta_change" and prev_cat and cat and prev_cat != cat:
            parts.append(f"카테고리: {prev_cat} -> {cat}")
        elif cat:
            parts.append(f"카테고리: {cat}")
        if title:
            parts.append(f"방제: {title}")
        if tags:
            parts.append(f"태그: {', '.join(str(t) for t in tags[:10])}")
        return " | ".join(parts)

    if etype == "audio_state":
        kind = str(ev.get("kind") or "silence")
        dur = float(ev.get("duration_s") or 0.0)
        start_hms = str(ev.get("start_hms") or hms)
        end_hms = str(ev.get("end_hms") or hms)
        desc = "비음성(BGM/노래/영상)" if kind == "non_speech_audio" else "무음(자리비움/대기)"
        return f"[{hms}] [AUDIO] {desc} {_format_duration_ko(dur)} ({start_hms}~{end_hms})"

    if etype in {"donation", "video_donation", "mission"}:
        amount = int(ev.get("pay_amount") or 0)
        tag = "후원"
        if etype == "video_donation":
            tag = "후원·영도"
        elif etype == "mission":
            tag = "미션"
        amt_str = f" {amount:,}원" if amount > 0 else ""
        nick = str(ev.get("nickname") or "익명")
        text = str(ev.get("text") or "").strip()
        extra = str(ev.get("extra_title") or "").strip()
        body = text
        if extra and extra not in body:
            body = f"{body} (내용: {extra})" if body else f"(내용: {extra})"
        return f"[{hms}] [{tag}{amt_str}] {nick}: {body}"

    if etype == "important_chat":
        role = str(ev.get("role") or "user")
        role_label = "스트리머" if role == "streamer" else "매니저"
        nick = str(ev.get("nickname") or role_label)
        text = str(ev.get("text") or "").strip()
        return f"[{hms}] [{role_label}] {nick}: {text}"

    if etype == "chat_spike":
        ratio = float(ev.get("ratio") or 0.0)
        cpm = int(ev.get("cpm") or 0)
        kws = ev.get("top_keywords") if isinstance(ev.get("top_keywords"), list) else []
        samples = ev.get("samples") if isinstance(ev.get("samples"), list) else []
        parts = [f"[{hms}] [화력급증 {ratio:.1f}x | {cpm}채팅/분]"]
        if kws:
            parts.append("주요 반응: " + ", ".join(str(k) for k in kws[:5]))
        if samples:
            quoted = ", ".join(f'"{str(s)}"' for s in samples[:2] if s)
            if quoted:
                parts.append(f"대표 채팅: {quoted}")
        return " ".join(parts)

    if etype == "snapshot":
        rel = str(ev.get("path") or "")
        reason = str(ev.get("reason") or "")
        note = str(ev.get("note") or "").strip()
        detail = f" ({note})" if note else (f" ({reason})" if reason else "")
        return f"[{hms}] [SNAPSHOT] {rel}{detail}"

    if etype == "digest_chat":
        nick = str(ev.get("nickname") or "시청자")
        text = str(ev.get("text") or "").strip()
        return f"[{hms}] [채팅] {nick}: {text}"

    if etype == "subtitle":
        text = str(ev.get("text") or "").strip()
        if not text:
            return None
        return f"[{hms}] [자막] {text}"

    return None


def _build_prompt_template(streamer: str, title: str, has_snapshots: bool) -> str:
    snap_note = (
        "- `[SNAPSHOT]`: 이벤트 시점(시작·카테고리 변경·화력 급증·정기) 360p 화면 캡처 경로 (멀티모달 AI 사용 시 함께 첨부)\n"
        if has_snapshots
        else ""
    )
    return f"""# LLM 타임라인·챕터 생성 프롬프트 템플릿

아래 안내를 복사한 뒤 같은 폴더의 **`digest.md`** 내용을 붙여넣거나 첨부해서 사용하세요.

---

너는 치지직(CHZZK) 생방송 다시보기 편집자야.
첨부한 `digest.md`는 **{streamer}**의 방송(**{title}**)에서 자동 추출한 통합 타임라인 로그야.

## 태그 설명
- `[META]`: 방송 시작 및 방제/카테고리/태그 변경 기록 (코너·게임 판별의 1순위 근거)
- `[자막]`: Silero VAD + faster-whisper로 인식한 발화 텍스트
- `[후원]` / `[후원·영도]` / `[미션]`: 치즈 후원 및 영상 도네이션(영도). 영도 직후 자막에는 영상 음성이 섞일 수 있음
- `[화력급증]`: 방송 평균 대비 채팅 화력이 급증한 하이라이트 후보 구간 (주요 반응·대표 채팅 포함)
- `[AUDIO]`: 25초 이상 지속된 무음(자리비움) 또는 비음성(BGM/노래/영상 재생) 구간
- `[스트리머]` / `[매니저]` / `[채팅]`: 정보 밀도 필터를 통과한 핵심 채팅 (게임명·노래 제목·문맥 보조)
{snap_note}
## 요청 사항
1. **방송 요약 (3~5줄)**: 전체 분위기, 주요 코너, 핵심 이슈를 간결하게 정리해 줘.
2. **유튜브/다시보기 챕터 타임라인**:
   - `HH:MM:SS 챕터 제목` 형식으로 작성해 줘 (`[META]` 변경과 주제 전환을 반드시 반영).
   - 영도 구간·노래방·게임 시작/종료 시점을 정확히 구분해 줘.
   - 자막에 오인식이 있어 보여도 `[META]`·`[채팅]`·`[후원]` 문맥으로 보정해 줘.
3. **하이라이트/클립 추천 TOP 5~10**:
   - `[화력급증]`과 자막 문맥을 결합해 `HH:MM:SS ~ HH:MM:SS | 추천 이유 | 예상 클립 제목` 표로 정리해 줘.
4. **불확실한 지점 메모**:
   - 정보가 부족하거나 영도/BGM으로 헷갈리는 구간은 임의로 지어내지 말고 따로 표시해 줘.
"""


def build_broadcast_digest(
    broadcast_dir: Path,
    streamer_hint: str = "",
    title_hint: str = "",
    max_digest_chats_per_min: int = 3,
    spike_multiplier: float = 2.8,
    spike_min_msgs_30s: int = 25,
) -> Tuple[Path, Path]:
    """Generate digest.md and prompt_timeline.md inside broadcast_dir."""
    bdir = Path(broadcast_dir)
    events = _load_jsonl(bdir / "events.jsonl")
    chat_records = _load_jsonl(bdir / "chat.jsonl")

    if not any(ev.get("type") == "subtitle" for ev in events):
        events.extend(_load_fallback_subtitles(bdir))

    # Extract meta transitions and summary info
    meta_events = [ev for ev in events if ev.get("type") in {"meta_start", "meta_change"}]
    viewer_points: List[Tuple[int, str]] = []
    for ev in events:
        cnt = ev.get("viewers")
        if isinstance(cnt, (int, float)) and cnt > 0:
            viewer_points.append((int(cnt), str(ev.get("elapsed_hms") or "00:00:00")))

    streamer = streamer_hint or "스트리머"
    initial_title = title_hint or bdir.name
    final_title = initial_title
    start_iso = ""
    all_tags: List[str] = []

    for ev in meta_events:
        if ev.get("streamer"):
            streamer = str(ev["streamer"])
        if ev.get("type") == "meta_start":
            if ev.get("title"):
                initial_title = str(ev["title"])
                final_title = initial_title
            if ev.get("open_iso"):
                start_iso = str(ev["open_iso"])
            elif ev.get("wall_iso"):
                start_iso = str(ev["wall_iso"])
        else:
            if ev.get("title"):
                final_title = str(ev["title"])
        for t in ev.get("tags") or []:
            ts = str(t).strip()
            if ts and ts not in all_tags:
                all_tags.append(ts)

    max_elapsed = max((float(ev.get("elapsed_s") or 0.0) for ev in events), default=0.0)
    if chat_records:
        max_elapsed = max(max_elapsed, max(float(c.get("elapsed_s") or 0.0) for c in chat_records))

    # Spikes (prefer live-recorded events; fall back to offline re-scan if none exist)
    spikes = [ev for ev in events if ev.get("type") == "chat_spike"]
    if not spikes and chat_records:
        spikes = _compute_offline_spikes(
            chat_records,
            multiplier=spike_multiplier,
            min_msgs_30s=spike_min_msgs_30s,
        )
        events.extend(spikes)

    top_spikes = sorted(
        spikes,
        key=lambda s: (float(s.get("ratio") or 0.0), int(s.get("cpm") or 0)),
        reverse=True,
    )[:10]

    # Donations & snapshots summary
    donation_count = sum(
        1 for ev in events if ev.get("type") in {"donation", "video_donation", "mission"}
    )
    subtitle_count = sum(1 for ev in events if ev.get("type") == "subtitle")
    snapshot_count = sum(1 for ev in events if ev.get("type") == "snapshot")

    # Select high-signal viewer chats from chat.jsonl (no duplicates with events.jsonl)
    digest_chats = _select_digest_chats(chat_records, max_per_minute=max_digest_chats_per_min)
    for rec in digest_chats:
        events.append(
            {
                "type": "digest_chat",
                "elapsed_s": float(rec.get("elapsed_s") or 0.0),
                "elapsed_hms": str(rec.get("elapsed_hms") or format_hms(float(rec.get("elapsed_s") or 0.0))),
                "nickname": rec.get("nickname", "시청자"),
                "text": rec.get("text", ""),
            }
        )

    # Sort chronologically; tie-break puts META/AUDIO/SNAPSHOT before subtitles
    _type_priority = {
        "meta_start": 0,
        "meta_change": 1,
        "audio_state": 2,
        "snapshot": 3,
        "chat_spike": 4,
        "donation": 5,
        "video_donation": 5,
        "mission": 5,
        "important_chat": 6,
        "digest_chat": 7,
        "subtitle": 8,
    }
    timeline_events = [ev for ev in events if ev.get("type") in _type_priority]
    timeline_events.sort(
        key=lambda ev: (float(ev.get("elapsed_s") or 0.0), _type_priority.get(str(ev.get("type")), 9))
    )

    lines: List[str] = []
    lines.append("# 방송 통합 다이제스트 (LLM 투입용)")
    lines.append("")
    lines.append("## 1. 방송 메타 요약")
    lines.append(f"- **스트리머:** {streamer}")
    if start_iso:
        lines.append(f"- **시작 시각:** {start_iso}")
    lines.append(f"- **기록 길이:** {format_hms(max_elapsed)} ({_format_duration_ko(max_elapsed)})")
    lines.append(f"- **초기 방제:** {initial_title}")
    if final_title != initial_title:
        lines.append(f"- **최종 방제:** {final_title}")
    if all_tags:
        lines.append(f"- **태그:** {', '.join(all_tags)}")
    if viewer_points:
        avg_v = int(round(sum(v for v, _ in viewer_points) / len(viewer_points)))
        peak_v, peak_hms = max(viewer_points, key=lambda x: x[0])
        lines.append(f"- **시청자 수:** 평균 {avg_v:,}명 / 최고 {peak_v:,}명 ({peak_hms})")
    lines.append(
        f"- **수집 통계:** 자막 {subtitle_count:,}줄 | 원본 채팅 {len(chat_records):,}건 "
        f"(다이제스트 선별 {len(digest_chats):,}건) | 후원·영도 {donation_count:,}건 | "
        f"스냅샷 {snapshot_count:,}장"
    )
    lines.append("")

    if meta_events:
        lines.append("## 2. 방제·카테고리 변천")
        lines.append("| 업타임 | 시각 | 구분 | 카테고리 | 방제 | 태그 |")
        lines.append("| :--- | :--- | :--- | :--- | :--- | :--- |")
        for ev in meta_events:
            hms = str(ev.get("elapsed_hms") or "00:00:00")
            wt = str(ev.get("wall_time") or "-")
            kind = "시작" if ev.get("type") == "meta_start" else "변경"
            cat = str(ev.get("category") or "-")
            ttl = str(ev.get("title") or "-").replace("|", "\\|")
            tg = ", ".join(str(t) for t in (ev.get("tags") or [])[:6]) or "-"
            lines.append(f"| {hms} | {wt} | {kind} | {cat} | {ttl} | {tg} |")
        lines.append("")

    if top_spikes:
        lines.append("## 3. 채팅 화력 급증 TOP 10 (하이라이트 후보)")
        lines.append("| 순위 | 업타임 | 배수 | 속도(CPM) | 주요 반응 | 대표 채팅 |")
        lines.append("| ---: | :--- | ---: | ---: | :--- | :--- |")
        for rank, sp in enumerate(top_spikes, start=1):
            hms = str(sp.get("elapsed_hms") or "00:00:00")
            ratio = float(sp.get("ratio") or 0.0)
            cpm = int(sp.get("cpm") or 0)
            kws = ", ".join(str(k) for k in (sp.get("top_keywords") or [])[:4]) or "-"
            smp = " / ".join(str(x).replace("|", "\\|") for x in (sp.get("samples") or [])[:2]) or "-"
            lines.append(f"| {rank} | {hms} | {ratio:.1f}x | {cpm} | {kws} | {smp} |")
        lines.append("")

    lines.append("## 4. 통합 타임라인")
    lines.append("> 같은 폴더의 `prompt_timeline.md` 지시문과 함께 이 파일을 LLM에 첨부하세요.")
    lines.append("")

    rendered_count = 0
    for ev in timeline_events:
        line = _format_timeline_line(ev)
        if line:
            lines.append(line)
            rendered_count += 1
    if rendered_count == 0:
        lines.append("(기록된 타임라인 이벤트가 없습니다.)")
    lines.append("")

    digest_path = bdir / "digest.md"
    prompt_path = bdir / "prompt_timeline.md"
    digest_path.write_text("\n".join(lines), encoding="utf-8", newline="\n")
    prompt_path.write_text(
        _build_prompt_template(streamer, final_title, has_snapshots=(snapshot_count > 0)),
        encoding="utf-8",
        newline="\n",
    )
    return digest_path, prompt_path
