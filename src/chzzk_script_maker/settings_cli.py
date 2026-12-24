"""Interactive Korean CLI settings menu styled after chzzk-rekoda-custom."""

from __future__ import annotations

import getpass
from pathlib import Path
from typing import Any, Dict, Optional

from chzzk_script_maker.browser_login import (
    BROWSER_LOGIN_OPTIONS,
    collect_naver_cookies_via_browser,
)
from chzzk_script_maker.chzzk_api import (
    fetch_chzzk_channel,
    has_auth_cookies,
    parse_chzzk_channel_input,
    search_chzzk_channels,
)
from chzzk_script_maker.config_store import (
    AUTH_COOKIE_NAMES,
    DEFAULT_CONFIG_PATH,
    PROJECT_ROOT,
    WHISPER_MODEL_PRESETS,
    ConfigStore,
    clamp_float,
    clamp_int,
    resolve_output_dir,
    sanitize_cookie,
)


def _prompt(msg: str) -> str:
    try:
        return input(msg).strip()
    except (EOFError, KeyboardInterrupt):
        print()
        return "0"


def _find_channel(cfg: Dict[str, Any], channel_id: str) -> Optional[Dict[str, Any]]:
    return next((ch for ch in cfg["channels"] if ch["id"] == channel_id), None)


def _add_channel_by_search(store: ConfigStore, cfg: Dict[str, Any]) -> None:
    keyword = _prompt("검색할 채널명/스트리머명 입력: ")
    if not keyword:
        print("검색어가 비어 있습니다.")
        return

    print("채널 검색 중...")
    results, error = search_chzzk_channels(keyword, cookies=cfg.get("cookies"))
    if error:
        print(f"검색 실패: {error}")
        return
    if not results:
        print("검색 결과가 없습니다.")
        return

    print("\n--- 검색 결과 ---")
    for idx, ch in enumerate(results, start=1):
        dup = " [등록됨]" if _find_channel(cfg, ch["id"]) else ""
        live = " (방송 중)" if ch.get("open_live") else ""
        print(f"{idx:2d}. {ch['name']}{live}{dup}  (ID: {ch['id']})")
    print(" 0. 취소")

    sel = _prompt("추가할 번호 선택: ")
    if sel == "0":
        return
    if not sel.isdigit() or not (1 <= int(sel) <= len(results)):
        print("올바른 번호를 입력해 주세요.")
        return

    picked = results[int(sel) - 1]
    if _find_channel(cfg, picked["id"]):
        print(f"이미 등록된 채널입니다: {picked['name']}")
        return

    cfg["channels"].append(
        {
            "id": picked["id"],
            "name": picked["name"],
            "enabled": True,
            "custom_prompt": "",
            "language": "",
            "save_audio": None,
            "snapshots": None,
        }
    )
    saved = store.save(cfg)
    cfg.clear()
    cfg.update(saved)
    print(f"채널 추가 완료: {picked['name']} ({picked['id']})")


def _add_channel_by_link(store: ConfigStore, cfg: Dict[str, Any]) -> None:
    raw = _prompt("치지직 채널/방송 링크 또는 채널 ID 입력: ")
    channel_id = parse_chzzk_channel_input(raw)
    if not channel_id:
        print("유효한 치지직 링크 또는 채널 ID가 아닙니다.")
        return
    if _find_channel(cfg, channel_id):
        print(f"이미 등록된 채널 ID입니다: {channel_id}")
        return

    print("채널 정보 조회 중...")
    info, error = fetch_chzzk_channel(channel_id, cookies=cfg.get("cookies"))
    if error or info is None:
        print(f"채널 조회 실패: {error}")
        return

    cfg["channels"].append(
        {
            "id": info["id"],
            "name": info["name"],
            "enabled": True,
            "custom_prompt": "",
            "language": "",
            "save_audio": None,
            "snapshots": None,
        }
    )
    saved = store.save(cfg)
    cfg.clear()
    cfg.update(saved)
    print(f"채널 추가 완료: {info['name']} ({info['id']})")


def _list_channels(cfg: Dict[str, Any]) -> None:
    channels = cfg.get("channels", [])
    if not channels:
        print("\n등록된 채널이 없습니다.")
        return
    print("\n--- 등록된 채널 목록 ---")
    for idx, ch in enumerate(channels, start=1):
        state = "활성" if ch.get("enabled", True) else "비활성"
        audio = ch.get("save_audio")
        audio_lbl = "기본" if audio is None else ("ON" if audio else "OFF")
        snap = ch.get("snapshots")
        snap_lbl = "기본" if snap is None else ("ON" if snap else "OFF")
        lang_lbl = ch.get("language") or "기본"
        hint = ch.get("custom_prompt") or "-"
        print(
            f"{idx:2d}. [{state}] {ch['name']} (ID: {ch['id']}) "
            f"| 언어: {lang_lbl} | 오디오: {audio_lbl} | 스냅샷: {snap_lbl} | 힌트: {hint}"
        )


def _edit_channel(store: ConfigStore, cfg: Dict[str, Any]) -> None:
    _list_channels(cfg)
    if not cfg["channels"]:
        return
    sel = _prompt("설정할 채널 번호 (0=취소): ")
    if sel == "0" or not sel.isdigit() or not (1 <= int(sel) <= len(cfg["channels"])):
        return
    ch = cfg["channels"][int(sel) - 1]
    while True:
        audio = ch.get("save_audio")
        audio_lbl = "전역 설정 따름" if audio is None else ("ON" if audio else "OFF")
        snap = ch.get("snapshots")
        snap_lbl = "전역 설정 따름" if snap is None else ("ON" if snap else "OFF")
        print(f"\n=== 채널 설정: {ch['name']} ===")
        print(f"1. 활성화 토글 (현재: {'활성' if ch.get('enabled', True) else '비활성'})")
        print(f"2. 힌트 단어/프롬프트 설정 (현재: {ch.get('custom_prompt') or '없음'})")
        print(f"3. 언어 설정 (현재: {ch.get('language') or '전역 설정 따름'})")
        print(f"4. 오디오 보관 설정 (현재: {audio_lbl})")
        print(f"5. 스냅샷 캡처 설정 (현재: {snap_lbl})")
        print("0. 뒤로")
        c = _prompt("선택: ")
        if c == "1":
            ch["enabled"] = not bool(ch.get("enabled", True))
        elif c == "2":
            ch["custom_prompt"] = _prompt("힌트 단어(쉼표 구분, 빈 값=삭제): ")[:200]
        elif c == "3":
            ch["language"] = _prompt("언어 코드 (ko, en, ja, auto, 빈 값=전역): ").lower()[:16]
        elif c == "4":
            print("1. 전역 설정 따름  2. 항상 저장(ON)  3. 저장 안 함(OFF)")
            ac = _prompt("선택: ")
            if ac == "1":
                ch["save_audio"] = None
            elif ac == "2":
                ch["save_audio"] = True
            elif ac == "3":
                ch["save_audio"] = False
            else:
                continue
        elif c == "5":
            print("1. 전역 설정 따름  2. 항상 캡처(ON)  3. 캡처 안 함(OFF)")
            sc = _prompt("선택: ")
            if sc == "1":
                ch["snapshots"] = None
            elif sc == "2":
                ch["snapshots"] = True
            elif sc == "3":
                ch["snapshots"] = False
            else:
                continue
        elif c == "0":
            break
        else:
            continue
        saved = store.save(cfg)
        cfg.clear()
        cfg.update(saved)
        ch = cfg["channels"][int(sel) - 1]
        print("저장되었습니다.")


def _delete_channel(store: ConfigStore, cfg: Dict[str, Any]) -> None:
    _list_channels(cfg)
    if not cfg["channels"]:
        return
    sel = _prompt("삭제할 채널 번호 (0=취소): ")
    if sel == "0" or not sel.isdigit() or not (1 <= int(sel) <= len(cfg["channels"])):
        return
    removed = cfg["channels"].pop(int(sel) - 1)
    saved = store.save(cfg)
    cfg.clear()
    cfg.update(saved)
    print(f"삭제 완료: {removed['name']}")


def _channel_menu(store: ConfigStore, cfg: Dict[str, Any]) -> None:
    while True:
        print("\n=== 1. 채널 관리 ===")
        print("1. 채널명으로 검색하여 추가")
        print("2. 치지직 링크 / ID로 추가")
        print("3. 등록된 채널 목록 보기")
        print("4. 채널별 설정 (활성화 / 힌트 / 언어 / 오디오)")
        print("5. 채널 삭제")
        print("0. 뒤로")
        choice = _prompt("선택: ")
        if choice == "1":
            _add_channel_by_search(store, cfg)
        elif choice == "2":
            _add_channel_by_link(store, cfg)
        elif choice == "3":
            _list_channels(cfg)
        elif choice == "4":
            _edit_channel(store, cfg)
        elif choice == "5":
            _delete_channel(store, cfg)
        elif choice == "0":
            break


def _whisper_menu(store: ConfigStore, cfg: Dict[str, Any]) -> None:
    while True:
        w = cfg["whisper"]
        v = cfg["vad"]
        print("\n=== 2. 음성 인식 (Whisper / VAD) 설정 ===")
        print(f"1. 모델 선택 (현재: {w['model']})")
        print(f"2. 디바이스 (현재: {w['device']})")
        print(f"3. 연산 정밀도 compute_type (현재: {w['compute_type']})")
        print(f"4. 기본 언어 (현재: {w['language']})")
        print(f"5. beam_size / best_of (현재: {w['beam_size']} / {w['best_of']})")
        print(f"6. 전역 힌트 단어 (현재: {w['global_prompt'] or '없음'})")
        print(
            f"7. VAD 설정 (threshold={v['threshold']}, min_silence={v['min_silence_ms']}ms, "
            f"max_speech={v['max_speech_s']}s)"
        )
        print("0. 뒤로")
        c = _prompt("선택: ")
        if c == "1":
            print("\n--- Whisper 모델 프리셋 ---")
            for idx, (mid, label) in enumerate(WHISPER_MODEL_PRESETS, start=1):
                print(f"{idx}. {label} [{mid}]")
            print("5. 직접 입력")
            print("0. 취소")
            ms = _prompt("선택: ")
            if ms in {"1", "2", "3", "4"}:
                w["model"] = WHISPER_MODEL_PRESETS[int(ms) - 1][0]
            elif ms == "5":
                custom = _prompt("모델 ID 또는 로컬 경로 입력: ")
                if custom:
                    w["model"] = custom
            else:
                continue
        elif c == "2":
            print("1. auto (권장)  2. cuda  3. cpu")
            ds = _prompt("선택: ")
            if ds == "1":
                w["device"] = "auto"
            elif ds == "2":
                w["device"] = "cuda"
            elif ds == "3":
                w["device"] = "cpu"
            else:
                continue
        elif c == "3":
            print("1. auto (CUDA=int8_float16, CPU=int8)  2. int8_float16  3. int8  4. float16")
            cs = _prompt("선택: ")
            mapping = {"1": "auto", "2": "int8_float16", "3": "int8", "4": "float16"}
            if cs in mapping:
                w["compute_type"] = mapping[cs]
            else:
                continue
        elif c == "4":
            lang = _prompt("언어 코드 입력 (ko, en, ja, auto): ").lower()
            if lang:
                w["language"] = lang
        elif c == "5":
            w["beam_size"] = clamp_int(_prompt("beam_size (1~10, 권장 5): "), w["beam_size"], 1, 10)
            w["best_of"] = clamp_int(_prompt("best_of (1~10, 권장 5): "), w["best_of"], 1, 10)
        elif c == "6":
            w["global_prompt"] = _prompt("전역 힌트 단어 (빈 값=삭제): ")[:200]
        elif c == "7":
            v["threshold"] = clamp_float(
                _prompt(f"threshold (0.1~0.95, 현재 {v['threshold']}): "),
                v["threshold"],
                0.1,
                0.95,
            )
            v["min_silence_ms"] = clamp_int(
                _prompt(f"min_silence_ms (200~3000, 현재 {v['min_silence_ms']}): "),
                v["min_silence_ms"],
                200,
                3000,
            )
            v["max_speech_s"] = clamp_float(
                _prompt(f"max_speech_s (6~28, 현재 {v['max_speech_s']}): "),
                v["max_speech_s"],
                6.0,
                28.0,
            )
        elif c == "0":
            break
        else:
            continue
        saved = store.save(cfg)
        cfg.clear()
        cfg.update(saved)
        print("저장되었습니다.")


def _output_menu(store: ConfigStore, cfg: Dict[str, Any]) -> None:
    while True:
        resolved = resolve_output_dir(cfg.get("output_dir", "scripts"), PROJECT_ROOT)
        fmts = ", ".join(f".{x}" for x in cfg.get("output_formats", ["txt", "srt"]))
        print("\n=== 3. 저장 및 출력 설정 ===")
        print(f"1. 출력 폴더 변경 (현재: {cfg['output_dir']} -> {resolved})")
        print(f"2. 자막 파일 형식 (현재: {fmts})")
        print(f"3. 방송 오디오 보관 전역 설정 (현재: {'ON' if cfg['save_audio'] else 'OFF'})")
        print(f"4. 오디오 보관 형식 (현재: {cfg['audio_format']})")
        print(f"5. 방송 감지 주기 (현재: {cfg['poll_interval_sec']}초)")
        print("0. 뒤로")
        c = _prompt("선택: ")
        if c == "1":
            new_dir = _prompt("새 출력 폴더 경로 (상대 또는 절대 경로): ")
            if new_dir:
                cfg["output_dir"] = new_dir
                resolve_output_dir(new_dir, PROJECT_ROOT).mkdir(parents=True, exist_ok=True)
        elif c == "2":
            print("1. .txt + .srt 동시 저장 (권장)  2. .txt만 저장  3. .srt만 저장")
            fs = _prompt("선택: ")
            if fs == "1":
                cfg["output_formats"] = ["txt", "srt"]
            elif fs == "2":
                cfg["output_formats"] = ["txt"]
            elif fs == "3":
                cfg["output_formats"] = ["srt"]
            else:
                continue
        elif c == "3":
            cfg["save_audio"] = not bool(cfg.get("save_audio", False))
        elif c == "4":
            print("1. m4a (AAC 96kbps, 호환성 우수)  2. opus (OGG Opus 64kbps, 저용량)")
            af = _prompt("선택: ")
            if af == "1":
                cfg["audio_format"] = "m4a"
            elif af == "2":
                cfg["audio_format"] = "opus"
            else:
                continue
        elif c == "5":
            cfg["poll_interval_sec"] = clamp_int(
                _prompt("감지 주기(초, 5~3600): "), cfg["poll_interval_sec"], 5, 3600
            )
        elif c == "0":
            break
        else:
            continue
        saved = store.save(cfg)
        cfg.clear()
        cfg.update(saved)
        print("저장되었습니다.")


def _timeline_menu(store: ConfigStore, cfg: Dict[str, Any]) -> None:
    while True:
        chat = cfg["chat"]
        snap = cfg["snapshots"]
        vad = cfg["vad"]
        print("\n=== 4. 타임라인 보조 기록 설정 (LLM 연동 정확도 보완) ===")
        print(f"1. 방제/카테고리/시청자 폴링 주기 (현재: {cfg['meta_poll_interval_sec']}초)")
        print(f"2. VAD 무음/비음성 마커 최소 길이 (현재: {vad['audio_marker_min_sec']}초)")
        print(f"3. 채팅 수집 ON/OFF (현재: {'ON' if chat['enabled'] else 'OFF'})")
        print(f"4. 원본 chat.jsonl 보관 ON/OFF (현재: {'ON' if chat['save_raw_chat'] else 'OFF'})")
        print(
            f"5. 화력 급증 감지 (배수={chat['spike_multiplier']}x, 최소30초={chat['spike_min_msgs_30s']}건, "
            f"분당핵심={chat['max_digest_chats_per_min']}줄)"
        )
        print(
            f"6. [3단계 옵션] 360p 스냅샷 전역 ON/OFF (현재: {'ON' if snap['enabled'] else 'OFF'})"
        )
        print(
            f"7. 스냅샷 세부 설정 (주기={snap['interval_minutes']}분, "
            f"메타변경={'ON' if snap['on_meta_change'] else 'OFF'}, "
            f"화력급증={'ON' if snap['on_chat_spike'] else 'OFF'}, "
            f"쿨다운={snap['cooldown_sec']}초)"
        )
        print("0. 뒤로")
        c = _prompt("선택: ")
        if c == "1":
            cfg["meta_poll_interval_sec"] = clamp_int(
                _prompt("메타 폴링 주기(초, 15~300): "),
                cfg["meta_poll_interval_sec"],
                15,
                300,
            )
        elif c == "2":
            vad["audio_marker_min_sec"] = clamp_float(
                _prompt("무음/비음성 마커 최소 길이(초, 10~300): "),
                vad["audio_marker_min_sec"],
                10.0,
                300.0,
            )
        elif c == "3":
            chat["enabled"] = not bool(chat.get("enabled", True))
        elif c == "4":
            chat["save_raw_chat"] = not bool(chat.get("save_raw_chat", True))
        elif c == "5":
            chat["spike_multiplier"] = clamp_float(
                _prompt(f"화력 급증 배수 (1.5~10.0, 현재 {chat['spike_multiplier']}): "),
                chat["spike_multiplier"],
                1.5,
                10.0,
            )
            chat["spike_min_msgs_30s"] = clamp_int(
                _prompt(f"30초 최소 채팅 수 (5~500, 현재 {chat['spike_min_msgs_30s']}): "),
                chat["spike_min_msgs_30s"],
                5,
                500,
            )
            chat["max_digest_chats_per_min"] = clamp_int(
                _prompt(f"digest.md 분당 핵심 채팅 수 (0~20, 현재 {chat['max_digest_chats_per_min']}): "),
                chat["max_digest_chats_per_min"],
                0,
                20,
            )
        elif c == "6":
            snap["enabled"] = not bool(snap.get("enabled", False))
        elif c == "7":
            snap["interval_minutes"] = clamp_int(
                _prompt(f"정기 캡처 주기(분, 0=끔, 현재 {snap['interval_minutes']}): "),
                snap["interval_minutes"],
                0,
                120,
            )
            mc = _prompt("카테고리/방제 변경 시 캡처? (1=ON, 2=OFF, Enter=유지): ")
            if mc == "1":
                snap["on_meta_change"] = True
            elif mc == "2":
                snap["on_meta_change"] = False
            sp = _prompt("채팅 화력 급증 시 캡처? (1=ON, 2=OFF, Enter=유지): ")
            if sp == "1":
                snap["on_chat_spike"] = True
            elif sp == "2":
                snap["on_chat_spike"] = False
            snap["cooldown_sec"] = clamp_int(
                _prompt(f"스냅샷 쿨다운(초, 10~300, 현재 {snap['cooldown_sec']}): "),
                snap["cooldown_sec"],
                10,
                300,
            )
        elif c == "0":
            break
        else:
            continue
        saved = store.save(cfg)
        cfg.clear()
        cfg.update(saved)
        print("저장되었습니다.")


def _auth_menu(store: ConfigStore, cfg: Dict[str, Any]) -> None:
    while True:
        status = "설정됨" if has_auth_cookies(cfg.get("cookies")) else "미설정"
        print("\n=== 4. 네이버 로그인 쿠키 설정 (성인/멤버십 방송용) ===")
        print(f"현재 상태: {status}")
        print("1. 브라우저 로그인으로 자동 수집 (Chrome / Edge / Firefox)")
        print("2. NID_AUT / NID_SES 수동 입력")
        print("3. 저장된 쿠키 삭제")
        print("0. 뒤로")
        c = _prompt("선택: ")
        if c == "1":
            print("브라우저 선택: 1. Chrome  2. Microsoft Edge  3. Firefox  0. 취소")
            bs = _prompt("선택: ")
            opt = BROWSER_LOGIN_OPTIONS.get(bs)
            if opt is None:
                continue
            browser_key, browser_label = opt
            print(f"{browser_label} 창이 열리면 네이버 로그인을 완료한 뒤 Enter를 눌러 주세요.")
            try:
                cookies = collect_naver_cookies_via_browser(
                    browser_key,
                    lambda _d: input("로그인 완료 후 Enter: "),
                )
            except Exception as err:
                print(f"브라우저 로그인 실패: {type(err).__name__}")
                continue
            missing = [n for n in AUTH_COOKIE_NAMES if not cookies.get(n)]
            if missing:
                print(f"필요한 쿠키를 찾지 못했습니다: {', '.join(missing)}")
                continue
            cfg["cookies"] = {n: sanitize_cookie(cookies[n]) for n in AUTH_COOKIE_NAMES}
            saved = store.save(cfg)
            cfg.clear()
            cfg.update(saved)
            print("네이버 쿠키가 저장되었습니다.")
        elif c == "2":
            nid_aut = sanitize_cookie(getpass.getpass("NID_AUT 입력 (화면에 표시되지 않음): "))
            nid_ses = sanitize_cookie(getpass.getpass("NID_SES 입력 (화면에 표시되지 않음): "))
            if not nid_aut or not nid_ses:
                print("NID_AUT와 NID_SES를 모두 입력해야 합니다.")
                continue
            cfg["cookies"] = {"NID_AUT": nid_aut, "NID_SES": nid_ses}
            saved = store.save(cfg)
            cfg.clear()
            cfg.update(saved)
            print("네이버 쿠키가 저장되었습니다.")
        elif c == "3":
            cfg["cookies"] = {"NID_AUT": "", "NID_SES": ""}
            saved = store.save(cfg)
            cfg.clear()
            cfg.update(saved)
            print("저장된 쿠키를 삭제했습니다.")
        elif c == "0":
            break


def main(config_path: Optional[Path] = None) -> int:
    store = ConfigStore(config_path or DEFAULT_CONFIG_PATH)
    cfg = store.load()
    # Ensure config exists on disk after first visit or changes
    while True:
        cookie_state = "설정됨" if has_auth_cookies(cfg.get("cookies")) else "미설정"
        print("\n===========================================")
        print("  CHZZK Script Maker v0.2.0 설정 메뉴")
        print("===========================================")
        print(f"등록 채널: {len(cfg['channels'])}개 | 모델: {cfg['whisper']['model']}")
        print(
            f"출력 폴더: {cfg['output_dir']} | 채팅: {'ON' if cfg['chat']['enabled'] else 'OFF'} "
            f"| 스냅샷: {'ON' if cfg['snapshots']['enabled'] else 'OFF'} | 쿠키: {cookie_state}"
        )
        print("-------------------------------------------")
        print("1. 채널 관리 (검색 / 링크 추가 / 설정 / 삭제)")
        print("2. 음성 인식 (Whisper / VAD) 설정")
        print("3. 저장 및 출력 설정 (.txt / .srt / 오디오 보관)")
        print("4. 타임라인 보조 기록 설정 (메타폴링 · 채팅/화력 · 스냅샷)")
        print("5. 네이버 로그인 쿠키 설정")
        print("6. 지금 바로 자동 자막 생성 시작")
        print("0. 종료")
        choice = _prompt("선택: ")
        if choice == "1":
            _channel_menu(store, cfg)
        elif choice == "2":
            _whisper_menu(store, cfg)
        elif choice == "3":
            _output_menu(store, cfg)
        elif choice == "4":
            _timeline_menu(store, cfg)
        elif choice == "5":
            _auth_menu(store, cfg)
        elif choice == "6":
            from chzzk_script_maker.monitor import main as monitor_main

            return monitor_main(["--config", str(store.path)])
        elif choice == "0":
            return 0


if __name__ == "__main__":
    raise SystemExit(main())
