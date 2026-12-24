# 치지직 스크립트 메이커 (CHZZK Script Maker v0.2.0)

치지직(`chzzk.naver.com`) 특정 채널을 **검색 또는 링크/ID로 등록**해 두면, 방송 시작을 자동 감지하여 **고정확도 AI 자막(`.txt` + `.srt`)**과 **LLM 타임라인/요약 투입용 보조 로그(`digest.md` + `prompt_timeline.md` + `events.jsonl` + `chat.jsonl`)**를 자동 생성하는 Windows CLI/TUI 프로그램입니다.

- 채널 관리/감지/CLI 방식은 [chzzk-rekoda-custom](https://github.com/TejavaMint/chzzk-rekoda-custom) 구조를 따랐습니다.
- 음성 인식 파이프라인은 [chzzk-live-subtitles](https://github.com/TejavaMint/chzzk-live-subtitles)의 **Silero VAD ONNX + faster-whisper** 알고리즘을 **스크립트 정확도 최우선 모드**로 업그레이드해 적용했습니다.

---

## v0.2.0 방송별 저장 폴더 구조

```text
scripts/
└── <스트리머명>/
    └── <YYYY-MM-DD HH∶MM∶SS, 방제>/
        ├── <YYYY-MM-DD HH∶MM∶SS, 스트리머명, 방제>.txt   # 현재시각-업타임-문장
        ├── <YYYY-MM-DD HH∶MM∶SS, 스트리머명, 방제>.srt   # 표준 SRT 자막 (이어쓰기 큐 연속 유지)
        ├── <YYYY-MM-DD HH∶MM∶SS, 스트리머명, 방제>.m4a   # (옵션) 오디오 보관 ON 시
        ├── events.jsonl                                  # 구조화 이벤트 타임라인
        ├── chat.jsonl                                    # 원본 치지직 채팅·후원 로그
        ├── digest.md                                     # ★ LLM 원샷 투입용 통합 다이제스트
        ├── prompt_timeline.md                            # ★ LLM 타임라인 생성용 프롬프트 템플릿
        └── snapshots/                                    # (3단계 옵션 ON 시만 생성) 360p JPEG
```

---

## 주요 기능

### 고정확도 AI 음성 인식
- `partial` 추론을 제거하고 확정 발화만 추론, VAD 발화 분할 상한 **최대 20초**(Soft split 12초)
- `faster-whisper` (`deepdml/faster-whisper-large-v3-turbo-ct2`) + **`beam_size=5` / `best_of=5`** 기본 적용
- 150토큰 롤링 컨텍스트, 방제·카테고리·**태그**·채널별 힌트 프롬프트 실시간 갱신, 환각/Prompt Echo 필터

### 1단계 · 메타 변경 기록 + VAD 무음/비음성 마커 (기본 ON)
- 방송 중 `live-detail`을 주기적으로 폴링(기본 60초)해 **방제·카테고리·태그 변경** 및 **시청자 수**를 기록합니다.
- 방제/카테고리/태그가 바뀌는 즉시 실행 중인 **Whisper 프롬프트에도 자동 반영**됩니다.
- Silero VAD가 25초 이상 지속된 **무음(자리비움)** / **비음성 오디오(BGM·노래·영상)** 구간을 추가 비용 0으로 자동 마킹합니다.

### 2단계 · 치지직 채팅·후원/영도 수집 + LLM 다이제스트 (기본 ON)
- 치지직 WebSocket 채팅(`cmd 93101`/`93102`)에서 일반 채팅, **치즈 후원·영도·미션**, 스트리머/매니저 채팅을 구분 수집합니다.
- 원본 전체는 `chat.jsonl`에 저장하고, `digest.md`에는 **정보 밀도 필터**를 통과한 핵심 채팅·후원/영도·**채팅 화력(CPM) 급증 구간**만 중복 없이 압축 삽입합니다.
- 방송 종료 시 상단에 **메타 요약 / 방제·카테고리 변천표 / 채팅 화력 급증 TOP 10**을 포함한 `digest.md`와 바로 복사해 쓸 수 있는 **`prompt_timeline.md`**를 자동 생성합니다.

### 3단계 · 이벤트 트리거 360p 스냅샷 (옵션 · 기본 OFF)
- 전역(`settings.bat` → `4. 타임라인 보조 기록 설정`) 또는 채널별 설정에서 켤 수 있습니다.
- 방송 시작, 방제/카테고리 변경, 채팅 화력 급증, 정기 주기(기본 10분) 시점에 360p JPEG 1장(~25KB)만 `snapshots/`에 저장하고 `digest.md` 타임라인에 경로를 함께 기록합니다.

---

## 설치 및 실행 (Windows)

### 1. 다운로드
[Releases](https://github.com/TejavaMint/chzzk-script-maker/releases) 페이지에서 최신 `chzzk-script-maker-v*-windows.zip`을 내려받아 압축을 풉니다.

### 2. 원클릭 설치 (`install.bat`)
- `uv` 패키지 매니저 자동 확인/설치
- NVIDIA GPU 자동 감지 시 CUDA 런타임(`nvidia-cublas-cu12`, `nvidia-cudnn-cu12`) 포함 설치 (`--cpu` / `--cuda` 옵션 지원)
- FFmpeg가 없으면 `./ffmpeg/bin/ffmpeg.exe`로 자동 다운로드 및 SHA256 검증 (`--reinstall-ffmpeg` 옵션 지원)

### 3. 채널 등록 및 설정 (`settings.bat`)
- `1. 채널 관리`: 채널명 검색 또는 치지직 링크/ID 붙여넣기, 채널별 힌트/언어/오디오/스냅샷 설정
- `2. 음성 인식 설정`: 모델/디바이스/정밀도/`beam_size`/VAD 설정
- `3. 저장 및 출력 설정`: 출력 폴더, `.txt`/`.srt` 형식, 오디오 보관 ON/OFF, 감지 주기
- `4. 타임라인 보조 기록 설정`: 메타 폴링, 무음/비음성 마커, 채팅/화력 감지, 3단계 스냅샷 설정
- `5. 네이버 로그인 쿠키 설정`: 성인/멤버십 방송용 로그인

### 4. 자동 감지 및 실행 (`chzzk_script_maker.bat`)
- 방송을 켜면 자동으로 자막·채팅·메타를 기록하고, 방종 또는 `Ctrl+C` 종료 시 잔여 자막 처리 후 `digest.md`와 `prompt_timeline.md`를 생성합니다.
- 기존 방송 폴더의 다이제스트만 다시 만들고 싶다면:
  ```powershell
  uv run python chzzk_script_maker.py --rebuild-digest "scripts\<스트리머>\<방송폴더>"
  ```

---

## 개발 및 테스트

```powershell
uv sync --extra dev
uv run pytest -v
uv run python chzzk_script_maker.py --check-only
```

## 라이선스 및 면책사항

- [MIT License](LICENSE)
- 생성된 자막·채팅·오디오·스냅샷의 저작권과 플랫폼 이용약관 준수 책임은 사용자 본인에게 있습니다.
