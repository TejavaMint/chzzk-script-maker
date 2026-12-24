# 치지직 스크립트 메이커 (CHZZK Script Maker)

치지직(`chzzk.naver.com`) 특정 채널을 **검색 또는 링크/ID로 등록**해 두면, 방송 시작을 자동 감지하여 **고정확도 AI 음성 인식으로 자막 스크립트(`.txt` + `.srt`)**를 생성하는 Windows CLI/TUI 프로그램입니다.

- 채널 관리/감지/CLI 방식은 [chzzk-rekoda-custom](https://github.com/TejavaMint/chzzk-rekoda-custom) 구조를 따랐습니다.
- 음성 인식 파이프라인은 [chzzk-live-subtitles](https://github.com/TejavaMint/chzzk-live-subtitles)의 **Silero VAD ONNX + faster-whisper** 알고리즘을 **스크립트 정확도 최우선 모드**로 업그레이드해 적용했습니다.

---

## 주요 기능

1. **고정확도 스트리밍 누적 인식**
   - 실시간 자막용 `partial` 추론을 제거하고 확정 발화만 추론합니다.
   - 긴 문맥 보존을 위해 VAD 발화 분할 상한을 **최대 20초**(Soft split 12초)로 확장하고, 강제 분할 시 최소 에너지 지점 탐색 + VAD LSTM 상태 유지를 적용합니다.
   - `faster-whisper` (`deepdml/faster-whisper-large-v3-turbo-ct2`) + **`beam_size=5` / `best_of=5`** 기본 적용 (설정에서 `large-v3` 풀모델, `medium`, `small` 등으로 변경 가능).
   - 150토큰 롤링 컨텍스트, 방제/카테고리/채널별 힌트 프롬프트, 환각/Prompt Echo 필터를 그대로 계승합니다.

2. **저대역폭 오디오 추출 & 다중 채널 동시 처리**
   - 치지직 HLS 마스터 플레이리스트에서 오디오 전용 또는 최저 비트레이트 화질을 자동 선택해 네트워크 부담을 줄이면서 원본 음질을 유지합니다.
   - 여러 채널이 동시에 방송을 켜도 전역 추론 큐(`InferenceCoordinator`)를 통해 **누락 없이 순차 처리**합니다.

3. **`.txt` + `.srt` 동시 저장 및 이어쓰기 지원**
   - 기본 저장 경로: `scripts/<스트리머명>/<방송시작일시, 스트리머명, 방제>.txt` / `.srt`
   - `.txt` 형식: `현재시각-업타임-문장` (`chzzk-live-subtitles`와 동일)
   - `.srt` 형식: 영상 편집기/플레이어 호환 표준 자막 파일 (재연결·재시작 시 큐 번호와 타임스탬프가 이어서 기록됩니다.)

4. **방송 오디오 보관 옵션 (`.m4a` / `.ogg`)**
   - 전역 설정 또는 채널별 설정에서 오디오 보관을 켜면 크래시에 안전한 fragmented `.m4a`(AAC 96kbps) 또는 `.ogg`(Opus 64kbps)로 함께 저장하고, 재연결 시 생성된 파트를 방송 종료 시 자동 병합합니다.

5. **네이버 로그인 쿠키 지원 (성인/멤버십 방송)**
   - Chrome / Edge / Firefox 브라우저 자동 로그인 또는 `NID_AUT` / `NID_SES` 수동 입력을 지원합니다.
   - 쿠키 값은 로그에 절대 기록되지 않습니다.

6. **Rich 실시간 대시보드 & 설정 핫 리로드**
   - 모니터링 실행 중 `config.json`이 변경되면 재시작 없이 채널/힌트/출력 형식을 자동 반영합니다.
   - `Ctrl+C` 종료 시 현재 발화를 플러시하고 잔여 큐를 모두 저장한 뒤 안전하게 종료합니다.

---

## 설치 및 실행 (Windows)

### 1. 다운로드
[Releases](https://github.com/TejavaMint/chzzk-script-maker/releases) 페이지에서 최신 `chzzk-script-maker-v*-windows.zip`을 내려받아 압축을 풉니다.

### 2. 원클릭 설치
- `install.bat` 실행
  - `uv` 패키지 매니저 자동 확인/설치
  - NVIDIA GPU 자동 감지 시 CUDA 런타임(`nvidia-cublas-cu12`, `nvidia-cudnn-cu12`) 포함 설치 (`--cpu` / `--cuda` 옵션 지원)
  - FFmpeg가 없으면 `./ffmpeg/bin/ffmpeg.exe`로 자동 다운로드 및 SHA256 검증 (`--reinstall-ffmpeg` 옵션 지원)

### 3. 채널 등록 및 설정
- `settings.bat` 실행
  - `1. 채널 관리`: 채널명 검색 또는 치지직 링크/ID 붙여넣기로 등록, 채널별 힌트/언어/오디오 보관 설정
  - `2. 음성 인식 설정`: 모델/디바이스/정밀도/`beam_size`/VAD 설정
  - `3. 저장 및 출력 설정`: 출력 폴더, `.txt`/`.srt` 형식, 오디오 보관 ON/OFF, 감지 주기
  - `4. 네이버 로그인 쿠키 설정`: 성인/멤버십 방송용 로그인

### 4. 자동 감지 및 자막 생성 시작
- `chzzk_script_maker.bat` 실행
  - 최초 실행 시 Hugging Face에서 `deepdml/faster-whisper-large-v3-turbo-ct2` 모델(약 1.5GB)을 자동 다운로드합니다.
  - CLI 옵션: `--config <경로>`, `--model <모델ID>`, `--device auto|cuda|cpu`, `--compute-type <정밀도>`, `--check-only`

---

## 개발 및 테스트

```powershell
uv sync --extra dev
uv run pytest -v
uv run python chzzk_script_maker.py --check-only
```

## 라이선스 및 면책사항

- [MIT License](LICENSE)
- 생성된 자막 및 오디오의 저작권과 플랫폼 이용약관 준수 책임은 사용자 본인에게 있습니다.
