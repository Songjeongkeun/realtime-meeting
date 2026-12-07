# AI 회의록 시스템

화자 등록 → 실시간 회의(VAD · 다중 화자 분리/식별 · 음성 인식) → LLM 회의록 생성 · 다운로드

| 과제 항목 | 구현 위치 |
|---|---|
| 1. 화자 등록·관리 (SQLite, CRUD) | `core/db.py`, `core/speaker_registry.py`, UI 「화자 관리」 |
| 2. VAD (Silero) | `core/vad.py`, 분석 `docs/vad_comparison.md` |
| 3. 다중 화자 분리·식별, 시작/종료 시각 | `core/diarization.py`, `segments` 테이블 |
| 4. 실시간 인식 개선 (스레드·큐, 발화 단위, 중복 제거) | `core/streaming.py`, `core/asr.py`, 분석 `docs/chunking_comparison.md` |
| 5. LLM 회의록 (요약·안건·결정·할 일, 다운로드) | `core/minutes.py`, `core/export.py`, UI 「회의록」 |
| 6. UI (Gradio) | `app.py` |
| 분석 보고서 | `docs/analysis.md` |

## 설치 (Windows, NVIDIA GPU)

```powershell
uv venv --python 3.12 .venv
uv pip install --python .venv\Scripts\python.exe torch==2.8.0 torchaudio==2.8.0 --index-url https://download.pytorch.org/whl/cu126
uv pip install --python .venv\Scripts\python.exe -r requirements.txt
copy .env.example .env   # ANTHROPIC_API_KEY 입력
```

처음 실행할 때 모델을 내려받는다: Whisper large-v3-turbo 약 1.6GB, ECAPA 약 80MB. 위치는 `data/models/`.

## 실행

```powershell
.venv\Scripts\python.exe app.py
```
브라우저에서 http://127.0.0.1:7860 을 연다.

1. **화자 관리**: 참석자마다 10초 이상 녹음해 등록한다. 「식별 테스트」에서 유사도를 확인할 수 있다.
2. **실시간 회의**: 마이크를 고르고 「회의 시작」을 누른다. 오른쪽에 화자별 자막이, 왼쪽에 큐·지연·유실 상태가 표시된다. 마이크 없이 녹음 파일로 「파일 시뮬레이션」을 할 수도 있다.
3. **파일 분석**: 녹음 파일 전체를 같은 파이프라인으로 한 번에 처리한다.
4. **회의록**: 회의를 고르고 「LLM 회의록 생성」을 누른 뒤 .md 또는 .docx로 다운로드한다.

## 테스트 / 분석 재현

```powershell
.venv\Scripts\python.exe scripts\make_test_audio.py      # 합성 테스트 회의 음성 생성
.venv\Scripts\python.exe tests\test_registry.py          # 1단계 CRUD·영속성
.venv\Scripts\python.exe scripts\compare_vad_rms.py      # 2단계 RMS vs VAD
.venv\Scripts\python.exe tests\test_pipeline.py          # 3·4단계 (realtime / long 인자 가능)
.venv\Scripts\python.exe scripts\compare_chunking.py     # 4단계 고정 청크 vs VAD
.venv\Scripts\python.exe tests\test_minutes.py           # 5단계 (live 인자: 실제 API 호출)
```
`tests/test_ui_api.py`, `tests/test_ui_live.py`는 앱을 실행한 상태에서 돌린다.

## 참고

- 프로젝트 경로에 한글이 있으면 `torch.jit.load(경로)`가 실패하므로, Silero VAD는 파일을 메모리로 읽어 로드한다.
- 블로그(95~100일차)의 Qwen3-ASR을 쓰려면 `pip install qwen-asr` 후 `.env`에 `ASR_ENGINE=qwen`을 설정한다. 이 경우 단어 타임스탬프가 없어 화자 구간마다 따로 인식한다.
