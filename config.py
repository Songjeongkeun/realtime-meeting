"""프로젝트 전역 설정.

값은 환경 변수(.env)로 덮어쓸 수 있다.
"""
from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent
load_dotenv(BASE_DIR / ".env")

DATA_DIR = BASE_DIR / "data"
SPEAKER_WAV_DIR = DATA_DIR / "speakers"
MODEL_CACHE_DIR = DATA_DIR / "models"
DB_PATH = Path(os.getenv("DB_PATH", DATA_DIR / "app.db"))

for _d in (DATA_DIR, SPEAKER_WAV_DIR, MODEL_CACHE_DIR):
    _d.mkdir(parents=True, exist_ok=True)

# 오디오 공통
SAMPLE_RATE = 16_000

# 화자 임베딩
#  - "ecapa"   : speechbrain/spkrec-ecapa-voxceleb (HF 토큰 불필요, 기본값)
#  - "pyannote": pyannote/embedding (HF 토큰과 약관 동의 필요)
EMBEDDING_BACKEND = os.getenv("EMBEDDING_BACKEND", "ecapa")
HF_TOKEN = os.getenv("HF_TOKEN")

# 화자 등록 품질 기준
MIN_ENROLL_SPEECH_SEC = float(os.getenv("MIN_ENROLL_SPEECH_SEC", 3.0))
# 이미 등록된 다른 화자와 이 값 이상으로 비슷하면 중복 등록 경고
DUPLICATE_WARN_SIM = float(os.getenv("DUPLICATE_WARN_SIM", 0.75))

# 화자 식별 임계값 (코사인 유사도). 5단계에서 보정 스크립트로 재설정 예정
SPEAKER_THRESHOLD = float(os.getenv("SPEAKER_THRESHOLD", 0.45))
