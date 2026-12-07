"""음성 인식 엔진.

기본은 faster-whisper(CTranslate2). 단어 단위 타임스탬프를 주므로
'발화 하나를 통째로 인식한 뒤, 단어를 화자 구간에 배분'할 수 있다.
→ 화자별로 오디오를 잘게 잘라 따로 인식할 때 생기는 문장 끊김/문맥 손실을 피한다.

ASR_ENGINE=qwen 이면 블로그(95~100일차)와 같은 Qwen3-ASR을 쓴다(단어 타임스탬프 없음).
"""
from __future__ import annotations

import os
import re
import threading
import time
from dataclasses import dataclass, field

import numpy as np

import config

ASR_ENGINE = os.getenv("ASR_ENGINE", "whisper")
ASR_MODEL = os.getenv("ASR_MODEL", "large-v3-turbo")
ASR_LANGUAGE = os.getenv("ASR_LANGUAGE", "ko")

# Whisper가 무음/잡음에서 자주 만들어 내는 환각 문구
HALLUCINATIONS = [
    "시청해주셔서 감사합니다", "시청해 주셔서 감사합니다", "구독과 좋아요", "구독 좋아요",
    "MBC 뉴스", "다음 영상에서 만나요", "자막 제공",
]


@dataclass
class Word:
    start: float  # 발화 시작 기준 초
    end: float
    text: str


@dataclass
class ASRResult:
    text: str
    words: list[Word] = field(default_factory=list)
    infer_sec: float = 0.0


def _is_hallucination(text: str, audio_sec: float) -> bool:
    t = text.strip()
    if not t:
        return True
    if any(h in t for h in HALLUCINATIONS) and audio_sec < 4 and len(t) < 25:
        return True
    # 같은 글자/단어가 비정상적으로 반복
    return bool(re.search(r"(.{2,10})\1{4,}", t))


class WhisperEngine:
    name = "faster-whisper"

    def __init__(self, model_size: str = ASR_MODEL):
        import torch  # noqa: F401  (Windows에서 torch가 가진 cuDNN/cuBLAS DLL을 먼저 로드)
        from faster_whisper import WhisperModel

        cuda = torch.cuda.is_available()
        self.model = WhisperModel(
            model_size,
            device="cuda" if cuda else "cpu",
            compute_type="float16" if cuda else "int8",
            download_root=str(config.MODEL_CACHE_DIR / "whisper"),
        )
        self.lock = threading.Lock()

    def transcribe(self, wav: np.ndarray, prompt: str | None = None) -> ASRResult:
        t0 = time.perf_counter()
        with self.lock:
            segments, _ = self.model.transcribe(
                wav,
                language=ASR_LANGUAGE,
                beam_size=5,
                vad_filter=False,                 # VAD는 앞단에서 이미 했다
                condition_on_previous_text=False, # 반복 환각 방지
                initial_prompt=prompt or None,    # 직전 문장으로 문맥 연결
                word_timestamps=True,
                no_speech_threshold=0.6,
                temperature=[0.0, 0.2, 0.4],
            )
            segments = list(segments)
        words: list[Word] = []
        texts: list[str] = []
        for s in segments:
            if s.no_speech_prob > 0.7 and s.avg_logprob < -1.0:
                continue
            texts.append(s.text.strip())
            for w in s.words or []:
                words.append(Word(w.start, w.end, w.word))
        text = " ".join(t for t in texts if t).strip()
        if _is_hallucination(text, len(wav) / config.SAMPLE_RATE):
            text, words = "", []
        return ASRResult(text, words, time.perf_counter() - t0)


class QwenEngine:
    name = "qwen3-asr"

    def __init__(self, model_path: str = os.getenv("QWEN_ASR_MODEL", "Qwen/Qwen3-ASR-0.6B")):
        import torch
        from qwen_asr import Qwen3ASRModel

        cuda = torch.cuda.is_available()
        self.model = Qwen3ASRModel.from_pretrained(
            model_path,
            max_inference_batch_size=1,
            dtype=torch.float16 if cuda else torch.float32,
            device_map="cuda:0" if cuda else "cpu",
            max_new_tokens=256,
        )
        self.lock = threading.Lock()

    def transcribe(self, wav: np.ndarray, prompt: str | None = None) -> ASRResult:
        t0 = time.perf_counter()
        with self.lock:
            res = self.model.transcribe(audio=(wav, config.SAMPLE_RATE), language="Korean")
        text = (res[0].text if res else "").strip()
        if _is_hallucination(text, len(wav) / config.SAMPLE_RATE):
            text = ""
        return ASRResult(text, [], time.perf_counter() - t0)


_engine = None
_engine_lock = threading.Lock()


def get_engine():
    global _engine
    with _engine_lock:
        if _engine is None:
            _engine = QwenEngine() if ASR_ENGINE == "qwen" else WhisperEngine()
            # warm-up: 첫 발화에서 CUDA 커널 컴파일/메모리 할당 지연이 생기지 않도록
            _engine.transcribe(np.zeros(config.SAMPLE_RATE, dtype=np.float32))
    return _engine


# ---------------------------------------------------------------------------
# 강제 분할된 발화 사이의 중복 텍스트 제거
# ---------------------------------------------------------------------------
def dedup_overlap(prev: str, cur: str, max_words: int = 6) -> str:
    """prev 끝 n단어 == cur 앞 n단어 이면 cur에서 잘라낸다 (가장 긴 n 우선)."""
    pw, cw = prev.split(), cur.split()
    for n in range(min(max_words, len(pw), len(cw)), 0, -1):
        if [w.strip(".,?!") for w in pw[-n:]] == [w.strip(".,?!") for w in cw[:n]]:
            return " ".join(cw[n:])
    return cur
