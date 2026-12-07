"""Silero VAD 래퍼 + 스트리밍 발화 분할기.

RMS(에너지) 대신 신경망 VAD로 '사람 목소리' 확률을 프레임(32ms)마다 계산한다.
이후 단계(화자 임베딩, ASR)는 여기서 나온 발화(Utterance)에 대해서만 실행되므로
무음/비음성 구간에 대한 모델 추론이 일어나지 않는다.
"""
from __future__ import annotations

import threading
from collections import deque
from dataclasses import dataclass, field

import numpy as np
import torch

import config

FRAME = 512  # Silero VAD는 16kHz에서 512샘플(32ms) 프레임을 받는다
FRAME_MS = FRAME * 1000 / config.SAMPLE_RATE

_shared_model = None
_lock = threading.Lock()


def _load():
    # torch.jit.load(경로)는 Windows에서 한글 경로("바탕 화면")를 열지 못한다(errno 42).
    # 파일을 파이썬으로 읽어 BytesIO로 넘기면 경로 인코딩 문제가 없다.
    import io
    from importlib.resources import files

    data = files("silero_vad").joinpath("data", "silero_vad.jit").read_bytes()
    model = torch.jit.load(io.BytesIO(data), map_location="cpu")
    model.eval()
    return model


def get_model():
    """일괄 처리용 공유 모델 (스트리밍은 세션마다 별도 인스턴스를 쓴다)."""
    global _shared_model
    with _lock:
        if _shared_model is None:
            _shared_model = _load()
    return _shared_model


# ---------------------------------------------------------------------------
# 일괄 처리 (화자 등록 등)
# ---------------------------------------------------------------------------
def speech_timestamps(
    wav: np.ndarray,
    threshold: float = 0.5,
    min_speech_ms: int = 250,
    min_silence_ms: int = 300,
    pad_ms: int = 100,
) -> list[tuple[int, int]]:
    """발화 구간 목록을 (start_sample, end_sample)로 반환한다."""
    from silero_vad import get_speech_timestamps

    model = get_model()
    with _lock:  # 모델 내부에 RNN 상태가 있으므로 동시 호출을 막는다
        ts = get_speech_timestamps(
            torch.from_numpy(np.ascontiguousarray(wav, dtype=np.float32)),
            model,
            threshold=threshold,
            sampling_rate=config.SAMPLE_RATE,
            min_speech_duration_ms=min_speech_ms,
            min_silence_duration_ms=min_silence_ms,
            speech_pad_ms=pad_ms,
        )
    return [(t["start"], t["end"]) for t in ts]


def extract_speech(wav: np.ndarray) -> tuple[np.ndarray, float]:
    """무음/비음성을 제거하고 발화 부분만 이어 붙인다. (음성, 발화 길이 초)"""
    ts = speech_timestamps(wav)
    if not ts:
        return np.zeros(0, dtype=np.float32), 0.0
    speech = np.concatenate([wav[s:e] for s, e in ts])
    return speech, len(speech) / config.SAMPLE_RATE


def frame_probs(wav: np.ndarray) -> np.ndarray:
    """프레임별 음성 확률 (분석/비교 실험용)."""
    model = _load()
    n = len(wav) // FRAME
    out = np.empty(n, dtype=np.float32)
    with torch.inference_mode():
        for i in range(n):
            out[i] = model(torch.from_numpy(wav[i * FRAME:(i + 1) * FRAME].copy()), config.SAMPLE_RATE).item()
    return out


def rms_frames(wav: np.ndarray) -> np.ndarray:
    n = len(wav) // FRAME
    f = wav[: n * FRAME].reshape(n, FRAME)
    return np.sqrt(np.mean(f**2, axis=1))


# ---------------------------------------------------------------------------
# 스트리밍 발화 분할기
# ---------------------------------------------------------------------------
@dataclass
class Utterance:
    start: int                 # 스트림 시작 기준 절대 샘플 위치
    end: int
    wav: np.ndarray
    forced_split: bool = False  # 최대 길이 때문에 강제로 잘린 경우
    overlap: int = 0            # 앞 발화와 겹치는 샘플 수 (강제 분할 시)

    @property
    def start_sec(self) -> float:
        return self.start / config.SAMPLE_RATE

    @property
    def end_sec(self) -> float:
        return self.end / config.SAMPLE_RATE

    @property
    def duration(self) -> float:
        return (self.end - self.start) / config.SAMPLE_RATE


@dataclass
class VADStats:
    frames: int = 0
    speech_frames: int = 0
    utterances: int = 0
    forced_splits: int = 0
    discarded_short: int = 0

    @property
    def speech_ratio(self) -> float:
        return self.speech_frames / self.frames if self.frames else 0.0

    def as_dict(self) -> dict:
        return {
            "처리 오디오(초)": round(self.frames * FRAME_MS / 1000, 1),
            "음성 판정 비율": f"{self.speech_ratio:.0%}",
            "발화 수": self.utterances,
            "강제 분할": self.forced_splits,
            "짧아서 버린 구간": self.discarded_short,
        }


@dataclass
class StreamingVAD:
    """32ms 프레임을 받아 히스테리시스 상태 머신으로 발화를 끊어 낸다.

    - 시작: prob >= on_threshold 가 start_frames 연속
    - 종료: prob <  off_threshold 가 min_silence_ms 이상 연속 (문장 끝의 쉼)
    - 최대 길이 초과: 최근 구간에서 음성 확률이 가장 낮은 프레임(숨 쉬는 지점)에서 강제 분할
    """

    on_threshold: float = 0.5
    off_threshold: float = 0.35
    start_frames: int = 2
    min_silence_ms: int = 500
    pre_pad_ms: int = 200
    post_pad_ms: int = 150
    min_utt_ms: int = 300
    max_utt_sec: float = 15.0
    split_search_sec: float = 4.0
    split_overlap_ms: int = 200
    stats: VADStats = field(default_factory=VADStats)

    def __post_init__(self):
        self.model = _load()
        self._silence_frames = int(self.min_silence_ms / FRAME_MS)
        self._post_pad = int(self.post_pad_ms / FRAME_MS)
        self._pre = deque(maxlen=max(1, int(self.pre_pad_ms / FRAME_MS)))
        self._min_frames = int(self.min_utt_ms / FRAME_MS)
        self._max_frames = int(self.max_utt_sec * 1000 / FRAME_MS)
        self._search = int(self.split_search_sec * 1000 / FRAME_MS)
        self._overlap = int(self.split_overlap_ms / FRAME_MS)
        self.reset()

    def reset(self):
        self.model.reset_states()
        self._pos = 0                  # 지금까지 받은 프레임 수
        self._in_speech = False
        self._run_on = 0
        self._run_off = 0
        self._frames: list[np.ndarray] = []
        self._probs: list[float] = []
        self._utt_start = 0            # 프레임 단위
        self._pre.clear()
        self._carry_overlap = 0

    # ---- 내부 ----
    def _emit(self, n_frames: int, forced: bool) -> Utterance | None:
        frames = self._frames[:n_frames]
        start = self._utt_start
        overlap = self._carry_overlap
        if forced:
            keep_from = max(0, n_frames - self._overlap)
            self._frames = self._frames[keep_from:]
            self._probs = self._probs[keep_from:]
            self._utt_start = start + keep_from
            self._carry_overlap = n_frames - keep_from
            self.stats.forced_splits += 1
        else:
            self._frames, self._probs = [], []
            self._carry_overlap = 0
        if len(frames) < self._min_frames:
            self.stats.discarded_short += 1
            return None
        self.stats.utterances += 1
        return Utterance(
            start=start * FRAME,
            end=(start + len(frames)) * FRAME,
            wav=np.concatenate(frames),
            forced_split=forced,
            overlap=overlap * FRAME,
        )

    # ---- 공개 API ----
    def feed(self, frame: np.ndarray) -> list[Utterance]:
        """정확히 FRAME 샘플을 넣는다. 확정된 발화 목록을 돌려준다."""
        out: list[Utterance] = []
        with torch.inference_mode():
            p = self.model(torch.from_numpy(frame), config.SAMPLE_RATE).item()
        self.stats.frames += 1
        idx = self._pos
        self._pos += 1

        if not self._in_speech:
            self._pre.append(frame)
            self._run_on = self._run_on + 1 if p >= self.on_threshold else 0
            if self._run_on >= self.start_frames:
                self._in_speech = True
                self._frames = list(self._pre)
                self._probs = [1.0] * len(self._frames)
                self._utt_start = idx - len(self._frames) + 1
                self._run_off = 0
                self._pre.clear()
            return out

        # 발화 중
        self.stats.speech_frames += 1
        self._frames.append(frame)
        self._probs.append(p)
        self._run_off = self._run_off + 1 if p < self.off_threshold else 0

        if self._run_off >= self._silence_frames:
            # 침묵이 충분히 길다: 뒤 padding만 남기고 발화 종료
            n = len(self._frames) - self._run_off + self._post_pad
            u = self._emit(max(1, n), forced=False)
            if u:
                out.append(u)
            self._in_speech = False
            self._run_on = 0
        elif len(self._frames) >= self._max_frames:
            # 너무 길다: 최근 split_search_sec 안에서 가장 조용한 지점에서 자른다
            lo = max(self._min_frames, len(self._probs) - self._search)
            cut = lo + int(np.argmin(self._probs[lo:-1])) + 1
            u = self._emit(cut, forced=True)
            if u:
                out.append(u)
        return out

    def flush(self) -> list[Utterance]:
        """스트림 종료 시 남은 발화를 내보낸다."""
        if self._in_speech and self._frames:
            u = self._emit(len(self._frames), forced=False)
            self._in_speech = False
            return [u] if u else []
        return []
