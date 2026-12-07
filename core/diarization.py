"""발화 내 다중 화자 분리 + 등록 화자 식별.

실시간 모드 (기본, 추가 모델/토큰 불필요)
  1. VAD 발화를 1.5초 창 / 0.5초 hop으로 나눠 화자 임베딩을 배치로 계산
  2. 각 창을 [등록 화자 + 이번 회의에서 나온 미등록 화자] 중 가장 가까운 쪽으로 라벨링
  3. 다수결 필터로 튀는 라벨 제거 → 같은 라벨 연속 구간 병합 → 너무 짧은 구간은 이웃에 흡수
  4. 병합된 구간 전체로 임베딩을 다시 계산해 최종 식별 (창 하나보다 훨씬 안정적)

파일 정밀 모드 (선택, HF_TOKEN 필요)
  pyannote speaker-diarization-community-1 로 전체 녹음을 분리한 뒤 같은 방식으로 식별.
"""
from __future__ import annotations

import threading
from dataclasses import dataclass

import numpy as np

import config
from core.embedding import SpeakerEmbedder
from core.speaker_registry import SpeakerRegistry

WIN_SEC = 1.5
HOP_SEC = 0.5
MIN_TURN_SEC = 1.0


@dataclass
class Turn:
    start: int  # 발화 내부 샘플 위치
    end: int
    speaker_id: int | None
    label: str
    score: float

    @property
    def duration(self) -> float:
        return (self.end - self.start) / config.SAMPLE_RATE


class SessionSpeakers:
    """한 회의 안에서 미등록 화자를 '미등록1, 미등록2…'로 일관되게 추적한다."""

    def __init__(self, threshold: float):
        self.threshold = threshold
        self.labels: list[str] = []
        self.cents: list[np.ndarray] = []
        self.counts: list[int] = []
        self.lock = threading.Lock()

    def match(self, emb: np.ndarray) -> tuple[int | None, float]:
        with self.lock:
            if not self.cents:
                return None, 0.0
            sims = np.stack(self.cents) @ emb
            i = int(np.argmax(sims))
            return (i if sims[i] >= self.threshold else None), float(sims[i])

    def assign(self, emb: np.ndarray) -> tuple[str, float]:
        i, s = self.match(emb)
        with self.lock:
            if i is None:
                self.labels.append(f"미등록{len(self.labels) + 1}")
                self.cents.append(emb.copy())
                self.counts.append(1)
                return self.labels[-1], s
            # centroid 온라인 갱신
            n = self.counts[i]
            c = (self.cents[i] * n + emb) / (n + 1)
            self.cents[i] = c / (np.linalg.norm(c) + 1e-9)
            self.counts[i] = n + 1
            return self.labels[i], s


def _majority(labels: list, k: int = 3) -> list:
    if len(labels) < k:
        return labels
    out = list(labels)
    h = k // 2
    for i in range(h, len(labels) - h):
        win = labels[i - h:i + h + 1]
        out[i] = max(set(win), key=win.count)
    return out


class Diarizer:
    def __init__(self, registry: SpeakerRegistry, threshold: float | None = None):
        self.registry = registry
        self.threshold = config.SPEAKER_THRESHOLD if threshold is None else threshold
        self.session = SessionSpeakers(self.threshold)

    @property
    def embedder(self) -> SpeakerEmbedder:
        return self.registry.embedder

    def new_session(self):
        self.session = SessionSpeakers(self.threshold)

    # ---- 최종 식별 (등록 화자 → 실패 시 세션 미등록 화자) ----
    def identify(self, emb: np.ndarray) -> tuple[int | None, str, float]:
        m = self.registry.identify(emb, self.threshold)
        if m.known:
            return m.speaker_id, m.name, m.score
        label, s = self.session.assign(emb)
        return None, label, max(m.score, s)

    def _window_label(self, emb: np.ndarray):
        m = self.registry.identify(emb, self.threshold)
        if m.known:
            return ("K", m.speaker_id)
        i, _ = self.session.match(emb)
        return ("U", i) if i is not None else ("N", None)  # N = 처음 보는 목소리

    # ---- 발화 하나를 화자 구간으로 분리 ----
    def split(self, wav: np.ndarray) -> list[Turn]:
        sr = config.SAMPLE_RATE
        win, hop = int(WIN_SEC * sr), int(HOP_SEC * sr)
        n = len(wav)

        if n < 2 * win:  # 3초 미만: 화자 전환 가능성이 낮으므로 통째로 식별
            if n < int(0.5 * sr):  # 0.5초 미만은 판단 불가 → 직전 화자에게 붙인다
                return [Turn(0, n, None, "", 0.0)]
            if n < sr:
                # 짧은 맞장구("네", "좋습니다")는 반복해 1초 이상으로 만든 뒤
                # 등록 화자와 확실히 맞을 때만 채택, 아니면 직전 화자로 둔다
                emb = self.embedder.embed(np.tile(wav, int(np.ceil(sr * 1.2 / n))))
                m = self.registry.identify(emb, self.threshold)
                if m.known:
                    return [Turn(0, n, m.speaker_id, m.name, m.score)]
                return [Turn(0, n, None, "", 0.0)]
            sid, label, s = self.identify(self.embedder.embed(wav))
            return [Turn(0, n, sid, label, s)]

        starts = list(range(0, n - win + 1, hop))
        embs = self.embedder.embed_batch(np.stack([wav[s:s + win] for s in starts]))
        labels = _majority([self._window_label(e) for e in embs])

        # 각 창은 자기 중심 hop 구간을 대표한다
        centers = [s + win // 2 for s in starts]
        bounds = [0] + [(a + b) // 2 for a, b in zip(centers, centers[1:])] + [n]
        raw: list[list] = []  # [start, end, label]
        for i, lab in enumerate(labels):
            if raw and raw[-1][2] == lab:
                raw[-1][1] = bounds[i + 1]
            else:
                raw.append([bounds[i], bounds[i + 1], lab])

        # 너무 짧은 구간은 더 긴 이웃에 흡수
        min_len = int(MIN_TURN_SEC * sr)
        changed = True
        while changed and len(raw) > 1:
            changed = False
            for i, seg in enumerate(raw):
                if seg[1] - seg[0] < min_len:
                    if i == 0:
                        raw[1][0] = seg[0]
                    elif i == len(raw) - 1 or (raw[i - 1][1] - raw[i - 1][0]) >= (raw[i + 1][1] - raw[i + 1][0]):
                        raw[i - 1][1] = seg[1]
                    else:
                        raw[i + 1][0] = seg[0]
                    raw.pop(i)
                    changed = True
                    break
            # 흡수 후 이웃 라벨이 같아졌으면 합치기
            merged = [raw[0]]
            for seg in raw[1:]:
                if seg[2] == merged[-1][2]:
                    merged[-1][1] = seg[1]
                else:
                    merged.append(seg)
            raw = merged

        # 구간 전체로 다시 임베딩해서 최종 식별
        turns: list[Turn] = []
        for s, e, _ in raw:
            sid, label, score = self.identify(self.embedder.embed(wav[s:e]))
            if turns and turns[-1].label == label:
                turns[-1].end = e
            else:
                turns.append(Turn(s, e, sid, label, score))
        return turns


# ---------------------------------------------------------------------------
# 선택: pyannote 전체 파일 분리
# ---------------------------------------------------------------------------
def pyannote_available() -> bool:
    if not config.HF_TOKEN:
        return False
    try:
        import pyannote.audio  # noqa: F401
    except Exception:
        return False
    return True


_pipeline = None


def pyannote_turns(wav: np.ndarray, diarizer: Diarizer) -> list[Turn]:
    """pyannote로 전체 녹음을 분리하고 라벨별로 등록 화자를 매칭한다."""
    global _pipeline
    import torch
    from pyannote.audio import Pipeline

    if _pipeline is None:
        _pipeline = Pipeline.from_pretrained("pyannote/speaker-diarization-community-1", token=config.HF_TOKEN)
        if torch.cuda.is_available():
            _pipeline.to(torch.device("cuda"))
    out = _pipeline({"waveform": torch.from_numpy(wav)[None], "sample_rate": config.SAMPLE_RATE})
    ann = getattr(out, "exclusive_speaker_diarization", out)
    sr = config.SAMPLE_RATE
    by_label: dict[str, list[tuple[int, int]]] = {}
    for seg, _, label in ann.itertracks(yield_label=True):
        by_label.setdefault(label, []).append((int(seg.start * sr), int(seg.end * sr)))
    names: dict[str, tuple[int | None, str, float]] = {}
    for label, segs in by_label.items():
        speech = np.concatenate([wav[s:e] for s, e in segs])
        names[label] = diarizer.identify(diarizer.embedder.embed(speech)) if len(speech) >= sr else (None, label, 0.0)
    turns = [Turn(s, e, *names[label]) for label, segs in by_label.items() for s, e in segs]
    return sorted(turns, key=lambda t: t.start)
