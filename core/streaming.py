"""실시간 회의 파이프라인 (생산자/소비자 스레드 + 큐).

  [오디오 소스 콜백/스레드] --audio_q--> [VAD 스레드] --utt_q--> [처리 스레드] --> segments / DB
       (put만 하고 즉시 반환)              (32ms 프레임, 가벼움)      (화자 분리 + 식별 + ASR)

블로그 100일차의 'while True 안에서 그래프 재실행' 방식은 추론하는 동안 녹음을 받지 못해
데이터가 유실될 수 있다. 여기서는 녹음은 PortAudio 콜백에서 큐에 넣기만 하고,
무거운 추론은 별도 스레드에서 하므로 추론이 느려도 오디오는 큐에 쌓일 뿐 사라지지 않는다.
"""
from __future__ import annotations

import queue
import threading
import time
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np

import config
from core import audio, db
from core.asr import dedup_overlap, get_engine
from core.diarization import Diarizer, Turn, pyannote_turns
from core.speaker_registry import SpeakerRegistry
from core.vad import FRAME, StreamingVAD, Utterance

_STOP = object()
SR = config.SAMPLE_RATE


# ---------------------------------------------------------------------------
# 오디오 소스
# ---------------------------------------------------------------------------
class MicSource:
    """sounddevice 콜백 → 큐. 콜백 안에서는 복사 후 put_nowait만 한다."""

    def __init__(self, device=None):
        self.device = device
        self.stream = None
        self.overflows = 0
        self.dropped_blocks = 0
        self.device_sr = SR

    def start(self, out_q: queue.Queue):
        import sounddevice as sd

        def callback(indata, frames, t, status):
            if status.input_overflow:
                self.overflows += 1  # 드라이버 단에서 유실 발생 (콜백이 늦었음)
            block = indata[:, 0].copy()
            if self.device_sr != SR:
                block = audio.to_mono_16k(block, self.device_sr)
            try:
                out_q.put_nowait(block)
            except queue.Full:
                self.dropped_blocks += 1

        try:
            self.stream = sd.InputStream(samplerate=SR, channels=1, dtype="float32",
                                         blocksize=FRAME, device=self.device, callback=callback)
        except Exception:
            # 장치가 16kHz를 지원하지 않으면 기본 샘플레이트로 열고 직접 리샘플링
            info = sd.query_devices(self.device, "input")
            self.device_sr = int(info["default_samplerate"])
            self.stream = sd.InputStream(samplerate=self.device_sr, channels=1, dtype="float32",
                                         blocksize=int(FRAME * self.device_sr / SR),
                                         device=self.device, callback=callback)
        self.stream.start()

    def stop(self):
        if self.stream is not None:
            self.stream.stop()
            self.stream.close()
            self.stream = None


class FileSource:
    """파일을 마이크처럼 흘려보낸다. realtime=True면 실제 시간 속도로 재생(시뮬레이션)."""

    def __init__(self, path: str | Path, realtime: bool = True, speed: float = 1.0):
        self.wav = audio.load_audio(path)
        self.realtime = realtime
        self.speed = speed
        self.overflows = 0
        self.dropped_blocks = 0
        self._stop = threading.Event()
        self._thread = None
        self.finished = threading.Event()

    def start(self, out_q: queue.Queue):
        def run():
            t0 = time.perf_counter()
            for i in range(0, len(self.wav), FRAME):
                if self._stop.is_set():
                    break
                if self.realtime:
                    target = t0 + (i / SR) / self.speed
                    delay = target - time.perf_counter()
                    if delay > 0:
                        time.sleep(delay)
                    try:
                        out_q.put_nowait(self.wav[i:i + FRAME])
                    except queue.Full:
                        self.dropped_blocks += 1
                else:
                    out_q.put(self.wav[i:i + FRAME])  # 오프라인은 막혀도 기다린다
            self.finished.set()

        self._thread = threading.Thread(target=run, daemon=True, name="file-source")
        self._thread.start()

    def stop(self):
        self._stop.set()


# ---------------------------------------------------------------------------
# 결과
# ---------------------------------------------------------------------------
@dataclass
class Segment:
    start_sec: float
    end_sec: float
    speaker_id: int | None
    label: str
    text: str
    score: float
    latency_sec: float | None = None


def _snap_boundaries(turns: list[Turn], words, window: float = 0.6) -> None:
    """화자 경계(0.5초 hop 해상도)를 ±window 안에서 가장 긴 단어 사이 틈으로 옮긴다.
    사람은 말을 주고받을 때 단어 사이에 쉼을 두므로, 경계가 단어 한가운데를 가르지 않게 된다."""
    if len(turns) < 2 or len(words) < 2:
        return
    for i in range(len(turns) - 1):
        b = turns[i].end / SR
        best, best_gap = None, -1.0
        for w1, w2 in zip(words, words[1:]):
            mid = (w1.end + w2.start) / 2
            gap = w2.start - w1.end
            if abs(mid - b) <= window and gap > best_gap:
                best, best_gap = mid, gap
        if best is not None:
            pos = int(best * SR)
            lo = turns[i].start + int(0.3 * SR)
            hi = turns[i + 1].end - int(0.3 * SR)
            if lo < pos < hi:
                turns[i].end = turns[i + 1].start = pos


@dataclass
class Metrics:
    utterances: int = 0
    asr_calls: int = 0
    audio_sec: float = 0.0
    infer_sec: float = 0.0
    latencies: list[float] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)

    @property
    def rtf(self) -> float:
        return self.infer_sec / self.audio_sec if self.audio_sec else 0.0


# ---------------------------------------------------------------------------
# 회의 세션
# ---------------------------------------------------------------------------
class MeetingSession:
    def __init__(self, registry: SpeakerRegistry, title: str, source, *,
                 threshold: float | None = None, use_pyannote: bool = False,
                 db_path=None):
        self.registry = registry
        self.title = title.strip() or datetime.now().strftime("회의 %Y-%m-%d %H:%M")
        self.source = source
        self.db_path = db_path
        self.diarizer = Diarizer(registry, threshold)
        self.vad = StreamingVAD()
        self.audio_q: queue.Queue = queue.Queue(maxsize=int(120 * SR / FRAME))  # 최대 2분 버퍼
        self.utt_q: queue.Queue = queue.Queue()  # 발화는 절대 버리지 않는다
        self.segments: list[Segment] = []
        self.metrics = Metrics()
        self.lock = threading.Lock()
        self.done = threading.Event()
        self.started_at: datetime | None = None
        self._t0_wall = 0.0
        self._prev_text = ""
        self._last_label: tuple[int | None, str, float] | None = None
        self._threads: list[threading.Thread] = []
        self._precomputed: list[Turn] | None = None
        self.meeting_id: int | None = None

        if use_pyannote and isinstance(source, FileSource):
            self._precomputed = pyannote_turns(source.wav, self.diarizer)

    # ---- 수명 주기 ----
    def start(self) -> int:
        get_engine()  # 모델 로드 + warm-up 을 녹음 시작 전에 끝낸다
        _ = self.registry.embedder.model
        self.started_at = datetime.now()
        with db.get_connection(self.db_path) as conn:
            cur = conn.execute("INSERT INTO meetings (title, started_at) VALUES (?, ?)",
                               (self.title, self.started_at.isoformat(timespec="seconds")))
            self.meeting_id = cur.lastrowid
        self._threads = [
            threading.Thread(target=self._vad_loop, daemon=True, name="vad"),
            threading.Thread(target=self._proc_loop, daemon=True, name="proc"),
        ]
        for t in self._threads:
            t.start()
        self._t0_wall = time.time()
        self.source.start(self.audio_q)
        return self.meeting_id

    def stop(self, wait: float = 120.0):
        """녹음을 멈추고, 큐에 남은 발화까지 모두 처리한 뒤 종료한다."""
        self.source.stop()
        self.audio_q.put(_STOP)
        self.done.wait(wait)
        with db.get_connection(self.db_path) as conn:
            conn.execute("UPDATE meetings SET ended_at=? WHERE id=?",
                         (datetime.now().isoformat(timespec="seconds"), self.meeting_id))

    # ---- 스레드 1: VAD ----
    def _vad_loop(self):
        buf = np.zeros(0, dtype=np.float32)
        while True:
            block = self.audio_q.get()
            if block is _STOP:
                if len(buf):
                    pad = np.zeros(FRAME - len(buf), np.float32)
                    for u in self.vad.feed(np.concatenate([buf, pad])):
                        self.utt_q.put(u)
                for u in self.vad.flush():
                    self.utt_q.put(u)
                self.utt_q.put(_STOP)
                return
            buf = np.concatenate([buf, block])
            while len(buf) >= FRAME:
                frame, buf = buf[:FRAME], buf[FRAME:]
                for u in self.vad.feed(frame):
                    self.utt_q.put(u)

    # ---- 스레드 2: 화자 분리 + 식별 + ASR ----
    def _proc_loop(self):
        try:
            while True:
                u = self.utt_q.get()
                if u is _STOP:
                    return
                try:
                    self._process(u)
                except Exception as e:  # 한 발화 실패가 전체 회의를 멈추지 않게
                    self.metrics.errors.append(f"{u.start_sec:.1f}s: {type(e).__name__}: {e}")
        finally:
            self.done.set()

    def _turns_for(self, u: Utterance) -> list[Turn]:
        if self._precomputed is None:
            return self.diarizer.split(u.wav)
        out = []
        for t in self._precomputed:  # pyannote 결과를 이 발화 범위로 자른다
            s, e = max(t.start, u.start), min(t.end, u.end)
            if e - s > 0.2 * SR:
                out.append(Turn(s - u.start, e - u.start, t.speaker_id, t.label, t.score))
        return out or [Turn(0, len(u.wav), None, "", 0.0)]

    def _process(self, u: Utterance):
        t0 = time.perf_counter()
        turns = self._turns_for(u)
        # 1초 미만이라 식별이 안 된 구간은 직전 화자로 본다
        for t in turns:
            if not t.label:
                if self._last_label:
                    t.speaker_id, t.label, t.score = self._last_label
                else:
                    t.speaker_id, t.label, t.score = None, "미등록", 0.0

        engine = get_engine()
        overlap_sec = u.overlap / SR
        texts: list[str]
        if hasattr(engine, "model") and engine.name == "faster-whisper":
            # 발화 전체를 한 번에 인식(문맥 유지) → 단어 중심 시각으로 화자 구간에 배분
            r = engine.transcribe(u.wav, prompt=self._prev_text[-120:])
            self.metrics.asr_calls += 1
            _snap_boundaries(turns, r.words)
            buckets = [[] for _ in turns]
            for w in r.words:
                mid = (w.start + w.end) / 2
                if mid < overlap_sec:  # 앞 발화와 겹친 구간의 단어는 이미 앞에서 인식됨
                    continue
                idx = next((i for i, t in enumerate(turns) if mid * SR < t.end), len(turns) - 1)
                buckets[idx].append(w.text)
            texts = ["".join(b).strip() for b in buckets]
            if not r.words and r.text:
                texts = [r.text] + [""] * (len(turns) - 1)
        else:
            # 단어 타임스탬프가 없는 엔진: 화자 구간마다 따로 인식
            texts = []
            for t in turns:
                r = engine.transcribe(u.wav[t.start:t.end])
                self.metrics.asr_calls += 1
                texts.append(r.text)
            if u.overlap and texts:  # 강제 분할의 뒷부분: 겹친 0.2초에서 생긴 중복 제거
                texts[0] = dedup_overlap(self._prev_text, texts[0])

        infer = time.perf_counter() - t0
        latency = None
        if isinstance(self.source, MicSource) or getattr(self.source, "realtime", False):
            speed = getattr(self.source, "speed", 1.0)
            latency = time.time() - (self._t0_wall + u.end_sec / speed)

        new: list[Segment] = []
        for t, text in zip(turns, texts):
            text = text.strip()
            if not text:
                continue
            seg = Segment(
                start_sec=round(u.start_sec + t.start / SR, 2),
                end_sec=round(u.start_sec + t.end / SR, 2),
                speaker_id=t.speaker_id, label=t.label, text=text,
                score=round(t.score, 3), latency_sec=latency,
            )
            with self.lock:
                self.segments.append(seg)
            new.append(seg)
        if turns:
            lt = turns[-1]
            self._last_label = (lt.speaker_id, lt.label, lt.score)
        if any(texts):
            self._prev_text = " ".join(x for x in texts if x)

        self._insert_db(new)
        m = self.metrics
        m.utterances += 1
        m.audio_sec += u.duration
        m.infer_sec += infer
        if latency is not None:
            m.latencies.append(latency)

    # ---- DB ----
    def _insert_db(self, segs: list[Segment]):
        if not segs:
            return
        with db.get_connection(self.db_path) as conn:
            conn.executemany(
                """INSERT INTO segments (meeting_id, speaker_id, speaker_label, start_sec, end_sec, text, similarity)
                   VALUES (?,?,?,?,?,?,?)""",
                [(self.meeting_id, s.speaker_id, s.label, s.start_sec, s.end_sec, s.text, s.score) for s in segs])

    # ---- 화면 표시용 ----
    def clock(self, sec: float) -> str:
        base = self.started_at or datetime.now()
        return (base + timedelta(seconds=sec)).strftime("%H:%M:%S")

    def status(self) -> dict:
        m = self.metrics
        lat = m.latencies[-20:]
        return {
            "오디오 큐(블록)": self.audio_q.qsize(),
            "처리 대기 발화": self.utt_q.qsize(),
            "드라이버 overflow": self.source.overflows,
            "큐 가득참으로 버린 블록": self.source.dropped_blocks,
            "처리한 발화": m.utterances,
            "ASR 호출": m.asr_calls,
            "RTF(추론/오디오)": round(m.rtf, 3),
            "최근 평균 지연(초)": round(float(np.mean(lat)), 2) if lat else None,
            "오류": len(m.errors),
            **self.vad.stats.as_dict(),
        }

    def snapshot(self) -> list[Segment]:
        with self.lock:
            return list(self.segments)


def run_file(registry: SpeakerRegistry, path: str | Path, title: str = "",
             use_pyannote: bool = False, threshold: float | None = None) -> MeetingSession:
    """녹음 파일 전체를 같은 파이프라인으로 (실시간 대기 없이) 처리한다."""
    sess = MeetingSession(registry, title or Path(path).stem, FileSource(path, realtime=False),
                          threshold=threshold, use_pyannote=use_pyannote)
    sess.start()
    sess.source.finished.wait()
    sess.stop(wait=3600)
    return sess
