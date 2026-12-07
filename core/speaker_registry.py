"""화자 등록/조회/수정/삭제 + 식별.

- 한 화자에 여러 개의 음성 샘플(임베딩)을 저장한다.
- 식별에는 샘플 임베딩 평균을 다시 L2 정규화한 centroid를 쓴다.
- 원본 wav를 함께 저장해 두므로 임베딩 모델을 바꿔도 recompute_all()로 재계산할 수 있다.
"""
from __future__ import annotations

import threading
import uuid
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

import config
from core import audio, db, vad
from core.embedding import SpeakerEmbedder, get_embedder


class RegistryError(ValueError):
    """사용자에게 그대로 보여줄 수 있는 등록/수정 오류."""


@dataclass
class Speaker:
    id: int
    name: str
    memo: str
    n_samples: int
    total_speech_sec: float
    created_at: str
    updated_at: str


@dataclass
class EnrollResult:
    speaker_id: int
    name: str
    speech_sec: float
    warnings: list[str] = field(default_factory=list)


@dataclass
class Match:
    speaker_id: int | None
    name: str
    score: float  # 가장 가까운 등록 화자와의 코사인 유사도

    @property
    def known(self) -> bool:
        return self.speaker_id is not None


class SpeakerRegistry:
    def __init__(self, embedder: SpeakerEmbedder | None = None, db_path=None):
        self.db_path = db_path
        # 기본 DB가 아니면(테스트 등) 그 DB 옆에 음성을 저장해 실제 데이터와 섞이지 않게 한다
        self.wav_dir = (Path(db_path).parent / "speakers") if db_path else config.SPEAKER_WAV_DIR
        self.wav_dir.mkdir(parents=True, exist_ok=True)
        self._embedder = embedder
        self._lock = threading.RLock()
        self._ids: list[int] = []
        self._names: list[str] = []
        self._centroids = np.zeros((0, 0), dtype=np.float32)
        db.init_db(self.db_path)
        self.reload_cache()

    @property
    def embedder(self) -> SpeakerEmbedder:
        if self._embedder is None:
            self._embedder = get_embedder()
        return self._embedder

    @property
    def backend(self) -> str:
        return self._embedder.backend if self._embedder else config.EMBEDDING_BACKEND

    # ------------------------------------------------------------------ cache
    def reload_cache(self) -> None:
        """DB에서 centroid를 다시 계산해 메모리에 올린다."""
        with db.get_connection(self.db_path) as conn:
            rows = conn.execute(
                """SELECT s.id, s.name, ss.embedding
                   FROM speakers s JOIN speaker_samples ss ON ss.speaker_id = s.id
                   WHERE ss.backend = ? ORDER BY s.id""",
                (self.backend,),
            ).fetchall()
        groups: dict[int, tuple[str, list[np.ndarray]]] = {}
        for r in rows:
            groups.setdefault(r["id"], (r["name"], []))[1].append(db.blob_to_emb(r["embedding"]))
        ids, names, cents = [], [], []
        for sid, (name, embs) in groups.items():
            c = np.mean(embs, axis=0)
            cents.append(c / (np.linalg.norm(c) + 1e-9))
            ids.append(sid)
            names.append(name)
        with self._lock:
            self._ids, self._names = ids, names
            self._centroids = np.stack(cents).astype(np.float32) if cents else np.zeros((0, 0), np.float32)

    # ------------------------------------------------------------------ helpers
    def _prepare(self, wav: np.ndarray) -> tuple[np.ndarray, float]:
        """VAD로 발화만 골라 임베딩한다. (임베딩, 발화 초)"""
        speech, speech_sec = vad.extract_speech(wav)
        if speech_sec < config.MIN_ENROLL_SPEECH_SEC:
            raise RegistryError(
                f"인식된 발화가 {speech_sec:.1f}초뿐입니다. "
                f"최소 {config.MIN_ENROLL_SPEECH_SEC:.0f}초 이상 또렷하게 말해 주세요."
            )
        return self.embedder.embed(speech), speech_sec

    def _save_wav(self, wav: np.ndarray) -> str:
        path = self.wav_dir / f"{uuid.uuid4().hex}.wav"
        audio.save_wav(path, wav)
        try:
            return str(path.relative_to(config.BASE_DIR))  # 프로젝트 폴더를 옮겨도 동작하도록 상대 경로
        except ValueError:
            return str(path)

    def _insert_sample(self, conn, speaker_id: int, wav: np.ndarray, emb: np.ndarray, speech_sec: float):
        conn.execute(
            """INSERT INTO speaker_samples
               (speaker_id, embedding, dim, backend, wav_path, duration, speech_sec, created_at)
               VALUES (?,?,?,?,?,?,?,?)""",
            (speaker_id, db.emb_to_blob(emb), emb.size, self.backend,
             self._save_wav(wav), audio.duration_sec(wav), speech_sec, db.now()),
        )

    def _duplicate_warnings(self, emb: np.ndarray, exclude_id: int | None) -> list[str]:
        out = []
        with self._lock:
            if self._centroids.size == 0:
                return out
            sims = self._centroids @ emb
            for sid, name, s in zip(self._ids, self._names, sims):
                if sid != exclude_id and s >= config.DUPLICATE_WARN_SIM:
                    out.append(f"'{name}'님과 목소리가 매우 비슷합니다(유사도 {s:.2f}). 같은 사람인지 확인하세요.")
        return out

    @staticmethod
    def _clean_name(name: str) -> str:
        name = (name or "").strip()
        if not name:
            raise RegistryError("이름을 입력해 주세요.")
        if len(name) > 30:
            raise RegistryError("이름은 30자 이하로 입력해 주세요.")
        return name

    # ------------------------------------------------------------------ Create
    def register(self, name: str, wav: np.ndarray, memo: str = "") -> EnrollResult:
        name = self._clean_name(name)
        if self.get_by_name(name):
            raise RegistryError(f"'{name}'은(는) 이미 등록된 이름입니다. 샘플 추가를 이용하세요.")
        emb, speech_sec = self._prepare(wav)
        warnings = self._duplicate_warnings(emb, exclude_id=None)
        ts = db.now()
        with db.get_connection(self.db_path) as conn:
            cur = conn.execute(
                "INSERT INTO speakers (name, memo, created_at, updated_at) VALUES (?,?,?,?)",
                (name, memo.strip(), ts, ts),
            )
            sid = cur.lastrowid
            self._insert_sample(conn, sid, wav, emb, speech_sec)
        self.reload_cache()
        return EnrollResult(sid, name, speech_sec, warnings)

    def add_sample(self, speaker_id: int, wav: np.ndarray) -> EnrollResult:
        sp = self.get(speaker_id)
        if sp is None:
            raise RegistryError("존재하지 않는 화자입니다.")
        emb, speech_sec = self._prepare(wav)
        warnings = self._duplicate_warnings(emb, exclude_id=speaker_id)
        # 자기 자신과 너무 다르면 다른 사람의 녹음일 수 있다
        own = self.centroid(speaker_id)
        if own is not None and float(own @ emb) < config.SPEAKER_THRESHOLD:
            warnings.append(
                f"기존 '{sp.name}' 샘플과 유사도가 {float(own @ emb):.2f}로 낮습니다. 같은 사람의 녹음인지 확인하세요."
            )
        with db.get_connection(self.db_path) as conn:
            self._insert_sample(conn, speaker_id, wav, emb, speech_sec)
            conn.execute("UPDATE speakers SET updated_at=? WHERE id=?", (db.now(), speaker_id))
        self.reload_cache()
        return EnrollResult(speaker_id, sp.name, speech_sec, warnings)

    # ------------------------------------------------------------------ Read
    _LIST_SQL = """
        SELECT s.id, s.name, s.memo, s.created_at, s.updated_at,
               COUNT(ss.id) AS n_samples, COALESCE(SUM(ss.speech_sec), 0) AS total_speech_sec
        FROM speakers s LEFT JOIN speaker_samples ss ON ss.speaker_id = s.id
    """

    def list(self) -> list[Speaker]:
        with db.get_connection(self.db_path) as conn:
            rows = conn.execute(self._LIST_SQL + " GROUP BY s.id ORDER BY s.id").fetchall()
        return [Speaker(**dict(r)) for r in rows]

    def get(self, speaker_id: int) -> Speaker | None:
        with db.get_connection(self.db_path) as conn:
            r = conn.execute(self._LIST_SQL + " WHERE s.id=? GROUP BY s.id", (speaker_id,)).fetchone()
        return Speaker(**dict(r)) if r else None

    def get_by_name(self, name: str) -> Speaker | None:
        with db.get_connection(self.db_path) as conn:
            r = conn.execute("SELECT id FROM speakers WHERE name=?", (name.strip(),)).fetchone()
        return self.get(r["id"]) if r else None

    def centroid(self, speaker_id: int) -> np.ndarray | None:
        with self._lock:
            if speaker_id in self._ids:
                return self._centroids[self._ids.index(speaker_id)].copy()
        return None

    # ------------------------------------------------------------------ Update
    def update(self, speaker_id: int, name: str | None = None, memo: str | None = None) -> Speaker:
        sp = self.get(speaker_id)
        if sp is None:
            raise RegistryError("존재하지 않는 화자입니다.")
        new_name = self._clean_name(name) if name is not None else sp.name
        other = self.get_by_name(new_name)
        if other and other.id != speaker_id:
            raise RegistryError(f"'{new_name}'은(는) 이미 다른 화자가 사용 중입니다.")
        with db.get_connection(self.db_path) as conn:
            conn.execute(
                "UPDATE speakers SET name=?, memo=?, updated_at=? WHERE id=?",
                (new_name, sp.memo if memo is None else memo.strip(), db.now(), speaker_id),
            )
        self.reload_cache()
        return self.get(speaker_id)

    # ------------------------------------------------------------------ Delete
    def delete(self, speaker_id: int) -> None:
        with db.get_connection(self.db_path) as conn:
            paths = [r["wav_path"] for r in conn.execute(
                "SELECT wav_path FROM speaker_samples WHERE speaker_id=?", (speaker_id,))]
            cur = conn.execute("DELETE FROM speakers WHERE id=?", (speaker_id,))  # 샘플은 CASCADE
            if cur.rowcount == 0:
                raise RegistryError("존재하지 않는 화자입니다.")
        for p in paths:
            (config.BASE_DIR / p).unlink(missing_ok=True)
        self.reload_cache()

    # ------------------------------------------------------------------ Identify
    def identify(self, emb: np.ndarray, threshold: float | None = None) -> Match:
        thr = config.SPEAKER_THRESHOLD if threshold is None else threshold
        with self._lock:
            if self._centroids.size == 0:
                return Match(None, "미등록", 0.0)
            sims = self._centroids @ emb
            i = int(np.argmax(sims))
            best, sid, name = float(sims[i]), self._ids[i], self._names[i]
        return Match(sid, name, best) if best >= thr else Match(None, "미등록", best)

    def scores(self, emb: np.ndarray) -> dict[str, float]:
        with self._lock:
            if self._centroids.size == 0:
                return {}
            return {n: float(s) for n, s in zip(self._names, self._centroids @ emb)}

    def identify_wav(self, wav: np.ndarray, threshold: float | None = None) -> Match:
        speech, _ = vad.extract_speech(wav)
        return self.identify(self.embedder.embed(speech), threshold)

    # ------------------------------------------------------------------ Maintenance
    def recompute_all(self) -> int:
        """저장된 wav로 현재 백엔드의 임베딩을 다시 계산한다 (모델 교체 시)."""
        with db.get_connection(self.db_path) as conn:
            rows = conn.execute("SELECT id, wav_path FROM speaker_samples").fetchall()
        n = 0
        for r in rows:
            wav = audio.load_audio(config.BASE_DIR / r["wav_path"])
            speech, _ = vad.extract_speech(wav)
            emb = self.embedder.embed(speech)
            with db.get_connection(self.db_path) as conn:
                conn.execute(
                    "UPDATE speaker_samples SET embedding=?, dim=?, backend=? WHERE id=?",
                    (db.emb_to_blob(emb), emb.size, self.backend, r["id"]),
                )
            n += 1
        self.reload_cache()
        return n
