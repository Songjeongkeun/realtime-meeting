"""화자 임베딩 추출기.

백엔드
 - ecapa   : speechbrain/spkrec-ecapa-voxceleb (192차원, HF 토큰 불필요)
 - pyannote: pyannote/embedding (512차원, 블로그 98일차와 동일, HF 토큰 필요)

반환 벡터는 항상 L2 정규화되어 있으므로 내적 = 코사인 유사도다.
"""
from __future__ import annotations

import threading

import numpy as np
import torch

import config

MIN_EMBED_SEC = 1.0


class SpeakerEmbedder:
    def __init__(self, backend: str | None = None):
        self.backend = backend or config.EMBEDDING_BACKEND
        self.device = "cuda:0" if torch.cuda.is_available() else "cpu"
        self._model = None
        self._lock = threading.Lock()

    # ---- 모델 로딩 (최초 1회) ----
    def _load(self):
        if self.backend == "ecapa":
            from speechbrain.inference.speaker import EncoderClassifier
            from speechbrain.utils.fetching import LocalStrategy

            return EncoderClassifier.from_hparams(
                source="speechbrain/spkrec-ecapa-voxceleb",
                savedir=str(config.MODEL_CACHE_DIR / "spkrec-ecapa-voxceleb"),
                run_opts={"device": self.device},
                # Windows는 일반 계정에서 symlink를 만들 수 없어 복사 방식 사용
                local_strategy=LocalStrategy.COPY,
            )
        if self.backend == "pyannote":
            from pyannote.audio import Inference, Model

            if not config.HF_TOKEN:
                raise RuntimeError("pyannote 백엔드는 .env에 HF_TOKEN이 필요합니다.")
            model = Model.from_pretrained("pyannote/embedding", token=config.HF_TOKEN)
            inf = Inference(model, window="whole")
            inf.to(torch.device(self.device))
            return inf
        raise ValueError(f"알 수 없는 EMBEDDING_BACKEND: {self.backend}")

    @property
    def model(self):
        with self._lock:
            if self._model is None:
                self._model = self._load()
        return self._model

    # ---- 추론 ----
    @torch.inference_mode()
    def embed(self, wav: np.ndarray) -> np.ndarray:
        if len(wav) < MIN_EMBED_SEC * config.SAMPLE_RATE:
            raise ValueError(f"임베딩에는 최소 {MIN_EMBED_SEC:.0f}초 이상의 음성이 필요합니다.")
        model = self.model
        x = torch.from_numpy(np.ascontiguousarray(wav, dtype=np.float32)).unsqueeze(0)
        with self._lock:
            if self.backend == "ecapa":
                emb = model.encode_batch(x.to(self.device)).squeeze().cpu().numpy()
            else:
                emb = np.asarray(model({"waveform": x, "sample_rate": config.SAMPLE_RATE}))
        emb = emb.astype(np.float32).ravel()
        return emb / (np.linalg.norm(emb) + 1e-9)

    @torch.inference_mode()
    def embed_batch(self, windows: np.ndarray) -> np.ndarray:
        """같은 길이의 창 여러 개 (B, T) → (B, D). 화자 전환 탐지용."""
        if len(windows) == 0:
            return np.zeros((0, 0), np.float32)
        model = self.model
        x = torch.from_numpy(np.ascontiguousarray(windows, dtype=np.float32))
        with self._lock:
            if self.backend == "ecapa":
                embs = model.encode_batch(x.to(self.device)).squeeze(1).cpu().numpy()
            else:
                embs = np.stack([
                    np.asarray(model({"waveform": w[None], "sample_rate": config.SAMPLE_RATE}))
                    for w in x
                ])
        embs = embs.astype(np.float32).reshape(len(windows), -1)
        return embs / (np.linalg.norm(embs, axis=1, keepdims=True) + 1e-9)


_default: SpeakerEmbedder | None = None


def get_embedder() -> SpeakerEmbedder:
    global _default
    if _default is None:
        _default = SpeakerEmbedder()
    return _default
