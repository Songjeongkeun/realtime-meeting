"""오디오 로딩/변환 공통 함수. 모든 내부 처리는 16kHz mono float32로 통일한다."""
from __future__ import annotations

from math import gcd
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

import config


def to_mono_16k(wav: np.ndarray, sr: int) -> np.ndarray:
    """(T,) 또는 (T, C) 배열을 16kHz mono float32로 변환한다."""
    wav = np.asarray(wav)
    if np.issubdtype(wav.dtype, np.integer):
        wav = wav.astype(np.float32) / np.iinfo(wav.dtype).max
    wav = wav.astype(np.float32)
    if wav.ndim == 2:
        wav = wav.mean(axis=1)
    if sr != config.SAMPLE_RATE:
        # 블로그 96일차의 np.interp(선형 보간)는 앨리어싱이 생긴다.
        # resample_poly는 저역통과 필터를 포함한 다상(polyphase) 리샘플링이다.
        g = gcd(sr, config.SAMPLE_RATE)
        wav = resample_poly(wav, config.SAMPLE_RATE // g, sr // g).astype(np.float32)
    return wav


def load_audio(path: str | Path) -> np.ndarray:
    wav, sr = sf.read(str(path), always_2d=True, dtype="float32")
    return to_mono_16k(wav, sr)


def save_wav(path: str | Path, wav: np.ndarray) -> None:
    sf.write(str(path), wav, config.SAMPLE_RATE, subtype="PCM_16")


def duration_sec(wav: np.ndarray) -> float:
    return len(wav) / config.SAMPLE_RATE
