"""테스트용 회의 음성 생성 (Windows 내장 TTS 'Microsoft Heami').

실제 사람 목소리가 없어도 파이프라인을 검증할 수 있도록
 - 화자 A: Heami 원음
 - 화자 B: Heami를 0.82배 속도로 재생해 음높이/음색을 낮춘 목소리
를 만들고, 무음·잡음·키보드 소리와 '한 발화 안에서 화자가 바뀌는 구간'을 섞는다.
정답 구간은 data/test/meeting_truth.json 에 저장한다.

실행: .venv\\Scripts\\python.exe scripts\\make_test_audio.py
"""
from __future__ import annotations

import json
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
from scipy.signal import resample_poly

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config  # noqa: E402
from core import audio  # noqa: E402

OUT = config.DATA_DIR / "test"
OUT.mkdir(parents=True, exist_ok=True)
SR = config.SAMPLE_RATE
rng = np.random.default_rng(0)


def tts(text: str) -> np.ndarray:
    with tempfile.TemporaryDirectory() as d:
        wav = Path(d) / "t.wav"
        txt = Path(d) / "t.txt"
        txt.write_text(text, encoding="utf-8")
        ps = (
            "Add-Type -AssemblyName System.Speech;"
            "$s=New-Object System.Speech.Synthesis.SpeechSynthesizer;"
            "$s.SelectVoice('Microsoft Heami Desktop');"
            f"$s.SetOutputToWaveFile('{wav}');"
            f"$s.Speak([IO.File]::ReadAllText('{txt}',[Text.Encoding]::UTF8));$s.Dispose()"
        )
        subprocess.run(["powershell", "-NoProfile", "-Command", ps], check=True)
        w = audio.load_audio(wav)
        idx = np.flatnonzero(np.abs(w) > 0.003)  # TTS 앞뒤 무음 제거
        return w[max(0, idx[0] - 800): idx[-1] + 800] if len(idx) else w


def voice_b(w: np.ndarray) -> np.ndarray:
    # 16000 → 19500 으로 늘린 뒤 16kHz로 재생 = 0.82배속, 음높이 약 3.4반음 낮아짐
    return resample_poly(w, 39, 32).astype(np.float32)


def silence(sec):
    return np.zeros(int(sec * SR), np.float32)


def noise(sec, level=0.03):
    return (rng.standard_normal(int(sec * SR)) * level).astype(np.float32)


def clicks(sec, n=12):
    x = np.zeros(int(sec * SR), np.float32)
    for p in rng.integers(0, len(x) - 400, n):
        x[p:p + 400] += (rng.standard_normal(400) * np.exp(-np.arange(400) / 60) * 0.5).astype(np.float32)
    return x


ENROLL_A = ("안녕하세요. 저는 기획팀 김민지입니다. 오늘 회의에서는 다음 분기 마케팅 예산과 "
            "신제품 출시 일정을 함께 논의하려고 합니다. 잘 부탁드립니다.")
ENROLL_B = ("반갑습니다. 개발팀 박준호입니다. 저는 서버 구조와 배포 일정을 담당하고 있고 "
            "이번 프로젝트에서는 인공지능 음성 인식 기능을 맡았습니다.")

SCRIPT = [
    ("A", "그럼 회의를 시작하겠습니다. 첫 번째 안건은 신제품 출시 일정입니다."),
    ("B", "개발 쪽에서는 다음 달 십오일까지 베타 버전을 완성할 수 있습니다."),
    ("NOISE", 2.0),
    ("A", "좋습니다. 그러면 출시일은 다음 달 말로 확정하겠습니다."),
    ("CLICKS", 2.0),
    ("B", "두 번째 안건으로 서버 비용 문제를 말씀드리겠습니다. 지금 클라우드 비용이 예상보다 삼십 퍼센트 정도 높습니다."),
    ("A+B", ("그 부분은 예산을 다시 검토해 봐야겠네요.", "네 제가 다음 주까지 비용 절감 방안을 정리해서 공유하겠습니다.")),
    ("SIL", 3.0),
    ("A", "마지막으로 결정 사항을 정리하겠습니다. 출시일은 다음 달 말이고 박준호 님이 비용 절감 방안을 준비합니다. 수고하셨습니다."),
]


LONG = [
    "이번 분기 실적을 간단히 보고드리겠습니다",
    "매출은 전년 대비 십이 퍼센트 증가했고",
    "영업이익은 원가 절감 덕분에 소폭 개선되었습니다",
    "다만 해외 법인의 환율 손실이 커서 순이익은 기대에 미치지 못했습니다",
    "다음 분기에는 물류 비용을 줄이고 신규 고객을 확보하는 데 집중하겠습니다",
    "자세한 수치는 회의 후에 자료로 공유드리겠습니다",
]


def main():
    print("등록용 음성 생성…")
    a = tts(ENROLL_A)
    b = voice_b(tts(ENROLL_B))
    audio.save_wav(OUT / "enroll_A.wav", a)
    audio.save_wav(OUT / "enroll_B.wav", b)

    print("회의 음성 생성…")
    parts, truth, t = [silence(1.0)], [], 1.0
    for kind, val in SCRIPT:
        if kind in ("A", "B"):
            w = tts(val)
            if kind == "B":
                w = voice_b(w)
            truth.append({"speaker": kind, "start": round(t, 2), "end": round(t + len(w) / SR, 2), "text": val})
            parts += [w, silence(0.8)]
            t += len(w) / SR + 0.8
        elif kind == "A+B":  # 쉼 없이 화자가 바뀜 → 한 VAD 발화 안에 두 화자
            wa, wb = tts(val[0]), voice_b(tts(val[1]))
            truth.append({"speaker": "A", "start": round(t, 2), "end": round(t + len(wa) / SR, 2), "text": val[0]})
            t += len(wa) / SR + 0.15
            truth.append({"speaker": "B", "start": round(t, 2), "end": round(t + len(wb) / SR, 2), "text": val[1]})
            parts += [wa, silence(0.15), wb, silence(0.8)]
            t += len(wb) / SR + 0.8
        else:
            w = {"NOISE": noise, "CLICKS": clicks, "SIL": silence}[kind](val)
            truth.append({"speaker": kind, "start": round(t, 2), "end": round(t + len(w) / SR, 2)})
            parts += [w, silence(0.5)]
            t += len(w) / SR + 0.5
    meeting = np.concatenate(parts)
    # 프레임 단위 정답 마스크: 말하는 구간 안의 '문장 사이 쉼'까지 구분한다
    clean = np.zeros_like(meeting)
    for tr in truth:
        if tr["speaker"] in ("A", "B"):
            a, b = int(tr["start"] * SR), int(tr["end"] * SR)
            clean[a:b] = meeting[a:b]
    F = 512
    nf = len(clean) // F
    mask = np.abs(clean[: nf * F]).reshape(nf, F).max(axis=1) > 0.003
    gap = 0
    for i in range(nf):  # 160ms 미만의 단어 사이 틈은 발화로 메운다
        if mask[i]:
            if 0 < gap < 5:
                mask[i - gap:i] = True
            gap = 0
        else:
            gap += 1
    np.save(OUT / "meeting_mask.npy", mask)
    meeting += (rng.standard_normal(len(meeting)) * 0.002).astype(np.float32)  # 약한 배경 잡음
    audio.save_wav(OUT / "meeting.wav", meeting)
    (OUT / "meeting_truth.json").write_text(json.dumps(truth, ensure_ascii=False, indent=2), encoding="utf-8")

    # 쉼 없이 25초 이상 이어지는 독백 → 최대 발화 길이(15초) 강제 분할 테스트
    long_parts = []
    for s in LONG:
        long_parts += [tts(s), silence(0.25)]
    audio.save_wav(OUT / "long.wav", np.concatenate([silence(0.5)] + long_parts + [silence(1.0)]))
    (OUT / "long_truth.txt").write_text(" ".join(LONG), encoding="utf-8")
    print(f"완료: {OUT}  (회의 {len(meeting) / SR:.1f}초)")


if __name__ == "__main__":
    main()
