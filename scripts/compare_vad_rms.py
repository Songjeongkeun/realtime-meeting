"""2단계 분석: RMS 무음 판단 vs Silero VAD.

정답(meeting_truth.json)과 프레임(32ms) 단위로 비교하고,
'고정 5초 청크 + RMS 게이트'(블로그 방식)와 'VAD 발화 단위'의 모델 추론량을 비교한다.
결과는 docs/vad_comparison.md 에 저장한다.

실행: .venv\\Scripts\\python.exe scripts\\compare_vad_rms.py [wav] [truth.json]
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config  # noqa: E402
from core import audio, vad  # noqa: E402

T = config.DATA_DIR / "test"
wav_path = Path(sys.argv[1]) if len(sys.argv) > 1 else T / "meeting.wav"
truth_path = Path(sys.argv[2]) if len(sys.argv) > 2 else T / "meeting_truth.json"
wav = audio.load_audio(wav_path)
truth = json.loads(truth_path.read_text(encoding="utf-8"))
FS = vad.FRAME / config.SAMPLE_RATE  # 프레임 길이(초)
n = len(wav) // vad.FRAME

y = np.zeros(n, bool)           # 정답: 사람 발화
noise_mask = np.zeros(n, bool)  # 잡음/키보드 구간
for t in truth:
    a, b = int(t["start"] / FS), int(t["end"] / FS)
    if t["speaker"] in ("A", "B"):
        y[a:b] = True
    elif t["speaker"] in ("NOISE", "CLICKS"):
        noise_mask[a:b] = True

mask_path = truth_path.with_name(truth_path.stem.replace("_truth", "") + "_mask.npy")
if mask_path.exists():  # 문장 사이 쉼까지 반영한 프레임 정답
    m = np.load(mask_path)[:n]
    y = np.zeros(n, bool)
    y[: len(m)] = m

rms = vad.rms_frames(wav)
prob = vad.frame_probs(wav)
preds = {
    "RMS > 0.01 (블로그 96일차)": rms > 0.01,
    "RMS > 0.0008 (블로그 98일차)": rms > 0.0008,
    "RMS > 0.03": rms > 0.03,
    "Silero VAD p > 0.5": prob > 0.5,
}


def scores(p):
    tp, fp, fn = (p & y).sum(), (p & ~y).sum(), (~p & y).sum()
    prec = tp / (tp + fp) if tp + fp else 0
    rec = tp / (tp + fn) if tp + fn else 0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0
    noise_fp = (p & noise_mask).sum() / max(noise_mask.sum(), 1)
    return prec, rec, f1, noise_fp


lines = ["# RMS vs Silero VAD 비교", "",
         f"- 입력: `{wav_path.name}` ({len(wav) / config.SAMPLE_RATE:.1f}초), 정답 발화 비율 {y.mean():.0%}",
         "- 프레임: 32ms, 잡음 오탐률 = 잡음/키보드 구간 중 '음성'으로 판정한 비율", "",
         "| 방식 | Precision | Recall | F1 | 잡음 오탐률 |", "|---|---|---|---|---|"]
for name, p in preds.items():
    pr, rc, f1, nf = scores(p)
    lines.append(f"| {name} | {pr:.2f} | {rc:.2f} | {f1:.2f} | {nf:.0%} |")

# 추론량 비교
CH = 5.0
chunk = int(CH * config.SAMPLE_RATE)
chunks = [wav[i:i + chunk] for i in range(0, len(wav), chunk)]
sent = [c for c in chunks if np.sqrt(np.mean(c**2)) >= 0.01]
sv = vad.StreamingVAD()
utts = []
for i in range(n):
    utts += sv.feed(wav[i * vad.FRAME:(i + 1) * vad.FRAME].copy())
utts += sv.flush()
speech_in_sent = 0.0
for i, c in enumerate(chunks):
    if np.sqrt(np.mean(c**2)) >= 0.01:
        a, b = int(i * CH / FS), int((i + 1) * CH / FS)
        speech_in_sent += y[a:b].sum() * FS

lines += ["", "## 모델 추론량 (ASR/임베딩에 들어가는 오디오)", "",
          "| 방식 | 추론 호출 수 | 추론 오디오(초) | 그중 실제 발화 비율 |", "|---|---|---|---|",
          f"| 고정 {CH:.0f}초 청크 + RMS≥0.01 게이트 | {len(sent)} | {len(sent) * CH:.1f} | "
          f"{speech_in_sent / max(len(sent) * CH, 1e-9):.0%} |",
          f"| Silero VAD 발화 단위 | {len(utts)} | {sum(u.duration for u in utts):.1f} | "
          f"{sum(y[int(u.start_sec / FS):int(u.end_sec / FS)].sum() * FS for u in utts) / max(sum(u.duration for u in utts), 1e-9):.0%} |",
          "", "## VAD 발화 구간", "", "| # | 시작 | 종료 | 길이 |", "|---|---|---|---|"]
for i, u in enumerate(utts, 1):
    lines.append(f"| {i} | {u.start_sec:.2f} | {u.end_sec:.2f} | {u.duration:.2f} |")

# 고정 청크 경계가 발화를 자르는 횟수
cuts = sum(1 for k in range(1, len(chunks)) if y[min(int(k * CH / FS), n - 1)])
lines += ["", f"- 고정 {CH:.0f}초 청크 경계 {len(chunks) - 1}개 중 **{cuts}개가 발화 도중**에 떨어짐 (문장 잘림 원인)",
          f"- VAD 분할 경계 중 발화 도중에 떨어진 경계: "
          f"{sum(1 for u in utts[:-1] if y[min(int(u.end_sec / FS), n - 1)])}개"]

out = config.BASE_DIR / "docs" / "vad_comparison.md"
out.parent.mkdir(exist_ok=True)
out.write_text("\n".join(lines), encoding="utf-8")
print("\n".join(lines))
