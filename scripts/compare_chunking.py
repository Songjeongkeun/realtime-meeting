"""4단계 분석: 고정 길이 청크 vs VAD 발화 단위 음성 인식 비교.

같은 ASR 모델(faster-whisper)로
  (a) 고정 5초 청크, 겹침 없음
  (b) 고정 5초 청크, 1초 겹침 (단순 이어 붙이기)
  (c) VAD 발화 단위 (본 프로젝트 방식)
를 인식하고 정답과의 CER(문자 오류율), 삽입(중복)·삭제(누락) 글자 수를 비교한다.
결과는 docs/chunking_comparison.md 에 저장한다.
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config  # noqa: E402
from core import audio  # noqa: E402
from core.asr import get_engine  # noqa: E402
from core.vad import FRAME, StreamingVAD  # noqa: E402

SR = config.SAMPLE_RATE
T = config.DATA_DIR / "test"


def norm(s: str) -> str:
    s = s.replace("십오", "15").replace("삼십 퍼센트", "30%").replace("삼십퍼센트", "30%")
    return re.sub(r"[\s.,?!]", "", s)


def edit_ops(ref: str, hyp: str) -> tuple[int, int, int]:
    """(치환, 삭제=누락, 삽입=중복/환각)"""
    n, m = len(ref), len(hyp)
    d = np.zeros((n + 1, m + 1), dtype=np.int32)
    d[:, 0] = np.arange(n + 1)
    d[0, :] = np.arange(m + 1)
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            d[i, j] = min(d[i - 1, j] + 1, d[i, j - 1] + 1, d[i - 1, j - 1] + (ref[i - 1] != hyp[j - 1]))
    i, j, S, D, I = n, m, 0, 0, 0
    while i > 0 or j > 0:
        if i > 0 and j > 0 and d[i, j] == d[i - 1, j - 1] + (ref[i - 1] != hyp[j - 1]):
            S += ref[i - 1] != hyp[j - 1]
            i, j = i - 1, j - 1
        elif i > 0 and d[i, j] == d[i - 1, j] + 1:
            D, i = D + 1, i - 1
        else:
            I, j = I + 1, j - 1
    return S, D, I


def main():
    wav = audio.load_audio(T / "meeting.wav")
    truth = json.loads((T / "meeting_truth.json").read_text(encoding="utf-8"))
    ref = norm(" ".join(t["text"] for t in truth if "text" in t))
    eng = get_engine()

    def run_fixed(size, overlap):
        step = int((size - overlap) * SR)
        texts, calls = [], 0
        for i in range(0, len(wav), step):
            c = wav[i:i + int(size * SR)]
            if len(c) < 0.3 * SR:
                break
            texts.append(eng.transcribe(c).text)
            calls += 1
        return " ".join(texts), calls

    sv = StreamingVAD()
    utts = []
    for i in range(len(wav) // FRAME):
        utts += sv.feed(wav[i * FRAME:(i + 1) * FRAME].copy())
    utts += sv.flush()
    prev = ""
    vad_texts = []
    for u in utts:
        t = eng.transcribe(u.wav, prompt=prev[-120:]).text
        vad_texts.append(t)
        prev = t or prev

    results = {
        "(a) 고정 5초, 겹침 없음": run_fixed(5.0, 0.0),
        "(b) 고정 5초, 1초 겹침": run_fixed(5.0, 1.0),
        "(c) VAD 발화 단위": (" ".join(vad_texts), len(utts)),
    }
    lines = ["# 고정 청크 vs VAD 발화 단위 음성 인식", "",
             f"- 정답 {len(ref)}자, 모델: faster-whisper, 같은 설정", "",
             "| 방식 | ASR 호출 | CER | 치환 | 누락(삭제) | 중복·환각(삽입) |", "|---|---|---|---|---|---|"]
    for name, (hyp, calls) in results.items():
        S, D, I = edit_ops(ref, norm(hyp))
        lines.append(f"| {name} | {calls} | {(S + D + I) / len(ref):.1%} | {S} | {D} | {I} |")
    lines += ["", "## 인식 결과 원문", ""]
    for name, (hyp, _) in results.items():
        lines += [f"**{name}**", "", f"> {hyp}", ""]
    out = config.BASE_DIR / "docs" / "chunking_comparison.md"
    out.write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
