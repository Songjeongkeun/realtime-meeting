"""3·4단계 검증: VAD → 화자 분리/식별 → ASR 파이프라인.

  python tests\\test_pipeline.py            # 파일 일괄 처리
  python tests\\test_pipeline.py realtime   # 실시간 시뮬레이션(2배속) + 지연/유실 측정
"""
import json
import sys
import tempfile
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config  # noqa: E402
from core import audio  # noqa: E402
from core.speaker_registry import SpeakerRegistry  # noqa: E402
from core.streaming import FileSource, MeetingSession, run_file  # noqa: E402

T = config.DATA_DIR / "test"
truth = json.loads((T / "meeting_truth.json").read_text(encoding="utf-8"))
NAME = {"A": "김민지", "B": "박준호"}

with tempfile.TemporaryDirectory() as d:
    dbp = Path(d) / "t.db"
    config.DB_PATH = dbp  # 세션도 임시 DB를 쓰도록
    reg = SpeakerRegistry(db_path=dbp)
    reg.register("김민지", audio.load_audio(T / "enroll_A.wav"))
    reg.register("박준호", audio.load_audio(T / "enroll_B.wav"))

    t0 = time.perf_counter()
    if len(sys.argv) > 1 and sys.argv[1] == "long":
        sess = run_file(reg, T / "long.wav", "강제 분할 테스트")
        print("정답:", (T / "long_truth.txt").read_text(encoding="utf-8"))
        for s in sess.snapshot():
            print(f"[{s.start_sec:6.2f}-{s.end_sec:6.2f}] {s.label}: {s.text}")
        print("상태:", sess.status())
        sys.exit(0)
    if len(sys.argv) > 1 and sys.argv[1] == "realtime":
        sess = MeetingSession(reg, "실시간 테스트", FileSource(T / "meeting.wav", realtime=True, speed=2.0), db_path=dbp)
        sess.start()
        while not sess.source.finished.is_set():
            time.sleep(2)
            print({k: v for k, v in sess.status().items() if k in ("오디오 큐(블록)", "처리 대기 발화", "처리한 발화", "최근 평균 지연(초)")})
        sess.stop()
    else:
        sess = run_file(reg, T / "meeting.wav", "테스트 회의")
    print(f"\n처리 시간 {time.perf_counter() - t0:.1f}s")

    print("\n--- 인식 결과 ---")
    for s in sess.snapshot():
        print(f"[{s.start_sec:6.2f}-{s.end_sec:6.2f}] {s.label:6s} ({s.score:.2f}) {s.text}")
    print("\n--- 정답 ---")
    for t in truth:
        if t["speaker"] in NAME:
            print(f"[{t['start']:6.2f}-{t['end']:6.2f}] {NAME[t['speaker']]:6s} {t['text']}")

    # 화자 정확도: 정답 구간 중점이 들어간 인식 구간의 화자가 맞는지
    segs = sess.snapshot()
    ok = total = 0
    for t in truth:
        if t["speaker"] not in NAME:
            continue
        total += 1
        mid = (t["start"] + t["end"]) / 2
        hit = next((s for s in segs if s.start_sec - 0.3 <= mid <= s.end_sec + 0.3), None)
        ok += bool(hit and hit.label == NAME[t["speaker"]])
    print(f"\n화자 정확도(정답 발화 기준): {ok}/{total}")
    print("상태:", sess.status())
    if sess.metrics.errors:
        print("오류:", sess.metrics.errors)
