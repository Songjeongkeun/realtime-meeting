"""1단계 검증: 화자 CRUD + 재실행 후 영속성 + 식별.

실행: .venv\\Scripts\\python.exe tests\\test_registry.py
(먼저 scripts\\make_test_audio.py 로 테스트 음성을 만들어야 한다)
"""
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np  # noqa: E402

import config  # noqa: E402
from core import audio  # noqa: E402
from core.embedding import get_embedder  # noqa: E402
from core.speaker_registry import RegistryError, SpeakerRegistry  # noqa: E402

T = config.DATA_DIR / "test"
a = audio.load_audio(T / "enroll_A.wav")
b = audio.load_audio(T / "enroll_B.wav")
meeting = audio.load_audio(T / "meeting.wav")
emb = get_embedder()

with tempfile.TemporaryDirectory() as d:
    dbp = Path(d) / "t.db"
    r = SpeakerRegistry(emb, db_path=dbp)

    # Create
    ra = r.register("김민지", a, memo="기획팀")
    rb = r.register("박준호", b, memo="개발팀")
    print("등록:", ra, rb)
    try:
        r.register("김민지", a)
        raise AssertionError("중복 이름이 허용됨")
    except RegistryError as e:
        print("중복 이름 차단 OK:", e)
    try:
        r.register("무음", np.zeros(16000 * 5, np.float32))
        raise AssertionError("무음 등록이 허용됨")
    except RegistryError as e:
        print("무음 등록 차단 OK:", e)

    # Read
    lst = r.list()
    assert [s.name for s in lst] == ["김민지", "박준호"], lst

    # Update
    r.update(rb.speaker_id, name="박준호(개발)", memo="백엔드")
    res = r.add_sample(ra.speaker_id, a[: len(a) // 2 * 2])
    assert r.get(ra.speaker_id).n_samples == 2
    assert r.get(rb.speaker_id).name == "박준호(개발)"

    # Identify (회의 녹음의 첫 A 발화, B 발화)
    seg_a = meeting[int(1.2 * 16000): int(5.5 * 16000)]
    print("A 구간 점수:", r.scores(emb.embed(seg_a)))
    ma = r.identify_wav(seg_a)
    print("A 구간 식별:", ma)
    A_B_SIM = float(r.centroid(ra.speaker_id) @ r.centroid(rb.speaker_id))
    print(f"A-B centroid 유사도: {A_B_SIM:.3f}")

    # Persistence: 새 인스턴스(=프로그램 재실행)에서 그대로 보이는지
    r2 = SpeakerRegistry(emb, db_path=dbp)
    assert [s.name for s in r2.list()] == ["김민지", "박준호(개발)"]
    assert r2.identify_wav(seg_a).name == ma.name
    print("재실행 후 유지 OK")

    # Delete
    r2.delete(rb.speaker_id)
    assert [s.name for s in r2.list()] == ["김민지"]
    assert SpeakerRegistry(emb, db_path=dbp).get(rb.speaker_id) is None
    print("삭제 OK")

print("\n1단계 테스트 통과")
