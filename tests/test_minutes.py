"""5단계 검증: 회의록 생성 → DB 저장 → md/docx 내보내기.

API 키가 없어도 돌 수 있도록 Claude 응답을 흉내 내는 가짜 클라이언트를 쓴다.
실제 API 호출 확인은:  python tests\\test_minutes.py live   (ANTHROPIC_API_KEY 필요)
"""
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from core import db, export, minutes  # noqa: E402

LIVE = len(sys.argv) > 1 and sys.argv[1] == "live"

ROWS = [
    (1.0, "김민지", "그럼 회의를 시작하겠습니다. 첫 번째 안건은 신제품 출시 일정입니다."),
    (7.8, "박준호", "개발 쪽에서는 다음 달 15일까지 베타 버전을 완성할 수 있습니다."),
    (17.0, "김민지", "좋습니다. 그러면 출시일은 다음 달 말로 확정하겠습니다."),
    (25.3, "박준호", "두 번째 안건으로 서버 비용 문제를 말씀드리겠습니다. 클라우드 비용이 예상보다 30% 높습니다."),
    (37.1, "김민지", "그 부분은 예산을 다시 검토해 봐야겠네요."),
    (40.2, "박준호", "네 제가 다음 주까지 비용 절감 방안을 정리해서 공유하겠습니다."),
]


class FakeMessages:
    def __init__(self):
        self.calls = []

    def parse(self, **kw):
        self.calls.append(kw)
        out = minutes.MeetingMinutes(
            summary="신제품 출시 일정과 서버 비용 문제를 논의했다.",
            agenda=[minutes.AgendaItem(title="신제품 출시 일정", discussion="베타 15일 완성, 출시 월말", speakers=["김민지", "박준호"]),
                    minutes.AgendaItem(title="서버 비용", discussion="클라우드 비용 30% 초과", speakers=["박준호", "김민지"])],
            decisions=[minutes.Decision(decision="출시일을 다음 달 말로 확정", evidence_time="10:00:17")],
            action_items=[minutes.ActionItem(owner="박준호", task="비용 절감 방안 공유", due="다음 주")],
        )
        return SimpleNamespace(stop_reason="end_turn", parsed_output=out)


with tempfile.TemporaryDirectory() as d:
    dbp = Path(d) / "t.db"
    db.init_db(dbp)
    with db.get_connection(dbp) as conn:
        mid = conn.execute("INSERT INTO meetings (title, started_at, ended_at) VALUES (?,?,?)",
                           ("주간 기획 회의", "2026-11-30T10:00:00", "2026-11-30T10:01:00")).lastrowid
        for t, sp, text in ROWS:
            conn.execute("INSERT INTO segments (meeting_id, speaker_label, start_sec, end_sec, text) VALUES (?,?,?,?,?)",
                         (mid, sp, t, t + 3, text))

    client = None if LIVE else SimpleNamespace(messages=FakeMessages())
    m = minutes.generate_minutes(mid, db_path=dbp, client=client)
    print(m.model_dump_json(indent=2))
    if not LIVE:
        prompt = client.messages.calls[0]["messages"][0]["content"]
        assert "[10:00:17] 김민지: 좋습니다." in prompt, prompt

    again = minutes.load_minutes(mid, db_path=dbp)
    assert again.summary == m.summary and len(again.decisions) == len(m.decisions)
    meeting, lines = minutes.load_transcript(mid, db_path=dbp)
    md = export.to_markdown(meeting, again, lines)
    p1 = export.save_markdown(meeting, md)
    p2 = export.save_docx(meeting, again, lines)
    print(md)
    print("저장:", p1, p2)
    assert p1.exists() and p2.exists()

print("5단계 테스트 통과")
