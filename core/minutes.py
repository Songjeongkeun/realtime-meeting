"""LLM 기반 회의록 생성 (Claude API, 구조화 출력).

전사문 → Claude → MeetingMinutes(요약 / 안건 / 결정 사항 / 할 일) → DB 저장
- 구조화 출력(messages.parse + Pydantic)으로 JSON 형식을 보장한다.
- 결정 사항마다 근거 발언 시각을 받아 환각 여부를 사람이 확인할 수 있게 한다.
- 매우 긴 회의는 구간별 부분 요약 후 합치는 map-reduce로 처리한다.
"""
from __future__ import annotations

import json
import os
from dataclasses import dataclass
from datetime import datetime, timedelta

from pydantic import BaseModel, Field

import config  # noqa: F401  (.env 로드)
from core import db

MODEL = os.getenv("LLM_MODEL", "claude-opus-5-5")
CHUNK_CHARS = 200_000  # 이보다 긴 전사문은 나눠서 부분 요약


class AgendaItem(BaseModel):
    title: str = Field(description="안건 제목 (짧게)")
    discussion: str = Field(description="이 안건에서 논의된 내용 요약")
    speakers: list[str] = Field(description="이 안건에 발언한 사람")


class Decision(BaseModel):
    decision: str = Field(description="최종 결정 사항")
    evidence_time: str = Field(description="결정의 근거가 된 발언 시각 HH:MM:SS")


class ActionItem(BaseModel):
    owner: str = Field(description="담당자. 언급이 없으면 '미정'")
    task: str
    due: str = Field(description="기한. 언급이 없으면 '미정'")


class MeetingMinutes(BaseModel):
    summary: str = Field(description="회의 전체 내용 요약 (3~6문장)")
    agenda: list[AgendaItem]
    decisions: list[Decision]
    action_items: list[ActionItem]


SYSTEM = """당신은 한국어 회의록 작성 담당자입니다. 음성 인식으로 만든 화자별 전사문을 받아 회의록을 작성합니다.

규칙:
- 전사문에 실제로 나온 내용만 씁니다. 추측하거나 지어내지 않습니다.
- 결정 사항(decisions)에는 참석자가 명시적으로 확정·합의한 것만 넣습니다. 제안이나 의견은 넣지 않습니다.
  각 결정에는 근거 발언의 시각(evidence_time)을 전사문에 있는 HH:MM:SS 그대로 적습니다.
- 할 일(action_items)은 누군가 하겠다고 말했거나 맡겨진 일만 넣습니다.
- 음성 인식 오류로 보이는 단어는 문맥상 명백할 때만 바로잡습니다.
- '미등록N'은 등록되지 않은 참석자입니다. 이름을 추측하지 말고 그대로 씁니다.
- 해당 내용이 없으면 빈 목록으로 둡니다."""


@dataclass
class Line:
    time: str
    speaker: str
    text: str


def load_transcript(meeting_id: int, db_path=None) -> tuple[dict, list[Line]]:
    with db.get_connection(db_path) as conn:
        m = conn.execute("SELECT * FROM meetings WHERE id=?", (meeting_id,)).fetchone()
        if m is None:
            raise ValueError("존재하지 않는 회의입니다.")
        rows = conn.execute(
            """SELECT seg.start_sec, seg.text, COALESCE(sp.name, seg.speaker_label) AS speaker
               FROM segments seg LEFT JOIN speakers sp ON sp.id = seg.speaker_id
               WHERE seg.meeting_id=? ORDER BY seg.start_sec""",
            (meeting_id,),
        ).fetchall()
    base = datetime.fromisoformat(m["started_at"])
    lines = [Line((base + timedelta(seconds=r["start_sec"])).strftime("%H:%M:%S"), r["speaker"], r["text"])
             for r in rows]
    return dict(m), lines


def transcript_text(lines: list[Line]) -> str:
    return "\n".join(f"[{l.time}] {l.speaker}: {l.text}" for l in lines)


def _client():
    import anthropic

    return anthropic.Anthropic()


def _check(resp):
    if resp.stop_reason == "refusal":
        raise RuntimeError("모델이 요청을 거절했습니다.")
    if resp.stop_reason == "max_tokens":
        raise RuntimeError("응답이 최대 길이에서 잘렸습니다.")


def _partial_summary(client, title: str, chunk: str, idx: int, total: int) -> str:
    resp = client.messages.create(
        model=MODEL,
        max_tokens=8000,
        system=SYSTEM,
        messages=[{"role": "user", "content":
                   f"회의 '{title}' 전사문의 {idx}/{total} 구간입니다. 이 구간의 논의 내용, 결정, 할 일을 "
                   f"발언 시각을 유지한 채 bullet로 자세히 정리하세요.\n\n<transcript>\n{chunk}\n</transcript>"}],
    )
    _check(resp)
    return "".join(b.text for b in resp.content if b.type == "text")


def generate_minutes(meeting_id: int, db_path=None, client=None) -> MeetingMinutes:
    meeting, lines = load_transcript(meeting_id, db_path)
    if not lines:
        raise ValueError("이 회의에는 인식된 발화가 없습니다.")
    client = client or _client()
    text = transcript_text(lines)
    speakers = sorted({l.speaker for l in lines})

    if len(text) > CHUNK_CHARS:  # map-reduce
        chunks, cur = [], []
        for l in text.splitlines():
            cur.append(l)
            if sum(len(x) for x in cur) > CHUNK_CHARS:
                chunks.append("\n".join(cur))
                cur = []
        if cur:
            chunks.append("\n".join(cur))
        parts = [_partial_summary(client, meeting["title"], c, i + 1, len(chunks)) for i, c in enumerate(chunks)]
        body = "구간별 정리:\n\n" + "\n\n".join(f"<part index='{i + 1}'>\n{p}\n</part>" for i, p in enumerate(parts))
    else:
        body = f"<transcript>\n{text}\n</transcript>"

    resp = client.messages.parse(
        model=MODEL,
        max_tokens=16000,
        system=SYSTEM,
        messages=[{"role": "user", "content":
                   f"회의 제목: {meeting['title']}\n일시: {meeting['started_at']}\n참석자: {', '.join(speakers)}\n\n"
                   f"{body}\n\n위 내용으로 회의록을 작성하세요."}],
        output_format=MeetingMinutes,
    )
    _check(resp)
    minutes: MeetingMinutes = resp.parsed_output

    from core.export import to_markdown

    md = to_markdown(meeting, minutes, lines)
    with db.get_connection(db_path) as conn:
        conn.execute(
            "UPDATE meetings SET summary=?, agenda_json=?, decisions_json=?, minutes_md=? WHERE id=?",
            (minutes.summary,
             json.dumps([a.model_dump() for a in minutes.agenda], ensure_ascii=False),
             json.dumps({"decisions": [d.model_dump() for d in minutes.decisions],
                         "action_items": [a.model_dump() for a in minutes.action_items]}, ensure_ascii=False),
             md, meeting_id),
        )
    return minutes


def load_minutes(meeting_id: int, db_path=None) -> MeetingMinutes | None:
    with db.get_connection(db_path) as conn:
        m = conn.execute("SELECT summary, agenda_json, decisions_json FROM meetings WHERE id=?",
                         (meeting_id,)).fetchone()
    if not m or not m["summary"]:
        return None
    d = json.loads(m["decisions_json"] or "{}")
    return MeetingMinutes(summary=m["summary"], agenda=json.loads(m["agenda_json"] or "[]"),
                          decisions=d.get("decisions", []), action_items=d.get("action_items", []))


def list_meetings(limit: int = 50, db_path=None) -> list[dict]:
    with db.get_connection(db_path) as conn:
        rows = conn.execute(
            """SELECT m.id, m.title, m.started_at, m.ended_at,
                      (SELECT COUNT(*) FROM segments s WHERE s.meeting_id=m.id) AS n_segments,
                      m.summary IS NOT NULL AS has_minutes
               FROM meetings m ORDER BY m.id DESC LIMIT ?""", (limit,)).fetchall()
    return [dict(r) for r in rows]


def delete_meeting(meeting_id: int, db_path=None) -> None:
    with db.get_connection(db_path) as conn:
        conn.execute("DELETE FROM meetings WHERE id=?", (meeting_id,))
