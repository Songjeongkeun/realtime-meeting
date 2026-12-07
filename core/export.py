"""회의록 내보내기: Markdown(.md), Word(.docx)."""
from __future__ import annotations

import re
from pathlib import Path

import config

EXPORT_DIR = config.DATA_DIR / "exports"
EXPORT_DIR.mkdir(parents=True, exist_ok=True)


def _speakers(lines) -> str:
    return ", ".join(sorted({l.speaker for l in lines}))


def to_markdown(meeting: dict, minutes, lines) -> str:
    out = [f"# {meeting['title']}", "",
           f"- 일시: {meeting['started_at'].replace('T', ' ')}"
           + (f" ~ {meeting['ended_at'][11:]}" if meeting.get("ended_at") else ""),
           f"- 참석자: {_speakers(lines)}", "", "## 회의 요약", "", minutes.summary, "", "## 주요 안건", ""]
    for i, a in enumerate(minutes.agenda, 1):
        out += [f"### {i}. {a.title}", "", a.discussion, "", f"_발언자: {', '.join(a.speakers)}_", ""]
    out += ["## 최종 결정 사항", ""]
    out += [f"- {d.decision} _(근거 {d.evidence_time})_" for d in minutes.decisions] or ["- 없음"]
    out += ["", "## 할 일", "", "| 담당 | 내용 | 기한 |", "|---|---|---|"]
    out += [f"| {a.owner} | {a.task} | {a.due} |" for a in minutes.action_items] or ["| - | 없음 | - |"]
    out += ["", "## 전체 발언 기록", ""]
    out += [f"- `{l.time}` **{l.speaker}**: {l.text}" for l in lines]
    return "\n".join(out) + "\n"


def _safe(name: str) -> str:
    return re.sub(r'[\\/:*?"<>|\s]+', "_", name).strip("_")[:60] or "meeting"


def save_markdown(meeting: dict, md: str) -> Path:
    p = EXPORT_DIR / f"{meeting['id']}_{_safe(meeting['title'])}.md"
    p.write_text(md, encoding="utf-8")
    return p


def save_docx(meeting: dict, minutes, lines) -> Path:
    from docx import Document
    from docx.shared import Pt

    doc = Document()
    style = doc.styles["Normal"]
    style.font.name = "맑은 고딕"
    style.font.size = Pt(10.5)
    style.element.rPr.rFonts.set(
        "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}eastAsia", "맑은 고딕")

    doc.add_heading(meeting["title"], 0)
    doc.add_paragraph(f"일시: {meeting['started_at'].replace('T', ' ')}")
    doc.add_paragraph(f"참석자: {_speakers(lines)}")

    doc.add_heading("회의 요약", 1)
    doc.add_paragraph(minutes.summary)

    doc.add_heading("주요 안건", 1)
    for i, a in enumerate(minutes.agenda, 1):
        doc.add_heading(f"{i}. {a.title}", 2)
        doc.add_paragraph(a.discussion)
        doc.add_paragraph(f"발언자: {', '.join(a.speakers)}").italic = True

    doc.add_heading("최종 결정 사항", 1)
    for d in minutes.decisions or []:
        doc.add_paragraph(f"{d.decision} (근거 {d.evidence_time})", style="List Bullet")
    if not minutes.decisions:
        doc.add_paragraph("없음")

    doc.add_heading("할 일", 1)
    t = doc.add_table(rows=1, cols=3)
    t.style = "Light Grid Accent 1"
    for c, h in zip(t.rows[0].cells, ("담당", "내용", "기한")):
        c.text = h
    for a in minutes.action_items:
        row = t.add_row().cells
        row[0].text, row[1].text, row[2].text = a.owner, a.task, a.due

    doc.add_heading("전체 발언 기록", 1)
    for l in lines:
        p = doc.add_paragraph()
        p.add_run(f"[{l.time}] {l.speaker}: ").bold = True
        p.add_run(l.text)

    path = EXPORT_DIR / f"{meeting['id']}_{_safe(meeting['title'])}.docx"
    doc.save(str(path))
    return path


def transcript_only_markdown(meeting: dict, lines) -> str:
    """LLM 회의록 없이 전사문만 내보낼 때."""
    out = [f"# {meeting['title']}", "", f"- 일시: {meeting['started_at'].replace('T', ' ')}",
           f"- 참석자: {_speakers(lines)}", "", "## 전체 발언 기록", ""]
    out += [f"- `{l.time}` **{l.speaker}**: {l.text}" for l in lines]
    return "\n".join(out) + "\n"
