"""AI 회의록 시스템 - Gradio UI.

실행:  .venv\\Scripts\\python.exe app.py   →  http://127.0.0.1:7860
"""
from __future__ import annotations

import hashlib
import html
import threading
import warnings

import gradio as gr

warnings.filterwarnings("ignore", category=UserWarning)

import config  # noqa: E402
from core import audio, export, minutes  # noqa: E402
from core.diarization import pyannote_available  # noqa: E402
from core.speaker_registry import RegistryError, SpeakerRegistry  # noqa: E402
from core.streaming import FileSource, MeetingSession, MicSource, run_file  # noqa: E402

registry = SpeakerRegistry()
ACTIVE: dict[str, MeetingSession | None] = {"session": None}
ACTIVE_LOCK = threading.Lock()


# =============================================================================
# 공통 표시 함수
# =============================================================================
def _color(label: str) -> str:
    if label.startswith("미등록"):
        return "#9ca3af"
    palette = ["#2563eb", "#16a34a", "#db2777", "#ea580c", "#7c3aed", "#0891b2", "#ca8a04", "#dc2626"]
    return palette[int(hashlib.md5(label.encode()).hexdigest(), 16) % len(palette)]


def render_lines(rows: list[tuple[str, str, str, float | None]]) -> str:
    """rows: (시각, 화자, 텍스트, 유사도)"""
    if not rows:
        return "<div class='tr-empty'>아직 인식된 발화가 없습니다.</div>"
    out = ["<div class='transcript'>"]
    for t, sp, text, score in rows:
        tip = f"유사도 {score:.2f}" if score is not None else ""
        out.append(
            f"<div class='tr-line'><span class='tr-time'>{t}</span>"
            f"<span class='tr-sp' style='background:{_color(sp)}' title='{tip}'>{html.escape(sp)}</span>"
            f"<span class='tr-text'>{html.escape(text)}</span></div>")
    out.append("</div>")
    return "".join(out)


def session_html(sess: MeetingSession) -> str:
    names = {s.id: s.name for s in registry.list()}  # 회의 중 이름이 바뀌어도 반영
    return render_lines([(sess.clock(s.start_sec), names.get(s.speaker_id, s.label), s.text, s.score)
                         for s in sess.snapshot()])


def load_audio_or_error(path):
    if not path:
        raise gr.Error("음성을 녹음하거나 파일을 올려 주세요.")
    return audio.load_audio(path)


# =============================================================================
# 1. 화자 관리
# =============================================================================
def speaker_table():
    return [[s.id, s.name, s.memo, s.n_samples, round(s.total_speech_sec, 1), s.updated_at.replace("T", " ")]
            for s in registry.list()]


def speaker_choices():
    return [(f"{s.id}: {s.name}", s.id) for s in registry.list()]


def _refresh_speakers(msg: str = ""):
    return msg, speaker_table(), gr.update(choices=speaker_choices(), value=None)


def on_register(name, memo, wav_path):
    try:
        r = registry.register(name, load_audio_or_error(wav_path), memo or "")
    except RegistryError as e:
        raise gr.Error(str(e))
    msg = f"✅ **{r.name}** 등록 완료 (인식된 발화 {r.speech_sec:.1f}초)"
    if r.warnings:
        msg += "\n\n" + "\n".join(f"⚠️ {w}" for w in r.warnings)
    return (*_refresh_speakers(msg), None, "", "")


def on_select(sid):
    sp = registry.get(sid) if sid else None
    return (sp.name, sp.memo) if sp else ("", "")


def on_update(sid, name, memo):
    if not sid:
        raise gr.Error("수정할 화자를 선택하세요.")
    try:
        sp = registry.update(sid, name=name, memo=memo)
    except RegistryError as e:
        raise gr.Error(str(e))
    return _refresh_speakers(f"✏️ **{sp.name}** 정보를 수정했습니다.")


def on_add_sample(sid, wav_path):
    if not sid:
        raise gr.Error("샘플을 추가할 화자를 선택하세요.")
    try:
        r = registry.add_sample(sid, load_audio_or_error(wav_path))
    except RegistryError as e:
        raise gr.Error(str(e))
    msg = f"➕ **{r.name}** 샘플 추가 (발화 {r.speech_sec:.1f}초)"
    if r.warnings:
        msg += "\n\n" + "\n".join(f"⚠️ {w}" for w in r.warnings)
    return (*_refresh_speakers(msg), None)


def on_delete(sid, confirm):
    if not sid:
        raise gr.Error("삭제할 화자를 선택하세요.")
    if not confirm:
        raise gr.Error("'삭제 확인'을 체크해야 삭제됩니다.")
    name = registry.get(sid).name
    registry.delete(sid)
    return (*_refresh_speakers(f"🗑️ **{name}** 을(를) 삭제했습니다."), False, "", "")


def on_test_identify(wav_path, threshold):
    wav = load_audio_or_error(wav_path)
    try:
        from core import vad

        speech, sec = vad.extract_speech(wav)
        emb = registry.embedder.embed(speech)
    except ValueError as e:
        raise gr.Error(f"발화가 너무 짧습니다: {e}")
    m = registry.identify(emb, threshold)
    scores = sorted(registry.scores(emb).items(), key=lambda x: -x[1])
    lines = [f"### 결과: **{m.name}** (유사도 {m.score:.2f}, 임계값 {threshold:.2f})", "",
             f"인식된 발화 {sec:.1f}초", "", "| 화자 | 유사도 |", "|---|---|"]
    lines += [f"| {n} | {'█' * max(0, int(s * 20))} {s:.2f} |" for n, s in scores]
    return "\n".join(lines)


# =============================================================================
# 2. 실시간 회의
# =============================================================================
def mic_devices():
    try:
        import sounddevice as sd

        default = sd.default.device[0]
        devs = [(f"{i}: {d['name']}", i) for i, d in enumerate(sd.query_devices())
                if d["max_input_channels"] > 0 and d["hostapi"] == 0]
        return devs, (default if any(i == default for _, i in devs) else (devs[0][1] if devs else None))
    except Exception:
        return [], None


def on_start(title, src, device, file_path, speed, threshold):
    with ACTIVE_LOCK:
        if ACTIVE["session"] is not None and not ACTIVE["session"].done.is_set():
            raise gr.Error("이미 진행 중인 회의가 있습니다. 먼저 종료하세요.")
        if src == "마이크":
            source = MicSource(device)
        else:
            if not file_path:
                raise gr.Error("시뮬레이션할 음성 파일을 올려 주세요.")
            source = FileSource(file_path, realtime=True, speed=float(speed))
        sess = MeetingSession(registry, title or "", source, threshold=threshold)
        try:
            sess.start()  # 모델 로드 + warm-up 후 녹음 시작
        except Exception as e:
            raise gr.Error(f"시작 실패: {type(e).__name__}: {e}")
        ACTIVE["session"] = sess
    return (f"🔴 **회의 진행 중** — {sess.title} (회의 ID {sess.meeting_id})",
            gr.update(active=True), gr.update(interactive=False), gr.update(interactive=True))


def on_tick():
    sess = ACTIVE["session"]
    if sess is None:
        return gr.skip(), gr.skip(), gr.skip()
    msg = gr.skip()
    if isinstance(sess.source, FileSource) and sess.source.finished.is_set():
        msg = "⏸️ 시뮬레이션 파일 재생이 끝났습니다. '회의 종료'를 눌러 저장을 마무리하세요."
    return session_html(sess), sess.status(), msg


def on_stop():
    sess = ACTIVE["session"]
    if sess is None:
        raise gr.Error("진행 중인 회의가 없습니다.")
    sess.stop()
    errs = sess.metrics.errors
    msg = (f"⏹️ 회의 종료 — 발화 {len(sess.snapshot())}개 저장 (회의 ID {sess.meeting_id}). "
           "'회의록' 탭에서 LLM 회의록을 생성하세요.")
    if errs:
        msg += f"\n\n⚠️ 처리 오류 {len(errs)}건: {errs[-1]}"
    return (msg, session_html(sess), sess.status(), gr.update(active=False),
            gr.update(interactive=True), gr.update(interactive=False))


# =============================================================================
# 3. 파일 분석
# =============================================================================
def on_file_run(file_path, title, use_py, threshold, progress=gr.Progress()):
    if not file_path:
        raise gr.Error("음성 파일을 올려 주세요.")
    progress(0.1, desc="모델 준비 및 분석 중…")
    try:
        sess = run_file(registry, file_path, title or "", use_pyannote=bool(use_py), threshold=threshold)
    except Exception as e:
        raise gr.Error(f"분석 실패: {type(e).__name__}: {e}")
    m = sess.metrics
    info = (f"✅ 완료 (회의 ID {sess.meeting_id}) — 발화 {m.utterances}개, ASR 호출 {m.asr_calls}회, "
            f"오디오 {m.audio_sec:.1f}초 중 음성만 추론, RTF {m.rtf:.3f}")
    return info, session_html(sess), sess.status()


# =============================================================================
# 4. 회의록
# =============================================================================
def meeting_choices():
    return [(f"#{m['id']} {m['title']} ({m['started_at'][:16].replace('T', ' ')}, 발화 {m['n_segments']}"
             f"{', 회의록 있음' if m['has_minutes'] else ''})", m["id"]) for m in minutes.list_meetings()]


def on_meeting_refresh():
    return gr.update(choices=meeting_choices())


def _minutes_view(mid):
    meeting, lines = minutes.load_transcript(mid)
    mm = minutes.load_minutes(mid)
    tr = render_lines([(l.time, l.speaker, l.text, None) for l in lines])
    md = export.to_markdown(meeting, mm, lines).split("## 전체 발언 기록")[0] if mm else \
        "_아직 회의록이 없습니다. 'LLM 회의록 생성'을 누르세요._"
    return meeting, lines, mm, tr, md


def on_meeting_select(mid):
    if not mid:
        return "", "", None
    _, _, _, tr, md = _minutes_view(mid)
    return tr, md, None


def on_generate(mid):
    if not mid:
        raise gr.Error("회의를 선택하세요.")
    import anthropic

    try:
        minutes.generate_minutes(mid)
    except anthropic.AuthenticationError:
        raise gr.Error("Claude API 인증 실패: .env 의 ANTHROPIC_API_KEY 를 확인하세요.")
    except anthropic.RateLimitError:
        raise gr.Error("요청 한도를 초과했습니다. 잠시 후 다시 시도하세요.")
    except anthropic.APIStatusError as e:
        raise gr.Error(f"Claude API 오류 ({e.status_code}): {e.message}")
    except anthropic.APIConnectionError:
        raise gr.Error("Claude API에 연결할 수 없습니다. 네트워크를 확인하세요.")
    except (ValueError, RuntimeError, TypeError) as e:
        raise gr.Error(str(e))
    _, _, _, tr, md = _minutes_view(mid)
    return tr, md, gr.update(choices=meeting_choices(), value=mid)


def on_download(mid, fmt):
    if not mid:
        raise gr.Error("회의를 선택하세요.")
    meeting, lines, mm, _, _ = _minutes_view(mid)
    if fmt == "전사문만 (.md)":
        p = export.save_markdown({**meeting, "title": meeting["title"] + "_전사문"},
                                 export.transcript_only_markdown(meeting, lines))
        return str(p)
    if mm is None:
        raise gr.Error("먼저 LLM 회의록을 생성하세요. (전사문만 받으려면 '전사문만'을 선택)")
    if fmt == "Word (.docx)":
        return str(export.save_docx(meeting, mm, lines))
    return str(export.save_markdown(meeting, export.to_markdown(meeting, mm, lines)))


def on_meeting_delete(mid, confirm):
    if not mid:
        raise gr.Error("회의를 선택하세요.")
    if not confirm:
        raise gr.Error("'삭제 확인'을 체크해야 삭제됩니다.")
    minutes.delete_meeting(mid)
    return gr.update(choices=meeting_choices(), value=None), "", "", False


# =============================================================================
# 레이아웃
# =============================================================================
CSS = """
.transcript{max-height:520px;overflow-y:auto;padding:4px 2px}
.tr-line{display:flex;gap:10px;align-items:flex-start;padding:6px 4px;border-bottom:1px solid var(--border-color-primary)}
.tr-time{font-family:monospace;color:var(--body-text-color-subdued);min-width:64px;padding-top:2px}
.tr-sp{color:#fff;border-radius:999px;padding:1px 10px;font-size:.85em;white-space:nowrap;font-weight:600}
.tr-text{flex:1;line-height:1.5}
.tr-empty{color:var(--body-text-color-subdued);padding:16px}
"""

with gr.Blocks(title="AI 회의록") as demo:
    gr.Markdown("# 🎙️ AI 회의록 시스템\n화자 등록 → 실시간 회의(VAD·화자 식별·음성 인식) → LLM 회의록")

    # ---------------------------------------------------------------- 탭 1
    with gr.Tab("👤 화자 관리"):
        sp_msg = gr.Markdown()
        with gr.Row():
            with gr.Column(scale=1):
                gr.Markdown("### 새 화자 등록\n10초 이상 평소 말투로 또렷하게 말해 주세요. (발화 3초 이상 필요)")
                reg_name = gr.Textbox(label="이름")
                reg_memo = gr.Textbox(label="메모 (소속 등)")
                reg_audio = gr.Audio(sources=["microphone", "upload"], type="filepath", label="등록 음성")
                reg_btn = gr.Button("등록", variant="primary")
            with gr.Column(scale=2):
                gr.Markdown("### 등록된 화자")
                sp_table = gr.Dataframe(value=speaker_table(), interactive=False,
                                        headers=["ID", "이름", "메모", "샘플 수", "발화(초)", "수정일"])
                with gr.Accordion("수정 · 샘플 추가 · 삭제", open=True):
                    sp_sel = gr.Dropdown(choices=speaker_choices(), label="화자 선택")
                    with gr.Row():
                        ed_name = gr.Textbox(label="이름")
                        ed_memo = gr.Textbox(label="메모")
                    ed_btn = gr.Button("정보 수정")
                    add_audio = gr.Audio(sources=["microphone", "upload"], type="filepath",
                                         label="샘플 추가 (같은 사람의 다른 녹음 → 인식률 향상)")
                    add_btn = gr.Button("샘플 추가")
                    with gr.Row():
                        del_confirm = gr.Checkbox(label="삭제 확인 (되돌릴 수 없음)")
                        del_btn = gr.Button("삭제", variant="stop")
        with gr.Accordion("🔎 식별 테스트", open=False):
            with gr.Row():
                test_audio = gr.Audio(sources=["microphone", "upload"], type="filepath", label="테스트 음성")
                with gr.Column():
                    test_thr = gr.Slider(0.2, 0.8, value=config.SPEAKER_THRESHOLD, step=0.01, label="임계값")
                    test_btn = gr.Button("누구인지 식별")
            test_out = gr.Markdown()

        sp_outs = [sp_msg, sp_table, sp_sel]
        reg_btn.click(on_register, [reg_name, reg_memo, reg_audio], sp_outs + [reg_audio, reg_name, reg_memo])
        sp_sel.change(on_select, sp_sel, [ed_name, ed_memo])
        ed_btn.click(on_update, [sp_sel, ed_name, ed_memo], sp_outs)
        add_btn.click(on_add_sample, [sp_sel, add_audio], sp_outs + [add_audio])
        del_btn.click(on_delete, [sp_sel, del_confirm], sp_outs + [del_confirm, ed_name, ed_memo])
        test_btn.click(on_test_identify, [test_audio, test_thr], test_out)

    # ---------------------------------------------------------------- 탭 2
    with gr.Tab("🔴 실시간 회의"):
        devs, default_dev = mic_devices()
        with gr.Row():
            with gr.Column(scale=1):
                live_title = gr.Textbox(label="회의 제목", placeholder="예: 주간 기획 회의")
                live_src = gr.Radio(["마이크", "파일 시뮬레이션"], value="마이크", label="입력")
                live_dev = gr.Dropdown(choices=devs, value=default_dev, label="마이크 장치")
                live_file = gr.Audio(sources=["upload"], type="filepath", label="시뮬레이션 파일", visible=False)
                live_speed = gr.Slider(1, 4, value=1, step=0.5, label="재생 배속", visible=False)
                live_thr = gr.Slider(0.2, 0.8, value=config.SPEAKER_THRESHOLD, step=0.01, label="화자 식별 임계값")
                with gr.Row():
                    start_btn = gr.Button("회의 시작", variant="primary")
                    stop_btn = gr.Button("회의 종료", variant="stop", interactive=False)
                live_msg = gr.Markdown("대기 중")
                live_status = gr.JSON(label="파이프라인 상태 (큐·지연·유실)")
            with gr.Column(scale=2):
                live_tr = gr.HTML(render_lines([]))
        timer = gr.Timer(1.0, active=False)

        def _toggle(src):
            f = src == "파일 시뮬레이션"
            return gr.update(visible=not f), gr.update(visible=f), gr.update(visible=f)

        live_src.change(_toggle, live_src, [live_dev, live_file, live_speed])
        start_btn.click(on_start, [live_title, live_src, live_dev, live_file, live_speed, live_thr],
                        [live_msg, timer, start_btn, stop_btn])
        timer.tick(on_tick, None, [live_tr, live_status, live_msg])
        stop_btn.click(on_stop, None, [live_msg, live_tr, live_status, timer, start_btn, stop_btn])

    # ---------------------------------------------------------------- 탭 3
    with gr.Tab("📁 파일 분석"):
        with gr.Row():
            with gr.Column(scale=1):
                f_audio = gr.Audio(sources=["upload"], type="filepath", label="회의 녹음 파일")
                f_title = gr.Textbox(label="회의 제목")
                f_py = gr.Checkbox(label="pyannote 정밀 화자 분리 (HF_TOKEN 필요)", value=False,
                                   interactive=pyannote_available())
                f_thr = gr.Slider(0.2, 0.8, value=config.SPEAKER_THRESHOLD, step=0.01, label="화자 식별 임계값")
                f_btn = gr.Button("분석", variant="primary")
                f_msg = gr.Markdown()
                f_status = gr.JSON(label="처리 통계")
            with gr.Column(scale=2):
                f_tr = gr.HTML(render_lines([]))
        f_btn.click(on_file_run, [f_audio, f_title, f_py, f_thr], [f_msg, f_tr, f_status])

    # ---------------------------------------------------------------- 탭 4
    with gr.Tab("📝 회의록") as tab_minutes:
        with gr.Row():
            m_sel = gr.Dropdown(choices=meeting_choices(), label="회의 선택", scale=4)
            m_refresh = gr.Button("목록 새로고침", scale=1)
        with gr.Row():
            with gr.Column(scale=3):
                m_gen = gr.Button("🤖 LLM 회의록 생성", variant="primary")
                m_md = gr.Markdown()
            with gr.Column(scale=2):
                gr.Markdown("### 발언 기록")
                m_tr = gr.HTML()
        with gr.Row():
            m_fmt = gr.Radio(["Markdown (.md)", "Word (.docx)", "전사문만 (.md)"], value="Markdown (.md)",
                             label="다운로드 형식")
            m_dl = gr.Button("파일 만들기")
            m_file = gr.File(label="다운로드")
        with gr.Accordion("회의 삭제", open=False):
            m_del_confirm = gr.Checkbox(label="삭제 확인 (발언 기록 포함, 되돌릴 수 없음)")
            m_del = gr.Button("회의 삭제", variant="stop")

        m_refresh.click(on_meeting_refresh, None, m_sel)
        tab_minutes.select(on_meeting_refresh, None, m_sel)
        m_sel.change(on_meeting_select, m_sel, [m_tr, m_md, m_file])
        m_gen.click(on_generate, m_sel, [m_tr, m_md, m_sel])
        m_dl.click(on_download, [m_sel, m_fmt], m_file)
        m_del.click(on_meeting_delete, [m_sel, m_del_confirm], [m_sel, m_tr, m_md, m_del_confirm])

    # 페이지를 열 때마다 화자/회의 목록을 최신 DB 상태로
    def on_load():
        return speaker_table(), gr.update(choices=speaker_choices()), gr.update(choices=meeting_choices())

    demo.load(on_load, None, [sp_table, sp_sel, m_sel])


if __name__ == "__main__":
    # Soft 테마 기본 글꼴(Montserrat/IBM Plex Mono)은 한글과 섞이면 영문이 어색해 보여 한글 글꼴로 통일
    font = [gr.themes.GoogleFont("Noto Sans KR"), "Malgun Gothic", "sans-serif"]
    theme = gr.themes.Soft(font=font, font_mono=[gr.themes.GoogleFont("Noto Sans KR"), "Consolas", "monospace"])
    demo.queue().launch(server_name="127.0.0.1", server_port=7860, css=CSS, theme=theme,
                        allowed_paths=[str(config.DATA_DIR / "exports")])
