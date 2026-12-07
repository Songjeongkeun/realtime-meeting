"""6단계 검증: 실행 중인 Gradio 앱의 이벤트를 gradio_client로 호출한다.
앱을 먼저 실행:  .venv\\Scripts\\python.exe app.py
테스트가 만든 화자/회의는 마지막에 삭제한다.
"""
import sys
from pathlib import Path

from gradio_client import Client, handle_file

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config  # noqa: E402

T = config.DATA_DIR / "test"
c = Client("http://127.0.0.1:7860/", verbose=False)
api = c.view_api(return_format="dict", print_info=False)["named_endpoints"]
print("엔드포인트:", sorted(api))

r = c.predict("테스트A", "기획팀", handle_file(str(T / "enroll_A.wav")), api_name="/on_register")
print("등록A:", r[0])
r = c.predict("테스트B", "개발팀", handle_file(str(T / "enroll_B.wav")), api_name="/on_register")
print("등록B:", r[0])
table = r[1]
rows = table["data"] if isinstance(table, dict) else table
ids = {row[1]: row[0] for row in rows}
print("목록:", rows)

r = c.predict(ids["테스트B"], "테스트B2", "백엔드", api_name="/on_update")
print("수정:", r[0])
r = c.predict(handle_file(str(T / "meeting.wav")), 0.45, api_name="/on_test_identify")
print("식별 테스트:\n", r)

r = c.predict(handle_file(str(T / "meeting.wav")), "UI 테스트 회의", False, 0.45, api_name="/on_file_run")
print("파일 분석:", r[0])
assert "테스트A" in r[1] and "테스트B2" in r[1], "화자 이름이 전사문에 없음"

choices = c.predict(api_name="/on_meeting_refresh")
print("회의 목록:", choices)
mid = int(r[0].split("회의 ID ")[1].split(")")[0])
tr, md, _ = c.predict(mid, api_name="/on_meeting_select")
f = c.predict(mid, "전사문만 (.md)", api_name="/on_download")
print("다운로드:", f)
print(Path(f).read_text(encoding="utf-8")[:400])

# 정리
c.predict(mid, True, api_name="/on_meeting_delete")
for name in ("테스트A", "테스트B2"):
    pass
c.predict(ids["테스트A"], True, api_name="/on_delete")
r = c.predict(ids["테스트B"], True, api_name="/on_delete")
print("삭제 후 목록:", r[1])
print("UI API 테스트 통과")
