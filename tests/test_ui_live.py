"""실시간 탭 검증: 마이크 열기/닫기 + 파일 시뮬레이션(4배속). 앱이 실행 중이어야 한다."""
import sys
import time
from pathlib import Path

from gradio_client import Client, handle_file

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config  # noqa: E402

c = Client("http://127.0.0.1:7860/", verbose=False)

# 1) 실제 마이크: 장치가 열리고 오디오가 들어오는지 (무음이면 발화 0개가 정상)
r = c.predict("마이크 테스트", "마이크", None, None, 1, 0.45, api_name="/on_start")
print("시작:", r[0])
time.sleep(4)
tr, st, _ = c.predict(api_name="/on_tick")
print("마이크 상태:", st)
r = c.predict(api_name="/on_stop")
print("종료:", r[0])
mic_mid = int(r[0].split("회의 ID ")[1].split(")")[0])

# 2) 파일 시뮬레이션 4배속
r = c.predict("시뮬레이션", "파일 시뮬레이션", None, handle_file(str(config.DATA_DIR / "test" / "meeting.wav")),
              4, 0.45, api_name="/on_start")
print("시작:", r[0])
time.sleep(18)
tr, st, msg = c.predict(api_name="/on_tick")
print("상태:", st)
print("메시지:", msg)
r = c.predict(api_name="/on_stop")
print("종료:", r[0])
sim_mid = int(r[0].split("회의 ID ")[1].split(")")[0])
print("발화 줄 수:", r[1].count("tr-line"))

c.predict(api_name="/on_meeting_refresh")  # 브라우저에서 탭을 여는 것과 같음
for mid in (mic_mid, sim_mid):
    c.predict(mid, True, api_name="/on_meeting_delete")
print("실시간 UI 테스트 통과")
