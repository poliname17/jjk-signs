import cv2
import time

from common import HandTracker, draw_hands

cap = cv2.VideoCapture(0)
if not cap.isOpened():
    raise SystemExit("Не удалось открыть камеру")

tracker = HandTracker()
fps, prev = 0.0, time.perf_counter()
while True:
    ok, frame = cap.read()
    if not ok:
        break
    frame = cv2.flip(frame, 1)
    hands = tracker.process(frame)
    draw_hands(frame, hands)

    now = time.perf_counter()
    fps = 0.9 * fps + 0.1 / max(now-prev, 1e-6)
    prev = now
    cv2.putText(frame, f"FPS: {fps:.0f}  hands: {len(hands)}", (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)

    cv2.imshow("hand viewer (q - quit)", frame)
    if cv2.waitKey(2) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()
