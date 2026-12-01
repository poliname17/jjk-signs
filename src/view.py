import cv2

cap = cv2.VideoCapture(0)
if not cap.isOpened():
    raise SystemExit("Не удалось открыть камеру")

while True:
    ok, frame = cap.read()
    if not ok:
        break
    frame = cv2.flip(frame, 1)
    cv2.imshow("camera (q - quit)", frame)
    if cv2.waitKey(2) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()
