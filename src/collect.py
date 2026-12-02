import argparse
import csv
from datetime import datetime
from pathlib import Path

import cv2

from common import HandTracker, draw_hands
from features import FEATURE_DIM, hands_to_features

CLASSES = ["none", "infinite_void", "divine_dog", "malevolent_shrine"]
DATA_DIR = Path(__file__).resolve().parent.parent / "data" / "raw"

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--person", required=True)
    parser.add_argument("--every", type=int, default=2)
    args = parser.parse_args()

    session = datetime.now().strftime("%Y%m%d_%H%M%S")
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    out_path = DATA_DIR / f"{args.person}_{session}.csv"

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        raise SystemExit("Не удалось открыть камеру")
    tracker = HandTracker()

    current, recording, frame_idx = 0, False, 0
    counts = {c: 0 for c in CLASSES}

    with open(out_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["label", "person", "session"] + [f"f{i}" for i in range(FEATURE_DIM)])
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            frame = cv2.flip(frame, 1)
            hands = tracker.process(frame)
            draw_hands(frame, hands)

            if recording and hands and frame_idx % args.every == 0:
                feats = hands_to_features(hands)
                writer.writerow([CLASSES[current], args.person, session]
                                + [f"{v:.5f}" for v in feats])
                counts[CLASSES[current]] += 1
            frame_idx += 1
            color = (0, 0, 255) if recording else (200, 200, 200)
            cv2.putText(frame, f"class [{current}]: {CLASSES[current]}", (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
            cv2.putText(frame, "REC" if recording else "paused (r - record)", (10, 60),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
            for i, c in enumerate(CLASSES):
                cv2.putText(frame, f"{i}: {c} - {counts[c]}", (10, 100 + 25 * i),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 1)

            cv2.imshow("collect (q - quit)", frame)
            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
            if key == ord("r"):
                recording = not recording
            if ord("0") <= key < ord("0") + len(CLASSES):
                current = key - ord("0")

    cap.release()
    cv2.destroyAllWindows()
    print(f"Сохранено в {out_path}: {counts}")


if __name__ == "__main__":
    main()