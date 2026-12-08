"""Демо: знаки рук -> эффекты на экране.

  python src/demo.py              # распознавание по обученной модели
  python src/demo.py --keys-only  # без модели: цифры 1-3 запускают эффекты (отладка графики)
  python src/demo.py --small      # камера 640x480, если FPS низкий (флаги можно комбинировать)

Клавиши: q - выход, d - показать/скрыть отладку (скелет рук, FPS, класс), 1-3 - запустить эффект вручную.
"""
import argparse
import time

import cv2
import numpy as np

from common import HandTracker, draw_hands
from effects import EFFECTS, create_effect
from trigger import SignTrigger

FONT = cv2.FONT_HERSHEY_SIMPLEX
TWO_HAND_SIGNS = ("divine_dog", "malevolent_shrine")     # без двух рук не срабатывают


def hands_center(hands):
    if not hands:
        return None
    return np.concatenate([h[:, :2] for h in hands]).mean(axis=0)


def draw_debug(frame, fps, trigger, now):
    cv2.putText(frame, f"FPS {fps:.0f}", (10, 25), FONT, 0.6, (255, 255, 255), 1, cv2.LINE_AA)
    if trigger is None:
        return
    idx = int(trigger.smooth.argmax())
    cv2.putText(frame, f"{trigger.classes[idx]} {trigger.smooth[idx]:.2f}", (10, 50),
                FONT, 0.6, (255, 255, 255), 1, cv2.LINE_AA)
    progress = trigger.hold_progress(now)
    if progress > 0:                                   # индикатор «заряда» знака
        cv2.rectangle(frame, (10, 62), (210, 74), (255, 255, 255), 1)
        cv2.rectangle(frame, (10, 62), (10 + int(200 * progress), 74), (0, 255, 0), -1)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--keys-only", action="store_true")
    parser.add_argument("--small", action="store_true", help="камера 640x480 (быстрее, если FPS низкий)")
    args = parser.parse_args()

    tracker = HandTracker()
    classifier = trigger = None
    if not args.keys_only:
        from model import Classifier          # torch нужен только в режиме модели
        classifier = Classifier()
        trigger = SignTrigger(classifier.classes, two_hand_classes=TWO_HAND_SIGNS)
    key_to_effect = {str(i + 1): name for i, name in enumerate(EFFECTS)}

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        raise SystemExit("Не удалось открыть камеру")
    if args.small:
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

    effect, debug, pending = None, False, None   # отладка выключена: чистый экран
    anchor, fps, prev = None, 0.0, time.perf_counter()

    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frame = cv2.flip(frame, 1)             # так же, как при сборе данных!
        H, W = frame.shape[:2]
        if anchor is None:
            anchor = np.array([W / 2, H / 2], dtype=np.float64)

        now = time.perf_counter()
        dt, prev = now - prev, now
        fps = 0.9 * fps + 0.1 / max(dt, 1e-6)

        hands = tracker.process(frame)

        label = pending
        pending = None
        if trigger is not None:
            probs = classifier.predict_proba(hands) if hands else None
            label = trigger.update(probs, now, n_hands=len(hands)) or label

        center = hands_center(hands)
        if center is not None:
            anchor = 0.85 * anchor + 0.15 * center     # сглаживаем, чтобы эффект не дрожал

        if label:
            new_effect = create_effect(label)
            if new_effect is not None:
                effect = new_effect

        if effect is not None:
            effect.update(dt)
            frame = effect.draw(frame, anchor)
            if effect.finished:
                effect = None

        if debug:
            draw_hands(frame, hands)
            draw_debug(frame, fps, trigger, now)

        cv2.imshow("jjk signs (q - quit)", frame)
        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break
        if key == ord("d"):
            debug = not debug
        if chr(key) in key_to_effect:
            pending = key_to_effect[chr(key)]

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
