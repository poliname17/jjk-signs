"""Превращает поток предсказаний по кадрам в события «знак показан»."""
import numpy as np


class SignTrigger:
    """Сглаживание + удержание + защита от повторов.

    update() вызывается на каждом кадре и возвращает название знака ровно в тот момент,
    когда он сработал, иначе None.
    """

    def __init__(self, classes, none_label="none", ema=0.4, threshold=0.7,
                 hold_sec=0.4, cooldown_sec=0.5, two_hand_classes=(), two_hand_grace=0.5):
        self.classes = list(classes)
        self.none_idx = self.classes.index(none_label)
        # знаки, которые засчитываются только если недавно были видны две руки
        self.two_hand_classes = {self.classes.index(c) for c in two_hand_classes}
        self.two_hand_grace = two_hand_grace   # сек: MediaPipe иногда теряет вторую руку на кадр-другой
        self.last_two_hands = -1e9
        self.ema = ema                    # вес нового кадра в скользящем среднем
        self.threshold = threshold        # минимальная уверенность
        self.hold_sec = hold_sec          # сколько секунд знак надо удерживать
        self.cooldown_sec = cooldown_sec  # минимальная пауза между срабатываниями

        self.smooth = np.zeros(len(self.classes), dtype=np.float32)
        self.smooth[self.none_idx] = 1.0
        self.candidate = None
        self.since = 0.0
        self.armed = True
        self.last_trigger = -1e9

    def update(self, probs, now, n_hands=0):
        if n_hands >= 2:
            self.last_two_hands = now

        if probs is None:                 # руки не найдены = «ничего не показывают»
            probs = np.zeros(len(self.classes), dtype=np.float32)
            probs[self.none_idx] = 1.0
        elif self.two_hand_classes and now - self.last_two_hands > self.two_hand_grace:
            probs = probs.copy()          # две руки не видны -> двуручные знаки считаем «ничем»
            for i in self.two_hand_classes:
                probs[self.none_idx] += probs[i]
                probs[i] = 0.0

        self.smooth = (1 - self.ema) * self.smooth + self.ema * probs
        idx = int(self.smooth.argmax())
        candidate = idx if (idx != self.none_idx and self.smooth[idx] >= self.threshold) else None

        if candidate != self.candidate:   # поза сменилась или пропала
            self.candidate = candidate
            self.since = now
            self.armed = True

        if (candidate is not None and self.armed
                and now - self.since >= self.hold_sec
                and now - self.last_trigger >= self.cooldown_sec):
            self.armed = False            # пока знак держат, повторно не срабатываем
            self.last_trigger = now
            return self.classes[candidate]
        return None

    def hold_progress(self, now):
        """0..1: насколько «заряжен» текущий знак (для индикатора на экране)."""
        if self.candidate is None or not self.armed:
            return 0.0
        return min(1.0, (now - self.since) / self.hold_sec)