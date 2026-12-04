import numpy as np

from trigger import SignTrigger

CLASSES = ["divine_dog", "infinite_void", "malevolent_shrine", "none"]
FPS = 30


def probs_for(name, p=0.95):
    v = np.full(len(CLASSES), (1 - p) / (len(CLASSES) - 1), dtype=np.float32)
    v[CLASSES.index(name)] = p
    return v


def run(trigger, schedule):
    """schedule: список (название знака или None, секунд). Возвращает [(время, знак), ...]."""
    events, t = [], 0.0
    for name, seconds in schedule:
        for _ in range(int(seconds * FPS)):
            probs = None if name is None else probs_for(name)
            fired = trigger.update(probs, t)
            if fired:
                events.append((round(t, 2), fired))
            t += 1 / FPS
    return events


def test_triggers_once_after_hold():
    events = run(SignTrigger(CLASSES), [("infinite_void", 2.0)])
    assert len(events) == 1
    assert events[0][1] == "infinite_void"
    assert events[0][0] >= 0.4


def test_short_flicker_does_not_trigger():
    assert run(SignTrigger(CLASSES), [("divine_dog", 0.2), ("none", 1.0)]) == []


def test_no_hands_is_like_none():
    assert run(SignTrigger(CLASSES), [(None, 2.0)]) == []


def test_rearm_after_release():
    events = run(SignTrigger(CLASSES), [("divine_dog", 1.0), (None, 0.5), ("divine_dog", 1.0)])
    assert [e[1] for e in events] == ["divine_dog", "divine_dog"]


def test_switching_sign_triggers_new_one():
    events = run(SignTrigger(CLASSES), [("divine_dog", 1.0), ("malevolent_shrine", 1.0)])
    assert [e[1] for e in events] == ["divine_dog", "malevolent_shrine"]
