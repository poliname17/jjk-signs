import numpy as np

import effects


def test_effects_smoke():
    """Каждый эффект рисуется несколько кадров без ошибок и не меняет размер кадра."""
    frame = np.zeros((360, 640, 3), np.uint8)
    for name in effects.EFFECTS:
        effect = effects.create_effect(name)
        for _ in range(10):
            effect.update(1 / 30)
            out = effect.draw(frame.copy(), np.array([320.0, 200.0]))
            assert out.shape == frame.shape and out.dtype == np.uint8


def test_unknown_label_gives_no_effect():
    assert effects.create_effect("none") is None
