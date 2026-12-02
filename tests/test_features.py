import numpy as np

from features import FEATURE_DIM, hands_to_features


def fake_hand(seed):
    return np.random.default_rng(seed).uniform(0, 500, (21, 3)).astype(np.float32)


def test_shapes():
    h0, h1 = fake_hand(0), fake_hand(1)
    assert hands_to_features([]).shape == (FEATURE_DIM,)
    assert hands_to_features([h0]).shape == (FEATURE_DIM,)
    assert hands_to_features([h0, h1]).shape == (FEATURE_DIM,)


def test_shift_and_scale_invariance():
    h = fake_hand(0)
    moved = h * 2.5 + 100          # дальше/ближе и в другом месте кадра
    assert np.allclose(hands_to_features([h]), hands_to_features([moved]), atol=1e-4)


def test_no_hands_gives_zeros():
    assert not hands_to_features([]).any()