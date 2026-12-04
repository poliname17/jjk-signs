import numpy as np

from features import add_flag, hands_to_features, mirror


def fake_hand(seed):
    return np.random.default_rng(seed).uniform(0, 500, (21, 3)).astype(np.float32)


def test_mirror_twice_is_identity():
    X = np.stack([hands_to_features([fake_hand(0), fake_hand(1)]),
                  hands_to_features([fake_hand(2)])])
    assert np.allclose(mirror(mirror(X)), X, atol=1e-6)


def test_add_flag():
    X = np.stack([hands_to_features([fake_hand(0)]),
                  hands_to_features([fake_hand(0), fake_hand(1)])])
    out = add_flag(X)
    assert out.shape == (2, 129)
    assert out[:, -1].tolist() == [0.0, 1.0]
