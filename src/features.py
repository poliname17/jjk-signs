import numpy as np

N_POINTS = 21
HAND_DIM = N_POINTS * 3
FEATURE_DIM = 2 * HAND_DIM + 2


def normalize_hand(pts):
    pts = pts - pts[0]                      # запястье в начало координат
    scale = float(np.linalg.norm(pts[9]))   # размер ладони
    return pts / (scale + 1e-6), scale


def hands_to_features(hands):
    feats = np.zeros(FEATURE_DIM, dtype=np.float32)
    if not hands:
        return feats

    norm0, scale0 = normalize_hand(hands[0])
    feats[:HAND_DIM] = norm0.ravel()

    if len(hands) > 1:
        norm1, _ = normalize_hand(hands[1])
        feats[HAND_DIM:2 * HAND_DIM] = norm1.ravel()
        delta = (hands[1][0, :2] - hands[0][0, :2]) / (scale0 + 1e-6)
        feats[2 * HAND_DIM:] = delta
    return feats


def add_flag(X):
    """Добавляет колонку: 1.0, если вторая рука найдена."""
    has_second = (np.abs(X[:, HAND_DIM:2 * HAND_DIM]).sum(axis=1) > 0).astype(np.float32)
    return np.hstack([X, has_second[:, None]])


def mirror(X):
    """Зеркальное отражение по горизонтали (только для обучающей выборки)."""
    h0 = X[:, :HAND_DIM].reshape(-1, 21, 3).copy()
    h1 = X[:, HAND_DIM:2 * HAND_DIM].reshape(-1, 21, 3).copy()
    has_second = np.abs(h1).sum(axis=(1, 2)) > 0

    h0[:, :, 0] *= -1
    h1[:, :, 0] *= -1

    new0 = np.where(has_second[:, None, None], h1, h0)     # две руки меняются местами
    new1 = np.where(has_second[:, None, None], h0, 0.0)    # одна рука остаётся в слоте 0

    out = X.copy()
    out[:, :HAND_DIM] = new0.reshape(-1, HAND_DIM)
    out[:, HAND_DIM:2 * HAND_DIM] = new1.reshape(-1, HAND_DIM)
    out[:, 127] *= -1                                       # dy между запястьями меняет знак
    return out
