import numpy as np

N_POINTS = 21
HAND_DIM = N_POINTS * 3
FEATURE_DIM = 2 * HAND_DIM + 2

def normalize_hand(pts):
    pts = pts - pts[0]
    scale = float(np.linalg.norm(pts[9]))
    return pts / (scale + 1e-6), scale

def hands_to_features(hands):
    feats = np.zeros(FEATURE_DIM, dtype = np.float32)
    if not hands:
        return feats

    norm0, scale0 = normalize_hand(hands[0])
    feats[:HAND_DIM] = norm0.ravel()

    if len(hands) > 1 :
        norm1, _ = normalize_hand(hands[1])
        feats[HAND_DIM:2 * HAND_DIM] = norm1.ravel()
        delta = (hands[1][0,:2]- hands[0][0, :2]) / (scale0 + 1e-6)
        feats[2*HAND_DIM:] = delta
    return feats