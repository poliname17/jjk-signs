"""Убирает белый фон у картинки и сохраняет PNG с прозрачностью.

python tools/make_transparent.py dd1.jpg assets/divine_dog_black.png --holes

--holes: дополнительно вырезает мелкие чисто-белые «дырки» внутри фигуры (просветы между лапами).

Фоном считается белая область, связанная с краем картинки (так белая шерсть внутри контура остаётся).
"""
import sys

import cv2
import numpy as np


def make_transparent(src, dst, white=235, shrink=1, feather=0.8, holes=False):
    img = cv2.imread(src, cv2.IMREAD_COLOR)
    near_white = (img.min(axis=2) >= white).astype(np.uint8)

    # связные белые области; фон - те, что касаются края картинки
    n, labels = cv2.connectedComponents(near_white, connectivity=4)
    border = np.unique(np.concatenate([labels[0], labels[-1], labels[:, 0], labels[:, -1]]))
    background = np.isin(labels, [b for b in border if b != 0]) & (near_white == 1)

    if holes:                                    # мелкие чисто-белые области внутри фигуры тоже фон
        pure = (img.min(axis=2) >= 250).astype(np.uint8)
        n2, lab2, stats, _ = cv2.connectedComponentsWithStats(pure, connectivity=4)
        for i in range(1, n2):
            if stats[i, cv2.CC_STAT_AREA] <= 2500:
                background |= lab2 == i

    mask = (~background).astype(np.uint8) * 255
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))   # убираем одиночные точки
    if shrink:                                                                  # срезаем белую кайму
        mask = cv2.erode(mask, np.ones((3, 3), np.uint8), iterations=shrink)
    alpha = cv2.GaussianBlur(mask, (0, 0), feather)                             # мягкий край

    out = np.dstack([img, alpha])
    ys, xs = np.where(alpha > 10)                                               # обрезаем по содержимому
    out = out[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
    cv2.imwrite(dst, out)
    return out.shape


if __name__ == "__main__":
    print(make_transparent(sys.argv[1], sys.argv[2], holes="--holes" in sys.argv))
