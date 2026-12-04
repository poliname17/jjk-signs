"""Эффекты для знаков: процедурная графика + картинки по краям экрана + японские подписи.

Эффект - объект со временем жизни: демо вызывает update(dt), затем draw(frame, anchor).
Картинки лежат в assets/, шрифт для подписей - в assets/fonts/ (иначе берётся системный японский).
"""
import math
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np

ASSETS = Path(__file__).resolve().parent.parent / "assets"
FALLBACK_FONT = cv2.FONT_HERSHEY_DUPLEX

SYSTEM_FONTS = [                                    # японские шрифты macOS
    "/System/Library/Fonts/ヒラギノ明朝 ProN.ttc",
    "/System/Library/Fonts/ヒラギノ角ゴシック W8.ttc",
    "/Library/Fonts/Arial Unicode.ttf",
]


def find_font():
    """Свой шрифт из assets/fonts имеет приоритет, затем системные."""
    own = sorted(p for ext in ("ttf", "otf", "ttc") for p in (ASSETS / "fonts").glob(f"*.{ext}"))
    for path in [*own, *map(Path, SYSTEM_FONTS)]:
        if path.exists():
            return str(path)
    return None


FONT_PATH = find_font()


# ---------- вспомогательные функции ----------
def envelope(t, duration, fade=0.35):
    """Плавное появление и исчезновение: 0 -> 1 -> 0."""
    fade_in = min(1.0, t / fade)
    fade_out = min(1.0, (duration - t) / fade)
    return float(max(0.0, min(fade_in, fade_out)))


def glow(layer, sigma=3):
    """Свечение: размываем уменьшенную копию слоя (так дёшево по времени)."""
    H, W = layer.shape[:2]
    small = cv2.resize(layer, (max(1, W // 4), max(1, H // 4)))
    small = cv2.GaussianBlur(small, (0, 0), sigma)
    return cv2.resize(small, (W, H))


def blend_rgba(frame, rgba, center, opacity):
    """Накладывает BGRA-картинку на кадр с учётом прозрачности и границ кадра."""
    h, w = rgba.shape[:2]
    H, W = frame.shape[:2]
    x0, y0 = int(center[0] - w / 2), int(center[1] - h / 2)
    fx0, fy0 = max(x0, 0), max(y0, 0)
    fx1, fy1 = min(x0 + w, W), min(y0 + h, H)
    if fx0 >= fx1 or fy0 >= fy1:
        return
    crop = rgba[fy0 - y0:fy1 - y0, fx0 - x0:fx1 - x0]
    alpha = crop[:, :, 3:4].astype(np.float32) / 255.0 * opacity
    region = frame[fy0:fy1, fx0:fx1].astype(np.float32)
    frame[fy0:fy1, fx0:fx1] = (region * (1 - alpha) + crop[:, :, :3] * alpha).astype(np.uint8)


@lru_cache(maxsize=None)
def load_rgba(path):
    """Читает PNG с прозрачностью (или None, если файла нет)."""
    img = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if img is None:
        print(f"[effects] нет файла {Path(path).name}, картинка пропущена")
        return None
    if img.ndim == 2:
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    if img.shape[2] == 3:
        img = np.concatenate([img, np.full(img.shape[:2] + (1,), 255, np.uint8)], axis=2)
    return img


# ---------- картинка у края экрана ----------
class Sprite:
    """side: 'left' | 'right' | 'bottom-left'. Выезжает из-за края вместе с появлением эффекта."""

    def __init__(self, filename, side, width_frac):
        self.img = load_rgba(ASSETS / filename)
        self.side = side
        self.width_frac = width_frac
        self._scaled, self._frame_w = None, None

    def draw(self, frame, k):
        if self.img is None:
            return
        H, W = frame.shape[:2]
        if self._frame_w != W:
            w = int(W * self.width_frac)
            h = int(self.img.shape[0] * w / self.img.shape[1])
            self._scaled = cv2.resize(self.img, (w, h), interpolation=cv2.INTER_AREA)
            self._frame_w = W
        h, w = self._scaled.shape[:2]
        slide = 1.0 - k                                   # 1 - за краем экрана, 0 - на месте
        if self.side == "left":
            x0, y0 = -w * slide, H - h
        elif self.side == "right":
            x0, y0 = W - w + w * slide, H - h
        else:                                             # bottom-left
            x0, y0 = 0, H - h + h * slide
        blend_rgba(frame, self._scaled, (x0 + w / 2, y0 + h / 2), min(1.0, 1.5 * k))


# ---------- подпись в стиле аниме ----------
def render_caption(lines, base_px):
    """lines: [(текст, масштаб размера)] -> BGRA: белые иероглифы с чёрной обводкой."""
    if FONT_PATH is None:
        return None
    try:
        from PIL import Image, ImageDraw, ImageFont

        def load_font(size):
            for index in (1, 0):                          # у Hiragino index 1 - жирнее
                try:
                    return ImageFont.truetype(FONT_PATH, size, index=index)
                except OSError:
                    continue
            raise OSError("шрифт не загрузился")

        outline = max(3, base_px // 8)                    # чёрная обводка
        bold = max(1, base_px // 40)                      # «утолщение» белого
        fonts = [load_font(int(base_px * scale)) for _, scale in lines]
        boxes = [f.getbbox(text, stroke_width=outline) for (text, _), f in zip(lines, fonts)]
        sizes = [(b[2] - b[0], b[3] - b[1]) for b in boxes]

        pad, gap = outline, base_px // 10
        W = max(w for w, _ in sizes) + 2 * pad
        H = sum(h for _, h in sizes) + gap * (len(lines) - 1) + 2 * pad
        img = Image.new("RGBA", (W, H), (0, 0, 0, 0))
        draw = ImageDraw.Draw(img)

        y = pad
        for (text, _), font, box, (w, h) in zip(lines, fonts, boxes, sizes):
            xy = ((W - w) // 2 - box[0], y - box[1])
            draw.text(xy, text, font=font, fill=(0, 0, 0, 255),
                      stroke_width=outline, stroke_fill=(0, 0, 0, 255))
            draw.text(xy, text, font=font, fill=(255, 255, 255, 255),
                      stroke_width=bold, stroke_fill=(255, 255, 255, 255))
            y += h + gap
        return cv2.cvtColor(np.array(img), cv2.COLOR_RGBA2BGRA)
    except Exception as e:                                # нет Pillow/шрифта -> запасная подпись
        print(f"[effects] не удалось нарисовать японскую подпись: {e}")
        return None


# ---------- базовый класс ----------
class Effect:
    name = ""
    lines = []              # [(текст, масштаб)] - подпись иероглифами
    caption_en = ""         # запасная подпись, если нет японского шрифта
    duration = 3.5

    def __init__(self):
        self.t = 0.0
        self.dt = 0.0
        self.sprites = []
        self._caption, self._caption_size = None, None

    @property
    def finished(self):
        return self.t >= self.duration

    def update(self, dt):
        self.t += dt
        self.dt = dt

    def draw(self, frame, anchor):
        k = envelope(self.t, self.duration)
        frame = self.render(frame, anchor, k)
        for sprite in self.sprites:
            sprite.draw(frame, k)
        self._draw_caption(frame, k)
        return frame

    def _draw_caption(self, frame, k):
        if k <= 0:
            return
        H, W = frame.shape[:2]
        if self._caption_size != (W, H):                  # рисуем подпись один раз для размера кадра
            cap = render_caption(self.lines, int(H * 0.12))
            if cap is not None and cap.shape[1] > 0.85 * W:
                scale = 0.85 * W / cap.shape[1]
                cap = cv2.resize(cap, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
            self._caption, self._caption_size = cap, (W, H)

        if self._caption is not None:
            h = self._caption.shape[0]
            blend_rgba(frame, self._caption, (W / 2, H * 0.03 + h / 2), k)
        else:
            scale = W / 640 * 0.9
            (tw, _), _ = cv2.getTextSize(self.caption_en, FALLBACK_FONT, scale, 2)
            org = ((W - tw) // 2, int(H * 0.1))
            c = int(255 * k)
            cv2.putText(frame, self.caption_en, org, FALLBACK_FONT, scale, (0, 0, 0), 6, cv2.LINE_AA)
            cv2.putText(frame, self.caption_en, org, FALLBACK_FONT, scale, (c, c, c), 2, cv2.LINE_AA)

    def render(self, frame, anchor, k):
        return frame


# ---------- эффекты ----------
class InfiniteVoid(Effect):
    """Экран темнеет, из точки между руками летят звёздные лучи, в центре пульсирует свет."""
    name = "infinite_void"
    caption_en = "DOMAIN EXPANSION: INFINITE VOID"
    N = 220

    def __init__(self):
        super().__init__()
        rng = np.random.default_rng(1)
        self.theta = rng.uniform(0, 2 * np.pi, self.N)
        self.speed = rng.uniform(0.25, 0.9, self.N)
        self.phase = rng.uniform(0, 1, self.N)

    def render(self, frame, anchor, k):
        H, W = frame.shape[:2]
        cx, cy = float(anchor[0]), float(anchor[1])
        out = frame.astype(np.float32) * (1 - 0.8 * k)
        layer = np.zeros_like(frame)
        rmax = math.hypot(W, H)

        progress = (self.phase + self.speed * self.t * 0.5) % 1.0     # 0 у центра, 1 у края
        for th, p in zip(self.theta, progress):
            r1 = p ** 2 * rmax
            r0 = max(0.0, r1 - (10 + 160 * p))                        # хвост растёт с расстоянием
            c, s = math.cos(th), math.sin(th)
            b = int(255 * min(1.0, 0.25 + p))
            cv2.line(layer,
                     (int(cx + r0 * c), int(cy + r0 * s)),
                     (int(cx + r1 * c), int(cy + r1 * s)),
                     (b, int(b * 0.92), int(b * 0.75)), 1 + int(2 * p), cv2.LINE_AA)

        cv2.circle(layer, (int(cx), int(cy)), int(25 + 15 * math.sin(self.t * 6)),
                   (255, 255, 255), -1, cv2.LINE_AA)
        out += (layer.astype(np.float32) + glow(layer, 4).astype(np.float32) * 1.5) * k
        return np.clip(out, 0, 255).astype(np.uint8)


class MalevolentShrine(Effect):
    """Красный оттенок, дрожание кадра, вспышки белых разрезов; святилище в левом нижнем углу."""
    name = "malevolent_shrine"
    caption_en = "DOMAIN EXPANSION: MALEVOLENT SHRINE"
    LIFE = 0.3

    def __init__(self):
        super().__init__()
        self.rng = np.random.default_rng(2)
        self.slashes = []                  # (время появления, начало, конец)
        self.next_spawn = 0.0
        self.sprites = [Sprite("malevolent_shrine.png", "bottom-left", 0.34)]

    def render(self, frame, anchor, k):
        H, W = frame.shape[:2]
        cx, cy = float(anchor[0]), float(anchor[1])

        if self.t >= self.next_spawn and k > 0.15:
            ang = self.rng.uniform(0, math.pi)
            off = self.rng.normal(0, 0.18 * W, 2)
            mx, my = cx + off[0], cy + off[1]
            dx, dy = math.cos(ang) * 0.7 * W, math.sin(ang) * 0.7 * W
            self.slashes.append((self.t, (int(mx - dx), int(my - dy)), (int(mx + dx), int(my + dy))))
            self.next_spawn = self.t + self.rng.uniform(0.05, 0.12)
        self.slashes = [s for s in self.slashes if self.t - s[0] < self.LIFE]

        sx, sy = self.rng.normal(0, 3 * k, 2)                          # дрожание кадра
        M = np.float32([[1, 0, sx], [0, 1, sy]])
        base = cv2.warpAffine(frame, M, (W, H), borderMode=cv2.BORDER_REFLECT)
        tint = np.full_like(base, (20, 0, 110))
        base = cv2.addWeighted(base, 1 - 0.45 * k, tint, 0.45 * k, 0)

        layer = np.zeros_like(frame)
        for born, p0, p1 in self.slashes:
            f = 1.0 - (self.t - born) / self.LIFE
            cv2.line(layer, p0, p1, (0, 0, int(255 * f)), 2 + int(10 * f), cv2.LINE_AA)
            cv2.line(layer, p0, p1, (int(255 * f),) * 3, 1 + int(2 * f), cv2.LINE_AA)

        out = base.astype(np.float32) + (layer.astype(np.float32) + glow(layer, 3).astype(np.float32)) * k
        return np.clip(out, 0, 255).astype(np.uint8)


class DivineDog(Effect):
    """Тёмный «дым теней» от рук; чёрный и белый пёс выходят по сторонам экрана."""
    name = "divine_dog"
    caption_en = "TEN SHADOWS: DIVINE DOGS"

    def __init__(self):
        super().__init__()
        self.rng = np.random.default_rng(3)
        self.particles = []                # [x, y, vx, vy, возраст, жизнь, радиус]
        self.sprites = [Sprite("divine_dog_black.png", "left", 0.36),
                        Sprite("divine_dog_white.png", "right", 0.36)]

    def render(self, frame, anchor, k):
        H, W = frame.shape[:2]
        cx, cy = float(anchor[0]), float(anchor[1])

        if k > 0.05:
            for _ in range(7):
                self.particles.append([
                    cx + self.rng.normal(0, 0.05 * W), cy + self.rng.normal(0, 0.04 * H),
                    self.rng.normal(0, 40), self.rng.normal(-60, 40),
                    0.0, self.rng.uniform(0.8, 1.6), self.rng.uniform(12, 28),
                ])

        mask = np.zeros((max(1, H // 4), max(1, W // 4)), np.uint8)    # маску считаем в 4 раза меньше
        alive = []
        for p in self.particles:
            p[4] += self.dt
            if p[4] >= p[5]:
                continue
            p[0] += p[2] * self.dt
            p[1] += p[3] * self.dt
            life = p[4] / p[5]
            radius = p[6] * (1 + 1.8 * life)                           # дым растёт и тает
            cv2.circle(mask, (int(p[0] / 4), int(p[1] / 4)), max(1, int(radius / 4)),
                       int(255 * (1 - life)), -1)
            alive.append(p)
        self.particles = alive

        mask = cv2.GaussianBlur(mask, (0, 0), 2.5)
        alpha = cv2.resize(mask, (W, H)).astype(np.float32) / 255.0
        alpha = (alpha * 0.92 * min(1.0, k * 3))[..., None]

        base = frame.astype(np.float32) * (1 - 0.35 * k)
        shadow = np.array((45, 0, 55), np.float32)                     # тёмно-фиолетовый (BGR)
        out = base * (1 - alpha) + shadow * alpha
        return np.clip(out, 0, 255).astype(np.uint8)


EFFECTS = {cls.name: cls for cls in (InfiniteVoid, DivineDog, MalevolentShrine)}


def create_effect(label):
    cls = EFFECTS.get(label)
    return cls() if cls else None
