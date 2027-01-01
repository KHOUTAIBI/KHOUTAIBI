"""A small software 3D renderer shared by the README animations."""
from multiprocessing import Pool
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

HERE = Path(__file__).resolve().parent
DATA = HERE / "data"
OUT = HERE.parent

TILE = (12, 17, 27)
FG = (236, 241, 248)
MUTED = (152, 163, 179)
LINE = (44, 55, 74)
BLUE = (57, 135, 229)
ORANGE = (232, 105, 52)
AMBER = (242, 178, 74)
TEAL = (43, 182, 196)

W, H = 640, 400  # size of a project tile
SS = 2           # supersampling factor

_ANCHORS = np.array([[57, 135, 229], [43, 182, 196], [242, 190, 92], [232, 105, 52], [150, 84, 150]], float)


def cyclic(t):
    """Cyclic palette: t in [0, 1) -> RGB, for anything that behaves like an angle."""
    t = (np.asarray(t, float) % 1.0) * len(_ANCHORS)
    i = np.floor(t).astype(int) % len(_ANCHORS)
    f = (t - np.floor(t))[..., None]
    f = f * f * (3 - 2 * f)
    return _ANCHORS[i] * (1 - f) + _ANCHORS[(i + 1) % len(_ANCHORS)] * f


def mix(a, b, t):
    t = np.asarray(t, float)
    a, b = np.asarray(a, float), np.asarray(b, float)
    return a * (1 - t[..., None]) + b * t[..., None] if t.ndim else a * (1 - t) + b * t


def ease(t):
    t = np.clip(t, 0, 1)
    return t * t * t * (t * (6 * t - 15) + 10)


def rgb(c):
    return tuple(int(v) for v in np.clip(c, 0, 255))


def font(size, weight="Medium"):
    for name in (f"/usr/share/fonts/truetype/lato/Lato-{weight}.ttf", "DejaVuSans.ttf"):
        try:
            return ImageFont.truetype(name, int(size * SS))
        except OSError:
            continue
    return ImageFont.load_default()


class Camera:
    """Perspective camera orbiting the origin. World z points up."""

    def __init__(self, yaw=0.0, pitch=0.35, dist=6.0, zoom=1.0, center=(W / 2, H / 2), size=H):
        cy, sy, cp, sp = np.cos(yaw), np.sin(yaw), np.cos(pitch), np.sin(pitch)
        right = np.array([cy, sy, 0.0])
        fwd = np.array([-sy * cp, cy * cp, -sp])
        self.R = np.stack([right, np.cross(right, fwd), fwd])
        self.dist, self.f = dist, zoom * size * SS * dist / 4
        self.c = np.array(center, float) * SS

    def __call__(self, P):
        q = np.asarray(P, float) @ self.R.T
        z = q[..., 2] + self.dist
        s = self.f / z
        return np.stack([self.c[0] + q[..., 0] * s, self.c[1] - q[..., 1] * s], -1), z, s


class Canvas:
    def __init__(self, size=(W, H), bg=TILE):
        self.size, self.bg = size, bg
        self.img = Image.new("RGB", (size[0] * SS, size[1] * SS), bg)
        self.d = ImageDraw.Draw(self.img, "RGBA")

    def dots(self, xy, r, colors, alpha=None):
        a = np.full(len(xy), 255) if alpha is None else np.clip(np.asarray(alpha) * 255, 0, 255).astype(int)
        r = np.broadcast_to(r, len(xy))
        for (x, y), k, c, al in zip(xy, r, np.clip(colors, 0, 255).astype(int), a):
            self.d.ellipse((x - k, y - k, x + k, y + k), fill=(c[0], c[1], c[2], al))

    def text(self, xy, s, size=13, fill=MUTED, weight="Medium", anchor="la"):
        self.d.text((xy[0] * SS, xy[1] * SS), s, font=font(size, weight), fill=rgb(fill), anchor=anchor)

    def legend(self, items, x=22, y=None, gap=20, size=13):
        y = self.size[1] - 27 if y is None else y
        r = 0.35 * size
        for color, label in items:
            self.d.ellipse((x * SS, (y + 7.5 - r) * SS, (x + 2 * r) * SS, (y + 7.5 + r) * SS), fill=rgb(color))
            self.text((x + 2 * r + 7, y + 7), label, size, MUTED, anchor="lm")
            x += 2 * r + 7 + font(size).getlength(label) / SS + gap

    def finish(self, glow=0.0, radius=16, glow_from=0):
        a = np.asarray(self.img.resize(self.size, Image.LANCZOS))
        if glow:
            b = a.astype(np.float32) - np.array(self.bg, np.float32)
            g = cv2.GaussianBlur(np.maximum(b, 0), (0, 0), 7)
            g[:, :glow_from] = 0
            a = np.clip(a + glow * g, 0, 255).astype(np.uint8)
        return rounded(Image.fromarray(a), radius)


def rounded(img, radius=16):
    if not radius:
        return img
    k = 4
    m = Image.new("L", (img.width * k, img.height * k), 0)
    ImageDraw.Draw(m).rounded_rectangle((0, 0, m.width - 1, m.height - 1), radius * k, fill=255)
    img = img.convert("RGB")
    img.putalpha(m.resize(img.size, Image.LANCZOS))
    return img


def save(frames, name, fps=20, quality=72, start=0):
    """Write a looping WebP. `start` picks the opening frame, which is all that static viewers show."""
    path = OUT / name
    frames = frames[start:] + frames[:start]
    frames[0].save(path, save_all=True, append_images=frames[1:], duration=round(1000 / fps), loop=0,
                   quality=quality, method=4, alpha_quality=90, minimize_size=False)
    print(f"{name}: {len(frames)} frames, {frames[0].size[0]}x{frames[0].size[1]}, {path.stat().st_size / 1e6:.2f} MB")


def caption(cv, names, weights, y=374, size=21, gap=46):
    """Name the stages of an animation along the bottom edge; the active stage is the bright one."""
    widths = [font(size, "Semibold").getlength(n) / SS for n in names]
    x = (cv.size[0] - sum(widths) - gap * (len(names) - 1)) / 2
    for i, (name, w, a) in enumerate(zip(names, widths, weights)):
        cv.text((x, y), name, size, mix((98, 110, 130), FG, a), "Semibold", "lm")
        if i < len(names) - 1:
            cv.d.line(((x + w + 11) * SS, (y + 1) * SS, (x + w + gap - 11) * SS, (y + 1) * SS), fill=(74, 88, 112), width=4)
        x += w + gap


def colorbar(cv, ramp, low, high, x, y, width=92, alpha=1.0, size=17):
    """Small horizontal colour bar; `ramp` maps values in [0, 1] to RGB."""
    bar = mix(np.array(cv.bg, float)[None], ramp(np.linspace(0, 1, width * SS)), np.full(width * SS, alpha))
    for i, c in enumerate(bar):
        cv.d.line((x * SS + i, y * SS, x * SS + i, (y + 9) * SS), fill=rgb(c))
    ink = mix(cv.bg, MUTED, alpha)
    cv.text((x - 8, y + 4), low, size, ink, anchor="rm")
    cv.text((x + width + 8, y + 4), high, size, ink, anchor="lm")


def sequential(stops):
    """Piecewise linear ramp through a few RGB stops."""
    stops = np.array(stops, float)
    knots = np.linspace(0, 1, len(stops))
    return lambda t: np.stack([np.interp(t, knots, stops[:, k]) for k in range(3)], -1)


def paint(cv, polygons, colors, depth):
    """Painter's algorithm for many small convex polygons (n, k, 2), far ones first."""
    img = np.array(cv.img)
    o = np.argsort(-depth)
    pts = np.round(polygons[o] * 16).astype(np.int32)
    for p, c in zip(pts, np.clip(colors[o], 0, 255).tolist()):
        cv2.fillConvexPoly(img, p, c, cv2.LINE_8, 4)
    cv.img = Image.fromarray(img)
    cv.d = ImageDraw.Draw(cv.img, "RGBA")


def relief(cv, cam, P, color, base=None, side=(40, 52, 74)):
    """Draw a height field with corners P (h, w, 3) and one colour per cell. `base` closes the block below."""
    xy, z, _ = cam(P)
    quads = np.stack([xy[:-1, :-1], xy[:-1, 1:], xy[1:, 1:], xy[1:, :-1]], 2).reshape(-1, 4, 2)
    paint(cv, quads, np.asarray(color, float).reshape(-1, 3), (z[:-1, :-1] + z[1:, 1:]).ravel())
    if base is None:
        return
    eye = -cam.R[2] * cam.dist
    for edge in (P[0], P[-1], P[:, 0], P[:, -1]):
        out = edge.mean(0) - P.reshape(-1, 3).mean(0)
        out = np.array([out[0], 0, 0]) if abs(out[0]) > abs(out[1]) else np.array([0, out[1], 0])
        if (out * (eye - edge.mean(0))).sum() > 0:
            low = edge.copy()
            low[:, 2] = base
            n = out / np.linalg.norm(out)
            ring, _, _ = cam(np.concatenate([edge, low[::-1]]))
            cv.d.polygon([tuple(q) for q in ring], fill=rgb(np.array(side) * (0.62 + 0.38 * abs(n @ cam.R[0]))))


def hillshade(Z, cell, light=(-0.5, 0.45, 0.75), ambient=0.5):
    """Lambert shading of a height grid, one value per cell, rows running south."""
    light = np.array(light) / np.linalg.norm(light)
    gy, gx = np.gradient(Z, cell)
    n = np.stack([-gx, gy, np.ones_like(Z)], -1)
    n /= np.linalg.norm(n, axis=-1, keepdims=True)
    s = ambient + (1 - ambient) * np.clip(n @ light, 0, 1) / light[2]
    return (s[:-1, :-1] + s[1:, 1:]) / 2


def render(frame, count, workers=4):
    """Render frame(0) .. frame(count - 1) in parallel."""
    with Pool(workers) as pool:
        return pool.map(frame, range(count), chunksize=4)


def write_stl(name, Z, cell, exaggeration=1.0, size=100.0, base=0.04):
    """Save a height grid as a closed block (binary STL, `size` mm wide) that GitHub shows as an interactive model."""
    h, w = Z.shape
    k = size / ((w - 1) * cell)
    X, Y = np.meshgrid(np.arange(w) * cell * k, -np.arange(h) * cell * k)
    top = np.stack([X, Y, (Z - Z.min()) * k * exaggeration + base * size], -1)
    flat = top * [1, 1, 0]

    def strips(a, b):  # quads between two polylines, as triangles
        return np.concatenate([np.stack([a[:-1], b[:-1], b[1:]], 1), np.stack([a[:-1], b[1:], a[1:]], 1)])

    tri = [strips(top[i], top[i + 1]) for i in range(h - 1)]
    tri += [strips(flat[0], top[0]), strips(top[-1], flat[-1]), strips(top[:, 0], flat[:, 0]), strips(flat[:, -1], top[:, -1])]
    rim = np.concatenate([flat[0, :-1], flat[:-1, -1], flat[-1, :0:-1], flat[:0:-1, 0]])
    middle = np.broadcast_to(flat[h // 2, w // 2], rim.shape)
    tri = np.concatenate(tri + [np.stack([rim, np.roll(rim, -1, 0), middle], 1)]).astype("<f4")
    n = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    n /= np.linalg.norm(n, axis=1, keepdims=True) + 1e-12
    rec = np.zeros(len(tri), dtype=[("n", "<f4", 3), ("v", "<f4", (3, 3)), ("a", "<u2")])
    rec["n"], rec["v"] = n, tri
    path = OUT / name
    path.write_bytes(b"\0" * 80 + np.uint32(len(tri)).tobytes() + rec.tobytes())
    print(f"{name}: {len(tri)} triangles, {path.stat().st_size / 1e6:.2f} MB")
