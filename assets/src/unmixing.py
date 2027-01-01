"""Hyperspectral unmixing: one aerial scene pulled apart into the materials it is made of.

data/unmixing.npz holds the GS-PnP abundance maps for the Jasper Ridge scene, read back from the
figures in github.com/KHOUTAIBI/Hyperspectral-Unmixing-PnP.
"""
import cv2
import numpy as np
from PIL import Image

from scene import AMBER, BLUE, DATA, FG, H, SS, W, Camera, Canvas, ease, mix, rgb, save

d = np.load(DATA / "unmixing.npz")
maps = d["maps"] / 255.0
scene = np.clip(d["rgb"].astype(float) * 1.55 + 8, 0, 255)
LAYERS = [("Soil", 2, AMBER), ("Roads", 3, (226, 232, 242)), ("Water", 1, BLUE), ("Trees", 0, (74, 190, 112))]
K = 5


def texture(color, alpha):
    t = np.dstack([np.broadcast_to(np.asarray(color, float), alpha.shape + (3,)), alpha * 255]) if np.ndim(color) == 1 else np.dstack([color, alpha * 255])
    return cv2.resize(t.astype(np.float32), None, fx=K, fy=K, interpolation=cv2.INTER_CUBIC).clip(0, 255)


base = texture(scene, np.ones((100, 100)))
tex = [texture(c, 0.07 + 0.9 * maps[i] ** 0.9) for _, i, c in LAYERS]
src = np.array([[0, 0], [100 * K, 0], [100 * K, 100 * K], [0, 100 * K]], np.float32)
e, F = 1.25, 96
frames = []
for n in range(F):
    u = n / F
    s = ease(u / 0.26) if u < 0.5 else 1 - ease((u - 0.74) / 0.26)
    cam = Camera(yaw=0.62 + 0.30 * np.sin(2 * np.pi * u), pitch=0.50, dist=8, zoom=0.79 + 0.33 * (1 - s), center=(320 - 42 * s, 197))
    img = np.full((H * SS, W * SS, 3), Canvas().bg, np.float32)
    marks = []

    def put(t, z, opacity, outline):
        P = np.array([[-e, e, z], [e, e, z], [e, -e, z], [-e, -e, z]])
        xy, _, _ = cam(P)
        M = cv2.getPerspectiveTransform(src, xy.astype(np.float32))
        w = cv2.warpPerspective(t, M, (W * SS, H * SS), flags=cv2.INTER_AREA)
        a = w[..., 3:] / 255 * opacity
        img[:] = img * (1 - a) + w[..., :3] * a
        cv2.polylines(img, [np.round(xy * 16).astype(np.int32)], True, outline, 2, cv2.LINE_AA, 4)
        return xy[np.argmax(xy[:, 0])]

    low = -1.5 * s
    put(base, low, 1.0, (70, 84, 108))
    for j, (name, _, color) in enumerate(LAYERS):
        right = put(tex[j], low + 0.74 * (j + 1) * s, min(1, 1.6 * s), tuple(float(v) for v in mix((12, 17, 27), (92, 108, 134), s)))
        marks.append((name, right, color))
    cv = Canvas()
    cv.img.paste(Image.fromarray(img.clip(0, 255).astype(np.uint8)))
    for name, (x, y), color in marks:
        a = ease(2 * s - 1)
        if a > 0.02:
            cv.d.ellipse((x + 22, y - 9, x + 40, y + 9), fill=(*rgb(color), int(255 * a)))
            cv.text((x / SS + 28, y / SS), name, 24, mix((12, 17, 27), FG, a), "Semibold", "lm")
    frames.append(cv.finish())
save(frames, "unmixing.webp", 16, 74, start=36)
