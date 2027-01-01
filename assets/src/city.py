"""Stereo reconstruction: two satellite images of the same district, and the surface they imply.

data/city.npz holds one rectified image and the height map computed from the pair with semi-global
matching (census cost, sub-pixel refinement, left-right check). Heights are in metres, obtained from the
camera models of both images. Images: WorldView-3, IARPA Multi-View Stereo 3D Mapping Challenge,
courtesy of DigitalGlobe.
"""
import numpy as np

from scene import DATA, Camera, Canvas, caption, colorbar, ease, hillshade, mix, relief, render, save, sequential, write_stl

d = np.load(DATA / "city.npz")
rows, cols = slice(14, 340), slice(74, 396)
Z = np.clip(d["height"][rows, cols] / 10.0, 0, 26)
photo = d["image"][rows, cols].astype(float)
h, w = Z.shape
unit = 3.0 / (w * float(d["cell"]))  # metres to scene units
EXAGGERATION = 2.0
x = (np.arange(w) - w / 2) * 3.0 / w
y = -(np.arange(h) - h / 2) * 3.0 / w
X, Y = np.meshgrid(x, y)
ramp = sequential([(30, 46, 76), (40, 92, 160), (57, 135, 229), (132, 184, 244), (232, 242, 255)])
cell = lambda A: (A[:-1, :-1] + A[1:, 1:]) / 2
gray = np.clip(cell(photo), 0, 255)[..., None] * np.array([0.90, 0.95, 1.0])
tint = ramp(np.clip(cell(Z) / 25, 0, 1)) * (0.45 + 0.75 * cell(photo)[..., None] / 255)
F = 120


def frame(n):
    u = n / F
    up = ease((u - 0.10) / 0.22) - ease((u - 0.88) / 0.12)
    color = ease((u - 0.46) / 0.12) - ease((u - 0.86) / 0.10)
    cam = Camera(yaw=0.62 * up + 0.42 * up * np.sin(2 * np.pi * (u - 0.18)), pitch=1.50 - 0.84 * up, dist=7, zoom=0.98, center=(320, 176 - 12 * up))
    cv = Canvas()
    z = Z * unit * EXAGGERATION * up
    shade = hillshade(z, 3.0 / w, ambient=0.55)[..., None]
    relief(cv, cam, np.stack([X, Y, z], -1), mix(gray, tint, np.full(gray.shape[:2], color)) * shade, base=-0.10 * up if up > 0.02 else None)
    cv.d.rectangle((0, 700, 1280, 800), fill=cv.bg)
    caption(cv, ["satellite image", "surface from stereo"], [1 - up, up])
    if color > 0.03:
        colorbar(cv, ramp, "0", "25 m", 486, 22, alpha=color)
    return cv.finish()


if __name__ == "__main__":
    save(render(frame, F), "stereo-city.webp", 16, 60, start=74)
    write_stl("stereo-city.stl", Z[::2, ::2], 2 * float(d["cell"]), EXAGGERATION)
