"""Radar interferometry over the Grand Canyon: from wrapped phase to terrain height.

data/canyon.npz holds the multi-looked phase difference of two TerraSAR-X images and the height map obtained
by registering the pair, removing the orbital fringes and unwrapping the phase. One fringe is 136 m. The
river loses coherence between the two dates, so both banks are unwrapped separately and joined at the water
level: they differ by 0.96 fringe, and theory says by a whole number. Images: TerraSAR-X (c) DLR / Airbus.
"""
import numpy as np

from scene import DATA, Camera, Canvas, caption, colorbar, cyclic, ease, hillshade, mix, relief, render, save, sequential, write_stl

d = np.load(DATA / "canyon.npz")
Z = d["height"].astype(float)
river = np.unpackbits(d["river"], axis=-1)[:, : Z.shape[1]].astype(bool)
h, w = Z.shape
unit = 3.0 / (w * 8 * 2.16)  # metres to scene units: 8 looks of 2.16 m in range
EXAGGERATION = 1.6
x = (np.arange(w) - w / 2) * 3.0 / w
y = -(np.arange(h) - h / 2) * 3.0 / w
X, Y = np.meshgrid(x, y)
ramp = sequential([(84, 44, 34), (160, 82, 50), (214, 132, 76), (238, 196, 142), (250, 236, 212)])
cell = lambda A: (A[:-1, :-1] + A[1:, 1:]) / 2
fringes = cyclic(d["phase"][:-1, :-1] / 255.0)
ground = ramp(np.clip(cell(Z) / 560, 0, 1))
ground[river[:-1, :-1]] = (44, 104, 176)
F = 120


def frame(n):
    u = n / F
    up = ease((u - 0.10) / 0.24) - ease((u - 0.88) / 0.12)
    color = ease((u - 0.46) / 0.12) - ease((u - 0.86) / 0.10)
    cam = Camera(yaw=-0.50 * up + 0.40 * up * np.sin(2 * np.pi * (u - 0.18)), pitch=1.50 - 0.88 * up, dist=7, zoom=0.98 + 0.02 * up, center=(320, 176 - 8 * up))
    cv = Canvas()
    z = np.maximum(Z, -5) * unit * EXAGGERATION * up
    shade = hillshade(z, 3.0 / w, ambient=0.35)[..., None]
    relief(cv, cam, np.stack([X, Y, z], -1), mix(fringes, ground, np.full(fringes.shape[:2], color)) * shade, base=-0.12 * up if up > 0.02 else None)
    cv.d.rectangle((0, 700, 1280, 800), fill=cv.bg)
    caption(cv, ["interferometric phase", "terrain height"], [1 - up, up])
    if color < 0.97:
        colorbar(cv, cyclic, "-π", "π", 510, 22, alpha=1 - color)
    if color > 0.03:
        colorbar(cv, ramp, "0", "560 m", 478, 22, alpha=color)
    return cv.finish()


if __name__ == "__main__":
    save(render(frame, F), "insar-canyon.webp", 16, 60, start=74)
    write_stl("insar-canyon.stl", np.maximum(Z, -5)[::2, ::2], 2 * 8 * 2.16, EXAGGERATION)
