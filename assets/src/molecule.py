"""Caffeine from its PubChem 3D structure (CID 2519), drawn as a ball-and-stick model.

Atoms are spheres and bonds are cylinders, both intersected exactly with the camera rays.
"""
import json

import numpy as np
from PIL import Image

from scene import BLUE, DATA, H, ORANGE, SS, TILE, W, Camera, Canvas, save

COLOR = {"C": (128, 138, 156), "N": BLUE, "O": ORANGE, "H": (226, 231, 239)}
RADIUS = {"C": 0.40, "N": 0.40, "O": 0.40, "H": 0.26}  # in angstroms
SINGLE, DOUBLE, SPREAD = 0.115, 0.075, 0.15            # bond radii, and half the gap in a double bond
unit = lambda v: v / np.linalg.norm(v, axis=-1, keepdims=True)
LIGHT = unit(np.array([-0.45, 0.70, -0.60]))           # right, up, away from the viewer

mol = json.loads((DATA / "caffeine.json").read_text())
X = np.array(mol["xyz"]) - np.mean(mol["xyz"], 0)
X = X @ np.linalg.svd(X, full_matrices=False)[2].T     # the rings lie in the plane z = 0
tilt = np.radians(12)
X = X @ np.array([[1, 0, 0], [0, np.cos(tilt), np.sin(tilt)], [0, -np.sin(tilt), np.cos(tilt)]])
PLANE = np.array([0, -np.sin(tilt), np.cos(tilt)])
radius = np.array([RADIUS[e] for e in mol["el"]])
color = np.array([COLOR[e] for e in mol["el"]], float)


def nearest(a, b, c):
    """First root of a t^2 - 2 b t + c = 0, infinite where the ray misses."""
    d = b * b - a * c
    return np.where(d > 0, (b - np.sqrt(np.maximum(d, 0))) / a, np.inf)


def trace(cam):
    """Cast a ray through every pixel; return the atom centres and the nearest surface along each ray."""
    y, x = np.mgrid[0:H * SS, 0:W * SS] + 0.5
    rays = np.dstack([(x - cam.c[0]) / cam.f, (cam.c[1] - y) / cam.f, np.ones_like(x)])
    depth, normal, paint = np.full(x.shape, np.inf), np.zeros(rays.shape), np.zeros(rays.shape)
    P, up = X @ cam.R.T + [0, 0, cam.dist], cam.R @ PLANE

    def window(points, r):  # the block of pixels that a shape can cover
        q = np.array([[p[0] + s * r, p[1] + t * r, p[2] - r] for p in points for s in (-1, 1) for t in (-1, 1)])
        u, v = cam.c[0] + q[:, 0] / q[:, 2] * cam.f, cam.c[1] - q[:, 1] / q[:, 2] * cam.f
        return np.s_[max(0, int(v.min())):int(v.max()) + 2, max(0, int(u.min())):int(u.max()) + 2]

    def draw(s, t, n, c):   # keep whatever is in front
        hit = t < depth[s]
        depth[s][hit], normal[s][hit], paint[s][hit] = t[hit], n[hit], np.broadcast_to(c, n.shape)[hit]

    for p, r, c in zip(P, radius, color):
        s = window([p], r)
        d = rays[s]
        t = nearest((d * d).sum(-1), d @ p, p @ p - r * r)
        draw(s, t, (np.where(np.isfinite(t), t, 0)[..., None] * d - p) / r, c)
    for i, j, order in mol["bonds"]:
        axis, length = unit(P[j] - P[i]), np.linalg.norm(P[j] - P[i])
        side = unit(np.cross(axis, up)) * SPREAD  # double bonds lie side by side in the plane of the rings
        for shift, r in ((side, DOUBLE), (-side, DOUBLE)) if order == 2 else ((0 * side, SINGLE),):
            a = P[i] + shift
            s = window([a, a + axis * length], r)
            d = rays[s]
            across, base = d - (d @ axis)[..., None] * axis, a - (a @ axis) * axis
            t = nearest((across * across).sum(-1), across @ base, base @ base - r * r)
            q = np.where(np.isfinite(t), t, 0)[..., None] * d - a
            h = q @ axis
            t[(h < 0) | (h > length)] = np.inf
            middle = (radius[i] + length - radius[j]) / 2
            draw(s, t, (q - h[..., None] * axis) / r, np.where((h < middle)[..., None], color[i], color[j]))
    seen = np.isfinite(depth)
    return P, seen, rays[seen] * depth[seen][:, None], normal[seen], paint[seen]


def render(cam):
    """Shade the visible surface: one soft light, darker creases between atoms, a slight fade with distance."""
    P, seen, q, n, paint = trace(cam)
    ambient = 0.36 + 0.10 * n[:, 1]
    for p, r in zip(P, radius):
        to = p - q
        dist2 = (to * to).sum(-1)
        facing = np.clip((n * to).sum(-1) / np.sqrt(dist2), 0, 1)
        ambient *= 1 - 0.75 * np.where(dist2 > 1.02 * r * r, facing * np.minimum(r * r / dist2, 1), 0)
    diffuse = np.clip(n @ LIGHT, 0, 1)
    shine = (diffuse > 0) * np.clip((n * unit(LIGHT - unit(q))).sum(-1), 0, 1) ** 60
    lit = paint * (ambient + 0.72 * diffuse)[:, None] + 90 * shine[:, None]
    fade = np.clip((q[:, 2] - cam.dist) / 16 + 0.05, 0, 0.3)[:, None]
    out = np.full((H * SS, W * SS, 3), TILE, float)
    out[seen] = lit * (1 - fade) + np.array(TILE) * fade
    return Image.fromarray(np.uint8(np.round(out.clip(0, 255))))


if __name__ == "__main__":
    F, frames = 120, []
    legend = [(COLOR[e], name) for e, name in zip("CNOH", ("carbon", "nitrogen", "oxygen", "hydrogen"))]
    for k in range(F):
        cv = Canvas()
        cv.img.paste(render(Camera(yaw=2 * np.pi * k / F, pitch=0.72, dist=24, zoom=0.475, center=(W / 2, 176))))
        cv.legend(legend, y=369, size=17)
        frames.append(cv.finish())
    save(frames, "molecule.webp", 20, 78)
