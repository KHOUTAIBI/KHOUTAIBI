"""Diffeomorphic shape matching by geodesic shooting.

24 landmarks carry one shape onto another along a geodesic of the landmark space, and the same flow moves
the whole plane. data/fish.npz holds the landmarks, the outlines and the optimised initial momentum; the
Hamiltonian system is integrated here. Height and colour both show log |det D(phi)|, the local change of area.
"""
import numpy as np
from matplotlib.path import Path as Polygon

from scene import AMBER, BLUE, DATA, FG, ORANGE, SS, Camera, Canvas, caption, colorbar, ease, hillshade, mix, relief, render, rgb, save, sequential

d = {k: v.astype(float) for k, v in np.load(DATA / "fish.npz").items()}
SIGMA, STEPS = 0.25, 50


def kernel(a, b):
    diff = a[:, None] - b[None]
    return np.exp(-(diff**2).sum(-1) / SIGMA**2), diff


# grid and outline, carried by the flow
nx, ny = 281, 201
gx, gy = np.meshgrid(np.linspace(-1.28, 1.52, nx), np.linspace(1.0, -1.0, ny))
grid = np.stack([gx.ravel(), gy.ravel()], -1)
inside = Polygon(d["outline"]).contains_points(grid).reshape(ny, nx)
q, p, line = d["landmarks"], d["momentum"], d["outline"]
G, Q, L = [grid], [q], [line]
dt = 1 / (STEPS - 1)
for _ in range(STEPS - 1):
    K, diff = kernel(q, q)
    grid = grid + dt * kernel(grid, q)[0] @ p
    line = line + dt * kernel(line, q)[0] @ p
    force = ((p @ p.T) * K)[..., None] * diff * 2 / SIGMA**2
    q, p = q + dt * K @ p, p + dt * force.sum(1)
    G.append(grid), Q.append(q), L.append(line)
G = np.stack(G).reshape(STEPS, ny, nx, 2)
print(f"landmark loss {((Q[-1] - d['target'])**2).sum():.4f}")

step = np.array([2.80 / (nx - 1), -2.0 / (ny - 1)])
ux, uy = np.gradient(G, axis=2) / step[0], np.gradient(G, axis=1) / step[1]
logdet = np.log(np.maximum(ux[..., 0] * uy[..., 1] - ux[..., 1] * uy[..., 0], 0.05))
print(f"log-Jacobian range {logdet.min():.2f} to {logdet.max():.2f}")
ramp = sequential([(38, 100, 190), BLUE, (206, 214, 226), ORANGE, (176, 62, 30)])
LIM = 1.2
j, i = np.mgrid[: ny - 1, : nx - 1]
wire = (i % 10 == 0) | (j % 10 == 0)
body = inside[:-1, :-1]
F = 104


def frame(n):
    u = n / F
    t = ease((u - 0.08) / 0.42) - ease((u - 0.78) / 0.22)
    k = t * (STEPS - 1)
    a, f = int(k), k - int(k)
    b = min(a + 1, STEPS - 1)
    lerp = lambda A: A[a] * (1 - f) + A[b] * f
    g, jac, marks = lerp(G), lerp(logdet), lerp(Q)
    z = 0.10 * np.clip(jac, -1.6, 1.6)
    cam = Camera(yaw=-0.10 + 0.12 * np.sin(2 * np.pi * u), pitch=1.02, dist=7, zoom=1.36, center=(322, 184))
    cv = Canvas()
    cj = (jac[:-1, :-1] + jac[1:, 1:]) / 2
    fill = np.where(body[..., None], ramp(np.clip(0.5 + cj / (2 * LIM), 0, 1)), np.array([22.0, 31, 46]))
    fill = np.where(wire[..., None], np.where(body[..., None], fill * 0.80, np.array([62.0, 78, 104])), fill)
    shade = hillshade(z, 2.8 / (nx - 1), ambient=0.6)[..., None]
    relief(cv, cam, np.concatenate([g - [0.12, 0], z[..., None]], -1), fill * np.clip(shade, 0.5, 1.25))
    near = np.abs(g.reshape(-1, 2)[None] - marks[:, None]).sum(-1).argmin(1)
    xy, _, _ = cam(np.concatenate([marks - [0.12, 0], z.ravel()[near][:, None] + 0.012], -1))
    for x, y in xy:
        cv.d.ellipse((x - 7, y - 7, x + 7, y + 7), fill=rgb(FG), outline=(12, 17, 27), width=3)
    goal = np.concatenate([d["target_outline"] - [0.12, 0], np.full((len(d["target_outline"]), 1), 0.02)], -1)
    ring, _, _ = cam(np.concatenate([goal, goal[:1]]))
    cv.d.line([tuple(v) for v in ring], fill=(*rgb(AMBER), int(210 * ease(3 * t - 1.6))), width=4, joint="curve")
    cv.d.rectangle((0, 700, 1280, 800), fill=cv.bg)
    caption(cv, ["template", "target"], [1 - t, t])
    colorbar(cv, ramp, "shrink", "stretch", 462, 22)
    return cv.finish()


if __name__ == "__main__":
    save(render(frame, F), "shape-geodesic.webp", 16, 62, start=62)
