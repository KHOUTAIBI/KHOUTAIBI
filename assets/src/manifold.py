"""Spherical VAE: noisy input -> latent sphere -> reconstruction, all three taken from a trained model.

data/vae_sphere.npz holds the outputs of SphericalVAE (github.com/KHOUTAIBI/MedicalImageAnalysis)
trained on its own S2 dataset: points on a distorted sphere with added noise. The mesh joins points that
are neighbours in the learned latent space, so the surface only closes up cleanly if the model got it right.
"""
import numpy as np
from scipy.spatial import ConvexHull

from scene import DATA, Camera, Canvas, caption, cyclic, ease, rgb, save

d = np.load(DATA / "vae_sphere.npz")
cloud = {k: d[k].astype(float) for k in ("x", "z", "rec")}
cloud["z"] *= 1.62
tri = ConvexHull(d["z"].astype(float)).simplices
phase = np.exp(1j * d["y"][:, 1].astype(float))[tri].mean(1)
tri_color = cyclic(np.angle(phase) / (2 * np.pi))
print(f"{len(d['z'])} points, {len(tri)} triangles")
stages, names = ["x", "z", "rec"], ["noisy input", "latent sphere", "reconstruction"]
HOLD, MOVE = 20, 16
clock = [(s, ease(max(0, i - HOLD + 1) / MOVE)) for s in range(3) for i in range(HOLD + MOVE)]
light = np.array([-0.45, -0.55, 0.75]) / np.linalg.norm([-0.45, -0.55, 0.75])
frames = []
for n, (s, t) in enumerate(clock):
    P = cloud[stages[s]] * (1 - t) + cloud[stages[(s + 1) % 3]] * t
    yaw = 2 * np.pi * n / len(clock)
    zoom = (0.62, 0.82, 0.82)[s] * (1 - t) + (0.62, 0.82, 0.82)[(s + 1) % 3] * t
    cam = Camera(yaw=yaw, pitch=0.42, dist=8, zoom=zoom, center=(320, 176))
    cv = Canvas()
    q = P[tri]
    nrm = np.cross(q[:, 1] - q[:, 0], q[:, 2] - q[:, 0])
    nrm /= np.linalg.norm(nrm, axis=-1, keepdims=True) + 1e-9
    cy, sy = np.cos(yaw), np.sin(yaw)
    lamp = np.array([cy * light[0] - sy * light[1], sy * light[0] + cy * light[1], light[2]])
    out = np.sign((nrm * q.mean(1)).sum(-1, keepdims=True))
    shade = 0.42 + 0.66 * np.clip((nrm * out) @ lamp, 0, 1)
    xy, z, _ = cam(q)
    for i in np.argsort(-z.mean(1)):
        c = tri_color[i] * shade[i]
        cv.d.polygon([tuple(p) for p in xy[i]], fill=rgb(c), outline=rgb(c * 0.8))
    caption(cv, names, [(1 - t) * (j == s) + t * (j == (s + 1) % 3) for j in range(3)])
    frames.append(cv.finish())
save(frames, "manifold-vae.webp", 18, 72, start=40)
