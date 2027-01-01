"""Segmentation of an RNA molecular surface with PointNet: ground truth and prediction.

data/rna.npz holds one test surface (4LT8, chain RB) with the true nucleotide index of every vertex and the
index predicted by the trained network, out of 260 classes. Dataset: Poulenard et al., 3DV 2019.
"""
import numpy as np

from scene import DATA, FG, MUTED, Camera, Canvas, cyclic, paint, render, save

d = np.load(DATA / "rna.npz")
V, T = d["vertices"].astype(float), d["faces"].astype(int)
V = V[:, [1, 2, 0]]  # long axis up
print(f"{len(V)} vertices, {len(T)} triangles, accuracy on this surface {(d['label'] == d['pred']).mean():.3f}")
last = d["label"].max()


def colors(label):
    tri = label[T].astype(int)
    vote = np.where(tri[:, 1] == tri[:, 2], tri[:, 1], tri[:, 0])
    c = cyclic(np.clip(vote / last, 0, 1) * 0.82)
    c[vote == 0] = (120, 130, 146)
    return c


truth, guess = colors(d["label"]), colors(d["pred"])
F = 96


def frame(n):
    yaw = 2 * np.pi * n / F
    cv = Canvas()
    for color, x in ((truth, 168), (guess, 472)):
        cam = Camera(yaw=yaw, pitch=0.12, dist=7, zoom=1.56, center=(x, 176))
        xy, z, _ = cam(V)
        P = V @ cam.R.T
        a, b, c = P[T[:, 0]], P[T[:, 1]], P[T[:, 2]]
        nrm = np.cross(b - a, c - a)
        nrm /= np.linalg.norm(nrm, axis=1, keepdims=True) + 1e-9
        front = (nrm * (a + [0, 0, cam.dist])).sum(1) < 0
        if front.mean() < 0.05:
            front, nrm = ~front, -nrm
        lamp = np.array([-0.45, 0.60, -0.66])
        shade = 0.40 + 0.70 * np.clip(nrm[front] @ lamp, 0, 1) - 0.16 * np.clip(z[T[front, 0]] - cam.dist, -1, 1)
        paint(cv, xy[T[front]], color[front] * shade[:, None], z[T[front]].mean(1))
    cv.text((168, 374), "ground truth", 21, FG, "Semibold", "mm")
    cv.text((472, 374), "PointNet", 21, FG, "Semibold", "mm")
    return cv.finish()


if __name__ == "__main__":
    save(render(frame, F), "rna-segmentation.webp", 15, 58)
