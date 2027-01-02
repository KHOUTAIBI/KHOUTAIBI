"""Geodesic distance on the Stanford bunny by the heat method (Crane, Weischedel and Wardetzky, 2013).

One short step of heat diffusion, normalized gradient, Poisson solve. The operators are those written for the
MVA practical on geometric deep learning: lumped vertex areas and cotangent weights.
Run with --check to compare the result with shortest paths on a refined graph.
data/bunny.npz: Stanford 3D Scanning Repository, Stanford Computer Graphics Laboratory.
"""
import sys

import numpy as np
import scipy.sparse as sparse
from scipy.sparse.linalg import splu

from scene import DATA, Camera, Canvas, caption, colorbar, ease, mix, paint, render, save, sequential

d = np.load(DATA / "bunny.npz")
V = d["vertices"] * float(d["scale"]) + d["origin"]  # metres, y up
T = d["faces"].astype(int)
SOURCE = 1


def operators(V, T):
    """Lumped vertex areas A, cotangent stiffness matrix W, unit face normals, face areas."""
    i, j, k = T.T
    n = np.cross(V[j] - V[i], V[k] - V[i])
    area = np.linalg.norm(n, axis=1) / 2
    cot = lambda a, b, c: ((V[b] - V[a]) * (V[c] - V[a])).sum(1) / (2 * area)
    ci, cj, ck = cot(i, j, k), cot(j, k, i), cot(k, i, j)
    N = len(V)
    W = sparse.csc_matrix((-0.5 * np.concatenate([ck, ck, ci, ci, cj, cj]),
                           (np.concatenate([i, j, j, k, k, i]), np.concatenate([j, i, k, j, i, k]))), (N, N))
    W = W - sparse.diags(np.asarray(W.sum(1)).ravel())
    A = np.bincount(T.ravel(), np.repeat(area / 3, 3), N)
    return sparse.diags(A).tocsc(), W.tocsc(), n / (2 * area[:, None]), area


A, W, normal, area = operators(V, T)
opposite = [np.cross(normal, V[T[:, b]] - V[T[:, a]]) for a, b in ((1, 2), (2, 0), (0, 1))]
edges = np.sort(np.concatenate([T[:, [0, 1]], T[:, [1, 2]], T[:, [2, 0]]]), 1)
h = np.linalg.norm(V[edges[:, 0]] - V[edges[:, 1]], axis=1).mean()


def diffuse(t):
    """Heat after one backward Euler step of length t, from a unit source."""
    return splu(A + t * W).solve(A @ (np.arange(len(V)) == SOURCE).astype(float))


def distance():
    u = diffuse(h ** 2)
    grad = sum(u[T[:, a], None] * opposite[a] for a in range(3)) / (2 * area[:, None])
    X = -grad / np.linalg.norm(grad, axis=1, keepdims=True)
    # weak form: W phi = integral of X . grad(hat function); one vertex is pinned because W is singular
    rhs = np.bincount(T.T.ravel(), np.concatenate([(opposite[a] * X).sum(1) / 2 for a in range(3)]), len(V))
    free = np.arange(len(V)) != SOURCE
    phi = np.zeros(len(V))
    phi[free] = splu(W[free][:, free].tocsc()).solve(rhs[free])
    return phi


def reference(m=5):
    """Shortest paths through m extra points on every edge; slightly longer than the true geodesics."""
    from scipy.sparse.csgraph import dijkstra
    uniq, inv = np.unique(edges, axis=0, return_inverse=True)
    inv = inv.reshape(3, -1).T
    s = np.arange(1, m + 1) / (m + 1)
    P = np.concatenate([V, (V[uniq[:, 0], None] * (1 - s)[:, None] + V[uniq[:, 1], None] * s[:, None]).reshape(-1, 3)])
    nodes = np.concatenate([T] + [len(V) + inv[:, [e]] * m + np.arange(m) for e in range(3)], 1)
    a, b = np.triu_indices(nodes.shape[1], 1)
    I, J = nodes[:, a].ravel(), nodes[:, b].ravel()
    G = sparse.csr_matrix((np.linalg.norm(P[I] - P[J], axis=1), (I, J)), (len(P), len(P)))
    G = G.multiply(sparse.csr_matrix((1.0 / np.bincount(np.unique(np.stack([I, J]), axis=1, return_inverse=True)[1].ravel()),
                                      np.unique(np.stack([I, J]), axis=1)), G.shape))
    return dijkstra(G, directed=False, indices=SOURCE)[:len(V)]


phi = distance()
far = phi.max()
center = (V.max(0) + V.min(0)) / 2
Q = ((V - center) / np.ptp(V, 0).max() * 2.35)[:, [0, 2, 1]] * [1, -1, 1]  # z up
CLAY = np.array([118, 130, 150.0])
heat_ramp = sequential([(118, 130, 150), (178, 92, 62), (232, 105, 52), (250, 196, 104), (255, 240, 205)])
dist_ramp = sequential([(255, 226, 160), (242, 178, 74), (43, 182, 196), (57, 135, 229), (72, 74, 158)])
F, FPS = 132, 15
STEPS = 30
times = np.geomspace(h ** 2, (0.28 * far) ** 2, STEPS)


def heat_colors(u):
    return heat_ramp(np.clip(u / u.max(), 0, 1) ** 0.45)


def init():
    global HEAT
    HEAT = np.stack([heat_colors(diffuse(t)) for t in times])


def frame(n):
    s = n / F
    grow, sweep = np.clip((s - 0.03) / 0.30, 0, 1), np.clip((s - 0.38) / 0.36, 0, 1)
    fade = ease(np.clip((s - 0.93) / 0.07, 0, 1))
    k = grow * (STEPS - 1)
    a = int(min(k, STEPS - 2))
    c = mix(HEAT[a], HEAT[a + 1], k - a)
    c = mix(CLAY, c, ease(np.clip(s / 0.03, 0, 1)))
    lines = 1 - 0.55 * np.exp(-((phi / far * 16 + 0.5) % 1 - 0.5) ** 2 / 0.006)
    target = dist_ramp(phi / far) * lines[:, None]
    front = sweep * 1.06 * far
    c = mix(c, target, np.clip((front - phi) / (0.02 * far), 0, 1))
    rim = np.exp(-((front - phi) / (0.014 * far)) ** 2) * (0 < sweep < 1)
    c = mix(c, np.array([255, 255, 255.0]), 0.75 * rim)
    c = mix(c, CLAY, np.full(len(V), fade))

    cv = Canvas()
    cam = Camera(yaw=YAW0 + 2 * np.pi * s, pitch=0.22, dist=7, zoom=1.3, center=(316, 180))
    xy, z, _ = cam(Q)
    P = Q @ cam.R.T
    p, q, r = P[T[:, 0]], P[T[:, 1]], P[T[:, 2]]
    nrm = np.cross(r - p, q - p)  # the camera frame is left-handed
    nrm /= np.linalg.norm(nrm, axis=1, keepdims=True) + 1e-12
    facing = (nrm * (p + [0, 0, cam.dist])).sum(1) < 0
    lamp = np.array([-0.45, 0.62, -0.64])
    shade = 0.42 + 0.68 * np.clip(nrm @ lamp, 0, 1)
    f = facing
    paint(cv, xy[T[f]], c[T[f]].mean(1) * shade[f, None], z[T[f]].mean(1))
    w = ease(np.clip((s - 0.36) / 0.04, 0, 1)) * (1 - fade)
    caption(cv, ("heat", "geodesic distance"), (1 - w, w))
    if w > 0:
        colorbar(cv, dist_ramp, "0", f"{far * 100:.0f} cm", 478, 24, alpha=w)
    return cv.finish()


YAW0 = np.arctan2(Q[SOURCE, 0], -Q[SOURCE, 1]) - 0.9  # the source faces the camera while heat spreads

if __name__ == "__main__":
    print(f"{len(V)} vertices, mean edge {h * 1000:.2f} mm, farthest point {far * 100:.1f} cm")
    if "--check" in sys.argv:
        ref = reference()
        e = np.abs(phi - ref)[ref > 5 * h] / ref[ref > 5 * h]
        print(f"against refined shortest paths: mean error {e.mean():.2%}, 95th percentile {np.quantile(e, .95):.2%}, "
              f"correlation {np.corrcoef(phi, ref)[0, 1]:.5f}")
    else:
        init()
        save(render(frame, F), "bunny-geodesics.webp", FPS, 62, start=int(0.80 * F))
