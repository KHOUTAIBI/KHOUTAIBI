"""Weather stations in Brittany, linked by a graph learned from one month of temperatures.

data/weather.json is the output of the project notebook (github.com/KHOUTAIBI/timeseries-graph-learning):
51 stations and the 28 links kept after thresholding. Distances were never given to the model.
"""
import json

import numpy as np

from scene import AMBER, DATA, FG, LINE, MUTED, ORANGE, SS, TILE, Camera, Canvas, ease, mix, rgb, save

g = json.loads((DATA / "weather.json").read_text())
land = json.loads((DATA / "coast.json").read_text())
lon0, lat0, k = -3.45, 48.03, 1.5


def flat(lon, lat, z=0.0):
    lon, lat = np.asarray(lon, float), np.asarray(lat, float)
    return np.stack([(lon - lon0) * np.cos(np.radians(48)) * k, (lat - lat0) * k, np.zeros_like(lon) + z], -1)


P = flat(g["lon"], g["lat"])
edges = sorted(g["edges"], key=lambda e: P[e[0]][0] + P[e[1]][0])
wmax, F, M = max(e[2] for e in edges), 120, 40
arcs = []
for u, v, w in edges:
    t = np.linspace(0, 1, M)[:, None]
    A = P[u] * (1 - t) + P[v] * t
    A[:, 2] += (0.08 + 0.38 * np.linalg.norm(P[u] - P[v])) * 4 * (t * (1 - t))[:, 0]
    arcs.append((A, w / wmax))
rings = [flat(*np.array(r).T) for r in land]
frames = []
for n in range(F):
    u = n / F
    cam = Camera(yaw=0.26 * np.sin(2 * np.pi * u), pitch=0.86, dist=8, zoom=1.02, center=(320, 186))
    cv = Canvas()
    for dz, fill in ((-0.10, (22, 31, 46)), (-0.05, (26, 37, 54)), (0, (36, 50, 72))):
        for r in rings:
            xy, _, _ = cam(r + [0, 0, dz])
            cv.d.polygon([tuple(q) for q in xy], fill=fill)
            if dz == 0:
                cv.d.line([tuple(q) for q in xy] + [tuple(xy[0])], fill=(78, 98, 130), width=2)
    for i, (A, w) in enumerate(arcs):
        start = 0.42 * i / len(arcs)
        grow = ease((u - start) / 0.10)
        gone = ease((u - 0.93) / 0.07)
        m = int(round(grow * (M - 1)))
        if m < 1 or gone > 0.98:
            continue
        xy, _, _ = cam(A[: m + 1])
        sh, _, _ = cam(A[: m + 1] * [1, 1, 0])
        cv.d.line([tuple(q) for q in sh], fill=(8, 12, 20, int(110 * (1 - gone))), width=4)
        cv.d.line([tuple(q) for q in xy], fill=(*rgb(mix(AMBER, ORANGE, 1 - w)), int(255 * (1 - gone))), width=int(round(3 + 4 * w)), joint="curve")
        head = (u - start - 0.10) * 2.2 - 0.15 * i
        if 0 < head and gone == 0:
            q = xy[int((head % 1) * (M - 1))]
            cv.d.ellipse((q[0] - 6, q[1] - 6, q[0] + 6, q[1] + 6), fill=(255, 244, 220, 235))
    xy, z, s = cam(P)
    for q, r in zip(xy[np.argsort(-z)], s[np.argsort(-z)] * 0.024):
        cv.d.ellipse((q[0] - r - 2, q[1] - r - 2, q[0] + r + 2, q[1] + r + 2), fill=(20, 28, 42))
        cv.d.ellipse((q[0] - r, q[1] - r, q[0] + r, q[1] + r), fill=FG)
    cv.legend([(FG, "weather station"), (AMBER, "learned link")], size=22, x=154, y=365, gap=36)
    frames.append(cv.finish())
save(frames, "weather-graph.webp", 16, 72, start=70)
