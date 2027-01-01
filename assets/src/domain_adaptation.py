"""Subspace alignment (Fernando et al., ICCV 2013) from MNIST, with labels, to USPS, without labels.

Each point is a real image projected on the 50 first principal components of its own dataset. Alignment projects the
MNIST images on the USPS subspace as well. All states share one linear 3D projection (PCA fitted on both datasets
together); discs mark the mean of each digit and lines join the same digit in the two datasets.
data/domain_adaptation.npz holds the 1,000 + 1,000 training images in 3D, from a re-run of the notebook
DomainAdaptation (github.com/KHOUTAIBI/Representation-Learning-Computer-Vision), and the accuracy on the 2,007 USPS
test images stored in that notebook: logistic regression on source PCA (20 components) and after alignment (50),
the best of five sizes for each. Datasets: MNIST (LeCun, Cortes and Burges) and USPS (Hull, 1994).
"""
import numpy as np
from PIL import Image

from scene import BLUE, DATA, FG, MUTED, ORANGE, SS, TILE, Camera, Canvas, caption, ease, mix, render, rgb, save

d = np.load(DATA / "domain_adaptation.npz")
before, after, target = (d[k].astype(float) for k in ("before", "after", "target"))
shift = np.concatenate([before, target]).mean(0)
before, after, target = ((p - shift) * 0.48 for p in (before, after, target))
SHOWN = 260  # points drawn per dataset; the means use all 1,000
ys, yt, images = d["digit_source"], d["digit_target"], d["images"].astype(float)
center = lambda p, y: np.stack([p[y == c].mean(0) for c in range(10)])
goal = center(target, yt)
gap = [np.linalg.norm(center(p, ys) - goal, axis=1).mean() for p in (before, after)]
print(f"accuracy {d['accuracy']}, distance between same-digit means {gap[1] / gap[0] - 1:+.0%} in this projection")
HOLD, MOVE, KEEP, BACK = 24, 28, 36, 21
clock = [0.0] * HOLD + [ease(i / MOVE) for i in range(1, MOVE)] + [1.0] * KEEP + [1 - ease(i / BACK) for i in range(1, BACK)]


def frame(n):
    t = clock[n]
    source = before * (1 - t) + after * t
    cam = Camera(yaw=0.30 + 0.16 * np.sin(2 * np.pi * n / len(clock)), pitch=0.40, dist=9, zoom=0.9, center=(405, 166))
    cv = Canvas()
    xy, z, size = cam(np.concatenate([source[:SHOWN], target[:SHOWN]]))
    ink = np.repeat(np.array([BLUE, ORANGE], float), [SHOWN, SHOWN], 0)
    o = np.argsort(-z)
    o = o[(xy[o, 0] > 180 * SS) & (xy[o, 1] < 322 * SS)]
    cv.dots(xy[o], 5.5 * size[o] / size.mean(), mix(np.array(TILE, float)[None], ink[o], np.full(len(o), 0.42)))
    a, za, _ = cam(center(source, ys))
    b, zb, _ = cam(goal)
    start, _, _ = cam(center(before, ys))
    for p, q, s in zip(a, b, start):
        cv.d.line((*s, *p), fill=(*BLUE, 150), width=6)  # the way the mean has moved
        cv.d.line((*p, *q), fill=rgb(FG), width=4)
    for i in np.argsort(-np.concatenate([za, zb])):
        (x, y), c = (a[i], BLUE) if i < 10 else (b[i - 10], ORANGE)
        cv.d.ellipse((x - 23, y - 23, x + 23, y + 23), fill=rgb(np.array(c) * 0.86), outline=TILE, width=3)
        cv.text((x / SS, y / SS), str(i % 10), 18, FG, "Bold", "mm")
    for image, name, c, y in ((images[0] * (1 - t) + images[1] * t, "MNIST", BLUE, 24), (images[2], "USPS", ORANGE, 172)):
        cv.text((28, y), name, 21, c, "Bold")
        tile = Image.fromarray(image.astype(np.uint8)).resize((32 * 7, 32 * 7), Image.NEAREST)
        cv.img.paste(tile.convert("RGB"), (28 * SS, (y + 28) * SS))
    cv.text((320, 340), "accuracy on USPS, trained on MNIST labels", 20, MUTED, anchor="mm")
    caption(cv, [f"{m} {v:.1f}%" for m, v in zip(("no alignment", "subspace alignment"), d["accuracy"])], [1 - t, t], y=371)
    return cv.finish()


if __name__ == "__main__":
    save(render(frame, len(clock)), "domain-adaptation.webp", 16, 55, start=HOLD + MOVE + 4)
