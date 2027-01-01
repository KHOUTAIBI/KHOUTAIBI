"""Classification by the nearest class prototype in a learned embedding of handwritten digits.

A small network maps 8x8 digits to 32 dimensions. The prototype of a class is the mean embedding of its training
images, and a test digit gets the class of the nearest prototype, here 435 times out of 450. data/prototypes.npz
holds the test embeddings on the first three principal components of the training embeddings, the prototypes, and
two queries with their nearest training images in the predicted class. All distances are taken in 32 dimensions.
Dataset: Optical Recognition of Handwritten Digits (Alpaydin and Kaynak, UCI, 1998, CC BY 4.0), via scikit-learn.
"""
import numpy as np
from PIL import Image

from scene import DATA, FG, LINE, MUTED, SS, Camera, Canvas, cyclic, ease, mix, render, rgb, save

d = np.load(DATA / "prototypes.npz")
scale = 1.75 / np.abs(d["test"]).max()
test, proto, near = (d[k].astype(float) * scale for k in ("test", "proto", "near"))
label, pred, query = d["label"].astype(int), d["pred"].astype(int), d["query"]
print(f"{len(test)} test digits, accuracy {(label == pred).mean():.4f}, variance kept {d['kept']:.3f}")
color = cyclic(np.arange(10) / 10 * 0.96)
F = 120
PART = F // len(query)
FADE = 8


def digit(cv, img, x, y, side, frame_color, alpha):
    """Pixel image of a digit with a frame, faded towards the background."""
    im = mix(np.array(cv.bg, float), np.array(FG, float), (img / 16.0).clip(0, 1))
    im = mix(np.array(cv.bg, float), im, np.full(img.shape, alpha))
    im = Image.fromarray(im.astype(np.uint8)).resize((side * SS, side * SS), Image.NEAREST)
    cv.img.paste(im, (int(x * SS), int(y * SS)))
    cv.d.rectangle((x * SS - 2, y * SS - 2, (x + side) * SS + 1, (y + side) * SS + 1), outline=rgb(mix(cv.bg, frame_color, alpha)), width=4)


def frame(n):
    i, t = n // PART, n % PART
    a = float(ease(min(t + 1, PART - t) / FADE))  # fade between the queries
    q = query[i]
    c = pred[q]
    cam = Camera(yaw=2 * np.pi * n / F, pitch=0.30, dist=8, zoom=1.02, center=(205, 184))
    cv = Canvas()
    xy, z, _ = cam(test)
    shade = np.clip(1.0 - 0.28 * (z - cam.dist), 0.45, 1.25)
    order = np.argsort(-z)
    dim = np.where(label == c, 1.0, 1 - 0.55 * a)
    cv.dots(xy[order], 7.5 * cam.dist / z[order], color[label[order]] * np.minimum(shade, 1)[order, None], (0.9 * dim * np.minimum(shade, 1))[order])
    P, zp, _ = cam(proto)
    Q, _, _ = cam(test[q])
    N, _, _ = cam(near[i])
    for p in N:
        cv.d.line((*Q, *p), fill=(*rgb(FG), int(150 * a)), width=3)
    cv.d.line((*Q, *P[c]), fill=(*rgb(FG), int(255 * a)), width=7)
    for p in N:
        cv.d.ellipse((p[0] - 9, p[1] - 9, p[0] + 9, p[1] + 9), fill=(*rgb(color[c]), int(255 * a)), outline=(*rgb(FG), int(255 * a)), width=3)
    for k in np.argsort(-zp):
        x, y = P[k] / SS
        r = 14 * SS
        cv.d.ellipse((P[k][0] - r, P[k][1] - r, P[k][0] + r, P[k][1] + r), fill=rgb(color[k]), outline=rgb(cv.bg), width=4)
        cv.text((x, y), str(k), 20, (12, 17, 27), "Bold", "mm")
    r = 10
    cv.d.ellipse((Q[0] - r, Q[1] - r, Q[0] + r, Q[1] + r), fill=(*rgb(FG), int(255 * a)), outline=(*rgb(cv.bg), int(255 * a)), width=3)

    ink = lambda col: mix(cv.bg, col, a)
    x0 = 432
    cv.text((x0, 30), "query", 21, ink(FG), "Semibold")
    digit(cv, d["digits"][i, 0], x0, 62, 96, FG, a)
    cv.text((x0 + 116, 84), "nearest", 20, ink(MUTED))
    cv.text((x0 + 116, 108), "prototype", 20, ink(MUTED))
    cv.d.ellipse(((x0 + 116) * SS, 134 * SS, (x0 + 144) * SS, 162 * SS), fill=rgb(ink(color[c])))
    cv.text((x0 + 130, 148), str(c), 20, ink(np.array([12, 17, 27])), "Bold", "mm")
    cv.text((x0, 192), "nearest examples", 21, ink(FG), "Semibold")
    for j in range(3):
        digit(cv, d["digits"][i, 1 + j], x0 + 64 * j, 224, 54, color[c], a)
    cv.text((205, 374), f"450 test digits, 32-D embedding", 21, FG, "Semibold", "mm")
    return cv.finish()


if __name__ == "__main__":
    save(render(frame, F), "prototypes.webp", 15, 62, start=20)
