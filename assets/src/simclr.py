"""STL-10 linear probes on two frozen ResNet-18 encoders. See simclr_probe.py.

Points show mean test accuracy over five nested training subsets, vertical
lines the range. All subsets coincide at 500 labelled images per class.
STL-10 by Coates, Ng and Lee (2011). Only aggregate counts are stored.
"""
import numpy as np

from scene import AMBER, DATA, FG, LINE, MUTED, SS, TEAL, Canvas, ease, save

d = np.load(DATA / "simclr.npz")
counts = d["counts"]
scores = 100 * d["correct"] / d["test_size"]
means = scores.mean(axis=1)
xs = 76 + 504 * np.log10(counts / 5) / 2
colors = [AMBER, TEAL]


def y(value):
    return 308 - 3.25 * (value - 20)


def frame(n):
    cv = Canvas()
    # Only the cursor moves between budgets. Scores are always measured points.
    i, phase = divmod(n, 14)
    u = ease((phase - 8) / 6)
    j = (i + 1) % len(counts)
    x = xs[i] * (1 - u) + xs[j] * u
    active = i if u < .5 else j

    def line(points, color, width=1):
        cv.d.line([(a * SS, b * SS) for a, b in points], fill=color, width=width * SS)

    cv.text((26, 29), "Test accuracy", 21, FG, "Semibold", "lm")
    for value in (20, 40, 60, 80):
        line([(68, y(value)), (599, y(value))], LINE)
        cv.text((56, y(value)), f"{value}%", 19, MUTED, anchor="rm")
    line([(x, 62), (x, 310)], MUTED)
    for k, (name, color) in enumerate(zip(d["models"], colors)):
        col = 204 + 209 * k
        cv.text((col, 29), name, 22, color, "Bold", "lm")
        cv.text((col + 177, 29), f"{means[k, active]:.1f}%", 23, FG, "Bold", "rm")
        line(zip(xs, y(means[k])), color, 3)
        for t, px in enumerate(xs):
            py = y(means[k, t])
            lo, hi = scores[k, :, t].min(), scores[k, :, t].max()
            line([(px, y(lo)), (px, y(hi))], color, 3)
            r = 5 + 4 * max(0, 1 - abs(x - px) / 50)
            box = tuple(round(v * SS) for v in (px-r, py-r, px+r, py+r))
            mark = cv.d.ellipse if k == 0 else cv.d.rectangle
            mark(box, fill=color, outline=cv.bg, width=2)
    for t, (px, count) in enumerate(zip(xs, counts)):
        cv.text((px, 331), str(count), 21, FG if t == active else MUTED, "Bold", "mm")
    cv.text((320, 374), "Labelled images per class", 22, FG, "Semibold", "mm")
    return cv.finish()


if __name__ == "__main__":
    save([frame(n) for n in range(14 * len(counts))], "simclr.webp", 14, 86, start=84)
