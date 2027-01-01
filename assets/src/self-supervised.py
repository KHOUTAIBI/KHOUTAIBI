"""Self-supervised learning by rotation prediction: eight unseen photos, turned upright by the network.

Each photo enters the network turned by 0, 90, 180 or 270 degrees and is drawn after undoing the rotation that the
network predicts, so a correct prediction leaves it upright (teal frame). data/self-supervised.npz holds the photos,
their input rotations and the predictions after two epochs (batch size 48) of a re-run of the rotation notebook in
github.com/KHOUTAIBI/Representation-Learning-Computer-Vision (Gidaris et al., ICLR 2018). The rotation loss uses no class labels.
Photos and rotations were drawn at random, and accuracies are over all 8,000 test photos in all four rotations.
Dataset: STL-10 (Coates, Ng and Lee, AISTATS 2011), whose photos come from ImageNet.
"""
import cv2
import numpy as np
from PIL import Image, ImageDraw

from scene import DATA, FG, ORANGE, SS, TEAL, Canvas, caption, ease, mix, render, save

d = np.load(DATA / "self-supervised.npz")
S = 132 * SS  # side of a photo
photos = [cv2.resize(p[6:90, 6:90], (S, S), interpolation=cv2.INTER_CUBIC) for p in d["photo"]]  # the crop the network sees
left = np.stack([d["turn"], (d["turn"] - d["pred"]) % 4])
names = ["rotated input", f"after 2 epochs   {d['accuracy']:.1f}%"]
HOLD, MOVE = (32, 54), 18
clock = [(s, max(0, i - hold + 1) / MOVE) for s, hold in enumerate(HOLD) for i in range(hold + MOVE)]


def frame(n):
    s, t = clock[n]
    cv = Canvas()
    cv.text((320, 30), "unseen photos, turned by the network", 21, FG, "Semibold", "mm")
    for i, photo in enumerate(photos):
        a, b = left[s, i], left[(s + 1) % 2, i]
        u = ease(t * 1.35 - 0.35 * (i % 4 + i // 4) / 4)
        angle = 90 * (a + ((b - a + 1) % 4 - 1) * u)  # the short way round
        c, q = np.cos(np.radians(angle)), np.sin(np.radians(angle))
        k = 1 / (abs(c) + abs(q))  # shrink in mid-turn so that neighbours never overlap
        x, y = (320 + 148 * (i % 4 - 1.5)) * SS, (124 + 148 * (i // 4)) * SS
        m = np.array([[k * c, k * q], [-k * q, k * c]])
        size = (cv.img.width, cv.img.height)
        M = np.column_stack([m, np.array([x, y]) - m @ [S / 2 - 0.5, S / 2 - 0.5]])
        layer = cv2.warpAffine(photo, M, size, flags=cv2.INTER_AREA)
        mask = cv2.warpAffine(np.full((S, S), 255, np.uint8), M, size, flags=cv2.INTER_LINEAR)
        cv.img.paste(Image.fromarray(layer), mask=Image.fromarray(mask))
        good = (a == 0) * (1 - u) + (b == 0) * u
        ring = (np.array([[-1, -1], [1, -1], [1, 1], [-1, 1]]) * (S / 2 + 2)) @ m.T + [x, y]
        ring = [tuple(p) for p in ring]
        ImageDraw.Draw(cv.img).line(ring + ring[:2], fill=tuple(int(v) for v in mix(ORANGE, TEAL, good)), width=7, joint="curve")
    caption(cv, names, [(1 - ease(t)) * (j == s) + ease(t) * (j == (s + 1) % 2) for j in range(2)], y=372, gap=44)
    return cv.finish()


if __name__ == "__main__":
    cv2.setNumThreads(1)
    print("upright:", (left == 0).sum(1), "of 8; accuracy", d["accuracy"])
    save(render(frame, len(clock)), "self-supervised.webp", 18, 68, start=HOLD[0] + MOVE)
