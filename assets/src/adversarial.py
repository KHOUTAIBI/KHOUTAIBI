"""Fast gradient sign attack (Goodfellow et al., ICLR 2015) on a fully connected MNIST classifier (784-200-100-10).

The surface is the probability given to the correct class, 7, on the plane x + a * sign(gradient) + b * random signs
through test image 0, with a from -0.05 to 0.25 and b from -0.2 to 0.2, clipped to [0, 1]. Colour is the predicted class.
data/adversarial.npz holds the image, the gradient signs and the surface, from a re-run of the notebook
IntriguingPropertiesOfNN (github.com/KHOUTAIBI/Representation-Learning-Computer-Vision), and the accuracy on the
10,000 test images stored in that notebook. Dataset: MNIST (LeCun, Cortes and Burges).
"""
import numpy as np
from PIL import Image

from scene import BLUE, DATA, FG, MUTED, ORANGE, SS, Camera, Canvas, caption, ease, relief, render, rgb, save

d = np.load(DATA / "adversarial.npz")
image, sign, path = d["image"] / 255.0, d["sign"].astype(float), d["path"].astype(float)
attack, noise, p7, label = d["attack"], d["noise"], d["p7"].astype(float), d["label"]
print("test accuracy", dict(zip(d["eps"], d["accuracy"].round(2))), "| range of random signs", noise[[0, -1]].round(2))
INK = {7: BLUE, 3: ORANGE}
STEP = 10.0  # world units per unit of attack size
TALL = 1.5
HOLD, MOVE, BACK = 26, 24, 22
clock = [0.0] * HOLD + [0.1 * ease(i / MOVE) for i in range(1, MOVE)] + [0.1] * HOLD
clock += [0.1 + 0.1 * ease(i / MOVE) for i in range(1, MOVE)] + [0.2] * HOLD
clock += [0.2 * (1 - ease(i / BACK)) for i in range(1, BACK)]


def world(a, b, h):
    a, b, h = np.broadcast_arrays(a, b, h)
    return np.stack([(a - attack.mean()) * STEP, b * STEP, (h - 0.5) * TALL], -1)


rows = world(attack[None], noise[::-1, None], p7.T[::-1])  # the noise axis runs away from the viewer
cells = label.T[::-1][:-1, :-1]
gy, gx = np.gradient(rows[..., 2], STEP * (noise[1] - noise[0]), STEP * (attack[1] - attack[0]))
normal = np.stack([-gx, gy, np.ones_like(gx)], -1)
normal /= np.linalg.norm(normal, axis=-1, keepdims=True)
shade = 0.50 + 0.62 * np.clip(normal @ np.array([0.10, -0.55, 0.83]), 0, 1)
color = np.where((cells == 7)[..., None], BLUE, ORANGE) * shade[:-1, :-1, None]


def frame(n):
    e = clock[n]
    k = round(e / 0.2 * (len(path) - 1))
    cam = Camera(yaw=0.40 + 0.09 * np.sin(2 * np.pi * n / len(clock)), pitch=0.46, dist=10, zoom=0.75, center=(428, 149))
    cv = Canvas()
    relief(cv, cam, rows, color, base=-0.5 * TALL)
    # decision boundary, located by bisection
    xy, _, _ = cam(world(d["edge"][:, 0], noise, d["edge"][:, 1]))
    cv.d.line([tuple(q) for q in xy], fill=(12, 17, 27), width=5, joint="curve")
    for v in (0, 0.1, 0.2):  # lines of equal attack size
        i = np.abs(attack - v).argmin()
        xy, _, _ = cam(world(attack[i], noise, p7[i] + 0.006))
        cv.d.line([tuple(q) for q in xy], fill=(255, 255, 255, 70), width=3)
        x, y = cam(world(attack[i], noise[0], 0))[0]
        cv.text((x / SS, y / SS + 15), f"{v:g}" if v else "ε = 0", 19, MUTED, anchor="mm")
    for h, name in ((0, "0"), (1, "1")):
        x, y = cam(world(attack[0], noise[0], h))[0] / SS
        cv.text((x - 8, y), name, 19, MUTED, anchor="rm")
    x, y = cam(world(attack[0], noise[0], 0.5))[0] / SS
    cv.text((x - 8, y), "P(7)", 19, MUTED, anchor="rm")
    x, y = cam(world(attack[-1], 0, 0))[0] / SS
    cv.text((x + 12, y + 2), "random", 19, MUTED, anchor="lm")
    cv.text((x + 12, y + 24), "noise", 19, MUTED, anchor="lm")
    xy, _, _ = cam(world(path[:, 0], 0, path[:, 1] + 0.012))
    cv.d.line([tuple(q) for q in xy], fill=(255, 255, 255, 120), width=4)
    if k > 1:
        cv.d.line([tuple(q) for q in xy[:k + 1]], fill=rgb(FG), width=8, joint="curve")
    x, y = xy[k]
    cv.d.ellipse((x - 15, y - 15, x + 15, y + 15), fill=rgb(FG), outline=(12, 17, 27), width=4)
    for c, a, b in ((7, 0.035, -0.10), (3, 0.15, 0.10)):
        q = cam(world(a, b, np.interp(a, attack, p7[:, np.abs(noise - b).argmin()])))[0] / SS
        cv.text(q, str(c), 34, FG, "Bold", "mm")

    now = np.clip(image + e * sign, 0, 1) * 255
    tile = Image.fromarray(now.astype(np.uint8)).resize((28 * 11, 28 * 11), Image.NEAREST)
    cv.img.paste(tile.convert("RGB"), (28 * SS, 60 * SS))
    guess = int(path[k, 3])
    cv.text((28, 30), "input", 21, MUTED)
    cv.text((28, 224), f"read as {guess}", 26, INK[guess], "Bold")
    cv.text((28, 258), f"confidence {path[k, 2]:.0%}", 20, MUTED)
    near = [max(0, 1 - abs(e - v) / 0.05) for v in (0, 0.1, 0.2)]
    cv.text((320, 340), "test accuracy under the fast gradient sign attack", 20, MUTED, anchor="mm")
    caption(cv, [f"ε = {v:g}: {a:.1f}%" for v, a in zip(d["eps"], d["accuracy"])], near, y=371)
    return cv.finish()


if __name__ == "__main__":
    save(render(frame, len(clock)), "adversarial.webp", 20, 70, start=HOLD + MOVE + 4)
