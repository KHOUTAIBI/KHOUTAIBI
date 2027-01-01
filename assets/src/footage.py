"""Result figures made from the recordings of the project agents: robot policies and deep RL.

Usage: python footage.py policy <folder with kitchen_gif.gif and pusht_gif.gif>
       python footage.py rl <AI-games/gifs>
"""
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw
from scipy.ndimage import distance_transform_edt

from scene import BLUE, FG, MUTED, OUT, SS, Canvas, font


def read(path, picks, box):
    """The chosen frames of a recording, cropped."""
    im, out = Image.open(path), {}
    for i in sorted(set(picks)):
        im.seek(i)
        out[i] = im.convert("RGB").crop(box)
    return [out[i] for i in picks]


def clean(frame, strength):
    """Remove the dithering of the GIF without softening the edges."""
    return Image.fromarray(cv2.bilateralFilter(np.asarray(frame), 7, strength, 2))


def dissolve(frames, k):
    """Blend the last k frames into the first one, so that the clip repeats without a jump."""
    return frames[:-k] + [Image.blend(f, frames[0], (i + 1) / (k + 1)) for i, f in enumerate(frames[-k:])]


def panel(cv, picture, box, task, method="", size=20):
    """One rollout, with the task, and the method if given, written underneath."""
    x, y, w, h = (v * SS for v in box)
    mask = Image.new("L", (w, h), 0)
    ImageDraw.Draw(mask).rounded_rectangle((0, 0, w - 1, h - 1), 6 * SS, fill=255)
    cv.img.paste(picture.resize((w, h), Image.LANCZOS), (x, y), mask)
    line = (y + h) / SS + 20
    cv.text((box[0] + 1, line), task, size, FG, "Semibold", "lm")
    cv.text((box[0] + 9 + font(size, "Semibold").getlength(task) / SS, line), method, size, MUTED, anchor="lm")


def encode(frames, name, fps, quality):
    """Like scene.save, but with fewer key frames since most of each picture stands still."""
    path = OUT / name
    frames[0].save(path, save_all=True, append_images=frames[1:], duration=round(1000 / fps), loop=0,
                   quality=quality, method=6, alpha_quality=90, kmin=9, kmax=17)
    print(f"{name}: {len(frames)} frames, {frames[0].width}x{frames[0].height}, {path.stat().st_size / 1e6:.2f} MB")


PAPER, GOAL, BLOCK, EDGE, ACTION = (22, 30, 45), (40, 122, 92), (160, 176, 200), (98, 114, 140), (244, 112, 54)
REPAINT = [  # flat colours of the PushT simulator -> colours of the tile
    ((255, 255, 255), PAPER), ((212, 212, 212), PAPER), ((144, 238, 144), GOAL), ((144, 163, 184), BLOCK),
    ((118, 135, 152), EDGE), ((65, 105, 225), BLUE), ((78, 126, 255), BLUE), ((255, 0, 0), ACTION)]
OLD, NEW = np.array(REPAINT, np.float32).transpose(1, 0, 2)


def soft_masks(label, sigma):
    return np.stack([cv2.GaussianBlur(np.float32(label == i), (0, 0), sigma) for i in range(len(OLD))], -1)


def repaint(frame):
    """Label every pixel with a simulator colour, smooth the outlines, then paint with the new colours."""
    d = ((np.asarray(frame, np.float32)[:, :, None] - OLD) ** 2).sum(-1)
    nearest_pure = distance_transform_edt(d.min(-1) > 26**2, return_distances=False, return_indices=True)
    label = soft_masks(d.argmin(-1)[tuple(nearest_pure)], 1.4).argmax(-1)
    w = soft_masks(label, 1.1) ** 2
    return Image.fromarray(np.uint8(np.round(w @ NEW / w.sum(-1, keepdims=True))))


def policy(src):
    n, h = 216, 314  # both rollouts last about 200 steps, then rest for a moment on the final state
    kitchen = [clean(f, 20) for f in read(src / "kitchen_gif.gif", range(198), (14, 65, 425, 442))]
    pusht = [repaint(f) for f in read(src / "pusht_gif.gif", range(202), (98, 8, 628, 668))]
    kitchen, pusht = (dissolve(clip + clip[-1:] * (n - len(clip)), 8) for clip in (kitchen, pusht))
    frames = []
    for left, right in zip(kitchen, pusht):
        cv = Canvas()
        panel(cv, left, (17, 24, 342, h), "Franka Kitchen", size=21)
        panel(cv, right, (371, 24, 252, h), "PushT", size=21)
        frames.append(cv.finish())
    start = 92  # open on the robot moving the kettle
    encode(frames[start:] + frames[:start], "policy.webp", 20, 75)


def rl(src):
    n, w, h = 150, 194, 254
    # one pass through each recording; the three restart at different moments of the loop
    clips = [("Pong", read(src / "pong.gif", range(n), (0, 0, 400, 525)), 50),
             ("CarRacing", read(src / "car_racing.gif", range(220, 220 + 2 * n, 2), (170, 0, 437, 350)), 0),
             ("Breakout", read(src / "breakout.gif", [i // 3 for i in range(n)], (0, 0, 160, 210)), 100)]
    for f in clips[0][1]:
        f.paste(f.crop((30, 0, 60, 8)), (0, 0))  # black dash left by the Atari emulator
    clips = [(name, dissolve([clean(f, 60) for f in fs], 4), shift) for name, fs, shift in clips]
    frames = []
    for t in range(n):
        cv = Canvas()
        for i, (name, fs, shift) in enumerate(clips):
            panel(cv, fs[(t + shift) % n], (17 + i * (w + 12), 56, w, h), name, "DQN")
        frames.append(cv.finish())
    encode(frames, "rl-agents.webp", 20, 80)


if __name__ == "__main__":
    {"policy": policy, "rl": rl}[sys.argv[1]](Path(sys.argv[2]))
