"""Sample diversity for two TimeLDM implementations on five-channel synthetic sine waves.

Data from the notebook by Iliass Khoutaibi and Théo Basséras (seed 42, retrained).
The reference is the first 100 training examples, followed by 256 samples from
Algorithm 1 and the first 256 from Algorithm 3 (cells 43, 64 and 65).
Each panel overlays the first six traces on one shared scale. The mean SD uses
all samples at each time and channel, then averages over the 24 x 5 values.
"""
import numpy as np
from PIL import Image

from scene import AMBER, BLUE, DATA, FG, LINE, MUTED, SS, TEAL, Canvas, ease, save

data = np.load(DATA / "timeldm.npz")
rows = [("Training", "reference", TEAL), ("Algorithm 1", "algorithm1", AMBER),
        ("Algorithm 3", "algorithm3", BLUE)]
steps = np.linspace(156, 513, 24)
hold, move = 21, 11


def panel(channel=None):
    cv = Canvas()
    if channel is not None:
        cv.text((334, 29), f"Channel {channel + 1} of 5", 22, FG, "Semibold", "mm")
    cv.text((575, 29), "Mean SD", 20, MUTED, anchor="mm")
    for j, (label, key, color) in enumerate(rows):
        a = data[key]
        y = 99 + 101 * j
        cv.text((24, y), label, 21, FG, "Semibold", "lm")
        cv.text((575, y), f"{a.std(axis=0).mean():.3f}", 24, color, "Bold", "mm")
        cv.d.line((156 * SS, y * SS, 513 * SS, y * SS), LINE, SS)
        if channel is None:
            continue
        for k, trace in enumerate(a[:6, :, channel]):
            points = list(zip(steps * SS, (y - 34 * trace) * SS))
            cv.d.line(points, (*color, 155 if k < 5 else 255), 2 * SS if k < 5 else 3 * SS, joint="curve")
    cv.text((334, 373), "Time step", 20, MUTED, anchor="mm")
    for t in (0, 23):
        cv.text((steps[t], 373), str(t + 1), 20, MUTED, anchor="mm")
    return cv.finish()


if __name__ == "__main__":
    panels = [panel(c) for c in range(5)]
    empty = panel()
    frames = []
    for c, img in enumerate(panels):
        frames.extend([img] * hold)
        for n in range(1, move + 1):
            # Fade between channels without interpolating the measured values.
            t = 2 * n / (move + 1) - 1
            target = img if t < 0 else panels[(c + 1) % 5]
            frames.append(Image.blend(empty, target, float(ease(abs(t)))))
    save(frames, "timeldm.webp", fps=20, quality=76)
