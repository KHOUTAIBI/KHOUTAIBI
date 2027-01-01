"""Sensitivity of a CNN's 220 Hz logit to frequency masks on one synthetic validation signal.

The MVA Sobol practical generates noisy half-second tones at 8 kHz, with amplitude modulation
and a second sinusoid. Height is the standardised log(1 + |STFT|), using a 256-point window
and 64-sample hop. Colour and bars encode total Sobol indices for the predicted class.
data/audio_attribution.npz stores the first example from a replay of the six-class experiment
and Jansen estimates from the saved CNN and 256 Xplique designs. Only whole frequency bands
are masked, as in the notebook. The indices are shown before spatial interpolation.
"""
import numpy as np

from scene import DATA, FG, LINE, MUTED, SS, Camera, Canvas, ease, hillshade, relief, render, rgb, save, sequential

d = np.load(DATA / "audio_attribution.npz")
freq = (220, 450, 550, 660, 880, 1100)[int(d["pred"])]
spec = d["spec"].T
X, Y = np.meshgrid(np.linspace(-2.66, 2.66, 129), np.linspace(-1, 1, 63))
Z = 1.19 * (spec - spec.min()) / np.ptp(spec)
points = np.stack([X, Y, Z], axis=-1)
shade = hillshade(Z, 0.04, ambient=0.60)
palette = sequential([(56, 106, 170), (57, 193, 196), (255, 181, 65)])
grids = (4, 8, 12)
hold = 32


def frame(n):
    phase, k = divmod(n, hold)
    bands = grids[phase]
    scores = d[f"s{bands}"]
    groups = d[f"band{bands}"]
    a = ease(min(k, hold - k) / 6)
    cv = Canvas()
    cam = Camera(yaw=0, pitch=0.58, dist=42, center=(320, 192))
    colors = palette(np.sqrt(scores[groups[:-1]] * a))
    relief(cv, cam, points, shade[..., None] * colors[None, :, :])
    cv.text((320, 29), f"Predicted tone   {freq} Hz", 23, FG, "Semibold", "mm")
    cv.text((320, 377), f"Total Sobol index   ·   {bands} bands", 21, FG, "Semibold", "mm")

    edges = np.r_[0, np.flatnonzero(np.diff(groups)) + 0.5, 128]
    for i, s in enumerate(scores):
        x, x1 = 320 + (edges[i:i+2] - 64) * 532 / 128
        cv.d.rectangle(((x + 1) * SS, 315 * SS, (x1 - 1) * SS, 319 * SS), fill=LINE)
        if s * a > 0.01:
            cv.d.rectangle(((x + 1) * SS, (319 - s * a * 48) * SS, (x1 - 1) * SS, 319 * SS),
                           fill=rgb(palette(np.sqrt(s * a))))
        if s > 0.08 and a > 0:
            cv.text(((x + x1) / 2, 307 - s * a * 48), f"{s:.2f}", 19, np.array(FG) * a, "Bold", "mm")
    for j in range(5):
        cv.text((54 + 133 * j, 340), f"{j} kHz" if j == 4 else str(j), 19, MUTED, anchor="mm")
    return cv.finish()


if __name__ == "__main__":
    save(render(frame, hold * 3, workers=2), "audio-attribution.webp", 14, 76, start=2 * hold + 7)
