"""Image restoration with a diffusion prior, for four measurement operators H.

Each scene shows H, the measurement y, the restoration and the ground truth x. All images are stored results of the
GenerativeImageModeling repository (pseudoinverse guidance, PiGDM, images in [-1, 1]); the last column gives the commit.

  square mask   image 101  noise 0.1   DDPM, 1000 steps  samples/ddpm_pseudo_guidance_rectangle_benchmark_...  d3f6b1b
  brush mask    image 800  noise 0.01  DDIM, 100 steps   samples/y_init.png, pigdm_randomH.png                 fd67d05
  motion blur   image 103  noise 0.1   DDIM, 100 steps   samples/ddim_pseudo_guidance_benchmark_...            33c9eab
  combined      image 800  no noise    DDIM, 100 steps   samples/y_init.png, pigdm_randomH.png                 72a1272

"Combined" is wavelet quantisation (Haar, 3 levels, step 1), then a 64x128 mask, then 4x bicubic downsampling.
The mask and blur runs kept intermediate steps, which are shown with a short cross-fade in between. The other two
only kept the measurement and the result, so the result is revealed by a wipe and no steps are shown.

data/guided.webp: 256x256 images in rows. Row 1: truth, measurement, 8 steps. Row 2: truth, measurement, 9 steps.
Row 3: truth, brush measurement and result, combined measurement (64x64, pixels repeated) and result.
data/guided_operators.npz: the three masks and the 25x25 blur kernel (kernels/kernel8.txt).
PSNR refers to the whole image. Square mask and blur: samples/results_*.csv. Others: computed from the stored pair.
Photos: FFHQ dataset (Karras, Laine and Aila, "A Style-Based Generator Architecture for Generative Adversarial
Networks", CVPR 2019).
"""
import numpy as np
from PIL import Image

from scene import DATA, FG, LINE, MUTED, SS, TILE, Canvas, ease, font, mix, render, rgb, save

SIDE, X, Y = 200, (10, 220, 430), 116  # panels
ICON, TOP = 84, 16                     # drawings of H
HOLD, FADE, REST, CUT = 3, 2, 23, 5    # frames per stored step, per cross-fade, on the result, between scenes
WAIT, WIPE = 7, 12                     # frames on the measurement and for the wipe
INK, HOLE = (226, 232, 240), (30, 39, 56)

sheet = Image.open(DATA / "guided.webp").convert("RGB")
ops = np.load(DATA / "guided_operators.npz")


def photo(r, c, how=Image.LANCZOS):
    crop = sheet.crop((256 * c, 256 * r, 256 * (c + 1), 256 * (r + 1)))
    return np.asarray(crop.resize((SIDE * SS, SIDE * SS), how), np.float32)


def gray(a):
    """Array in [0, 1] -> square icon."""
    img = Image.fromarray(mix(HOLE, INK, a).astype(np.uint8))
    return img.resize((ICON * SS, ICON * SS), Image.NEAREST if len(a) < 64 else Image.LANCZOS)


def lines(segments):
    """Icon made of horizontal and vertical lines: (x0, y0, x1, y1, width, colour), coordinates in [0, 1]."""
    cv = Canvas((ICON, ICON), HOLE)
    for x0, y0, x1, y1, width, color in segments:
        cv.d.line([v * ICON * SS for v in (x0, y0, x1, y1)], fill=color, width=width)
    return cv.img


def cross(s, width=4):  # split the top-left square of side s into four wavelet sub-bands
    return [(s / 2, 0, s / 2, s, width, INK), (0, s / 2, s, s / 2, width, INK)]


def grid(n, width, color):
    return [seg for i in range(1, n) for seg in ((i / n, 0, i / n, 1, width, color), (0, i / n, 1, i / n, width, color))]


wavelet = lines(cross(1) + cross(1 / 2) + cross(1 / 4))
down = lines(grid(16, 1, (92, 106, 130)) + grid(4, 4, INK))
kernel = ops["kernel"] / ops["kernel"].max()

# name, second line, drawings of H, truth, measurement, restoration images, step numbers, steps in total, PSNR
SCENES = [
    ("Square mask", "y = Hx + noise, \u03c3 = 0.1", [gray(ops["square"] * 1.0)], photo(0, 0), photo(0, 1),
     [photo(0, c) for c in range(2, 10)], (1, 143, 286, 429, 572, 715, 858, 1000), 1000, 32.09),
    ("Brush mask", "y = Hx + noise, \u03c3 = 0.01", [gray(ops["brush"] * 1.0)], photo(2, 0), photo(2, 1),
     [photo(2, 2)], None, None, 27.12),
    ("Motion blur", "y = Hx + noise, \u03c3 = 0.1", [gray(kernel ** 0.4)], photo(1, 0), photo(1, 1),
     [photo(1, c) for c in range(2, 11)], (11, 22, 33, 44, 56, 67, 78, 89, 100), 100, 30.18),
    ("Combined", "quantise, mask, downsample 4x", [wavelet, gray(ops["wide"] * 1.0), down], photo(2, 0),
     photo(2, 3, Image.NEAREST), [photo(2, 4)], None, None, 23.92),
]

clock = []  # (scene, kind, index, fraction)
for s, scene in enumerate(SCENES):
    if scene[6]:
        for k in range(len(scene[5]) - 1):
            clock += [(s, "step", k, 0)] * HOLD + [(s, "step", k, ease(i / (FADE + 1))) for i in range(1, FADE + 1)]
    else:
        clock += [(s, "wipe", 0, 0)] * WAIT + [(s, "wipe", 0, ease(i / (WIPE + 1))) for i in range(1, WIPE + 1)]
    clock += [(s, "rest", -1, 0)] * REST + [(s, "cut", -1, ease(i / (CUT + 1))) for i in range(1, CUT + 1)]


def draw(s, kind, k, f):
    name, note, icons, truth, measured, images, steps, total, psnr = SCENES[s]
    cv = Canvas()
    x = X[0]
    for i, icon in enumerate(icons):
        if i:
            cv.d.line(((x + 5) * SS, (TOP + ICON / 2) * SS, (x + 15) * SS, (TOP + ICON / 2) * SS), fill=MUTED, width=4)
            x += 20
        cv.img.paste(icon, (x * SS, TOP * SS))
        cv.d.rectangle((x * SS, TOP * SS, (x + ICON) * SS - 1, (TOP + ICON) * SS - 1), outline=LINE, width=2)
        x += ICON
    cv.text((x + 18, TOP + 26), name, 30, FG, "Semibold", "lm")
    cv.text((x + 18, TOP + 61), note, 20, MUTED, anchor="lm")

    tag = f"PSNR {psnr:.1f} dB"
    if kind == "step":
        a = images[k] * (1 - f) + images[k + 1] * f
        tag = f"step {steps[round(k + f)]} / {total}"
    elif kind == "wipe":
        a, edge = measured.copy(), round(f * SIDE * SS)
        a[:, :edge] = images[0][:, :edge]
        if edge:
            a[:, max(edge - 2, 0):edge + 2] = FG
        tag = None
    else:
        a = images[-1]
    for left, p in zip(X, (measured, a, truth)):
        cv.img.paste(Image.fromarray(np.round(p).astype(np.uint8)), (left * SS, Y * SS))
    if tag:
        cv.d.rectangle((X[1] * SS, Y * SS, (X[1] + 14) * SS + font(19).getlength(tag), (Y + 28) * SS), fill=(*TILE, 220))
        cv.text((X[1] + 7, Y + 14), tag, 19, FG, anchor="lm")
    for left, label in zip(X, ("measurement", "restoration", "ground truth")):
        cv.text((left + SIDE / 2, 341), label, 23, FG, "Semibold", "mm")
    for i in range(len(SCENES)):  # which scene is playing
        x = 320 + (i - (len(SCENES) - 1) / 2) * 34
        cv.d.line(((x - 12) * SS, 377 * SS, (x + 12) * SS, 377 * SS), fill=rgb(FG if i == s else (62, 75, 98)), width=6)
    return cv


def frame(n):
    s, kind, k, f = clock[n]
    cv = draw(s, kind, k, f)
    if kind == "cut":  # fade out, then in, so that two portraits never overlap
        img = cv.img if f < 0.5 else draw(*next(c for c in clock if c[0] == (s + 1) % len(SCENES))).img
        cv.img = Image.blend(Image.new("RGB", img.size, TILE), img, abs(2 * f - 1))
    return cv.finish()


if __name__ == "__main__":
    opening = clock.index((0, "rest", -1, 0))
    save(render(frame, len(clock), 2), "guided-diffusion.webp", 15, 76, start=opening)
