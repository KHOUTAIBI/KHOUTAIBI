"""Image restoration with a diffusion prior: measurement, reverse diffusion and ground truth for two test images.

The measurement lacks a 64x64 square and has Gaussian noise (sigma 0.1 for pixels in [-1, 1]). It is restored with
pseudoinverse guidance (PiGDM) and 1000 DDPM steps. The eight steps shown are the ones stored by the benchmark, with
only a cross-fade in between.

data/guided.webp holds crops of images 101 and 103 (rows) from the GenerativeImageModeling repository, file
samples/ddpm_pseudo_guidance_rectangle_benchmark_trajectories.png. Columns: ground truth, measurement, eight steps.
The PSNR values are in samples/results_ddpm_pseudo_guidance_rectangle.csv and refer to the whole image.
Photos: FFHQ dataset (Karras, Laine and Aila, "A Style-Based Generator Architecture for Generative Adversarial
Networks", CVPR 2019).
"""
import numpy as np
from PIL import Image

from scene import DATA, FG, SS, TILE, Canvas, ease, font, render, save

PSNR = (32.09, 31.50)
STEPS = (1, 143, 286, 429, 572, 715, 858, 1000)
CW, CH = 196, 164  # displayed size of one image
X, Y = (16, 222, 428), (16, 188)
HOLD, FADE, REST = 5, 4, 34  # frames per stored step, per cross-fade, and on the result

sheet = Image.open(DATA / "guided.webp").convert("RGB")
w, h = sheet.width // 10, sheet.height // 2


def cell(r, c):
    crop = sheet.crop((w * c, h * r, w * (c + 1), h * (r + 1)))
    return np.asarray(crop.resize((CW * SS, CH * SS), Image.BICUBIC), np.float32)


cells = [[cell(r, c) for c in range(10)] for r in range(2)]
blend = [0] * HOLD + [ease(i / (FADE + 1)) for i in range(1, FADE + 1)]
clock = [(k, f) for k in range(7) for f in blend] + [(7, 0)] * REST


def frame(n):
    k, f = clock[n]
    cv = Canvas()
    for y, (truth, measured, *steps), psnr in zip(Y, cells, PSNR):
        x = steps[k] * (1 - f) + steps[k + 1] * f if f else steps[k]
        for left, a in zip(X, (measured, x, truth)):
            cv.img.paste(Image.fromarray(np.round(a).astype(np.uint8)), (left * SS, y * SS))
        tag = f"PSNR {psnr:.1f} dB" if k == 7 else f"step {STEPS[round(k + f)]}"
        cv.d.rectangle((X[1] * SS, y * SS, (X[1] + 14) * SS + font(17).getlength(tag), (y + 25) * SS), fill=(*TILE, 215))
        cv.text((X[1] + 7, y + 12.5), tag, 17, FG, anchor="lm")
    for left, name in zip(X, ("measurement", "restoration", "ground truth")):
        cv.text((left + CW / 2, 375), name, 21, FG, "Semibold", "mm")
    return cv.finish()


if __name__ == "__main__":
    save(render(frame, len(clock), 2), "guided-diffusion.webp", 15, 76, start=len(clock) - REST)
