"""Iterative decoding with a MaskGIT autoencoder on MNIST: three digits sampled token by token.

Each digit starts as a 7x7 grid of masked tokens. At every one of 20 steps the transformer predicts all tokens and
keeps the most confident ones. Below, the VQ-VAE decodes the current prediction; it is shown where the token is fixed,
since each token stands for a 4x4 pixel patch. Colour identifies the token (64 codes): the hue comes from a PCA of the
codebook, the strength from the mean brightness of the patches, so navy tokens are background.

data/maskgit.npz holds the states recorded from the decoding loop of the MaskedAE notebook in the
Representation-Learning-Computer-Vision repository, run with the pretrained weights that come with the course. The
digits are the first three samples of seed 0, with latent vectors drawn from the noise contrastive prior.
Method: Chang et al., MaskGIT, CVPR 2022. Training data: MNIST (LeCun, Cortes, Burges).
"""
import numpy as np

from scene import DATA, FG, MUTED, SS, Canvas, cyclic, ease, mix, render, rgb, save

MASK = 64
CELL, GAP, LEFT, TOP, ROW = 22, 20, 104, 16, 170
EMPTY = (62, 72, 91)

d = np.load(DATA / "maskgit.npz")
tokens, images = d["tokens"], d["images"].astype(float) / 255  # (step, digit, row, column)
steps, digits = tokens.shape[:2]
born = (tokens == MASK).sum(0)  # step at which each token is fixed
known = (tokens != MASK).sum((2, 3))[:, 0]
palette = mix(np.array([[22, 40, 76]]), cyclic(d["hue"] * 0.98), np.clip(0.10 + 1.5 * d["ink"], 0, 1))

FPS, HOLD, CLEAR, STEP = 20, 44, 10, 5
F = HOLD + CLEAR + steps * STEP


def frame(n):
    cv = Canvas()
    t = (n - HOLD - CLEAR) / STEP  # decoding time in steps
    step = steps - 1 if n < HOLD + CLEAR / 2 else max(int(np.floor(t)), -1)
    for k in range(digits):
        x0 = LEFT + k * (7 * CELL + GAP)
        for i in range(7):
            for j in range(7):
                age = t - born[k, i, j]
                a = 1 - ease((n - HOLD) / CLEAR) if n < HOLD + CLEAR else ease(age * 1.6)
                ring = np.clip(1 - age / 1.5, 0, 1) if n >= HOLD + CLEAR and age >= 0 else 0
                x, y = (x0 + j * CELL) * SS, (TOP + i * CELL) * SS
                box = (x + 1, y + 1, x + CELL * SS - 2, y + CELL * SS - 2)
                cv.d.rectangle(box, fill=rgb(mix(EMPTY, palette[tokens[-1, k, i, j]], a)))
                if ring:
                    cv.d.rectangle(box, outline=(*FG, int(255 * ring)), width=3)
                y += ROW * SS
                if a <= 0:
                    cv.d.rectangle((x + 1, y + 1, x + CELL * SS - 2, y + CELL * SS - 2), fill=EMPTY)
                    continue
                patch = images[step if t >= 0 else -1, k, 4 * i:4 * i + 4, 4 * j:4 * j + 4]
                p = CELL * SS // 4
                for r in range(4):
                    for c in range(4):
                        ink = mix(EMPTY, mix((4, 6, 11), FG, patch[r, c]), a)
                        cv.d.rectangle((x + c * p, y + r * p, x + (c + 1) * p - 1, y + (r + 1) * p - 1), fill=rgb(ink))
    for name, size, y in (("tokens", "7 × 7", TOP), ("image", "28 × 28", TOP + ROW)):
        cv.text((LEFT - 16, y + 3.5 * CELL - 13), name, 21, FG, "Semibold", "rm")
        cv.text((LEFT - 16, y + 3.5 * CELL + 13), size, 20, MUTED, "Medium", "rm")
    right = LEFT + digits * 7 * CELL + (digits - 1) * GAP
    cv.text((LEFT, 373), f"decoding step {step + 1} / {steps}", 21, FG, "Semibold", "lm")
    shown = ease((n - HOLD) / CLEAR) * ease((F - n) / 8)
    x, y = 345 * SS, 373 * SS
    cv.d.rectangle((x, y - 15, x + 32, y + 17), fill=(*EMPTY, int(255 * shown)))
    cv.text((369, 373), "masked", 21, mix(cv.bg, MUTED, shown), "Semibold", "lm")
    cv.text((right, 373), f"{known[step] if step >= 0 else 0} / 49 tokens", 21, MUTED, "Semibold", "rm")
    return cv.finish()


if __name__ == "__main__":
    save(render(frame, F), "maskgit.webp", FPS, 86)
