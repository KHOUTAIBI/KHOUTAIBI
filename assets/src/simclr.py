"""SimCLR with shared ResNet-18 and projection head, using STL-10 test photos.

Run with --checkpoint PATH to recompute the example features from the course
weights linked in simclr_probe.py. The two fixed augmentations are illustrative.
The encoder panels show channel RMS after each residual stage. Projection
nodes are schematic. Each output grid shows all 128 signed coordinates.
"""
import argparse
import hashlib
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from scene import AMBER, BLUE, DATA, FG, LINE, MUTED, SS, TEAL, TILE, Canvas, ease, mix, rgb, save

FEATURES = DATA / "simclr_views.npz"


def views(photo):
    # Different crops, horizontal reflection in one branch, grayscale in the other.
    first = photo[2:82, :80][:, ::-1]
    second = cv2.cvtColor(photo[8:, 8:], cv2.COLOR_RGB2GRAY)
    return np.stack([cv2.resize(x, (96, 96)) for x in
                     (first, cv2.cvtColor(second, cv2.COLOR_GRAY2RGB))])


def extract(checkpoint, photos):
    import torch
    from torch import nn
    from torchvision.models import resnet18
    from simclr_probe import CHECKSUM

    if hashlib.sha256(checkpoint.read_bytes()).hexdigest() != CHECKSUM:
        raise ValueError("Unexpected SimCLR checkpoint")
    weights = torch.load(checkpoint, weights_only=True, map_location="cpu")["state_dict"]
    net = resnet18(weights=None)
    net.fc = nn.Sequential(net.fc, nn.ReLU(), nn.Linear(1000, 128))
    net.load_state_dict(weights, strict=True)
    net.eval()
    with torch.inference_mode():
        x = torch.tensor(np.concatenate([views(p) for p in photos])).float() / 255
        x = (x - torch.tensor([.485, .456, .406])) / torch.tensor([.229, .224, .225])
        x = x.permute(0, 3, 1, 2)
        maps = {}
        for layer in range(1, 5):
            def record(module, inputs, out, key=f"stage{layer}"):
                rms = out.square().mean(1).sqrt()
                maps[key] = rms.unflatten(0, (-1, 2)).numpy()
            getattr(net, f"layer{layer}").register_forward_hook(record)
        z = nn.functional.normalize(net(x), dim=1).unflatten(0, (-1, 2))
    np.savez_compressed(FEATURES, z=z.numpy(), **maps)


def draw(photo, data, idx, t):
    cv = Canvas()
    augmented = views(photo)
    reveal = ease((t-.05)/.12)
    vectors = data["z"][idx]
    similarity = vectors[0] @ vectors[1]

    def segment(p, q, color, width=2):
        cv.d.line(tuple(v * SS for v in (*p, *q)), fill=rgb(color), width=width * SS)

    def label(x, y, msg, color=FG, size=21):
        cv.text((x, y), msg, size, color, "Semibold", "mm")

    def picture(img, x, y, size, color):
        point = ((x - size//2) * SS, (y - size//2) * SS)
        im = Image.fromarray(img).resize((size*SS, size*SS), Image.Resampling.LANCZOS)
        cv.img.paste(im, point)
        cv.d.rectangle((*point, point[0]+im.width, point[1]+im.height), outline=rgb(color), width=3)

    def pulse(start, stop):
        return ease((t-start)/.06) * ease((stop-t)/.07)

    def wire(p, q, start, stop):
        segment(p, q, (75, 96, 123))
        if start <= t <= stop:
            point = mix(p, q, (t-start)/(stop-start))
            cv.dots([point*SS], 4*SS, [AMBER])

    label(175, 29, "Two views")
    label(308, 29, "ResNet-18")
    label(443, 29, "Projection")
    label(570, 29, "128-D")
    picture(photo, 62, 200, 94, MUTED)
    label(62, 271, "STL-10", MUTED, 19)
    for x in (308, 443):
        for y in range(161, 241, 10):
            segment((x, y), (x, y+5), MUTED, 1)
    segment((308, 200), (443, 200), MUTED, 1)
    cv.d.rectangle((299*SS, 184*SS, 452*SS, 216*SS), fill=TILE)
    label(376, 199, "shared weights", MUTED, 20)

    for b, y in enumerate((106, 294)):
        # Each copy of the network receives its own crop of the same photograph.
        wire((110, 200), (132, y), .02, .14)
        crop = cv2.addWeighted(photo, 1-reveal, augmented[b], reveal, 0)
        picture(crop, 177, y, 88, mix(MUTED, AMBER, pulse(.08, .27)))
        wire((222, y), (253, y), .18, .27)
        wire((364, y), (401, y), .47, .54)
        wire((485, y), (519, y), .68, .75)

        # Four foreshortened activation maps, one per residual stage.
        for j in range(4):
            x = 253 + j*27
            h = 89 - j*13
            w = 34 - j*2
            quad = np.array([(x, y-h/2+9), (x+w, y-h/2-9),
                             (x+w, y+h/2-9), (x, y+h/2+9)], np.float32)*SS
            a = data[f"stage{j+1}"][idx, b]
            strength = (a - a.min()) / max(float(np.ptp(a)), 1e-6)
            strength *= ease((t - .23 - j*.06)/.08)
            face = mix((14, 43, 82), (112, 198, 255), strength).astype('uint8')
            source = np.float32([[0, 0], [1, 0], [1, 1], [0, 1]])*len(a) - .5
            transform = cv2.getPerspectiveTransform(source, quad)
            canvas = np.array(cv.img)
            cv2.warpPerspective(face, transform, cv.img.size, dst=canvas,
                                flags=cv2.INTER_NEAREST, borderMode=cv2.BORDER_TRANSPARENT)
            cv.img.paste(Image.fromarray(canvas))
            light = pulse(.21 + j*.06, .38 + j*.06)
            cv.d.line([tuple(p) for p in (*quad, quad[0])], fill=rgb(mix(BLUE, AMBER, light)), width=3)

        layers = [[(409 + k*34, yy) for yy in np.linspace(y-span, y+span, n)]
                  for k, (span, n) in enumerate([(30, 4), (42, 5), (24, 3)])]
        for left, right in zip(layers, layers[1:]):
            for p in left:
                for q in right:
                    segment(p, q, (55, 96, 111), 1)
        for k, layer in enumerate(layers):
            color = mix((32, 87, 100), TEAL, ease((t - .47 - k*.07)/.06))
            color = mix(color, AMBER, pulse(.49 + k*.07, .64 + k*.07))
            cv.dots(np.array(layer)*SS, 6*SS, [color]*len(layer))

        # Blue and amber distinguish negative and positive components.
        for k, value in enumerate(vectors[b]):
            x0, y0 = 523 + 6*(k % 16), y - 24 + 6*(k // 16)
            fill = ease((t - .70 - .005*(k % 16))/.04)
            color = mix(LINE, AMBER if value > 0 else BLUE, min(abs(value)/.2, 1) * fill)
            cv.d.rectangle((x0*SS, y0*SS, (x0+5)*SS, (y0+5)*SS), fill=rgb(color))
        wire((571, y + (31 if b == 0 else -31)), (571, 165 if b == 0 else 235), .76, .83)
    label(571, 184, "cosine", MUTED, 20)
    label(571, 213, f"{similarity:.2f}", mix(TILE, TEAL, ease((t-.80)/.07)), 29)
    label(320, 373, "Two views of one image form a positive pair", FG, 20)
    return cv.finish()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path)
    args = parser.parse_args()
    photos = np.load(DATA / "self-supervised.npz")["photo"]
    if args.checkpoint:
        extract(args.checkpoint, photos)
    with np.load(FEATURES) as f:
        data = dict(f)
    # Pair every flipped crop with every grayscale crop, including its own.
    z = data["z"]
    scores = z[:, 0] @ z[:, 1].T
    same = np.eye(len(z), dtype=bool)
    print(f"Mean cosine similarity, same photo {scores[same].mean():.2f}, "
          f"different photos {scores[~same].mean():.2f}")

    # Display two examples, with a brief dissolve between forward passes.
    cv2.setNumThreads(1)
    frames = []
    for idx, nxt in [(4, 1), (1, 4)]:
        frames.extend(draw(photos[idx], data, idx, n/72) for n in range(72))
        last = frames[-1]
        first = draw(photos[nxt], data, nxt, 0)
        frames.extend(Image.blend(last, first, float(ease(i/9))) for i in range(1, 9))
    save(frames, "simclr.webp", 20, 84, start=62)
