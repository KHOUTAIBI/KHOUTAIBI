"""PathMNIST tissue classification with a fine-tuned ViT-S/16.

data/interpretability.npz contains paired panels cropped from the stored outputs
of cells 70 (Grad-CAM++) and 73 (LIME) in Interp_MedMNIST_Iliass_Khoutaibi.ipynb.
Rows 1, 7 and 10 show two correct predictions on different tissues and the one
ViT error in the ten displayed examples. The earlier CNN misclassified all ten.
The yellow outlines mark LIME regions of either sign. These are rendered panels,
not numeric attribution maps. The 93.93% test accuracy is from cell 64.
PathMNIST (Yang et al.), CRC-VAL-HE-7K (Kather et al.), CC BY 4.0.
"""
import numpy as np
from PIL import Image

from scene import DATA, FG, MUTED, ORANGE, SS, Canvas, ease, save

data = np.load(DATA / "interpretability.npz")
classes = {5: "smooth muscle", 6: "normal colon mucosa", 7: "cancer-associated stroma",
           8: "adenocarcinoma epithelium"}
SIDE = 190
HOLD, MOVE = 35, 10


def example(i):
    cv = Canvas()
    for x, name, panel in zip((114, 320, 526), ("Tissue patch", "Grad-CAM++", "LIME"), data["panels"][i]):
        cv.text((x, 34), name, 22, FG, "Semibold", "mm")
        cv.img.paste(Image.fromarray(panel).resize((SIDE * SS, SIDE * SS), Image.LANCZOS),
                     ((x - SIDE // 2) * SS, 66 * SS))
    label, pred = data["labels"][i]
    for y, title, value in [(300, "Reference", label), (347, "ViT prediction", pred)]:
        cv.text((177, y), title, 21, MUTED, anchor="rm")
        color = ORANGE if value != label else FG
        cv.text((205, y), classes[value], 23, color, "Semibold", "lm")
    return cv


def frames():
    examples = [example(i) for i in range(len(data["labels"]))]
    for a, b in zip(examples, examples[1:] + examples[:1]):
        yield from [a.finish()] * HOLD
        for j in range(1, MOVE + 1):
            # Move the panels and labels together while keeping the headings fixed.
            cv = Canvas()
            top, bottom = 56 * SS, 400 * SS
            shift = round((bottom - top) * ease(j / (MOVE + 1)))
            cv.img.paste(a.img.crop((0, 0, 640 * SS, top)))
            cv.img.paste(a.img.crop((0, top + shift, 640 * SS, bottom)), (0, top))
            cv.img.paste(b.img.crop((0, top, 640 * SS, top + shift)), (0, bottom - shift))
            yield cv.finish()


if __name__ == "__main__":
    save(list(frames()), "interpretability.webp", fps=16, quality=82)
