"""One image through the 12 layers of the CLIP vision transformer (OpenCLIP ViT-B-32, LAION-2B weights).

Every layer gives 7x7 patch features, here the outputs of the attention block. They are reduced to three
principal components, fitted per layer, and shown as colour over the image. Order and sign of the components
are arbitrary, so they are matched from layer to layer. data/clip_layers.npz holds the components, scaled to
[0, 1], and the share of variance they keep.
Photo: "Cats and remote controllers" by DocChewbacca (Flickr), CC BY-SA 2.0, cropped; COCO val2017, 39769.
"""
import cv2
import numpy as np
from PIL import Image, ImageDraw

from scene import DATA, FG, MUTED, SS, Camera, Canvas, ease, render, rgb, save

d = np.load(DATA / "clip_layers.npz")
maps, variance = d["maps"].astype(float).transpose(0, 2, 3, 1), d["variance"]
photo = cv2.imdecode(d["photo"], cv2.IMREAD_COLOR)[:, :, ::-1]
gray = cv2.cvtColor(photo, cv2.COLOR_RGB2GRAY).astype(float) / 255
L = len(maps)
STEP, MOVE = 12, 7       # frames per layer, frames of the change
PANEL = (372, 56, 236)   # x, y and side of the large view
SIDE, GAP = 1.62, 0.205  # size and distance of the plates
print(f"{L} layers, {maps.shape[1]}x{maps.shape[2]} patches, variance kept {np.round(variance, 2)}")


def tint(m):
    """Three components as blue-yellow, green-red and lightness, in CIELAB."""
    a = m - 0.5
    lab = np.stack([66 + 34 * a[..., 2], 84 * a[..., 1], 104 * a[..., 0]], -1).astype(np.float32)
    return np.clip(cv2.cvtColor(lab, cv2.COLOR_LAB2RGB), 0, 1) * 255


def overlay(m):
    n = len(photo)
    c = cv2.resize(tint(m), (n, n), interpolation=cv2.INTER_NEAREST)
    return (c * (0.50 + 0.80 * gray[..., None])).clip(0, 255).astype(np.uint8)


def plate(cv, cam, z, shift, texture, edge):
    s = SIDE / 2
    xy, _, _ = cam(np.array([[-s + shift, s, z], [s + shift, s, z], [s + shift, -s, z], [-s + shift, -s, z]]))
    n = len(texture)
    T = cv2.getPerspectiveTransform(np.float32([[0, 0], [n, 0], [n, n], [0, n]]), np.float32(xy))
    img = np.array(cv.img)
    cv2.warpPerspective(texture, T, (img.shape[1], img.shape[0]), img, cv2.INTER_AREA, cv2.BORDER_TRANSPARENT)
    cv.img = Image.fromarray(img)
    cv.d = ImageDraw.Draw(cv.img, "RGBA")
    cv.d.line([tuple(p) for p in (*xy, xy[0])], fill=rgb(edge), width=3)
    return xy


def frame(n):
    k, t = n // STEP, ease((n % STEP - (STEP - MOVE)) / MOVE)
    nxt = (k + 1) % L
    out = np.zeros(L)
    out[k], out[nxt] = 1 - t, t
    cv = Canvas()
    cam = Camera(yaw=0.62, pitch=0.50, dist=9, zoom=1.02, center=(150, 190))
    top = GAP * L / 2
    for l in range(L - 1, -1, -1):
        xy = plate(cv, cam, top - GAP * (l + 1), 0.95 * out[l], overlay(maps[l]), (14, 20, 32) if out[l] < 0.5 else FG)
    plate(cv, cam, top + 0.12, 0, photo, FG)
    x, y, s = PANEL
    big = Image.fromarray(overlay(maps[k] * (1 - t) + maps[nxt] * t)).resize((s * SS, s * SS), Image.LANCZOS)
    cv.img.paste(big, (x * SS, y * SS))
    now = k if t < 0.5 else nxt
    cv.text((x + s / 2, y - 22), f"layer {now + 1} of {L}", 22, FG, "Semibold", "mm")
    cv.text((x + s / 2, y + s + 24), "PCA of the attention output", 20, MUTED, "Medium", "mm")
    cv.text((x + s / 2, y + s + 50), f"3 components: {100 * variance[now]:.0f}% of variance", 20, MUTED, "Medium", "mm")
    return cv.finish()


if __name__ == "__main__":
    save(render(frame, L * STEP), "clip-layers.webp", 18, 74, start=7 * STEP)
