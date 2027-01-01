"""README banner: name, role and a small figure of a generative flow, for dark and light pages.

The figure is computed, not drawn. Noise x0 ~ N(0, 1) and data x1 from a two-mode mixture are joined by
x_t = cos(pi t / 2) x0 + sin(pi t / 2) x1, and for a mixture the velocity of this flow has a closed form.
The paths follow it from evenly spaced quantiles of the noise, so they crowd where the density is high.
The curves at the two ends are the densities of the noise and of the data.
Text is stored as outlines (TeX Gyre Pagella and Lato) because GitHub loads no fonts inside an SVG image.
"""
from pathlib import Path

import numpy as np
from matplotlib.font_manager import FontProperties
from matplotlib.textpath import TextPath
from matplotlib.transforms import Affine2D
from scipy.integrate import solve_ivp
from scipy.special import ndtri

OUT = Path(__file__).resolve().parent.parent
THEMES = {
    "dark": dict(name="#f0f6fc", role="#9198a1", path="#526b89", density="#7890ae"),
    "light": dict(name="#1f2328", role="#59636e", path="#829bb6", density="#4d6d90"),
}
W, H, MID = 1280, 200, 100
TEXT = 530               # width of both lines of text
TOP, BASE = 46.5, 153.5  # cap height of the name and baseline of the role: the outer paths start on these lines
LEFT, AMP = 830, 84      # left edge of the figure, and length of a density of 1
MASS, MEAN, STD = np.array([7, 5]) / 12, np.array([-0.95, 1.33]), np.array([0.33, 0.31])

# On a phone the banner is about 350 px wide, so the text grows and the figure shrinks to keep the role readable.
PHONE = (f"@media(max-width:520px){{#text{{transform-origin:0 {MID}px;transform:scale(1.42)}}"
         f"#figure{{transform-origin:{W}px {MID}px;transform:scale(.86)}}}}")


def outline(text, family, baseline):
    """Text as SVG path data, flush left and scaled to the common width."""
    path = TextPath((0, 0), text, size=100, prop=FontProperties(family=family))
    box = path.get_extents()
    k = TEXT / box.width
    path = path.transformed(Affine2D().translate(-box.x0, 0).scale(k, -k).translate(1, baseline))
    return "".join("Z" if code == path.CLOSEPOLY else "MLQC"[code - 1] + " ".join(f"{v:.2f}" for v in points)
                   for points, code in path.iter_segments(simplify=False))


def curve(x, y):
    """Smooth path through the given points, as cubic Bezier segments."""
    p = np.stack(np.broadcast_arrays(x, y), 1)
    d = np.gradient(p, axis=0, edge_order=2) / 3
    segments = np.hstack([p[:-1] + d[:-1], p[1:] - d[1:], p[1:]])
    return "M{:.2f} {:.2f}".format(*p[0]) + "".join("C" + " ".join(f"{v:.2f}" for v in s) for s in segments)


def velocity(t, x):
    """E[dx_t/dt | x_t = x], exact for a Gaussian mixture."""
    a, b = np.cos(np.pi * t / 2), np.sin(np.pi * t / 2)
    var, dev = a**2 + (b * STD) ** 2, x[:, None] - b * MEAN
    weight = MASS * np.exp(-dev**2 / (2 * var)) / np.sqrt(var)
    v = a * MEAN + a * b * (STD**2 - 1) * dev / var
    return np.pi / 2 * (weight * v).sum(1) / weight.sum(1)


def gaussian(x, mean=0.0, std=1.0):
    return np.exp(-(((x - mean) / std) ** 2) / 2) / (std * np.sqrt(2 * np.pi))


start = ndtri((np.arange(12) + 0.5) / 12)
t = np.linspace(0, 1, 33)
paths = solve_ivp(velocity, (0, 1), start, t_eval=t, rtol=1e-8, atol=1e-8).y
grid = np.linspace(-2.75, 2.75, 67)
noise, data = gaussian(grid), (MASS * gaussian(grid[:, None], MEAN, STD)).sum(1)

scale = (BASE - TOP) / 2 / start[-1]
y = MID - scale * grid
x0, x1 = LEFT + 1 + AMP * noise.max(), W - 1 - AMP * data.max()
ends = [(x0, curve(x0 - AMP * noise, y)), (x1, curve(x1 + AMP * data, y))]
edges = "".join(d for _, d in ends)
areas = "".join(f"{d}H{x:.2f}V{y[0]:.2f}Z" for x, d in ends)
lines = "".join(curve(x0 + (x1 - x0) * t, MID - scale * p) for p in paths)
name = outline("Iliass Khoutaibi", ["TeX Gyre Pagella", "DejaVu Serif"], 99.7)
role = outline("Research Scientist Intern, Meta FAIR", ["Lato", "DejaVu Sans"], BASE)

# Without preserveAspectRatio="none", browsers letterbox the image by up to 3 px and the text leaves the margin.
ROOT = (f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}"'
        ' preserveAspectRatio="none" role="img">')
for theme, c in THEMES.items():
    svg = f"""{ROOT}
<title>Iliass Khoutaibi, Research Scientist Intern, Meta FAIR</title>
<style>{PHONE}</style>
<g id="text">
<path fill="{c['name']}" d="{name}"/>
<path fill="{c['role']}" d="{role}"/>
</g>
<g id="figure" fill="none">
<path fill="{c['density']}" fill-opacity="0.14" d="{areas}"/>
<path stroke="{c['path']}" stroke-width="1.6" d="{lines}"/>
<path stroke="{c['density']}" stroke-width="2" stroke-linecap="round" d="{edges}"/>
</g>
</svg>
"""
    (OUT / f"banner-{theme}.svg").write_text(svg)
    print(f"banner-{theme}.svg: {len(svg) / 1024:.0f} KB")
