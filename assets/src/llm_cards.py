"""Figures for the language-model projects: Zork agent, constrained decoding, FlashAttention and KV cache.

Standard library only. Each tile is a 640x400 SVG whose markup is a complete static figure. Where motion explains the
algorithm it is added in CSS, for readers who have not asked for reduced motion. Amber marks what is active.
"""
from html import escape
from math import hypot, log2
from pathlib import Path

OUT = Path(__file__).resolve().parent.parent

TILE, PANEL, LINE, EDGE = "#0c111b", "#121a28", "#2c374a", "#53617a"
FG, MUTED = "#ecf1f8", "#98a3b3"
BLUE, TEAL, AMBER = "#3987e5", "#2bb6c4", "#f2b24a"
SANS = '-apple-system,"Segoe UI",Helvetica,Arial,sans-serif'
MONO = "ui-monospace,SFMono-Regular,Menlo,Consolas,monospace"
MID, RIGHT = dict(text_anchor="middle"), dict(text_anchor="end")


# ---------------------------------------------------------------- helpers

def num(v):
    return f"{v:.2f}".rstrip("0").rstrip(".") if isinstance(v, float) else str(v)


def el(tag, *inner, **attrs):
    """One SVG element. `cls` becomes class, underscores become hyphens, None is dropped."""
    a = "".join(f' {"class" if k == "cls" else k.replace("_", "-")}="{num(v)}"'
                for k, v in attrs.items() if v is not None)
    return f"<{tag}{a}>{''.join(inner)}</{tag}>" if inner else f"<{tag}{a}/>"


def text(x, y, s, size=18, fill=FG, **attrs):
    return el("text", escape(s, quote=False), x=x, y=y, font_size=size, fill=fill, **attrs)


def path(points):
    return "M" + "L".join(f"{num(float(x))} {num(float(y))}" for x, y in points)


def line(d, color=LINE, width=1.5, **attrs):
    return el("path", d=d, fill="none", stroke=color, stroke_width=width, **attrs)


def block(x, y, w, h, stroke=LINE, fill=PANEL, rx=8):
    return el("rect", x=x, y=y, width=w, height=h, rx=rx, fill=fill, stroke=stroke, stroke_width=1.5)


def circle(x, y, r, fill="none", stroke=None, width=1.5):
    return el("circle", cx=x, cy=y, r=r, fill=fill, stroke=stroke, stroke_width=width if stroke else None)


def arrow(x0, y0, x1, y1, color=EDGE):
    n = hypot(x1 - x0, y1 - y0)
    u, v = (x1 - x0) / n, (y1 - y0) / n
    x, y = x1 - 9 * u, y1 - 9 * v
    head = [(x1, y1), (x - 4.5 * v, y + 4.5 * u), (x + 4.5 * v, y - 4.5 * u)]
    return line(path([(x0, y0), (x, y)]), color, 2) + el("path", d=path(head) + "z", fill=color)


def legend(*items):
    """Dots and labels along the bottom edge, given as (x, colour, label)."""
    return "".join(circle(x + 7, 375, 6.5, color) + text(x + 21, 381.5, label, 19, MUTED) for x, color, label in items)


class Tile:
    """An SVG and the keyframes that animate it. A loop builds up, holds, and clears just before it restarts;
    `start` is the moment shown first, so that the figure is not empty when the page opens."""

    def __init__(self, name, title, seconds=14, start=0.0):
        self.name, self.title, self.seconds, self.start = name, title, seconds, start
        self.defs, self.body, self.keys = [], [], {}

    def add(self, *markup):
        self.body += markup

    def move(self, rest, *stops):
        """Class that plays (seconds, css) keyframes, starting and ending at `rest`."""
        stops = [(0, rest), *stops, (self.seconds, rest)]
        css = "".join(f"{num(100 * t / self.seconds)}%{{{s}}}" for t, s in stops)
        return self.keys.setdefault(css, f"k{len(self.keys)}")

    def turn(self, off, on, *spans, d=0.4):
        """Class that switches from css `off` to `on` for each (from, until) span. None means until the loop clears."""
        stops = []
        for a, b in spans:
            b = self.seconds - 0.2 if b is None else b
            stops += [(a, off), (a + d, on), (b - d, on), (b, off)]
        return self.move(off, *stops)

    def show(self, *spans, d=0.4):
        return self.turn("opacity:0", "opacity:1", *spans, d=d)

    def save(self):
        play = f"{num(self.seconds)}s ease-in-out {num(-float(self.start))}s infinite"
        motion = "".join(f".{k}{{animation:{k} {play}}}@keyframes {k}{{{css}}}" for css, k in self.keys.items())
        style = f"svg{{font-family:{SANS}}}.m{{font-family:{MONO}}}.b{{font-weight:600}}"
        style += f"@media (prefers-reduced-motion:no-preference){{{motion}}}" if motion else ""
        svg = "\n".join(filter(None, [
            '<svg xmlns="http://www.w3.org/2000/svg" width="640" height="400" viewBox="0 0 640 400" role="img">',
            f"<title>{escape(self.title)}</title>", f"<style>{style}</style>", self.defs and el("defs", *self.defs),
            f'<rect width="640" height="400" rx="16" fill="{TILE}"/>', *self.body, "</svg>\n"]))
        (OUT / f"{self.name}.svg").write_text(svg, encoding="utf-8")
        print(f"{self.name}.svg: {len(svg) / 1000:.1f} kB, {len(self.keys)} keyframe rules")


# ---------------------------------------------------------------- Zork agent

def zork():
    """Two turns of a ReAct loop. The game sits behind an MCP server, as in the Agentic Zork project."""
    t = Tile("zork", "A ReAct agent playing Zork I: each observation leads to a reasoning step and a tool call, "
                     "which the environment answers", start=10)
    # when each stage begins: observation, reasoning step, tool call, environment, and again
    clock = [.2, 1.8, 3.3, 4.8, 6.1, 7.7, 9.2, 10.7, 11.8, 13.8]
    observations = [["West of House. There is", "a small mailbox here."],
                    ["Opening the small mailbox", "reveals a leaflet."], ["WELCOME TO ZORK!"]]
    thoughts = [["Look inside", "the mailbox."], ["Read the", "leaflet."]]
    commands = ["open mailbox", "read leaflet"]
    static = lambda k: None if k == 1 else 0  # opacity without motion: the second turn is shown

    for x, name in ((22, "LLM agent"), (468, "Environment")):
        t.add(block(x, 28, 150, 304, fill="none"), text(x + 75, 57, name, 19, cls="b", **MID))
    stages = (lambda c: arrow(477, 278, 164, 278, c) + block(31, 246, 132, 64, c),
              lambda c: arrow(97, 244, 97, 212, c) + block(31, 74, 132, 136, c),
              lambda c: arrow(163, 142, 476, 142, c) + block(477, 74, 132, 136, c),
              lambda c: arrow(543, 212, 543, 244, c) + block(477, 246, 132, 64, c))
    for stage, draw in enumerate(stages):  # in grey, and again in amber for the time it is active
        active = t.show(*((clock[k], clock[k + 1] + .2) for k in range(stage, 9, 4)))
        t.add(draw(EDGE), el("g", draw(AMBER), cls=active, opacity=0))
    t.add(text(97, 102, "reasoning step", 17, MUTED, **MID), text(97, 284.5, "context", 19, **MID),
          text(543, 138, "MCP server", 19, **MID), text(543, 164, "play_action", 16.5, MUTED, cls="m", **MID),
          text(543, 284.5, "Zork I", 19, **MID),
          text(320, 98, "tool call", 18, MUTED, **MID), text(320, 266, "observation", 18, MUTED, **MID))

    for k, observation in enumerate(observations):
        during = t.show((clock[4 * k], clock[4 * k + 4] if k < 2 else None))
        words = (text(320, 304 + 25 * i, s, 19, **MID) for i, s in enumerate(observation))
        t.add(el("g", *words, cls=during, opacity=static(k)),
              text(320, 198, f"step {k + 1}", 18, MUTED, cls=during, opacity=static(k), **MID))
    for k, (thought, command) in enumerate(zip(thoughts, commands)):
        thinking, calling = (t.show((clock[4 * k + i], clock[4 * k + 4])) for i in (1, 2))
        words = (text(97, 145 + 27 * i, s, 20, **MID) for i, s in enumerate(thought))
        t.add(el("g", *words, cls=thinking, opacity=static(k)),
              text(320, 128, f'play_action("{command}")', 16.5, cls="m " + calling, opacity=static(k), **MID))
    t.add(text(22, 381.5, "ReAct loop, game exposed through MCP tools", 19, MUTED))
    t.save()


# -------------------------------------------------------- constrained decoding

def decoding():
    """A regex compiled to a token-level FSM masks the logits. The output is split into its real GPT-2 tokens;
    the alternatives are GPT-2 tokens that the pattern rejects in that state."""
    t = Tile("decoding", "Constrained decoding: a finite state machine compiled from a regular expression masks every "
                         "token that would break the format", start=11.5)
    steps = [('{"', ["Sure", "The", '{"', "["]), ("year", ["name", "year", "date", "}"]),
             ('":', ['":', "is", '",', '"}']), (" 1977", ['"', "null", " 1977", "the"]),
             ("}", [",", "}", '"}', "AD"])]
    x0, dx, rail, first, step = 120, 95, 236, .2, 2.1
    for y, name in ((45, "regex"), (138, "next token"), (rail + 6, "state"), (309, "output")):
        t.add(text(22, y, name, 18, MUTED))
    t.add(text(x0 - 17, 45, r'\{"year": [0-9]{4}\}', 19, cls="m"))

    for k, (good, options) in enumerate(steps):
        t0, x = first + k * step, x0 + dx * k
        cx, masked = x + dx / 2, t.show((t0 + .8, None))
        for r, token in enumerate(options):
            y = 66 + 33 * r
            word = text(cx, y + 20, token.strip(), 18, cls="m", **MID)
            t.add(block(cx - 41, y, 82, 28, rx=5))
            if token == good:
                t.add(el("g", word, cls=t.show((t0, None))),
                      el("g", block(cx - 41, y, 82, 28, TEAL, "#155e68", 5), word, cls=masked))
            else:
                w = 10.8 * len(token) + 12
                fade = t.move("opacity:0", (t0, "opacity:0"), (t0 + .4, "opacity:1"), (t0 + .8, "opacity:1"),
                              (t0 + 1.2, "opacity:.66"), (13.4, "opacity:.66"), (13.8, "opacity:0"))
                t.add(el("g", word, cls=fade, opacity=.66),
                      line(f"M{num(cx - w / 2)} {y + 14}h{num(w)}", MUTED, cls=masked))
        link = (x + 17, rail, x + dx - (22 if k == 4 else 18), rail)
        t.add(arrow(*link), el("g", arrow(*link, TEAL), cls=t.show((t0 + 1.4, None))))

    for k in range(6):
        x, since = x0 + dx * k, first + k * step - .2
        label = lambda color, **kw: text(x, rail + 6, f"q{k}", 17, color, **MID, **kw)
        current = t.show((since, since + step + .4 if k < 5 else None))
        t.add(circle(x, rail, 21, stroke=MUTED) if k == 5 else "", circle(x, rail, 17, PANEL, MUTED), label(MUTED),
              el("g", circle(x, rail, 17.5, AMBER), label(TILE, cls="b"), cls=current, opacity=None if k == 5 else 0))

    written = [t.turn("fill-opacity:0", "fill-opacity:1", (first + k * step + 1.6, None)) for k in range(5)]
    output = (el("tspan", escape(good, quote=False), cls=cls) for (good, _), cls in zip(steps, written))
    t.add(block(x0 - 17, 279, 515, 47), el("text", *output, x=x0, y=311, font_size=25, fill=FG, cls="m"),
          el("g", line("M525 303l6 6l11-13", TEAL, 2.5), text(552, 309, "valid", 18, MUTED),
             cls=t.show((first + 5 * step, None))),
          legend((22, AMBER, "current state"), (180, TEAL, "allowed"), (290, EDGE, "masked (logit = \u2212\u221e)")))
    t.save()


# ------------------------------------------------------------ FlashAttention

def flash_attention():
    """Forward pass of FlashAttention-2: the outer loop runs over query blocks, the inner loop over key and value
    blocks, and a running softmax accumulates each output block, so the full matrix is never stored."""
    t = Tile("flash-attention", "FlashAttention: the attention matrix is computed tile by tile, with a single tile "
                                "in SRAM at a time", start=8.05)
    unit, n, gap, thick, lift = 54, 4, .10, .28, .62  # pixels per tile; the other lengths are in tiles
    first, step = .2, .75
    colors = {"wait": ("#212d40", "#192334", "#131b29", "#3a4962"),  # top, left and right faces, then edges
              "done": ("#3273c4", "#255691", "#1b406d", "#5f9be3"),
              "live": (AMBER, "#c08a30", "#93671f", "#ffd894")}

    def iso(a, b, z=0.0):
        """Isometric view: a runs to the lower right (keys), b to the lower left (queries), z straight up."""
        return 334 + (a - b) * unit * .866, 90 + ((a + b) * .5 - z) * unit

    def solid(w, h):
        """Define a w by h block with its back corner at the origin, once per state. Returns the name to place it by."""
        name, (x, y) = f"b{len(t.defs)}", iso(0, 0)
        faces = (((0, h, thick), (w, h, thick), (w, h, 0), (0, h, 0)),
                 ((w, 0, thick), (w, h, thick), (w, h, 0), (w, 0, 0)),
                 ((0, 0, thick), (w, 0, thick), (w, h, thick), (0, h, thick)))
        outlines = [path((u - x, v - y) for u, v in (iso(*p) for p in face)) + "z" for face in faces]
        for state, (top, left, right, edge) in colors.items():
            painted = (el("path", d=d, fill=fill) for d, fill in zip(outlines, (left, right, top)))
            t.defs.append(el("g", *painted, id=name + state, stroke=edge, stroke_linejoin="round"))
        return name

    def put(shape, a, b, live, done=None, static=None, **attrs):
        """A block that is amber in the `live` spans and blue from `done` on. `static` is its state without motion."""
        x, y = iso(a, b)

        def use(state, **kw):
            shown = state in ("wait", static)
            return el("use", href=f"#{shape}{state}", x=x, y=y, opacity=None if shown else 0, **kw)

        return el("g", use("wait"), use("done", cls=t.show((done, None), d=.1)) if done else "",
                  use("live", cls=t.show(*live, d=.18)), **attrs)

    side = 1 - gap
    tile, flat, tall = solid(side, side), solid(side, .4), solid(.4, side)
    span = lambda k, m=1: (first + k * step, first + (k + m) * step)
    up = num(-lift * unit)
    low, high = "transform:none", f"transform:translateY({up}px)"

    for i in range(n):  # output blocks, behind the matrix
        a, b = span(i * n, n)
        t.add(put(tall, -.86, i + gap / 2, [(a, b)], b - .2, "live" if i == n - 1 else "done"))
    for i in range(n):
        for j in range(n):
            (t0, t1), a, b, last = span(i * n + j), j + gap / 2, i + gap / 2, i == j == n - 1
            front = (a, b + side), (a + side, b + side), (a + side, b)
            footprint = path(iso(*p) for p in ((a, b), *front)) + "z"
            guides = "".join(path((iso(*p), iso(*p, lift))) for p in front)
            rise = t.move(low, (t0, low), (t0 + .22, high), (t1 - .25, high), (t1, low))
            t.add(line(footprint, width=1),
                  line(guides, AMBER, 1, cls=t.show((t0, t1), d=.18), opacity=None if last else 0),
                  put(tile, a, b, [(t0, t1)], t0 + .2, "live" if last else "done", cls=rise,
                      transform=f"translate(0 {up})" if last else None))
    for k in range(n):  # key and query blocks, in front of it
        static = "live" if k == n - 1 else None
        t.add(put(flat, k + gap / 2, n + .34, [span(i * n + k) for i in range(n)], static=static),
              put(tall, n + .34, k + gap / 2, [span(k * n, n)], static=static))

    labels = (("keys", 2, n + 1.32, 24, FG), ("inner loop", 2, n + 1.76, 20, MUTED),
              ("attention matrix", 2, -1.66, 24, FG), ("queries", n + 1.32, 2, 24, FG),
              ("outer loop", n + 1.76, 2, 20, MUTED), ("output", -1.5, 2, 24, FG))
    for word, a, b, size, color in labels:  # laid flat, along the side they name
        (x, y), axes = iso(a, b), ".866 .5 -.866 .5" if a == 2 else ".866 -.5 .866 .5"
        t.add(text(0, 0, word, size, color, transform=f"matrix({axes} {num(x)} {num(y)})", **MID))
    t.add(legend((22, AMBER, "in SRAM"), (134, colors["done"][0], "processed")))
    t.save()


# ------------------------------------------------------------------ KV cache

def kv_cache():
    """Milliseconds for one generation step of GPT-2, measured by kv_cache/benchmark.py in
    github.com/KHOUTAIBI/LLM-kv-cache-LoRA-efficiency: a forward pass over the whole context without a cache,
    or over the newest token alone when the keys and values of the earlier tokens are cached."""
    context = [64, 128, 256, 512, 1024, 1536]
    plain = [9.51, 5.92, 6.25, 22.25, 77.27, 143.55]
    cached = [6.57, 7.66, 7.58, 7.41, 14.88, 12.14]
    speedup = [a / b for a, b in zip(plain, cached)]
    warm = "#d95926"  # checked against BLUE for colour-vision deficiency on this background
    t = Tile("kv-cache", "Time per generated token with GPT-2 by context length. At 1,536 tokens it takes 143.6 ms "
                         "without a cache and 12.1 ms with a KV cache, 11.8 times faster. Up to 256 tokens there is "
                         "no clear gain.")
    X = lambda tokens: 175 + 418 * (log2(tokens) - 6) / (log2(1536) - 6)
    Y = lambda ms: 238 - 1.36 * ms
    hollow = lambda x, y: circle(x, y, 6, TILE, warm, 2.5)  # keeps both series visible where the timings coincide
    solid = lambda x, y: circle(x, y, 4.5, BLUE)

    for i, s in enumerate(("time per", "generated", "token (ms)")):
        t.add(text(22, Y(150) + 6 + 22 * i, s, 18))
    for v in (0, 50, 100, 150):
        y = num(Y(v))
        gap = f"H494M593 {y}" if v == 50 else ""  # room for the speedup, between the curve and the bracket
        t.add(line(f"M154 {y}{gap}H618", LINE if v else EDGE), text(145, Y(v) + 6, str(v), 17, MUTED, **RIGHT))
    curves = [[(X(c), Y(ms)) for c, ms in zip(context, series)] for series in (plain, cached)]
    t.add(*(line(path(p), color, 2.5, stroke_linejoin="round") for p, color in zip(curves, (warm, BLUE))),
          *(hollow(*p) for p in curves[0]), *(solid(*p) for p in curves[1]))
    x, top, bottom = X(1536), num(Y(plain[-1]) + 12), num(Y(cached[-1]) - 10)
    t.add(text(X(1024) - 16, Y(77.27) - 2, "no cache", 18, **RIGHT),
          text(X(1024) + 4, Y(14.88) - 10, "KV cache", 18, **RIGHT),
          line(f"M{num(x)} {top}V{bottom}M{num(x - 4)} {top}h8M{num(x - 4)} {bottom}h8", MUTED),
          text(x - 10, Y(40), "11.8x", 24, cls="b", **RIGHT))

    # the measured numbers, set under their points
    t.add(text(22, 263, "context (tokens)", 16.5, MUTED), line("M22 273H618M22 353H618"),
          *(text(X(c), 263, f"{c:,}", 17, MUTED, **MID) for c in context))
    rows = ((295, "no cache", plain, hollow), (319, "KV cache", cached, solid), (343, "speedup", speedup, None))
    for y, name, values, mark in rows:
        t.add(text(44 if mark else 22, y, name, 17), mark(29, y - 6) if mark else "")
        for c, v in zip(context, values):
            value = f"{v + 1e-9:.1f}" + ("" if mark else "x")  # the small offset rounds halves up
            t.add(text(X(c), y, value, 17, cls=None if mark or c < 1536 else "b", **MID))
    t.add(text(22, 381.5, "GPT-2, 86.8M parameters, CUDA, mean of 5 runs, log x-axis", 17, MUTED))
    t.save()


if __name__ == "__main__":
    for figure in (zork, decoding, flash_attention, kv_cache):
        figure()
