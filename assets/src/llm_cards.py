"""Figures for the language-model projects: Zork agent, constrained decoding, FlashAttention and KV cache.

Standard library only. Each tile is a 640x400 SVG whose markup is a complete static figure. Where motion explains the
algorithm it is added in CSS, for readers who have not asked for reduced motion. Amber marks what is active.
"""
from html import escape
from math import cos, hypot, pi, sin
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

class Iso:
    """Isometric view: a runs to the lower right, b to the lower left, z straight up."""

    def __init__(self, x, y, unit):
        self.x, self.y, self.u = x, y, unit

    def __call__(self, a, b, z=0.0):
        return self.x + (a - b) * self.u * 0.866, self.y + ((a + b) * 0.5 - z) * self.u

    def face(self, points, fill, **attrs):
        return el("path", d=path([self(*p) for p in points]) + "z", fill=fill, **attrs)

    def box(self, a0, a1, b0, b1, z0, z1, top, left, right):
        """The three faces of a block that can be seen from here."""
        return (self.face([(a0, b1, z1), (a1, b1, z1), (a1, b1, z0), (a0, b1, z0)], left)
                + self.face([(a1, b0, z1), (a1, b1, z1), (a1, b1, z0), (a1, b0, z0)], right)
                + self.face([(a0, b0, z1), (a1, b0, z1), (a1, b1, z1), (a0, b1, z1)], top))


def zork_house():
    """Two illustrated decisions per location. Commands are scripted, not an autonomous run."""
    t = Tile("zork-house", "An agent selects actions outside the white house and later in the living room. "
             "It takes a leaflet from the mailbox and puts a jewelled egg in the trophy case.",
             seconds=14, start=2.1)

    # The agent stays in place while the scene and candidate actions change.
    t.add(text(98, 54, "LLM agent", 26, cls="b"),
          line("M58 25V16", TEAL, 3), circle(58, 15, 4, TEAL),
          block(27, 35, 62, 16, BLUE, BLUE, 5),
          block(32, 24, 52, 39, "#a9c7eb", "#bcd8f7", 12),
          block(37, 30, 42, 26, TILE, TILE, 9))
    eyes = t.move("transform:translateY(0px)", *[
        (at + dt, f"transform:translateY({dy}px)")
        for at, row in ((0, 0), (3.3, 1), (6.8, 2), (10.0, 1))
        for dt, dy in ((.1, 0), (.44, 3), (.8, 3*(row-1)), (2.85, 3*(row-1)), (3.1, 0))])
    t.add(el("g", *(el("rect", x=x, y=37, width=6, height=12, rx=3, fill="#7be2e4")
                    for x in (48, 63)), cls=eyes))
    t.add(text(29, 101, "Valid actions", 20, MUTED), line("M29 282H290"))

    # Selected examples from the valid action list. Each action precedes its effect.
    turns = [
        (0, 3.45, ("open mailbox", "north", "west"), 0, "A leaflet appears."),
        (3.45, 6.85, ("north", "take leaflet", "close mailbox"), 1, "Leaflet taken."),
        (6.85, 10.05, ("take sword", "east", "open case"), 2, "Trophy case open."),
        (10.05, 13.95, ("close case", "put egg in case", "take lantern"), 1, "Treasure stored.  +5"),
    ]
    for start, end, actions, selected, response in turns:
        rows = []
        for i, action in enumerate(actions):
            y = 133 + 54*i
            rows += [block(28, y-21, 262, 43), text(62, y+7, action, 21, MUTED, cls="m")]
            if i == selected:
                select = t.show((start + .55, end), d=.2)
                rows.append(el("g", block(28, y-21, 262, 43, AMBER, "#2c241b"),
                               el("path", d=f"M41 {y-7}l10 7-10 7z", fill=AMBER),
                               text(62, y+7, action, 21, AMBER, cls="m"),
                               arrow(297, y, 324, y, AMBER), cls=select, opacity=1))
        rows += [text(29, 315, "Observation", 19, MUTED),
                 text(29, 350, response, 22, TEAL,
                      cls="b " + t.show((start + (2 if selected == 1 else 1.65), end), d=.2))]
        t.add(el("g", *rows, cls=t.show((start, end), d=.14), opacity=int(start == 3.45)))

    # Crossfade between two excerpts, omitting travel and the earlier pickup of the egg.
    for draw, show in ((_mailbox, True), (_trophy_case, False)):
        first = len(t.body)
        draw(t)
        a, b = ("opacity:1", "opacity:0") if show else ("opacity:0", "opacity:1")
        fade = t.move(a, (6.62, a), (7.02, b), (13.65, b))
        t.body[first:] = [el("g", *t.body[first:], cls=fade, opacity=int(show))]
    t.save()


def _mailbox(t):
    t.add(text(474, 52, "West of House", 24, cls="b", **MID))
    opened, taken, closed = 1.12, 4.45, 6.98

    # Original isometric illustration of the location.
    s = Iso(474, 110, 27)
    t.add(s.box(0, 6, 0, 6, -.45, 0, "#163540", "#10262e", "#0c1c23"))
    for a, b in ((.5, 3.2), (.7, 5.5), (2.5, 5.4), (3.5, 4.3), (5.5, 3.5), (4.2, 5.3), (3.0, 3.7), (5.5, 5.5), (.4, 1.6)):
        px, py = s(a, b)
        t.add(el("path", d=f"M{num(px - 3)} {num(py - 4)}l3 4l3-5", fill="none", stroke="#2c6a72", stroke_width=1.5))
    wall, side, roof = "#eef3fa", "#b4c0d2", "#4d5f7e"
    t.add(s.box(4.35, 4.8, 1.25, 1.6, 2.2, 3.75, "#e0825a", "#c9633a", "#8f4427"),  # chimney
          s.box(1.5, 5.3, .7, 2.9, 0, 1.9, wall, wall, side),
          s.face([(5.3, .7, 1.9), (5.3, 2.9, 1.9), (5.3, 1.8, 3.0)], side),
          s.face([(1.25, 3.15, 1.72), (5.55, 3.15, 1.72), (5.55, 1.8, 3.12), (1.25, 1.8, 3.12)], roof),
          s.face([(5.55, 3.15, 1.72), (5.55, 1.8, 3.12), (5.55, 1.8, 2.94), (5.55, 2.98, 1.72)], "#364560"))

    def front(a0, a1, z0, z1, c, b=2.9):
        return s.face([(a0, b, z1), (a1, b, z1), (a1, b, z0), (a0, b, z0)], c)

    t.add(front(1.85, 2.5, .62, 1.28, "#37507a"), front(4.3, 4.95, .62, 1.28, "#37507a"), front(2.95, 3.85, 0, 1.42, "#2d3b54"),
          *(front(2.78, 4.02, z, z + .2, "#c98f43") for z in (.2, .6, 1.0)),
          s.face([(5.3, 1.45, 1.28), (5.3, 2.15, 1.28), (5.3, 2.15, .62), (5.3, 1.45, .62)], "#2c4064"))

    # Extrude the mailbox arch along b. The door pivots around its bottom edge.
    a0, a1, b0, b1, z0, zc, rad = .85, 2.05, 3.9, 5.6, 1.0, 1.62, .6
    arch = [(a0, z0)] + [((a0 + a1) / 2 - rad * cos(pi * i / 8), zc + rad * sin(pi * i / 8)) for i in range(9)] + [(a1, z0)]
    t.add(s.box(1.32, 1.58, 4.6, 4.86, 0, z0, "#8796ad", "#74839b", "#4f5d75"))
    shades = ["#7db4f3", "#7db4f3", "#71a7ee", "#639be2", "#568ed6",
              "#4981ca", "#3c74be", "#3167b0", "#255ca4", "#1f559c"]
    for blue, p, q in zip(shades, arch, arch[1:]):
        t.add(s.face([(p[0], b0, p[1]), (q[0], b0, q[1]), (q[0], b1, q[1]), (p[0], b1, p[1])],
                     blue, stroke=blue, stroke_width=.5))
    t.add(s.face([(a, b1, z) for a, z in arch], "#0a1422"))
    t.add(s.box(a1, a1 + .07, 4.3, 4.42, 1.5, 2.55, "#ffb18d", "#e86934", "#e86934"),
          s.box(a1, a1 + .07, 4.3, 4.85, 2.25, 2.62, "#ffb18d", "#e86934", "#cf5526"))
    paper = s.face([(1.12, 5.1, z0 + .05), (1.78, 5.1, z0 + .05), (1.78, 6.15, z0 + .05), (1.12, 6.15, z0 + .05)], "#fff3d6")
    hx, hy = s((a0 + a1) / 2, b1, z0)

    def swing(deg):
        """Affine map that turns the door about its hinge, as seen in this projection."""
        phi = deg * pi / 180
        # Fix the projected horizontal axis (.866, .5) while rotating the vertical.
        c, d = .866 * sin(phi), cos(phi) - .5 * sin(phi)
        a, b = 1 - c * .5 / .866, (1 - d) * .5 / .866
        dx, dy = hx - a * hx - c * hy, hy - b * hx - d * hy
        return f"matrix({a:.4f},{b:.4f},{c:.4f},{d:.4f},{dx:.2f},{dy:.2f})"

    # Sample the projected hinge at regular angular intervals.
    rotations = [(at + .12 * i, f"transform:{swing(abs(start - 18 * i))}")
                 for at, start in ((opened, 0), (closed, 90)) for i in range(6)]
    door = t.move(f"transform:{swing(0)}", *rotations)
    t.add(el("g", s.face([(a, b1, z) for a, z in arch], "#5b9fee", stroke="#a9cdf8", stroke_width=1),
             cls=door, transform=swing(90)),
          el("g", paper, cls=t.show((opened + .4, taken + .15), d=.15), opacity=0))

    # The paper moves from the open box into the inventory.
    t.add(block(341, 299, 264, 63), text(359, 338, "Inventory", 19, MUTED))
    empty = t.move("opacity:1", (taken, "opacity:1"), (taken + .2, "opacity:0"),
                   (6.98, "opacity:0"), (7.3, "opacity:1"))
    t.add(text(537, 338, "empty", 19, MUTED, cls=empty, opacity=0, **MID))
    slip = el("rect", x=-13, y=-17, width=26, height=34, rx=2, fill="#fff3d6")
    slip += line("M-8 -9H8", "#bd8138", 3) + line("M-8 -2H8M-8 4H8M-8 10H3", "#c5ae86", 2)
    origin = f"opacity:0;transform:translate({num(hx)}px,{num(hy)}px) rotate(-30deg) scale(.5)"
    end = "transform:translate(482px,330px) rotate(-7deg) scale(1)"
    lift = t.move(origin, (taken, origin), (taken + .33, "opacity:1;transform:translate(360px,261px) rotate(-18deg) scale(.8)"),
                  (taken + .75, "opacity:1;" + end), (6.98, "opacity:1;" + end), (7.3, "opacity:0;" + end))
    t.add(el("g", slip, cls=lift, transform="translate(482 330) rotate(-7)"),
          text(512, 338, "leaflet", 20, FG, cls=t.show((taken + .45, 7.3), d=.3)))


def _trophy_case(t):
    """Isometric cutaway. The case door turns about its left vertical edge."""
    s = Iso(474, 150, 26)
    t.add(text(474, 52, "Living Room", 24, cls="b", **MID),
          s.box(0, 6, 0, 6, -.35, 0, "#aa7752", "#734931", "#503421"))
    for j in range(1, 8):
        t.add(line(path([s(0, j*.75), s(6, j*.75)]), "#8f603c", 1))
    t.add(s.box(-.16, 0, 0, 6, 0, 3, "#a6bad1", "#526682", "#354762"),
          s.box(0, 6, -.16, 0, 0, 3, "#bbcee5", "#526682", "#354762"))
    # Framed picture on the left wall and a patterned rug on the floor.
    for pad, color in [(0, "#e0b46a"), (.09, "#1c2a42"), (.16, "#87b7cd")]:
        t.add(s.face([(0, b, z) for b, z in [(2.6+pad, 1+pad), (5.1-pad, 1+pad),
                                            (5.1-pad, 2.55-pad), (2.6+pad, 2.55-pad)]], color))
    t.add(s.face([(0, 2.76, 1.16), (0, 3.35, 2.13), (0, 4.94, 1.16)], "#315a69"),
          s.face([(0, 3.55, 1.16), (0, 4.35, 1.92), (0, 4.94, 1.16)], "#214356"))
    for inset, c in [(0, "#742e36"), (.11, "#e5aa66"), (.2, "#a64a43")]:
        a, b = 1.05+inset, 2.55+inset
        t.add(s.face([(a,b,0), (6.1-a,b,0), (6.1-a,8-b,0), (a,8-b,0)], c))
    for j in (-1, 0, 1):
        a = 3.05 + j*1.04
        t.add(s.face([(a-.47,4,0), (a,3.21,0), (a+.47,4,0), (a,4.79,0)], "#efb874"))

    # The wooden frame and recessed shelves.
    wood, trim, dark = "#a86337", "#f0b970", "#62391f"
    t.add(s.box(.9, 5.25, .16, 1.27, 0, 2.25, "#cb8d50", "#362638", dark))
    for z in (.12, 1.47, 2.21):
        # A shallow front lip keeps the darker interior visible between shelves.
        t.add(s.box(.84, 5.31, .12 if z > 2 else 1.06, 1.36, z, z+.15, trim, wood, dark))
    for a in (.9, 5.05):
        t.add(s.box(a, a+.2, .16, 1.32, 0, 2.3, trim, wood, dark))
    t.add(s.box(1.33, 1.89, .64, 1.2, 2.36, 2.87, "#fff3b1", "#ffd171", "#dd8d35"))
    for z in (2.36, 2.87):
        t.add(s.box(1.27, 1.95, .58, 1.26, z, z+.1, "#f7c979", "#995729", dark))

    def door(angle):
        # The horizontal axis rotates into the room while the hinge stays fixed.
        a = angle*pi/180
        return f"transform:matrix({.866*(cos(a)-sin(a)):.4f},{.5*(cos(a)+sin(a)):.4f},0,1,0,0)"

    hinge = t.move(door(0), *((7.9 + .12*i, door(15*i)) for i in range(7)), (13.9, door(90)))
    glass = el("rect", x=0, y=0, width=103, height=50, fill="#89c4eb", fill_opacity=.3,
               stroke=trim, stroke_width=4)
    glass += line("M51 0V50M10 26L25 7M16 28L27 14", "#f7dfb0", 2)
    x, y = s(1.1, 1.39, 2.2)
    t.add(el("g", el("g", glass, cls=hinge), transform=f"translate({x} {y})"))

    # Move the jewel from the carried items to the lower shelf, then update the score.
    t.add(block(341, 320, 264, 59), text(357, 357, "Score", 20, MUTED))
    deposited = 12.02
    t.add(text(450, 358, "15", 23, cls="b"),
          el("g", arrow(484, 350, 523, 350, TEAL), text(544, 358, "20", 23, TEAL, cls="b"),
             cls=t.show((deposited, 13.97), d=.23), opacity=0))
    jewel = el("path", d="M0 -18C-10 -18-22 14 0 14C22 14 10 -18 0 -18Z",
               fill="#ffc14a", stroke="#ffedac", stroke_width=1.5)
    jewel += line("M-11 0H11M-9 8H9", "#bc6426", 2)
    jewel += el("path", d="M0 -7L6 0L0 7L-6 0Z", fill="#3fdad4", stroke="#fff4b8")
    x, y = s(3.1, 1.38, .84)
    origin = "transform:translate(560px,350px)"
    destination = f"transform:translate({x}px,{y}px)"
    lift = t.move(origin, (11.15, origin), (11.6, "transform:translate(477px,259px)"),
                  (deposited, destination), (13.96, destination))
    t.add(el("g", jewel, cls=lift))


def zork():
    """Illustrative agent loop. The labels describe the chosen actions."""
    t = Tile("zork", "A language model playing Zork I: each observation leads to an action choice and a tool call, "
                     "which the environment answers", start=10)
    # when each stage begins: observation, action choice, tool call, environment, and again
    clock = [.2, 1.8, 3.3, 4.8, 6.1, 7.7, 9.2, 10.7, 11.8, 13.8]
    observations = [["West of House. There is", "a small mailbox here."],
                    ["Opening the small mailbox", "reveals a leaflet."], ["Leaflet taken."]]
    choices = [["Open the", "mailbox."], ["Take the", "leaflet."]]
    commands = ["open mailbox", "take leaflet"]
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
    t.add(text(97, 102, "action choice", 17, MUTED, **MID), text(97, 284.5, "context", 19, **MID),
          text(543, 138, "MCP server", 19, **MID), text(543, 164, "step", 16.5, MUTED, cls="m", **MID),
          text(543, 284.5, "Zork I", 19, **MID),
          text(320, 98, "tool call", 18, MUTED, **MID), text(320, 266, "observation", 18, MUTED, **MID))

    for k, observation in enumerate(observations):
        during = t.show((clock[4 * k], clock[4 * k + 4] if k < 2 else None))
        words = (text(320, 304 + 25 * i, s, 19, **MID) for i, s in enumerate(observation))
        t.add(el("g", *words, cls=during, opacity=static(k)),
              text(320, 198, f"turn {k + 1}" if k < 2 else "", 18, MUTED, cls=during, opacity=static(k), **MID))
    for k, (choice, command) in enumerate(zip(choices, commands)):
        choosing, calling = (t.show((clock[4 * k + i], clock[4 * k + 4])) for i in (1, 2))
        words = (text(97, 145 + 27 * i, s, 20, **MID) for i, s in enumerate(choice))
        t.add(el("g", *words, cls=choosing, opacity=static(k)),
              text(320, 128, f'step("{command}")', 16.5, cls="m " + calling, opacity=static(k), **MID))
    t.add(text(22, 381.5, "Action selection and feedback through MCP", 19, MUTED))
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
    """GPT-2 (86.8M parameters), results/20260321_162915/benchmark_kv.txt in LLM-kv-cache-LoRA-efficiency.

    Each step compares the whole prefix with a single token after prefill. The benchmark
    averages five CUDA runs without explicit synchronization, so times are approximate.
    The eight-token example above the measurements illustrates projection work only.
    """
    context = [64, 128, 256, 512, 1024, 1536]
    plain = [9.51, 5.92, 6.25, 22.25, 77.27, 143.55]
    cached = [6.57, 7.66, 7.58, 7.41, 14.88, 12.14]
    t = Tile("kv-cache", "Without a cache, every step computes keys and values for all tokens. "
             "With a cache, only the newest pair is computed. Approximate GPT-2 step time at 1,536 "
             "tokens falls from 143.6 to 12.1 ms.", seconds=10, start=8.2)

    # In each lane the upper bar is a key and the lower bar its value.
    t.add(text(22, 36, "Keys and values", 23, cls="b"),
          block(297, 21, 25, 15, AMBER, AMBER, 3), text(332, 36, "computed", 20),
          block(477, 21, 25, 15, TEAL, "#103440", 3), text(512, 36, "reused", 20))
    for label, y in (("No cache", 106), ("KV cache", 180)):
        t.add(text(22, y + 6, label, 21, cls="b"), text(165, y + 5, "K", 19, MUTED, **MID),
              text(165, y + 32, "V", 19, MUTED, **MID))
    t.add(text(22, 76, "Token", 19, MUTED), text(22, 212, "1 computed", 19, MUTED))

    # Start with a two-token prefix. All the uncached projections update together.
    times = [.2 + i * 1.45 for i in range(6)] + [9.95]
    steps = {n: (a, b) for n, (a, b) in enumerate(zip(times, times[1:]), 3)}
    for n, (at, end) in steps.items():
        active = t.show((at, end), d=.14)
        t.add(text(22, 138, f"{n} computed", 19, MUTED, cls=active, opacity=int(n == 8)))
    for i in range(1, 9):
        x = 186 + (i - 1) * 55
        t.add(text(x + 23, 76, str(i), 19, MUTED, **MID))
        for y in (94, 168):
            t.add(*(block(x, y + dy, 46, 22, LINE, PANEL, 4) for dy in (0, 27)))

        def pair(y, stroke, fill, animation, visible):
            bars = (block(x, y + dy, 46, 22, stroke, fill, 4) for dy in (0, 27))
            return el("g", *bars, cls=animation, opacity=int(visible))

        # Highlight the latest token. Its key and value are appended to the cache.
        if i >= 3:
            at, end = steps[i]
            t.add(text(x + 23, 76, str(i), 19, AMBER, cls="b " + t.show((at, end), d=.14),
                       opacity=int(i == 8), **MID),
                  pair(168, AMBER, AMBER, t.show((at + .15, end), d=.22), i == 8))
        if i < 8:
            reuse = steps[max(3, i + 1)][0]
            t.add(pair(168, TEAL, "#103440", t.show((reuse, times[-1]), d=.16), True))
        recompute = [(a + .15, b) for n, (a, b) in steps.items() if n >= i]
        t.add(pair(94, AMBER, AMBER, t.show(*recompute, d=.22), True))

    # Timings use real context lengths, independently of the decoding illustration.
    t.add(line("M22 236H618"), text(22, 267, "GPT-2 decoding step (ms)", 21, cls="b"),
          text(618, 267, f"{plain[-1] / cached[-1]:.1f}× at 1,536 tokens", 20, TEAL, cls="b", **RIGHT))
    for y, label in ((301, "Tokens"), (338, "No cache"), (372, "KV cache")):
        t.add(text(22, y, label, 19, MUTED if y == 301 else FG))
    t.add(line("M22 313H618"))
    for j, (length, a, b) in enumerate(zip(context, plain, cached)):
        x = 169 + 82 * j
        t.add(text(x, 301, f"{length:,}", 19, MUTED, **MID))
        for y, ms in ((338, a), (372, b)):
            t.add(text(x, y, f"{ms + 1e-9:.1f}", 20, cls="b" if length == 1536 else None, **MID))
    t.save()


if __name__ == "__main__":
    for figure in (zork_house, zork, decoding, flash_attention, kv_cache):
        figure()
