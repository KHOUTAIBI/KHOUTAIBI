"""Illustrate ΔW = ABᵀ and W′ = W + ΔW with small example matrices.

The colours show relative magnitudes. Any fixed LoRA scale is absorbed into A.
"""
from llm_cards import AMBER, BLUE, FG, LINE, MID, MUTED, TEAL, Tile, el, text

N, CELL = 8, 18
X = (122, 320, 518)
Y = 194


def matrix(values, x, color, row=None):
    """Draw the whole matrix or one highlighted row."""
    left = x - len(values[0]) * CELL / 2
    top = Y - len(values) * CELL / 2
    peak = max(abs(v) for r in values for v in r)
    return ''.join(
        el("rect", x=left + j*CELL + 1, y=top + i*CELL + 1, width=CELL-2, height=CELL-2, rx=2,
           fill=color, opacity=.32 + .68 * abs(v) / peak)
        for i, r in enumerate(values) if row is None or i == row
        for j, v in enumerate(r)
    )


def lora():
    t = Tile("lora", "LoRA: two thin trainable matrices form ΔW = ABᵀ. "
             "Adding the update to the frozen weights gives W′ = W + ΔW.", seconds=9, start=3.6)
    a = [[3, 1], [1, -3], [-2, 1], [2, 2], [-3, -1], [1, 2], [-1, 3], [3, -2]]
    bt = [[1, -2, 3, 1, 0, -3, 2, 1], [3, 1, -2, 2, -3, 0, 1, -2]]
    delta = [[p*u + q*v for u, v in zip(*bt)] for p, q in a]
    w = [[(i*7 + j*11 + i*j) % 19 - 9 for j in range(N)] for i in range(N)]
    merged = [[x + y for x, y in zip(r, s)] for r, s in zip(w, delta)]

    def stage(start, formula, op, labels, values, colors):
        result, first, second = values
        items = [text(320, 66, formula, 40, FG, cls="b", **MID),
                 text(221, Y+11, "=", 33, MUTED, **MID),
                 text(419, Y+11, op, 33, MUTED, **MID),
                 matrix([[1] * N] * N, X[0], LINE)]
        for x, label, data, color in zip(X, labels, values, colors):
            items.append(text(x, 337, label, 25, color, cls="b", **MID))
            if x != X[0]:
                items.append(matrix(data, x, color))

        # Build the result one row at a time. Each product row uses all of Bᵀ.
        for i in range(N):
            at = start + .4 + i*.36
            pulse = t.show((at, at + .46), d=.1)
            inputs = matrix(first, X[1], AMBER, i)
            if op == "+":
                inputs += matrix(second, X[2], AMBER, i)
            items.append(el("g", inputs, cls=pulse, opacity=0))
            items.append(el("g", matrix(result, X[0], colors[0], i),
                            cls=t.show((at + .15, start + 4.45), d=.14)))
        on, off = "opacity:1", "opacity:0"
        if start:
            on, off = off, on
        fade = t.move(on, (4.3, on), (4.6, off), (8.7, off))
        t.add(el("g", *items, cls=fade, opacity=int(start == 0)))

    stage(0, "ΔW = ABᵀ", "×", ("ΔW", "A", "Bᵀ"), (delta, a, bt), (TEAL, TEAL, TEAL))
    stage(4.5, "W′ = W + ΔW", "+", ("W′", "W  ·  frozen", "ΔW"), (merged, w, delta), (FG, BLUE, TEAL))
    t.save()


if __name__ == "__main__":
    lora()
