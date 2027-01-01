"""Minimum-time motion of a UR5 arm under joint position, velocity, acceleration and torque limits.

data/ur5.npz holds the solution of the optimal control problem (direct transcription, 50 steps, CasADi and
IPOPT): link poses, tool path and joint torques. The solver is started from the solution without torque
limits; random starting points end in slower local optima (2.61 s at best). Robot model: ROS-Industrial.
"""
import numpy as np
from PIL import Image

from scene import AMBER, BLUE, DATA, FG, LINE, MUTED, ORANGE, SS, Camera, Canvas, ease, mix, paint, render, rgb, save, sequential

d = np.load(DATA / "ur5.npz")
V, T, link = d["vertices"].astype(float), d["faces"].astype(int), d["link"].astype(int)
poses, tool, torque, dt = d["poses"].astype(float), d["tool"].astype(float), d["torque"].astype(float), float(d["dt"])
steps = torque.shape[1]
print(f"motion time {steps * dt:.3f} s, peak torque {np.abs(torque).max():.2f} N m, peak tool speed {tool[:, 3].max():.2f} m/s")
speed = sequential([(60, 84, 124), BLUE, (190, 220, 255)])
clock = list(range(steps + 1)) + [steps] * 12 + list(range(steps - 1, 0, -1)) + [0] * 8
LIMIT = 20.0
X0, X1, Y0, Y1 = 420, 606, 124, 262  # torque chart
SCALE, LIFT = 1.55, 0.42


def place(k):
    M = poses[k][link]
    return ((M[:, :3, :3] @ V[:, :, None])[..., 0] + M[:, :3, 3]) * SCALE - [0, 0, LIFT]


def robot(cv, cam, k, tint):
    P = place(k)
    a, b, c = P[T[:, 0]], P[T[:, 1]], P[T[:, 2]]
    n = np.cross(b - a, c - a)
    n /= np.linalg.norm(n, axis=1, keepdims=True) + 1e-9
    eye = -cam.R[2] * cam.dist
    n *= np.sign(((eye - a) * n).sum(1, keepdims=True))
    lamp = cam.R.T @ np.array([-0.45, 0.66, -0.60])
    shade = 0.34 + 0.72 * np.clip(n @ lamp, 0, 1)
    xy, z, _ = cam(P)
    paint(cv, xy[T], np.asarray(tint, float) * shade[:, None], z[T].mean(1))


def frame(n, title="minimum-time motion"):
    k = clock[n]
    cam = Camera(yaw=0.55 + 0.16 * np.sin(2 * np.pi * n / len(clock)), pitch=0.38, dist=8, zoom=1.58, center=(200, 206))
    cv = Canvas()
    for g in np.linspace(-0.76, 0.76, 9):
        for a, b in (((g, -0.76), (g, 0.76)), ((-0.76, g), (0.76, g))):
            xy, _, _ = cam(np.array([[*a, -LIFT], [*b, -LIFT]]))
            cv.d.line([tuple(q) for q in xy], fill=LINE, width=2)
    plain = np.asarray(cv.img).astype(float)
    for end in (0, steps):  # start and goal as ghosts
        ghost = Canvas()
        ghost.img = cv.img.copy()
        robot(ghost, cam, end, (150, 166, 190))
        plain = plain * 0.62 + np.asarray(ghost.img).astype(float) * 0.38
    cv.img = Image.fromarray(plain.astype(np.uint8))
    robot(cv, cam, k, (214, 221, 232))
    path, _, _ = cam(tool[:, :3] * SCALE - [0, 0, LIFT])
    for i in range(steps):
        c = speed(tool[i, 3] / tool[:, 3].max())
        cv.d.line((*path[i], *path[i + 1]), fill=(*rgb(c), 255 if i < k else 90), width=7 if i < k else 4)
    x, y = path[k]
    cv.d.ellipse((x - 9, y - 9, x + 9, y + 9), fill=rgb(AMBER))

    px = lambda t: (X0 + (X1 - X0) * t / steps) * SS
    py = lambda v: ((Y0 + Y1) / 2 - (Y1 - Y0) / 2 * v / (1.18 * LIMIT)) * SS
    for v, name in ((LIMIT, "20"), (0, "0"), (-LIMIT, "-20")):
        if v:
            for s in range(0, steps, 2):
                cv.d.line((px(s), py(v), px(s + 1), py(v)), fill=(112, 126, 150), width=2)
        else:
            cv.d.line((px(0), py(0), px(steps), py(0)), fill=LINE, width=2)
        cv.text((X0 - 8, py(v) / SS), name, 18, MUTED, anchor="rm")
    for row in torque:
        for i in range(steps - 1):
            hit = min(abs(row[i]), abs(row[i + 1])) > 0.995 * LIMIT
            c = ORANGE if hit else BLUE
            cv.d.line((px(i), py(row[i]), px(i + 1), py(row[i + 1])), fill=(*rgb(c), (255 if hit else 200) if i < k else 60), width=6 if hit else 3)
    cv.d.line((px(k), Y0 * SS, px(k), Y1 * SS), fill=(*rgb(FG), 170), width=2)
    cv.text((X0, 88), "joint torque (N m)", 20, FG, "Semibold")
    cv.text((X0, Y1 + 8), "0", 18, MUTED)
    cv.text((X1, Y1 + 8), f"{steps * dt:.2f} s", 18, MUTED, anchor="ra")
    cv.legend([(ORANGE, "at the limit")], size=20, x=X0, y=Y1 + 40)
    cv.text((206, 374), title, 21, FG, "Semibold", "mm")
    return cv.finish()


if __name__ == "__main__":
    save(render(frame, len(clock)), "ur5-minimum-time.webp", 20, 66, start=26)
