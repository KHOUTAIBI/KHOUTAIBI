"""Six robotics experiments, played forward with a common layout.

Run replay.py in KHOUTAIBI/MVA-2026/Robotics to regenerate the numerical
results. The profile uses positions and orientations from the simulations, with
schematic TIAGo link shapes and a simplified UR5 mesh. Each chart uses the
simulation time or iteration index, independent of playback speed.
"""
from functools import partial
from itertools import product

import numpy as np
from PIL import Image
from scipy.spatial.transform import Rotation

import ur5
from scene import AMBER, BLUE, DATA, FG, LINE, MUTED, ORANGE, SS, TEAL, Camera, Canvas, ease, paint, save

with np.load(DATA / "pinocchio.npz") as data:
    sweep, twists = data["sweep"], data["twists"]
    direct, filtered = data["direct"], data["filtered"]
    lqr, lqr_dt = data["lqr"], float(data["lqr_dt"])
    poses, goal, error = data["poses"], data["goal"], data["error"]
    cube, side, dt = data["cube"], float(data["side"]), float(data["dt"])

WHITE, DARK = (214, 224, 240), (61, 80, 109)


def grid(cv, cam, extent, floor):
    for x in np.linspace(-extent, extent, 9):
        for p in ([[-extent, x, floor], [extent, x, floor]], [[x, -extent, floor], [x, extent, floor]]):
            xy = cam(p)[0]
            cv.d.line([tuple(a) for a in xy], fill=LINE, width=2)


def chart(cv, values, i, title, limits, labels, end, result):
    x = np.linspace(419, 605, len(values))
    y = np.interp(values, limits, [261, 120])
    cv.text((419, 83), title, 20, FG, "Semibold")
    for value in labels:
        v = np.interp(value, limits, [261, 120])
        cv.text((409, v), str(value), 18, MUTED, anchor="rm")
        cv.d.line((419*SS, v*SS, 605*SS, v*SS), fill=LINE, width=3)
    p = np.column_stack([x, y])*SS
    for part, color, width in ((p, DARK, 4), (p[:i+1], TEAL, 6)):
        cv.d.line([tuple(a) for a in part], fill=color, width=width)
    cv.d.line((x[i]*SS, 120*SS, x[i]*SS, 261*SS), fill=(*FG, 150), width=2)
    cv.dots([p[i]], 9, [AMBER])
    cv.text((419, 271), "0", 18, MUTED)
    cv.text((605, 271), end, 18, MUTED, anchor="ra")
    cv.text((512, 323), result, 20, FG, "Semibold", "mm")


def cylinder(parts, a, b, radius, color):
    axis = b-a
    if np.linalg.norm(axis) < 1e-5:
        return
    axis /= np.linalg.norm(axis)
    u = np.cross(axis, np.eye(3)[np.argmin(abs(axis))])
    u /= np.linalg.norm(u)
    theta = np.linspace(0, 2*np.pi, 25)[:, None]
    ring = radius*(u*np.cos(theta) + np.cross(axis, u)*np.sin(theta))
    for p, q in zip(ring, ring[1:]):
        parts.extend([([a+p, a+q, b+q, b+p], color),
                      ([a, a+p, a+q, a], color), ([b, b+p, b+q, b], color)])


def tiago(cv, cam, pose, center):
    grid(cv, cam, .62, -center[2])
    joints = pose[:, :3, 3].astype(float) - center
    base, torso, head = joints[:3]
    up = np.array([0., 0., 1.])
    parts = []

    def link(a, b, r, color=WHITE):
        cylinder(parts, a, b, r, color)

    link(base-.10*up, base-.025*up, .26, DARK)
    link(base-.025*up, base+.085*up, .27)
    link(base+.085*up, base+.115*up, .25, BLUE)
    link(base+.115*up, torso-.19*up, .105, DARK)
    link(base+.13*up, base+.55*up, .138)
    link(torso-.24*up, torso, .145)
    link(torso-.04*up, head, .053, DARK)
    # The head faces along the mobile base's local x axis.
    forward = pose[0, :3, 0]
    link(head-.10*forward, head+.084*forward, .105)
    link(head+.084*forward, head+.10*forward, .092, DARK)
    link(head+.10*forward, head+.11*forward, .035, TEAL)
    link(torso-.14*up, joints[3], .086)
    for i, (a, b) in enumerate(zip(joints[3:-1], joints[4:])):
        link(a, b, .053 if i < 4 else .038, WHITE if i % 2 == 0 else BLUE)
        link(a-.052*up, a+.052*up, .059 if i < 4 else .044, DARK)
    faces, colors = zip(*parts)
    p = np.asarray(faces)
    normal = np.cross(p[:, 1]-p[:, 0], p[:, 2]-p[:, 0])
    normal /= np.linalg.norm(normal, axis=1, keepdims=True) + 1e-9
    normal *= np.sign((normal * (-cam.R[2]*cam.dist-p[:, 0])).sum(1, keepdims=True))
    shade = .45 + .62*np.maximum(0, normal @ cam.R.T @ [-.42, .65, -.59])
    xy, z, _ = cam(p)
    paint(cv, xy, np.array(colors)*shade[:, None], z.mean(1))


def reach(k):
    cv = Canvas()
    cam = Camera(yaw=.51, pitch=.26, dist=6, zoom=2.09, center=(197, 200))
    center = [.51, .19, .62]
    tiago(cv, cam, poses[k], center)
    track = cam(poses[:, -1, :3, 3]-center)[0]
    cv.d.line([tuple(p) for p in track], fill=(*TEAL, 150), width=4)
    cv.d.line([tuple(p) for p in track[:k+1]], fill=TEAL, width=6)
    x, y = cam(goal-center)[0]
    cv.d.ellipse((x-19, y-19, x+19, y+19), outline=FG, width=4)
    cv.dots([track[k]], 10, [AMBER])
    chart(cv, error*1000, k, "position error (mm)", (0, 520), (0, 250, 500), "500 steps", f"{error[k]*1000:.1f} mm")
    cv.text((196, 374), "TIAGo · inverse kinematics", 21, FG, "Semibold", "mm")
    return cv.finish()


def jacobian(k):
    cv = Canvas()
    cam = Camera(yaw=1.45, pitch=.38, dist=6, zoom=2.04, center=(174, 178))
    center = [.35, .08, .68]
    tiago(cv, cam, sweep[k], center)
    # A rotating tool basis, a fixed basis and the velocity at the tool origin.
    axes = (ORANGE, TEAL, BLUE)
    pos = sweep[k, -1, :3, 3] - center
    for origin, basis in [(pos, sweep[k, -1, :3, :3]), ([-.33, -.42, -.68], np.eye(3))]:
        for vec, color in zip(basis.T, axes):
            a, b = cam([origin, origin + .15*vec])[0]
            cv.d.line((*a, *b), fill=color, width=6)
            cv.dots([b], 5, [color])
    path = cam(sweep[:, -1, :3, 3] - center)[0]
    cv.d.line([tuple(p) for p in path], fill=(*FG, 90), width=3)
    a, b = cam([pos, pos + .58*twists[k, 1, :3]])[0]
    u = (b-a) / np.linalg.norm(b-a)
    v = np.array([-u[1], u[0]])
    cv.d.line((*a, *b), fill=AMBER, width=5)
    cv.d.polygon([tuple(b), tuple(b-19*u+9*v), tuple(b-19*u-9*v)], fill=AMBER)
    cv.dots([a], 8, [AMBER])
    cv.text((493, 55), "tool velocity (m/s)", 21, FG, "Semibold", "mm")
    for row, name in enumerate(("tool axes", "world axes")):
        y = 93 + 136*row
        cv.text((399, y), name, 19, MUTED, "Semibold", "lm")
        for j, value in enumerate(twists[k, row, :3]):
            h = y + 29 + 25*j
            cv.text((398, h), "xyz"[j], 19, axes[j], "Bold", "mm")
            cv.d.line((415*SS, h*SS, 547*SS, h*SS), fill=LINE, width=3)
            cv.d.line((481*SS, h*SS, (481+143*value)*SS, h*SS), fill=axes[j], width=15)
            cv.text((610, h), f"{value:.2f}", 18, FG, anchor="rm")
        cv.d.line((481*SS, (y+18)*SS, 481*SS, (y+90)*SS), fill=MUTED, width=2)
    cv.text((188, 374), "TIAGo · frame Jacobians", 21, FG, "Semibold", "mm")
    return cv.finish()


def pendulum(cv, x0, left, right, x, angle, scale, length, color):
    # Side view. The hinge angle is measured from the upward vertical.
    pivot = np.array([x0 + scale*x, 263.0])*SS
    tip = pivot + length*SS*np.array([np.sin(angle), -np.cos(angle)])
    for i in np.arange(-8, 9):
        x_tick = x0 + i*scale*.1
        if left <= x_tick <= right:
            cv.d.line((x_tick*SS, 73*SS, x_tick*SS, 301*SS), fill=LINE, width=1)
    for h in (292, 298):
        cv.d.line((left*SS, h*SS, right*SS, h*SS), fill=DARK, width=4)
    for h in range(72, 251, 10):
        cv.d.line((x0*SS, h*SS, x0*SS, (h+5)*SS), fill=MUTED, width=2)
    for offset in (-21, 21):
        c = pivot + np.array([offset, 21])*SS
        cv.dots([c, c], [10*SS, 4*SS], [DARK, WHITE])
    x, y = pivot
    cv.d.rounded_rectangle((x-37*SS, y-11*SS, x+37*SS, y+16*SS), 8*SS, fill=color)
    cv.d.line((*pivot, *tip), fill=WHITE, width=10*SS)
    cv.dots([pivot, pivot, tip, tip], [12*SS, 6*SS, 13*SS, 7*SS], [DARK, WHITE, color, FG])


def regulator(k):
    cv = Canvas()
    i = round(k*(len(lqr)-1)/50)
    # TP3 displays the negative of its state angle in the viewer.
    pendulum(cv, 236, 33, 352, lqr[i, 0], -lqr[i, 2], 180, 180, BLUE)
    chart(cv, lqr[:, 0]*100, i, "cart position (cm)", (-42, 2), (-40, -20, 0),
          f"{(len(lqr)-1)*lqr_dt:.0f} s", f"{lqr[i, 0]*100:.1f} cm")
    cv.text((190, 374), "Cart-pole · LQR feedback", 21, FG, "Semibold", "mm")
    return cv.finish()


def reinforcement(k):
    cv = Canvas()
    # Slow down the first 12 steps to show the shared starting state.
    step = np.interp(k, [0, 27, 50], [0, 12, 50])
    cv.text((320, 38), "PPO · inverted pendulum", 23, FG, "Semibold", "mm")
    for j, (states, color, label) in enumerate(((direct, TEAL, "direct feedback"), (filtered, ORANGE, "0.2 s filter"))):
        offset = 305*j
        x, angle = [np.interp(step, np.arange(len(states)), states[:, a]) for a in range(2)]
        pendulum(cv, 123+offset, 29+offset, 306+offset, x, angle, 295, 177, color)
        cv.text((167+offset, 331), label, 21, color, "Semibold", "mm")
        cv.text((167+offset, 363), f"{len(states)-1:,} steps", 21, FG, "Semibold", "mm")
    return cv.finish()


def contact(k):
    cv = Canvas()
    cam = Camera(yaw=.47, pitch=.41, dist=2, zoom=6.9, center=(193, 179))
    grid(cv, cam, .24, -.13)
    i = round(k*(len(cube)-1)/50)
    q = cube[i]
    corners = np.array(list(product([-1, 1], repeat=3)))
    xyz = Rotation.from_quat(q[3:]).apply(corners*side/2) + q[:3]
    shift = [.07, .02, -.13]
    xy, z, _ = cam(xyz + shift)
    # Mark the active contact region using the course model's 1 cm margin.
    near = xyz[:, 2] <= .01 + side/500
    faces = []
    for axis, color in enumerate([(41, 106, 175), (50, 149, 212), (104, 189, 238)]):
        for sign in (-1, 1):
            ids = np.flatnonzero(corners[:, axis] == sign)[[0, 1, 3, 2]]
            faces.append((z[ids].mean(), ids, color))
    for _, ids, color in sorted(faces, key=lambda a: -a[0]):
        poly = [tuple(p) for p in xy[ids]]
        cv.d.polygon(poly, fill=color, outline=(175, 221, 255), width=2)
    # A faint wireframe keeps the rear corner visible through the cube.
    for j in range(8):
        for bit in (1, 2, 4):
            if not j & bit:
                cv.d.line((*xy[j], *xy[j | bit]), fill=(*FG, 72), width=2)
    cv.dots(xy[near], 10, [AMBER]*near.sum())
    chart(cv, cube[:, 2]*100, i, "centre height (cm)", (10, 20), (10, 15, 20),
          f"{dt*(len(cube)-1):.1f} s", "")
    cv.legend([(AMBER, "contact zone")], size=20, x=419, y=303)
    cv.text((196, 374), "Cube · frictional contact", 21, FG, "Semibold", "mm")
    return cv.finish()


if __name__ == "__main__":
    arm = partial(ur5.frame, title="UR5 · minimum time")
    phases = [[fn(i) for i in range(51)] for fn in (arm, jacobian, reinforcement, reach, regulator, contact)]
    frames = []
    for phase, following in zip(phases, phases[1:]+phases[:1]):
        frames.extend(phase + [phase[-1]]*9)
        frames.extend(Image.blend(phase[-1], following[0], float(ease(i/7))) for i in range(1, 7))
    save(frames, "pinocchio.webp", 21, 67, start=26)
