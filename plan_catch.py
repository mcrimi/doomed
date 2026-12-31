"""A second, fully specified interception task. No external assets."""

import numpy as np

from plan_data import NFIT, NTEST, START, codes, read, save, setup

Y, X = np.indices((30, 40), dtype=np.float32)


def reflect(x):
    return 38 - abs((x - 1) % 74 - 37)


def step(pos, speed, cmd):
    speed = 0.78 * speed + 0.65 * cmd
    new = pos - speed
    return np.clip(new, 4, 35), np.where((new <= 4) | (new >= 35), 0, speed)


def render(paddle, ball, y):
    # Soft edges expose subpixel motion. A single luminance channel is
    # repeated to keep exactly the same input path in both environments.
    ball = np.asarray(ball).reshape(-1, 1, 1)
    paddle = np.asarray(paddle).reshape(-1, 1, 1)
    mask = np.clip(1.9 - np.hypot(X - ball, Y - y), 0, 1)
    bar = np.clip(5 - abs(X - paddle), 0, 1) * np.clip(1.5 - abs(Y - 26), 0, 1)
    grey = np.rint(4080 * np.maximum(mask, 0.70 * bar)).astype(np.uint16)
    return np.tile(grey.reshape(len(grey), -1), (1, 3))


def scene(seed, override=None):
    lead, v, menus = setup(seed, START["catch"])
    menus = override or menus
    rng = np.random.default_rng(seed)
    x = rng.uniform(1, 38)
    dx = rng.choice([-1, 1]) * rng.uniform(0.8, 3.2)

    def frame(paddle, t):
        return render(paddle, reflect(x + dx * t), 26 - 1.6 * (lead - t))

    history = np.vstack([frame(19.5 + v * t, t) for t in (-4, -2, 0)])
    actions = np.stack([sign * codes(menu) for menu in menus for sign in (1, -1)])
    pos, speed = 19.5, v
    future = []
    for t in range(1, lead + 1):
        pos, speed = step(pos, speed, actions[:, min(t, 10) - 1])
        if t in (4, 8):
            future.append(frame(pos, t))
    win = (abs(pos - reflect(x + dx * lead)) <= 5).reshape(-1, 2)
    rows = [
        {
            "seed": seed,
            "lead": lead,
            "v": v,
            "menu": k,
            "ball_x": x,
            "ball_vx": dx,
            "L": int(l),
            "R": int(r),
            "L_frames": 2,
            "R_frames": 2,
        }
        for k, (l, r) in zip(menus, win, strict=True)
    ]
    return rows, history, np.stack(future, axis=1).reshape(len(menus), 2, 2, -1)


if __name__ == "__main__":
    first = START["catch"]
    save("catch", (scene(i) for i in range(first, first + NFIT + NTEST)))
    print("Verified rows", len(read("catch")))
