"""Animates one character from a few edits of the same picture (green background):
base, half (eyelids), closed, left (glance), smile, wide. Returns the frames of a
seamless loop: breathing, blinks, a glance with a slight head turn, a growing smile.
Everything is found by comparing each pose with the base, so no coordinates are needed."""
import os
import cv2
import numpy as np

NAMES = ["base", "half", "closed", "left", "smile", "wide"]
OUT = 250      # size of the avatar inside its 256 cell
W = 640        # working size
LOOP = 5.6     # seconds


def ease(a, b, t):
    v = np.clip((t - a) / (b - a), 0, 1)
    v = v * v * (3 - 2 * v)
    return float(v) if np.ndim(v) == 0 else v.astype(np.float32)



def bump(t, up0, up1, dn0, dn1):
    return ease(up0, up1, t) * (1 - ease(dn0, dn1, t))


def load(folder):
    im = {}
    for n in NAMES:
        f = [x for x in os.listdir(folder) if os.path.splitext(x)[0].lower() == n]
        if not f:
            raise SystemExit("%s: missing the '%s' picture" % (folder, n))
        im[n] = cv2.imread(os.path.join(folder, f[0]))[..., ::-1].astype(np.float32)
    b = im["base"]
    key = lambda p: np.clip(1 - (p[..., 1] - np.maximum(p[..., 0], p[..., 2]) - 12) / 90, 0, 1)
    ys, xs = np.where(key(b) > 0.5)
    x0, x1, y0, y1 = xs.min(), xs.max() + 1, ys.min(), ys.max() + 1
    s = max(x1 - x0, y1 - y0) / OUT * 256
    M = np.float32([[W / s, 0, W / 2 - (x0 + x1) / 2 * W / s], [0, W / s, W / 2 - (y0 + y1) / 2 * W / s]])
    a = key(b)
    a = cv2.erode(a, np.ones((3, 3)))
    alpha = cv2.warpAffine(a, M, (W, W), flags=cv2.INTER_AREA)
    out = {}
    for n, p in im.items():
        p = p.copy()
        p[..., 1] = np.minimum(p[..., 1], np.maximum(p[..., 0], p[..., 2]))   # no green left on the rim
        out[n] = cv2.warpAffine(p, M, (W, W), flags=cv2.INTER_AREA, borderMode=cv2.BORDER_REPLICATE)
    return out, alpha


def region(a, b, grow):
    """Soft mask of what really differs between two poses (not compression noise)."""
    d = cv2.GaussianBlur(np.abs(a - b).max(2), (0, 0), 3)
    m = (d > 14).astype(np.uint8)
    n, lab, st, _ = cv2.connectedComponentsWithStats(cv2.dilate(m, np.ones((9, 9))))
    keep = np.isin(lab, [i for i in range(1, n) if st[i][4] > 350]).astype(np.uint8)
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (grow, grow))
    return cv2.GaussianBlur(cv2.dilate(keep, k).astype(np.float32), (0, 0), grow / 4)


def frames(folder):
    P, alpha = load(folder)
    gx, gy = np.meshgrid(np.arange(W, dtype=np.float32), np.arange(W, dtype=np.float32))
    base = P["base"]
    eye = np.maximum(region(P["closed"], base, 13), region(P["left"], base, 13))
    ys, xs = np.where(eye > 0.6)
    ey, ex, eh = ys.mean(), (xs.min() + xs.max()) / 2, xs.max() - xs.min()
    face = region(P["wide"], base, 21)
    # the smile never touches the eyes: they blink on their own
    face = face * (1 - eye)
    gray = lambda p: cv2.cvtColor(p.clip(0, 255).astype(np.uint8), cv2.COLOR_RGB2GRAY)
    dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
    fl = {}

    def morph(a, b, k):
        """Pose a turning into pose b: the shapes travel, they do not just fade."""
        if k <= 0.001:
            return P[a]
        if k >= 0.999:
            return P[b]
        if (a, b) not in fl:
            f = lambda u, v: cv2.GaussianBlur(dis.calc(gray(P[u]), gray(P[v]), None), (0, 0), 2.0)
            fl[(a, b)] = (f(a, b), f(b, a))
        ab, ba = fl[(a, b)]
        A = cv2.remap(P[a], gx + ba[..., 0] * k, gy + ba[..., 1] * k, cv2.INTER_LINEAR)
        B = cv2.remap(P[b], gx + ab[..., 0] * (1 - k), gy + ab[..., 1] * (1 - k), cv2.INTER_LINEAR)
        return A * (1 - k) + B * k

    # distance from the centre: the gold ring (outer part) never moves
    r = np.hypot(gx - W / 2, gy - W / 2) / (W / 2 * OUT / 256)
    free = 1 - ease(0.70, 0.84, r)
    # nearness to the viewer: the nose travels most, the hood and hair least
    fy = ey + eh * 0.28
    near = np.exp(-(((gx - ex) / (eh * 0.85)) ** 2 + ((gy - fy) / (eh * 1.15)) ** 2))
    head = (1 - ease(ey + eh * 0.9, ey + eh * 1.9, gy)) * free
    turn = (0.35 * head + 0.65 * near) * free
    chest = ease(ey + eh * 0.7, ey + eh * 1.8, gy) * free

    def pose(t):
        lid = max(bump(t, .50, .61, .65, .82), bump(t, 4.50, 4.61, 4.65, 4.82))
        look = bump(t, 1.15, 1.32, 2.05, 2.25)
        yaw = bump(t, 1.18, 1.75, 2.0, 2.75)
        grin = bump(t, 2.75, 3.35, 3.95, 4.75)
        if lid > 0:
            e = morph("base", "half", lid / 0.45) if lid < 0.45 else morph("half", "closed", (lid - 0.45) / 0.55)
        else:
            e = morph("base", "left", look)
        m = morph("base", "smile", grin / 0.3) if grin < 0.3 else morph("smile", "wide", (grin - 0.3) / 0.7)
        f = base * (1 - face[..., None]) + m * face[..., None]
        f = f * (1 - eye[..., None]) + e * eye[..., None]
        br = np.sin(2 * np.pi * t / (LOOP / 2))
        u = W / 640.0
        dx = turn * (-9.0 * yaw + 2.2 * np.sin(2 * np.pi * t / LOOP) + 2.0 * grin) * u
        dy = (turn * (1.5 * yaw - 5.0 * grin) + head * -1.5 * br + chest * -3.2 * br) * u
        return cv2.remap(f.astype(np.float32), (gx - dx).astype(np.float32), (gy - dy).astype(np.float32), cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE).clip(0, 255)

    # quick moments get short frames, slow ones long frames
    ts, t = [], 0.0
    while t < LOOP - 0.02:
        ts.append(t)
        fast = .44 < t < .84 or 4.44 < t < 4.84 or 1.1 < t < 1.36 or 2.0 < t < 2.28
        t += 0.045 if fast else 0.09
    ms = [int(round((b - a) * 1000)) for a, b in zip(ts, ts[1:] + [LOOP])]
    out = []
    for t in ts:
        p = np.dstack([pose(t) * alpha[..., None], alpha * 255])
        out.append(cv2.resize(p, (256, 256), interpolation=cv2.INTER_AREA))
    return out, ms
