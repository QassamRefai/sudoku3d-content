"""Turns six edits of one picture (green background) into a living portrait:
base, half (eyelids), closed, left (glance), smile, wide.

The character is cut out from the gold ring and the sky, and the eyes and the smile
become small patches, so the game can move the whole head and mix the expressions
freely (scripts/ui/avatar_pic.gd) instead of repeating a short film.
Everything is found by comparing the poses; no coordinates are needed.

sheet: [character 512][back 512][eye patches]
       [face patches ..................... ]"""
import os
import cv2
import numpy as np

NAMES = ["base", "half", "closed", "left", "smile", "wide"]
S = 512
FILL = 500 / 512     # the ring's diameter in the picture
LID, LOOK, GRIN = 7, 5, 9   # steps from the base to each expression


def ease(a, b, t):
    v = np.clip((t - a) / (b - a), 0, 1)
    return (v * v * (3 - 2 * v)).astype(np.float32)


def load(folder):
    im = {}
    for n in NAMES:
        f = [x for x in os.listdir(folder) if os.path.splitext(x)[0].lower() == n]
        if not f:
            raise SystemExit("%s: missing the '%s' picture" % (folder, n))
        im[n] = cv2.imread(os.path.join(folder, f[0]))[..., ::-1].astype(np.float32)
    b = im["base"]
    key = np.clip(1 - (b[..., 1] - np.maximum(b[..., 0], b[..., 2]) - 12) / 90, 0, 1)
    ys, xs = np.where(key > 0.5)
    x0, x1, y0, y1 = xs.min(), xs.max() + 1, ys.min(), ys.max() + 1
    k = S * FILL / max(x1 - x0, y1 - y0)
    M = np.float32([[k, 0, S / 2 - (x0 + x1) / 2 * k], [0, k, S / 2 - (y0 + y1) / 2 * k]])
    warp = lambda p: cv2.warpAffine(p, M, (S, S), flags=cv2.INTER_AREA, borderMode=cv2.BORDER_REPLICATE)
    alpha = warp(cv2.erode(key, np.ones((3, 3))))
    out = {}
    for n, p in im.items():
        p = p.copy()
        p[..., 1] = np.minimum(p[..., 1], np.maximum(p[..., 0], p[..., 2]))
        out[n] = warp(p)
    return out, alpha


def region(a, b, grow):
    d = cv2.GaussianBlur(np.abs(a - b).max(2), (0, 0), 2.4)
    n, lab, st, _ = cv2.connectedComponentsWithStats(cv2.dilate((d > 14).astype(np.uint8), np.ones((7, 7))))
    keep = np.isin(lab, [i for i in range(1, n) if st[i][4] > 220]).astype(np.uint8)
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (grow, grow))
    return cv2.GaussianBlur(cv2.dilate(keep, k).astype(np.float32), (0, 0), grow / 4)


def cut_out(base):
    """Separates the character from the ring and the sky, and repairs both behind it."""
    gx, gy = np.meshgrid(np.arange(S, dtype=np.float32), np.arange(S, dtype=np.float32))
    c = (S - 1) / 2
    r = np.hypot(gx - c, gy - c)
    R = S * FILL / 2
    hsv = cv2.cvtColor(base.clip(0, 255).astype(np.uint8), cv2.COLOR_RGB2HSV)
    sky = ((hsv[..., 0] > 95) & (hsv[..., 0] < 116) & (hsv[..., 1] > 90) & (hsv[..., 2] > 125)).astype(np.uint8)
    # inner radius of the ring: where the sky stops, going out
    rim = [r[(sky > 0) & (np.abs(np.arctan2(gy - c, gx - c) - a) < .05)] for a in np.linspace(-.6, .2, 12)]
    rin = float(np.median([np.percentile(v, 99.5) for v in rim if len(v) > 30]))
    sky[r > rin] = 0
    mask = np.full((S, S), cv2.GC_PR_FGD, np.uint8)
    mask[r > rin + 1] = cv2.GC_BGD
    top = (r > rin - 2) & (gy < c - R * .55)
    mask[top] = cv2.GC_PR_BGD
    gold = (hsv[..., 0] > 10) & (hsv[..., 0] < 32) & (hsv[..., 1] > 70)
    mask[top & ~gold & (r < R - 1)] = cv2.GC_PR_FGD
    mask[cv2.erode(sky, np.ones((3, 3))) > 0] = cv2.GC_BGD
    mask[r > R - 1] = cv2.GC_BGD
    mask[(np.hypot(gx - c, gy - c * 1.05) < R * .33)] = cv2.GC_FGD
    cv2.grabCut(cv2.cvtColor(base.clip(0, 255).astype(np.uint8), cv2.COLOR_RGB2BGR), mask, None,
                np.zeros((1, 65)), np.zeros((1, 65)), 6, cv2.GC_INIT_WITH_MASK)
    fg = np.isin(mask, [cv2.GC_FGD, cv2.GC_PR_FGD]).astype(np.uint8)
    fg = cv2.morphologyEx(fg, cv2.MORPH_CLOSE, np.ones((5, 5)))
    fg = cv2.morphologyEx(fg, cv2.MORPH_OPEN, np.ones((3, 3)))
    n, lab, st, _ = cv2.connectedComponentsWithStats(fg)
    fg = (lab == 1 + np.argmax(st[1:, 4])).astype(np.uint8)
    inv = 1 - fg                                   # holes (dark blue clothes) belong to the character
    n, lab, st, _ = cv2.connectedComponentsWithStats(inv)
    for i in range(1, n):
        if st[i][4] < 1500:
            fg[lab == i] = 1
    solid = fg.copy()
    # ---- sky: a smooth surface fitted to what is visible
    far = cv2.dilate(fg, np.ones((9, 9)))
    ok = (r < rin - 3) & (far == 0)
    u, v = (gx - c) / R, (gy - c) / R
    B = np.stack([np.ones_like(u), u, v, u * u, u * v, v * v, u ** 3, u * u * v, u * v * v, v ** 3], -1)
    back = base.copy()
    skyfit = np.zeros_like(base)
    for ch in range(3):
        w, *_ = np.linalg.lstsq(B[ok], base[..., ch][ok], rcond=None)
        skyfit[..., ch] = B @ w
    # ---- ring: unrolled; the hidden arc is blended from its two ends
    NA = 1440
    ang = np.linspace(-np.pi, np.pi, NA, endpoint=False).astype(np.float32)
    rad = np.arange(rin - 6, R + 4, .5, dtype=np.float32)
    px = (c + rad[:, None] * np.cos(ang)[None]).astype(np.float32)
    py = (c + rad[:, None] * np.sin(ang)[None]).astype(np.float32)
    un = cv2.remap(base, px, py, cv2.INTER_LINEAR)
    hid = (cv2.remap(cv2.dilate(fg, np.ones((9, 9))).astype(np.float32), px, py, cv2.INTER_LINEAR) * (rad[:, None] > rin + 1)).max(0) > .05
    idx = np.where(hid & (ang < 0))[0]
    if len(idx):
        a, b = idx.min() - 3, idx.max() + 3
        kk = np.linspace(0, 1, b - a + 1)[None, :, None]
        un[:, a:b + 1] = un[:, a - 24:a].mean(1, keepdims=True) * (1 - kk) + un[:, b + 1:b + 25].mean(1, keepdims=True) * kk
    mx = ((np.arctan2(gy - c, gx - c) + np.pi) / (2 * np.pi) * NA).astype(np.float32)
    my = ((r - rad[0]) * 2).astype(np.float32)
    ring = cv2.remap(np.concatenate([un, un[:, :2]], 1), mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    behind = cv2.GaussianBlur(cv2.dilate(fg, np.ones((7, 7))).astype(np.float32), (0, 0), 1.5)[..., None]
    k = ease(rin - 4, rin - 1, r)[..., None]
    back = back * (1 - behind) + (skyfit * (1 - k) + ring * k) * behind
    # a little sky around the character is harmless (it moves over the same sky), gold is not
    soft = cv2.GaussianBlur(solid.astype(np.float32), (0, 0), .9)
    wide = cv2.GaussianBlur(cv2.dilate(solid, np.ones((3, 3))).astype(np.float32), (0, 0), 1.0)
    inside = 1 - ease(rin - 6, rin - 1, r)
    fa = np.clip(wide * inside + soft * (1 - inside), 0, 1)
    over = np.where((solid > 0) & (r > rin + 4) & (gy < c))[0]
    ycut = float(over.max() + 6) if len(over) else 0.0
    return back, fa, solid, rin, ycut


def rig(folder):
    """-> (sheet RGBA uint8, still RGBA uint8, data for the game)"""
    P, alpha = load(folder)
    base = P["base"]
    gx, gy = np.meshgrid(np.arange(S, dtype=np.float32), np.arange(S, dtype=np.float32))
    back, fa, solid, rin, ycut = cut_out(base)
    eye = np.maximum(region(P["closed"], base, 11), region(P["left"], base, 11))
    # only the eyes: the brows belong to the smile. The glance changes nothing but the irises
    d = cv2.GaussianBlur(np.abs(P["left"] - base).max(2), (0, 0), 2) * (eye > .3)
    iy, ix = np.where(d > max(14, d.max() * .5))
    gap = max(40.0, float(np.percentile(ix, 95) - np.percentile(ix, 5)))
    mid = np.polyval(np.polyfit(ix, iy, 1), gx) if len(ix) > 30 else np.full_like(gx, iy.mean())
    eye = (eye * ease(-gap * .36, -gap * .24, gy - mid) * (1 - ease(gap * .30, gap * .42, gy - mid))).astype(np.float32)
    face = region(P["wide"], base, 17) * (1 - eye)
    ys, xs = np.where(eye > .6)
    ex, ey, ew = (xs.min() + xs.max()) / 2, ys.mean(), xs.max() - xs.min()
    gray = lambda p: cv2.cvtColor(p.clip(0, 255).astype(np.uint8), cv2.COLOR_RGB2GRAY)
    dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)

    def morph(a, b, k):
        """Pose a turning into b: shapes travel instead of fading."""
        k = float(k)
        f = lambda u, v: cv2.GaussianBlur(dis.calc(gray(P[u]), gray(P[v]), None), (0, 0), 1.6)
        ab, ba = f(a, b), f(b, a)
        A = cv2.remap(P[a], gx + ba[..., 0] * k, gy + ba[..., 1] * k, cv2.INTER_LINEAR)
        B = cv2.remap(P[b], gx + ab[..., 0] * (1 - k), gy + ab[..., 1] * (1 - k), cv2.INTER_LINEAR)
        return A * (1 - k) + B * k

    lids = [morph("base", "half", (i + 1) / 3) for i in range(3)] + [morph("half", "closed", (i + 1) / 4) for i in range(4)]
    looks = [morph("base", "left", (i + 1) / LOOK) for i in range(LOOK)]
    grins = [morph("base", "smile", (i + 1) / 3) for i in range(3)] + [morph("smile", "wide", (i + 1) / 6) for i in range(6)]

    def box(m):
        y, x = np.where(m > .01)
        return [int(x.min()) - 2, int(y.min()) - 2, int(x.max()) + 3 - int(x.min()) + 2, int(y.max()) + 3 - int(y.min()) + 2]
    eb, fb = box(eye), box(face)
    width = max(1536, GRIN * fb[2]) if GRIN * fb[2] <= 1800 else 1536
    fcols = width // fb[2]
    frows = -(-GRIN // fcols)
    H = S + frows * fb[3]
    sheet = np.zeros((H, width, 4), np.uint8)

    def put(x, y, rgb, a):
        h, w = a.shape
        sheet[y:y + h, x:x + w, :3] = rgb.clip(0, 255)
        sheet[y:y + h, x:x + w, 3] = (a * 255).clip(0, 255)
    put(0, 0, base, fa)
    put(S, 0, back, alpha)
    ecols = 512 // eb[2]
    if -(-(LID + LOOK) // ecols) * eb[3] > S:
        raise SystemExit("%s: the eyes change too large an area" % folder)
    sl = lambda p, b: p[b[1]:b[1] + b[3], b[0]:b[0] + b[2]]
    for i, p in enumerate(lids + looks):
        put(1024 + i % ecols * eb[2], i // ecols * eb[3], sl(p, eb), sl(eye, eb))
    for i, p in enumerate(grins):
        put(i % fcols * fb[2], S + i // fcols * fb[3], sl(p, fb), sl(face, fb))
    still = np.dstack([base.clip(0, 255), alpha * 255]).astype(np.uint8)
    data = {"size": S, "sheet": [width, H], "eye": eb, "eye_cols": ecols, "face": fb, "face_cols": fcols,
            "lid": LID, "look": LOOK, "grin": GRIN, "ring": round(rin, 1), "over": ycut,
            "eyes": [round(float(ex), 1), round(float(ey), 1), int(ew)]}
    return sheet, still, data
