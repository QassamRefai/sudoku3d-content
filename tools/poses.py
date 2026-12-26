"""Turns six edits of one picture (green background) into a living portrait:
base, half (eyelids), closed, left (glance), smile, wide.

The character is cut out from the gold ring and the sky, and the eyes and the smile
become small patches, so the game can move the whole head and mix the expressions
freely (scripts/ui/avatar_pic.gd) instead of repeating a short film.
More poses are optional: right and up (glances), surprise, laugh, smirk, sad, firm, kiss.
Everything is found by comparing the poses; no coordinates are needed.

sheet: [character 512][back 512][eye patches]
       [face patches ..................... ]"""
import os
import cv2
import numpy as np

SMILE, LAUGH = .64, .76      # how far the mouth goes towards the "wide" picture
NAMES = ["base", "half", "closed", "left", "smile", "wide"]
MORE = ["right", "up", "surprise", "laugh"]
FEEL = ["smirk", "sad", "firm", "kiss"]     # brows, lids and mouth together
S = 512
FILL = 500 / 512     # the ring's diameter in the picture


def ease(a, b, t):
    v = np.clip((t - a) / (b - a), 0, 1)
    return (v * v * (3 - 2 * v)).astype(np.float32)


def green_key(p):
    return np.clip(1 - (p[..., 1] - np.maximum(p[..., 0], p[..., 2]) - 12) / 90, 0, 1)


def find_ring(key):
    """Centre and radii of the outer edge of the ring, ignoring hair that crosses it."""
    cs, _ = cv2.findContours((key > .5).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    p = max(cs, key=cv2.contourArea)[:, 0].astype(np.float64)
    top = p[:, 1].min()
    keep = p[:, 1] > np.percentile(p[:, 1], 35)
    for _ in range(8):                                # x2/a2 + y2/b2 = 1, axis aligned
        q = p[keep]
        m, s_ = q.mean(0), q.std()
        u, v = ((q - m) / s_).T
        A, B, C, D = np.linalg.lstsq(np.stack([u * u, v * v, u, v], 1), np.ones(len(u)), rcond=None)[0]
        ux, vy = -C / (2 * A), -D / (2 * B)
        g = 1 + A * ux * ux + B * vy * vy
        cx, cy, rx, ry = m[0] + ux * s_, m[1] + vy * s_, s_ * np.sqrt(g / A), s_ * np.sqrt(g / B)
        off = np.abs(np.hypot((p[:, 0] - cx) / rx, (p[:, 1] - cy) / ry) - 1)
        keep = off < .006
    return cx + .5, cy + .5, rx + .5, ry + .5, top


def fit_ring(key):
    """Like find_ring() for rings that are not quite round and carry sparkles: all of the
    edge votes, and what does not agree (hair, sparkles) hardly counts."""
    from scipy.optimize import least_squares
    cs, _ = cv2.findContours((key > .5).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    p = max(cs, key=cv2.contourArea)[:, 0].astype(np.float64)
    lo, hi = p.min(0), p.max(0)
    f = lambda q: (np.hypot((p[:, 0] - q[0]) / q[2], (p[:, 1] - q[1]) / q[3]) - 1) * q[2]
    cx, cy, rx, ry = least_squares(f, np.r_[(lo + hi) / 2, (hi - lo) / 2], loss="cauchy").x
    return cx + .5, cy + .5, rx + .5, ry + .5, lo[1]


def rounder(alpha, R):
    """Map that turns the drawn ring into a true circle: in every direction its outer edge is
    pulled to radius R. The middle of the picture, where the face is, stays untouched."""
    n = 720
    t = np.arange(n) * 2 * np.pi / n
    rr = np.arange(R * .85, R * 1.1, .25)
    x, y = S / 2 + np.cos(t)[:, None] * rr, S / 2 + np.sin(t)[:, None] * rr
    v = cv2.remap(alpha.astype(np.float32), (x - .5).astype(np.float32), (y - .5).astype(np.float32), cv2.INTER_LINEAR) > .5
    e = rr[np.where(v.all(1), len(rr) - 1, np.argmin(v, 1))] / R
    win = np.stack([np.roll(e, k) for k in range(-16, 17)])          # sparkles are narrower than this
    e = np.median(win, 0).clip(.93, 1.02)
    e = cv2.GaussianBlur(np.r_[e, e, e].astype(np.float32)[None], (0, 0), 8)[0, n:2 * n] - 1.0 / R
    gy, gx = np.mgrid[0:S, 0:S].astype(np.float32)
    dx, dy = gx + .5 - S / 2, gy + .5 - S / 2
    r = np.hypot(dx, dy)
    k = np.interp(np.arctan2(dy, dx) % (2 * np.pi), np.r_[t, 2 * np.pi], np.r_[e, e[0]])
    k = 1 + (k - 1) * ease(R * .74, R * .98, r)
    return (S / 2 + dx * k - .5).astype(np.float32), (S / 2 + dy * k - .5).astype(np.float32)


def tidy(im, x, y, R):
    """Pictures drawn again for each pose differ a little everywhere (hair, metal, cloth).
    Each one is lined up with the base, and only its eyes or its mouth are kept, blended
    into the base without a seam. Returns the poses and the masks of eyes and mouth, or
    None when the pictures already match."""
    h, w = im["base"].shape[:2]
    gx, gy = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
    gray = lambda p: cv2.GaussianBlur(cv2.cvtColor(p, cv2.COLOR_RGB2GRAY) / 255, (0, 0), 2)
    around = (((gx - x) / (R * .62)) ** 2 + ((gy - y + R * .12) / (R * .72)) ** 2 < 1).astype(np.uint8)
    base, al, d = im["base"], {}, {}
    for n, p in im.items():
        M = np.eye(2, 3, dtype=np.float32)
        if n != "base":
            _, M = cv2.findTransformECC(gray(base), gray(p), M, cv2.MOTION_AFFINE, (3, 200, 1e-7), around * 255, 5)
        al[n] = cv2.warpAffine(p, M, (w, h), flags=cv2.INTER_CUBIC | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_REPLICATE).clip(0, 255)
        d[n] = cv2.GaussianBlur(np.abs(al[n] - base).max(2), (0, 0), R * .014)
    if np.median(np.stack([d[n][around > 0] for n in NAMES[1:]])) < 5 and not any(n in im for n in MORE):
        return None
    # what changes only with the smile is the mouth; the eyes are a level pair above it
    still_ = np.maximum(np.maximum(d["half"], d["closed"]), d["left"])
    centre = (((gx - x) / (R * .5)) ** 2 + ((gy - y + R * .1) / (R * .6)) ** 2 < 1)

    def blobs(m, k):
        n, lab, st, c = cv2.connectedComponentsWithStats(((m > max(18, m[centre].max() * .35)) & centre).astype(np.uint8))
        return sorted(([*st[i][:4], *c[i], st[i][4]] for i in range(1, n)), key=lambda b: -b[6])[:k]
    m = blobs(d["wide"] - still_, 1)
    e = [b for b in blobs(d["closed"] * (d["half"] > 6), 14) if m and b[5] < m[0][1]]
    pairs = [(min(a[6], b[6]), a, b) for k, a in enumerate(e) for b in e[k + 1:]
             if abs(a[5] - b[5]) < R * .11 and R * .2 < abs(a[4] - b[4]) < R * .55
             and min(a[4], b[4]) < m[0][4] < max(a[4], b[4]) + R * .05]
    if not pairs:
        raise SystemExit("could not find the eyes and the mouth: are the poses named correctly?")
    e = sorted(max(pairs)[1:], key=lambda b: b[4])
    gap = e[1][4] - e[0][4]
    em, bm = np.zeros((h, w), np.uint8), np.zeros((h, w), np.uint8)
    for b in e:
        cv2.ellipse(em, (int(b[4]), int(b[5] + gap * .01)), (int(gap * .36), int(gap * .18)), 0, 0, 360, 255, -1)
        cv2.ellipse(bm, (int(b[4]), int(b[5] - gap * .17)), (int(gap * .41), int(gap * .42)), 0, 0, 360, 255, -1)
    # a laugh also lifts the nose: slide each mouth so that its nose meets the base's nose
    nx, ny0, ny1 = m[0][0] + m[0][2] / 2, (e[0][5] + e[1][5]) / 2 + gap * .3, m[0][1] + m[0][3] * .1
    X0, X1, Y0, Y1 = int(nx - gap * .33), int(nx + gap * .33), int(ny0), int(ny1)
    mouths = {}
    g8 = lambda p: cv2.GaussianBlur(cv2.cvtColor(p.astype(np.uint8), cv2.COLOR_RGB2GRAY), (0, 0), 1.2)
    for n in [n for n in ("smile", "wide", "surprise", "laugh") if n in im]:
        t = int(gap * .14)
        hit = cv2.minMaxLoc(cv2.matchTemplate(g8(al[n])[Y0 - t:Y1 + t, X0 - t:X1 + t], g8(base)[Y0:Y1, X0:X1], cv2.TM_CCOEFF_NORMED))
        dx, dy = (t - hit[3][0], t - hit[3][1]) if hit[1] > .6 else (0, 0)
        mouths[n] = cv2.warpAffine(al[n], np.float32([[1, 0, dx], [0, 1, dy]]), (w, h), borderMode=cv2.BORDER_REPLICATE)
        d[n] = cv2.GaussianBlur(np.abs(mouths[n] - base).max(2), (0, 0), R * .014)

    # the brows and the skin between them, so nothing of the old brow is left behind
    cv2.ellipse(bm, (int((e[0][4] + e[1][4]) / 2), int((e[0][5] + e[1][5]) / 2 - gap * .27)), (int(gap * .5), int(gap * .27)),
                float(np.degrees(np.arctan2(e[1][5] - e[0][5], gap))), 0, 360, 255, -1)

    def lips(n):
        near = [b for b in blobs(d[n] - still_, 8) if abs(b[4] - m[0][4]) < m[0][2] * .6 and m[0][1] - m[0][3] < b[5] < m[0][1] + m[0][3] * 2.2]
        near = near or m
        near = [b for b in near if b[6] > near[0][6] * .06]       # lips, teeth and chin may be separate
        bx, by = min(b[0] for b in near), min(b[1] for b in near)
        bw, bh = max(b[0] + b[2] for b in near) - bx, max(b[1] + b[3] for b in near) - by
        if n == "laugh":                                          # wide open: down to the chin
            bx, by, bw, bh = m[0][:4]
            by, bh, bw, bx = by - bh * .1, max(bh * 1.15, bw * .5) + gap * .16, bw * .98, bx - bw * .02
        k = np.zeros((h, w), np.uint8)
        cv2.ellipse(k, (int(bx + bw / 2), int(by + bh * .55)), (int(bw * .68), int(max(bh * .85, bw * .42))), 0, 0, 360, 255, -1)
        k[:int(m[0][1] - m[0][3] * .22)] = 0      # never over the nose
        return k
    mm = lips("wide")
    use = {"half": [em], "closed": [em], "left": [em], "right": [em], "up": [bm], "smile": [mm], "wide": [mm]}
    if "surprise" in im:
        use["surprise"] = [bm, mm | lips("surprise")]
    if "laugh" in im:
        use["laugh"] = [em, mm | lips("laugh")]
    out = {"base": base}
    for n, k, eyes_ in [(n, k, k is em or k is bm) for n in list(im)[1:] for k in use[n]]:
        q = out.get(n, base).astype(np.uint8)
        comps = cv2.connectedComponentsWithStats(k)
        for i in range(1, comps[0]):
            one = (comps[1] == i).astype(np.uint8) * 255
            X, Y, W_, H_ = comps[2][i][:4]
            if eyes_:
                # lids: only the skin tone around the eye is matched (a full blend makes them glow)
                g = int(gap * .06)
                edge = (cv2.dilate(one, np.ones((g, g))) > 0) & (cv2.erode(one, np.ones((g, g))) == 0)
                edge &= np.abs(al[n] - base).max(2) < 40
                tone = np.median((base - al[n])[edge], 0) if edge.sum() > 50 else 0
                q[one > 0] = (al[n] + tone)[one > 0].clip(0, 255)
                continue
            q = cv2.seamlessClone(mouths[n].astype(np.uint8), q, one, (int(X + W_ // 2), int(Y + H_ // 2)), cv2.NORMAL_CLONE)
        out[n] = q.astype(np.float32)
    soft = lambda k, g: cv2.GaussianBlur(cv2.erode(k, np.ones((int(g), int(g)))).astype(np.float32) / 255, (0, 0), g / 3)
    eye = {n: soft(use[n][0], gap * .05) for n in use if n not in ("smile", "wide")}
    face = {n: soft(use[n][-1], gap * .08) for n in use if n in ("smile", "wide", "surprise", "laugh")}
    return out, eye, face


def load(folder, room=False):
    im = {}
    for n in NAMES + MORE + FEEL:
        f = [x for x in os.listdir(folder) if os.path.splitext(x)[0].lower() == n]
        if not f and n not in NAMES:
            continue
        if not f:
            raise SystemExit("%s: missing the '%s' picture" % (folder, n))
        im[n] = cv2.imread(os.path.join(folder, f[0]))[..., ::-1].astype(np.float32)
    h, w = min((p.shape[:2] for p in im.values()))    # the first picture may be larger than its edits
    for n, p in im.items():
        if abs(p.shape[1] / p.shape[0] - w / h) < .01 and p.shape[0] > h + 8:
            im[n] = p = cv2.resize(p, (w, h), interpolation=cv2.INTER_AREA)
        if abs(p.shape[0] - h) > 8 or abs(p.shape[1] - w) > 8:
            raise SystemExit("%s: '%s' has another size" % (folder, n))
        im[n] = cv2.copyMakeBorder(p, 0, 8, 0, 8, cv2.BORDER_REPLICATE)[:h, :w]
    b = im["base"]
    key = green_key(b)
    cx, cy, R, Ry, y0 = (fit_ring if any(n in im for n in FEEL) else find_ring)(key)                # hair may rise above it
    rise = max(0.0, (cy - Ry) - y0)
    raw = im
    clean = tidy({n: p for n, p in im.items() if n not in FEEL}, cx, cy, R)
    if clean:
        im = clean[0]
    r_out = S * FILL / 2
    if rise > R * .01 or room:                        # leave room for it to move
        r_out = min(r_out, (S / 2 - 15) / (1 + rise / R))
    kx, ky = r_out / R, r_out / Ry                    # a slightly oval ring becomes round
    M = np.float32([[kx, 0, S / 2 - cx * kx], [0, ky, S / 2 - cy * ky]])
    warp = lambda p: cv2.warpAffine(p, M, (S, S), flags=cv2.INTER_AREA, borderMode=cv2.BORDER_REPLICATE)
    alpha = warp(cv2.erode(key, np.ones((3, 3))))
    if any(n in raw for n in FEEL):
        mx, my = rounder(alpha, r_out)
        inv = cv2.invertAffineTransform(M)
        sx, sy = inv[0, 0] * mx + inv[0, 2], inv[1, 1] * my + inv[1, 2]
        warp = lambda p: cv2.remap(p, sx.astype(np.float32), sy.astype(np.float32), cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        alpha = warp(cv2.erode(key, np.ones((3, 3))))
    out = {}
    for n, p in im.items():
        p = p.copy()
        spill = cv2.GaussianBlur(1 - key, (0, 0), 2) > .02     # only at the rim: green eyes stay green
        p[..., 1] = np.where(spill, np.minimum(p[..., 1], np.maximum(p[..., 0], p[..., 2])), p[..., 1])
        out[n] = warp(p)
    return out, alpha, r_out, M, raw, im["closed"], im["half"]


def cut_out(base, alpha, R, strict=False):
    """Separates the character from the ring and the sky, and repairs both behind it."""
    gx, gy = np.meshgrid(np.arange(S, dtype=np.float32), np.arange(S, dtype=np.float32))
    c = (S - 1) / 2
    r = np.hypot(gx - c, gy - c)
    hsv = cv2.cvtColor(base.clip(0, 255).astype(np.uint8), cv2.COLOR_RGB2HSV)
    sky = ((hsv[..., 0] > 84) & (hsv[..., 0] < 116) & (hsv[..., 1] > 90) & (hsv[..., 2] > 125)).astype(np.uint8)
    # a paler sky (haze, clouds) counts too where it is joined to the blue one
    pale = ((hsv[..., 0] > 90) & (hsv[..., 0] < 125) & (hsv[..., 1] > 14) & (hsv[..., 2] > 150) & (r < R)).astype(np.uint8)
    pale = cv2.morphologyEx(pale, cv2.MORPH_OPEN, np.ones((3, 3)))
    n, lab, st, _ = cv2.connectedComponentsWithStats(pale | sky)
    for i in range(1, n):
        if st[i][4] > 1200 and sky[lab == i].mean() > .15:
            sky[lab == i] = 1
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
    mask[r > R - 1] = np.where(alpha[r > R - 1] > .5, cv2.GC_FGD, cv2.GC_BGD)
    metal = np.zeros((S, S), bool)
    if strict:                                        # gold of the ring next to hair is still the ring
        hh, ss, vv = hsv[..., 0], hsv[..., 1], hsv[..., 2]
        metal = (hh >= 12) & (hh <= 36) & (vv > 55) & ((ss > 95) | ((vv > 190) & (ss > 30)))
        metal = (cv2.GaussianBlur(metal.astype(np.float32), (0, 0), 1.6) > .5) & (r > rin - 2)
        n, lab, st, _ = cv2.connectedComponentsWithStats(metal.astype(np.uint8), connectivity=4)
        rim = metal & ((r > R - 3) | (gy > c - R * .5))
        for i in range(1, n):                         # gold with hair all around it is jewellery
            if not rim[lab == i].any():
                metal[lab == i] = False
                mask[lab == i] = cv2.GC_FGD
        mask[(r > R - 1) & (r < R + 2)] = cv2.GC_PR_FGD
        mask[(r > R - 1) & (alpha <= .5)] = cv2.GC_BGD
        mask[metal] = cv2.GC_BGD
        jewel = (mask == cv2.GC_FGD) & (r > rin - 2) & (r < R - 1)
    mask[(np.hypot(gx - c, gy - c * 1.05) < R * .33)] = cv2.GC_FGD
    mask[cv2.erode(sky, np.ones((3, 3))) > 0] = cv2.GC_BGD
    cv2.grabCut(cv2.cvtColor(base.clip(0, 255).astype(np.uint8), cv2.COLOR_RGB2BGR), mask, None,
                np.zeros((1, 65)), np.zeros((1, 65)), 6, cv2.GC_INIT_WITH_MASK)
    fg = np.isin(mask, [cv2.GC_FGD, cv2.GC_PR_FGD]).astype(np.uint8)
    fg = cv2.morphologyEx(fg, cv2.MORPH_CLOSE, np.ones((5, 5)))
    if strict:
        fg[metal] = 0
        fg[jewel] = 1
        rim = r > rin - 2                             # slivers between the bands of the ring
        fg = np.where(rim, cv2.morphologyEx(fg, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))), fg)
    fg = cv2.morphologyEx(fg, cv2.MORPH_OPEN, np.ones((3, 3)))
    n, lab, st, _ = cv2.connectedComponentsWithStats(fg)
    fg = (lab == 1 + np.argmax(st[1:, 4])).astype(np.uint8)
    inv = (1 - fg) * (r < rin - 1).astype(np.uint8)                                   # holes (dark blue clothes) belong to the character
    n, lab, st, _ = cv2.connectedComponentsWithStats(inv)
    for i in range(1, n):
        if st[i][4] < 1500:
            fg[lab == i] = 1
    solid = fg.copy()
    # ---- sky: a smooth surface fitted to what is visible
    far = cv2.dilate(fg, np.ones((17, 17)))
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
    # single hairs that stayed with the sky would hang in the air when the head moves
    b8 = base.clip(0, 255).astype(np.uint8)
    wisp = (np.abs(b8.astype(np.int16) - cv2.medianBlur(b8, 15)).max(2) > 7) & (cv2.dilate(fg, np.ones((61, 61))) > 0) & (r < rin - 5)
    wisp = cv2.dilate(wisp.astype(np.uint8), np.ones((5, 5)))
    behind = cv2.GaussianBlur((cv2.dilate(fg, np.ones((15, 15))) | wisp).astype(np.float32), (0, 0), 1.5)[..., None]
    k = ease(rin - 4, rin - 1, r)[..., None]
    back = back * (1 - behind) + (skyfit * (1 - k) + ring * k) * behind
    # a little sky around the character is harmless (it moves over the same sky), gold is not
    soft = cv2.GaussianBlur(solid.astype(np.float32), (0, 0), .9)
    wide = cv2.GaussianBlur(cv2.dilate(solid, np.ones((3, 3))).astype(np.float32), (0, 0), 1.0)
    inside = 1 - ease(rin - 6, rin - 1, r)
    fa = np.clip(wide * inside + soft * (1 - inside), 0, 1)
    over = np.where((solid > 0) & (r > rin + 4) & (gy < c))[0]
    ycut = float(over.max() + 6) if len(over) else 0.0
    if strict and ycut:
        # the head moves in front of the ring down to the eyes; the body stays behind it
        near = ((solid > 0) & (r > rin - 14)).any(1)
        y = int(ycut)
        while y < S - 1 and near[y]:                  # past the sides of the head ...
            y += 1
        while y < S - 1 and not near[y]:              # ... to where hair or shoulders meet the ring
            y += 1
        ycut = max(ycut, min(c * .66, y - 24.0))
        # behind the ring the character is whole up to the gold, without its shadow line
        pull = np.where((r > rin - 6) & (gy > ycut), (rin - 6) / np.maximum(r, 1), 1).astype(np.float32)
        qx, qy = c + (gx - c) * pull, c + (gy - c) * pull
        cloth = ((r > rin - 34) & (r < rin - 3) & (gy > ycut) & (cv2.dilate(sky, np.ones((3, 3))) == 0)).astype(np.uint8)
        cloth = cv2.morphologyEx(cloth, cv2.MORPH_OPEN, np.ones((7, 7)))      # gold cloth next to the gold ring
        solid = solid | cloth
        fa = np.maximum(fa, cv2.GaussianBlur(cloth.astype(np.float32), (0, 0), .9))
        whole = cv2.GaussianBlur(cv2.morphologyEx(solid, cv2.MORPH_CLOSE, np.ones((5, 5))).astype(np.float32), (0, 0), .7)
        fa = np.where(pull < 1, cv2.remap(whole, qx, qy, cv2.INTER_LINEAR), fa)
        fa[(r > rin + 1) & (gy > ycut)] = 0
        base[:] = np.where((pull < 1)[..., None], cv2.remap(base, qx, qy, cv2.INTER_LINEAR), base)
        # hair in front of the gold: no sky may cling to it
        up = (1 - ease(ycut + 6, ycut + 30, gy)).astype(np.float32)
        core = cv2.erode(solid, np.ones((3, 3))).astype(np.float32)
        near = cv2.GaussianBlur(np.dstack([base * core[..., None], core]).astype(np.float32), (0, 0), 1.6)
        own = near[..., :3] / np.maximum(near[..., 3:], 1e-3)
        edge = (up * (core < .5) * (near[..., 3] > .02))[..., None]
        base[:] = base * (1 - edge) + own * edge
        fa = fa * (1 - up) + np.minimum(soft, near[..., 3] * 3) * up
    return back, fa, solid, rin, ycut


# ------------------------------------------------------------------ the face
# Points of the MediaPipe face mesh.
LID_R = ([33, 246, 161, 160, 159, 158, 157, 173, 133], [33, 7, 163, 144, 145, 153, 154, 155, 133])
LID_L = ([263, 466, 388, 387, 386, 385, 384, 398, 362], [263, 249, 390, 373, 374, 380, 381, 382, 362])
BROWS = [70, 63, 105, 66, 107, 46, 53, 52, 65, 55, 300, 293, 334, 296, 336, 276, 283, 282, 295, 285]
IRIS = [468, 469, 470, 471, 472, 473, 474, 475, 476, 477]
LIP_IN = ([78, 191, 80, 81, 82, 13, 312, 311, 310, 415, 308], [78, 95, 88, 178, 87, 14, 317, 402, 318, 324, 308])
LIP_OUT = [61, 185, 40, 39, 37, 0, 267, 269, 270, 409, 291, 146, 91, 181, 84, 17, 314, 405, 321, 375]
CHEEK = [50, 280, 205, 425, 187, 411, 216, 436, 207, 427, 98, 327, 2, 1, 4]
JAW = [172, 136, 150, 149, 176, 148, 152, 377, 400, 378, 379, 365, 397]
STEADY = [168, 6, 197, 195, 33, 133, 362, 263, 10, 151, 9, 127, 356, 234, 454]


def mesh(pics):
    import mediapipe as mp
    f = mp.solutions.face_mesh.FaceMesh(static_image_mode=True, refine_landmarks=True, max_num_faces=1, min_detection_confidence=.2)
    out = {}
    for n, p in pics.items():
        r = f.process(p.clip(0, 255).astype(np.uint8))
        if not r.multi_face_landmarks:
            raise SystemExit("no face found in the picture '%s'" % n)
        h, w = p.shape[:2]
        out[n] = np.array([[l.x * w, l.y * h] for l in r.multi_face_landmarks[0].landmark])
    return out


class Face:
    """Builds every in-between frame by moving the base picture itself, so skin, lips and
    light never change; only teeth and closed lids are taken from the other poses."""

    def __init__(self, raw, closed):
        self.base = raw["base"]
        self.h, self.w = self.base.shape[:2]
        self.gx, self.gy = np.meshgrid(np.arange(self.w, dtype=np.float32), np.arange(self.h, dtype=np.float32))
        self.L = mesh(raw)
        B = self.B = self.L["base"]
        self.raw = {"base": self.base}
        for n in raw:                                # every head goes exactly where the base's is
            if n == "base":
                continue
            M, _ = cv2.estimateAffinePartial2D(self.L[n][STEADY], B[STEADY], method=cv2.LMEDS)
            self.L[n] = self.L[n] @ M[:, :2].T + M[:, 2]
            self.raw[n] = cv2.warpAffine(raw[n], M, (self.w, self.h), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE).clip(0, 255)
        self.closed = closed
        self.LC = mesh({"closed": closed})["closed"]
        self.eye_w = np.linalg.norm(B[33] - B[133])
        o = B[[10, 338, 297, 332, 284, 251, 389, 356, 454, 323, 361, 288, 397, 365, 379, 378, 400, 377, 152, 148,
               176, 149, 150, 136, 172, 58, 132, 93, 234, 127, 162, 21, 54, 103, 67, 109]]
        c = o.mean(0)
        self.fixed = np.concatenate([(o - c) * 1.18 + c, (o - c) * 1.35 + c])   # beyond the face nothing moves

    def field(self, ids, dst, src, hold=()):
        """Smooth map that puts the points `src` at `dst` (backward map for remap)."""
        from scipy.interpolate import RBFInterpolator
        x = np.concatenate([dst, self.B[list(hold)] if len(hold) else np.zeros((0, 2)), self.fixed])
        v = np.concatenate([src - dst, np.zeros((len(x) - len(dst), 2))])
        _, one = np.unique(x.round(1), axis=0, return_index=True)
        f = RBFInterpolator(x[one], v[one], kernel="thin_plate_spline", smoothing=2.0)
        lo, hi = self.fixed.min(0) - 4, self.fixed.max(0) + 4
        st = 5
        ax, ay = np.arange(lo[0], hi[0], st), np.arange(lo[1], hi[1], st)
        g = np.stack(np.meshgrid(ax, ay), -1).reshape(-1, 2)
        d = f(g).reshape(len(ay), len(ax), 2).astype(np.float32)
        mx = ((self.gx - lo[0]) / st).astype(np.float32)
        my = ((self.gy - lo[1]) / st).astype(np.float32)
        D = cv2.remap(d, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
        return self.gx + D[..., 0], self.gy + D[..., 1]

    def poly(self, pts, soft=.8, grow=0.0):
        k = np.zeros((self.h * 2, self.w * 2), np.uint8)
        cv2.fillPoly(k, [np.round(pts * 2 * 8).astype(np.int32)], 255, cv2.LINE_AA, 3)
        if grow:
            k = cv2.dilate(k, np.ones((int(grow * 2) + 1,) * 2))
        return cv2.GaussianBlur(cv2.resize(k, (self.w, self.h), interpolation=cv2.INTER_AREA).astype(np.float32) / 255, (0, 0), soft)

    def take(self, p, m):
        return cv2.remap(p, m[0], m[1], cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE).clip(0, 255)

    # ---- mouth and cheeks
    def mouth(self, shape, teeth, amount=1.0):
        """The base with its mouth, cheeks and jaw moved to `shape`; `teeth` = pose for the inside."""
        ids = LIP_IN[0] + LIP_IN[1][1:-1] + LIP_OUT + CHEEK + JAW
        d = shape[ids] - self.B[ids]
        k = np.array([1.0] * (20 + len(LIP_OUT)) + [.8] * len(CHEEK) + [.5] * len(JAW))[:, None]
        dst = self.B[ids] + d * k
        at = dict(zip(ids, dst))
        f = self.take(self.base, self.field(ids, dst, self.B[ids], hold=[33, 133, 362, 263, 168, 6, 195, 159, 386, 145, 374]))
        up, lo = np.array([at[i] for i in LIP_IN[0]]), np.array([at[i] for i in LIP_IN[1]])
        gap = np.linalg.norm(up[5] - lo[5])
        if teeth and gap > 1.2:
            # teeth keep their size and hang from the upper lip; the lips uncover them
            T, L = self.raw[teeth], self.L[teeth]
            tu = L[LIP_IN[0]]
            sx = (self.gx - up[0][0]) / (up[-1][0] - up[0][0]) * (tu[-1][0] - tu[0][0]) + tu[0][0]
            cu, tc = np.interp(self.gx[0], up[:, 0], up[:, 1]), np.interp(sx[0], tu[:, 0], tu[:, 1])
            sy = self.gy + (tc - cu)[None]
            inner = self.take(T, (sx.astype(np.float32), sy.astype(np.float32)))
            m = self.poly(np.concatenate([up, lo[::-1]]), .7)
            shade = np.clip((self.gy - cu[None]) / max(gap * .35, 2), 0, 1) * .22 + .78      # the lip's shadow
            m = m[..., None] * min(1.0, (gap - 1.2) / 2.5)
            f = f * (1 - m) + inner * shade[..., None] * m
        return f

    # ---- eyes: skin and lids move over an eyeball of its own (white + iris)
    def eyeball(self, mv=(0.0, 0.0)):
        if not hasattr(self, "white"):
            B, e = self.B, self.eye_w
            self.white, self.irises = self.base.copy(), []
            for (up, lo), ids in ((LID_R, IRIS[:5]), (LID_L, IRIS[5:])):
                open_ = cv2.erode((self.poly(np.concatenate([B[up], B[lo][::-1]]), .4) > .6).astype(np.uint8), np.ones((3, 3)))
                c = B[ids[0]]
                rad = np.mean([np.linalg.norm(B[i] - c) for i in ids[1:]]) * 1.06
                rr = np.hypot(self.gx - c[0], self.gy - c[1])
                sure = (open_ > 0) & (rr > rad * 1.12)
                x0, x1, y0, y1 = [int(v) for v in (B[up[0]][0], B[up[-1]][0], 0, 0)]
                x0, x1 = min(x0, x1) - int(e * .15), max(x0, x1) + int(e * .15)
                y0, y1 = int(c[1] - e * .55), int(c[1] + e * .55)
                win = (slice(y0, y1), slice(x0, x1))
                # the white behind the iris and under the lids: spread from the white that shows
                w_ = sure[win].astype(np.float32)
                lum = self.base[win].mean(2)
                w_ *= lum > np.percentile(lum[sure[win]], 35) if sure[win].any() else 1
                num = cv2.GaussianBlur(self.base[win] * w_[..., None], (0, 0), e * .16) + self.base[win][w_ > 0].mean(0) * 1e-3
                den = cv2.GaussianBlur(w_, (0, 0), e * .16) + 1e-3
                self.white[win] = num / den[..., None]
                keep = cv2.GaussianBlur(cv2.erode(sure[win].astype(np.uint8), np.ones((3, 3))).astype(np.float32), (0, 0), 1)[..., None]
                self.white[win] = self.white[win] * (1 - keep) + self.base[win] * keep
                # the iris, its hidden top completed from its lower half
                iris = self.base.copy()
                flip = cv2.remap(self.base, self.gx, (2 * c[1] - self.gy).astype(np.float32), cv2.INTER_LINEAR)
                hid = 1 - cv2.GaussianBlur(cv2.erode(open_, np.ones((3, 3))).astype(np.float32), (0, 0), 1.2)[..., None]
                iris = iris * (1 - hid) + flip * hid
                a = np.clip((rad - rr) / 1.6 + .5, 0, 1).astype(np.float32)
                self.irises.append((iris, a))
        f = self.white.copy()
        mv = np.broadcast_to(np.array(mv, np.float32), (2, 2))
        for (iris, a), (tx, ty) in zip(self.irises, mv):
            T = np.float32([[1, 0, tx], [0, 1, ty]])
            i_, a_ = (cv2.warpAffine(v, T, (self.w, self.h), flags=cv2.INTER_LINEAR) for v in (iris, a))
            f = f * (1 - a_[..., None]) + i_ * a_[..., None]
        return f

    def fill(self, f, shapes, ball, dark=0.0):
        """Puts the eyeball in the opening between the lids, shaded by the upper lid."""
        e = self.eye_w
        if getattr(self, "inset", None):
            cut = []
            for (u, l_), (a, b), (up, lo) in zip(shapes, self.inset, (LID_R, LID_L)):
                g = np.clip(np.linalg.norm(u[4] - l_[4]) / np.linalg.norm(self.B[up[4]] - self.B[lo[4]]), 0, 1)   # less when it closes
                cut.append((u + np.stack([a * 0, a * g], 1), l_ - np.stack([b * 0, b * g], 1)))
            shapes = cut
        for u, l_ in shapes:
            if np.max(l_[:, 1] - u[:, 1]) < 1.5:
                continue
            m = self.poly(np.concatenate([u, l_[::-1]]), .7)[..., None]
            o = np.argsort(u[:, 0])
            sh = 1 - (.20 + dark) * np.exp(-np.maximum(self.gy - np.interp(self.gx[0], u[o, 0], u[o, 1])[None], 0) / (e * .07))
            f = f * (1 - m) + ball * sh[..., None] * m
        return f

    def fit_opening(self):
        """The mesh draws the lids where most people have them. Under heavy or shaded lids the
        eye shows less, so the opening is narrowed until the eyeball agrees with the picture."""
        B, e = self.B, self.eye_w
        ball = self.eyeball()
        off = cv2.GaussianBlur(np.abs(ball - self.base).max(2), (0, 0), .7)
        out = []
        for up, lo in (LID_R, LID_L):
            u, l_ = B[up], B[lo]
            a, b = np.zeros(9), np.zeros(9)
            for i in range(1, 8):
                x, y0, y1 = u[i][0], u[i][1], np.interp(u[i][0], *(l_[np.argsort(l_[:, 0])].T))
                ys = np.arange(y0, y1, .5)
                if len(ys) < 6:
                    continue
                v = cv2.remap(off, np.full((1, len(ys)), x, np.float32), ys[None].astype(np.float32), cv2.INTER_LINEAR)[0]
                good = v < 30
                h = len(ys)
                t = next((j for j in range(int(h * .5)) if good[j:j + 3].all()), int(h * .3))
                d = next((j for j in range(int(h * .35)) if good[h - 3 - j:h - j].all()), 0)
                a[i], b[i] = t * .5, d * .5
            sm = lambda q: np.convolve(np.pad(np.array([np.median(q[max(0, i - 1):i + 2]) for i in range(9)]), 1, "edge"), [.25, .5, .25], "valid")
            a, b = sm(a), sm(b)
            a[[0, -1]] = b[[0, -1]] = 0
            out.append((a, b))
        self.inset = out

    def gaze(self, dx, dy, lids=0.0, brow=0.0):
        """Looks (dx, dy) eye widths away; lids and brows follow a little."""
        B, e = self.B, self.eye_w
        ids, dst, shapes = [], [], []
        mv = np.array([dx, dy]) * e
        arch = np.sin(np.linspace(0, np.pi, 9))[:, None]
        for up, lo in (LID_R, LID_L):
            u = B[up] + np.array([mv[0] * .05, mv[1] * .45 - lids * e])[None] * arch
            l_ = B[lo] + np.array([0, mv[1] * .15 + lids * e * .3])[None] * arch
            shapes.append((u, l_))
            ids += up[1:-1] + lo[1:-1]
            dst += list(u[1:-1]) + list(l_[1:-1])
        for i in BROWS:
            ids.append(i)
            dst.append(B[i] + [0, -brow * e])
        f = self.take(self.base, self.field(ids, np.array(dst), B[ids], hold=[33, 133, 362, 263, 168, 6, 195, 1]))
        return self.fill(f, shapes, self.eyeball(mv))

    def detail(self, f, n, now, ids, grow, but=(), amount=1.0, eyes=False):
        """Lays the real skin of pose `n` (wrinkles, folds, lips) over the moved base `f`,
        only around the points `ids`; both show the same shape, so nothing doubles."""
        if amount <= 0:
            return f
        L, pic = self.L[n], self.raw[n]
        if n in ("half", "closed"):                        # only the lids: brows and mouth are the base's
            L = np.where(np.isin(np.arange(len(L)), LID_R[0] + LID_R[1] + LID_L[0] + LID_L[1])[:, None], L, self.B)
        p = self.take(pic, self.field2(now, L))
        if eyes:                               # each eye by itself, not the nose between them
            m = np.maximum(*[self.poly(cv2.convexHull(np.concatenate([now[a + b], self.B[a + b]]).astype(np.float32))[:, 0], 1.0, grow) for a, b in (LID_R, LID_L)])
        else:
            m = self.poly(cv2.convexHull(now[ids].astype(np.float32))[:, 0], 1.0, grow)
        m = cv2.GaussianBlur(m, (0, 0), grow * (.20 if eyes else .45))      # lids: no trace of the open lashes
        for u, l_ in but:
            m = m * (1 - self.poly(np.concatenate([u, l_[::-1]]), 1.0, 2))
        on = (m > .5) & (np.abs(p - f).max(2) < 30)
        p = p + (np.median((f - p)[on], 0) if on.sum() > 50 else 0)        # the same skin tone
        # broad light differences between the two pictures are not part of the expression
        g = self.eye_w * .35
        ring = cv2.GaussianBlur(np.dstack([(f - p) * on[..., None], on.astype(np.float32)]).astype(np.float32), (0, 0), g)
        p = p + ring[..., :3] / (ring[..., 3:] + .15) * .6
        m = (m * amount)[..., None]
        return f * (1 - m) + p.clip(0, 255) * m

    def field2(self, now, L):
        """Backward map from the shape `now` to the shape of another pose."""
        from scipy.interpolate import RBFInterpolator
        ids = sorted(set(BROWS + LID_R[0] + LID_R[1] + LID_L[0] + LID_L[1] + LIP_OUT + LIP_IN[0] + LIP_IN[1] + CHEEK + JAW + STEADY + [8, 9, 55, 285] + IRIS))
        x, v = now[ids], (L - now)[ids]
        x = np.concatenate([x, self.fixed]); v = np.concatenate([v, np.zeros((len(self.fixed), 2))])
        _, one = np.unique(x.round(1), axis=0, return_index=True)
        f = RBFInterpolator(x[one], v[one], kernel="thin_plate_spline", smoothing=2.0)
        lo, hi, st = self.fixed.min(0) - 4, self.fixed.max(0) + 4, 5
        ax, ay = np.arange(lo[0], hi[0], st), np.arange(lo[1], hi[1], st)
        d = f(np.stack(np.meshgrid(ax, ay), -1).reshape(-1, 2)).reshape(len(ay), len(ax), 2).astype(np.float32)
        D = cv2.remap(d, ((self.gx - lo[0]) / st).astype(np.float32), ((self.gy - lo[1]) / st).astype(np.float32), cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
        return self.gx + D[..., 0], self.gy + D[..., 1]

    def feel_eyes(self, n, k):
        """Eyes and brows on their way to pose `n`: skin and lids are bent to the shape in between
        while the character's own eyeball turns; it ends on the picture itself."""
        B, L = self.B, self.L[n]
        now = B + (L - B) * k
        lid = LID_R[0] + LID_R[1] + LID_L[0] + LID_L[1]
        ids = BROWS + lid + (IRIS if k >= .999 else [])
        f = self.take(self.base, self.field(ids, now[ids], B[ids], hold=[168, 6, 195, 1]))
        w = float(ease(.1, 1, np.float32(k)))
        if k >= .999:
            return self.detail(f, n, now, BROWS + lid + [9, 8], self.eye_w * .24, (), 1.0)
        shapes = self._open(now)
        f = self.detail(f, n, now, BROWS + lid + [9, 8], self.eye_w * .24, shapes, w)
        return self.fill(f, shapes, self.eyeball((L - B)[[468, 473]] * k))

    def feel_mouth(self, n, k):
        now = self.B + (self.L[n] - self.B) * k
        f = self.mouth(now, None)
        return self.detail(f, n, now, LIP_OUT, self.eye_w * .30, (), float(ease(.15, 1, np.float32(k))))

    def _open(self, now):
        return [(now[up], now[lo]) for up, lo in (LID_R, LID_L)]

    def eye_picture(self, n):
        """The base with the eyes of picture `n`, joined softly; and the shape of its lids."""
        if not hasattr(self, "pics"):
            self.pics = {}
        if n not in self.pics:
            ids = LID_R[0] + LID_R[1] + LID_L[0] + LID_L[1]
            now = np.where(np.isin(np.arange(len(self.B)), ids)[:, None], self.L[n], self.B)
            self.pics[n] = self.detail(self.base, n, now, ids, self.eye_w * .52, eyes=True), now
        return self.pics[n]

    def blink(self, k, k_half):
        """The upper lid slides down column by column: its lashes ride on the edge, the skin
        above it unfolds, and the eyeball stays where it is, as in a real blink. The skin turns
        into that of the half closed and then of the closed picture."""
        shut, C = self.eye_picture("closed")
        half, H = self.eye_picture("half")
        if k >= .999:
            return shut.copy()
        B, e, col = self.B, self.eye_w, self.gx[0]
        now = B + (H - B) * (k / k_half) if k <= k_half else H + (C - H) * ((k - k_half) / (1 - k_half))
        shapes = self._open(now)
        f = self.base.copy()
        wh = float(ease(0, 1, np.float32(max(0.0, 1 - abs(k - k_half) / .28))))
        wc = float(ease(k_half, .9, np.float32(k)))
        skin = np.median(self.base[int(B[50][1]) - 4:int(B[50][1]) + 5, int(B[50][0]) - 4:int(B[50][0]) + 5])
        for (up, lo), brow in ((LID_R, [46, 53, 52, 65, 55]), (LID_L, [276, 283, 282, 295, 285])):
            curve = lambda P, i: np.interp(col, np.sort(P[i][:, 0]), P[i][np.argsort(P[i][:, 0]), 1])[None]
            b, u, lo_b, lo_u = curve(B, up), curve(now, up), curve(B, lo), curve(now, lo)
            roof = b - np.maximum((b - curve(B, brow)) * .85, e * .22)
            lash = np.minimum(e * .16, (b - roof) * .5)

            def slide(pic, edge, under):
                # upper part: fixed at the roof, rigid near the lashes; lower lid: a small shift
                top = roof + (self.gy - roof) * (edge - lash - roof) / np.maximum(u - lash - roof, 1)
                ys = np.where(self.gy < roof, self.gy, np.where(self.gy < u - lash, top, self.gy + edge - u))
                fade = np.clip(1 - (self.gy - lo_u) / (e * .35), 0, 1)
                low = self.gy + (under - lo_u) * fade
                mid = (u + lo_u) / 2
                return cv2.remap(pic, self.gx, np.where(self.gy < mid, ys, low).astype(np.float32), cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE).clip(0, 255)
            g = slide(self.base, b, lo_b)
            g = g * (1 - wh) + slide(half, curve(H, up), curve(H, lo)) * wh
            closed = slide(shut, curve(C, up), curve(C, lo))
            g = g * (1 - wc) + closed * wc
            x0, x1 = np.sort(B[[up[0], up[-1]], 0])
            near = ease(0, 1, (self.gx - x0 + e * .34) / (e * .3)) * ease(0, 1, (x1 + e * .34 - self.gx) / (e * .3))
            near = near * ease(0, 1, (lo_b + e * .5 - self.gy) / (e * .2)) * (self.gy > roof - 1)
            f = f * (1 - near[..., None]) + g * near[..., None]
        f = self.fill(f, shapes, self.eyeball(), .10 * k)
        for up, lo in (LID_R, LID_L):                 # the lashes of the closing eye hang over the eyeball
            curve = lambda P, i: np.interp(col, np.sort(P[i][:, 0]), P[i][np.argsort(P[i][:, 0]), 1])[None]
            u, c = curve(now, up), curve(C, up)
            x0, x1 = np.sort(B[[up[0], up[-1]], 0])
            hang = cv2.remap(shut, self.gx, (self.gy + c - u).astype(np.float32), cv2.INTER_LINEAR)
            dark = np.clip((skin * .62 - hang.mean(2)) / 50, 0, 1)
            band = ease(0, 1, (self.gy - u + e * .03) / (e * .04)) * ease(0, 1, (u + e * .2 - self.gy) / (e * .1))
            g = (dark * band * ease(0, 1, (self.gx - x0 + 2) / 4) * ease(0, 1, (x1 + 2 - self.gx) / 4) * float(ease(.25, .8, np.float32(k))))[..., None]
            f = f * (1 - g) + hang * g
        return f

    def squint(self, n, k_half):
        """How far closed the eyes of picture `n` are, on the scale of blink()."""
        pic, _ = self.eye_picture(n)
        c, e = self.B[[33, 133, 362, 263]].mean(0), self.eye_w
        w = (slice(int(c[1] - e * .5), int(c[1] + e * .5)), slice(int(c[0] - e * 1.7), int(c[0] + e * 1.7)))
        ks = np.arange(.25, .96, .1)
        soft = lambda p: cv2.GaussianBlur(p[w], (0, 0), e * .03)
        return float(ks[int(np.argmin([np.abs(soft(self.blink(v, k_half)) - soft(pic)).mean() for v in ks]))])

    def lids(self, k):
        """k: 0 open .. 1 closed. The closed lid is uncovered from the top down, its lashes
        riding on the edge; the eyeball and everything around stay where they are."""
        B, C, e = self.B, self.LC, self.eye_w
        if k >= .999:
            return self.closed.copy()
        f, col = self.base.copy(), self.gx[0]
        skin = np.median(self.base[int(B[50][1]) - 4:int(B[50][1]) + 5, int(B[50][0]) - 4:int(B[50][0]) + 5])
        for up, _ in (LID_R, LID_L):
            edge = lambda P: np.interp(col, np.sort(P[up][:, 0]), P[up][np.argsort(P[up][:, 0]), 1])[None]
            b, c = edge(B), edge(C)
            u = b + (c - b) * k
            x0, x1 = np.sort(B[[up[0], up[-1]], 0])
            near = ease(0, 1, (self.gx - x0 + e * .30) / (e * .22)) * ease(0, 1, (x1 + e * .30 - self.gx) / (e * .22))
            near = near * ease(0, 1, (self.gy - b + e * .75) / (e * .2))
            # lid skin above the edge; the fold over it settles in gradually
            on = np.clip((u - self.gy) / 1.4 + .5, 0, 1) * np.where(self.gy > b, 1, float(ease(0, .5, np.float32(k))))
            w = (near * on)[..., None].astype(np.float32)
            f = f * (1 - w) + self.closed * w
            # shadow of the lid on the eye
            sh = .30 * k * np.exp(-np.maximum(self.gy - u, 0) / (e * .08)) * (self.gy > u) * near
            f = f * (1 - sh[..., None])
            # lashes of the closed eye, moved up to the edge
            ly = (self.gy + (c - u)).astype(np.float32)
            lash = cv2.remap(self.closed, self.gx, ly, cv2.INTER_LINEAR)
            dark = np.clip((skin * .60 - lash.mean(2)) / 40, 0, 1)
            band = ease(0, 1, (self.gy - u + e * .10) / (e * .05)) * ease(0, 1, (u + e * .20 - self.gy) / (e * .08))
            g = (near * band * dark * float(ease(.05, .35, np.float32(k))))[..., None]
            f = f * (1 - g) + lash * g
        return f


def rig(folder):
    """-> (sheet RGBA uint8, still RGBA uint8, data for the game)"""
    P, alpha, R, M, raw, closed, _ = load(folder)
    base = P["base"]
    gx, gy = np.meshgrid(np.arange(S, dtype=np.float32), np.arange(S, dtype=np.float32))
    back, fa, solid, rin, ycut = cut_out(base, alpha, R, any(n in raw for n in FEEL))
    if any(n in raw for n in FEEL) and np.where((fa > .5).sum(1) > 0)[0][0] < 14 and R > S * FILL / 2 - 1:
        P, alpha, R, M, raw, closed, _ = load(folder, True)        # hair that just reaches the top needs room too
        base = P["base"]
        back, fa, solid, rin, ycut = cut_out(base, alpha, R, True)
    F = Face(raw, closed)
    real = any(n in raw for n in FEEL)          # a full set of matching pictures: end every move on the picture itself
    if real:
        F.fit_opening()
    B, L = F.B, F.L
    small = lambda p: cv2.warpAffine(p, M, (S, S), flags=cv2.INTER_AREA, borderMode=cv2.BORDER_REPLICATE)
    b0 = small(F.base)
    lerp = lambda a, b, k: a + (b - a) * k
    eye_p, face_p, eye_seq, face_seq = [], [], {}, {}

    def add(name, pics, seq, store):
        seq[name] = [len(store), len(pics)]
        store += [small(p) for p in pics]
    wrong = set()
    # how far this character's own glances go
    def reach(n, lim):
        v = ((L[n][[468, 473]] - L[n][[33, 263]]) - (B[[468, 473]] - B[[33, 263]])).mean(0) / F.eye_w
        return np.clip(v, -lim, lim)
    for n, sign in (("left", 1), ("right", -1)):
        if n in raw and reach(n, .24)[0] * sign > 0:
            print("  %s: the '%s' picture looks the other way; the glance is made from the base instead" % (folder, n))
            wrong.add(n)
    gl = reach("left", .24)
    if real and "left" in wrong and "right" in raw:
        gl = reach("right", .24) * [-.8, 1]
    gl[0] = min(gl[0], -.14)
    gr = reach("right", .24) if "right" in raw else -gl
    gr[0] = max(gr[0], .14)
    seq = lambda n: [(i + 1) / n for i in range(n)]
    opening = lambda Q: np.mean([np.linalg.norm(Q[a] - Q[b]) for a, b in ((159, 145), (386, 374))])
    k_half = float(np.clip((opening(B) - opening(L["half"])) / max(opening(B) - opening(L["closed"]), 1), .2, .7))

    def laugh_eyes():
        c, end = F.squint("laugh", k_half), F.feel_eyes("laugh", 1.0)
        fr = [F.blink(c * v, k_half) for v in (.3, .6, .85, 1.0)]
        return fr[:3] + [fr[3] * .45 + end * .55, end]
    add("lid", [F.blink(k, k_half) if real else F.lids(k) for k in seq(7)], eye_seq, eye_p)
    side = lambda n, g: [F.feel_eyes(n, k) if real and n in raw and n not in wrong else F.gaze(g[0] * k, g[1] * k * .5) for k in seq(4)]
    add("left", side("left", gl), eye_seq, eye_p)
    add("right", side("right", gr), eye_seq, eye_p)
    add("up", [F.gaze(.06 * k, -.13 * k, .03 * k, .09 * k) for k in seq(4)], eye_seq, eye_p)
    add("down", [F.gaze(0, .10 * k, -.07 * k, -.02 * k) for k in seq(4)], eye_seq, eye_p)
    add("surprise", [F.feel_eyes("surprise", k) if real and "surprise" in raw else F.gaze(0, -.02 * k, .075 * k, .17 * k) for k in seq(5)], eye_seq, eye_p)
    add("laugh", laugh_eyes() if real and "laugh" in raw else [F.lids(.60 * k) for k in seq(5)], eye_seq, eye_p)
    # a closed smile first, then the lips part
    way = lambda k: lerp(B, L["smile"], k / .4) if k <= .4 else lerp(L["smile"], L["wide"], (k - .4) / .6)
    calm = B + (L["smile"] - B)
    corners = [61, 291, 78, 308]
    gap = lambda Q: np.linalg.norm(Q[13] - Q[14])
    parted = real and gap(L["smile"]) > gap(B) + F.eye_w * .06                          # shows teeth: only its shape helps
    if parted or np.linalg.norm(calm[61] - calm[291]) < np.linalg.norm(B[61] - B[291]) * 1.03:     # hardly a smile: help it
        L["smile"] = lerp(B, L["wide"], .45)
        for a, b in zip(LIP_IN[0][1:-1], LIP_IN[1][1:-1]):                               # but keep it closed
            mid = (L["smile"][a] + L["smile"][b]) / 2
            dy = (L["smile"][b] - L["smile"][a]) / 2 - (B[b] - B[a]) / 2
            L["smile"][a], L["smile"][b] = mid - (B[b] - B[a]) / 2, mid + (B[b] - B[a]) / 2
        for i in (0, 37, 39, 267, 269, 40, 270):
            L["smile"][i][1] += abs(dy[1]) * .5
        for i in (17, 84, 181, 314, 405, 91, 321):
            L["smile"][i][1] -= abs(dy[1]) * .8
    done = lambda f, n, now, w: F.detail(f, n, now, LIP_OUT, F.eye_w * .30, (), float(w)) if real and w > 0 else f

    def grin(k):
        f = F.mouth(way(k), "wide" if k > .4 else None)
        if not parted:
            f = done(f, "smile", way(k), ease(.05, .4, np.float32(k)) * (1 - ease(.4, .7, np.float32(k))))
        return done(f, "wide", way(k), ease(.5, 1, np.float32(k)))
    # the smile stops well before the whole row of teeth of the "wide" picture; a laugh goes
    # only a little further, its eyes do the rest
    add("grin", [grin(k if k <= .4 else lerp(.4, SMILE, (k - .4) / .6)) for k in seq(10)], face_seq, face_p)
    if "surprise" in raw:
        add("surprise", [done(F.mouth(lerp(B, L["surprise"], k), "surprise"), "surprise", lerp(B, L["surprise"], k), ease(.2, 1, np.float32(k))) for k in seq(5)], face_seq, face_p)
    if "laugh" in raw:
        add("laugh", [grin(lerp(SMILE, LAUGH, k)) for k in seq(5)], face_seq, face_p)

    for n in [n for n in FEEL if n in raw]:
        if n != "kiss":
            add(n, [F.feel_eyes(n, k) for k in seq(4)], eye_seq, eye_p)
        add(n, [F.feel_mouth(n, k) for k in seq(5)], face_seq, face_p)

    # masks: exactly what moved, faded out at the border (the texture is the same, so no seam)
    def moved(store, g):
        d = np.max([np.abs(p - b0).max(2) for p in store], 0)
        k = cv2.dilate((cv2.GaussianBlur(d, (0, 0), 1.2) > 6).astype(np.uint8), np.ones((g, g)))
        return cv2.GaussianBlur(cv2.morphologyEx(k, cv2.MORPH_CLOSE, np.ones((9, 9))).astype(np.float32), (0, 0), g / 4)
    BS = B @ M[:, :2].T + M[:, 2]
    line = (np.mean(BS[[145, 374]], 0)[1] + BS[1][1] * .35) / 1.35           # eyes above, smile below
    slope = (BS[374][1] - BS[145][1]) / (BS[374][0] - BS[145][0])
    ly = line + (gx - BS[[145, 374], 0].mean()) * slope
    cut = ease(-5, 5, gy - ly)
    es = F.eye_w * M[0, 0]
    ex_, ey_ = BS[[33, 133, 362, 263]].mean(0)
    half = (BS[263][0] - BS[33][0]) / 2
    room = 1 - ease(.86, 1.0, np.maximum(np.abs(gx - ex_) / (half + es * .62), np.abs(gy - ey_ + es * .22 - (gx - ex_) * slope) / (es * 1.05)))
    oval = np.zeros((S, S), np.uint8)
    cv2.fillPoly(oval, [np.round((F.fixed[:36] / 1 @ M[:, :2].T + M[:, 2])).astype(np.int32)], 255)
    oval = cv2.GaussianBlur(cv2.erode(oval, np.ones((7, 7))).astype(np.float32) / 255, (0, 0), 3)
    em, fm = moved(eye_p, 9) * (1 - cut) * room, moved(face_p, 9) * cut * oval

    def box(m):
        y, x = np.where(m > .01)
        return [max(0, int(x.min()) - 2), max(0, int(y.min()) - 2), int(x.max() - x.min()) + 5, int(y.max() - y.min()) + 5]
    eb, fb = box(em), box(fm)
    width = 2048
    ecols, fcols = (width - 2 * S) // eb[2], width // fb[2]
    erows = -(-len(eye_p) // ecols)
    top = max(S, erows * eb[3])
    H = top + -(-len(face_p) // fcols) * fb[3]
    sheet = np.zeros((H, width, 4), np.uint8)

    def put(x, y, rgb, a):
        h, w = a.shape
        sheet[y:y + h, x:x + w, :3] = rgb.clip(0, 255)
        sheet[y:y + h, x:x + w, 3] = (a * 255).clip(0, 255)
    put(0, 0, base, fa)
    put(S, 0, back, np.clip(R + .5 - np.hypot(gx - (S - 1) / 2, gy - (S - 1) / 2), 0, 1))
    sl = lambda p, b: p[b[1]:b[1] + b[3], b[0]:b[0] + b[2]]
    for i, p in enumerate(eye_p):
        put(2 * S + i % ecols * eb[2], i // ecols * eb[3], sl(p, eb), sl(em, eb))
    for i, p in enumerate(face_p):
        put(i % fcols * fb[2], top + i // fcols * fb[3], sl(p, fb), sl(fm, fb))
    still = np.dstack([base.clip(0, 255), alpha * 255]).astype(np.uint8)
    ex, ey = BS[[33, 133, 362, 263]].mean(0)
    data = {"v": 2, "size": S, "sheet": [width, H], "top": top, "eye": eb, "eye_cols": ecols, "face": fb, "face_cols": fcols,
            "lid": 7, "look": 4, "grin": 10, "eye_seq": eye_seq, "face_seq": face_seq, "ring": round(rin, 1), "over": ycut,
            "eyes": [round(float(ex), 1), round(float(ey), 1), int(BS[263][0] - BS[33][0])],
            "chin": round(float(BS[152][1]), 1)}
    return sheet, still, data
