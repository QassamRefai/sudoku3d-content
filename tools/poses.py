"""Turns six edits of one picture (green background) into a living portrait:
base, half (eyelids), closed, left (glance), smile, wide.

The character is cut out from the gold ring and the sky, and the eyes and the smile
become small patches, so the game can move the whole head and mix the expressions
freely (scripts/ui/avatar_pic.gd) instead of repeating a short film.
Four more poses are optional: right and up (glances), surprise and laugh.
Everything is found by comparing the poses; no coordinates are needed.

sheet: [character 512][back 512][eye patches]
       [face patches ..................... ]"""
import os
import cv2
import numpy as np

NAMES = ["base", "half", "closed", "left", "smile", "wide"]
MORE = ["right", "up", "surprise", "laugh"]
S = 512
FILL = 500 / 512     # the ring's diameter in the picture
LID, LOOK, GRIN = 7, 5, 9   # steps from the base to each expression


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


def load(folder):
    im = {}
    for n in NAMES + MORE:
        f = [x for x in os.listdir(folder) if os.path.splitext(x)[0].lower() == n]
        if not f and n in MORE:
            continue
        if not f:
            raise SystemExit("%s: missing the '%s' picture" % (folder, n))
        im[n] = cv2.imread(os.path.join(folder, f[0]))[..., ::-1].astype(np.float32)
    h, w = im["base"].shape[:2]
    for n, p in im.items():
        if abs(p.shape[0] - h) > 8 or abs(p.shape[1] - w) > 8:
            raise SystemExit("%s: '%s' has another size" % (folder, n))
        im[n] = cv2.copyMakeBorder(p, 0, 8, 0, 8, cv2.BORDER_REPLICATE)[:h, :w]
    b = im["base"]
    key = green_key(b)
    cx, cy, R, Ry, y0 = find_ring(key)                # hair may rise above it
    rise = max(0.0, (cy - Ry) - y0)
    clean = tidy(im, cx, cy, R)
    masks = None
    if clean:
        im, *masks = clean
    r_out = S * FILL / 2
    if rise > R * .01:                                # leave room for it to move
        r_out = min(r_out, (S / 2 - 8) / (1 + rise / R))
    kx, ky = r_out / R, r_out / Ry                    # a slightly oval ring becomes round
    M = np.float32([[kx, 0, S / 2 - cx * kx], [0, ky, S / 2 - cy * ky]])
    warp = lambda p: cv2.warpAffine(p, M, (S, S), flags=cv2.INTER_AREA, borderMode=cv2.BORDER_REPLICATE)
    alpha = warp(cv2.erode(key, np.ones((3, 3))))
    out = {}
    for n, p in im.items():
        p = p.copy()
        spill = cv2.GaussianBlur(1 - key, (0, 0), 2) > .02     # only at the rim: green eyes stay green
        p[..., 1] = np.where(spill, np.minimum(p[..., 1], np.maximum(p[..., 0], p[..., 2])), p[..., 1])
        out[n] = warp(p)
    return out, alpha, r_out, [{n: warp(m) for n, m in k.items()} for k in masks] if masks else None


def region(a, b, grow):
    d = cv2.GaussianBlur(np.abs(a - b).max(2), (0, 0), 2.4)
    n, lab, st, _ = cv2.connectedComponentsWithStats(cv2.dilate((d > 14).astype(np.uint8), np.ones((7, 7))))
    keep = np.isin(lab, [i for i in range(1, n) if st[i][4] > 220]).astype(np.uint8)
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (grow, grow))
    return cv2.GaussianBlur(cv2.dilate(keep, k).astype(np.float32), (0, 0), grow / 4)


def cut_out(base, alpha, R):
    """Separates the character from the ring and the sky, and repairs both behind it."""
    gx, gy = np.meshgrid(np.arange(S, dtype=np.float32), np.arange(S, dtype=np.float32))
    c = (S - 1) / 2
    r = np.hypot(gx - c, gy - c)
    hsv = cv2.cvtColor(base.clip(0, 255).astype(np.uint8), cv2.COLOR_RGB2HSV)
    sky = ((hsv[..., 0] > 84) & (hsv[..., 0] < 116) & (hsv[..., 1] > 90) & (hsv[..., 2] > 125)).astype(np.uint8)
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
    mask[(np.hypot(gx - c, gy - c * 1.05) < R * .33)] = cv2.GC_FGD
    mask[cv2.erode(sky, np.ones((3, 3))) > 0] = cv2.GC_BGD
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
    behind = cv2.GaussianBlur(cv2.dilate(fg, np.ones((15, 15))).astype(np.float32), (0, 0), 1.5)[..., None]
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
    P, alpha, R, masks = load(folder)
    base = P["base"]
    gx, gy = np.meshgrid(np.arange(S, dtype=np.float32), np.arange(S, dtype=np.float32))
    back, fa, solid, rin, ycut = cut_out(base, alpha, R)
    if masks:
        eyes, faces = masks
        eye = eyes["closed"]
        faces = {n: f * (1 - np.maximum(eye, eyes.get(n, eye))) for n, f in faces.items()}
    else:
        eye = np.maximum(region(P["closed"], base, 11), region(P["left"], base, 11))
        # only the eyes: the brows belong to the smile. The glance changes nothing but the irises
        d = cv2.GaussianBlur(np.abs(P["left"] - base).max(2), (0, 0), 2) * (eye > .3)
        iy, ix = np.where(d > max(14, d.max() * .5))
        gap = max(40.0, float(np.percentile(ix, 95) - np.percentile(ix, 5)))
        mid = np.polyval(np.polyfit(ix, iy, 1), gx) if len(ix) > 30 else np.full_like(gx, iy.mean())
        eye = (eye * ease(-gap * .36, -gap * .24, gy - mid) * (1 - ease(gap * .30, gap * .42, gy - mid))).astype(np.float32)
        face = region(P["wide"], base, 17) * (1 - eye)
        eyes, faces = {n: eye for n in ("half", "closed", "left")}, {n: face for n in ("smile", "wide")}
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

    steps = lambda a, b, n: [morph(a, b, (i + 1) / n) for i in range(n)]
    eye_p, face_p, eye_seq, face_seq = [], [], {}, {}

    def add(name, patches, mask, seq, store):
        seq[name] = [len(store), len(patches)]
        store += [(p, mask) for p in patches]
    add("lid", steps("base", "half", 3) + steps("half", "closed", 4), eyes["closed"], eye_seq, eye_p)
    add("left", steps("base", "left", LOOK), eyes["left"], eye_seq, eye_p)
    add("grin", steps("base", "smile", 3) + steps("smile", "wide", 6), faces["wide"], face_seq, face_p)
    if "right" in P:
        add("right", steps("base", "right", LOOK), eyes["right"], eye_seq, eye_p)
    if "up" in P:
        add("up", steps("base", "up", LOOK), eyes["up"], eye_seq, eye_p)
    if "surprise" in P:
        k = steps("base", "surprise", LOOK)
        add("surprise", k, eyes["surprise"], eye_seq, eye_p)
        add("surprise", k, faces["surprise"], face_seq, face_p)
    if "laugh" in P:
        k = steps("base", "laugh", LOOK)
        add("laugh", k, eyes["laugh"], eye_seq, eye_p)
        add("laugh", steps("wide", "laugh", LOOK), faces["laugh"], face_seq, face_p)

    def box(m):
        y, x = np.where(m > .01)
        return [int(x.min()) - 2, int(y.min()) - 2, int(x.max()) + 3 - int(x.min()) + 2, int(y.max()) + 3 - int(y.min()) + 2]
    eb, fb = box(np.max([m for _, m in eye_p], 0)), box(np.max([m for _, m in face_p], 0))
    width = max(1536, GRIN * fb[2]) if len(face_p) == GRIN and GRIN * fb[2] <= 1800 else 1536
    if len(eye_p) > LID + LOOK:
        width = 2048
    fcols = width // fb[2]
    frows = -(-len(face_p) // fcols)
    H = S + frows * fb[3]
    sheet = np.zeros((H, width, 4), np.uint8)

    def put(x, y, rgb, a):
        h, w = a.shape
        sheet[y:y + h, x:x + w, :3] = rgb.clip(0, 255)
        sheet[y:y + h, x:x + w, 3] = (a * 255).clip(0, 255)
    put(0, 0, base, fa)
    put(S, 0, back, np.clip(R + .5 - np.hypot(gx - (S - 1) / 2, gy - (S - 1) / 2), 0, 1))
    ecols = (width - 2 * S) // eb[2]
    if -(-len(eye_p) // ecols) * eb[3] > S:
        raise SystemExit("%s: the eyes change too large an area" % folder)
    sl = lambda p, b: p[b[1]:b[1] + b[3], b[0]:b[0] + b[2]]
    for i, (p, eye) in enumerate(eye_p):
        put(1024 + i % ecols * eb[2], i // ecols * eb[3], sl(p, eb), sl(eye, eb))
    for i, (p, face) in enumerate(face_p):
        put(i % fcols * fb[2], S + i // fcols * fb[3], sl(p, fb), sl(face, fb))
    still = np.dstack([base.clip(0, 255), alpha * 255]).astype(np.uint8)
    data = {"size": S, "sheet": [width, H], "eye": eb, "eye_cols": ecols, "face": fb, "face_cols": fcols,
            "lid": LID, "look": LOOK, "grin": GRIN, "eye_seq": eye_seq, "face_seq": face_seq, "ring": round(rin, 1), "over": ycut,
            "eyes": [round(float(ex), 1), round(float(ey), 1), int(ew)]}
    return sheet, still, data
