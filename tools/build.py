#!/usr/bin/env python3
"""Turns the source folders into what the game downloads (dist/).

  packs/<folder>/*.png|jpg|webp      a pack of still pictures
  animated/<folder>/sheet.png        one animated picture (sprite sheet)
  animated/<folder>/poses/*.jpg      or six poses that tools/poses.py animates
  either folder may hold pack.json   name, price, how it is earned (see README)

dist/manifest.json lists every pack with its size and SHA-256; dist/packs/*.zip
hold the pictures as WebP. A pack whose source did not change is left untouched,
so players never download the same thing twice.
"""
import hashlib, io, json, os, re, sys, zipfile
from PIL import Image

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DIST = os.path.join(ROOT, "dist")
MAXPX, COVER, CELL = 384, 192, 256
IMG = (".png", ".webp", ".jpg", ".jpeg")
TOOL = "3"            # raise to force every pack to be rebuilt
AUTO_MAX = 12 << 20   # bigger packs wait for a tap instead of downloading by themselves


def natural(s):
    return [int(t) if t.isdigit() else t.lower() for t in re.split(r"(\d+)", s)]


def slug(s):
    return re.sub(r"[^a-z0-9]+", "", s.lower())


def sha(b):
    return hashlib.sha256(b).hexdigest()


def webp(im, q=90):
    b = io.BytesIO()
    im.save(b, "WEBP", quality=q, method=6, alpha_quality=95)
    return b.getvalue()


def square(im, px):
    im = im.convert("RGBA")
    if im.width != im.height:
        s = max(im.size)
        sq = Image.new("RGBA", (s, s), (0, 0, 0, 0))
        sq.paste(im, ((s - im.width) // 2, (s - im.height) // 2))
        im = sq
    if im.width > px:
        im = im.resize((px, px), Image.LANCZOS)
    return im


def zipped(entries):
    b = io.BytesIO()
    with zipfile.ZipFile(b, "w", zipfile.ZIP_STORED) as z:
        for name, data in entries:
            z.writestr(zipfile.ZipInfo(name, (2020, 1, 1, 0, 0, 0)), data)
    return b.getvalue()


def source_hash(folder, files):
    h = hashlib.sha256(TOOL.encode())
    for f in sorted(files):
        h.update(f.encode())
        h.update(open(os.path.join(folder, f), "rb").read())
    return h.hexdigest()


def write(rel, data):
    p = os.path.join(DIST, rel)
    os.makedirs(os.path.dirname(p), exist_ok=True)
    open(p, "wb").write(data)
    return {"path": rel, "size": len(data), "sha256": sha(data)}


# ------------------------------------------------------------ animated
def anim_frames(path, cols, rows, smooth):
    """Cuts the sheet, lines every frame up with the others and (smooth) removes
    the flicker of hand-drawn / generated frames and adds in-between frames."""
    import cv2
    import numpy as np
    im = np.array(Image.open(path).convert("RGBA")).astype(np.float32)
    H, W = im.shape[:2]
    n, lab, st, _ = cv2.connectedComponentsWithStats((im[..., 3] > 40).astype(np.uint8))
    big = [i for i in range(1, n) if st[i][4] > W * H / (cols * rows) * 0.25]
    boxes = []
    if len(big) == cols * rows:
        big.sort(key=lambda i: (int((st[i][1] + st[i][3] / 2) / (H / rows)), st[i][0]))
        boxes = [(st[i][0], st[i][1], st[i][2], st[i][3], i) for i in big]
    else:   # frames touch or are split: trust the grid
        cw, ch = W / cols, H / rows
        boxes = [(int(c * cw), int(r * ch), int(cw), int(ch), 0) for r in range(rows) for c in range(cols)]
    side = int(max(max(b[2], b[3]) for b in boxes)) + 6
    fr = []
    for x, y, w, h, i in boxes:
        f = np.zeros((side, side, 4), np.float32)
        x0, y0 = int(round(x + w / 2 - side / 2)), int(round(y + h / 2 - side / 2))
        sx, sy = max(0, x0), max(0, y0)
        ex, ey = min(W, x0 + side), min(H, y0 + side)
        part = im[sy:ey, sx:ex].copy()
        if i:
            keep = cv2.dilate((lab[sy:ey, sx:ex] == i).astype(np.uint8), np.ones((5, 5)))
            part[..., 3] *= keep
        f[sy - y0:ey - y0, sx - x0:ex - x0] = part
        f[..., :3] *= f[..., 3:] / 255.0
        fr.append(f)
    if side != CELL:
        fr = [cv2.resize(f, (CELL, CELL), interpolation=cv2.INTER_AREA if side > CELL else cv2.INTER_CUBIC) for f in fr]
    S = CELL
    if not smooth:
        return fr
    gray = lambda p: cv2.cvtColor(p[..., :3].clip(0, 255).astype(np.uint8), cv2.COLOR_RGB2GRAY)
    ref = gray(fr[min(2, len(fr) - 1)]).astype(np.float32) / 255
    # line up on the still parts (rim, clothes), not on the moving face
    mask = np.full((S, S), 255, np.uint8)
    mask[int(S * .23):int(S * .68), int(S * .27):int(S * .84)] = 0
    al = []
    for f in fr:
        M = np.eye(2, 3, dtype=np.float32)
        try:
            cv2.findTransformECC(ref, gray(f).astype(np.float32) / 255, M, cv2.MOTION_AFFINE,
                                 (3, 200, 1e-6), mask, 5)
        except cv2.error:
            M = np.eye(2, 3, dtype=np.float32)
        al.append(cv2.warpAffine(f, M, (S, S), flags=cv2.INTER_CUBIC | cv2.WARP_INVERSE_MAP).clip(0, 255))
    med = np.median(np.stack(al), 0)
    st_ = lambda v: v * v * (3 - 2 * v)
    out = []
    for f in al:
        d = cv2.GaussianBlur(np.abs(f - med).max(2), (0, 0), 2.2)
        w = cv2.GaussianBlur(st_(np.clip((d - 9) / 16, 0, 1)), (0, 0), 1.2)[..., None]
        out.append(f * w + med * (1 - w))
    gx, gy = np.meshgrid(np.arange(S, dtype=np.float32), np.arange(S, dtype=np.float32))
    dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
    flow = lambda a, b: cv2.GaussianBlur(dis.calc(gray(a), gray(b), None), (0, 0), 1.5)
    warp = lambda p, fl, k: cv2.remap(p, gx + fl[..., 0] * k, gy + fl[..., 1] * k, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
    m = len(out)
    fwd = [flow(out[i], out[(i + 1) % m]) for i in range(m)]
    bwd = [flow(out[(i + 1) % m], out[i]) for i in range(m)]
    # neighbours agree on hair and cloth: average them there; eyes, mouth and
    # hands differ, so they keep the frame's own pixels
    calm = []
    for i in range(m):
        cur, num, den = out[i], out[i].copy(), np.ones((S, S, 1), np.float32)
        for other, fl in ((out[(i + 1) % m], fwd[i]), (out[i - 1], bwd[i - 1])):
            w_ = warp(other, fl, 1.0)
            dd = cv2.GaussianBlur(np.abs(w_ - cur).max(2), (0, 0), 1.6)
            k = (0.8 * (1 - st_(np.clip((dd - 14) / 26, 0, 1))))[..., None]
            num += w_ * k
            den += k
        calm.append(num / den)
    full = []
    for i in range(m):
        a, b = calm[i], calm[(i + 1) % m]
        full.append(a)
        full.append((warp(a, bwd[i], 0.5) + warp(b, fwd[i], 0.5)) * 0.5)
    return full


def build_anim(folder, info):
    import numpy as np
    if os.path.isdir(os.path.join(folder, "poses")):
        import poses
        sheet, still, data = poses.rig(os.path.join(folder, "poses"))
        still = Image.fromarray(still, "RGBA")
        return [("sheet.webp", webp(Image.fromarray(sheet, "RGBA"), 92)), ("still.webp", webp(still.resize((MAXPX, MAXPX), Image.LANCZOS), 92)),
                ("anim.json", json.dumps({"rig": data}, separators=(",", ":")).encode())], still
    cols, rows = info.get("grid", [6, 4])
    fr = anim_frames(os.path.join(folder, "sheet.png"), cols, rows, bool(info.get("smooth", True)))
    n, src = len(fr), cols * rows
    base = info.get("ms", 110)
    ms = [int(v) for v in base] if isinstance(base, list) else [int(base)] * src
    if len(ms) != src:
        raise SystemExit("%s: 'ms' needs %d numbers, one per frame" % (folder, src))
    if n == src * 2:   # each frame now has an in-between: a long hold stays on the drawn one
        two = []
        for v in ms:
            step = min(v // 2, 60)
            two += [v - step, step]
        ms = two
    c = int(np.ceil(np.sqrt(n)))
    r = int(np.ceil(n / c))
    pad = 2
    cell = CELL + pad * 2
    sheet = Image.new("RGBA", (c * cell, r * cell), (0, 0, 0, 0))
    first = None
    for i, f in enumerate(fr):
        a = f[..., 3:].clip(0, 255)
        rgb = np.where(a > 0.5, f[..., :3] * 255.0 / np.maximum(a, 0.5), 0).clip(0, 255)
        p = Image.fromarray(np.dstack([rgb, a]).astype("uint8"), "RGBA")
        first = first or p
        sheet.paste(p, ((i % c) * cell + pad, (i // c) * cell + pad))
    meta = {"frames": n, "cols": c, "cell": cell, "pad": pad, "ms": ms}
    entries = [("sheet.webp", webp(sheet, 88)), ("still.webp", webp(first, 92)),
               ("anim.json", json.dumps(meta, separators=(",", ":")).encode())]
    return entries, first


# ---------------------------------------------------------------- packs
def people(where, info, items):
    """Who is on every picture. The game mirrors a character so that it looks into the page, and
    names its virtual players by it, so a pack without it is refused."""
    out = {}
    each = info.get("people", {})
    for i in items:
        p = {k: each.get(i, {}).get(k, info.get(k)) for k in ("sex", "look")}
        if p["sex"] not in ("male", "female") or p["look"] not in ("right", "left", "front"):
            raise SystemExit('%s: pack.json needs "sex" (male / female) and "look" (right / left / front: the side of the '
                             'picture the character is turned to) for %s' % (where, i))
        out[i] = p
    return out


def main():
    old = {}
    mp = os.path.join(DIST, "manifest.json")
    if os.path.exists(mp):
        old = {p["id"]: p for p in json.load(open(mp, encoding="utf-8"))["packs"]}
    packs, seen = [], set()
    for kind, base in (("avatars", "packs"), ("anim", "animated")):
        b = os.path.join(ROOT, base)
        for d in sorted(os.listdir(b) if os.path.isdir(b) else [], key=natural):
            folder = os.path.join(b, d)
            if not os.path.isdir(folder):
                continue
            files = [f for f in os.listdir(folder) if not f.startswith(".")]
            pics = sorted((f for f in files if f.lower().endswith(IMG)), key=natural)
            posed = kind == "anim" and "poses" in files
            if posed:
                pics = sorted("poses/" + f for f in os.listdir(os.path.join(folder, "poses")) if f.lower().endswith(IMG))
            if not pics:
                continue
            info = {}
            if "pack.json" in files:
                info = json.load(open(os.path.join(folder, "pack.json"), encoding="utf-8"))
            pid = info.get("id") or slug(d)
            if not re.fullmatch(r"[a-z][a-z0-9]{1,17}", pid):
                raise SystemExit("%s/%s: add an English \"id\" to pack.json (2-18 letters/digits)" % (base, d))
            pid = ("x_" if kind == "anim" else "") + pid
            if pid in seen:
                raise SystemExit("two packs have the id " + pid)
            seen.add(pid)
            if kind == "anim" and not posed and "sheet.png" not in files:
                raise SystemExit("%s/%s: the picture must be called sheet.png" % (base, d))
            name = info.get("name", {})
            if isinstance(name, str):
                name = {"en": name}
            name.setdefault("en", re.sub(r"[_\-]+", " ", d).strip().title())
            h = ("rig22-" if posed else "") + source_hash(folder, pics) + sha(json.dumps([info.get("grid"), info.get("ms"), info.get("smooth", True)]).encode())[:8]
            items = [pid] if kind == "anim" else ["%s_%02d" % (pid, i + 1) for i in range(len(pics))]
            prev = old.get(pid)
            if prev and prev.get("src") == h and all(os.path.exists(os.path.join(DIST, prev[k]["path"])) for k in ("cover", "file")):
                cover, file = prev["cover"], prev["file"]
            else:
                if kind == "anim":
                    entries, first = build_anim(folder, info)
                else:
                    entries = [(i + ".webp", webp(square(Image.open(os.path.join(folder, f)), MAXPX))) for i, f in zip(items, pics)]
                    first = square(Image.open(os.path.join(folder, pics[0])), COVER)
                z = zipped(entries)
                file = write("packs/%s-%s.zip" % (pid, sha(z)[:10]), z)
                cv = webp(square(first, COVER), 88)
                cover = write("covers/%s-%s.webp" % (pid, sha(cv)[:10]), cv)
                print("built %s: %d picture(s), %.0f KB" % (pid, len(items), len(z) / 1024))
            p = {"id": pid, "kind": kind, "name": name, "price": int(info.get("price", 0)), "items": items,
                 "cover": cover, "file": file, "auto": bool(info.get("auto", file["size"] <= AUTO_MAX)), "src": h}
            p["people"] = people(base + "/" + d, info, items)
            for key in ("earn", "goals"):
                if not info.get(key):
                    continue
                ways = info[key] if isinstance(info[key], list) else [info[key]]
                for w in ways:   # the game has 7 worlds of 40 stages, 3 stars each
                    if int(w.get("world", 0)) > 7 or int(w.get("stars", 0)) > 840:
                        raise SystemExit("%s/%s: %s asks for more than the game has (7 worlds, 840 stars)" % (base, d, key))
                p[key] = info[key]
            packs.append(p)
    os.makedirs(DIST, exist_ok=True)
    json.dump({"format": 1, "packs": packs}, open(mp, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    used = {p[k]["path"] for p in packs for k in ("cover", "file")}
    for sub in ("packs", "covers"):
        q = os.path.join(DIST, sub)
        for f in os.listdir(q) if os.path.isdir(q) else []:
            if sub + "/" + f not in used:
                os.remove(os.path.join(q, f))
    print("%d pack(s), %.1f MB" % (len(packs), sum(p["file"]["size"] for p in packs) / 1048576))


main()
