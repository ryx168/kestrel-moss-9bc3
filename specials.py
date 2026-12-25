#!/usr/bin/env python
"""Samples 13-16: the thread demos that need more than a pose track, still zero-key.

13 dialogue      two puppets talk; edge-tts voices (no key), mouths opened by the audio envelope
14 stable text   a shop sign stays sharp and legible while the camera arcs from 3.4x to 1x
15 one shot      the camera flies from a rainy street through a ramen shop's doorway to the counter
16 island        a 5x pull-back from one beach until the whole island is in frame

Each sample has render(out, thumb) and still(t) (used by `puppet.py preview`).
Everything is drawn with Pillow and is deterministic; ffmpeg packs the frames.
"""
import array, asyncio, math, os, shutil, subprocess, tempfile, wave

from PIL import Image, ImageDraw, ImageFilter, ImageFont

import puppet as P

W, H, FPS = P.W, P.H, P.FPS
REST = P.REST


# ---------------------------------------------------------------- shared helpers
def cjk_font(size):
    for path, idx in (("/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc", 2),
                      ("/usr/share/fonts/noto-cjk/NotoSansCJK-Bold.ttc", 2),
                      ("C:/Windows/Fonts/msyhbd.ttc", 0), ("C:/Windows/Fonts/msjhbd.ttc", 0)):
        if os.path.isfile(path):
            return ImageFont.truetype(path, size, index=idx)
    return P.font(size)


def lerp(a, b, t):
    return a + (b - a) * t


def zlerp(z0, z1, t):
    """Zoom changes at a constant visual rate when interpolated in log space."""
    return z0 * (z1 / z0) ** t


def place(pose, cx, foot, s):
    """Scale a REST-space pose about its feet and stand it at (cx, foot)."""
    return {j: (cx + (x - 0.5) * s, foot + (y - 0.92) * s) for j, (x, y) in pose.items()}


def crop_view(big, cx, cy, z):
    """Camera on a large canvas: centre (cx, cy) in canvas fractions, zoom z (1 = whole canvas).
    Returns the screen image and (x0, y0, z) so canvas point (x, y) lands at ((x-x0)*z, (y-y0)*z)."""
    bw, bh = big.size
    cw, ch = bw / z, bh / z
    x0 = min(max(cx * bw - cw / 2, 0), bw - cw)
    y0 = min(max(cy * bh - ch / 2, 0), bh - ch)
    view = big.crop((int(x0), int(y0), int(x0 + cw), int(y0 + ch))).resize((W, H), Image.BICUBIC)
    return view, (x0 / bw, y0 / bh, z)


def to_screen(pose, cam):
    x0, y0, z = cam
    return {j: ((x - x0) * z, (y - y0) * z) for j, (x, y) in pose.items()}


def walk_pose(t):
    """march in place (march() drifts across the frame; take the drift back out)."""
    return P.shift(P.pose_march(t, 1e9), dx=0.22)


def frames_to_mp4(frame_fn, dur, out, thumb=None, audio=None):
    tmp = tempfile.mkdtemp(prefix="special_")
    n = int(round(dur * FPS))
    for i in range(n):
        im = frame_fn(i / FPS)
        im.save(os.path.join(tmp, "%05d.png" % i))
        if thumb and i == int(n * 0.45):
            im.resize((W // 4, H // 4), Image.LANCZOS).save(thumb)
    cmd = ["ffmpeg", "-y", "-loglevel", "error", "-framerate", str(FPS), "-i", os.path.join(tmp, "%05d.png")]
    if audio:
        cmd += ["-i", audio, "-c:a", "aac", "-b:a", "128k", "-shortest"]
    cmd += ["-c:v", "libx264", "-pix_fmt", "yuv420p", "-movflags", "+faststart", out]
    subprocess.run(cmd, check=True)
    shutil.rmtree(tmp, ignore_errors=True)
    return out


def subtitle(canvas, text, color=(255, 255, 255)):
    f = _font("sub", 38)
    d = ImageDraw.Draw(canvas)
    tw = d.textlength(text, font=f)
    x0, y0 = (W - tw) / 2 - 22, H - 92
    canvas.alpha_composite(Image.new("RGBA", (int(tw + 44), 62), (0, 0, 0, 160)), (int(x0), y0))
    d.text((x0 + 22, y0 + 8), text, font=f, fill=color + (255,))


_F = {}


def _font(key, size):
    if key not in _F:
        _F[key] = cjk_font(size)
    return _F[key]


# ---------------------------------------------------------------- 13 dialogue
LINES = [("A", "你看，这本书讲的是怎么做视频。"), ("B", "现在不用学了，跟它说一句话就行。"),
         ("A", "那我们来试试？"), ("B", "好，开拍！")]
SPEAKERS = {"A": dict(skin="kitten", name="小猫", voice="zh-CN-XiaoxiaoNeural", cx=0.31, side=1, color=(255, 214, 226)),
            "B": dict(skin="tabby", name="虎斑", voice="zh-CN-YunxiNeural", cx=0.69, side=-1, color=(200, 224, 255))}
SR = 24000
LEAD, GAP, TAIL = 0.8, 0.45, 1.2
_DIALOGUE = {}


def _tts(text, voice, mp3):
    import edge_tts

    async def go():
        await edge_tts.Communicate(text, voice).save(mp3)
    asyncio.run(go())


def _decode(mp3):
    raw = subprocess.run(["ffmpeg", "-loglevel", "error", "-i", mp3, "-f", "s16le", "-ac", "1", "-ar", str(SR), "-"],
                         capture_output=True, check=True).stdout
    return array.array("h", raw)


def dialogue_track(workdir, use_tts=True):
    """Returns (segments, envelope per frame, wav path or None, source note)."""
    key = (workdir, use_tts)
    if key in _DIALOGUE:
        return _DIALOGUE[key]
    pcm, segs, note = array.array("h"), [], "edge-tts Xiaoxiao + Yunxi"
    pcm.extend([0] * int(LEAD * SR))
    ok = use_tts
    for k, (who, text) in enumerate(LINES):
        line = None
        if ok:
            try:
                mp3 = os.path.join(workdir, "line%d.mp3" % k)
                _tts(text, SPEAKERS[who]["voice"], mp3)
                line = _decode(mp3)
            except Exception as e:
                print("note: edge-tts failed (%s: %s); silent dialogue, mouths timed from the text" % (e.__class__.__name__, e))
                ok, note = False, "no TTS - mouths timed from the text"
        if line is None:
            n = int((0.30 + 0.23 * len(text)) * SR)
            line = array.array("h", (int(9000 * abs(math.sin(math.pi * (i / SR) / 0.23))) if i < n - SR * 0.2 else 0
                                     for i in range(n)))
        t0 = len(pcm) / SR
        pcm.extend(line)
        segs.append((who, text, t0, len(pcm) / SR))
        pcm.extend([0] * int(GAP * SR))
    pcm.extend([0] * int(TAIL * SR))
    if not use_tts:
        note = "preview - mouths timed from the text"
    hop = SR // FPS
    env = []
    for i in range(0, len(pcm), hop):
        chunk = pcm[i:i + hop]
        env.append(math.sqrt(sum(v * v for v in chunk) / max(1, len(chunk))) if chunk else 0.0)
    peak = sorted(env)[int(len(env) * 0.97)] or 1.0
    env = [min(1.0, e / peak) for e in env]
    wav = None
    if ok:
        wav = os.path.join(workdir, "dialogue.wav")
        with wave.open(wav, "wb") as w:
            w.setnchannels(1); w.setsampwidth(2); w.setframerate(SR); w.writeframes(pcm.tobytes())
    _DIALOGUE[key] = (segs, env, wav, note)
    return _DIALOGUE[key]


def dialogue_frame(t, segs, env, note):
    canvas = Image.new("RGBA", (W, H), (0, 0, 0, 255))
    P.paint_scene(canvas, "library", t)
    i = min(len(env) - 1, int(t * FPS))
    speaking = next((s for s in segs if s[2] <= t <= s[3]), None)
    # slow follower of the envelope drives the gesture
    g = sum(env[max(0, i - k)] for k in range(10)) / 10.0
    for who, sp in SPEAKERS.items():
        talking = speaking is not None and speaking[0] == who
        p = P.shift(dict(REST), dy=0.004 * math.sin(t * 2.2 + (0 if who == "A" else 1.7)))
        p["nose"] = (p["nose"][0] + 0.018 * sp["side"], p["nose"][1])
        if talking:
            a = min(1.0, g * 1.4)
            arm = "l" if sp["side"] > 0 else "r"
            ex, wx = (0.64, 0.67) if sp["side"] > 0 else (0.36, 0.33)
            p[arm + "_elb"] = P.L(p[arm + "_elb"], (ex, 0.47), a)
            p[arm + "_wri"] = P.L(p[arm + "_wri"], (wx, 0.39 + 0.02 * math.sin(t * 7)), a)
        else:
            p = P.shift(p, dy=0.006 * (math.sin(t * 1.3) > 0.95), only=["nose"])   # listener nods now and then
        p = place(p, sp["cx"], 0.95, 0.80)
        m = env[i] if talking else 0.0
        P.draw_puppet(canvas, p, P.SKINS[sp["skin"]], P.head_image(sp["skin"]), mouth=m)
    if speaking:
        sp = SPEAKERS[speaking[0]]
        subtitle(canvas, "%s：%s" % (sp["name"], speaking[1]), sp["color"])
    P.draw_label(canvas, ("Two-person dialogue, lip-synced", note + "  ->  mouth = audio envelope"))
    return canvas.convert("RGB")


def render_dialogue(out, thumb=None):
    work = tempfile.mkdtemp(prefix="dlg_")
    segs, env, wav, note = dialogue_track(work)
    dur = len(env) / FPS
    frames_to_mp4(lambda t: dialogue_frame(t, segs, env, note), dur, out, thumb, audio=wav)
    shutil.rmtree(work, ignore_errors=True)
    return out


def still_dialogue(t):
    segs, env, _, note = dialogue_track(None, use_tts=False)
    return dialogue_frame(t, segs, env, note)


# ---------------------------------------------------------------- 14 stable text
_BIG = {}


def big_street():
    if "street" in _BIG:
        return _BIG["street"]
    bw, bh = W * 2, H * 2
    im = Image.new("RGBA", (bw, bh), (0, 0, 0, 255))
    d = ImageDraw.Draw(im)
    P.vgrad(d, 0, bh * 0.60, (140, 196, 240), (236, 236, 226), 0, bw)
    for k in range(7):
        cx = P.rnd(k, 3) * bw
        d.ellipse((cx - 160, 60 + k * 18, cx + 160, 150 + k * 18), fill=(255, 255, 255))
    d.rectangle((0, bh * 0.80, bw, bh * 0.87), fill=(200, 196, 188))
    for x in range(0, bw, 120):
        d.line((x, bh * 0.80, x, bh * 0.87), fill=(176, 172, 164), width=3)
    P.vgrad(d, bh * 0.87, bh, (90, 92, 100), (60, 62, 70), 0, bw)
    for x in range(0, bw, 260):
        d.rectangle((x + 40, bh * 0.94, x + 170, bh * 0.95), fill=(230, 230, 220))
    # neighbours
    d.rectangle((0, bh * 0.16, bw * 0.30, bh * 0.80), fill=(168, 74, 60))
    for r in range(0, int(bh * 0.64), 36):
        d.line((0, bh * 0.16 + r, bw * 0.30, bh * 0.16 + r), fill=(150, 62, 50), width=2)
    d.rectangle((bw * 0.70, bh * 0.20, bw, bh * 0.80), fill=(84, 120, 160))
    for (x0, x1) in ((0.04, 0.13), (0.17, 0.26), (0.74, 0.84), (0.88, 0.97)):
        for (y0, y1) in ((0.24, 0.40), (0.52, 0.72)):
            d.rectangle((bw * x0, bh * y0, bw * x1, bh * y1), fill=(220, 232, 240), outline=(60, 50, 50), width=8)
    # the bookshop
    d.rectangle((bw * 0.32, bh * 0.14, bw * 0.68, bh * 0.80), fill=(244, 232, 206))
    d.rectangle((bw * 0.32, bh * 0.14, bw * 0.68, bh * 0.80), outline=(40, 96, 70), width=14)
    d.rectangle((bw * 0.38, bh * 0.20, bw * 0.62, bh * 0.37), fill=(250, 244, 226), outline=(36, 90, 64), width=12)
    f1, f2 = cjk_font(116), P.font(52)
    for txt, f, y in (("小貓書店", f1, bh * 0.205), ("OPEN DAILY 9-6", f2, bh * 0.305)):
        tw = d.textlength(txt, font=f)
        d.text((bw * 0.5 - tw / 2, y), txt, font=f, fill=(30, 86, 60))
    for k in range(8):   # awning
        x0 = bw * (0.34 + 0.04 * k)
        d.polygon([(x0, bh * 0.40), (x0 + bw * 0.04, bh * 0.40), (x0 + bw * 0.045, bh * 0.47), (x0 + bw * 0.005, bh * 0.47)],
                  fill=(40, 120, 80) if k % 2 == 0 else (250, 246, 236))
    for (x0, x1) in ((0.345, 0.445), (0.555, 0.655)):   # display windows full of books
        d.rectangle((bw * x0, bh * 0.50, bw * x1, bh * 0.76), fill=(236, 240, 236), outline=(40, 96, 70), width=10)
        for s in range(3):
            y = bh * (0.56 + 0.07 * s)
            bx, k = bw * x0 + 16, 0
            while bx < bw * x1 - 30:
                w_ = 16 + ((s * 7 + k * 5) % 14)
                col = [(190, 70, 60), (60, 100, 160), (210, 170, 60), (70, 140, 100), (130, 90, 150)][(k + s) % 5]
                d.rectangle((bx, y - 50, bx + w_, y), fill=col)
                bx += w_ + 4
                k += 1
            d.rectangle((bw * x0 + 10, y, bw * x1 - 10, y + 8), fill=(120, 90, 60))
    d.rectangle((bw * 0.465, bh * 0.50, bw * 0.535, bh * 0.80), fill=(36, 96, 66))
    d.rectangle((bw * 0.475, bh * 0.52, bw * 0.525, bh * 0.62), fill=(200, 226, 220))
    d.ellipse((bw * 0.522, bh * 0.66, bw * 0.528, bh * 0.675), fill=(230, 200, 90))
    for x in (0.31, 0.69):   # potted plants
        d.rectangle((bw * x - 40, bh * 0.73, bw * x + 40, bh * 0.80), fill=(160, 96, 60))
        d.ellipse((bw * x - 70, bh * 0.60, bw * x + 70, bh * 0.75), fill=(60, 140, 70))
    _BIG["street"] = im
    return im


def street_frame(t):
    a = P.smooth((t - 1.0) / 6.0)
    z = zlerp(3.4, 1.0, a)
    cx = 0.5 + 0.10 * math.sin(math.pi * a)
    cy = lerp(0.285, 0.5, a)
    view, cam = crop_view(big_street(), cx, cy, z)
    canvas = view.convert("RGBA")
    if t >= 4.0:   # door open: dark interior, then the kitten walks out
        x0, y0, zz = cam
        dr = [((0.465 - x0) * zz * W), ((0.50 - y0) * zz * H), ((0.535 - x0) * zz * W), ((0.80 - y0) * zz * H)]
        ImageDraw.Draw(canvas).rectangle(dr, fill=(40, 30, 26))
    if t >= 4.2:
        u = min(1.0, (t - 4.2) / 3.3)
        p = place(walk_pose(t) if u < 1 else dict(REST), lerp(0.50, 0.63, u), lerp(0.80, 0.835, min(1, u * 3)), 0.36)
        P.draw_puppet(canvas, to_screen(p, cam), P.SKINS["kitten"], P.head_image("kitten"))
    P.draw_label(canvas, ("Text stays stable in a moving shot", "vector sign, camera arcs 3.4x -> 1x"))
    return canvas.convert("RGB")


def render_text(out, thumb=None):
    return frames_to_mp4(street_frame, 9.0, out, thumb)


# ---------------------------------------------------------------- 15 one shot, outside to inside
E = (0.38, 0.50, 0.62, 0.74)    # the doorway on the exterior canvas; 16:9 in pixels, like the screen


def big_ramen():
    if "ext" in _BIG:
        return _BIG["ext"], _BIG["noren"], _BIG["ibg"], _BIG["ifg"]
    bw, bh = W * 2, H * 2
    ext = Image.new("RGBA", (bw, bh), (0, 0, 0, 255))
    d = ImageDraw.Draw(ext)
    P.vgrad(d, 0, bh * 0.82, (12, 16, 40), (40, 40, 70), 0, bw)
    for k in range(10):   # neighbouring buildings
        x0 = k * bw / 10
        top = bh * (0.08 + 0.10 * P.rnd(k, 2))
        d.rectangle((x0, top, x0 + bw / 10 - 6, bh * 0.82), fill=(24, 24, 40))
        for wy in range(int(top) + 30, int(bh * 0.78), 70):
            for wx in range(int(x0) + 24, int(x0 + bw / 10) - 50, 64):
                if P.rnd(wx, wy) < 0.35:
                    d.rectangle((wx, wy, wx + 28, wy + 40), fill=(230, 190, 110))
    d.rectangle((bw * 0.24, bh * 0.18, bw * 0.76, bh * 0.82), fill=(70, 40, 26))
    d.rectangle((bw * 0.24, bh * 0.18, bw * 0.76, bh * 0.28), fill=(40, 22, 14))
    f = cjk_font(130)
    txt = "拉麵屋"
    tw = d.textlength(txt, font=f)
    glow = Image.new("RGBA", (bw, bh), (0, 0, 0, 0))
    ImageDraw.Draw(glow).text((bw * 0.5 - tw / 2, bh * 0.180), txt, font=f, fill=(255, 80, 120, 255))
    ext.alpha_composite(glow.filter(ImageFilter.GaussianBlur(14)))
    d.text((bw * 0.5 - tw / 2, bh * 0.180), txt, font=f, fill=(255, 210, 220))
    for x in (0.30, 0.70):   # red lanterns
        d.line((bw * x, bh * 0.28, bw * x, bh * 0.33), fill=(30, 20, 14), width=6)
        g = Image.new("RGBA", (bw, bh), (0, 0, 0, 0))
        ImageDraw.Draw(g).ellipse((bw * x - 120, bh * 0.30, bw * x + 120, bh * 0.50), fill=(255, 90, 50, 120))
        ext.alpha_composite(g.filter(ImageFilter.GaussianBlur(40)))
        d.ellipse((bw * x - 60, bh * 0.33, bw * x + 60, bh * 0.46), fill=(220, 50, 40))
        for k in range(4):
            y = bh * (0.35 + 0.025 * k)
            d.line((bw * x - 56, y, bw * x + 56, y), fill=(160, 30, 24), width=3)
    for (x0, x1) in ((0.27, 0.35), (0.65, 0.73)):   # steamy side windows
        d.rectangle((bw * x0, bh * 0.52, bw * x1, bh * 0.72), fill=(250, 200, 130), outline=(40, 22, 14), width=10)
    d.rectangle((bw * E[0] - 14, bh * E[1] - 14, bw * E[2] + 14, bh * E[3] + 14), outline=(40, 22, 14), width=14)
    P.vgrad(d, bh * 0.82, bh, (34, 34, 48), (20, 20, 30), 0, bw)
    refl = Image.new("RGBA", (bw, bh), (0, 0, 0, 0))
    r = ImageDraw.Draw(refl)
    for x in (0.30, 0.70):
        r.ellipse((bw * x - 70, bh * 0.86, bw * x + 70, bh * 0.98), fill=(255, 80, 50, 110))
    r.rectangle((bw * E[0], bh * 0.84, bw * E[2], bh * 0.96), fill=(255, 200, 120, 70))
    ext.alpha_composite(refl.filter(ImageFilter.GaussianBlur(20)))
    noren = Image.new("RGBA", (bw, bh), (0, 0, 0, 0))
    n = ImageDraw.Draw(noren)
    pw = (E[2] - E[0]) / 3
    for k in range(3):
        x0 = bw * (E[0] + k * pw) + 4
        n.rectangle((x0, bh * E[1], x0 + bw * pw - 8, bh * (E[1] + 0.085)), fill=(30, 40, 110))
    fn = cjk_font(70)
    tn = "拉麵"
    tw = n.textlength(tn, font=fn)
    n.text((bw * 0.5 - tw / 2, bh * (E[1] + 0.015)), tn, font=fn, fill=(250, 250, 250))
    n.rectangle((bw * E[0], bh * E[1] - 10, bw * E[2], bh * E[1] + 4), fill=(90, 60, 30))
    # interior, seen through the doorway and then entered
    ibg = Image.new("RGBA", (bw, bh), (0, 0, 0, 255))
    d = ImageDraw.Draw(ibg)
    P.vgrad(d, 0, bh, (150, 92, 52), (90, 52, 30), 0, bw)
    for k in range(6):   # menu plaques
        x0 = bw * (0.08 + 0.145 * k)
        d.rectangle((x0, bh * 0.10, x0 + bw * 0.11, bh * 0.36), fill=(236, 214, 170), outline=(70, 40, 20), width=8)
        for j in range(4):
            d.rectangle((x0 + 30, bh * (0.14 + 0.05 * j), x0 + bw * 0.11 - 30, bh * (0.14 + 0.05 * j) + 14), fill=(60, 36, 20))
    for x in (0.18, 0.5, 0.82):   # paper lamps
        g = Image.new("RGBA", (bw, bh), (0, 0, 0, 0))
        ImageDraw.Draw(g).ellipse((bw * x - 200, bh * 0.36, bw * x + 200, bh * 0.62), fill=(255, 220, 150, 90))
        ibg.alpha_composite(g.filter(ImageFilter.GaussianBlur(50)))
        d.ellipse((bw * x - 50, bh * 0.40, bw * x + 50, bh * 0.52), fill=(255, 236, 190))
    d.rectangle((0, bh * 0.52, bw, bh * 0.56), fill=(80, 46, 26))
    for k in range(14):   # bowls on the back shelf
        x = bw * (0.04 + 0.07 * k)
        d.chord((x - 40, bh * 0.47, x + 40, bh * 0.55), 0, 180, fill=(240, 240, 236), outline=(160, 40, 40), width=4)
    ifg = Image.new("RGBA", (bw, bh), (0, 0, 0, 0))
    d = ImageDraw.Draw(ifg)
    d.rectangle((0, bh * 0.70, bw, bh * 0.76), fill=(196, 150, 100))
    d.rectangle((0, bh * 0.76, bw, bh), fill=(120, 74, 40))
    for x in range(0, bw, 90):
        d.line((x, bh * 0.76, x, bh), fill=(96, 58, 30), width=4)
    for k, x in enumerate((0.22, 0.40, 0.62, 0.80)):   # ramen on the counter
        d.ellipse((bw * x - 110, bh * 0.66, bw * x + 110, bh * 0.73), fill=(240, 240, 236), outline=(170, 40, 40), width=6)
        d.ellipse((bw * x - 90, bh * 0.67, bw * x + 90, bh * 0.715), fill=(220, 170, 90))
        for j in range(5):
            d.arc((bw * x - 70 + j * 20, bh * 0.675, bw * x - 10 + j * 20, bh * 0.705), 0, 180, fill=(250, 230, 160), width=5)
        d.ellipse((bw * x + 20, bh * 0.675, bw * x + 60, bh * 0.70), fill=(250, 250, 240))
        d.ellipse((bw * x + 32, bh * 0.682, bw * x + 48, bh * 0.694), fill=(240, 170, 40))
    _BIG.update(ext=ext, noren=noren, ibg=ibg, ifg=ifg)
    return ext, noren, ibg, ifg


def chef_pose(t):
    p = P.shift(dict(REST), dy=0.004 * math.sin(t * 2))
    a = 2 * math.pi * t / 1.4
    p["l_elb"] = (0.63, 0.55)
    p["l_wri"] = (0.585 + 0.03 * math.cos(a), 0.63 + 0.02 * math.sin(a))
    p["r_elb"] = (0.39, 0.56)
    p["r_wri"] = (0.45, 0.64)
    return p


def cam_ramen(t):
    if t < 1.5:
        return 1.0, 0.5, 0.5
    if t < 7.0:
        a = P.smooth((t - 1.5) / 5.5)
        return zlerp(1.0, 4.6, a), 0.5, lerp(0.5, 0.62, a)
    a = (t - 7.0) / 3.0
    return zlerp(4.6, 5.6, a), lerp(0.5, 0.53, a), lerp(0.62, 0.60, a)


def ramen_frame(t):
    ext, noren, ibg, ifg = big_ramen()
    z, cx, cy = cam_ramen(t)
    view, cam = crop_view(ext, cx, cy, z)
    canvas = view.convert("RGBA")
    d = ImageDraw.Draw(canvas)
    for i in range(160):   # rain, outside only (the doorway paints over it)
        x = (P.rnd(i) * W * 1.2 + t * 90) % (W + 60) - 30
        y = (P.rnd(i, 1) * H + t * (700 + 300 * P.rnd(i, 2))) % (H + 40) - 20
        d.line((x, y, x - 6, y + 22), fill=(170, 180, 210), width=1)
    x0, y0, zz = cam
    sx0, sy0 = (E[0] - x0) * zz * W, (E[1] - y0) * zz * H
    sx1, sy1 = (E[2] - x0) * zz * W, (E[3] - y0) * zz * H
    vx0, vy0, vx1, vy1 = max(0.0, sx0), max(0.0, sy0), min(float(W), sx1), min(float(H), sy1)
    fill = min(1.0, (sx1 - sx0) / W)
    if vx1 - vx0 > 2 and vy1 - vy0 > 2:
        iw, ih = ibg.size
        fx = lambda v: (v - sx0) / (sx1 - sx0)
        fy = lambda v: (v - sy0) / (sy1 - sy0)
        box = (int(fx(vx0) * iw), int(fy(vy0) * ih), int(fx(vx1) * iw), int(fy(vy1) * ih))
        size = (int(vx1 - vx0), int(vy1 - vy0))
        portal = ibg.crop(box).resize(size, Image.BICUBIC)
        chef = Image.new("RGBA", (W, H), (0, 0, 0, 0))
        cp = place(chef_pose(t), 0.5, 0.97, 0.66)
        cp = {j: ((sx0 + x * (sx1 - sx0)) / W, (sy0 + y * (sy1 - sy0)) / H) for j, (x, y) in cp.items()}
        P.draw_puppet(chef, cp, P.SKINS["ginger"], P.head_image("ginger"))
        portal.alpha_composite(chef.crop((int(vx0), int(vy0), int(vx0) + size[0], int(vy0) + size[1])))
        portal.alpha_composite(ifg.crop(box).resize(size, Image.BICUBIC))
        pd = ImageDraw.Draw(portal)
        for k, x in enumerate((0.22, 0.40, 0.62, 0.80)):   # steam over each bowl
            for j in range(3):
                bx = (sx0 + x * (sx1 - sx0)) - vx0 + (j - 1) * 0.012 * (sx1 - sx0)
                by = (sy0 + 0.64 * (sy1 - sy0)) - vy0
                pts = [(bx + 0.006 * (sx1 - sx0) * math.sin(t * 3 + j + k + s * 0.6), by - s * 0.012 * (sy1 - sy0)) for s in range(8)]
                pd.line(pts, fill=(255, 255, 255, 120), width=max(1, int(0.002 * (sx1 - sx0))))
        dim = 0.35 * (1 - fill)
        if dim > 0:
            portal = Image.blend(portal, Image.new("RGBA", portal.size, (30, 20, 40, 255)), dim)
        canvas.paste(portal, (int(vx0), int(vy0)))
    na = 1 - P.smooth((fill - 0.45) / 0.35)
    if na > 0:
        nv, _ = crop_view(noren, cx, cy, z)
        if na < 1:
            nv.putalpha(nv.getchannel("A").point(lambda v: int(v * na)))
        canvas.alpha_composite(nv)
    P.draw_label(canvas, ("One shot, outside to inside", "camera flies through the doorway; same set seen from both sides"))
    return canvas.convert("RGB")


def render_ramen(out, thumb=None):
    return frames_to_mp4(ramen_frame, 10.0, out, thumb)


# ---------------------------------------------------------------- 16 coastline -> island
ISLE_C = (0.5, 0.5)
THETA0 = 1.05   # the first beach, lower right


def isle_r(th):
    return 0.30 * (1 + 0.16 * math.sin(3 * th + 1.0) + 0.09 * math.sin(5 * th + 2.0) + 0.05 * math.sin(9 * th + 0.4))


def isle_pt(th, k, bw, bh):
    r = isle_r(th) * k * bh
    return (ISLE_C[0] * bw + r * math.cos(th), ISLE_C[1] * bh + r * math.sin(th))


def big_island():
    if "isle" in _BIG:
        return _BIG["isle"]
    bw, bh = W * 4, H * 4
    small = Image.new("RGBA", (W, H), (0, 0, 0, 255))
    s = ImageDraw.Draw(small)
    P.vgrad(s, 0, H, (20, 70, 130), (14, 50, 104))
    halo = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    ImageDraw.Draw(halo).polygon([isle_pt(k / 180 * math.pi, 1.22, W, H) for k in range(360)], fill=(70, 190, 200, 255))
    small.alpha_composite(halo.filter(ImageFilter.GaussianBlur(26)))
    im = small.resize((bw, bh), Image.BICUBIC)
    d = ImageDraw.Draw(im)
    N = 720
    ring = lambda k: [isle_pt(i / N * 2 * math.pi, k, bw, bh) for i in range(N)]
    d.polygon(ring(1.025), fill=(236, 246, 246))           # surf line
    d.polygon(ring(1.0), fill=(238, 214, 160))             # beach
    d.polygon(ring(0.93), fill=(110, 170, 80))             # grass
    for i in range(260):                                   # forest canopy
        th, k = P.rnd(i) * 2 * math.pi, 0.25 + 0.6 * P.rnd(i, 1)
        x, y = isle_pt(th, k, bw, bh)
        r = 40 + 50 * P.rnd(i, 2)
        d.ellipse((x - r, y - r, x + r, y + r), fill=(40 + int(30 * P.rnd(i, 3)), 110 + int(30 * P.rnd(i, 4)), 56))
    pc = (bw * 0.52, bh * 0.46)
    for k, col in ((0.34, (96, 120, 80)), (0.22, (120, 116, 100)), (0.12, (150, 146, 136)), (0.05, (246, 246, 250))):
        pts = [(pc[0] + isle_r(i / 90 * math.pi + 2) * k * bh * 0.9 * math.cos(i / 90 * math.pi),
                pc[1] + isle_r(i / 90 * math.pi + 2) * k * bh * 0.9 * math.sin(i / 90 * math.pi)) for i in range(180)]
        d.polygon(pts, fill=col)
    for i in range(40):                                    # rocky headland
        th = -0.45 + 0.25 * P.rnd(i)
        x, y = isle_pt(th, 0.96 + 0.08 * P.rnd(i, 1), bw, bh)
        r = 14 + 22 * P.rnd(i, 2)
        d.ellipse((x - r, y - r * 0.7, x + r, y + r * 0.7), fill=(120, 118, 112))
    for i in range(26):                                    # village in the bay
        th = 2.30 + 0.22 * P.rnd(i)
        x, y = isle_pt(th, 0.80 + 0.12 * P.rnd(i, 1), bw, bh)
        col = [(200, 70, 60), (230, 210, 180), (90, 130, 190)][i % 3]
        d.rectangle((x - 18, y - 14, x + 18, y + 14), fill=col)
    jx, jy = isle_pt(2.40, 1.0, bw, bh)
    d.line((jx, jy, jx - 240, jy + 60), fill=(110, 80, 50), width=14)
    _BIG["isle"] = im
    return im


def island_frame(t):
    big = big_island()
    a = P.smooth(t / 9.0)
    bx = ISLE_C[0]                                         # the first beach, in canvas fractions + isle_r(THETA0) * 0.975 * math.cos(THETA0) * (H / W)
    by = ISLE_C[1] + isle_r(THETA0) * 0.985 * math.sin(THETA0)
    z = zlerp(5.0, 1.0, a)
    cx, cy = lerp(bx, 0.5, a), lerp(by - 0.06 / 5.0, 0.5, a)
    view, cam = crop_view(big, cx, cy, z)
    canvas = view.convert("RGBA")
    d = ImageDraw.Draw(canvas)
    x0, y0, zz = cam
    for k in range(6):                                     # sailboats
        sx = ((0.10 + 0.16 * k + 0.004 * t * (1 + k % 3)) % 1.0 - x0) * zz * W
        sy = ((0.12 + 0.76 * P.rnd(k, 5)) - y0) * zz * H
        if 0.30 < (0.10 + 0.16 * k) % 1.0 < 0.70 and 0.2 < 0.12 + 0.76 * P.rnd(k, 5) < 0.8:
            continue
        s = 5 * zz
        d.polygon([(sx, sy - 3 * s), (sx, sy), (sx + 2 * s, sy)], fill=(250, 250, 250))
        d.rectangle((sx - 1.6 * s, sy, sx + 2.4 * s, sy + 0.6 * s), fill=(120, 70, 40))
    fade = P.smooth((z - 1.7) / 1.0)                       # the waver fades out as the island comes in
    if fade > 0:
        p = place(P.pose_wave_step_bow(2.6 + t * 0.9 % 2.0, 9), bx, by, 0.11)
        layer = Image.new("RGBA", (W, H), (0, 0, 0, 0))
        P.draw_puppet(layer, to_screen(p, cam), P.SKINS["kitten"], P.head_image("kitten"))
        if fade < 1:
            layer.putalpha(layer.getchannel("A").point(lambda v: int(v * fade)))
        canvas.alpha_composite(layer)
    cl = Image.new("RGBA", (W, H), (0, 0, 0, 0))           # clouds thicken with altitude
    c = ImageDraw.Draw(cl)
    alt = 1 - (z - 1) / 4
    for k in range(5):
        x = (P.rnd(k, 8) * W * 1.4 + t * (16 + 8 * k)) % (W + 400) - 200
        y = 80 + P.rnd(k, 9) * (H - 200)
        for j in range(3):
            c.ellipse((x + j * 60 - 120, y - 40 - (j % 2) * 20, x + j * 60 + 60, y + 40), fill=(255, 255, 255, int(120 * alt)))
    canvas.alpha_composite(cl.filter(ImageFilter.GaussianBlur(12)))
    P.draw_label(canvas, ("Coastline grown into an island", "camera pulls back 5x -> 1x from the first beach"))
    return canvas.convert("RGB")


def render_island(out, thumb=None):
    return frames_to_mp4(island_frame, 9.0, out, thumb)


# name, renderer, still function, preview time
SPECIALS = [
    ("13_dialogue", render_dialogue, still_dialogue, 3.0),
    ("14_stable_text", render_text, street_frame, 5.2),
    ("15_one_shot", render_ramen, ramen_frame, 4.6),
    ("16_island", render_island, island_frame, 4.0),
]
