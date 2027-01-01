"""드론 여러 대의 비행 기록을 1080p 영상으로 만든다. bench_fleet.py --video가 부른다."""
import imageio
import mujoco
import numpy as np
from PIL import Image, ImageDraw
from fleet import LOOKS
from render_video import BLUE, FPS, H, INK, ORANGE, SOFT, W, add_trail, font

KO = dict(yellow="노란", blue="파란", green="초록", pink="분홍")
SWATCH = dict(yellow=(240, 200, 30), blue=(70, 165, 235), green=(85, 190, 75), pink=(240, 105, 160))
STAGE = {"대기": "대기", "이동": "이동 (VLA)", "접근": "착륙 접근", "정렬": "착륙 정렬", "하강": "하강", "착지": "착지"}


def overlay(img, x, r, t, asking):
    base = Image.fromarray(img).convert("RGBA")
    lay = Image.new("RGBA", base.size, (0, 0, 0, 0)); d = ImageDraw.Draw(lay)
    white = (255, 255, 255, 230)
    big, mid, small = font(38), font(28), font(23)
    if r.get("text"):
        line = f"“{r['text']}”"
        wide = max(d.textlength(line, big), 620) + 64
        d.rounded_rectangle((40, 36, 40 + wide, 176), 18, fill=white)
        d.text((72, 56), line, INK, big)
        d.text((72, 120), "VLM이 사진을 보고 배정하는 중" if asking else "VLM 배정 완료", ORANGE if asking else SOFT, mid)
    n, cw, ch = len(x["shot"]), 372, 279
    step = (H - 36) // n
    for i in range(n):
        left, top = W - cw - 42, 30 + i * step; low = top + ch
        goal, mode = r["plan"].get(i + 1, "wait"), x["mode"][i]
        d.rounded_rectangle((left - 6, top - 6, left + cw + 6, low + 54), 18, fill=white)
        lay.paste(Image.fromarray(x["shot"][i]).resize((cw, ch)), (left, top))
        d.ellipse((left + 8, low + 14, left + 32, low + 38), fill=tuple(int(255 * c) for c in LOOKS[i]), outline=SOFT)
        d.text((left + 40, low + 9), f"{i+1}번", INK, mid)
        if asking:
            continue
        if goal == "wait":
            d.text((left + 100, low + 12), "기다림", SOFT, small)
        else:
            d.rounded_rectangle((left + 98, low + 9, left + 204, low + 43), 10, fill=SWATCH[goal])
            d.text((left + 151, low + 26), f"{KO[goal]} 패드", INK, small, anchor="mm")
            d.text((left + 214, low + 12), STAGE[mode], BLUE if mode == "이동" else ORANGE, small)
    return np.asarray(Image.alpha_composite(base, lay).convert("RGB"))


def save(path, fl, r):
    log, m = fl.log, fl.m
    d, main = mujoco.MjData(m), mujoco.Renderer(m, H, W)
    times = np.array([x["t"] for x in log])
    cam = mujoco.MjvCamera()
    wait = r.get("think", 1.)
    out = imageio.get_writer(path, fps=FPS, macro_block_size=8, codec="libx264", quality=None, output_params=["-crf", "24", "-movflags", "+faststart"])
    for t in np.arange(0, times[-1], 1 / FPS):
        k = min(int(np.searchsorted(times, t)), len(log) - 1)
        x = log[k]
        d.qpos[:] = x["qpos"]; mujoco.mj_forward(m, d)
        cam.lookat[:] = [.22, .05, .58]
        cam.distance, cam.elevation, cam.azimuth = 2.6, -26, 84 + 1. * t
        main.update_scene(d, camera=cam)
        for i, c in enumerate(LOOKS[:fl.count]):
            if x["mode"][i] not in ("대기", "착지"):
                add_trail(main.scene, [log[j]["p"][i] for j in range(max(0, k - 400), k + 1, 12)], c, .004)
        out.append_data(overlay(main.render(), x, r, t, t < wait))
    out.close(); main.close()
