"""기록된 비행을 고화질 영상으로 만든다. python render_video.py demo.mp4 이면 세 장면짜리 데모."""
import os
import sys
from multiprocessing import get_context

if sys.platform.startswith("linux") and "DISPLAY" not in os.environ:
    os.environ.setdefault("MUJOCO_GL", "egl")
import cv2
import imageio
import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from drone import Vision
from hardware import AIRFRAME, DRONES, CAM_H, CAM_W
from scene import HERE, build

W, H, FPS = 1920, 1080, 30
FONTS = ["/usr/share/fonts/truetype/nanum/NanumSquareB.ttf", "/usr/share/fonts/truetype/nanum/NanumGothicBold.ttf",
         "C:/Windows/Fonts/malgunbd.ttf", "/System/Library/Fonts/AppleSDGothicNeo.ttc"]
NAMES = {"static": "멈춘 패드", "line": "좌우로 움직이는 패드", "circle": "원을 그리는 패드", "random": "불규칙하게 움직이는 패드"}
STEPS = ["접근", "정렬", "하강", "착지"]
INK, SOFT, ORANGE, BLUE = (24, 32, 46), (96, 108, 124), (232, 108, 32), (28, 110, 200)


def font(size):
    for f in FONTS:
        if os.path.exists(f):
            return ImageFont.truetype(f, size)
    return ImageFont.load_default(size)


def smooth(x, sec, dt):
    """앞뒤로 고르게 평균 내어 카메라가 부드럽게 움직이게 한다."""
    n = max(int(sec / dt) | 1, 3)
    k = np.hanning(n + 2)[1:-1]; k /= k.sum()
    pad = np.pad(x, ((n // 2, n // 2), (0, 0)), mode="edge")
    return np.column_stack([np.convolve(pad[:, i], k, "valid") for i in range(x.shape[1])])


def schedule(log):
    """영상 프레임마다 쓸 (기록 번호, 느린 화면인지). 착지 순간은 4배 느리게 한 번 더 보여 준다."""
    t = np.array([x["t"] for x in log])
    land = next((x["t"] for x in log if x["state"] == "착지"), None)
    out = [(min(np.searchsorted(t, s), len(t) - 1), False) for s in np.arange(0, t[-1], 1 / FPS)]
    if land:
        out += [(min(np.searchsorted(t, s), len(t) - 1), True) for s in np.arange(land - .55, land + .25, 1 / FPS / 4)]
    return out


def add_trail(scene, pts, rgb, width):
    for i in range(len(pts) - 1):
        if scene.ngeom >= scene.maxgeom:
            return
        a = (i + 1) / len(pts)
        g = scene.geoms[scene.ngeom]
        mujoco.mjv_initGeom(g, mujoco.mjtGeom.mjGEOM_CAPSULE, np.zeros(3), np.zeros(3), np.eye(3).ravel(),
                            np.array([*rgb, .75 * a], np.float32))
        mujoco.mjv_connector(g, mujoco.mjtGeom.mjGEOM_CAPSULE, width, pts[i], pts[i + 1])
        g.emission = .5
        scene.ngeom += 1


def hud(img, pip, x, scene, slow):
    base = Image.fromarray(img).convert("RGBA")
    lay = Image.new("RGBA", base.size, (0, 0, 0, 0)); d = ImageDraw.Draw(lay)
    white = (255, 255, 255, 225)
    speed = "" if scene["motion"] == "static" else f"최고 초속 {scene['speed']:.1f}m"
    title = scene.get("title") or NAMES[scene["motion"]]
    name = {"litewing": "LiteWing", "flix": "Flix"}.get(scene.get("drone"), "")
    f1, f2, f3 = font(46), font(28), font(24)
    speed = ", ".join(filter(None, (name, speed)))
    width = max(d.textlength(title, f1), 470) + 64
    d.rounded_rectangle((48, 48, 48 + width, 254 if speed else 214), 18, fill=white)
    d.text((80, 72), title, INK, f1)
    y = 134
    if speed:
        d.text((80, y), speed, SOFT, f2); y += 44
    now = STEPS.index(x["state"])
    for i, s in enumerate(STEPS):
        cx = 80 + i * 122
        on, done = i == now, i < now
        d.rounded_rectangle((cx, y + 8, cx + 108, y + 52), 22, fill=ORANGE if on else (222, 228, 235) if done else (242, 244, 247))
        d.text((cx + 54, y + 30), s, "white" if on else INK if done else (165, 174, 186), f3, anchor="mm")
    if slow:
        d.rounded_rectangle((W - 48 - 250, 48, W - 48, 108), 18, fill=INK)
        d.text((W - 48 - 125, 78), "4배 느리게", "white", f2, anchor="mm")
    else:
        pw, ph = 576, 324
        x0, y0 = W - 48 - pw, 48
        mask = Image.new("L", (pw, ph), 0); ImageDraw.Draw(mask).rounded_rectangle((0, 0, pw, ph), 16, fill=255)
        d.rounded_rectangle((x0 - 6, y0 - 6, x0 + pw + 6, y0 + ph + 56), 20, fill=white)
        lay.paste(Image.fromarray(cv2.resize(pip, (pw, ph), interpolation=cv2.INTER_AREA)), (x0, y0), mask)
        d.text((x0 + 8, y0 + ph + 12), "위에 고정한 웹캠", INK, f2)
    rel = x["drone"] - x["pad"]
    off, high = np.linalg.norm(rel[:2]) * 100, max(rel[2] - AIRFRAME.leg, 0) * 100
    d.rounded_rectangle((48, H - 158, 48 + 470, H - 48), 18, fill=white)
    for i, (lab, val, c) in enumerate((("패드 중심에서", off, BLUE), ("패드 위 높이", high, INK))):
        cx = 80 + i * 225
        d.text((cx, H - 140), lab, SOFT, f3)
        d.text((cx, H - 108), f"{val:.0f}cm", c, f1)
    return np.asarray(Image.alpha_composite(base, lay).convert("RGB"))


def _chunk(a):
    """프레임 묶음 하나를 그린다."""
    scene, frames, idx, part = a
    log, dt = scene["log"], scene["log"][1]["t"] - scene["log"][0]["t"]
    m = build(DRONES.get(scene.get("drone"), AIRFRAME)); d = mujoco.MjData(m); eye = Vision()
    main, small = mujoco.Renderer(m, H, W), mujoco.Renderer(m, CAM_H, CAM_W)
    F = mujoco.mjtRndFlag
    main.scene.flags[F.mjRND_FOG] = 1
    small.scene.flags[F.mjRND_SHADOW] = small.scene.flags[F.mjRND_REFLECTION] = 0   # sim.py의 카메라와 같은 화면
    drone, pad = np.array([x["drone"] for x in log]), np.array([x["pad"] for x in log])
    sd, sp = smooth(drone, 1.2, dt), smooth(pad, 1.6, dt)
    cam = mujoco.MjvCamera()
    out = imageio.get_writer(part, fps=FPS, macro_block_size=8, codec="libx264", quality=None, output_params=["-crf", "17"])
    for n in idx:
        k, slow = frames[n]
        x = log[k]
        d.qpos[:] = x["qpos"]; mujoco.mj_forward(m, d)
        gap = np.linalg.norm(sd[k] - sp[k])
        if slow:
            cam.lookat[:] = sp[k] + [0, 0, .03]
            cam.distance, cam.elevation, cam.azimuth = .60, -9, 128 + 10 * (x["t"] - log[0]["t"]) % 360
        else:
            cam.lookat[:] = .62 * sp[k] + .38 * sd[k] + [0, 0, -.06]
            cam.distance, cam.elevation, cam.azimuth = .95 + .75 * gap, -13, 128 + 3.0 * x["t"]
        main.update_scene(d, camera=cam)
        if not slow and x["state"] != "착지":
            s = slice(max(0, k - int(1.6 / dt)), k + 1, max(int(.04 / dt), 1))
            add_trail(main.scene, drone[s], (.15, .50, .95), .0025)
        img = main.render()
        pip = None
        if not slow:
            small.update_scene(d, camera="webcam"); pip = small.render().copy()
            eye(pip); c, ids = eye.last
            if ids is not None:
                for q in c:
                    cv2.polylines(pip, [np.round(q).astype(int)], True, (240, 120, 40), 10, cv2.LINE_AA)
        out.append_data(hud(img, pip, x, scene, slow))
    out.close()
    return part


def save(path, scenes, jobs=None):
    jobs = jobs or min(os.cpu_count() or 2, 4)
    work = []
    for i, sc in enumerate(scenes):
        fr = schedule(sc["log"])
        for j, idx in enumerate(np.array_split(np.arange(len(fr)), jobs)):
            work.append((sc, fr, idx, f"{path}.{i:02d}{j:02d}.mp4"))
    with get_context("spawn").Pool(jobs) as p:
        parts = p.map(_chunk, work, chunksize=1)
    out = imageio.get_writer(path, fps=FPS, macro_block_size=8, codec="libx264", quality=None, output_params=["-crf", "27", "-movflags", "+faststart"])
    for part in parts:
        for f in imageio.get_reader(part):
            out.append_data(f)
        os.remove(part)
    out.close()


if __name__ == "__main__":
    import sim
    scenes = []
    for drone, motion, speed, seed in (("litewing", "circle", .2, 1), ("litewing", "random", .3, 0), ("flix", "random", .3, 3)):
        r = sim.run(motion, speed, seed, policy=os.path.join(HERE, "policy_joint.npz"), catch=True, frame=drone)
        print(drone, motion, speed, "성공" if r["ok"] else "실패", f"중심 오차 {r['offset']*100:.1f}cm")
        scenes.append(dict(log=r["log"], motion=motion, speed=speed, drone=drone))
    save(sys.argv[1] if len(sys.argv) > 1 else "demo.mp4", scenes)
