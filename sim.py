"""로봇 팔 끝 패드에 드론 착륙시키기.

  python sim.py --motion static               멈춘 패드(위치는 seed마다 바뀜)
  python sim.py --motion circle --speed 0.3   움직이는 패드
  python sim.py --motion random --view        창을 띄워 보기
  python sim.py --motion line --video a.mp4   영상 저장
  python sim.py --motion circle --trials 20   성공률 재기
"""
import argparse
import os
import sys
from multiprocessing import get_context

os.environ.setdefault("LP_NUM_THREADS", "1")    # GPU 없는 PC에서 여러 개를 동시에 돌릴 때 빠르다
if sys.platform.startswith("linux") and "DISPLAY" not in os.environ:
    os.environ.setdefault("MUJOCO_GL", "egl")
import mujoco
import numpy as np
from arm import HOME, Arm, Motion
from drone import Flight, Pilot, Vision
from scene import IMG_H, IMG_W, LEG_Z, PAD_HALF, build

CAM_DT, CAM_DELAY = .05, .05     # 카메라 20Hz, 영상 처리 지연 50ms
LINK_DT, LINK_DELAY = .02, .02   # 팔 -> 드론 통신 50Hz, 지연 20ms
MOTOR_LAG = .03                  # 모터 추력이 명령을 따라가는 시간 상수 [s]


def run(motion="static", speed=.3, seed=0, link=True, view=False, tmax=20., wind=.3):
    rng = np.random.default_rng(seed)
    m = build(); d = mujoco.MjData(m)
    arm, path = Arm(m, d), Motion(motion, speed, rng)
    bid, dt = m.body("uav_x2").id, m.opt.timestep
    ang, r = rng.uniform(-np.pi, np.pi), rng.uniform(1.5, 2.5)
    q0 = m.joint(m.body_jntadr[bid]).qposadr[0]
    v0 = m.joint(m.body_jntadr[bid]).dofadr[0]
    d.qpos[q0:q0+7] = [r*np.cos(ang) + .5, r*np.sin(ang), rng.uniform(1.8, 2.6), 1, 0, 0, 0]
    mujoco.mj_forward(m, d)

    fly, pilot, eye = Flight(m), Pilot(link), Vision()
    cam = mujoco.Renderer(m, IMG_H, IMG_W)
    cam.scene.flags[mujoco.mjtRndFlag.mjRND_SHADOW] = 0
    cam.scene.flags[mujoco.mjtRndFlag.mjRND_REFLECTION] = 0
    viewer = None
    if view:
        import time
        from mujoco import viewer as mjviewer
        viewer = mjviewer.launch_passive(m, d); wall = time.time()

    bias = np.r_[rng.uniform(-.3, .3, 2), rng.uniform(-.15, .15)]   # 드론 자기 위치의 치우침(GPS 오차 흉내)
    gust = np.zeros(3); mail, frames, log = [], [], []
    leg = {m.geom(f"uav_leg{i}").id for i in range(4)}; padg = m.geom("pad").id
    last_rgb = np.zeros((IMG_H, IMG_W, 3), np.uint8)
    thrust = np.full(4, fly.mass * 9.81 / 4)
    t_land = None; crashed = False; verr = []
    for n in range(int(tmax / dt)):
        t = d.time
        if n % 5 == 0:                      # 팔 100Hz
            arm.track(*path(t, t_land), 5 * dt)
        R = d.xmat[bid].reshape(3, 3)
        p = d.xpos[bid] + bias + rng.normal(0, .01, 3)
        v = d.qvel[v0:v0+3] + rng.normal(0, .03, 3)
        om = d.qvel[v0+3:v0+6] + rng.normal(0, .01, 3)
        pad_true = d.site_xpos[arm.site].copy()

        if link and n % int(LINK_DT / dt) == 0:
            pp, pv = arm.report()
            mail.append((t + LINK_DELAY, pp + rng.normal(0, .005, 3), pv + rng.normal(0, .01, 3)))
        while mail and mail[0][0] <= t:
            _, pp, pv = mail.pop(0)
            if t - pilot.last_seen > 1.0:   # 마커가 안 보일 때만 팔이 알려 준 위치를 쓴다
                pilot.kf.see_position(pp, LINK_DELAY, .4)
            pilot.kf.see_velocity(pv, LINK_DELAY, .02)
        if not link and n == 0:             # 통신이 없으면 대략의 작업 위치만 안다
            pilot.kf.see_position(HOME, 0, .4)

        if n % int(CAM_DT / dt) == 0 and pilot.state != "착지":
            cam.update_scene(d, camera="uav_down"); last_rgb = cam.render()
            rel = eye(last_rgb)
            if rel is not None:
                verr.append(np.linalg.norm(d.xpos[bid] + R @ rel - pad_true))
                frames.append((t + CAM_DELAY, p + R @ rel, abs(rel[2])))
        while frames and frames[0][0] <= t:
            _, z, dist = frames.pop(0)
            if t - pilot.last_seen > 1.0:   # 처음 보는 순간 위치를 크게 고칠 수 있게
                pilot.kf.P[0, 0] += .3
            pilot.kf.see_position(z, CAM_DELAY, .01 + .02 * dist)
            pilot.last_seen = t

        pairs = {frozenset(map(int, c.geom)) for c in d.contact[:d.ncon]}
        touching = sum(frozenset((g, padg)) in pairs for g in leg) >= 2
        acc = pilot.step(t, dt, p, v, touching)
        cmd = np.zeros(4) if acc is None else fly(acc, R, om)
        thrust += (cmd - thrust) * dt / MOTOR_LAG
        d.ctrl[fly.act] = thrust
        gust += -gust * dt / 1.0 + wind * np.sqrt(2 * dt / 1.0) * rng.normal(size=3)
        d.xfrc_applied[bid, :3] = gust

        if pilot.state == "착지" and t_land is None:
            t_land = t
            tilt = float(np.degrees(np.arccos(np.clip(R[2, 2], -1, 1))))
            impact = float(np.linalg.norm(d.qvel[v0:v0+3] - arm.report()[1]))
            off_land = float(np.linalg.norm((d.xpos[bid] - pad_true)[:2]))
        mujoco.mj_step(m, d)
        if d.xpos[bid][2] < .3 or R[2, 2] < .3:
            crashed = True
        if n % 2 == 0:
            log.append(dict(t=t, qpos=d.qpos.copy(), drone=d.xpos[bid].copy(), pad=pad_true, state=pilot.state))
        if viewer:
            if not viewer.is_running():
                break
            if n % 10 == 0:
                viewer.sync(); time.sleep(max(0, d.time - (time.time() - wall)))
        if crashed or (t_land is not None and t > t_land + 4):
            break
    rel = d.xpos[bid] - d.site_xpos[arm.site]
    off = float(np.linalg.norm(rel[:2]))
    ok = bool(t_land is not None and not crashed and off < .15 and abs(rel[2] + LEG_Z) < .03)
    cam.close()
    if viewer: viewer.close()
    return dict(seed=seed, ok=ok, t=t_land, offset=off, slip=abs(off - off_land) if t_land else None,
                impact=impact if t_land else None, tilt=tilt if t_land else None, aborts=pilot.aborts, crashed=crashed,
                vision_err=float(np.median(verr)) if verr else None, log=log, state=pilot.state)


def _job(kw):
    r = run(**kw); r.pop("log"); return r


def trials(n, jobs, **kw):
    with get_context("spawn").Pool(jobs) as pool:
        return pool.map(_job, [dict(kw, seed=s) for s in range(n)], chunksize=1)


if __name__ == "__main__":
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("--motion", choices=["static", "line", "circle", "random"], default="static")
    a.add_argument("--speed", type=float, default=.3, help="패드 최고 속도 [m/s]")
    a.add_argument("--seed", type=int, default=0)
    a.add_argument("--trials", type=int, default=0)
    a.add_argument("--jobs", type=int, default=4)
    a.add_argument("--no-link", action="store_true", help="팔이 위치를 알려 주지 않고 카메라만 사용")
    a.add_argument("--wind", type=float, default=.3, help="바람 힘의 표준편차 [N]")
    a.add_argument("--video"); a.add_argument("--view", action="store_true")
    o = a.parse_args()
    kw = dict(motion=o.motion, speed=o.speed, link=not o.no_link, wind=o.wind)
    if o.trials:
        rs = trials(o.trials, o.jobs, **kw)
        for r in rs:
            print({k: (round(x, 3) if isinstance(x, float) else x) for k, x in r.items()})
        good = [r for r in rs if r["ok"]]
        print(f"성공 {len(good)}/{len(rs)}", end="")
        if good:
            print(f"  중심 오차 평균 {np.mean([r['offset'] for r in good])*100:.1f}cm"
                  f"  착륙까지 평균 {np.mean([r['t'] for r in good]):.1f}초")
    else:
        r = run(seed=o.seed, view=o.view, **kw); log = r.pop("log")
        if o.video:
            from render_video import save
            save(o.video, [dict(log=log, motion=o.motion, speed=o.speed)])
        print("성공" if r["ok"] else "실패", r)
