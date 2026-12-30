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
from arm import HOME, Arm, Catch, Motion
from drone import Flight, Pilot, Vision
from scene import IMG_H, IMG_W, LEG_Z, PAD_HALF, build

CAM_DT, CAM_DELAY = .05, .05     # 카메라 20Hz, 영상 처리 지연 50ms
LINK_DT, LINK_DELAY = .02, .02   # 팔 -> 드론 통신 50Hz, 지연 20ms
POLICY_EVERY = 10                # 학습한 보정값은 50Hz로 갱신
MOTOR_LAG = .03                  # 모터 추력이 명령을 따라가는 시간 상수 [s]


class Sim:
    """착륙 한 번. reset()으로 시작하고 tick()을 부를 때마다 2ms씩 나아간다.

    fast=True면 카메라 화면을 그리지 않고, 실제 인식기에서 잰 만큼 오차를 섞은 패드 위치를 드론에 준다(학습용).
    """
    def __init__(self, link=True, wind=.3, tmax=20., hold=4., fast=False, catch=False):
        self.catch_on = catch               # 팔이 착지를 도울지
        self.link, self.wind, self.tmax, self.hold, self.fast = link, wind, tmax, hold, fast
        self.m = m = build(); self.d = mujoco.MjData(m)
        self.dt, self.bid = m.opt.timestep, m.body("uav_x2").id
        j = m.joint(m.body_jntadr[self.bid])
        self.q0, self.v0 = j.qposadr[0], j.dofadr[0]
        self.legs = {m.geom(f"uav_leg{i}").id for i in range(4)}; self.padg = m.geom("pad").id
        self.fly, self.eye, self.cam = Flight(m), Vision(), None

    def reset(self, motion="static", speed=.3, seed=0):
        rng = self.rng = np.random.default_rng(seed)
        self.eye_rng = np.random.default_rng([seed, 1])
        m, d, q0 = self.m, self.d, self.q0
        mujoco.mj_resetData(m, d)
        self.arm, self.path = Arm(m, d), Motion(motion, speed, rng)
        ang, r = rng.uniform(-np.pi, np.pi), rng.uniform(1.5, 2.5)
        d.qpos[q0:q0+7] = [r*np.cos(ang) + .5, r*np.sin(ang), rng.uniform(1.8, 2.6), 1, 0, 0, 0]
        mujoco.mj_forward(m, d)
        self.pilot = Pilot(self.link)
        self.bias = np.r_[rng.uniform(-.3, .3, 2), rng.uniform(-.15, .15)]   # 드론 자기 위치의 치우침(GPS 오차 흉내)
        self.gust, self.mail, self.frames, self.log, self.verr = np.zeros(3), [], [], [], []
        self.thrust = np.full(4, self.fly.mass * 9.81 / 4)
        self.n, self.t_land, self.land, self.crashed, self.done = 0, None, {}, False, False
        self.catch, self.arm_info, self.calls, self.call = Catch(), np.zeros(9), [], None
        self.low = False
        self.p = d.xpos[self.bid] + self.bias
        self.v, self.R = np.zeros(3), np.eye(3)

    def look(self):
        """드론 카메라가 잰 패드 위치(몸체 좌표). 못 찾으면 None."""
        if self.fast:
            return self.eye.imitate(self.d.xpos[self.bid], self.R, self.d.site_xpos[self.arm.site],
                                    self.d.site_xmat[self.arm.site].reshape(3, 3), self.eye_rng)
        if self.cam is None:
            self.cam = mujoco.Renderer(self.m, IMG_H, IMG_W)
            for f in (mujoco.mjtRndFlag.mjRND_SHADOW, mujoco.mjtRndFlag.mjRND_REFLECTION):
                self.cam.scene.flags[f] = 0
        self.cam.update_scene(self.d, camera="uav_down")
        return self.eye(self.cam.render())

    def move_arm(self, t, dt):
        """패드의 다음 목표. 팔이 돕는 모드에서는 드론이 무선으로 보낸 요청에 맞춰 궤적에서 조금 벗어난다."""
        p, v = self.path(t, self.t_land)
        if self.catch_on:
            while self.calls and self.calls[0][0] <= t:
                self.call = self.calls.pop(0)[1]
            self.catch.watch(p, dt)
            on = self.call is not None if self.t_land is None else t < self.t_land + .8
            want = self.catch.rule(p, v, on, dt)
            if self.t_land is None and on:
                want = want + self.call
            self.catch.step(want, dt)
            p, v = p + self.catch.o, v + self.catch.v
        self.arm.track(p, v, dt)

    def ask_arm(self, extra=None):
        """드론 -> 팔: 낮게 내려왔으니 도와 달라는 요청과, 추가로 바라는 패드 속도(20ms 뒤 도착)."""
        k = self.pilot
        gap = self.p - k.kf.x[0]
        self.low = k.state in ("정렬", "하강") and gap[2] + LEG_Z < (Catch.HIGH if self.low else Catch.LOW)
        self.calls.append((self.d.time + LINK_DELAY, (np.zeros(3) if extra is None else extra) if self.low else None))

    def hear_arm(self):
        """팔 -> 드론: 팔이 얼마나 벗어나 있는지와 원래 궤적의 속도. 한 번 전(20ms 전)에 보낸 값을 받는다."""
        old = self.arm_info
        self.arm_info = np.r_[self.catch.o / Catch.RANGE, self.catch.v / Catch.SPEED, self.path(self.d.time, self.t_land)[1] / .7]
        return old

    def tick(self, act=None):
        """물리 한 단계. act는 착륙 판단에 더할 보정값 [수평 가속도 x, y, 하강 속도]."""
        d, dt, rng, pilot, bid, v0, n = self.d, self.dt, self.rng, self.pilot, self.bid, self.v0, self.n
        t = d.time
        if n % 5 == 0:                      # 팔 100Hz
            self.move_arm(t, 5 * dt)
        R = self.R = d.xmat[bid].reshape(3, 3).copy()
        p = self.p = d.xpos[bid] + self.bias + rng.normal(0, .01, 3)
        v = self.v = d.qvel[v0:v0+3] + rng.normal(0, .03, 3)
        om = d.qvel[v0+3:v0+6] + rng.normal(0, .01, 3)
        pad_true = d.site_xpos[self.arm.site].copy()

        if self.link and n % int(LINK_DT / dt) == 0:
            pp, pv = self.arm.report()
            self.mail.append((t + LINK_DELAY, pp + rng.normal(0, .005, 3), pv + rng.normal(0, .01, 3)))
        while self.mail and self.mail[0][0] <= t:
            _, pp, pv = self.mail.pop(0)
            if t - pilot.last_seen > 1.0:   # 마커가 안 보일 때만 팔이 알려 준 위치를 쓴다
                pilot.kf.see_position(pp, LINK_DELAY, .4)
            pilot.kf.see_velocity(pv, LINK_DELAY, .02)
        if not self.link and n == 0:        # 통신이 없으면 대략의 작업 위치만 안다
            pilot.kf.see_position(HOME, 0, .4)

        if n % int(CAM_DT / dt) == 0 and pilot.state != "착지":
            rel = self.look()
            if rel is not None:
                self.verr.append(np.linalg.norm(d.xpos[bid] + R @ rel - pad_true))
                self.frames.append((t + CAM_DELAY, p + R @ rel, abs(rel[2])))
        while self.frames and self.frames[0][0] <= t:
            _, z, dist = self.frames.pop(0)
            if t - pilot.last_seen > 1.0:   # 처음 보는 순간 위치를 크게 고칠 수 있게
                pilot.kf.P[0, 0] += .3
            pilot.kf.see_position(z, CAM_DELAY, .01 + .02 * dist)
            pilot.last_seen = t

        touching = d.ncon > 1 and sum((a in self.legs and b == self.padg) or (b in self.legs and a == self.padg)
                                      for a, b in {tuple(g) for g in d.contact.geom.tolist()}) >= 2
        acc = pilot.step(t, dt, p, v, touching, act)
        cmd = np.zeros(4) if acc is None else self.fly(acc, R, om)
        self.thrust += (cmd - self.thrust) * dt / MOTOR_LAG
        d.ctrl[self.fly.act] = self.thrust
        self.gust += -self.gust * dt / 1.0 + self.wind * np.sqrt(2 * dt / 1.0) * rng.normal(size=3)
        d.xfrc_applied[bid, :3] = self.gust

        if pilot.state == "착지" and self.t_land is None:
            self.t_land = t
            self.land = dict(tilt=float(np.degrees(np.arccos(np.clip(R[2, 2], -1, 1)))),
                             impact=float(np.linalg.norm(d.qvel[v0:v0+3] - self.arm.report()[1])),
                             off=float(np.linalg.norm((d.xpos[bid] - pad_true)[:2])))
        mujoco.mj_step(self.m, d)
        self.n += 1
        if d.xpos[bid][2] < .3 or d.xmat[bid][8] < .3:
            self.crashed = True
        if n % 2 == 0 and not self.fast:
            self.log.append(dict(t=t, qpos=d.qpos.copy(), drone=d.xpos[bid].copy(), pad=pad_true, state=pilot.state))
        # 제한 시간 안에 내려앉아야 하고, 내린 뒤에는 hold초를 끝까지 버텨야 한다
        self.done = self.crashed or (d.time > self.t_land + self.hold if self.t_land is not None else d.time >= self.tmax)

    def result(self):
        rel = self.d.xpos[self.bid] - self.d.site_xpos[self.arm.site]
        off = float(np.linalg.norm(rel[:2]))
        ok = bool(self.t_land is not None and not self.crashed and off < .15 and abs(rel[2] + LEG_Z) < .03)
        return dict(ok=ok, t=self.t_land, offset=off, slip=abs(off - self.land["off"]) if self.land else None,
                    impact=self.land.get("impact"), tilt=self.land.get("tilt"), aborts=self.pilot.aborts,
                    late=self.pilot.late, crashed=self.crashed,
                    vision_err=float(np.median(self.verr)) if self.verr else None, log=self.log, state=self.pilot.state)

    def close(self):
        if self.cam:
            self.cam.close(); self.cam = None


_sims = {}


def run(motion="static", speed=.3, seed=0, link=True, view=False, tmax=20., wind=.3, fast=False, policy=None, catch=False):
    """착륙 한 번을 끝까지 돌린다. policy는 학습한 보정값 파일(.npz) 경로, catch=True면 팔이 착지를 돕는다."""
    key = (link, wind, tmax, fast, catch)
    s = _sims.get(key) or _sims.setdefault(key, Sim(link, wind, tmax, fast=fast, catch=catch))   # 장면을 한 번만 만든다
    s.reset(motion, speed, seed)
    brain = None
    if policy:
        from policy import Policy, observe
        brain = Policy(policy)
    viewer, act = None, None
    if view:
        import time
        from mujoco import viewer as mjviewer
        viewer = mjviewer.launch_passive(s.m, s.d); wall = time.time()
    while not s.done:
        if s.n % POLICY_EVERY == 0:
            extra = None
            if brain:
                out = brain(observe(s, brain.joint)); act, extra = out[:3], out[3:] if brain.joint else None
            if catch:
                s.ask_arm(extra)
        s.tick(act)
        if viewer:
            if not viewer.is_running():
                break
            if s.n % 10 == 0:
                viewer.sync(); time.sleep(max(0, s.d.time - (time.time() - wall)))
    if viewer: viewer.close()
    return dict(seed=seed, **s.result())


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
    a.add_argument("--fast", action="store_true", help="카메라 화면 대신 오차를 섞은 위치값 사용(빠름)")
    a.add_argument("--catch", action="store_true", help="드론이 낮게 내려오면 팔이 패드를 조금 움직여 받아 준다")
    a.add_argument("--policy", help="학습한 보정값 파일(.npz)")
    a.add_argument("--video"); a.add_argument("--view", action="store_true")
    o = a.parse_args()
    kw = dict(motion=o.motion, speed=o.speed, link=not o.no_link, wind=o.wind, fast=o.fast, policy=o.policy, catch=o.catch)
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
