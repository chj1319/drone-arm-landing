"""로봇 팔 끝 패드에 드론 착륙시키기.

  python sim.py --motion static               멈춘 패드(위치는 seed마다 바뀜)
  python sim.py --motion circle --speed 0.15  움직이는 패드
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
import hardware as AF
from arm import HOME, Arm, Catch, Motion
from drone import GRAVITY, PC_DT, TELE, Flight, Pilot, SelfFilter, Vision, ground_rise
from scene import LOOKS, PAD_HALF, build

from hardware import CAM_DT, L, MAX_OFF, MAX_SIDE, MAX_SINK, MAX_SLIP, MAX_TILT
LINK_DT, LINK_DELAY = .02, .02   # 팔 -> PC 통신 50Hz, 지연 20ms
POLICY_EVERY = 10                # 학습한 보정값은 50Hz로 갱신


def rotvec(e):
    """작은 회전 벡터 -> 회전 행렬."""
    q, R = np.zeros(4), np.zeros(9)
    mujoco.mju_axisAngle2Quat(q, e / max(np.linalg.norm(e), 1e-9), np.linalg.norm(e)); mujoco.mju_quat2Mat(R, q)
    return R.reshape(3, 3)


class Sim:
    """착륙 한 번. reset()으로 시작하고 tick()을 부를 때마다 2ms씩 나아간다.

    fast=True면 카메라 화면을 그리지 않고, 실제 인식기에서 잰 만큼 오차를 섞은 패드 위치를 드론에 준다(학습용).
    """
    def __init__(self, wind=AF.GUST, tmax=20., hold=4., fast=False, catch=False, frame=AF.AIRFRAME, look="tag"):
        """look: 패드 그림(scene.LOOKS). "tag"가 아니면 신경망(padnet.py)이 패드를 찾는다."""
        self.f = frame
        self.catch_on = catch               # 팔이 착지를 도울지
        self.wind, self.tmax, self.hold, self.fast = wind, tmax, hold, fast
        self.m = m = build(frame, look); self.d = mujoco.MjData(m)
        self.dt, self.bid = m.opt.timestep, m.body("uav").id
        j = m.joint(m.body_jntadr[self.bid])
        self.q0, self.v0 = j.qposadr[0], j.dofadr[0]
        self.rotors = [m.site(f"uav_thrust{i+1}").id for i in range(4)]
        self.legs = {m.geom(f"uav_leg{i}").id for i in range(4)}; self.padg = m.geom("pad").id
        self.fly, self.cam = Flight(m, frame), None
        if look == "tag" or fast:
            self.eye = Vision(frame.cam)
        else:
            from padnet import PadVision
            self.eye = PadVision(frame.cam, look)

    def reset(self, motion="static", speed=.1, seed=0):
        rng = self.rng = np.random.default_rng(seed)
        self.eye_rng = np.random.default_rng([seed, 1])
        m, d, q0 = self.m, self.d, self.q0
        mujoco.mj_resetData(m, d)
        self.arm, self.path = Arm(m, d), Motion(motion, speed, rng)
        x, y, z = rng.uniform(*AF.START)
        d.qpos[q0:q0+7] = [HOME[0] + x, y * rng.choice([-1, 1]), z, 1, 0, 0, 0]
        mujoco.mj_forward(m, d)
        self.catch, self.calls, self.call = Catch(), [], None
        self.randomize(rng)

    def randomize(self, rng):
        """드론의 상태를 처음으로 돌리고, 비행마다 달라지는 값을 새로 뽑는다."""
        self.pilot = Pilot(self.f); self.fly.spin = np.zeros(3)
        self.sync, self.expo = rng.uniform(-AF.ATT_SYNC, AF.ATT_SYNC), rng.uniform(*AF.CAM_EXPO)
        self.cam_late, self.wifi_late = rng.uniform(*AF.CAM_LATE), rng.uniform(*AF.WIFI_LATE)
        self.guess = self.cam_late + AF.CAM_JIT / 2 + rng.uniform(-AF.LATE_ERR, AF.LATE_ERR)       # PC가 아는 카메라 지연
        # 이번 비행에서 기체 설정과 실제가 다른 정도. 드론은 모른다
        self.power = rng.uniform(1 - AF.THRUST_ERR, 1 + AF.THRUST_ERR) * rng.uniform(1 - AF.MOTOR_ERR, 1 + AF.MOTOR_ERR, 4)
        self.ground, self.rise = AF.GROUND * rng.uniform(1 - AF.GROUND_ERR, 1 + AF.GROUND_ERR), 0.
        self.lag = self.f.motor_lag * rng.uniform(*AF.LAG_ERR)
        self.tip = rotvec(np.radians(rng.uniform(-1, 1, 3) * [AF.TILT_ERR, AF.TILT_ERR, AF.YAW_ERR]))
        a, w = rng.uniform(-np.pi, np.pi), AF.WIND * np.sqrt(rng.uniform())
        self.breeze = np.array([w * np.cos(a), w * np.sin(a), 0.])
        self.shot = np.zeros((AF.CAM_H, AF.CAM_W), np.uint8)
        self.gust, self.mail, self.frames, self.log, self.verr = np.zeros(3), [], [], [], []
        self.thrust = np.full(4, self.fly.mass * 9.81 / 4)
        self.on, self.rel_v, self.hit, self.spot = False, np.zeros(3), np.zeros(3), np.zeros(2)
        self.t0 = 0.                        # 착륙을 시작한 시각
        self.n, self.t_land, self.crashed, self.done = 0, None, False, False
        self.arm_info = np.zeros(9)
        self.low, self.lean = False, 0.
        self.me = SelfFilter([self.pilot.lead, self.pilot.lead, self.f.motor_lag])
        self.ups = [np.array([0., 0., 1.])] * (TELE + 1)
        self.orders, self.order, self.u = [], GRAVITY * self.fly.mass, np.zeros(3)      # 가는 중인 명령, 드론이 따르는 명령, PC가 마지막에 보낸 가속도
        self.p, self.v, self.up = np.zeros(3), np.zeros(3), np.array([0., 0., 1.])

    def look(self):
        """드론 카메라가 잰 패드 위치(몸체 좌표). 못 찾으면 None."""
        d, x, R = self.d, self.d.xpos[self.bid], self.d.xmat[self.bid].reshape(3, 3)
        pad, R_pad = d.site_xpos[self.arm.site], d.site_xmat[self.arm.site].reshape(3, 3)
        if self.fast:
            return self.eye.imitate(x, R, pad, R_pad, self.eye_rng)
        v, om = d.qvel[self.v0:self.v0+3] - self.arm.report()[1], d.qvel[self.v0+3:self.v0+6]
        self.shot = self.shoot(R_pad.T @ (x - pad), R_pad.T @ R, R_pad.T @ v, om, self.expo, self.eye_rng)
        k, near = self.pilot, None
        if self.me.ready and d.time - k.last_seen < .5:
            near = (self.tip @ R).T @ (k.kf.x[0] - self.me.p)
        return self.eye(self.shot, R_pad.T @ self.tip @ R, near)        # 패드의 방향은 팔의 관절 각도로 안다

    def shoot(self, x, R, v, om, expo, rng):
        """지금 장면을 드론 카메라로 찍은 흑백 화면. x, R, v, om은 패드에서 본 드론의 상태."""
        if self.cam is None:
            self.cam = mujoco.Renderer(self.m, 2 * AF.CAM_H, 2 * AF.CAM_W)
            for f in (mujoco.mjtRndFlag.mjRND_SHADOW, mujoco.mjtRndFlag.mjRND_REFLECTION):
                self.cam.scene.flags[f] = 0
        self.cam.update_scene(self.d, camera="uav_down")
        return self.eye.spoil(self.cam.render(), x, R, v, om, expo, rng)

    def sense(self):
        """PC, 50Hz: 도착한 화면과 팔의 보고로 드론과 패드를 추정한다. 명령이 드론에 닿을 때(약 20ms 뒤)의 값으로 맞춰 둔다."""
        t, kf, k = self.d.time, self.pilot.kf, self.pilot
        while self.mail and self.mail[0][0] <= t:
            _, pp, pv = self.mail.pop(0)
            kf.see_position(pp, LINK_DELAY, .005)       # 패드의 위치는 팔의 관절 각도로 안다
            kf.see_velocity(pv, LINK_DELAY, .02)
        while self.frames and self.frames[0][0] <= t:
            came, rel, late = self.frames.pop(0)
            age = t - came + self.guess + (late - self.cam_late - AF.CAM_JIT / 2 if AF.CAM_STAMP else 0.)
            if rel is not None:             # 패드가 드론에서 rel만큼 떨어져 보였으니, 드론은 패드에서 그 반대쪽에 있다
                self.me.see(kf.ago(age) - rel, age)
                k.last_seen = t
        kf.predict(PC_DT)
        up = self.tip @ self.d.xmat[self.bid].reshape(3, 3)[:, 2] + self.rng.normal(0, np.radians(AF.ATT_NOISE), 3)
        self.ups = [*self.ups[1:], up]      # 드론이 보낸 자세. 0번이 지금 쓸 수 있는 것
        if k.state != "착지":
            pad = kf.x[0]
            self.rise = ground_rise(self.f, self.me.p[2] - self.f.leg - pad[2], np.hypot(*(self.me.p - pad)[:2])) if self.me.ready else 0.
            self.me.predict(self.u, self.ups[0], self.rise)
        self.p, self.v = self.me.p, self.me.v
        g = self.me.a + GRAVITY; self.up = g / np.sqrt(g @ g)

    def think(self, act=None):
        """PC, 50Hz: 착륙 판단과 비행 제어. 자세와 추력 명령을 Wi-Fi로 보낸다. act는 더할 보정값 [수평 가속도 x, y, 하강 속도]."""
        k, t = self.pilot, self.d.time
        if not self.me.ready:
            acc = np.zeros(3)
        elif t - k.last_seen > k.LOST and k.state != "착지" and k.drop is None:      # 패드를 못 보는 채로 날아가 버리지 않게 한다
            acc = np.array([0, 0, -k.FALL]) if t - k.last_seen < k.CUT else None
        else:
            acc = k.step(t, PC_DT, self.p, self.v, float(np.degrees(np.arccos(min(self.up[2], 1.)))), self.me.b[2], act)
            if acc is not None:
                acc[2] -= self.rise
        self.send(np.zeros(3) if acc is None else self.fly.aim(acc, k.tilt))
        if k.state == "착지" and self.t_land is None:
            self.t_land = t

    def send(self, f):
        """PC: 추력 벡터 f [N]를 Wi-Fi로 보낸다. 0이면 모터를 끄라는 명령이다."""
        rng = self.rng
        self.u = f / self.fly.mass - GRAVITY
        late = self.wifi_late + rng.uniform(0, AF.WIFI_JIT)
        if rng.uniform() >= AF.WIFI_MISS or not f.any():       # 모터를 끄는 명령은 받을 때까지 되풀이한다고 본다
            self.orders.append((self.d.time + late, f))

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
        """PC -> 팔: 낮게 내려왔으니 도와 달라는 요청과, 추가로 바라는 패드 속도(20ms 뒤 도착)."""
        k = self.pilot
        gap = self.p - k.kf.x[0]
        self.low = k.state in ("정렬", "하강") and gap[2] - self.f.leg < (Catch.HIGH if self.low else Catch.LOW)
        self.calls.append((self.d.time + LINK_DELAY, (np.zeros(3) if extra is None else extra) if self.low else None))

    def hear_arm(self):
        """팔 -> PC: 팔이 얼마나 벗어나 있는지와 원래 궤적의 속도. 한 번 전(20ms 전)에 보낸 값을 받는다."""
        old = self.arm_info
        self.arm_info = np.r_[self.catch.o / Catch.RANGE, self.catch.v / Catch.SPEED, self.path(self.d.time, self.t_land)[1] / .3]
        return old

    def feel(self, pad, true_R):
        """다리가 패드에 닿았는지 보고, 닿는 순간의 속도 차와 기울기를 기록한다. 튕겼다가 다시 닿으면 더 나쁜 쪽을 남긴다."""
        d, t = self.d, self.d.time
        legs = {a if b == self.padg else b for a, b in d.contact.geom.tolist() if self.padg in (a, b)} & self.legs if d.ncon else ()
        if legs and not self.on:            # rel_v는 부딪히기 직전 단계에서 잰 값이다
            tilt = np.degrees(np.arccos(np.clip(true_R[2, 2], -1, 1)))
            self.hit = np.maximum(self.hit, [abs(self.rel_v[2]), np.hypot(*self.rel_v[:2]), tilt])
            if self.t_land is None:
                self.spot = (d.xpos[self.bid] - pad)[:2]
        self.on = bool(legs)
        self.rel_v = d.qvel[self.v0:self.v0+3] - self.arm.report()[1]

    def lift(self, true_R, pad):
        """모터마다 실제로 나오는 추력. 프로펠러가 패드 위에 가까이 있을수록 커진다(지면 효과)."""
        r, x = self.f.rotor, (self.d.site_xpos[self.rotors] - pad) @ self.d.site_xmat[self.arm.site].reshape(3, 3)
        over = np.clip((PAD_HALF + r - np.abs(x[:, :2])) / (2 * r), 0, 1).prod(axis=1) * (x[:, 2] > 0)     # 패드 위에 걸친 비율
        near = r / (4 * np.maximum(x[:, 2], .5 * r))
        return self.thrust * self.power * (1 + self.ground * over * near**2)

    def tick(self):
        """물리 한 단계."""
        d, dt, rng, bid, v0, n = self.d, self.dt, self.rng, self.bid, self.v0, self.n
        t = d.time
        if n % 5 == 0:                      # 팔 100Hz
            self.move_arm(t, 5 * dt)
        true_R = d.xmat[bid].reshape(3, 3).copy()
        pad_true = d.site_xpos[self.arm.site].copy()
        if n % int(LINK_DT / dt) == 0:
            pp, pv = self.arm.report()
            self.mail.append((t + LINK_DELAY, pp + rng.normal(0, .003, 3), pv + rng.normal(0, .01, 3)))
        if n % round(CAM_DT / dt) == 0 and self.pilot.state != "착지":
            rel = self.look()
            if rel is not None:             # 드론이 보낸 자세로 방향을 맞춘다. 자세는 치우쳐 있고 화면과 시각도 조금 어긋난다
                om = d.qvel[v0+3:v0+6]
                rel = self.tip @ true_R @ rotvec(om * self.sync) @ rel
                self.verr.append(np.linalg.norm(rel - (pad_true - d.xpos[bid])))
            late = self.cam_late + rng.uniform(0, AF.CAM_JIT)
            if rng.uniform() >= AF.CAM_MISS:
                self.frames.append((t + late, rel, late))

        self.feel(pad_true, true_R)
        while self.orders and self.orders[0][0] <= t:
            self.order = self.orders.pop(0)[1]
        R = self.tip @ true_R               # 드론이 아는 자세에는 치우침이 있다
        cmd = self.fly(self.order, R, d.qvel[v0+3:v0+6] + rng.normal(0, .01, 3)) if self.order[2] > 0 else np.zeros(4)
        self.thrust += (cmd - self.thrust) * dt / self.lag
        d.ctrl[self.fly.act] = self.lift(true_R, pad_true)
        self.gust += -self.gust * dt / 1.0 + self.wind * np.sqrt(2 * dt / 1.0) * rng.normal(size=3)
        d.xfrc_applied[bid, :3] = self.gust + self.breeze
        if d.xpos[bid][2] - pad_true[2] < 1.5 * L:
            self.lean = max(self.lean, float(np.degrees(np.arccos(min(true_R[2, 2], 1.)))))

        mujoco.mj_step(self.m, d)
        self.n += 1
        if d.xpos[bid][2] < HOME[2] - .16 or d.xmat[bid][8] < .3:
            self.crashed = True
        if n % 2 == 0 and not self.fast:
            self.log.append(dict(t=t, qpos=d.qpos.copy(), drone=d.xpos[bid].copy(), pad=pad_true, state=self.pilot.state, img=self.shot, tags=self.eye.last[0]))
        # 제한 시간 안에 내려앉아야 하고, 내린 뒤에는 hold초를 끝까지 버텨야 한다
        self.done = self.crashed or (d.time > self.t_land + self.hold if self.t_land is not None else d.time >= self.tmax)

    def result(self):
        rel = self.d.xpos[self.bid] - self.d.site_xpos[self.arm.site]
        off = float(np.linalg.norm(rel[:2]))
        stay = bool(self.t_land is not None and not self.crashed and off < MAX_OFF and abs(rel[2] - self.f.leg) < .012)
        sink, side, tilt = map(float, self.hit)
        slip = float(np.linalg.norm(rel[:2] - self.spot))
        why = [k for k, bad in (("세게 닿음", sink > MAX_SINK), ("옆으로 밀리며 닿음", side > MAX_SIDE), ("기울어 닿음", tilt > MAX_TILT), ("미끄러짐", slip > MAX_SLIP)) if bad]
        why = why if stay else ["추락" if self.crashed else "시간 초과" if self.t_land is None else "중심에서 벗어남"]
        return dict(ok=stay and not why, stay=stay, why=why, t=self.t_land, offset=off, slip=slip, sink=sink, side=side, tilt=tilt, lean=self.lean, aborts=self.pilot.aborts,
                    late=self.pilot.late, crashed=self.crashed,
                    vision_err=float(np.median(self.verr)) if self.verr else None, log=self.log, state=self.pilot.state)

    def close(self):
        if self.cam:
            self.cam.close(); self.cam = None


_sims = {}


def run(motion="static", speed=.1, seed=0, view=False, tmax=20., wind=AF.GUST, fast=False, policy=None, catch=False, frame=AF.AIRFRAME, look="tag"):
    """착륙 한 번을 끝까지 돌린다. policy는 학습한 보정값 파일(.npz) 경로, catch=True면 팔이 착지를 돕는다.

    frame에는 hardware.Airframe이나 설정을 준다. "random"이면 seed마다 다른 기체로 난다.
    """
    if frame == "random":
        frame = AF.random_airframe(np.random.default_rng([seed, 2])); _sims.clear()
    frame = AF.DRONES.get(frame, frame)
    key = (wind, tmax, fast, catch, frame, look)
    s = _sims.get(key) or _sims.setdefault(key, Sim(wind, tmax, fast=fast, catch=catch, frame=frame, look=look))   # 장면을 한 번만 만든다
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
            s.sense(); extra = None
            if brain:
                out = brain(observe(s, brain.joint)); act, extra = out[:3], out[3:] if brain.joint else None
            if catch:
                s.ask_arm(extra)
            s.think(act)
        s.tick()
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
    a.add_argument("--speed", type=float, default=.1, help="패드 최고 속도 [m/s]")
    a.add_argument("--seed", type=int, default=0)
    a.add_argument("--trials", type=int, default=0)
    a.add_argument("--jobs", type=int, default=4)
    a.add_argument("--wind", type=float, default=AF.GUST, help="바람 힘의 표준편차 [N]")
    a.add_argument("--fast", action="store_true", help="카메라 화면 대신 오차를 섞은 위치값 사용(빠름)")
    a.add_argument("--catch", action="store_true", help="드론이 낮게 내려오면 팔이 패드를 조금 움직여 받아 준다")
    a.add_argument("--policy", help="학습한 보정값 파일(.npz)")
    a.add_argument("--drone", choices=[*AF.DRONES, "random"], default="flix", help="기체. random은 seed마다 크기, 무게, 힘이 다르다")
    a.add_argument("--pad", choices=LOOKS, default="tag", help="패드 그림: tag는 ArUco 태그, h는 헬기장 H, plain은 테두리 띠만(신경망을 따로 학습해야 한다)")
    a.add_argument("--video"); a.add_argument("--view", action="store_true")
    o = a.parse_args()
    kw = dict(motion=o.motion, speed=o.speed, wind=o.wind, fast=o.fast, policy=o.policy, catch=o.catch, frame=o.drone, look=o.pad)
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
            save(o.video, [dict(log=log, motion=o.motion, speed=o.speed, drone=o.drone, look=o.pad)])
        print("성공" if r["ok"] else "실패", r)
