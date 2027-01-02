"""드론 여러 대가 한 줄로 놓인 팔 여러 대의 패드에 나눠 내려앉는다.

  python fleet.py --seed 0                    정답 길잡이로(모델 없이 비행만 확인)
  python fleet.py --seed 0 --video a.mp4      영상 저장

PC가 세 단계로 나눠 맡는다.
  1. 배정: 위에서 찍은 사진과 명령문으로 드론마다 갈 패드를 정한다(vlm.py).
  2. 이동: 드론마다 자기 카메라 화면과 지시문을 보고 그 패드 위까지 간다(vla.py). 드론끼리 가까워지면 PC가 막는다.
  3. 착륙: 패드 위에 오면 지금까지 쓰던 착륙 판단과 학습한 정책(policy_joint.npz)이 내려앉힌다.
이동할 때의 위치는 바닥에 붙인 태그로 안다. 드론에 새로 다는 부품은 없다.
"""
import argparse
import os
import sys

os.environ.setdefault("LP_NUM_THREADS", "1")
if sys.platform.startswith("linux") and "DISPLAY" not in os.environ:
    os.environ.setdefault("MUJOCO_GL", "egl")
import cv2
import mujoco
import numpy as np
import hardware as AF
from arm import HOME, Arm, Catch, Motion
from drone import CORNERS, GRAVITY, K, PC_DT, R_BC, Flight, PadFilter, Pilot, Vision, _self_gains, clamp, ground_rise
from hardware import AIRFRAME, CAM_DT, CAM_W, PAD_HALF, MAX_SIDE, MAX_SINK, MAX_TILT
from policy import Policy, observe
from scene import DICT, HERE, add_drone, add_pad_look, arm_with_pad, pad_image, stage
from sim import LINK_DELAY, LINK_DT, POLICY_EVERY, Sim, rotvec

N = 3                                   # 드론과 팔의 수
GAP = .75                               # 팔 사이 간격 [m]
COLORS = {"yellow": (255, 221, 60), "blue": (110, 195, 255), "green": (125, 225, 115), "pink": (255, 140, 185)}     # 패드 바탕색. 색종이나 컬러 인쇄
ITEMS = ("box", "ball", "cup")          # 패드를 차지하고 있을 수 있는 물건
LOOKS = [(.90, .20, .16), (.16, .36, .90), (.95, .95, .95), (.55, .25, .75)]          # 드론 색(보기용)
PER_PAD = 13                            # 패드 하나가 쓰는 마커 수. 패드 j의 번호는 13j부터
FLOOR_ID, FLOOR_TAG, FLOOR_Z = 60, .25, -.012      # 바닥 태그: 첫 번호, 한 변(A3에 인쇄) [m], 높이
FLOOR_ERR = .005                        # 바닥 태그와 팔 받침을 놓을 때의 위치 오차 [m] [가정]
CRUISE, READY = .99, .42                # 이동을 시작하는 높이, 착륙 판단에 넘기는 높이(패드 기준) [m]
SPEED = .5                              # 이동 속도 [m/s]
CLEAR = .42                             # 드론끼리 지킬 수평 거리 [m]
FLOOR_K = _self_gains(noise=.02)         # 높은 곳에서 바닥 태그로 잴 때는 오차가 커서 천천히 고친다
WASH, WASH_R = .35, .12                 # 다른 드론 바로 아래에서 눌리는 힘(무게의 비율)과 그 범위 [m] [가정]
PARK = .8                               # 기다리는 드론이 물러나 있는 곳: 패드 줄에서 옆으로 [m]
GIVE_UP = 30.                           # 이 시간 안에 패드 위에 오지 못하면 실패 [s]


def bases(n=N):
    """팔 받침의 위치. 패드들이 x축을 따라 원점을 가운데로 한 줄로 놓인다."""
    return np.array([[(j - (n - 1) / 2) * GAP - HOME[0], 0., 0.] for j in range(n)])


def floor_tags(n=N):
    """바닥 태그 번호 -> 중심 x, y."""
    xs = (np.arange(n + 1) - n / 2) * GAP
    return {FLOOR_ID + i: xy for i, xy in enumerate([(x, y) for y in (-.46, .46) for x in xs])}


def build_fleet(n=N, f=AIRFRAME, look="tag"):
    G = mujoco.mjtGeom
    s = mujoco.MjSpec()
    stage(s)
    s.stat.center, s.stat.extent = [0, 0, .3], 1.2
    s.visual.global_.offheight = 1200       # survey()가 1600x1200으로 그린 뒤 줄인다
    for j, base in enumerate(bases(n)):
        arm = arm_with_pad()
        pad = arm.body("pad")
        top = .002
        for name, kind, size, z, rgba in (("box", G.mjGEOM_BOX, [.045, .035, .03], .03, [.62, .42, .22, 0]),
                                          ("ball", G.mjGEOM_SPHERE, [.04, 0, 0], .04, [.85, .12, .10, 0]),
                                          ("cup", G.mjGEOM_CYLINDER, [.032, .04, 0], .04, [.45, .20, .65, 0])):
            pad.add_geom(name=name, type=kind, size=size, pos=[0, 0, top + z], rgba=rgba, mass=0, contype=0, conaffinity=0)
        s.attach(arm, prefix=f"a{j}_", frame=s.worldbody.add_frame(pos=base))
        for c, rgb in COLORS.items():
            add_pad_look(s, f"pad{j}_{c}", pad_image(800, j * PER_PAD, rgb, look))
        s.geom(f"a{j}_pad").material = f"pad{j}_yellow"
    for i, (x, y) in floor_tags(n).items():
        img = np.full((320, 320), 255, np.uint8); img[25:-25, 25:-25] = cv2.aruco.generateImageMarker(DICT, i, 270)
        add_pad_look(s, f"floor{i}", cv2.cvtColor(img, cv2.COLOR_GRAY2RGB))
        h = FLOOR_TAG / 2 * 320 / 270
        s.worldbody.add_geom(type=G.mjGEOM_BOX, size=[h, h, .001], pos=[x, y, FLOOR_Z], material=f"floor{i}", contype=0, conaffinity=0)
    for i in range(n):
        add_drone(s, f, f"u{i}", LOOKS[i])
    return s.compile()


def guide(p, pad):
    """정답 길잡이: 드론과 패드의 진짜(또는 추정) 위치 -> 갈 속도와, 착륙에 넘겨도 되는지. VLA는 이것을 흉내 내어 배운다."""
    d, h = pad[:2] - p[:2], p[2] - pad[2]
    far = float(np.hypot(*d))
    want = min(READY + .6 * max(far - .1, 0.), CRUISE)        # 멀수록 높이 날아 패드가 화면에서 벗어나지 않게 한다
    v = np.r_[d * min(1.2, SPEED / max(far, 1e-6)), clamp(1.5 * (want - h), -.35, .35)]
    return v, far < .10 and h < READY + .08


class Bay:
    """팔 한 대와 패드. 궤적과 착지 돕기는 sim.py와 같다."""
    move_arm = Sim.move_arm

    def __init__(self, fleet, j):
        self.fleet, self.j, self.base = fleet, j, bases(fleet.count)[j]
        m = fleet.m
        self.padg = m.geom(f"a{j}_pad").id
        self.items = {k: m.geom(f"a{j}_{k}").id for k in ITEMS}
        if fleet.look == "tag":
            self.eye = Vision(fleet.f.cam, j * PER_PAD)
        else:
            from padnet import PadVision
            self.eye = PadVision(fleet.f.cam, fleet.look)

    def reset(self, motion, speed, rng, color, item):
        m, f = self.fleet.m, self.fleet
        self.color, self.item, self.rng = color, item, rng
        m.geom_matid[self.padg] = m.material(f"pad{self.j}_{color}").id
        for k, g in self.items.items():
            m.geom_rgba[g, 3] = k == item
            m.geom_contype[g] = m.geom_conaffinity[g] = k == item
        self.arm = Arm(m, f.d, f"a{self.j}_", self.base)
        local = Motion(motion, speed, rng)
        def path(t, t_land=None):
            p, v = local(t, t_land)
            return p + self.base, v
        self.path = path
        self.catch_on, self.catch, self.calls, self.call, self.t_land = True, Catch(), [], None, None
        self.catch.mid = HOME + self.base
        self.kf, self.mail, self.owner = PadFilter(8.), [], None
        self.off = np.r_[rng.uniform(-FLOOR_ERR, FLOOR_ERR, 2), 0.]       # 팔 받침을 잘못 놓은 만큼 PC가 아는 위치도 틀린다

    def report(self, t, rng):
        p, v = self.arm.report()
        self.mail.append((t + LINK_DELAY, p + self.off + rng.normal(0, .003, 3), v + rng.normal(0, .01, 3)))

    def sense(self, t):
        while self.mail and self.mail[0][0] <= t:
            _, p, v = self.mail.pop(0)
            self.kf.see_position(p, LINK_DELAY, .005)
            self.kf.see_velocity(v, LINK_DELAY, .02)
        self.kf.predict(PC_DT)


class Craft(Sim):
    """드론 한 대. 센서와 추정, 착륙은 Sim의 것을 그대로 쓰고, 이동 단계와 바닥 태그를 더했다."""
    def __init__(self, fleet, i):
        m, name = fleet.m, f"u{i}"
        self.fleet, self.i, self.m, self.d, self.f = fleet, i, m, fleet.d, fleet.f
        self.dt, self.bid = m.opt.timestep, m.body(name).id
        j = m.joint(m.body_jntadr[self.bid])
        self.q0, self.v0 = j.qposadr[0], j.dofadr[0]
        self.rotors = [m.site(f"{name}_thrust{k+1}").id for k in range(4)]
        self.legs = {m.geom(f"{name}_leg{k}").id for k in range(4)}
        self.geoms = {g for g in range(m.ngeom) if m.geom_bodyid[g] == self.bid}
        self.fly, self.cam_name = Flight(m, self.f, name), name + "_down"
        self.tmax, self.hold, self.wind, self.fast = 20., 4., AF.GUST, False

    arm = property(lambda s: s.near().arm)
    padg = property(lambda s: s.near().padg)
    catch = property(lambda s: s.bay.catch)
    path = property(lambda s: s.bay.path)
    calls = property(lambda s: s.bay.calls)

    def near(self):
        """맡은 패드. 아직 없으면 가장 가까운 패드."""
        if self.bay:
            return self.bay
        x = self.d.xpos[self.bid]
        return min(self.fleet.bays, key=lambda b: abs(self.d.site_xpos[b.arm.site][0] - x[0]))

    def reset(self, p, rng, eye_rng):
        d, q0 = self.d, self.q0
        self.rng, self.eye_rng, self.bay = rng, eye_rng, None
        d.qpos[q0:q0+7] = [*p, 1, 0, 0, 0]
        self.hold_at, self.mode, self.why_not, self.idle = np.array(p), "대기", None, False
        self.wish, self.psi, self.turns = np.zeros(3), 0., 0
        self.randomize(rng)
        self.phase, self.shots = int(rng.integers(0, 25)), []
        self.shot = np.zeros((AF.CAM_H, AF.CAM_W, 3), np.uint8)

    def look(self):
        """카메라 한 장(컬러)과 거기서 잰 것. ('바닥', 드론에서 본 기준점, 기준점의 위치, 방향 오차) 또는 ('패드', 패드까지의 벡터, None, None)."""
        fl, d = self.fleet, self.d
        x, R = d.xpos[self.bid], d.xmat[self.bid].reshape(3, 3)
        v, om = d.qvel[self.v0:self.v0+3], d.qvel[self.v0+3:self.v0+6]
        b = self.near()
        pad, moving = d.site_xpos[b.arm.site], b.arm.report()[1] if self.bay else 0.
        rgb = fl.photo(self.cam_name, 2 * AF.CAM_W, 2 * AF.CAM_H)
        self.shot = b.eye.spoil(rgb, x - [pad[0], pad[1], pad[2]], R, v - moving, om, self.expo, self.eye_rng, color=True)
        gray = cv2.cvtColor(self.shot, cv2.COLOR_RGB2GRAY)
        if self.bay and fl.look != "tag":           # 번호가 없으므로 맡은 패드가 있을 자리의 것만 쓴다
            c, s, w = np.cos(self.psi), np.sin(self.psi), self.bay.kf.x[0] - self.me.p
            R_known = self.tip @ R
            rel = b.eye.fit(b.eye.ask(gray), d.site_xmat[b.arm.site].reshape(3, 3).T @ R_known, near=R_known.T @ [c * w[0] + s * w[1], c * w[1] - s * w[0], w[2]])
            return rel if rel is None else ("패드", rel, None, None)
        corners, ids, _ = fl.det.detectMarkers(gray)
        if self.bay:
            rel = b.eye.locate(corners, ids)
            return rel if rel is None else ("패드", rel, None, None)
        return fl.locate_floor(corners, ids, self.f.cam, R_guess=self.tip @ R)

    def sense(self):
        """PC, 50Hz: 도착한 화면으로 드론의 위치를 추정한다. 이동 중에는 바닥 태그, 착륙 중에는 맡은 패드의 태그를 쓴다."""
        t, k = self.d.time, self.pilot
        while self.frames and self.frames[0][0] <= t:
            came, got, late = self.frames.pop(0)
            age = t - came + self.guess + (late - self.cam_late - AF.CAM_JIT / 2)
            if got is None:
                continue
            kind, rel, at, turn = got
            if turn is not None:
                self.turns += 1; self.psi += max(1 / self.turns, .05) * (turn - self.psi)      # 드론이 아는 방향의 치우침을 바닥 태그로 알아낸다
            c, s = np.cos(self.psi), np.sin(self.psi)
            rel = np.array([c * rel[0] - s * rel[1], s * rel[0] + c * rel[1], rel[2]])
            if kind == "바닥":
                self.me.see(at - rel, age, FLOOR_K)
            elif self.bay:
                self.me.see(self.bay.kf.ago(age) - rel, age)
            k.last_seen = t
        up = self.tip @ self.d.xmat[self.bid].reshape(3, 3)[:, 2] + self.rng.normal(0, np.radians(AF.ATT_NOISE), 3)
        self.ups = [*self.ups[1:], up]
        if k.state != "착지":
            self.rise = 0.
            if self.bay and self.me.ready:
                pad = self.bay.kf.x[0]
                self.rise = ground_rise(self.f, self.me.p[2] - self.f.leg - pad[2], np.hypot(*(self.me.p - pad)[:2]))
            self.me.predict(self.u, self.ups[0], self.rise)
        self.p, self.v = self.me.p, self.me.v
        g = self.me.a + GRAVITY; self.up = g / np.sqrt(g @ g)

    def travel(self, v_want):
        """PC, 50Hz: 이동 속도 명령 -> 자세와 추력 명령."""
        t = self.d.time
        if not self.me.ready:
            acc = np.zeros(3)
        elif t - self.pilot.last_seen > 1.:         # 태그를 놓치면 수평을 잡고 천천히 내려온다
            acc = np.array([0., 0., -.5])
        else:
            acc = clamp(4. * (v_want - self.v), -3., 3.) - clamp(self.me.b, -3., 3.)
        self.send(self.fly.aim(acc, 15.))

    def take(self, bay):
        """이동을 끝내고 이 패드에 착륙을 시작한다."""
        t = self.d.time
        self.bay, bay.owner, self.mode, self.t0 = bay, self, "착륙", t
        self.pilot.kf, self.pilot.last_seen, self.pilot.t_state = bay.kf, t, t
        self.pilot.I = clamp(-self.me.b / 3., -.4, .4)          # 이동하며 알아낸 꾸준한 힘(추력 오차, 바람)을 넘겨준다
        self.arm_info = np.r_[np.zeros(6), bay.path(t, None)[1] / .3]
        self.frames = []

    def land(self, brain):
        """PC, 50Hz: sim.py의 착륙 한 단계."""
        out = brain(observe(self, True))
        self.ask_arm(out[3:])
        self.think(out[:3])
        self.bay.t_land = self.t_land

    def body_step(self, n):
        """물리 한 단계의 드론 쪽: 카메라, 접촉, 모터, 바람."""
        d, rng, bid, v0, dt, t = self.d, self.rng, self.bid, self.v0, self.dt, self.d.time
        true_R, pad = d.xmat[bid].reshape(3, 3).copy(), d.site_xpos[self.arm.site].copy()
        if (n + self.phase) % round(CAM_DT / dt) == 0 and self.pilot.state != "착지":
            got = self.look()
            self.shots.append((t, self.shot, d.xpos[bid].copy()))
            del self.shots[:-12]
            if got is not None:
                kind, rel, at, turn = got
                om = d.qvel[v0+3:v0+6]
                got = (kind, self.tip @ true_R @ rotvec(om * self.sync) @ rel, at, turn)
            late = self.cam_late + rng.uniform(0, AF.CAM_JIT)
            if rng.uniform() >= AF.CAM_MISS:
                self.frames.append((t + late, got, late))
        self.feel(pad, true_R)
        while self.orders and self.orders[0][0] <= t:
            self.order = self.orders.pop(0)[1]
        cmd = self.fly(self.order, self.tip @ true_R, d.qvel[v0+3:v0+6] + rng.normal(0, .01, 3)) if self.order[2] > 0 else np.zeros(4)
        self.thrust += (cmd - self.thrust) * dt / self.lag
        d.ctrl[self.fly.act] = self.lift(true_R, pad)
        self.gust += -self.gust * dt + self.wind * np.sqrt(2 * dt) * rng.normal(size=3)
        d.xfrc_applied[bid, :3] = self.gust + self.breeze + self.fleet.wash(self)
        if d.xpos[bid][2] < HOME[2] - .16 or d.xmat[bid][8] < .3:
            self.crashed = True

    def finished(self):
        t = self.d.time
        if self.idle:
            return True
        if self.t_land is not None:
            return t > self.t_land + self.hold
        return self.crashed or (t - self.t0 >= self.tmax if self.bay else t >= GIVE_UP)

    def result(self):
        if self.idle:
            return dict(ok=not self.crashed, pad=None, t=None, why=["추락"] if self.crashed else [], crashed=self.crashed, idle=True)
        if not self.bay:
            return dict(ok=False, pad=None, t=None, why=["추락" if self.crashed else self.why_not or "패드 위에 오지 못함"], crashed=self.crashed)
        r = super().result(); r.pop("log")
        return dict(r, pad=self.bay.j, color=self.bay.color, took=self.t0)


class Fleet:
    """드론 n대와 팔 n대. reset() 뒤에 run(길잡이)으로 끝까지 돌린다."""
    def __init__(self, n=N, f=AIRFRAME, policy=os.path.join(HERE, "policy_joint.npz"), look="tag"):
        """look: 패드 그림. "h"면 태그 대신 헬기장 H이고, 신경망(padnet.py)이 패드를 찾는다. 바닥 태그는 그대로 쓴다."""
        self.count, self.f, self.look, self.det = n, f, look, Vision(f.cam).det
        self.find = None if look == "tag" else self.find_pads      # vlm.crops가 쓴다
        self.m = build_fleet(n, f, look); self.d = mujoco.MjData(self.m)
        self.bays = [Bay(self, j) for j in range(n)]
        self.crafts = [Craft(self, i) for i in range(n)]
        self.brain, self.cams = Policy(policy), {}
        self.tags = floor_tags(n)
        h = FLOOR_TAG / 2
        self.tag_pts = {i: np.array([[x-h, y+h], [x+h, y+h], [x+h, y-h], [x-h, y-h]]) for i, (x, y) in self.tags.items()}

    def reset(self, seed=0, motion="random", speed=.1, colors=None, items=None, keep=False):
        """colors, items: 왼쪽 패드부터의 색과 놓인 물건(None이면 빈 패드). keep=True면 영상용 기록을 남긴다."""
        rng = np.random.default_rng(seed)
        m, d, n = self.m, self.d, self.count
        mujoco.mj_resetData(m, d)
        colors = colors or [str(c) for c in rng.permutation(list(COLORS))[:n]]
        items = items or [None] * n
        for b in self.bays:
            b.reset(motion, speed, np.random.default_rng([seed, 10 + b.j]), colors[b.j], items[b.j])
        slots = (np.arange(n) - (n - 1) / 2) * .5
        for c, x in zip(self.crafts, rng.permutation(slots)):
            p = [x + rng.uniform(-.02, .02), rng.uniform(-.2, .2), HOME[2] + CRUISE + rng.uniform(-.05, .05)]
            c.reset(p, np.random.default_rng([seed, 20 + c.i]), np.random.default_rng([seed, 30 + c.i]))
        mujoco.mj_forward(m, d)
        self.n, self.closest, self.bumped, self.keep, self.log = 0, 9., False, keep, []

    def photo(self, cam, w, h):
        r = self.cams.get((w, h))
        if r is None:
            r = self.cams[w, h] = mujoco.Renderer(self.m, h, w)
            for f in (mujoco.mjtRndFlag.mjRND_SHADOW, mujoco.mjtRndFlag.mjRND_REFLECTION):
                r.scene.flags[f] = 0
        r.update_scene(self.d, camera=cam)
        return r.render()

    def surveys(self):
        """드론마다 찍은 사진. 가운데 드론부터 하나씩 필요할 때만 찍는다."""
        for c in sorted(self.crafts, key=lambda c: abs(c.hold_at[0])):
            yield self.survey(c)

    def survey(self, c):
        """드론 c가 찍은 800x600 사진 한 장(RGB). VLM이 본다. 위쪽이 +y, 오른쪽이 +x."""
        img = cv2.resize(self.photo(c.cam_name, 1600, 1200), (800, 600), interpolation=cv2.INTER_AREA).astype(np.float32)
        img = cv2.GaussianBlur(img, (0, 0), .8) * .8 + 20 + c.eye_rng.normal(0, 4, img.shape)
        buf = cv2.imencode(".jpg", np.clip(img, 0, 255).astype(np.uint8), [cv2.IMWRITE_JPEG_QUALITY, 50])[1]
        return cv2.imdecode(buf, cv2.IMREAD_COLOR)

    def find_pads(self, photo):
        """태그 없는 패드가 survey() 사진의 어디에 있는지: 바닥 태그로 사진 찍은 자리를 알아내고, 팔이 보고한 패드 위치를 비춰 본다.

        패드마다 네 모서리(왼쪽 위부터 시계 방향)의 화소, 사진에 다 들어오지 않았으면 None.
        """
        k = photo.shape[1] / CAM_W
        corners, ids, _ = self.det.detectMarkers(cv2.cvtColor(photo, cv2.COLOR_RGB2GRAY))
        got = [(self.tag_pts[int(i)], c.reshape(4, 2)) for c, i in zip(corners, () if ids is None else ids.ravel()) if int(i) in self.tag_pts]
        if not got:
            return [None] * self.count
        obj = np.column_stack([np.vstack([g[0] for g in got]), np.zeros(4 * len(got))])        # 바닥 태그가 놓인 면이 z = 0
        big = K * [[k, k, k], [k, k, k], [1, 1, 1]]; big[:2, 2] += (k - 1) / 2
        ok, rv, tv = cv2.solvePnP(obj, np.vstack([g[1] for g in got]).astype(float), big, None, flags=cv2.SOLVEPNP_IPPE)
        out = []
        for b in self.bays:
            box = b.arm.report()[0] - [0, 0, FLOOR_Z + .001] + b.rng.normal(0, .003, 3) + np.array([[-1, 1, 0], [1, 1, 0], [1, -1, 0], [-1, -1, 0]]) * PAD_HALF
            q = cv2.projectPoints(box, rv, tv, big, None)[0].reshape(4, 2) if ok else np.full((4, 2), -1e3)
            out.append(q if (q > 0).all() and (q < [photo.shape[1], photo.shape[0]]).all() else None)
        return out

    def locate_floor(self, corners, ids, cam, R_guess):
        """바닥 태그들 -> ('바닥', 드론에서 기준점까지(몸체 좌표), 기준점의 위치, 드론이 아는 방향의 오차)."""
        obj, pix = [], []
        for c, i in zip(corners, () if ids is None else ids.ravel()):
            if int(i) in self.tag_pts:
                obj.append(self.tag_pts[int(i)]); pix.append(c.reshape(4, 2))
        if not obj:
            return None
        many = len(obj) > 1
        obj, pix = np.vstack(obj), np.vstack(pix).astype(float)
        mid = obj.mean(axis=0)
        flat = np.column_stack([obj - mid, np.zeros(len(obj))])
        ok, rv, tv = cv2.solvePnP(flat, pix, K, None, flags=cv2.SOLVEPNP_IPPE)
        if not ok:
            return None
        rv, tv = cv2.solvePnPRefineLM(flat, pix, K, None, rv, tv)
        err = np.linalg.norm(cv2.projectPoints(flat, rv, tv, K, None)[0].reshape(-1, 2) - pix, axis=1).mean()
        if err > 3. or not .1 < tv[2, 0] < 3:
            return None
        R = (R_BC @ cv2.Rodrigues(rv)[0]).T             # 몸체 -> 세계(태그로 잰 것)
        turn = None
        if many:
            a = np.arctan2(R[1, 0], R[0, 0]) - np.arctan2(R_guess[1, 0], R_guess[0, 0])
            turn = float((a + np.pi) % (2 * np.pi) - np.pi)
        return "바닥", R_BC @ tv.ravel() - [0, 0, cam], np.r_[mid, FLOOR_Z + .001], turn

    def wash(self, c):
        """위에 뜬 다른 드론의 바람이 내리누르는 힘."""
        x, push = self.d.xpos[c.bid], 0.
        for o in self.crafts:
            if o is not c and o.pilot.state != "착지":
                r = self.d.xpos[o.bid] - x
                if 0 < r[2] < 1.:
                    push += WASH * (1 - r[2]) * np.exp(-(r[0]**2 + r[1]**2) / WASH_R**2)
        return np.array([0., 0., -push * self.f.mass * 9.81])

    def keep_apart(self, c, v):
        """PC: 다른 드론에 가까워지는 속도를 줄이고 오른쪽으로 비켜 간다. 착륙 중인 드론이 먼저다."""
        v = v.copy()
        for o in self.crafts:
            if o is c or o.pilot.state == "착지" or o.crashed or not (o.me.ready and c.me.ready):
                continue
            r = c.p[:2] - o.p[:2]
            far = max(float(np.hypot(*r)), 1e-6); away = r / far
            share = 1. if o.mode == "착륙" else .5
            closing = -float(v[:2] @ away)          # o 쪽으로 가는 속도
            soon = far + min(float((c.v - o.v)[:2] @ away), 0.) * .3        # 지금 속도로 0.3초 뒤의 거리
            room = max(1.2 * (soon - CLEAR), -.4) * share
            if closing > room:
                side = np.array([away[1], -away[0]])
                v[:2] += (closing - room) * away + side * min(closing - room, .25)
        s = float(np.hypot(*v[:2]))
        v[:2] *= min(1., SPEED / max(s, 1e-6))
        return v

    def run(self, navigator, wait=1., idle=()):
        """idle에 든 번호의 드론은 옆으로 물러나 떠서 기다린다. wait초 동안 떠서 기다렸다가 이동을 시작한다(그동안 VLM이 배정을 정한다). navigator(fleet)은 50Hz마다 드론별 (속도, 도착 여부)를 준다."""
        d, m = self.d, self.m
        for i in idle:
            c = self.crafts[i]
            c.idle, c.hold_at = True, np.array([1.5 * c.hold_at[0], PARK, c.hold_at[2]])
        while not all(c.finished() for c in self.crafts):
            t, n = d.time, self.n
            if n % POLICY_EVERY == 0:
                for b in self.bays:
                    b.sense(t)
                for c in self.crafts:
                    c.sense()
                wishes = navigator(self) if t >= wait else {}
                for c in self.crafts:
                    if c.mode == "착륙":
                        c.land(self.brain); continue
                    v, ready = wishes.get(c.i) or (clamp(1.5 * (c.hold_at - c.p), -.3, .3), False)
                    if c.i in wishes:
                        c.mode, c.hold_at = "이동", c.p.copy()
                    b = min(self.bays, key=lambda b: np.hypot(*(b.kf.x[0] - c.p)[:2]))
                    if ready and np.hypot(*(b.kf.x[0] - c.p)[:2]) < .2 and c.p[2] - b.kf.x[0][2] < READY + .15:
                        if b.owner is None and b.item is None:
                            c.take(b); c.land(self.brain); continue
                        c.why_not, v = "이미 찬 패드로 감", np.zeros(3)
                    c.wish = self.keep_apart(c, np.asarray(v, float))
                    c.travel(c.wish)
            if n % 5 == 0:
                for b in self.bays:
                    b.move_arm(t, 5 * m.opt.timestep)
            if n % int(LINK_DT / m.opt.timestep) == 0:
                for b in self.bays:
                    b.report(t, b.rng)
            for c in self.crafts:
                c.body_step(n)
            mujoco.mj_step(m, d)
            self.n += 1
            self.watch()
            if self.keep and n % 2 == 0:
                self.log.append(dict(t=t, qpos=d.qpos.copy(), p=[d.xpos[c.bid].copy() for c in self.crafts], mode=[c.mode if c.mode != "착륙" else c.pilot.state for c in self.crafts],
                                     shot=[c.shot for c in self.crafts], bay=[c.bay.j if c.bay else None for c in self.crafts]))
        return [c.result() for c in self.crafts]

    def watch(self):
        """드론끼리의 가장 가까운 거리와 부딪힘."""
        d, x = self.d, [self.d.xpos[c.bid] for c in self.crafts]
        for i in range(self.count):
            for j in range(i):
                self.closest = min(self.closest, float(np.linalg.norm(x[i] - x[j])))
        for a, b in d.contact.geom.tolist() if d.ncon else ():
            if sum(a in c.geoms or b in c.geoms for c in self.crafts) > 1:
                self.bumped = True


class Oracle:
    """정답 길잡이를 쓰는 navigator. goal[i]는 드론 i가 갈 패드 번호."""
    def __init__(self, goal):
        self.goal = goal

    def __call__(self, fleet):
        return {c.i: guide(c.p, fleet.bays[self.goal[c.i]].kf.x[0]) for c in fleet.crafts if c.mode != "착륙" and self.goal.get(c.i) is not None}


def main():
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("--seed", type=int, default=0)
    a.add_argument("--trials", type=int, default=1)
    a.add_argument("--motion", choices=["static", "line", "circle", "random"], default="random")
    a.add_argument("--speed", type=float, default=.1)
    a.add_argument("--pad", choices=("tag", "h"), default="tag", help="패드 그림: ArUco 태그 또는 헬기장 H")
    a.add_argument("--video")
    o = a.parse_args()
    fl = Fleet(look=o.pad)
    good = 0
    for seed in range(o.seed, o.seed + o.trials):
        fl.reset(seed, o.motion, o.speed, keep=bool(o.video))
        goal = dict(enumerate(np.random.default_rng([seed, 5]).permutation(fl.count).tolist()))
        rs = fl.run(Oracle(goal))
        good += sum(r["ok"] for r in rs)
        print(seed, goal, [("성공" if r["ok"] else r["why"], r["pad"], r["t"] and round(r["t"], 1)) for r in rs], f"최소 거리 {fl.closest:.2f}m", "부딪힘" if fl.bumped else "", flush=True)
    print(f"성공 {good}/{o.trials * fl.count}")


if __name__ == "__main__":
    main()
