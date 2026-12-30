"""드론: 마커 인식, 패드 위치·속도 추정, 비행 제어, 착륙 순서."""
from math import hypot, radians, sqrt, tan
import cv2
import mujoco
import numpy as np
from hardware import AIRFRAME, L
from scene import DICT, FOVY, IMG_H, IMG_W, MARKERS, marker_corners

G = 9.81
RATE_GAIN, ATT_RATIO = .8, 3.         # 자세 제어 이득. 모터가 느린 기체일수록 낮춰야 떨지 않는다(gains 참고)
KP, KV = np.array([6., 6., 10.]), np.array([4., 4., 6.])       # 위치, 속도 오차에 곱하는 값(수평 둘, 높이)
F = IMG_H / 2 / np.tan(np.radians(FOVY / 2))
K = np.array([[F, 0, (IMG_W - 1) / 2], [0, F, (IMG_H - 1) / 2], [0, 0, 1.]])
CORNERS = np.array([marker_corners(i) for i in MARKERS])     # 마커 5개 x 모서리 4개 x 3
ACC_LO, ACC_HI, GRAVITY = np.array([-8., -8., -5.]), np.array([8., 8., 6.]), np.array([0., 0., G])
RATE = np.array([4., 4., 1.])      # 최대 회전 속도 [rad/s]
R_BC = np.diag([1., -1., -1.])     # OpenCV 카메라 좌표 -> 드론 몸체 좌표


class Vision:
    def __init__(self, cam=AIRFRAME.cam):
        self.cam = cam
        p = cv2.aruco.DetectorParameters()
        p.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
        self.det = cv2.aruco.ArucoDetector(DICT, p)

    def __call__(self, rgb):
        """몸체 좌표계에서 본 패드 중심. 못 찾으면 None."""
        corners, ids, _ = self.det.detectMarkers(cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY))
        self.last = (corners, ids)
        if ids is None:
            return None
        obj, img = [], []
        for c, i in zip(corners, ids.ravel()):
            if int(i) in MARKERS:
                obj.append(marker_corners(int(i))); img.append(c.reshape(4, 2))
        if not obj:
            return None
        obj, img = np.vstack(obj), np.vstack(img).astype(float)
        ok, rv, tv = cv2.solvePnP(obj, img, K, None, flags=cv2.SOLVEPNP_IPPE)
        if not ok:
            return None
        rv, tv = cv2.solvePnPRefineLM(obj, img, K, None, rv, tv)
        err = np.linalg.norm(cv2.projectPoints(obj, rv, tv, K, None)[0].reshape(-1, 2) - img, axis=1).mean()
        if err > 2.0 or not .005 < tv[2, 0] < 3:
            return None
        return R_BC @ tv.ravel() - [0, 0, self.cam]


    def imitate(self, x, R, pad, R_pad, rng):
        """화면을 그리지 않고 __call__의 결과를 흉내 낸다. 마커 하나가 화면에 온전히 들어오면 보인 것으로 친다.

        오차 크기는 큰 패드에서 실제 인식 결과 4,877장으로 잰 값을 패드 크기에 맞춰 줄인 것이다.
        """
        c = (pad + CORNERS @ R_pad.T - x) @ R + [0, 0, self.cam]
        z = -c[..., 2]
        inside = (z > .003) & (F * np.abs(c[..., 0]) < (IMG_W / 2 - 2) * z) & (F * np.abs(c[..., 1]) < (IMG_H / 2 - 2) * z)
        if not inside.all(axis=1).any():
            return None
        rel = R.T @ (pad - x)
        h = (-self.cam - rel[2]) / L
        return rel + rng.normal(0, L * (.0002 + .0012 * h**3), 3) - [0, 0, L * .004 * h**2]


class PadFilter:
    """축마다 [위치, 속도, 가속도, 가속도 변화율]을 추정하는 칼만 필터."""
    def __init__(self, snap):
        self.x = np.zeros((4, 3)); self.P = np.diag([4., 1., 1., 4.]); self.q = snap

    def predict(self, dt):
        A = np.array([[1, dt, dt*dt/2, dt**3/6], [0, 1, dt, dt*dt/2], [0, 0, 1, dt], [0, 0, 0, 1 - .5*dt]])
        self.x = A @ self.x
        self.P = A @ self.P @ A.T
        self.P[3, 3] += self.q**2 * dt

    def update(self, H, z, sigma):
        H = np.asarray(H, float)
        S = H @ self.P @ H + sigma**2
        k = self.P @ H / S
        self.x += np.outer(k, z - H @ self.x)
        self.P = (np.eye(4) - np.outer(k, H)) @ self.P

    def see_position(self, z, delay, sigma):
        self.update([1, -delay, delay**2/2, -delay**3/6], z, sigma)

    def see_velocity(self, z, delay, sigma):
        self.update([0, 1, -delay, delay**2/2], z, sigma)


def clamp(x, lo, hi):
    """np.clip과 같다. 초당 500번 부르는 곳에서는 이쪽이 몇 배 빠르다."""
    return np.minimum(np.maximum(x, lo), hi)


def cross(a, b):
    """np.cross와 같지만 3차원 벡터 하나에는 훨씬 빠르다."""
    return np.array([a[1]*b[2] - a[2]*b[1], a[2]*b[0] - a[0]*b[2], a[0]*b[1] - a[1]*b[0]])


def gains(f):
    """기체의 모터 지연에 맞춘 회전 속도 제어 이득, 자세 제어 이득 [1/s]."""
    kw = min(RATE_GAIN / f.motor_lag, 30.)
    return kw, kw / ATT_RATIO


class Flight:
    """목표 가속도 -> 자세 -> 모터 4개 추력."""
    def __init__(self, m, f=AIRFRAME):
        self.m, self.max = m, f.thrust
        self.kw, self.ka = gains(f)
        b = m.body("uav").id
        R = np.zeros(9); mujoco.mju_quat2Mat(R, m.body_iquat[b]); R = R.reshape(3, 3)
        self.mass, self.J = m.body_mass[b], R @ np.diag(m.body_inertia[b]) @ R.T
        com = m.body_ipos[b]
        A = np.zeros((4, 4))
        for i in range(4):
            p = m.site(f"uav_thrust{i+1}").pos - com
            A[:, i] = [1, p[1], -p[0], m.actuator(f"uav_thrust{i+1}").gear[5]]
        self.Ainv = np.linalg.inv(A)
        self.act = [m.actuator(f"uav_thrust{i+1}").id for i in range(4)]

    def __call__(self, acc, R, omega, tilt=20.):
        f = self.mass * (clamp(acc, ACC_LO, ACC_HI) + GRAVITY)
        f[:2] *= min(1., tan(radians(tilt)) * f[2] / max(hypot(f[0], f[1]), 1e-6))      # tilt도보다 더 기울이지 않는다
        z = f / sqrt(f @ f)
        n = hypot(z[1], z[2])
        y = np.array([0., z[2] / n, -z[1] / n])
        M = np.array([cross(y, z), y, z]) @ R            # 목표 자세와 지금 자세의 차이
        eR = .5 * np.array([M[2, 1] - M[1, 2], M[0, 2] - M[2, 0], M[1, 0] - M[0, 1]])
        rate = clamp(-self.ka * eR, -RATE, RATE)
        tau = self.J @ (self.kw * (rate - omega)) + cross(omega, self.J @ omega)
        # 모터 한계를 넘으면 회전력을 비율대로 줄여 기체가 뒤집히지 않게 한다
        A = self.Ainv
        lift = A[:, 0] * min(max(f @ R[:, 2], .8 * f[2], .3 * self.mass * G), 3.4 * self.max)      # 방향을 바꾸는 동안에도 높이를 지킬 힘은 남긴다
        for part in (A[:, 1] * tau[0] + A[:, 2] * tau[1], A[:, 3] * tau[2]):
            room = np.where(part > 0, self.max - lift, lift) / np.maximum(np.abs(part), 1e-9)
            lift = lift + part * min(1., room.min())
        return clamp(lift, 0, self.max)


class Pilot:
    """접근 -> 정렬 -> 하강 -> 착지. 정렬이 풀리거나 마커를 놓치면 다시 올라간다."""
    HOVER = 1.3 * L     # 패드 위 대기 높이 [m]
    GATE = .15 * L      # 이 높이에서 패드가 덜 급하게 움직이는 순간을 기다린다 [m]
    CALM = 1.8      # 내려앉아도 되는 패드 가속도 [m/s^2]. 기체 기울기 약 10도
    WAIT = 5.       # 이만큼 기다려도 기회가 없으면, 그동안 본 가장 덜 급한 순간을 노린다 [s]
    CALM_MAX = 4.   # 그래도 이보다 급하면 내려앉지 않는다 [m/s^2]
    TILT, TILT_LOW = 20., 12.       # 비행 중, 패드 가까이에서 기울일 수 있는 한계 [도]
    SAFE = .12 * L  # 마지막으로 안전한지 확인하는 높이 [m]. 통과하지 못하면 이 위에서 기다린다
    SAFE_V, SAFE_TILT, SAFE_OFF = .15, 8., .12 * L       # 통과 조건: 패드와의 속도 차 [m/s], 기울기 [도], 중심 오차 [m]
    QUIT_V, QUIT_TILT = .25, 12.     # 그 아래에서 이보다 나빠지면 포기하고 다시 올라간다
    SINK, SINK_LOW = .4, .15        # 내려가는 속도의 한계. LOW 아래에서는 뒤쪽 값 [m/s]
    LOW = .25 * L
    RATE, RATE_LOW, CLIMB = .2, .12, .5     # 하강할 때(높은 곳, 낮은 곳)와 다시 올라갈 때의 속도 [m/s]

    def __init__(self, link, f=AIRFRAME):
        self.leg, self.tilt = f.leg, self.TILT
        self.lead = 1 / gains(f)[1] + f.motor_lag       # 자세와 모터가 명령을 따라가는 지연 [s]
        self.kf, self.link = PadFilter(8. if link else 2.), link
        self.state, self.t_state, self.h = "접근", 0., self.HOVER
        self.last_seen, self.I, self.aborts = -9., np.zeros(3), 0
        self.commit, self.t_gate, self.calmest, self.late = False, None, 9., False

    def go(self, s, t):
        if s != self.state:
            self.state, self.t_state = s, t

    def step(self, t, dt, p, v, tilt, touching, settled, act=None):
        """p, v: 드론 자신이 추정한 위치·속도. tilt: 자신이 아는 기울기 [도]. 반환: 목표 가속도 또는 None(모터 정지).

        touching: 다리 스위치가 눌렸는지, settled: 다리 두 개 이상이 계속 닿아 있어 모터를 꺼도 되는지.

        act: 학습한 보정값 [수평 가속도 x, y (m/s^2), 추가 하강 속도 (m/s)]. 접근 단계에서는 쓰지 않는다.
        """
        self.kf.predict(dt)
        pad, vpad, apad, jpad = self.kf.x
        foot = p[2] - self.leg - pad[2]
        e = pad[:2] - p[:2]
        off, dv = hypot(*e), hypot(*(vpad[:2] - v[:2]))
        seen = t - self.last_seen < .3
        if self.state == "착지":
            return None
        vz, h0 = 0., self.h
        ready = (.08 * L, .12, .5) if act is None else (.15 * L, .3, .1)     # 하강을 시작할 거리, 속도 차, 대기 시간. 학습한 보정값이 있으면 일찍 맡긴다
        if self.state != "하강":
            self.commit, self.t_gate, self.calmest = False, None, 9.
        if self.state == "접근":
            self.h = self.HOVER
            if seen and off < (.4 if act is None else .6) * L:
                self.go("정렬", t)
        elif self.state == "정렬":
            self.h += min(max(self.HOVER - self.h, -self.RATE*dt), self.RATE*dt)
            if not seen and t - self.last_seen > 1.5:
                self.go("접근", t)
            elif seen and off < ready[0] and dv < ready[1] and t - self.t_state > ready[2]:
                self.go("하강", t)
        elif self.state == "하강":
            cone = .07 * L + .12 * max(foot, 0)       # 낮을수록 엄격한 허용 오차
            lost = not seen if foot > .12 * L else not self.link and t - self.last_seen > .5
            rough = foot < .8 * self.SAFE and (dv > self.QUIT_V or tilt > self.QUIT_TILT)
            if not touching and (lost or off > 2 * cone or rough):
                self.aborts += 1; self.go("정렬", t)
            elif off < cone or foot < .12 * L:
                if not self.commit and self.h <= self.GATE:
                    self.t_gate = self.t_gate or t
                    soon = max(hypot(*apad[:2]), hypot(*(apad[:2] + .25 * jpad[:2])))
                    self.calmest = min(self.calmest, soon)
                    waited = t - self.t_gate > self.WAIT
                    limit = min(max(self.CALM, 1.15 * self.calmest), self.CALM_MAX) if waited else self.CALM
                    self.commit = off < .06 * L and soon < limit
                    self.late = bool(self.commit and soon >= self.CALM)      # 기준을 늦춰서 내린 착륙
                if self.commit or self.h > self.GATE:
                    rate = self.RATE if self.h > .5 * L or (self.commit and hypot(*apad[:2]) > .8) else self.RATE_LOW
                    self.h = max(self.h - rate * dt, -.15 * L)
                    vz = -rate
            if settled and foot < .10 * L:
                self.go("착지", t); return None
        if act is not None and self.state != "접근":
            self.h = min(max(self.h - act[2] * dt, min(-.15 * L, self.h)), max(self.HOVER, self.h))
            vz -= act[2]
        if self.state != "접근":
            sink = self.SINK_LOW if foot < self.LOW else self.SINK
            self.h, vz = max(self.h, h0 - sink * dt), max(vz, -sink)
            # 안전장치: 패드에서 벗어난 만큼 높이 떠 있고, 속도와 기울기가 맞기 전에는 마지막 구간으로 내려가지 않는다
            floor = -1. if act is None else min(2.5 * (off - .17 * L), self.HOVER)
            if not touching and (dv > self.SAFE_V or tilt > self.SAFE_TILT or off > self.SAFE_OFF):
                floor = max(floor, self.SAFE)
            if self.h < floor:
                self.h, vz = min(h0 + self.CLIMB * dt, floor), min(.8 * self.CLIMB, (floor - self.h) / .1)
        self.tilt = self.TILT_LOW + (self.TILT - self.TILT_LOW) * min(max((foot / L - .2) / .4, 0.), 1.)
        target = pad + [0, 0, self.h + self.leg]
        ep = clamp(target - p, -.4, .4)
        near = min(max(1.5 - off / (.6 * L), 0.), 1.) if self.state == "접근" else 1.    # 멀리서는 패드의 흔들림까지 따라 하지 않는다
        ev = near * vpad + [0, 0, vz] - v
        if self.state != "접근" and sqrt(ep @ ep) < .3:   # 바람처럼 꾸준한 힘만 천천히 보정
            self.I = clamp(self.I + ep * dt, -.4, .4)
        ff = clamp(apad, -7, 7) + clamp(jpad, -30, 30) * self.lead   # 기체가 기우는 시간만큼 앞서 기울인다
        if self.state == "접근":
            ep = ep * min(1., .35 / max(sqrt(ep @ ep), 1e-6))     # 멀리서는 초속 0.5m 정도로 차분하게
            ev = clamp(ev, -.8, .8)
        acc = KP * ep + KV * ev + 3.0 * self.I + near * ff
        if self.commit and foot < .09 * L:        # 닿기 직전에는 기체를 수평에 가깝게 세운다
            cap = 1.2 + 60 * max(off / L - .06, 0)       # 중심에서 벗어나면 다시 따라가는 쪽을 우선
            acc[:2] *= min(1., cap / max(hypot(*acc[:2]), 1e-6))
        if act is not None and self.state != "접근":
            acc[:2] += act[:2]
        return acc
