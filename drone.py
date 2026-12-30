"""드론: 마커 인식, 패드 위치·속도 추정, 비행 제어, 착륙 순서."""
import cv2
import mujoco
import numpy as np
from scene import CAM_Z, DICT, FOVY, IMG_H, IMG_W, LEG_Z, MARKERS, marker_corners

G = 9.81
KR, KW = 300., 30.             # 자세 제어 이득
ATT_LAG = KW / KR + .03        # 자세와 모터가 명령을 따라가는 지연 [s]
F = IMG_H / 2 / np.tan(np.radians(FOVY / 2))
K = np.array([[F, 0, (IMG_W - 1) / 2], [0, F, (IMG_H - 1) / 2], [0, 0, 1.]])
R_BC = np.diag([1., -1., -1.])     # OpenCV 카메라 좌표 -> 드론 몸체 좌표


class Vision:
    def __init__(self):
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
        if err > 2.0 or not .02 < tv[2, 0] < 6:
            return None
        return R_BC @ tv.ravel() + [0, 0, CAM_Z]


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


class Flight:
    """목표 가속도 -> 자세 -> 모터 4개 추력."""
    def __init__(self, m):
        self.m = m
        b = m.body("uav_x2").id
        R = np.zeros(9); mujoco.mju_quat2Mat(R, m.body_iquat[b]); R = R.reshape(3, 3)
        self.mass, self.J = m.body_mass[b], R @ np.diag(m.body_inertia[b]) @ R.T
        com = m.body_ipos[b]
        A = np.zeros((4, 4))
        for i in range(4):
            p = m.site(f"uav_thrust{i+1}").pos - com
            A[:, i] = [1, p[1], -p[0], m.actuator(f"uav_thrust{i+1}").gear[5]]
        self.Ainv = np.linalg.inv(A)
        self.act = [m.actuator(f"uav_thrust{i+1}").id for i in range(4)]

    def __call__(self, acc, R, omega):
        f = self.mass * (np.clip(acc, [-5, -5, -5], [5, 5, 6]) + [0, 0, G])
        z = f / np.linalg.norm(f)
        y = np.cross(z, [1, 0, 0]); y /= np.linalg.norm(y)
        Rd = np.column_stack([np.cross(y, z), y, z])
        E = Rd.T @ R - R.T @ Rd
        eR = .5 * np.array([E[2, 1], E[0, 2], E[1, 0]])
        rate = np.clip(-KR / KW * eR, [-4, -4, -1], [4, 4, 1])
        tau = self.J @ (KW * (rate - omega)) + np.cross(omega, self.J @ omega)
        # 모터 한계(0~13N)를 넘으면 회전력을 비율대로 줄여 기체가 뒤집히지 않게 한다
        lift = self.Ainv @ [np.clip(f @ R[:, 2], 4, 44), 0, 0, 0]
        for part in (self.Ainv @ [0, tau[0], tau[1], 0], self.Ainv @ [0, 0, 0, tau[2]]):
            room = np.where(part > 0, 13 - lift, lift) / np.maximum(np.abs(part), 1e-9)
            lift = lift + part * min(1., room.min())
        return np.clip(lift, 0, 13)


class Pilot:
    """접근 -> 정렬 -> 하강 -> 착지. 정렬이 풀리거나 마커를 놓치면 다시 올라간다."""
    HOVER = 1.3     # 패드 위 대기 높이 [m]
    GATE = .15      # 이 높이에서 패드가 덜 급하게 움직이는 순간을 기다린다 [m]
    CALM = 1.8      # 내려앉아도 되는 패드 가속도 [m/s^2]. 기체 기울기 약 10도

    def __init__(self, link):
        self.kf, self.link = PadFilter(20. if link else 8.), link
        self.state, self.t_state, self.h = "접근", 0., self.HOVER
        self.last_seen, self.I, self.aborts = -9., np.zeros(3), 0
        self.commit, self.t_gate = False, None

    def go(self, s, t):
        if s != self.state:
            self.state, self.t_state = s, t

    def step(self, t, dt, p, v, touching):
        """p, v: 드론 자신이 추정한 위치·속도. 반환: 목표 가속도 또는 None(모터 정지)."""
        self.kf.predict(dt)
        pad, vpad, apad, jpad = self.kf.x
        foot = p[2] + LEG_Z - pad[2]
        e = pad[:2] - p[:2]
        off, dv = np.linalg.norm(e), np.linalg.norm(vpad[:2] - v[:2])
        seen = t - self.last_seen < .3
        if self.state == "착지":
            return None
        vz = 0.
        if self.state != "하강":
            self.commit, self.t_gate = False, None
        if self.state == "접근":
            self.h = self.HOVER
            if seen and off < .4:
                self.go("정렬", t)
        elif self.state == "정렬":
            self.h += np.clip(self.HOVER - self.h, -.5*dt, .5*dt)
            if not seen and t - self.last_seen > 1.5:
                self.go("접근", t)
            elif seen and off < .08 and dv < .15 and t - self.t_state > .5:
                self.go("하강", t)
        elif self.state == "하강":
            cone = .07 + .12 * max(foot, 0)       # 낮을수록 엄격한 허용 오차
            if foot > .12 and (not seen or off > 2 * cone):
                self.aborts += 1; self.go("정렬", t)
            elif off < cone or foot < .12:
                if not self.commit and self.h <= self.GATE:
                    self.t_gate = self.t_gate or t
                    soon = max(np.linalg.norm(apad[:2]), np.linalg.norm(apad[:2] + .25 * jpad[:2]))
                    self.commit = (off < .06 and soon < self.CALM) or t - self.t_gate > 5
                if self.commit or self.h > self.GATE:
                    rate = .45 if self.h > .5 or (self.commit and np.linalg.norm(apad[:2]) > .8) else .25
                    self.h = max(self.h - rate * dt, -.15)
                    vz = -rate
            if touching and foot < .10:
                self.go("착지", t); return None
        target = np.r_[pad[:2], pad[2] - LEG_Z + self.h]
        ep = np.clip(target - p, -.8, .8)
        ev = vpad + [0, 0, vz] - v
        if self.state != "접근" and np.linalg.norm(ep) < .3:   # 바람처럼 꾸준한 힘만 천천히 보정
            self.I = np.clip(self.I + ep * dt, -.4, .4)
        ff = np.clip(apad, -4, 4) + np.clip(jpad, -15, 15) * ATT_LAG   # 기체가 기우는 시간만큼 앞서 기울인다
        if self.state == "접근":
            ep = ep * min(1., .6 / max(np.linalg.norm(ep), 1e-6))      # 멀리서는 초속 1m 정도로 차분하게
            ev = np.clip(ev, -1.2, 1.2)
        acc = 10 * ep + 6 * ev + 3.0 * self.I + ff
        if self.commit and foot < .09:        # 닿기 직전에는 기체를 수평에 가깝게 세운다
            cap = 1.2 + 60 * max(off - .06, 0)       # 중심에서 벗어나면 다시 따라가는 쪽을 우선
            acc[:2] *= min(1., cap / max(np.linalg.norm(acc[:2]), 1e-6))
        return acc
