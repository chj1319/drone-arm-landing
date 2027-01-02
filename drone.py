"""드론: 마커 인식, 패드 위치·속도 추정, 비행 제어, 착륙 순서."""
from math import hypot, radians, sqrt, tan
import cv2
import mujoco
import numpy as np
from hardware import AIRFRAME, CAM_DT, CAM_FOVY, CAM_H, CAM_JPEG, CAM_READ, CAM_W, GROUND, L, PAD_HALF
from scene import DICT, MARKERS, marker_corners

G = 9.81
RATE_GAIN, ATT_RATIO = .8, 3.         # 자세 제어 이득. 모터가 느린 기체일수록 낮춰야 떨지 않는다(gains 참고)
TRIM, TRIM_MAX = 2., 40.      # 모터 힘이 서로 달라 한쪽으로 도는 것을 쌓아서 없애는 이득 [1/s], 그 한계 [rad/s^2]
KP, KV = np.array([5., 5., 8.]), np.array([4., 4., 5.])       # 위치, 속도 오차에 곱하는 값(수평 둘, 높이)
F = CAM_H / 2 / np.tan(np.radians(CAM_FOVY / 2))
K = np.array([[F, 0, (CAM_W - 1) / 2], [0, F, (CAM_H - 1) / 2], [0, 0, 1.]])
CORNERS = np.array([marker_corners(i) for i in MARKERS])     # 마커 5개 x 모서리 4개 x 3
R_BC = np.diag([1., -1., -1.])     # OpenCV 카메라 좌표 -> 드론 몸체 좌표
GRID = np.dstack([*np.meshgrid(np.arange(CAM_W, dtype=float), np.arange(CAM_H, dtype=float)), np.ones((CAM_H, CAM_W))])
PC_DT = .02                        # PC가 위치를 추정하고 명령을 보내는 주기 [s]
ACC_LO, ACC_HI, GRAVITY = np.array([-8., -8., -8.]), np.array([8., 8., 6.]), np.array([0., 0., G])
RATE = np.array([4., 4., 1.])      # 최대 회전 속도 [rad/s]


class Vision:
    """드론 카메라 한 장에서 패드 중심의 위치를 잰다(드론 몸체 좌표)."""
    def __init__(self, cam=AIRFRAME.cam, first=0):
        """first: 이 패드의 첫 마커 번호. 패드가 여러 개면 마커 번호로 구분한다."""
        self.cam, self.last, self.first = cam, ((), None), first
        p = cv2.aruco.DetectorParameters()
        p.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
        self.det = cv2.aruco.ArucoDetector(DICT, p)

    def __call__(self, img, R_guess=None, near=None):
        """흑백 화면 -> 패드 중심. 못 찾으면 None. R_guess(패드에서 본 드론의 자세. 팔과 드론이 보고한 값)와 near(패드가 있을 만한 곳, 몸체 좌표)는 태그 없는 패드에서만 쓴다."""
        self.last = self.det.detectMarkers(img)
        return self.locate(*self.last[:2])

    def locate(self, corners, ids):
        """찾은 마커들 -> 패드 중심."""
        obj, pix = [], []
        for c, i in zip(corners, () if ids is None else ids.ravel()):
            if int(i) - self.first in MARKERS:
                obj.append(marker_corners(int(i) - self.first)); pix.append(c.reshape(4, 2))
        if not obj:
            return None
        obj, pix = np.vstack(obj), np.vstack(pix).astype(float)
        ok, rv, tv = cv2.solvePnP(obj, pix, K, None, flags=cv2.SOLVEPNP_IPPE)
        if not ok:
            return None
        rv, tv = cv2.solvePnPRefineLM(obj, pix, K, None, rv, tv)
        err = np.linalg.norm(cv2.projectPoints(obj, rv, tv, K, None)[0].reshape(-1, 2) - pix, axis=1).mean()
        return None if err > 5. or not .005 < tv[2, 0] < 3 else R_BC @ tv.ravel() - [0, 0, self.cam]

    def spoil(self, rgb, x, R, v, om, expo, rng, color=False):
        """깨끗하게 그린 화면을 실제 카메라처럼 망가뜨린다: 줄마다 찍히는 때가 다르고(롤링 셔터), 노출 동안 번지고, 잡음과 JPEG 자국이 생긴다.

        x, R, v, om: 패드에서 본 드론의 위치, 자세, 속도, 회전 속도(몸체 좌표). color=True면 컬러(RGB)로 돌려준다.
        """
        g = cv2.resize(rgb if color else cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY), (CAM_W, CAM_H), interpolation=cv2.INTER_AREA)
        def view(x, R):                 # 패드 평면 -> 화면
            Rc = R_BC @ R.T
            return K @ np.column_stack([Rc[:, 0], Rc[:, 1], -Rc @ (x - R[:, 2] * self.cam)])
        e = 1e-3
        M = view(x, R) @ np.linalg.inv(view(x + v * e, R @ cv2.Rodrigues(om * e)[0]))
        q = GRID @ M.T
        flow = (q[..., :2] / q[..., 2:] - GRID[..., :2]) / e       # 1초에 움직이는 화소
        late = (GRID[..., 1] / CAM_H - .5) * CAM_READ
        out = np.zeros(g.shape, np.float32)
        for s in (-.4, -.2, 0., .2, .4):
            m = np.float32(GRID[..., :2] + flow * (late + s * expo)[..., None])
            out += cv2.remap(g, m[..., 0], m[..., 1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        out = np.clip(out / 5 * .8 + 20 + rng.normal(0, 4, out.shape), 0, 255).astype(np.uint8)
        return cv2.imdecode(cv2.imencode(".jpg", out, [cv2.IMWRITE_JPEG_QUALITY, CAM_JPEG])[1], cv2.IMREAD_COLOR if color else cv2.IMREAD_GRAYSCALE)

    @staticmethod
    def sigma(z):
        """패드까지의 높이에 따른 오차(수평, 높이) [m]. 그린 화면에서 잰 값이다."""
        return .0004 + .0022 * z, .001 + .018 * z**2

    def imitate(self, x, R, pad, R_pad, rng):
        """화면을 그리지 않고 __call__의 결과를 흉내 낸다. 마커 하나가 화면에 온전히 들어오면 보인 것으로 친다."""
        c = (pad + CORNERS @ R_pad.T - x) @ R + [0, 0, self.cam]
        z = -c[..., 2]
        inside = (z > .003) & (F * np.abs(c[..., 0]) < (CAM_W / 2 - 4) * z) & (F * np.abs(c[..., 1]) < (CAM_H / 2 - 4) * z)
        if not inside.all(axis=1).any():
            return None
        rel = R.T @ (pad - x)
        sx, sz = self.sigma(max(-rel[2] - self.cam, 0.))
        return rel + rng.normal(0, 1, 3) * [sx, sx, sz]


class SelfFilter:
    """PC가 카메라로 추정하는 드론의 위치, 속도와 꾸준히 미는 힘(가속도).

    드론이 40ms 전의 자세를 보내오므로 그때까지의 움직임은 실제로 기운 만큼으로 계산하고(c로 시작하는 값),
    그 뒤부터 다음 명령이 닿을 때까지는 보낸 명령으로 짐작한다(p, v, a). 늦게 온 화면은 찍힌 때의 추정과 비교해 고친다.
    """
    def __init__(self, lag):
        self.seen = 0                   # 위치를 고친 횟수
        self.k = 1 - np.exp(-PC_DT / np.array(lag))       # 명령한 가속도가 실제로 나오기까지의 지연. 수평은 기체가 기울어야 해서 더 느리다
        self.cp, self.cv, self.ca, self.p, self.v, self.b, self.a = (np.zeros(3) for _ in range(7))
        self.us, self.old, self.ready = np.zeros((TELE + 1, 3)), np.zeros((PAST, 3)), False       # 보낸 명령(0번이 마지막), 지난 위치 추정(0번이 TELE 전)

    def predict(self, u, up, rise=0.):
        """u: 마지막에 명령한 가속도, up: 드론이 보낸 TELE번 전의 위 방향, rise: 지면 효과로 떠오르는 가속도(계산값)."""
        self.us = np.vstack([u, self.us[:-1]])
        self.ca[:2] = up[:2] / max(up[2], .5) * (G + self.ca[2])
        p, v, a, push = self.cp, self.cv, self.ca, self.b + [0., 0., rise]
        for n in range(TELE, -1, -1):
            a = a + self.k * (self.us[n] - a)
            p = p + v * PC_DT + .5 * (a + push) * PC_DT**2
            v = v + (a + push) * PC_DT
            if n == TELE:
                self.cp, self.cv, self.ca = p, v, a.copy()
        self.p, self.v, self.a = p, v, a
        self.old = np.vstack([self.cp, self.old[:-1]])

    def see(self, z, age, gains=None):
        """age초 전에 찍은 위치 z. gains: 쓸 이득(기본은 SELF_K)."""
        if not self.ready:
            self.p, self.cp, self.old, self.ready = z.copy(), z.copy(), np.tile(z, (PAST, 1)), True
            return
        age = max(age - TELE * PC_DT, 0.)
        i = min(age / PC_DT, PAST - 1.001); j = int(i)
        e = z - (self.old[j] + (i - j) * (self.old[j + 1] - self.old[j]))
        gains = SELF_K if gains is None else gains
        dp, dv, db = gains[min(self.seen, len(gains) - 1)] * e
        self.seen += 1
        for n in range(PAST):
            s = age - n * PC_DT
            if s > 0:
                self.old[n] += dp + dv * s + .5 * db * s * s
        self.cp, self.cv, self.b = self.old[0].copy(), self.cv + dv + db * age, self.b + db


def _self_gains(noise=.004, shake=.3, drift=.4, v0=(.3, .3, .8), b0=(.5, .5, 2.), count=30):
    """SelfFilter의 이득 [화면 순서, (위치, 속도, 미는 힘), 축]. 위치 오차 noise [m], 모르는 흔들림 shake [m/s^2], 미는 힘이 변하는 정도 drift로 정한다.

    처음 몇 장에서는 크게 고친다. 추력을 20% 잘못 알면 그 차이를 알아낼 때까지 초속 2m씩 빨라지며 떨어지기 때문이다.
    v0, b0: 처음에 모르는 속도 [m/s]와 미는 힘 [m/s^2]의 크기.
    """
    t = CAM_DT
    A, H = np.array([[1, t, t*t/2], [0, 1, t], [0, 0, 1.]]), np.array([1., 0, 0])
    g = np.array([t*t/2, t, 0]); Q = shake**2 * np.outer(g, g) + np.diag([0, 0, drift**2 * t])
    out = np.zeros((count, 3, 3))
    for axis in range(3):
        P = np.diag([noise**2, v0[axis]**2, b0[axis]**2])
        for n in range(3000):
            P = A @ P @ A.T + Q
            k = P @ H / (P[0, 0] + noise**2)
            P = P - np.outer(k, H @ P)
            if n < count:
                out[n, :, axis] = k
        out[-1, :, axis] = k
    return out


TELE = 2                           # 드론이 보낸 자세가 PC에서 쓰이기까지 [PC_DT]. 40ms
PAST = 36                          # 지난 추정을 기억할 개수(0.72초). 카메라 지연이 이보다 길면 안 된다
SELF_K = _self_gains()


class PadFilter:
    """축마다 [위치, 속도, 가속도, 가속도 변화율]을 추정하는 칼만 필터."""
    def __init__(self, snap):
        self.x = np.zeros((4, 3)); self.P = np.diag([4., 1., 1., 4.]); self.q = snap
        self.old, self.n = np.zeros((PAST, 3)), 0         # 지난 위치(0번이 지금)

    def predict(self, dt):
        A = np.array([[1, dt, dt*dt/2, dt**3/6], [0, 1, dt, dt*dt/2], [0, 0, 1, dt], [0, 0, 0, 1 - .5*dt]])
        self.x = A @ self.x
        self.P = A @ self.P @ A.T
        self.P[3, 3] += self.q**2 * dt
        self.n += 1         # 처음 0.2초는 추정이 자리 잡는 중이라 지난 값으로 남기지 않는다
        self.old = np.vstack([self.x[0], self.old[:-1]]) if self.n > 10 else np.tile(self.x[0], (PAST, 1))

    def update(self, H, z, sigma):
        H = np.asarray(H, float)
        S = H @ self.P @ H + sigma**2
        k = self.P @ H / S
        self.x += np.outer(k, z - H @ self.x)
        self.P = (np.eye(4) - np.outer(k, H)) @ self.P

    def ago(self, t):
        """t초 전의 위치. 지금 값에서 거꾸로 계산하면 오래된 화면일수록 크게 틀리므로 기억해 둔 값을 쓴다."""
        i = min(max(t / PC_DT, 0.), PAST - 1.001); j = int(i)
        return self.old[j] + (i - j) * (self.old[j + 1] - self.old[j])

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
    """목표 가속도 -> 자세와 추력 명령(PC) -> 모터 4개 추력(드론)."""
    def __init__(self, m, f=AIRFRAME, name="uav"):
        self.m, self.max = m, f.thrust
        self.kw, self.ka = gains(f)
        b = m.body(name).id
        R = np.zeros(9); mujoco.mju_quat2Mat(R, m.body_iquat[b]); R = R.reshape(3, 3)
        self.mass, self.J = m.body_mass[b], R @ np.diag(m.body_inertia[b]) @ R.T
        com = m.body_ipos[b]
        A = np.zeros((4, 4))
        for i in range(4):
            p = m.site(f"{name}_thrust{i+1}").pos - com
            A[:, i] = [1, p[1], -p[0], m.actuator(f"{name}_thrust{i+1}").gear[5]]
        self.Ainv = np.linalg.inv(A)
        self.spin = np.zeros(3)         # 모터 힘 차이를 메우는 회전 가속도(적분)
        self.act = [m.actuator(f"{name}_thrust{i+1}").id for i in range(4)]

    def aim(self, acc, tilt=20.):
        """PC: 목표 가속도 -> 추력 벡터 [N]. 방향이 자세 명령, 길이가 추력 명령이다."""
        f = self.mass * (clamp(acc, ACC_LO, ACC_HI) + GRAVITY)
        f[:2] *= min(1., tan(radians(tilt)) * f[2] / max(hypot(f[0], f[1]), 1e-6))      # tilt도보다 더 기울이지 않는다
        return f

    def __call__(self, f, R, omega, dt=.002):
        """드론: 받은 자세와 추력 명령 -> 모터 추력 4개."""
        z = f / sqrt(f @ f)
        n = hypot(z[1], z[2])
        y = np.array([0., z[2] / n, -z[1] / n])
        M = np.array([cross(y, z), y, z]) @ R            # 목표 자세와 지금 자세의 차이
        eR = .5 * np.array([M[2, 1] - M[1, 2], M[0, 2] - M[2, 0], M[1, 0] - M[0, 1]])
        rate = clamp(-self.ka * eR, -RATE, RATE)
        self.spin = clamp(self.spin + TRIM * self.kw * (rate - omega) * dt, -TRIM_MAX, TRIM_MAX)
        tau = self.J @ (self.kw * (rate - omega) + self.spin) + cross(omega, self.J @ omega)
        # 모터 한계를 넘으면 회전력을 비율대로 줄여 기체가 뒤집히지 않게 한다
        A = self.Ainv
        lift = A[:, 0] * min(max(sqrt(f @ f), .3 * self.mass * G), 3.4 * self.max)
        for part in (A[:, 1] * tau[0] + A[:, 2] * tau[1], A[:, 3] * tau[2]):
            room = np.where(part > 0, self.max - lift, lift) / np.maximum(np.abs(part), 1e-9)
            lift = lift + part * min(1., room.min())
        return clamp(lift, 0, self.max)


def ground_rise(f, foot, off):
    """패드 위 foot 높이에서 지면 효과가 기체를 밀어 올리는 가속도의 짐작값."""
    return G * GROUND * (f.rotor / (4 * max(foot + f.leg + f.motor_z, .5 * f.rotor)))**2 if off < PAD_HALF else 0.


class Pilot:
    """접근 -> 정렬 -> 하강 -> 착지. 정렬이 풀리거나 마커를 놓치면 다시 올라간다."""
    HOVER = .85 * L    # 패드 위 대기 높이 [m]
    GATE = .15 * L      # 이 높이에서 패드가 덜 급하게 움직이는 순간을 기다린다 [m]
    CALM = 1.8      # 내려앉아도 되는 패드 가속도 [m/s^2]. 기체 기울기 약 10도
    WAIT = 5.       # 이만큼 기다려도 기회가 없으면, 그동안 본 가장 덜 급한 순간을 노린다 [s]
    CALM_MAX = 4.   # 그래도 이보다 급하면 내려앉지 않는다 [m/s^2]
    TILT, TILT_LOW = 20., 12.       # 비행 중, 패드 가까이에서 기울일 수 있는 한계 [도]
    SAFE = .12 * L  # 마지막으로 안전한지 확인하는 높이 [m]. 통과하지 못하면 이 위에서 기다린다
    SAFE_V, SAFE_TILT, SAFE_OFF = .15, 8., .12 * L       # 통과 조건: 패드와의 속도 차 [m/s], 기울기 [도], 중심 오차 [m]
    QUIT_V, QUIT_TILT = .25, 12.     # 그 아래에서 이보다 나빠지면 포기하고 다시 올라간다
    SINK, SINK_LOW = .4, .10        # 내려가는 속도의 한계. LOW 아래에서는 뒤쪽 값 [m/s]
    LOW = .4 * L
    TOUCH, FADE = .012, 1.          # 이 높이부터는 추력을 조금씩 줄이며 가라앉다가, 이 시간이 지나면 끈다 [m], [s]
    EASE, GROW = .7, 2.             # 줄이는 추력: 처음 [m/s^2], 늘어나는 빠르기 [m/s^3]
    HIDE = .4       # 태그가 이보다 오래 안 보이면 하강을 멈추고 올라가 다시 찾는다 [s]. 바로 위에서는 그대로 내려앉는다
    BLIND = .1      # 정렬 중에 낮은 곳에서 이보다 오래 안 보이면 CLIMB로 올라가 화면에 다시 넣는다 [s]
    LOST, CUT, FALL = .8, 2., 1.5   # LOST초 안 보이면 수평을 잡고 추력을 FALL [m/s^2]만큼 줄여 내려오고, CUT초가 넘으면 모터를 끈다
    RATE, RATE_LOW, CLIMB = .2, .12, .5     # 하강할 때(높은 곳, 낮은 곳)와 다시 올라갈 때의 속도 [m/s]

    def __init__(self, f=AIRFRAME):
        self.leg, self.tilt = f.leg, self.TILT
        self.lead = 1 / gains(f)[1] + f.motor_lag       # 자세와 모터가 명령을 따라가는 지연 [s]
        self.kf = PadFilter(8.)
        self.state, self.t_state, self.h = "접근", 0., self.HOVER
        self.last_seen, self.I, self.aborts = -9., np.zeros(3), 0
        self.commit, self.t_gate, self.calmest, self.late = False, None, 9., False
        self.drop = None

    def go(self, s, t):
        if s != self.state:
            self.state, self.t_state = s, t

    def step(self, t, dt, p, v, tilt, push, act=None):
        """p, v: 드론 자신이 추정한 위치·속도. tilt: 자신이 아는 기울기 [도], push: 추정한 위로 미는 힘(가속도). 반환: 목표 가속도 또는 None(모터 정지).

        act: 학습한 보정값 [수평 가속도 x, y (m/s^2), 추가 하강 속도 (m/s)]. 접근 단계에서는 쓰지 않는다.
        """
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
            lost = t - self.last_seen > self.HIDE and foot > .12 * L
            rough = foot < .8 * self.SAFE and (dv > self.QUIT_V or tilt > self.QUIT_TILT)
            if self.drop is not None:
                if t - self.drop > self.FADE - 1e-6:
                    self.go("착지", t); return None
            elif lost or off > 2 * cone or rough:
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
                if (self.commit or off < self.SAFE_OFF) and foot < self.TOUCH and dv < self.QUIT_V:     # 이미 닿을 높이면 더 기다리지 않는다
                    self.drop = t
        if act is not None and self.state != "접근":
            self.h = min(max(self.h - act[2] * dt, min(-.15 * L, self.h)), max(self.HOVER, self.h))
            vz -= act[2]
        if self.state != "접근":
            sink = self.SINK_LOW if foot < self.LOW else self.SINK
            self.h, vz = max(self.h, h0 - sink * dt), max(vz, -sink)
            # 안전장치: 패드에서 벗어난 만큼 높이 떠 있고, 속도와 기울기가 맞기 전에는 마지막 구간으로 내려가지 않는다
            floor = -1. if act is None else min(2.5 * (off - .17 * L), self.HOVER)
            if self.drop is None and (dv > self.SAFE_V or tilt > self.SAFE_TILT or off > self.SAFE_OFF):
                floor = max(floor, self.SAFE)
            if self.h < floor:
                self.h, vz = min(h0 + self.CLIMB * dt, floor), min(.8 * self.CLIMB, (floor - self.h) / .1)
        if self.state != "하강" and foot < .5 * self.HOVER and t - self.last_seen > self.BLIND:
            self.h, vz = max(self.h, min(h0 + self.CLIMB * dt, self.HOVER)), max(vz, self.CLIMB)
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
        if self.drop is not None:                 # 닿을 높이에서는 늦게 오는 화면으로 버티려 하지 않고 추력을 고르게 줄인다
            acc[2] = -push - self.EASE - self.GROW * (t - self.drop)
        return acc
