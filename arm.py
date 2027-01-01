"""로봇 팔: 패드를 수평으로 유지한 채 원하는 궤적을 따라 움직인다."""
import mujoco
import numpy as np

import hardware as H
from hardware import HOME

N = len(H.JOINTS)                       # 관절 5개. 패드의 위치 셋과 수평 둘을 맞추고, 패드가 도는 방향은 정하지 않는다
LAG = H.SERVO_DAMP / H.SERVO_KP         # 관절이 속도에 비례해 늦는 시간 [s]. 미리 보상한다


class Arm:
    def __init__(self, model, data, name="", base=(0., 0., 0.)):
        """name: 팔이 여러 대일 때 이름 앞에 붙는 말(예: "a0_"), base: 팔 받침의 위치 [m]."""
        self.m, self.d, self.home = model, data, HOME + base
        self.k = mujoco.MjData(model)        # 역기구학 계산용 사본
        self.site = model.site(name + "pad_top").id
        self.jp, self.jr = np.zeros((3, model.nv)), np.zeros((3, model.nv))
        self.joints = [model.joint(name + j).id for j in H.JOINTS]
        self.links = [model.jnt_bodyid[j] for j in self.joints] + [model.body(name + "pad").id]
        self.iq, self.iv = [model.jnt_qposadr[j] for j in self.joints], [model.jnt_dofadr[j] for j in self.joints]
        self.iu = [model.actuator(name + j).id for j in H.JOINTS]
        self.q = self._solve_home()
        data.qpos[self.iq] = self.q
        data.ctrl[self.iu] = self.q + self.sag()

    def _err(self, q, target):
        self.k.qpos[self.iq] = q
        mujoco.mj_kinematics(self.m, self.k)
        mujoco.mj_comPos(self.m, self.k)
        R = self.k.site_xmat[self.site].reshape(3, 3)
        e_r = np.array([R[1, 2], -R[0, 2]])      # 기울기 오차(앞뒤, 좌우)
        return target - self.k.site_xpos[self.site], e_r

    def _dq(self, vec, damp=1e-4):
        mujoco.mj_jacSite(self.m, self.k, self.jp, self.jr, self.site)
        J = np.vstack([self.jp[:, self.iv], self.jr[:2, self.iv]])
        return J.T @ np.linalg.solve(J @ J.T + damp * np.eye(5), vec)

    def sag(self):
        """팔과 패드 무게 때문에 처지는 각도. 모터가 스프링처럼 버티므로 그만큼 더 올려 명령한다."""
        k, m, tau = self.k, self.m, np.zeros(N)
        for i, j in enumerate(self.joints):
            for b in self.links[i:]:
                r = k.xipos[b] - k.xanchor[j]
                tau[i] += m.body_mass[b] * 9.81 * (k.xaxis[j][0] * r[1] - k.xaxis[j][1] * r[0])
        return tau / H.SERVO_KP

    def _solve_home(self):
        """팔이 전부 패드 아래에 있는 자세(미리 찾아 둔 값)를 다듬는다."""
        q = H.START_Q.copy()
        for _ in range(50):
            q = q + self._dq(np.r_[self._err(q, self.home)], 1e-6)
        self._err(q, self.home)
        return q

    def track(self, p, v, dt):
        """목표 위치 p, 속도 v를 관절 명령으로 바꾼다."""
        ep, er = self._err(self.q, p)
        dq = np.clip(self._dq(np.r_[v + 5 * ep, 5 * er]), -H.SERVO_SPEED, H.SERVO_SPEED)
        self.d.ctrl[self.iu] = self.q + dq * dt + LAG * dq + self.sag()
        self.q = self.q + dq * dt

    def report(self):
        """실제 관절 각도로 계산한 패드 위치와 속도(드론에 무선으로 보내는 값)."""
        mujoco.mj_jacSite(self.m, self.d, self.jp, None, self.site)
        return self.d.site_xpos[self.site].copy(), self.jp[:, self.iv] @ self.d.qvel[self.iv]


class Catch:
    """드론이 낮게 내려왔을 때 패드를 정해진 궤적에서 조금 벗어나게 움직여 받아 준다.

    벗어나는 거리, 속도, 가속도에 한계가 있어서 패드를 완전히 멈추지는 못한다.
    """
    RANGE = H.HELP_RANGE                   # 궤적에서 벗어날 수 있는 거리 [m]
    SPEED, ACC = H.HELP_SPEED, H.HELP_ACC      # 벗어나는 속도 [m/s], 가속도 [m/s^2]
    LOW, HIGH = 1.6 * H.L, 2. * H.L                    # 드론이 LOW 아래로 내려오면(패드 위에서 자리를 잡을 때부터) 돕고, HIGH 위로 올라가면 그만둔다 [m]
    SHRINK, RAMP = .6, 1.                  # 궤적을 줄이는 비율, 다 줄이는 데 걸리는 시간 [s]

    def __init__(self):
        self.o, self.v, self.mid, self.gain = np.zeros(3), np.zeros(3), HOME.copy(), 0.

    def watch(self, p, dt):
        """궤적의 가운데(최근 1초쯤의 평균 위치)를 계속 기억해 둔다."""
        self.mid += (p - self.mid) * dt

    def rule(self, p, v, on, dt):
        """단순 규칙: 궤적을 가운데 쪽으로 줄여 흔들림을 절반 아래로 낮춘다. 갑자기 바꾸면 드론이 놀라므로 1초에 걸쳐 늘린다."""
        self.gain = min(max(self.gain + (dt if on else -dt) / self.RAMP, 0.), 1.)
        k = self.SHRINK * self.gain
        return -k * v + 5. * (-k * (p - self.mid) - self.o)

    def step(self, want, dt):
        room = np.sqrt(2 * self.ACC * np.maximum(self.RANGE - np.sign(want) * self.o, 0))     # 한계 앞에서 멈출 수 있는 속도
        want = np.clip(want, -self.SPEED, self.SPEED)
        want = np.sign(want) * np.minimum(np.abs(want), room)
        self.v = self.v + np.clip(want - self.v, -self.ACC * dt, self.ACC * dt)
        o = np.clip(self.o + self.v * dt, -self.RANGE, self.RANGE)
        self.v, self.o = (o - self.o) / dt, o


class Motion:
    """패드 궤적. speed는 최고 속도 [m/s]."""
    def __init__(self, kind, speed, rng):
        self.kind, self.speed = kind, speed
        self.c = HOME + rng.uniform(-H.SPREAD, H.SPREAD)
        self.ph = rng.uniform(0, 2 * np.pi, 3)
        self.A = H.SWING[1]
        if kind == "random":       # 세 축으로 불규칙하게(사인파 합)
            self.w = rng.uniform(.6, 1.4, 3)
            t = np.linspace(0, 60, 6000)
            vmax = np.max(np.linalg.norm(self._raw(t[:, None])[1], axis=1))
            self.w = self.w * speed / vmax

    def _raw(self, t):
        a = H.SWING
        w1, w2 = self.w, self.w * 1.7
        p = a * (.6 * np.sin(w1 * t + self.ph) + .4 * np.sin(w2 * t + 2 * self.ph))
        v = a * (.6 * w1 * np.cos(w1 * t + self.ph) + .4 * w2 * np.cos(w2 * t + 2 * self.ph))
        return p, v

    def __call__(self, t, t_land=None):
        """시각 t의 패드 목표 위치와 속도. 드론이 내린 뒤에는 천천히 멈추고 홈으로 돌아온다."""
        p, v = self._pose(t)
        if t_land is None or t < t_land + .8:
            return p, v
        s = min((t - t_land - .8) / 2.2, 1.)
        b, db = s * s * (3 - 2 * s), 6 * s * (1 - s) / 2.2
        return p + b * (HOME - p), (1 - b) * v + db * (HOME - p)

    def _pose(self, t):
        w = self.speed / self.A
        if self.kind == "static":
            p, v = self.c, np.zeros(3)
        elif self.kind == "line":
            p = self.c + [0, self.A * np.sin(w * t + self.ph[0]), 0]
            v = np.array([0, self.speed * np.cos(w * t + self.ph[0]), 0])
        elif self.kind == "circle":
            a, r = w * 1.0 * t + self.ph[0], self.A
            p = self.c + [r * np.cos(a) * .4, r * np.sin(a), 0]
            v = np.array([-r * w * np.sin(a) * .4, r * w * np.cos(a), 0])
        else:
            p, v = self._raw(t)
            p = p + self.c
        # 처음 2초 동안 홈에서 궤적으로 부드럽게 옮겨 간다
        s = min(t / 2, 1.)
        b, db = s * s * (3 - 2 * s), (6 * s * (1 - s) / 2 if s < 1 else 0)
        return HOME + b * (p - HOME), b * v + db * (p - HOME)
