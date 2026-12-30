"""로봇 팔: 패드를 수평으로 유지한 채 원하는 궤적을 따라 움직인다."""
import mujoco
import numpy as np

LAG = 0.2   # UR5e 모델 관절 서보의 kv/kp. 속도에 비례한 지연을 미리 보상한다.
HOME = np.array([.48, 0., .75])     # 팔이 끝까지 뻗지 않고 모든 궤적을 따라갈 수 있는 작업 중심


class Arm:
    def __init__(self, model, data):
        self.m, self.d = model, data
        self.k = mujoco.MjData(model)        # 역기구학 계산용 사본
        self.site = model.site("pad_top").id
        self.jp, self.jr = np.zeros((3, model.nv)), np.zeros((3, model.nv))
        self.q = self._solve_home()
        data.qpos[:6] = self.q
        data.ctrl[:6] = self.q

    def _err(self, q, target):
        self.k.qpos[:6] = q
        mujoco.mj_kinematics(self.m, self.k)
        mujoco.mj_comPos(self.m, self.k)
        R = self.k.site_xmat[self.site].reshape(3, 3)
        e_r = .5 * np.array([R[1, 2] - R[2, 1], R[2, 0] - R[0, 2], R[0, 1] - R[1, 0]])      # 기울기 오차
        return target - self.k.site_xpos[self.site], e_r

    def _dq(self, vec, damp=1e-3):
        mujoco.mj_jacSite(self.m, self.k, self.jp, self.jr, self.site)
        J = np.vstack([self.jp[:, :6], self.jr[:, :6]])
        return J.T @ np.linalg.solve(J @ J.T + damp * np.eye(6), vec)

    def _solve_home(self):
        """팔이 전부 패드 아래에 있는 자세(미리 찾아 둔 값)를 다듬는다."""
        q = np.array([.2461, 2.9308, 1.1924, .5892, 1.5708, 1.3247])
        for _ in range(50):
            q = q + self._dq(np.r_[self._err(q, HOME)], 1e-4)
        return q

    def track(self, p, v, dt):
        """목표 위치 p, 속도 v를 관절 명령으로 바꾼다."""
        ep, er = self._err(self.q, p)
        dq = np.clip(self._dq(np.r_[v + 5 * ep, 5 * er]), -2.5, 2.5)
        self.q = self.q + dq * dt
        self.d.ctrl[:6] = self.q + LAG * dq

    def report(self):
        """실제 관절 각도로 계산한 패드 위치와 속도(드론에 무선으로 보내는 값)."""
        mujoco.mj_jacSite(self.m, self.d, self.jp, None, self.site)
        return self.d.site_xpos[self.site].copy(), self.jp[:, :6] @ self.d.qvel[:6]


class Motion:
    """패드 궤적. speed는 최고 속도 [m/s]."""
    def __init__(self, kind, speed, rng):
        self.kind, self.speed = kind, speed
        self.c = HOME + rng.uniform([-.08, -.18, -.12], [.08, .18, .08])
        self.ph = rng.uniform(0, 2 * np.pi, 3)
        self.A = .18
        if kind == "random":       # 세 축으로 불규칙하게(사인파 합)
            self.w = rng.uniform(.6, 1.4, 3)
            t = np.linspace(0, 60, 6000)
            vmax = np.max(np.linalg.norm(self._raw(t[:, None])[1], axis=1))
            self.w = self.w * speed / vmax

    def _raw(self, t):
        a = np.array([.10, .16, .06])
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
            p = self.c + [r * np.cos(a) * .6, r * np.sin(a), 0]
            v = np.array([-r * w * np.sin(a) * .6, r * w * np.cos(a), 0])
        else:
            p, v = self._raw(t)
            p = p + self.c
        # 처음 2초 동안 홈에서 궤적으로 부드럽게 옮겨 간다
        s = min(t / 2, 1.)
        b, db = s * s * (3 - 2 * s), (6 * s * (1 - s) / 2 if s < 1 else 0)
        return HOME + b * (p - HOME), b * v + db * (p - HOME)
