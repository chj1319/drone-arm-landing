"""학습한 보정값: 드론이 아는 정보(관측)를 받아 기존 착륙 판단에 더할 값을 낸다. numpy만 있으면 돌아간다."""
import numpy as np
from scene import LEG_Z

LIMIT = np.array([3., 3., .8])     # 보정값의 최대 크기: 수평 가속도 [m/s^2], 하강 속도 [m/s]
OBS = 25


def observe(s):
    """드론이 실제로 알 수 있는 값만 쓴다. 진짜 패드 위치는 들어가지 않는다."""
    k, t = s.pilot, s.d.time
    pad, vpad, apad, jpad = k.kf.x
    return np.clip(np.r_[
        (pad[:2] - s.p[:2]) / .15, (s.p[2] + LEG_Z - pad[2]) / .4, k.h / .4,        # 패드까지 거리, 목표 높이
        (vpad - s.v) / .4, vpad / .6, apad / 3., jpad[:2] / 10.,                    # 상대 속도, 패드의 움직임
        s.R[:2, 2] / .25, k.I[:2] / .2,                                             # 기체 기울기, 바람 보정
        min(t - k.last_seen, 1.), k.state == "하강", k.commit, k.t_gate is not None, # 마커를 본 지 얼마나 됐나, 단계
        min(k.aborts, 4) / 4, t / s.tmax], -5, 5)


class Policy:
    def __init__(self, src):
        """src: .npz 경로 또는 [W1, b1, W2, b2, W3, b3]"""
        if isinstance(src, str):
            with np.load(src) as z:
                src = [z[f"p{i}"] for i in range(6)]
        self.w = src

    def mean(self, x):
        W1, b1, W2, b2, W3, b3 = self.w
        return W3 @ np.tanh(W2 @ np.tanh(W1 @ x + b1) + b2) + b3

    def __call__(self, x):
        return LIMIT * np.clip(self.mean(x), -1, 1)
