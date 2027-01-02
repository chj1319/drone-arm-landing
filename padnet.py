"""태그 없는 패드 찾기: 신경망이 화소마다 '패드의 어디를 보고 있는지'를 내고, 그 답들에 가장 잘 맞는 드론의 위치를 계산한다.

패드가 일부만 보여도 되고, 신경망이 자신 없는 화소는 적게 쓴다. 학습은 train_pad.py, 자료는 pad_data.py.
"""
import os
import cv2
import numpy as np
from drone import AIRFRAME, CAM_H, CAM_W, K, PAD_HALF, R_BC, Vision

STEP = 4                        # 신경망은 4화소마다 답한다
HERE = os.path.dirname(os.path.abspath(__file__))
LEAN = np.radians([3., 3., 6.])  # 드론이 보낸 자세(기울기 둘, 방향)를 믿는 정도. 패드가 조금만 보여 자세를 알기 어려울 때 쓴다
TURN = np.diag([-1., -1., 1.])  # 패드 좌표축은 x가 손목 쪽이라 드론과 반대다. 신경망은 반 바퀴 돌린 축으로 답한다
KINV = np.linalg.inv(K)


class PadVision(Vision):
    """Vision과 쓰는 법이 같다. last에는 패드라고 본 곳의 네 모서리를 태그처럼 넣는다(영상에 그리는 용도)."""
    SURE, LEAST = .5, 40                    # 패드로 칠 가능성, 필요한 화소 수
    WORST = .012, .06                       # 이보다 불확실한 답은 버린다 [m]: 첫 값 + 둘째 값 x 높이
    JUMP = .025, .25                        # 짐작한 자리(near)에서 이보다 먼 답은 버린다 [m]. 낮은 곳에서는 H의 비슷한 부분끼리 헷갈릴 수 있다

    def __init__(self, cam=AIRFRAME.cam, look="h", net=None):
        self.cam, self.last, self.err = cam, ((), None), None
        self.path, self.net = net or os.path.join(HERE, f"pad_{look}.onnx"), None
        v, u = np.mgrid[:CAM_H // STEP, :CAM_W // STEP] * float(STEP) + (STEP - 1) / 2
        self.rays = np.dstack([u, v, np.ones_like(u)]) @ KINV.T       # 화소마다의 방향(카메라 좌표)

    def __call__(self, img, R_guess=TURN, near=None):
        self.last = (), None
        return self.fit(self.ask(img), R_guess, near)

    def ask(self, img):
        """흑백 화면 -> 신경망의 답 [5, 60, 80]."""
        if self.net is None:
            self.net = cv2.dnn.readNetFromONNX(self.path)
        self.net.setInput(img[None, None].astype(np.float32) / 255)
        return self.net.forward()[0]

    def fit(self, y, R_guess, near=None):
        """신경망의 답 -> 패드 중심(드론 몸체 좌표). R_guess: 패드에서 본 드론의 자세, near: 패드가 있을 만한 곳(몸체 좌표). 패드가 여러 개 보일 때 고르는 데 쓴다."""
        R_guess = TURN @ R_guess
        on = y[0] > np.log(self.SURE / (1 - self.SURE))
        if near is not None:            # 이 패드의 점이라면 드론에서 near + (패드 위의 점) 방향에 보여야 한다
            at = R_BC @ (near + [0, 0, self.cam])
            side = (R_BC @ R_guess.T)[:, :2]
            want = at + (y[1:3].transpose(1, 2, 0) * PAD_HALF) @ side.T
            on &= np.linalg.norm(want[..., :2] / np.maximum(want[..., 2:], 1e-3) - self.rays[..., :2], axis=-1) * max(at[2], .01) < .10
        if on.sum() < self.LEAST:
            return None
        xy, sd = y[1:3][:, on].T.astype(float) * PAD_HALF, np.exp(np.clip(y[3:5][:, on].T.astype(float), -7, 2)) * PAD_HALF
        ray = self.rays[on]
        # 미지수: 카메라에서 본 패드 중심 t와 자세의 작은 차이 w. 화소의 광선이 패드와 만나는 점이 신경망의 답 xy와 같아야 한다
        Rc, prior = R_BC @ R_guess.T, np.diag(np.r_[0, 0, 0, 1 / LEAN**2])
        w, t = np.zeros(3), None
        R = Rc
        for n in range(8):
            a = ray @ R                                     # 광선을 패드 좌표로
            if t is None:                                   # 첫 값: 자세를 믿고 선형으로 푼다. xy + R^T t는 a에 비례한다
                s = a[:, :2] / a[:, 2:]
                A = np.zeros((2 * len(s), 3)); A[0::2, 0] = A[1::2, 1] = 1; A[0::2, 2], A[1::2, 2] = -s[:, 0], -s[:, 1]
                W = 1 / sd.ravel()
                for _ in range(4):
                    c = np.linalg.lstsq(A * W[:, None], -xy.ravel() * W, rcond=None)[0]
                    r = (A @ c + xy.ravel()) / sd.ravel()
                    W = 1 / sd.ravel() / np.sqrt(np.maximum(np.abs(r), 1.))
                t = R @ c
            c = R.T @ t                                     # 패드 좌표로 본 (카메라 -> 패드 중심)
            k = c[2] / a[:, 2]
            hit = a[:, :2] * k[:, None] - c[:2]             # 광선이 패드와 만나는 점
            r = (hit - xy) / sd
            W = 1 / np.maximum(np.abs(r), 1.)
            J = np.zeros((len(a), 2, 6))
            J[:, 0, 0] = J[:, 1, 1] = -1; J[:, :, 2] = a[:, :2] / a[:, 2:]          # c에 대한 미분
            for j in range(3):                              # R -> R exp(w). a와 함께 돈다
                da = np.cross(a, np.eye(3)[j])
                J[:, :, 3 + j] = k[:, None] * (da[:, :2] - a[:, :2] * (da[:, 2:] / a[:, 2:]))
            J = J / sd[..., None]
            JW = (J * W[..., None]).reshape(-1, 6).T
            Hs = JW @ J.reshape(-1, 6) + prior * self.TRUST
            g = JW @ r.ravel() + np.r_[0, 0, 0, w / LEAN**2] * self.TRUST
            d = -np.linalg.solve(Hs + 1e-9 * np.eye(6), g)
            w = w + d[3:]
            R = Rc @ cv2.Rodrigues(w)[0]
            t = R @ (c + d[:3])
            if np.abs(d[:3]).max() < 1e-5:
                break
        self.err = float(np.sqrt(np.linalg.inv(Hs + 1e-9 * np.eye(6))[[0, 1, 2], [0, 1, 2]].max() * self.TRUST))
        if not .005 < t[2] < 3 or self.err > self.WORST[0] + self.WORST[1] * t[2]:
            return None
        if near is not None and np.linalg.norm(t - at) > self.JUMP[0] + self.JUMP[1] * t[2]:
            return None
        box = np.array([[-1, 1, 0], [1, 1, 0], [1, -1, 0], [-1, -1, 0.]]) * PAD_HALF @ R.T + t
        if (box[:, 2] > .01).all():
            self.last = (np.float32((box @ K.T)[:, :2] / box[:, 2:])[None],), None
        return R_BC @ t - [0, 0, self.cam]

    TRUST = 150.                # 이웃한 화소의 오차는 서로 비슷하므로, 화소 수를 이만큼 나눠 센다
