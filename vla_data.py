"""VLA 학습 자료를 만든다: 드론 카메라 화면과, 그때 드론과 패드의 진짜 위치.

  python vla_data.py --scenes 2000 --seed 0 --out data/vla_0.npz

비행을 통째로 기록하는 대신 드론을 여러 자리에 놓고 찍는다. 길에서 벗어난 자리까지 고르게 담겨서, 조금 틀려도 돌아오는 법을 배운다.
정답 속도는 위치만 있으면 계산되므로(fleet.guide), 사진 한 장을 지시문 여러 개에 쓴다.
"""
import argparse
import os
import time
import cv2
import numpy as np
import mujoco
import hardware as AF
from arm import HOME
from drone import F
from fleet import COLORS, CRUISE, ITEMS, READY, Fleet, guide

SHOTS = 10                  # 장면(팔 자세, 색, 물건, 조명) 하나에서 찍는 장수


def in_view(p, pad, margin=.9):
    """패드 중심이 화면에 들어오는지(드론이 수평이라고 보고)."""
    d = np.abs(pad - p)
    return d[0] * F < margin * AF.CAM_W / 2 * d[2] and d[1] * F < margin * AF.CAM_H / 2 * d[2]


def scene(fl, rng):
    """색, 물건, 팔 자세, 조명이 다른 장면 하나."""
    m, d, n = fl.m, fl.d, fl.count
    mujoco.mj_resetData(m, d)
    colors = [str(c) for c in rng.permutation(list(COLORS))[:n]]
    items = [str(rng.choice(ITEMS)) if rng.uniform() < .3 else None for _ in range(n)]
    for b in fl.bays:
        b.reset("static", 0., rng, colors[b.j], items[b.j])
        goal = HOME + b.base + rng.uniform(-1, 1, 3) * [.06, .14, .04]
        for _ in range(15):
            b.arm.q = b.arm.q + b.arm._dq(np.r_[b.arm._err(b.arm.q, goal)], 1e-6)
        d.qpos[b.arm.iq] = b.arm.q
    m.light_diffuse[0] = np.array([.62, .60, .56]) * rng.uniform(.6, 1.3)
    m.vis.headlight.ambient[:] = np.array([.38, .38, .40]) * rng.uniform(.7, 1.3)
    return colors


def spot(rng, pads):
    """드론을 놓을 자리. 대부분은 어느 패드로 가는 길 위와 그 둘레, 나머지는 아무 데나."""
    while True:
        kind, g = rng.uniform(), pads[rng.integers(len(pads))]
        if kind < .55:
            p = np.array([rng.uniform(-.6, .6), rng.uniform(-.25, .25), g[2] + CRUISE + rng.uniform(-.1, .08)])
            for _ in range(rng.integers(0, 45)):
                p = p + guide(p, g)[0] * .1
            p = p + rng.normal(0, 1, 3) * [.08, .12, .04]
        elif kind < .8:
            p = g + [*rng.normal(0, .12, 2), READY + rng.uniform(-.06, .25)]
        else:
            p = np.array([rng.uniform(-1.05, 1.05), rng.uniform(-.5, .5), HOME[2] + rng.uniform(READY - .05, CRUISE + .1)])
        if p[2] > HOME[2] + .32 and any(in_view(p, q) for q in pads):
            return p


def main():
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("--scenes", type=int, default=2000)
    a.add_argument("--seed", type=int, default=0)
    a.add_argument("--out", default="data/vla_0.npz")
    o = a.parse_args()
    os.makedirs(os.path.dirname(o.out) or ".", exist_ok=True)
    cv2.setNumThreads(1)
    rng, fl = np.random.default_rng([o.seed, 77]), Fleet()
    m, d = fl.m, fl.d
    jpg, P, V, PAD, COL, t0 = [], [], [], [], [], time.time()
    for k in range(o.scenes):
        colors = scene(fl, rng)
        for _ in range(SHOTS):
            mujoco.mj_kinematics(m, d)
            pads = np.array([d.site_xpos[b.arm.site] for b in fl.bays])
            ps = [spot(rng, pads)]
            while len(ps) < fl.count:               # 나머지 드론은 부딪히지 않을 만큼 떨어진 곳에 둔다
                q = spot(rng, pads)
                if all(np.hypot(*(q - p)[:2]) > .3 for p in ps):
                    ps.append(q)
            for c, p in zip(fl.crafts, ps):
                tilt, yaw = np.radians(rng.normal(0, 4, 2)), np.radians(rng.uniform(-AF.YAW_ERR, AF.YAW_ERR))
                quat = np.zeros(4); mujoco.mju_euler2Quat(quat, np.array([tilt[0], tilt[1], yaw]), "xyz")
                d.qpos[c.q0:c.q0+7] = [*p, *quat]
            mujoco.mj_forward(m, d)
            for c, p in zip(fl.crafts, ps):
                v = np.r_[rng.uniform(-.5, .5, 2), rng.uniform(-.35, .2)]
                if rng.uniform() < .6:              # 대개는 어느 패드로 가던 중이다
                    v = guide(p, pads[rng.integers(len(pads))])[0] + rng.normal(0, .06, 3)
                d.qvel[c.v0:c.v0+3], d.qvel[c.v0+3:c.v0+6] = v, rng.normal(0, .3, 3)
                c.expo, c.eye_rng = rng.uniform(*AF.CAM_EXPO), rng
                near = min(fl.bays, key=lambda b: abs(pads[b.j][0] - p[0]))
                shot = near.eye.spoil(fl.photo(c.cam_name, 2 * AF.CAM_W, 2 * AF.CAM_H), p - pads[near.j], d.xmat[c.bid].reshape(3, 3).copy(), v, d.qvel[c.v0+3:c.v0+6], c.expo, rng, color=True)
                shot = np.clip(shot * (rng.uniform(.8, 1.15) * rng.uniform(.93, 1.07, 3)), 0, 255).astype(np.uint8)      # 밝기와 색감
                jpg.append(cv2.imencode(".jpg", shot, [cv2.IMWRITE_JPEG_QUALITY, 92])[1].ravel())
                P.append(p); V.append(v); PAD.append(pads); COL.append([list(COLORS).index(x) for x in colors])
        if (k + 1) % 100 == 0:
            print(f"{k+1}/{o.scenes} 장면, {len(P)}장, {time.time()-t0:.0f}초", flush=True)
    np.savez(o.out, jpg=np.concatenate(jpg), end=np.cumsum([len(x) for x in jpg]), p=np.array(P, np.float32), v=np.array(V, np.float32), pads=np.array(PAD, np.float32), color=np.array(COL, np.int8))


if __name__ == "__main__":
    main()
