"""태그 없는 패드를 찾는 신경망의 학습 자료: 드론 카메라 화면과, 화소마다 패드의 어디를 보고 있는지 계산할 값.

  python pad_data.py --look h --count 20000 --seed 1 --out data/pad_h_1.npz
"""
import argparse
import os
import time
import cv2
import mujoco
import numpy as np
import hardware as AF
from arm import HOME
from drone import F, K, R_BC
from padnet import TURN
from scene import LOOKS
from sim import Sim, rotvec

cv2.setNumThreads(1)


def pose_arm(arm, goal):
    """팔을 goal에 패드가 오는 자세로 바로 옮긴다."""
    for _ in range(15):
        arm.q = arm.q + arm._dq(np.r_[arm._err(arm.q, goal)], 1e-6)
    arm.d.qpos[arm.iq] = arm.q


def light(m, rng):
    m.light_diffuse[0] = np.array([.62, .60, .56]) * rng.uniform(.4, 1.3)
    m.light_dir[0] = [rng.uniform(-.6, .6), rng.uniform(-.6, .6), -1.]
    m.vis.headlight.ambient[:] = np.array([.38, .38, .40]) * rng.uniform(.5, 1.3)


def place(rng, f):
    """패드에서 본 드론의 위치와 자세. 팔이 옆으로 돌면 패드의 방향도 돌아가므로 좌우 45도까지 섞는다. 낮은 곳을 더 많이 찍고, 패드가 일부만 보이는 자리도 넣는다."""
    z = np.exp(rng.uniform(np.log(.016), np.log(.65)))           # 렌즈 높이
    reach = .6 * AF.PAD_HALF + .9 * z
    xy = rng.normal(0, .03 + .25 * z, 2) if rng.uniform() < .6 else rng.uniform(-reach, reach, 2)
    lean = min(22., 5 + 80 * z)
    R = TURN @ rotvec(np.radians([0., 0., rng.uniform(-45, 45)])) @ rotvec(np.radians(np.clip(rng.normal(0, lean / 2, 2), -lean, lean).tolist() + [0.]))
    return np.array([*np.clip(xy, -.55, .55), 0.]) + R[:, 2] * f.cam + [0, 0, z], R


def view(x, R, cam):
    """패드 평면의 점(x, y, 1) -> 화소. drone.Vision.spoil과 같은 식."""
    Rc = R_BC @ R.T
    return K @ np.column_stack([Rc[:, 0], Rc[:, 1], -Rc @ (x - R[:, 2] * cam)])


def moved(x, R, v, om, cam, e=1e-3):
    """1ms 사이에 화소가 옮겨 가는 변환. 롤링 셔터로 밀린 만큼 정답도 밀기 위해 남긴다."""
    return view(x, R, cam) @ np.linalg.inv(view(x + v * e, R @ cv2.Rodrigues(om * e)[0], cam))


def fleet(o, rng, t0):
    """팔 3대 장면. 드론 세 대를 아무 패드 위에 놓고 저마다 찍는다. 물건이 놓인 패드는 착륙하지 않으므로 학습에서 뺀다."""
    from fleet import Fleet
    from vla_data import scene
    fl = Fleet(look=o.look); m, d = fl.m, fl.d
    img = np.zeros((o.count, AF.CAM_H, AF.CAM_W), np.uint8)
    to_pad, flow, free = np.zeros((o.count, 3, 3, 3), np.float32), np.zeros((o.count, 3, 3), np.float32), np.zeros((o.count, 3), bool)
    n = 0
    while n < o.count:
        if n % 12 == 0:
            scene(fl, rng); light(m, rng)
            mujoco.mj_forward(m, d)
        pads = [(d.site_xpos[b.arm.site].copy(), d.site_xmat[b.arm.site].reshape(3, 3).copy()) for b in fl.bays]
        where = []
        while len(where) < fl.count:
            j = int(rng.integers(len(pads))); x, R = place(rng, fl.f)
            x, R = pads[j][0] + pads[j][1] @ x, pads[j][1] @ R
            if all(np.hypot(*(x - y)[:2]) > .2 for _, y, _ in where):
                where.append((j, x, R))
        for c, (j, x, R) in zip(fl.crafts, where):
            q = np.zeros(4); mujoco.mju_mat2Quat(q, R.ravel()); d.qpos[c.q0:c.q0+7] = [*x, *q]
        mujoco.mj_kinematics(m, d); mujoco.mj_camlight(m, d)
        for c, (j, x, R) in zip(fl.crafts, where):
            if n == o.count:
                break
            v, om = rng.normal(0, .15, 3), rng.normal(0, .6, 3)
            rgb = fl.photo(c.cam_name, 2 * AF.CAM_W, 2 * AF.CAM_H)
            shot = fl.bays[j].eye.spoil(rgb, x - pads[j][0], R, v, om, rng.uniform(*AF.CAM_EXPO), rng, color=True)
            shot = np.clip(shot * (rng.uniform(.8, 1.15) * rng.uniform(.93, 1.07, 3)), 0, 255).astype(np.uint8)
            img[n] = cv2.cvtColor(shot, cv2.COLOR_RGB2GRAY)
            flow[n] = moved(x - pads[j][0], R, v, om, fl.f.cam)
            for k, (p, Rp) in enumerate(pads):
                to_pad[n, k] = TURN @ np.linalg.inv(view(Rp.T @ (x - p), Rp.T @ R, fl.f.cam))
                free[n, k] = fl.bays[k].item is None
            n += 1
        if n % 3000 == 0:
            print(f"{n}/{o.count}  {time.time() - t0:.0f}초", flush=True)
    os.makedirs(os.path.dirname(o.out) or ".", exist_ok=True)
    np.savez(o.out, img=img, to_pad=to_pad, flow=flow, free=free)


def main():
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("--look", choices=LOOKS, default="h")
    a.add_argument("--count", type=int, default=20000)
    a.add_argument("--seed", type=int, default=0)
    a.add_argument("--fleet", action="store_true", help="색이 다른 패드 3개와 다른 드론이 함께 보이는 장면")
    a.add_argument("--out", required=True)
    o = a.parse_args()
    rng, t0 = np.random.default_rng([o.seed, 77]), time.time()
    if o.fleet:
        fleet(o, rng, t0); return
    s = Sim(look=o.look)
    img = np.zeros((o.count, AF.CAM_H, AF.CAM_W), np.uint8)
    to_pad, flow, pose = np.zeros((o.count, 3, 3), np.float32), np.zeros((o.count, 3, 3), np.float32), np.zeros((o.count, 12), np.float32)
    for n in range(o.count):
        if n % 10 == 0:
            s.reset("static", 0., int(rng.integers(1 << 31)))
            pose_arm(s.arm, HOME + rng.uniform(-1, 1, 3) * [.06, .14, .04]); light(s.m, rng)
            mujoco.mj_forward(s.m, s.d)
        pad, Rp = s.d.site_xpos[s.arm.site].copy(), s.d.site_xmat[s.arm.site].reshape(3, 3).copy()
        x, R = place(rng, s.f)
        q = np.zeros(4); mujoco.mju_mat2Quat(q, (Rp @ R).ravel())
        s.d.qpos[s.q0:s.q0+7] = [*(pad + Rp @ x), *q]
        mujoco.mj_kinematics(s.m, s.d); mujoco.mj_camlight(s.m, s.d)
        v, om = rng.normal(0, .15, 3), rng.normal(0, .6, 3)
        img[n] = s.shoot(x, R, v, om, rng.uniform(*AF.CAM_EXPO), rng)
        to_pad[n] = TURN @ np.linalg.inv(view(x, R, s.f.cam)); flow[n] = moved(x, R, v, om, s.f.cam); pose[n] = np.r_[x, R.ravel()]
        if n % 2000 == 1999:
            print(f"{n + 1}/{o.count}  {time.time() - t0:.0f}초", flush=True)
    os.makedirs(os.path.dirname(o.out) or ".", exist_ok=True)
    np.savez(o.out, img=img, to_pad=to_pad, flow=flow, pose=pose)


if __name__ == "__main__":
    main()
