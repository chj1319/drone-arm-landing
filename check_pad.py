"""패드 찾기가 얼마나 정확한지 높이별로 잰다. 태그와 태그 없는 패드를 같은 자리, 같은 흔들림으로 비교한다.

  python check_pad.py --count 900
"""
import argparse
from multiprocessing import get_context
import mujoco
import numpy as np
import hardware as AF
from arm import HOME
from pad_data import light, place, pose_arm
from scene import LOOKS
from sim import Sim, rotvec

BINS = [.016, .03, .06, .12, .25, .45, .65]


def measure(look, count, seed):
    """[렌즈 높이, 수평 오차, 높이 오차(못 찾으면 nan)]"""
    rng, s, out = np.random.default_rng([seed, 78]), Sim(look=look), []
    for n in range(count):
        s.reset("static", 0., n)
        pose_arm(s.arm, HOME + rng.uniform(-1, 1, 3) * [.06, .14, .04]); light(s.m, rng)
        x, R = place(rng, s.f)
        v, om, expo = rng.normal(0, .15, 3), rng.normal(0, .6, 3), rng.uniform(*AF.CAM_EXPO)
        x[:2] *= .5                     # 착륙 중에 실제로 지나는 자리에 가깝게
        mujoco.mj_forward(s.m, s.d)
        pad, Rp = s.d.site_xpos[s.arm.site].copy(), s.d.site_xmat[s.arm.site].reshape(3, 3).copy()
        q = np.zeros(4); mujoco.mju_mat2Quat(q, (Rp @ R).ravel())
        s.d.qpos[s.q0:s.q0+7] = [*(pad + Rp @ x), *q]
        mujoco.mj_kinematics(s.m, s.d); mujoco.mj_camlight(s.m, s.d)
        got = s.eye(s.shoot(x, R, v, om, expo, np.random.default_rng([seed, n])), Rp.T @ s.tip @ Rp @ R)
        e = np.full(3, np.nan) if got is None else Rp.T @ s.tip @ Rp @ R @ got + x       # 드론이 아는 자세의 치우침까지 들어간, PC가 실제로 쓰는 값의 오차
        out.append([x[2] - s.f.cam * R[2, 2], *e])
    s.close()
    return np.array(out)


if __name__ == "__main__":
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("--count", type=int, default=900)
    a.add_argument("--seed", type=int, default=0)
    a.add_argument("--looks", nargs="+", choices=LOOKS, default=("tag", "h"))
    o = a.parse_args()
    print("렌즈 높이      " + "".join(f"{k:>34s}" for k in o.looks) + "\n" + " " * 14 + "     찾음   수평 중앙값/95%  높이 중앙값" * len(o.looks))
    parts = [(k, o.count // 2, o.seed + i) for k in o.looks for i in range(2)]
    with get_context("spawn").Pool(2) as pool:              # 동시에 2개까지만
        got = pool.starmap(measure, parts, chunksize=1)
    res = [np.vstack(got[i:i + 2]) for i in range(0, len(got), 2)]
    for lo, hi in zip(BINS, BINS[1:]):
        row = f"{lo*100:4.1f}~{hi*100:4.1f}cm "
        for r in res:
            g = r[(r[:, 0] >= lo) & (r[:, 0] < hi)]; k = g[~np.isnan(g[:, 1])]
            h = np.hypot(k[:, 1], k[:, 2]) * 1000
            row += f"   {len(k) / max(len(g), 1):5.0%}  " + (f"{np.median(h):5.1f}/{np.quantile(h, .95):5.1f}mm  {np.median(np.abs(k[:, 3])) * 1000:5.1f}mm" if len(k) else " " * 24)
        print(row)
