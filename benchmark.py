"""조건별 성공률 표.

  python benchmark.py 20                       기존 제어기, 조건마다 20번
  python benchmark.py 20 --policy policy.npz   학습한 보정값을 더해서
"""
import argparse
import os
import sys
from collections import Counter
from multiprocessing import get_context
import cv2
import numpy as np
import sim

cv2.setNumThreads(1)        # 여러 비행을 동시에 돌리므로 비행 하나는 코어 하나만 쓴다


def spare_jobs():
    """다른 프로그램이 쓸 몫을 남기고 동시에 돌릴 비행 수: 코어의 1/4, 남은 메모리의 1/4 중 작은 쪽."""
    n = (os.cpu_count() or 4) // 4
    try:
        with open("/proc/meminfo") as f:
            free = next(int(x.split()[1]) for x in f if x.startswith("MemAvailable")) / 1e6
        n = min(n, int(free / 4 / .6))
    except (OSError, StopIteration):
        pass
    return max(n, 1)


def job(kw):
    r = sim.run(**kw); r.pop("log")
    return r


LINK = [("static", 0.)] + [(m, s) for m in ("circle", "random") for s in (.1, .2)] + [("random", .3)]
NO_LINK = [("static", 0.), ("circle", .1), ("random", .1)]       # 통신 없는 조건은 느린 속도만
if __name__ == "__main__":
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("n", type=int, nargs="?", default=20, help="조건마다 시험 횟수")
    a.add_argument("--jobs", type=int, default=spare_jobs(), help="동시에 돌릴 비행 수. 하나가 메모리를 약 0.6GB 쓴다")
    a.add_argument("--policy", help="학습한 보정값 파일. 통신이 있는 조건에만 쓴다")
    a.add_argument("--seed", type=int, default=0, help="첫 seed")
    a.add_argument("--only", help="쉼표로 구분한 조건만. 예: random0.3,circle0.2")
    a.add_argument("--catch", action="store_true", help="팔이 착지를 돕는다")
    a.add_argument("--fast", action="store_true", help="카메라 화면 대신 오차를 섞은 위치값 사용")
    a.add_argument("--drone", choices=[*sim.AF.DRONES, "random"], default="litewing", help="기체. random은 seed마다 크기, 무게, 힘이 다르다")
    o = a.parse_args()
    cases = [(m, s, l) for l, cs in ((True, LINK), (False, () if o.policy else NO_LINK)) for m, s in cs
             if not o.only or f"{m}{s}" in o.only.split(",")]
    todo = [dict(motion=m, speed=s, link=l, seed=o.seed + k, fast=o.fast, policy=o.policy, catch=o.catch, frame=o.drone) for m, s, l in cases for k in range(o.n)]
    with get_context("spawn").Pool(o.jobs) as p:
        res = []
        for r in p.imap(job, todo):
            res.append(r)
            print(f"\r{len(res)}/{len(todo)}", end="", file=sys.stderr, flush=True)
    print("\n움직임   속도  통신  성공     평균오차  최대오차  닿는속도(아래/옆)  기울기  밀림  시간   재시도  추락  미착륙  예전기준")
    for i, (m, s, l) in enumerate(cases):
        g = res[i * o.n:(i + 1) * o.n]
        k = [r for r in g if r["ok"]]
        f = lambda key, fn=np.mean: fn([r[key] for r in k]) if k else float("nan")
        print(f"{m:7s} {s:4.1f}  {'있음' if l else '없음'}  {len(k):3d}/{len(g)}  {f('offset')*100:6.1f}cm {f('offset', np.max)*100:6.1f}cm"
              f"  {f('sink'):.2f}/{f('side'):.2f}m/s  {f('tilt'):4.1f}도  {f('slip')*100:3.1f}cm  {f('t'):4.1f}s  {np.mean([r['aborts'] for r in g]):4.1f}  {sum(r['crashed'] for r in g):3d}"
              f"  {sum(r['t'] is None and not r['crashed'] for r in g):4d}  {sum(r['stay'] for r in g):4d}   실패 {dict(Counter(w for r in g for w in r['why']))}")
