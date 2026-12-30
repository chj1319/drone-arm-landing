"""조건별 성공률 표.

  python benchmark.py 20                       기존 제어기, 조건마다 20번
  python benchmark.py 20 --policy policy.npz   학습한 보정값을 더해서
"""
import argparse
import os
import sys
from collections import Counter
from multiprocessing import get_context
import numpy as np
import sim


def job(kw):
    r = sim.run(**kw); r.pop("log")
    return r


LINK = [("static", 0.)] + [(m, s) for m in ("circle", "random") for s in (.3, .5, .7)] + [("random", 1.), ("random", 1.3)]
NO_LINK = [("static", 0.), ("circle", .3), ("random", .3)]       # 통신 없는 조건은 느린 속도만
if __name__ == "__main__":
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("n", type=int, nargs="?", default=20, help="조건마다 시험 횟수")
    a.add_argument("--jobs", type=int, default=os.cpu_count() or 4)
    a.add_argument("--policy", help="학습한 보정값 파일. 통신이 있는 조건에만 쓴다")
    a.add_argument("--seed", type=int, default=0, help="첫 seed")
    a.add_argument("--only", help="쉼표로 구분한 조건만. 예: random1.0,circle0.7")
    a.add_argument("--catch", action="store_true", help="팔이 착지를 돕는다")
    a.add_argument("--fast", action="store_true", help="카메라 화면 대신 오차를 섞은 위치값 사용")
    a.add_argument("--any-drone", action="store_true", help="seed마다 크기, 무게, 힘이 다른 기체로 난다")
    o = a.parse_args()
    cases = [(m, s, l) for l, cs in ((True, LINK), (False, () if o.policy else NO_LINK)) for m, s in cs
             if not o.only or f"{m}{s}" in o.only.split(",")]
    todo = [dict(motion=m, speed=s, link=l, seed=o.seed + k, fast=o.fast, policy=o.policy, catch=o.catch, **({"frame": "random"} if o.any_drone else {})) for m, s, l in cases for k in range(o.n)]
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
