"""조건별 성공률 표. python benchmark.py [시행 수] [동시 실행 수]"""
import sys
from multiprocessing import get_context
import numpy as np
import sim


def job(kw):
    r = sim.run(**kw)
    log = [x for x in r.pop("log")[::5] if 2.2 < x["t"] < (r["t"] or 99)]
    pad = np.array([x["pad"] for x in log])
    v = np.linalg.norm(np.diff(pad, axis=0), axis=1) / .02 if len(log) > 2 else [0]
    r["pad_speed"] = float(np.max(v))
    return r


CASES = [("static", 0.)] + [(m, s) for m in ("circle", "random") for s in (.3, .5, .7)]
if __name__ == "__main__":
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 20
    jobs = int(sys.argv[2]) if len(sys.argv) > 2 else 4
    todo = [(c, l, s) for c in CASES for l in (True, False) if l or c[1] <= .3 for s in range(n)]   # 통신 없는 조건은 느린 속도만
    with get_context("spawn").Pool(jobs) as p:
        res = []
        for r in p.imap(job, [dict(motion=c[0], speed=c[1], link=l, seed=s) for c, l, s in todo]):
            res.append(r)
            print(f"\r{len(res)}/{len(todo)}", end="", file=sys.stderr, flush=True)
    print("움직임   속도  통신  성공     평균오차  최대오차  충돌속도  기울기  시간   재시도  추락  실제최고속도")
    for c in CASES:
        for l in (True, False):
            g = [r for r, (c2, l2, _) in zip(res, todo) if (c2, l2) == (c, l)]
            if not g:
                continue
            k = [r for r in g if r["ok"]]
            f = lambda key, fn=np.mean: fn([r[key] for r in k]) if k else float("nan")
            print(f"{c[0]:7s} {c[1]:4.1f}  {'있음' if l else '없음'}  {len(k):2d}/{len(g)}  {f('offset')*100:6.1f}cm {f('offset', np.max)*100:6.1f}cm"
                  f"  {f('impact'):.2f}m/s  {f('tilt'):4.1f}도  {f('t'):4.1f}s  {np.mean([r['aborts'] for r in g]):4.1f}  {sum(r['crashed'] for r in g)}"
                  f"   {np.median([r['pad_speed'] for r in g]):.2f}m/s  실패 seed {[r['seed'] for r in g if not r['ok']]}")
