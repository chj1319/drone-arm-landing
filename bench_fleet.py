"""드론 여러 대 시험. 조건마다 여러 번 날려 성공률을 낸다.

  python bench_fleet.py --goal truth --nav oracle    목적지도 길도 정답: 비행과 충돌 방지만 시험
  python bench_fleet.py --goal truth --nav vla       목적지는 정답, 이동은 VLA
  python bench_fleet.py --goal vlm --nav vla         명령문부터 착륙까지 전부
  python bench_fleet.py --goal vlm --nav vla --video a.mp4 --seed 3 --n 1

한 번에 드론 3대가 난다. 명령문, 패드 색, 물건, 패드의 움직임은 seed마다 다르다(vlm.problem).
"""
import argparse
import json
import time
import cv2
import numpy as np
from fleet import COLORS, Fleet, Oracle
import vlm

cv2.setNumThreads(1)


def truth_goal(seed, colors, items):
    """빈 패드마다 드론을 한 대씩 무작위로 보낸다."""
    rng = np.random.default_rng([seed, 41])
    free = [c for c, i in zip(colors, items) if i is None]
    who = rng.permutation(len(colors))[:len(free)]
    return {int(i) + 1: (free[list(who).index(i)] if i in who else "wait") for i in range(len(colors))}


def fly(fl, seed, goal_by, nav, speed, vla=None, keep=False, motion="random", model=vlm.MODEL):
    """임무 하나. 결과 사전을 돌려준다."""
    colors, items, text, good = vlm.problem(seed, fl.count)
    fl.reset(seed, motion, speed, colors, items, keep)
    wait, out = 1., dict(seed=seed, colors=colors, items=items)
    if goal_by == "vlm":
        t0 = time.time()
        pads = vlm.read_pads(fl.surveys(), fl.count, model, fl.find)
        plan = vlm.assign(text, pads, range(1, fl.count + 1), model)
        wait = min(time.time() - t0, 6.)
        out.update(text=text, pads=pads, plan_ok=plan is not None and good(plan), think=wait)
        plan = plan or {i + 1: "wait" for i in range(fl.count)}
    else:
        plan = truth_goal(seed, colors, items)
    goal = {i - 1: c for i, c in plan.items() if c != "wait"}
    idle = [i for i in range(fl.count) if i not in goal]
    if nav == "vla":
        vla.start(goal)
        rs = fl.run(vla, wait, idle)
    else:
        rs = fl.run(Oracle({i: colors.index(c) for i, c in goal.items() if c in colors}), wait, idle)
    out.update(plan=plan, sent=len(goal), closest=fl.closest, bumped=fl.bumped, crashed=sum(r["crashed"] for r in rs),
               there=sum(rs[i].get("color") == c for i, c in goal.items()), ok=sum(bool(rs[i]["ok"]) and rs[i].get("color") == c for i, c in goal.items()),
               why=[rs[i]["why"] or ([] if rs[i].get("color") == goal[i] else ["다른 패드에 내림"]) for i in goal], took=[rs[i].get("took") and rs[i]["took"] - wait for i in goal])
    out["mission"] = out["ok"] == out["sent"] and not out["crashed"] and not out["bumped"] and out.get("plan_ok", True)
    return out


def main():
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("--goal", choices=["truth", "vlm"], default="truth")
    a.add_argument("--nav", choices=["oracle", "vla"], default="oracle")
    a.add_argument("--n", type=int, default=10)
    a.add_argument("--seed", type=int, default=1000)
    a.add_argument("--speed", type=float, default=.1, help="패드 최고 속도 [m/s]")
    a.add_argument("--pad", choices=("tag", "h"), default="tag", help="패드 그림: ArUco 태그 또는 헬기장 H")
    a.add_argument("--weights")
    a.add_argument("--video")
    a.add_argument("--out", help="비행마다의 결과를 적을 파일(.jsonl)")
    o = a.parse_args()
    vla = None
    if o.nav == "vla":
        from vla import VLA, WEIGHTS
        vla = VLA(o.weights or WEIGHTS)
    fl, rows = Fleet(look=o.pad), []
    for s in range(o.seed, o.seed + o.n):
        r = fly(fl, s, o.goal, o.nav, o.speed, vla, bool(o.video)); rows.append(r)
        if o.out:
            with open(o.out, "a") as f:
                f.write(json.dumps(r, ensure_ascii=False, default=float) + "\n")
        print(s, "성공" if r["mission"] else "실패", r.get("text", ""), r["plan"], f"{r['ok']}/{r['sent']}", "" if r["mission"] else [*r["why"], "배정 틀림" if not r.get("plan_ok", True) else ""], f"최소 거리 {r['closest']:.2f}m", "부딪힘" if r["bumped"] else "", flush=True)
        if o.video:
            from fleet_video import save
            save(o.video, fl, r); fl.log = []
    tot = lambda k: sum(r[k] for r in rows)
    print(f"임무 {tot('mission')}/{len(rows)}  지시한 패드에 도착 {tot('there')}/{tot('sent')}  착륙까지 성공 {tot('ok')}/{tot('sent')}  추락 {tot('crashed')}  드론끼리 부딪힘 {tot('bumped')}"
          f"  가장 가까웠던 거리 {min(r['closest'] for r in rows):.2f}m  이동 시간 {np.median([t for r in rows for t in r['took'] if t] or [0]):.1f}초"
          + (f"  VLM 배정 {tot('plan_ok')}/{len(rows)}, {np.median([r['think'] for r in rows]):.1f}초" if o.goal == "vlm" else "")
          + (f"  VLA 계산 {np.median(vla.took)*1000:.0f}ms(가장 길 때 {max(vla.took)*1000:.0f}ms)" if vla else ""))


if __name__ == "__main__":
    main()
