"""GPU 시뮬레이션(gpu_sim.py)이 기존 CPU 시뮬레이션(sim.py --fast)과 같게 움직이는지 확인한다.

  python check_gpu.py                      잡음을 끄고 같은 조건에서 비행을 한 단계씩 비교
  python check_gpu.py --stats 60           잡음을 켜고 조건별 성공률 비교(CPU 60번, GPU 2048번)
"""
import argparse
import os
from multiprocessing import get_context
import numpy as np
from hardware import AIRFRAME, FLIX, random_airframe
from policy import LIMIT, Policy, observe
from sim import POLICY_EVERY, Sim

CASES = [("static", 0.), ("circle", .1), ("circle", .2), ("random", .1), ("random", .2), ("random", .3)]

FRAMES = [AIRFRAME, FLIX, *(random_airframe(np.random.default_rng(i)) for i in range(2))]       # 잡음 없는 비교에서는 여러 기체로 확인한다


class Quiet:
    """난수 발생기 흉내: 정규 잡음은 0, 나머지는 원래대로."""
    def __init__(self, rng): self.rng = rng
    def normal(self, loc=0., scale=1., size=None): return np.zeros(3 if size is None else size)
    def uniform(self, lo=0., hi=1.): return .5 if hi == 1. else lo          # 지연은 흔들리지 않고, 사라지는 신호도 없다
    def __getattr__(self, k): return getattr(self.rng, k)


class OnTime(list):
    """2ms를 더해 가며 생긴 반올림 때문에 센서값이 한 단계 늦게 도착하는 일을 없앤다(GPU 쪽은 단계 수로 센다)."""
    def append(self, x): super().append((x[0] - 1e-6, *x[1:]))


def cpu_flight(job):
    """잡음 없는 CPU 비행 한 번. 시작 조건과 단계별 기록을 돌려준다."""
    kind, speed, seed, policy, catch = job
    s = Sim(fast=True, catch=catch, frame=FRAMES[seed % len(FRAMES)]); s.reset(kind, speed, seed)
    s.rng, s.eye_rng = Quiet(s.rng), Quiet(s.eye_rng)
    s.mail, s.frames, s.calls, s.orders = OnTime(), OnTime(), OnTime(), OnTime()
    a = s.path
    start = dict(kind=kind, speed=speed, c=a.c, ph=a.ph, w=getattr(a, "w", np.zeros(3)), bias=s.bias, cam_late=s.cam_late, wifi_late=s.wifi_late, guess=s.guess, start=s.d.qpos[s.q0:s.q0+3].copy(),
                 power=s.power, ground=s.ground, lag=s.lag, tip=s.tip, breeze=s.breeze)
    brain, act, X, PAD, ST, OB = policy and Policy(policy), None, [], [], [], []
    names = ["접근", "정렬", "하강", "착지"]
    while not s.done:
        if s.n % POLICY_EVERY == 0:
            s.sense()
            OB.append(observe(s, brain.joint if brain else False)); extra = None
            if brain:
                out = brain(OB[-1]); act, extra = out[:3], out[3:] if brain.joint else None
            if catch:
                s.ask_arm(extra)
            s.think(act)
        s.tick()
        X.append(s.d.xpos[s.bid].copy()); PAD.append(s.d.site_xpos[s.arm.site].copy()); ST.append(names.index(s.pilot.state))
    r = s.result(); r.pop("log")
    return start, np.array(X), np.array(PAD), np.array(ST), np.array(OB), r


def cpu_result(job):
    import sim
    kind, speed, seed, policy, catch = job
    r = sim.run(motion=kind, speed=speed, seed=seed, fast=True, policy=policy, catch=catch); r.pop("log")
    return r


def torch_policy(path, device):
    import torch
    W1, b1, W2, b2, W3, b3 = (torch.tensor(w, dtype=torch.float32, device=device) for w in Policy(path).w)
    n = len(b3); lim = torch.tensor(LIMIT[:n], dtype=torch.float32, device=device)
    def go(x):
        u = lim * (((x[:, :W1.shape[1]] @ W1.T + b1).tanh() @ W2.T + b2).tanh() @ W3.T + b3).clamp(-1, 1)
        return torch.nn.functional.pad(u, (0, 6 - n))
    return go


def load(g, starts):
    """CPU 비행들의 시작 조건을 GPU 쪽에 그대로 넣는다."""
    import gpu_sim, torch, warp as wp
    g._reset(1)
    s, q, x = g.S.numpy(), g.d.qpos.numpy(), g.d.xpos.numpy()
    for i, a in enumerate(starts):
        s["kind"][i], s["speed"][i] = gpu_sim.KINDS.index(a["kind"]), a["speed"]
        for k in ("c", "ph", "w", "bias", "power", "ground", "lag", "tip", "breeze", "cam_late", "wifi_late", "guess"):
            s[k][i] = a[k]
        q[i, g.cpu.q0:g.cpu.q0+3] = x[i, g.cpu.bid] = a["start"]
    g.S.assign(s); g.d.qpos.assign(q); g.d.xpos.assign(x)


def compare(policy, pool, seeds, catch):
    import gpu_sim
    jobs = [(k, v, s, policy, catch) for k, v in CASES for s in range(seeds)]
    cpu = pool.map(cpu_flight, jobs, chunksize=1)
    g = gpu_sim.GpuSim(len(jobs), noise=0., use_act=bool(policy), catch=catch, frames=[FRAMES[j[2] % len(FRAMES)] for j in jobs])
    load(g, [c[0] for c in cpu])
    brain = policy and torch_policy(policy, g.obs.device)
    n = max(len(c[1]) for c in cpu) + 10; X, PAD, ST, OB = [], [], [], []
    for i in range(n):
        if i % POLICY_EVERY == 0:
            g._sense(); g._observe(); OB.append(g.obs.cpu().numpy())
            if brain:
                g.act.copy_(brain(g.obs))
            g._think()
        g.tick()
        X.append(g.d.xpos.numpy()[:, g.cpu.bid]); PAD.append(g.d.site_xpos.numpy()[:, g.cpu.arm.site]); ST.append(g.S.numpy()["state"])
    X, PAD, ST, OB, end = np.array(X), np.array(PAD), np.array(ST), np.array(OB), g.states()
    print(f"\n[{'학습한 보정값' if policy else '기존 제어기'}] 잡음 없이 같은 조건\n움직임   속도  성공 CPU/GPU  드론 위치 차이(1초 / 착지 직전까지 최대)  패드 차이  관측 차이  착지 시각 차이  판정 일치")
    for j, (kind, v) in enumerate(CASES):
        d1, dm, dp, do, dt, same, a, b = [], [], [], [], [], 0, 0, 0
        for i in range(j * seeds, (j + 1) * seeds):
            _, cx, cp, cs, co, r = cpu[i]
            land = [int(np.argmax(q == 3)) if (q == 3).any() else len(q) for q in (cs, ST[:, i])]
            e = min(*land, len(cx))
            err = np.linalg.norm(X[:e, i] - cx[:e], axis=1)
            d1.append(err[:500].max()); dm.append(err.max()); dp.append(np.abs(PAD[:e, i] - cp[:e]).max())
            k = min(e // POLICY_EVERY, len(co)); do.append(np.abs(OB[:k, i, :co.shape[1]] - co[:k]).max())
            ta, tb = r["t"], end["t_land"][i]
            if ta is not None and tb >= 0: dt.append(abs(ta - tb))
            a += r["ok"]; b += end["ok"][i]; same += bool(r["ok"]) == bool(end["ok"][i])
        print(f"{kind:7s} {v:4.1f}   {a:3d}/{b:3d} (총 {seeds})   {max(d1)*1000:8.3f}mm / {np.median(dm)*1000:8.3f}mm(중앙값) {max(dm)*1000:8.2f}mm(최대)"
              f"  {max(dp)*1000:7.3f}mm  {max(do):.4f}  {np.median(dt) if dt else np.nan:.3f}s  {same}/{seeds}")


def gpu_results(kind, speed, policy, n, seed=1, catch=False, frames=None):
    import gpu_sim
    g = gpu_sim.GpuSim(n, seed=seed, use_act=bool(policy), catch=catch, frames=frames)
    g.reset(kind, speed)
    brain = policy and torch_policy(policy, g.obs.device)
    for i in range(1250):
        if brain:
            g.act.copy_(brain(g.obs))
        g.fly()
        if i % 50 == 49 and g.states()["done"].all():
            break
    return g.states()


def ok_hit(g, w, i):
    return g["hit"][w, i].mean() if w.any() else np.nan


def stats(policy, pool, trials, nworld, catch):
    jobs = [(k, v, s, policy, catch) for k, v in CASES for s in range(trials)]
    cpu = pool.map_async(cpu_result, jobs, chunksize=1)
    gpu = [gpu_results(k, v, policy, nworld, catch=catch) for k, v in CASES]
    cpu = cpu.get()
    print(f"\n[{'학습한 보정값' if policy else '기존 제어기'}] 잡음 켜고 성공률(CPU {trials}번, GPU {nworld}번)")
    print("움직임   속도   성공률 CPU / GPU     차이/표준오차   착지 시각      충돌속도      중심 오차      기울기       추락")
    for j, (k, v) in enumerate(CASES):
        c = cpu[j * trials:(j + 1) * trials]; g = gpu[j]; w = g["ok"] == 1
        ok = [r for r in c if r["ok"]]
        a, b = len(ok) / trials, w.mean()
        p = (len(ok) + w.sum()) / (trials + nworld); se = np.sqrt(max(p * (1 - p), 1e-9) * (1 / trials + 1 / nworld))
        f = lambda key: np.mean([r[key] for r in ok]) if ok else np.nan
        h = lambda key: g[key][w].mean() if w.any() else np.nan
        print(f"{k:7s} {v:4.1f}   {a*100:5.1f}% / {b*100:5.1f}%   {(b-a)/se:+5.1f}      {f('t'):5.2f}/{h('t_land'):5.2f}s  {f('sink'):.2f}/{ok_hit(g, w, 0):.2f}m/s"
              f"  {f('offset')*100:4.1f}/{h('off')*100:4.1f}cm  {f('tilt'):4.1f}/{ok_hit(g, w, 2):4.1f}도  {np.mean([r['crashed'] for r in c])*100:4.1f}/{(g['crashed']==1).mean()*100:4.1f}%")


if __name__ == "__main__":
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("--stats", type=int, metavar="N", help="잡음을 켠 성공률 비교. CPU 시험 횟수")
    a.add_argument("--nworld", type=int, default=2048)
    a.add_argument("--seeds", type=int, default=4, help="잡음 없는 비교에서 조건마다 비행 수")
    a.add_argument("--policy", help="학습한 보정값 파일. 안 주면 기존 제어기")
    a.add_argument("--catch", action="store_true", help="팔이 돕는 조건")
    a.add_argument("--jobs", type=int, default=min(4, os.cpu_count() or 4))
    o = a.parse_args()
    with get_context("spawn").Pool(o.jobs) as pool:
        for p in ((o.policy,) if o.policy else (None,)):
            stats(p, pool, o.stats, o.nworld, o.catch) if o.stats else compare(p, pool, o.seeds, o.catch)
