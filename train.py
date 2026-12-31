"""착륙 보정값을 강화학습(PPO)으로 배운다. pip install torch 가 추가로 필요하다.

  python train.py --steps 6000000 --out policy.npz                                     드론만
  python train.py --steps 3000000 --joint --init policy.npz --out policy_joint.npz     드론과 팔 함께

기존 제어기는 그대로 두고 그 위에 더할 작은 값만 배운다(residual RL). 처음 보정값은 0이라 기존 제어기와 똑같이 난다.
"""
import argparse
import os
import time
from collections import deque
from multiprocessing import get_context

os.environ.setdefault("OMP_NUM_THREADS", "1")      # 프로세스마다 스레드를 여러 개 쓰면 오히려 느리다
import numpy as np
from hardware import L, MAX_SIDE, MAX_SINK, MAX_SLIP, MAX_TILT
from policy import LIMIT, OBS, OBS_ARM, Policy, observe
from sim import POLICY_EVERY, Sim

GAMMA, LAM = .995, .95
PRIV = 21          # 채점용 신경망(critic)만 보는 진짜 상태의 수. 비행할 때는 쓰지 않는다
ZERO = np.zeros(3)


class Env:
    """50Hz로 보정값을 받는 학습 환경. 접근 단계와 착지 뒤 기다리는 시간은 건너뛴다."""
    def __init__(self, seed, joint=False):
        self.joint = joint
        self.s, self.rng = Sim(tmax=20., hold=1.5, fast=True, catch=joint), np.random.default_rng(seed)

    def reset(self):
        kind = self.rng.choice(["random", "circle", "static"], p=[.8, .13, .07])
        self.speed = {"random": self.rng.uniform(.08, .3 if self.joint else .25), "circle": self.rng.uniform(.08, .25), "static": 0.}[kind]
        self.kind = kind
        self.s.reset(kind, self.speed, int(self.rng.integers(10**6, 2**31)))    # 평가용 seed(0~9999)와 겹치지 않게
        self.s.sense()
        self._skip()
        self.phi = self._potential()
        return self.view()

    def _skip(self):
        while not self.s.done and self.s.pilot.state in ("접근", "착지"):
            self._fly(ZERO)

    def _fly(self, act, extra=None):
        """20ms 난다."""
        s = self.s
        if s.catch_on:
            s.ask_arm(extra)
        s.think(act)
        for _ in range(POLICY_EVERY):
            if not s.done:
                s.tick()
        s.sense()

    def view(self):
        """[드론이 아는 관측, 채점용 진짜 상태]. 앞으로의 패드 궤적까지 알면 채점이 정확해져 학습이 빨라진다."""
        s = self.s; d, t = s.d, s.d.time
        e = d.site_xpos[s.arm.site] - d.xpos[s.bid]
        now = d.qvel[s.v0:s.v0+3]
        ahead = np.concatenate([s.path(t + k)[1] for k in (0., .15, .3, .5, .8)])
        return np.r_[observe(s, self.joint), np.clip(np.r_[e / (.3 * L), (ahead[:3] - now) / .2, (s.gust + s.breeze) / .01, ahead[3:] / .3], -5, 5)]

    def _potential(self):
        """패드에 가까울수록 큰 값. 이 값의 변화를 보상에 더해 어느 쪽이 나은지 알려 준다."""
        e = self.s.d.xpos[self.s.bid] - self.s.d.site_xpos[self.s.arm.site]
        return -min(np.linalg.norm(e[:2]) / L, 1.) - .5 * np.clip((e[2] - self.s.f.leg) / L, 0, 1.3)

    def step(self, a):
        s, a = self.s, np.clip(a, -1, 1)
        u = LIMIT[:len(a)] * a
        self._fly(u[:3], u[3:] if self.joint else None)
        self._skip()
        r = -.001 - .002 * float(a @ a)
        if not s.done:
            phi = self._potential(); r -= .2 * (1 - min(s.up[2], 1.))      # 많이 기울수록 감점
            r += GAMMA * phi - self.phi; self.phi = phi
            return self.view(), r, False, None
        r -= self.phi
        q = s.result()
        if q["ok"]:
            r += 2.5 - 3. * q["offset"] / L - .5 * q["sink"] / MAX_SINK - .45 * q["side"] / MAX_SIDE - .2 * q["tilt"] / MAX_TILT - .2 * q["slip"] / MAX_SLIP
        elif q["stay"]:                       # 내려앉았지만 기준을 넘었다. 넘은 만큼 감점
            r -= .7 * sum(min(max(q[k] / m - 1, 0), 1) for k, m in (("sink", MAX_SINK), ("side", MAX_SIDE), ("tilt", MAX_TILT), ("slip", MAX_SLIP)))
        else:
            r -= 2. if q["crashed"] or q["t"] is not None else .5
        return None, r, True, dict(kind=self.kind, speed=self.speed, ok=q["ok"], impact=q["sink"], crashed=q["crashed"], none=q["t"] is None)


def worker(pipe, seed, joint):
    n_obs, n_act = (OBS + OBS_ARM, 6) if joint else (OBS, 3)
    env, rng = Env(seed, joint), np.random.default_rng([seed, 7])
    x = env.reset()
    while True:
        msg = pipe.recv()
        if msg is None:
            return
        w, std, n = msg
        pi = Policy(w); X, A, R, D, info = [], [], [], [], []
        for _ in range(n):
            a = pi.mean(x[:n_obs]) + std * rng.normal(size=n_act)
            y, r, done, i = env.step(a)
            X.append(x); A.append(a); R.append(r); D.append(done)
            if done:
                info.append(i); y = env.reset()
            x = y
        pipe.send((np.array(X, np.float32), np.array(A, np.float32), np.array(R, np.float32), np.array(D), x.astype(np.float32), info))


def main():
    import torch
    from torch import nn
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("--steps", type=int, default=6_000_000)
    a.add_argument("--jobs", type=int, default=max((os.cpu_count() or 4) // 4, 1))
    a.add_argument("--batch", type=int, default=8192)
    a.add_argument("--seed", type=int, default=0)
    a.add_argument("--lr", type=float, default=3e-4)
    a.add_argument("--std", type=float, default=.3, help="처음에 섞을 탐색 잡음")
    a.add_argument("--init", help="이어서 학습할 파일(.npz)")
    a.add_argument("--joint", action="store_true", help="팔의 움직임도 함께 배운다. --init에 드론만 배운 파일을 줘도 된다")
    a.add_argument("--out", default="policy.npz")
    o = a.parse_args()
    torch.manual_seed(o.seed)
    H, (n_obs, n_act) = 64, ((OBS + OBS_ARM, 6) if o.joint else (OBS, 3))
    actor = nn.Sequential(nn.Linear(n_obs, H), nn.Tanh(), nn.Linear(H, H), nn.Tanh(), nn.Linear(H, n_act))
    critic = nn.Sequential(nn.Linear(n_obs + PRIV, 128), nn.Tanh(), nn.Linear(128, 128), nn.Tanh(), nn.Linear(128, 1))
    params = [p for i in (0, 2, 4) for p in (actor[i].weight, actor[i].bias)]
    with torch.no_grad():
        if o.init:
            for p, w in zip(params, Policy(o.init).w):       # 새로 생긴 입력과 출력은 0에서 시작한다
                p.zero_(); p[tuple(slice(k) for k in w.shape)] = torch.tensor(w, dtype=p.dtype)
        else:
            actor[4].weight.mul_(.01); actor[4].bias.zero_()
    logstd = nn.Parameter(torch.full((n_act,), float(np.log(o.std))))
    opt = torch.optim.Adam([*actor.parameters(), *critic.parameters(), logstd], lr=o.lr)
    weights = lambda: [p.detach().numpy().astype(np.float64) for p in params]

    ctx = get_context("spawn"); pipes = []
    for j in range(o.jobs):
        mine, theirs = ctx.Pipe()
        ctx.Process(target=worker, args=(theirs, o.seed * 1000 + j, o.joint), daemon=True).start(); pipes.append(mine)
    n, total, t0, recent = o.batch // o.jobs, 0, time.time(), deque(maxlen=600)
    while total < o.steps:
        for g in opt.param_groups:
            g["lr"] = o.lr * max(1 - total / o.steps, .1)
        std = logstd.exp().detach().numpy().astype(np.float64)
        for p in pipes:
            p.send((weights(), std, n))
        X, A, ADV, RET = [], [], [], []
        for x, u, r, d, last, info in [p.recv() for p in pipes]:
            recent.extend(info)
            with torch.no_grad():
                v = critic(torch.from_numpy(np.vstack([x, last[None]]))).squeeze(-1).numpy()
            adv, g = np.zeros(n, np.float32), 0.
            for i in reversed(range(n)):
                go = 1. - d[i]
                g = r[i] + GAMMA * v[i+1] * go - v[i] + GAMMA * LAM * go * g
                adv[i] = g
            X.append(x); A.append(u); ADV.append(adv); RET.append(adv + v[:-1])
        X, A, ADV, RET = (torch.from_numpy(np.concatenate(q)) for q in (X, A, ADV, RET))
        ADV = (ADV - ADV.mean()) / (ADV.std() + 1e-8)
        logp = lambda x, u: torch.distributions.Normal(actor(x[:, :n_obs]), logstd.exp()).log_prob(u).sum(-1)
        with torch.no_grad():
            old = logp(X, A)
        for _ in range(8):
            for idx in torch.randperm(len(X)).split(1024):
                lp = logp(X[idx], A[idx]); ratio = (lp - old[idx]).exp()
                loss = -torch.min(ratio * ADV[idx], ratio.clamp(.8, 1.2) * ADV[idx]).mean()
                loss = loss + .5 * (critic(X[idx]).squeeze(-1) - RET[idx]).pow(2).mean() - .001 * logstd.sum()
                opt.zero_grad(); loss.backward()
                nn.utils.clip_grad_norm_([*actor.parameters(), *critic.parameters(), logstd], .5); opt.step()
            with torch.no_grad():
                if (old - logp(X, A)).mean() > .02:
                    break
        total += len(X)
        np.savez(o.out, **{f"p{i}": w for i, w in enumerate(weights())})
        if (total // len(X)) % 5 == 0:
            rate = lambda lo, hi: np.mean([i["ok"] for i in recent if i["kind"] == "random" and lo <= i["speed"] < hi] or [np.nan])
            print(f"{total/1e6:5.2f}M {time.time()-t0:5.0f}초  성공률 전체 {np.mean([i['ok'] for i in recent]):.2f}"
                  f"  불규칙 ~0.15 {rate(0, .15):.2f}  0.15~0.23 {rate(.15, .23):.2f}  0.23~ {rate(.23, 9):.2f}"
                  f"  추락 {np.mean([i['crashed'] for i in recent]):.2f}  미착륙 {np.mean([i['none'] for i in recent]):.2f}  닿는 속도 {np.mean([i['impact'] for i in recent if i['ok']]):.2f}  std {np.exp(logstd.detach().numpy()).round(2)}", flush=True)
    for p in pipes:
        p.send(None)


if __name__ == "__main__":
    main()
