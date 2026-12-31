"""train.py와 같은 보정값을 GPU에서 배운다. 결과 파일(.npz)은 sim.py --policy에 그대로 쓴다.

  python train_gpu.py --steps 40000000 --out policy.npz                 드론만
  python train_gpu.py --steps 40000000 --joint --out policy_joint.npz    드론과 팔 함께

시뮬레이션의 절반은 hardware.AIRFRAME으로, 나머지는 크기·무게·힘이 다른 기체로 난다.
보상과 정책 구조는 train.py와 같다. 다른 점은 둘이다.
- 시뮬레이션 수천 개가 같은 시계로 움직이므로, 접근 단계와 착지 뒤 기다리는 시간을 건너뛰지 못한다.
  그동안의 값은 정책 학습에서 빼고, 할인도 하지 않아 train.py와 같은 문제가 되게 한다.
- 학습에만 쓰는 가치 함수에는 진짜 패드 위치도 보여 준다. 정책에는 보여 주지 않는다.
"""
import argparse
import time
from collections import deque
import numpy as np
import torch
from torch import nn
import hardware
from hardware import AIRFRAME, random_airframe
hardware.CAM_LATE = hardware.CAM_LATE_TRAIN       # gpu_sim이 이 값을 읽기 전에 바꾼다
from gpu_sim import CRITIC_EXTRA, GAMMA, GpuSim
from policy import LIMIT, OBS, OBS_ARM, Policy

LAM = .95


def main():
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("--steps", type=float, default=20e6, help="정책이 실제로 결정한 횟수 기준(train.py와 같은 기준)")
    a.add_argument("--envs", type=int, default=4096, help="동시에 돌릴 시뮬레이션 수")
    a.add_argument("--horizon", type=int, default=32, help="한 번 고칠 때마다 모을 단계 수")
    a.add_argument("--minibatch", type=int, default=16384)
    a.add_argument("--epochs", type=int, default=5)
    a.add_argument("--seed", type=int, default=0)
    a.add_argument("--lr", type=float, default=5e-4)
    a.add_argument("--std", type=float, default=.3, help="처음에 섞을 탐색 잡음")
    a.add_argument("--entropy", type=float, default=.005, help="크게 하면 탐색 잡음이 천천히 줄어든다")
    a.add_argument("--max-speed", type=float, help="불규칙 패드의 최고 속도 [m/s]. 기본값은 드론만 0.25, 함께 0.3")
    a.add_argument("--joint", action="store_true", help="팔의 움직임도 함께 배운다")
    a.add_argument("--frames", type=int, default=48, help="섞어서 날릴 기체 수")
    a.add_argument("--init", help="이어서 학습할 파일(.npz)")
    a.add_argument("--out", default="policy_gpu.npz")
    o = a.parse_args()
    torch.manual_seed(o.seed)
    rng = np.random.default_rng([o.seed, 9])
    frames = [AIRFRAME if i % 2 == 0 else random_airframe(rng) for i in range(o.frames)]
    sim = GpuSim(o.envs, seed=o.seed, tmax=20., hold=1.5, vmax_random=o.max_speed or (.3 if o.joint else .25), vmax_circle=.25, catch=o.joint, frames=frames)
    dev, N, T, H = sim.obs.device, o.envs, o.horizon, 64
    n_obs, n_act = (OBS + OBS_ARM, 6) if o.joint else (OBS, 3)
    actor = nn.Sequential(nn.Linear(n_obs, H), nn.Tanh(), nn.Linear(H, H), nn.Tanh(), nn.Linear(H, n_act)).to(dev)
    critic = nn.Sequential(nn.Linear(n_obs + CRITIC_EXTRA, 256), nn.Tanh(), nn.Linear(256, 256), nn.Tanh(), nn.Linear(256, 1)).to(dev)
    params = [p for i in (0, 2, 4) for p in (actor[i].weight, actor[i].bias)]
    with torch.no_grad():
        if o.init:
            for p, w in zip(params, Policy(o.init).w):
                p.zero_(); p[tuple(slice(k) for k in w.shape)] = torch.tensor(w, dtype=p.dtype, device=dev)     # 새로 생긴 입력과 출력은 0에서 시작한다
        else:
            actor[4].weight.mul_(.01); actor[4].bias.zero_()
    logstd = nn.Parameter(torch.full((n_act,), float(np.log(o.std)), device=dev))
    every = [*actor.parameters(), *critic.parameters(), logstd]
    opt = torch.optim.Adam(every, lr=o.lr)
    limit = torch.tensor(LIMIT[:n_act], dtype=torch.float32, device=dev)
    logp = lambda x, u: torch.distributions.Normal(actor(x), logstd.exp()).log_prob(u).sum(-1)

    buf = lambda *k, dtype=torch.float32: torch.zeros(T, N, *k, device=dev, dtype=dtype)
    X, E, A, LP, R = buf(n_obs), buf(CRITIC_EXTRA), buf(n_act), buf(), buf()
    ON, DONE = buf(dtype=torch.bool), buf(dtype=torch.bool)
    sim.reset(); last = torch.zeros(N, n_act, device=dev)
    total, it, t0, recent = 0, 0, time.time(), deque(maxlen=20)
    while total < o.steps:
        for g in opt.param_groups:
            g["lr"] = o.lr * max(1 - total / o.steps, .1)
        flown = []
        with torch.no_grad():
            for i in range(T):
                X[i], E[i], ON[i] = sim.obs[:, :n_obs], sim.extra, sim.active.bool()
                mu = actor(X[i])
                A[i] = mu + logstd.exp() * torch.randn_like(mu)
                LP[i] = torch.distributions.Normal(mu, logstd.exp()).log_prob(A[i]).sum(-1)
                u = A[i].clamp(-1, 1) * ON[i, :, None]
                sim.act[:, :n_act] = limit * u
                sim.step()
                R[i] = sim.rew - ON[i] * (.001 + .002 * u.square().sum(-1) + .004 * (u - last).square().sum(-1))      # 크게, 급하게 바꿀수록 감점
                last = u
                DONE[i] = sim.done.bool()
                flown.append((DONE[i], sim.info.clone()))
            V = critic(torch.cat([X, E], -1)).squeeze(-1)
            nxt = critic(torch.cat([sim.obs[:, :n_obs], sim.extra], -1)).squeeze(-1)
            ADV, g = torch.zeros_like(R), torch.zeros(N, device=dev)
            for i in reversed(range(T)):
                go = (~DONE[i]).float()
                gam, lam = torch.where(ON[i], GAMMA, 1.), torch.where(ON[i], LAM, 1.)
                g = R[i] + gam * nxt * go - V[i] + gam * lam * go * g
                ADV[i] = g; nxt = V[i]
            RET = (ADV + V).flatten()
            recent.append(torch.cat([f[d] for d, f in flown]).cpu().numpy())
        x, e, u, old, adv, on = X.flatten(0, 1), E.flatten(0, 1), A.flatten(0, 1), LP.flatten(), ADV.flatten(), ON.flatten()
        n = int(on.sum()); total += n; it += 1
        if n < N:          # 처음에는 모두 접근 중이라 배울 것이 없다
            continue
        mean, sd = adv[on].mean(), adv[on].std() + 1e-8
        for _ in range(o.epochs):
            for idx in torch.randperm(N * T, device=dev).split(o.minibatch):
                m = on[idx].float(); k = m.sum().clamp(min=1)
                ratio = (logp(x[idx], u[idx]) - old[idx]).exp(); z = (adv[idx] - mean) / sd
                loss = -(torch.min(ratio * z, ratio.clamp(.8, 1.2) * z) * m).sum() / k
                loss = loss + .5 * (critic(torch.cat([x[idx], e[idx]], -1)).squeeze(-1) - RET[idx]).square().mean() - o.entropy * logstd.sum()
                opt.zero_grad(); loss.backward()
                nn.utils.clip_grad_norm_(every, .5); opt.step()
            with torch.no_grad():
                if (old - logp(x, u))[on].mean() > .02:
                    break
        np.savez(o.out, **{f"p{i}": p.detach().cpu().numpy().astype(np.float64) for i, p in enumerate(params)})
        if it % 10 == 0 or total >= o.steps:
            q = np.concatenate(recent); sec = time.time() - t0
            def rate(lo, hi):
                w = (q[:, 0] == 3) & (q[:, 1] >= lo) & (q[:, 1] < hi)
                return q[w, 2].mean() if w.any() else np.nan
            print(f"{total/1e6:6.1f}M {sec:5.0f}초 ({total/sec/1e3:.0f}천/초)  성공률 전체 {q[:, 2].mean():.3f}  불규칙 ~0.15 {rate(0, .15):.3f}"
                  f"  0.15~0.23 {rate(.15, .23):.3f}  0.23~ {rate(.23, 9):.3f}  추락 {q[:, 3].mean():.3f}  미착륙 {q[:, 4].mean():.3f}  앉았지만 불합격 {(q[:, 5] - q[:, 2]).mean():.3f}"
                  f"  std {logstd.exp().detach().cpu().numpy().round(2)}", flush=True)


if __name__ == "__main__":
    main()
