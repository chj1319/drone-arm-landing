"""SmolVLA에게 "지시한 색의 패드 위로 가기"를 가르친다. vla_data.py가 만든 사진을 쓴다.

  python train_vla.py --data data/vla_1.npz data/vla_2.npz --steps 20000

그림과 글을 읽는 부분(SmolVLM2)은 그대로 두고 행동을 내는 부분만 배운다. 그래서 그림을 숫자로 바꾼 값을 한 번만 계산해 두고 되풀이해 쓴다.
정답은 fleet.guide가 그 자리에서부터 1.6초 동안 낼 속도다. 화면에 없는 색을 시키면 그 자리에서 SEARCH 높이까지 올라가 넓게 보는 것이 정답이다.
"""
import argparse
import os
import time
import cv2
import numpy as np
import torch
from fleet import COLORS, CRUISE, READY, SPEED
from hardware import CAM_H, CAM_W
from drone import F
from vla import ACT, PHRASES, SCALE, STATE, STEP, STEPS, load, prepare, to_batch, tokens, WEIGHTS

NONE = .12                              # 화면에 없는 색을 시키는 비율
SEARCH = 1.08                           # 시킨 색이 안 보일 때 올라가 있을 높이(패드 기준) [m]
NAMES = list(COLORS)


def plans(p, pad):
    """fleet.guide를 여러 개 한꺼번에 푼 것. p, pad: [B, 3] -> [B, STEPS, 4]"""
    out = []
    for _ in range(STEPS):
        d, h = pad[:, :2] - p[:, :2], p[:, 2] - pad[:, 2]
        far = d.norm(dim=1)
        want = (READY + .6 * (far - .1).clamp(min=0)).clamp(max=CRUISE)
        v = torch.cat([d * (SPEED / far.clamp(min=1e-6)).clamp(max=1.2)[:, None], (1.5 * (want - h)).clamp(-.35, .35)[:, None]], 1)
        ready = ((far < .10) & (h < READY + .08)).float() * 2 - 1
        out.append(torch.cat([v, ready[:, None]], 1))
        p = p + v * STEP
    return torch.stack(out, 1)


def encode(model, files, cache, dev):
    """사진마다 그림 부분의 출력을 계산해 파일에 적어 둔다."""
    parts = [np.load(f) for f in files]
    n = sum(len(z["end"]) for z in parts)
    done = cache + ".done"
    if not os.path.exists(done):
        mm, k, t0 = None, 0, time.time()
        for z in parts:
            jpg, end = z["jpg"], z["end"]
            start = np.r_[0, end[:-1]]
            for b in range(0, len(end), 64):
                imgs = [prepare(cv2.imdecode(jpg[start[i]:end[i]], cv2.IMREAD_COLOR)) for i in range(b, min(b + 64, len(end)))]
                with torch.no_grad(), torch.autocast(dev, torch.bfloat16):
                    e = model.vlm_with_expert.embed_image(to_batch(imgs, dev)).float().half().cpu().numpy()
                if mm is None:
                    mm = np.lib.format.open_memmap(cache, "w+", np.float16, (n, *e.shape[1:]))
                mm[k:k+len(e)] = e; k += len(e)
                if b % 6400 == 0:
                    print(f"그림 읽기 {k}/{n}, {time.time()-t0:.0f}초", flush=True)
        mm.flush(); open(done, "w").close()
    return np.load(cache, mmap_mode="r"), {k: np.concatenate([z[k] for z in parts]) for k in ("p", "v", "pads", "color")}


class Batches:
    def __init__(self, emb, data, dev, rng):
        self.emb, self.dev, self.rng = emb, dev, rng
        self.p, self.v, self.pads = (torch.from_numpy(data[k]).to(dev) for k in ("p", "v", "pads"))
        self.color = data["color"]
        d = np.abs(data["pads"] - data["p"][:, None])
        self.seen = (d[..., 0] * F < .95 * CAM_W / 2 * d[..., 2]) & (d[..., 1] * F < .95 * CAM_H / 2 * d[..., 2])       # 화면에 들어온 패드

    def draw(self, idx, phrase=None):
        rng, n = self.rng, len(idx)
        which, text = np.zeros(n, int), []
        none = rng.uniform(size=n) < NONE
        for k, i in enumerate(idx):
            ok = np.flatnonzero(self.seen[i])
            which[k] = rng.choice(ok)
            c = self.color[i][which[k]]
            if none[k]:                 # 화면 어디에도 없는 색
                c = rng.choice([x for x in range(len(NAMES)) if x not in self.color[i][ok]])
            text.append((PHRASES[rng.integers(len(PHRASES))] if phrase is None else phrase).format(NAMES[c]))
        t = torch.as_tensor(idx, device=self.dev)
        a = plans(self.p[t], self.pads[t, torch.as_tensor(which, device=self.dev)])
        stop = torch.as_tensor(none, device=self.dev)
        up = self.p[t, 2] - .26
        for j in range(STEPS):
            vz = (1.5 * (SEARCH - up)).clamp(-.35, .35)
            a[stop, j] = torch.stack([0 * vz, 0 * vz, vz, 0 * vz - 1], 1)[stop]
            up = up + vz * STEP
        h = (self.p[t, 2] - .26 - .7) / .25
        s = torch.zeros(n, 32, device=self.dev); s[:, :STATE] = torch.stack([h, self.v[t, 0] / .3, self.v[t, 1] / .3, self.v[t, 2] / .2], 1)
        s[:, :STATE] += torch.randn(n, STATE, device=self.dev) * .05
        act = torch.zeros(n, STEPS, 32, device=self.dev); act[..., :ACT] = a / torch.as_tensor(SCALE, dtype=torch.float32, device=self.dev)
        e = torch.from_numpy(self.emb[idx].astype(np.float32)).to(self.dev)
        return e, text, s, act, a


def main():
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("--data", nargs="+", required=True)
    a.add_argument("--cache", default="data/vla_emb.npy")
    a.add_argument("--steps", type=int, default=20000)
    a.add_argument("--batch", type=int, default=64)
    a.add_argument("--lr", type=float, default=1e-4)
    a.add_argument("--init", help="이어서 배울 파일(.safetensors)")
    a.add_argument("--out", default=WEIGHTS)
    o = a.parse_args()
    dev = "cuda"; torch.manual_seed(0); rng = np.random.default_rng(0)
    model, tok = load(o.init, dev)
    emb, data = encode(model, o.data, o.cache, dev)
    vlm = model.vlm_with_expert
    see = vlm.embed_image; vlm.embed_image = lambda x: x if x.ndim == 3 else see(x)          # 미리 계산한 값은 그대로 지나간다
    vlm.get_vlm_model().vision_model.cpu(); torch.cuda.empty_cache()
    n = len(emb); split = n - 3000                         # 뒤쪽 300장면은 시험용
    bt, train = Batches(emb, data, dev, rng), np.arange(split)
    test = np.sort(np.random.default_rng(1).choice(np.arange(split, n), 512, replace=False))
    params = [p for p in model.parameters() if p.requires_grad]
    print(f"사진 {n}장, 배우는 값 {sum(p.numel() for p in params)/1e6:.0f}백만 개", flush=True)
    opt = torch.optim.AdamW(params, lr=o.lr, betas=(.9, .95), weight_decay=1e-6, fused=True)
    warm = 500
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda k: min((k + 1) / warm, .02 + .98 * .5 * (1 + np.cos(np.pi * min(k / o.steps, 1)))))
    ones = lambda m: [torch.ones(m, dtype=torch.bool, device=dev)]

    def score():
        """시험용 사진에서 낸 속도와 정답의 차이, 엉뚱한 쪽으로 간 비율."""
        keep, bt.rng = bt.rng, np.random.default_rng(2)
        model.eval(); P, A = [], []
        for b in np.array_split(test, 8):
            e, text, s, _, want = bt.draw(b)
            with torch.no_grad(), torch.autocast(dev, torch.bfloat16):
                got = model.sample_actions([e], ones(len(b)), *tokens(tok, text, dev), s, noise=torch.zeros(len(b), STEPS, 32, device=dev))
            P.append(got[..., :ACT].float().cpu().numpy() * SCALE); A.append(want.cpu().numpy())
        bt.rng = keep; model.train()
        P, A = np.concatenate(P), np.concatenate(A)
        err = np.linalg.norm(P[:, :8, :2] - A[:, :8, :2], axis=-1).mean()
        fast = np.linalg.norm(A[:, 0, :2], axis=-1) > .2
        cos = (P[:, 0, :2] * A[:, 0, :2]).sum(-1) / np.maximum(np.linalg.norm(P[:, 0, :2], axis=-1) * np.linalg.norm(A[:, 0, :2], axis=-1), 1e-6)
        return f"수평 속도 오차 {err*100:.1f}cm/s  반대로 감 {np.mean(cos[fast] < .5)*100:.1f}%  도착 판단 {np.mean((P[:, 3, 3] > 0) == (A[:, 3, 3] > 0))*100:.1f}%"

    def save():
        from safetensors.torch import save_file
        os.makedirs(os.path.dirname(o.out), exist_ok=True)
        save_file({k: v.detach().to(torch.float16).cpu().contiguous() for k, v in model.named_parameters() if v.requires_grad}, o.out)

    model.train(); t0, run = time.time(), 0.
    for k in range(1, o.steps + 1):
        e, text, s, act, _ = bt.draw(np.sort(rng.choice(train, o.batch, replace=False)))
        with torch.autocast(dev, torch.bfloat16):
            loss = model([e], ones(len(e)), *tokens(tok, text, dev), s, act)[..., :ACT].mean()
        opt.zero_grad(set_to_none=True); loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 10.); opt.step(); sched.step()
        run += loss.item()
        if k % 100 == 0 and (k <= 500 or k % 500 == 0):
            show = score() if k % 1000 == 0 or k == 500 else ""
            print(f"{k}/{o.steps} {time.time()-t0:.0f}초 loss {run/(100 if k <= 500 else 500):.4f} {show}", flush=True); run = 0.
        if k % 2000 == 0 or k == o.steps:
            save()


if __name__ == "__main__":
    main()
