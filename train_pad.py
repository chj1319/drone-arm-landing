"""태그 없는 패드를 찾는 신경망(padnet.py)을 학습한다.

  python train_pad.py --data data/pad_h_1.npz data/pad_h_fleet.npz --out pad_h.onnx
"""
import argparse
import os
import time
import numpy as np
import torch
from torch import nn
from torch.nn import functional as T
from hardware import CAM_H, CAM_READ, CAM_W, PAD_HALF
from padnet import STEP


def conv(a, b, stride=1, k=3):
    return nn.Sequential(nn.Conv2d(a, b, k, stride, k // 2, bias=False), nn.BatchNorm2d(b), nn.ReLU(inplace=True))


class Net(nn.Module):
    """흑백 화면(320x240) -> 4화소마다 [패드일 가능성, 패드 위의 x, y(패드 반폭 단위), 그 오차의 로그]."""
    def __init__(self, c=(16, 32, 48, 64, 96)):
        super().__init__()
        self.d1, self.d2 = conv(1, c[0], 2, 5), nn.Sequential(conv(c[0], c[1], 2), conv(c[1], c[1]))
        self.d3 = nn.Sequential(conv(c[1], c[2], 2), conv(c[2], c[2]))
        self.d4 = nn.Sequential(conv(c[2], c[3], 2), conv(c[3], c[3]))
        self.d5 = nn.Sequential(conv(c[3], c[4], 2), conv(c[4], c[4]), conv(c[4], c[4], k=5))
        self.u4, self.u3, self.u2 = conv(c[4] + c[3], c[3]), conv(c[3] + c[2], c[2]), conv(c[2] + c[1], c[2])
        self.out = nn.Conv2d(c[2], 5, 1)

    def forward(self, x):
        b = self.d2(self.d1(x)); c = self.d3(b); d = self.d4(c); e = self.d5(d)
        up = lambda a, size: T.interpolate(a, size=size, mode="nearest")
        h, w = CAM_H // STEP, CAM_W // STEP
        d = self.u4(torch.cat([up(e, (h // 4, w // 4)), d], 1))
        c = self.u3(torch.cat([up(d, (h // 2, w // 2)), c], 1))
        return self.out(self.u2(torch.cat([up(c, (h, w)), b], 1)))


def targets(to_pad, flow, free, grid):
    """화소마다 보고 있는 패드 위의 점(반폭 단위), 패드인지, 학습에 쓸 화소인지. 롤링 셔터로 밀린 것까지 따라간다.

    to_pad: [장, 패드, 3, 3], free: [장, 패드] 빈 패드인지. 물건이 놓인 패드의 화소는 쓰지 않는다.
    """
    q = torch.einsum("nij,hwj->nhwi", flow, grid)
    late = (grid[..., 1] / CAM_H - .5) * CAM_READ
    p = grid[None, ..., :2] + (q[..., :2] / q[..., 2:] - grid[None, ..., :2]) / 1e-3 * late[None, ..., None]
    p = torch.cat([p, torch.ones_like(p[..., :1])], -1)
    q = torch.einsum("nkij,nhwj->nkhwi", to_pad, p)
    xy = q[..., :2] / q[..., 2:] / PAD_HALF
    on = (q[..., 2] > 0) & (xy.abs() < 1).all(-1)                # 지평선 너머(q[2] < 0)는 패드가 아니다
    xy = (xy.nan_to_num(0., 0., 0.) * on[..., None]).sum(1)
    use = ~(on & ~free[:, :, None, None]).any(1)
    return xy.permute(0, 3, 1, 2), on.any(1), use


def spoil(x):
    """조명, 대비, 그늘, 얼룩을 바꿔 시뮬레이션 화면의 밝기에만 맞춰지지 않게 한다. x: 0~1."""
    n, d = len(x), x.device
    r = lambda lo, hi: torch.rand(n, 1, 1, 1, device=d) * (hi - lo) + lo
    x = x.clamp(1e-3, 1) ** torch.exp(r(-.5, .5))
    yy, xx = torch.meshgrid(torch.linspace(-1, 1, x.shape[2], device=d), torch.linspace(-1, 1, x.shape[3], device=d), indexing="ij")
    for p in (.5, .35):                                          # 그늘. 한쪽 전체이거나 띠 모양이고, 경계가 또렷한 것부터 흐린 것까지
        t = r(0, 2 * np.pi)
        side, soft = xx * torch.cos(t) + yy * torch.sin(t) + r(-.9, .9), torch.exp(r(-6, -.7))
        shade = torch.sigmoid(side / soft) * torch.where(r(0, 1) < .5, torch.sigmoid((r(.1, 1.) - side) / soft), 1.)
        x = x * (1 - shade * r(.1, .7) * (r(0, 1) < p))
    x = x * r(.55, 1.15) + r(-.08, .08)
    spots = T.interpolate(torch.randn(n, 1, 8, 10, device=d), size=x.shape[2:], mode="bicubic")
    x = x + spots * r(0, .06)
    hole = T.interpolate((torch.rand(n, 1, 12, 16, device=d) < .03).float(), size=x.shape[2:], mode="nearest") * (r(0, 1) < .3)
    x = x * (1 - hole) + hole * r(0, 1)                          # 무언가에 가려진 곳
    return (x + torch.randn_like(x) * r(0, .04)).clamp(0, 1)


def main():
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("--data", nargs="+", required=True)
    a.add_argument("--out", required=True)
    a.add_argument("--steps", type=int, default=24000)
    a.add_argument("--init", help="이어서 배울 가중치(.pt)")
    a.add_argument("--batch", type=int, default=64)
    a.add_argument("--lr", type=float, default=2e-3)
    o = a.parse_args()
    torch.manual_seed(0); dev = "cuda"
    parts = [np.load(p) for p in o.data]
    img, flow = (torch.from_numpy(np.concatenate([p[k] for p in parts])).to(dev) for k in ("img", "flow"))
    none = np.diag([0., 0., -1.]).astype(np.float32)             # 패드가 하나뿐인 자료의 빈자리. 늘 화면 밖이다
    to_pad = np.concatenate([p["to_pad"] if p["to_pad"].ndim == 4 else np.stack([p["to_pad"], *[np.broadcast_to(none, p["to_pad"].shape)] * 2], 1) for p in parts])
    to_pad = torch.from_numpy(to_pad).to(dev)
    free = torch.from_numpy(np.concatenate([p["free"] if "free" in p else np.ones((len(p["img"]), 3), bool) for p in parts])).to(dev)
    mix = torch.from_numpy(np.random.default_rng(0).permutation(len(img))).to(dev)       # 확인용에도 모든 자료가 섞이게 한다
    c = (torch.arange(CAM_H // STEP, device=dev) + .5) * STEP - .5, (torch.arange(CAM_W // STEP, device=dev) + .5) * STEP - .5
    v, u = torch.meshgrid(*c, indexing="ij"); grid = torch.stack([u, v, torch.ones_like(u)], -1).float()
    net = Net().to(dev, memory_format=torch.channels_last)
    if o.init:
        net.load_state_dict(torch.load(o.init))
    opt = torch.optim.AdamW(net.parameters(), lr=o.lr, weight_decay=1e-3)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, o.lr, total_steps=o.steps, pct_start=.1)
    hold, t0 = len(img) // 50, time.time()                       # 끝의 2%는 확인용

    def loss(i, train):
        i = mix[i]
        x = img[i][:, None].float() / 255
        y = net((spoil(x) if train else x).to(memory_format=torch.channels_last)).float()
        xy, on, use = targets(to_pad[i], flow[i], free[i], grid)
        b = y[:, 3:5].clamp(-7, 2); e = (y[:, 1:3] - xy).abs(); m = (on & use)[:, None].float()
        return T.binary_cross_entropy_with_logits(y[:, 0], on.float(), use.float()), ((e * torch.exp(-b) + b) * m).sum() / m.sum() / 2, (e * m).sum() / m.sum() / 2

    for n in range(o.steps):
        i = torch.randint(hold, len(img), (o.batch,), device=dev)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            hit, place, _ = loss(i, True)
        opt.zero_grad(set_to_none=True); (hit + .3 * place).backward()
        nn.utils.clip_grad_norm_(net.parameters(), 1.); opt.step(); sched.step()
        if n % 2000 == 1999 or n == 0:
            net.eval()
            with torch.no_grad():
                r = [torch.stack(loss(torch.arange(k, min(k + 100, hold), device=dev), False)) for k in range(0, hold, 100)]
            net.train()
            h, p, e = torch.stack(r).mean(0).tolist()
            print(f"{n + 1}/{o.steps}  패드 {h:.4f}  위치 {p:.3f}  오차 {e * PAD_HALF * 1000:.2f}mm  {time.time() - t0:.0f}초", flush=True)
    net = net.eval().cpu().to(memory_format=torch.contiguous_format)
    torch.save(net.state_dict(), os.path.join("data", os.path.basename(o.out).replace(".onnx", ".pt")))     # 이어서 배울 때 쓴다
    export(net, o.out)


def export(net, out):
    """OpenCV가 읽는 ONNX 파일로 저장한다. torch는 마지막에 특수한 연산을 덧붙일 때만 onnx 패키지를 쓰는데, 여기에는 그런 연산이 없어 건너뛴다."""
    from torch.onnx._internal.torchscript_exporter import onnx_proto_utils
    onnx_proto_utils._add_onnxscript_fn = lambda model, custom: model
    torch.onnx.export(net, (torch.zeros(1, 1, CAM_H, CAM_W),), out, input_names=["x"], output_names=["y"], opset_version=17, dynamo=False)


if __name__ == "__main__":
    main()
