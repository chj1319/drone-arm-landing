"""VLA: 드론 카메라 화면 한 장과 영어 지시문 -> 앞으로 1.6초 동안 갈 속도. SmolVLA(4.5억 개 매개변수)를 이 작업에 맞게 더 가르친 것이다.

화면이 찍힌 때부터의 속도 계획을 내므로, 화면과 계산이 늦게 도착한 만큼은 건너뛰고 그 뒤부터 따라간다.
실행하려면 models/vla/policy.safetensors가 필요하다(train_vla.py로 만든다).
"""
import json
import os
import time
import cv2
import numpy as np
import torch
from lerobot.configs.types import FeatureType, PolicyFeature
from lerobot.policies.smolvla.configuration_smolvla import SmolVLAConfig
from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy
from lerobot.utils.constants import ACTION, OBS_STATE
from transformers import AutoTokenizer
from hardware import HOME
from scene import HERE

BASE = "lerobot/smolvla_base"
BACKBONE = "HuggingFaceTB/SmolVLM2-500M-Video-Instruct"
WEIGHTS = os.path.join(HERE, "models", "vla", "policy.safetensors")
STEPS, STEP = 16, .1                    # 한 번에 내는 계획: 0.1초 간격 16개
STATE, ACT = 4, 4                       # [패드보다 높은 정도, 속도 3], [속도 3, 도착 여부]
SCALE = np.array([.3, .3, .2, 1.])      # 행동을 1쯤의 크기로 맞추는 값(도착 여부는 -1 또는 1)
PHRASES = ["land on the {} pad", "fly to the {} landing pad", "go to the {} pad and land", "{} pad"]


def state(p, v):
    return np.array([(p[2] - HOME[2] - .7) / .25, v[0] / .3, v[1] / .3, v[2] / .2], np.float32)


def prepare(img):
    """320x240 RGB -> 모델 입력(512x512, 위쪽을 검게 채움, -1~1). lerobot의 resize_with_pad와 같은 모양이다."""
    x = cv2.resize(img, (512, 384), interpolation=cv2.INTER_LINEAR)
    out = np.zeros((512, 512, 3), np.uint8); out[128:] = x
    return out


def to_batch(imgs, dev):
    x = torch.from_numpy(np.stack(imgs)).to(dev).permute(0, 3, 1, 2).float()
    return x / 127.5 - 1


def load(weights=None, dev="cuda"):
    """SmolVLA를 카메라 1대, 상태 4개, 행동 4개로 맞춰 불러온다. weights가 없으면 공개된 기본 모델이다."""
    cfg = SmolVLAConfig.from_pretrained(BASE)
    cfg.input_features = {"observation.images.camera1": PolicyFeature(FeatureType.VISUAL, (3, 512, 512)), OBS_STATE: PolicyFeature(FeatureType.STATE, (STATE,))}
    cfg.output_features = {ACTION: PolicyFeature(FeatureType.ACTION, (ACT,))}
    cfg.chunk_size = cfg.n_action_steps = STEPS
    cfg.device, cfg.num_steps, cfg.train_expert_only, cfg.freeze_vision_encoder = dev, 5, True, True
    policy = SmolVLAPolicy.from_pretrained(BASE, config=cfg, strict=False).to(dev)
    if weights:
        from safetensors.torch import load_file
        got = policy.model.load_state_dict(load_file(weights), strict=False)
        assert not got.unexpected_keys, got.unexpected_keys
    return policy.model, AutoTokenizer.from_pretrained(BACKBONE)


def tokens(tok, texts, dev):
    x = tok([t + "\n" for t in texts], padding="longest", return_tensors="pt", padding_side="right")
    return x["input_ids"].to(dev), x["attention_mask"].bool().to(dev)


class VLA:
    """fleet.Fleet.run에 넘기는 길잡이. goal[i]는 드론 i가 갈 패드의 색(없으면 그 자리에서 기다린다)."""
    EVERY = .4                          # 다시 계산하는 간격 [s]

    def __init__(self, weights=WEIGHTS, dev="cuda"):
        self.model, self.tok = load(weights, dev)
        self.model.eval(); self.dev = dev
        self.start({})
        self.took = []
        self.infer([np.zeros((240, 320, 3), np.uint8)] * 3, ["land on the blue pad"] * 3, np.zeros((3, 4), np.float32))
        self.took.clear()

    def start(self, goal, delay=.15):
        """delay: 화면이 PC에 도착한 뒤 계산이 끝나기까지 [s]. 이 노트북에서 잰 값보다 넉넉하게 잡는다."""
        self.goal, self.delay, self.plans, self.next, self.coming = goal, delay, {}, 0., []

    @torch.no_grad()
    def infer(self, imgs, texts, states):
        t0 = time.time()
        ids, mask = tokens(self.tok, texts, self.dev)
        n = len(imgs)
        noise = torch.zeros(n, STEPS, 32, device=self.dev)          # 잡음을 0으로 두면 늘 같은 답이 나온다
        s = torch.zeros(n, 32, device=self.dev); s[:, :STATE] = torch.from_numpy(states).to(self.dev)
        with torch.autocast(self.dev, torch.bfloat16):
            a = self.model.sample_actions([to_batch([prepare(i) for i in imgs], self.dev)], [torch.ones(n, dtype=torch.bool, device=self.dev)], ids, mask, s, noise=noise)
        a = a[..., :ACT].float().cpu().numpy() * SCALE
        self.took.append(time.time() - t0)
        return a

    def __call__(self, fleet):
        t = fleet.d.time
        while self.coming and self.coming[0][0] <= t:
            _, i, shot_t, plan = self.coming.pop(0)
            self.plans[i] = (shot_t, plan)
        if t >= self.next:
            go = [c for c in fleet.crafts if c.mode != "착륙" and self.goal.get(c.i) and c.me.ready and not c.crashed]
            jobs = []
            for c in go:                # PC에 도착해 있는 가장 새 화면
                old = [s for s in c.shots if s[0] + c.cam_late + .03 <= t]
                if old:
                    jobs.append((c, old[-1]))
            if jobs:
                out = self.infer([s[1] for _, s in jobs], [PHRASES[0].format(self.goal[c.i]) for c, _ in jobs], np.stack([state(c.p, c.v) for c, _ in jobs]))
                self.coming += [(t + self.delay, c.i, s[0], a) for (c, s), a in zip(jobs, out)]
                self.next = t + self.EVERY
        wishes = {}
        for i, (t0, plan) in self.plans.items():
            x = (t - t0) / STEP
            k = min(int(x), STEPS - 1)
            v = plan[k] if x < STEPS else np.zeros(ACT)             # 계획이 끝났는데 새것이 없으면 멈춘다
            wishes[i] = (v[:3], v[3] > 0)
        return {c.i: wishes[c.i] for c in fleet.crafts if c.mode != "착륙" and c.i in wishes}
