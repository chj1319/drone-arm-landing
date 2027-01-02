"""VLM 배정: 위에서 찍은 사진과 한국어 명령문 -> 드론마다 갈 패드 색. 이 PC에서 도는 모델(Ollama)만 쓴다.

  python vlm.py "1번은 노란 패드, 나머지는 빈 패드로 가" --seed 3     사진 한 장으로 시험
  python vlm.py --bench 40 --model qwen3.5:4b                         정답을 아는 문제로 정확도 재기

사진을 읽는 일과 명령을 푸는 일을 나눠서 두 번 묻는다.
  1. 사진에서 패드를 하나씩 잘라, 색과 위에 놓인 물건을 적는다.
  2. 명령문에서 드론마다 가라는 곳을 뽑는다(색, 위치, 아무 빈 패드, 기다림).
마지막 배정은 코드가 한다. 물건이 있는 패드나 이미 배정된 패드로는 보내지 않는다.
"""
import argparse
import base64
import json
import time
import urllib.request
import cv2
import numpy as np

URL = "http://localhost:11434/api/chat"
MODEL = "qwen3.5:4b"
COLORS = ["yellow", "blue", "green", "pink"]
ITEMS = ["none", "box", "ball", "cup"]
LOOK = """A landing pad seen from above, zoomed in on its middle. The pad is a flat plain-colored sheet printed with small black square markers.
What is standing on the middle of the pad?
- "none": nothing, only the small black printed markers are visible in the middle
- "box": a brown rectangular cardboard box
- "ball": a shiny red ball
- "cup": a purple cylinder-shaped cup
Also give the color of the pad's background."""
LOOK_H = LOOK.replace("small black square markers", "a big black letter H inside a black circle").replace("small black printed markers are", "printed letter H is")      # 태그 없는 패드
PLAN = """Convert an operator's Korean command for landing drones into one target per drone.
Drones: {drones}. There is a row of landing pads: {pads}.

Possible targets:
- "yellow", "blue", "green", "pink": the pad of that color (노란/노랑, 파란/파랑, 초록/녹색, 분홍/핑크)
- "left", "middle", "right": the pad at that place (왼쪽, 가운데, 오른쪽)
- "box", "ball", "cup": the pad with that object on it (상자, 공, 컵)
- "any": any empty pad, chosen later. Use it for drones sent to empty pads (빈 패드, 남은 패드, 아무 데나) without a specific pad.
- "wait": the drone does not fly. Use it for drones told to wait and for drones the command does not mention.

"나머지" means every drone not mentioned by number. "전부", "모두", "다" mean all drones.
Copy what the command says for each drone. Do not judge whether the pad is occupied.

Examples:
"2호기는 파란 데로 보내고 딴 애들은 빈자리 아무 데나" -> drone1: any, drone2: blue, drone3: any
"3번 오른쪽, 2번 노란 데" -> drone1: wait, drone2: yellow, drone3: right
"다 내려와" -> drone1: any, drone2: any, drone3: any
"1번만 초록으로, 딴 애들은 대기" -> drone1: green, drone2: wait, drone3: wait

Command: {text}"""
TARGETS = [*COLORS, "left", "middle", "right", "box", "ball", "cup", "any", "wait"]


def ask(prompt, schema, image=None, model=MODEL):
    msg = dict(role="user", content=prompt)
    if image is not None:
        ok, buf = cv2.imencode(".jpg", cv2.cvtColor(image, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 90])
        msg["images"] = [base64.b64encode(buf).decode()]
    body = dict(model=model, messages=[msg], stream=False, format=schema, think=False, keep_alive="10m", options=dict(temperature=0, num_ctx=4096, num_predict=400))
    r = urllib.request.Request(URL, json.dumps(body).encode(), {"Content-Type": "application/json"})
    with urllib.request.urlopen(r, timeout=120) as f:
        return json.loads(json.load(f)["message"]["content"])


def crops(photo, n, size=448, find=None):
    """사진에서 패드를 하나씩 반듯하게 잘라 낸다. 어느 패드가 어디 있는지는 패드의 마커 번호로 안다. 태그 없는 패드면 find(Fleet.find_pads)가 알려 준다."""
    if find is not None:
        k, h = size / 2.3, size / 2
        flat = np.float32([[-1, -1], [1, -1], [1, 1], [-1, 1]]) * k + h
        return [None if q is None else cv2.warpPerspective(photo, cv2.getPerspectiveTransform(np.float32(q), flat), (size, size), flags=cv2.INTER_CUBIC) for q in find(photo)]
    from fleet import PER_PAD
    from scene import DICT, MARKERS, PAD_HALF, marker_corners
    corners, ids, _ = cv2.aruco.ArucoDetector(DICT, cv2.aruco.DetectorParameters()).detectMarkers(cv2.resize(cv2.cvtColor(photo, cv2.COLOR_RGB2GRAY), None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC))
    out = []
    for j in range(n):
        got = [(marker_corners(int(i) - j * PER_PAD)[:, :2], c.reshape(4, 2) / 2 - .25) for c, i in zip(corners, () if ids is None else ids.ravel()) if int(i) - j * PER_PAD in MARKERS]
        if not got:
            out.append(None); continue
        k = size / (2.3 * PAD_HALF)
        flat = np.vstack([g[0] for g in got]) * [k, -k] + size / 2
        H, _ = cv2.findHomography(np.vstack([g[1] for g in got]).astype(np.float32), flat.astype(np.float32), cv2.RANSAC, 4.)
        out.append(None if H is None else cv2.warpPerspective(photo, H, (size, size), flags=cv2.INTER_CUBIC))
    return out


def read_pads(photos, n, model=MODEL, find=None):
    """드론마다 찍은 사진들 -> 왼쪽부터 [{"color", "object"}]. 앞 사진에서 못 찾은 패드는 다음 사진에서 찾고, 끝까지 못 찾으면 None."""
    views = [None] * n
    for photo in photos:
        if None not in [v if v is None else 1 for v in views]:
            break
        views = [v if v is not None else c for v, c in zip(views, crops(photo, n, find=find))]
    pad = dict(type="object", properties=dict(object=dict(type="string", enum=ITEMS), color=dict(type="string", enum=COLORS)), required=["object", "color"])
    return [c if c is None else {k: v for k, v in sorted(ask(LOOK if find is None else LOOK_H, pad, c, model).items())} for c in views]


def settle(want, pads):
    """드론마다 원하는 곳 -> 실제 배정. 물건이 있거나 없는 패드, 먼저 배정된 패드로는 보내지 않는다(그 드론은 기다린다)."""
    n, colors = len(pads), [p["color"] for p in pads]
    place = {"left": 0, "right": n - 1, **({"middle": n // 2} if n % 2 else {})}
    plan, used = {i: "wait" for i in want}, set()
    for i, w in want.items():
        k = place.get(w, colors.index(w) if w in colors else next((k for k, p in enumerate(pads) if p["object"] == w), None))
        if k is not None and pads[k]["object"] == "none" and k not in used:
            plan[i] = colors[k]; used.add(k)
    left = [k for k in range(n) if pads[k]["object"] == "none" and k not in used]
    for i, w in want.items():
        if w == "any" and left:
            plan[i] = colors[left.pop(0)]
    return plan


def assign(text, pads, drones=(1, 2, 3), model=MODEL):
    """명령문과 패드 목록 -> {드론 번호: 색 또는 "wait"}. 패드를 다 읽지 못했거나 같은 색이 둘이면 None(출발하지 않는다)."""
    if not all(pads) or len({p["color"] for p in pads}) < len(pads):
        return None
    names = [f"drone{i}" for i in drones]
    schema = dict(type="object", properties={k: dict(type="string", enum=TARGETS) for k in names}, required=names)
    out = ask(PLAN.format(pads=", ".join(p["color"] for p in pads), drones=", ".join(names), text=text), schema, model=model)
    return settle({i: out[k] for i, k in zip(drones, names)}, pads)


def command(rng, colors, items, n=3):
    """(명령문, 정답) 하나를 만든다. 정답은 배정 {번호: 색 또는 "wait"}인지 판정하는 함수."""
    ko = dict(yellow=["노란", "노란색"], blue=["파란", "파란색"], green=["초록", "초록색"], pink=["분홍", "분홍색", "핑크"])
    say = lambda c: str(rng.choice(ko[c]))
    free = [c for c, i in zip(colors, items) if i is None]
    order = [int(i) + 1 for i in rng.permutation(n)]
    kind = rng.choice(["each", "one_rest", "place", "avoid", "one", "blocked"])
    spots = ["왼쪽", "가운데", "오른쪽"]
    if kind == "each" and len(free) == n:
        goal = dict(zip(order, rng.permutation(colors).tolist()))
        return ", ".join(f"{i}번은 {say(c)} 패드" for i, c in goal.items()) + "에 착륙해", lambda p: p == goal
    if kind == "one_rest" and len(free) >= 2:
        i, c = order[0], str(rng.choice(free))
        rest = set(free) - {c}
        return f"{i}번은 {say(c)} 패드로 가고 나머지는 남은 빈 패드에 내려", lambda p: p[i] == c and {v for k, v in p.items() if k != i} - {"wait"} == rest
    if kind == "place":
        ks = [k for k in range(n) if items[k] is None]
        if len(ks) >= 2:
            a, b = rng.permutation(ks)[:2]
            i, j = order[:2]
            return f"{i}번 드론은 {spots[a]} 패드, {j}번 드론은 {spots[b]} 패드에 내려줘", lambda p: p == {i: colors[a], j: colors[b], order[2]: "wait"}
    if kind == "avoid" and len(free) < n:
        return "물건이 놓인 패드는 피해서 전부 착륙시켜", lambda p: {v for v in p.values()} - {"wait"} == set(free) and len([v for v in p.values() if v != "wait"]) == len(free)
    if kind == "blocked" and len(free) < n:
        c = next(c for c, i in zip(colors, items) if i)
        return f"{order[0]}번을 {say(c)} 패드에 내려", lambda p: set(p.values()) == {"wait"}
    i, c = order[0], str(rng.choice(free))
    return f"{i}번만 {say(c)} 패드에 착륙하고 나머지는 기다려", lambda p: p == {i: c, **{k: "wait" for k in order[1:]}}


def same(pads, truth):
    """색과, 비었는지 찼는지가 모두 맞는지. 물건의 이름이 틀린 것은 배정에 영향이 없어 따지지 않는다."""
    return all(p and p["color"] == q["color"] and (p["object"] == "none") == (q["object"] == "none") for p, q in zip(pads, truth))


def problem(seed, n=3):
    """시험 문제 하나: 패드 색, 물건, 명령문, 판정 함수."""
    rng = np.random.default_rng([seed, 40])
    colors = [str(c) for c in rng.permutation(COLORS)[:n]]
    items = [str(rng.choice(ITEMS[1:])) if rng.uniform() < .25 else None for _ in range(n)]
    if all(items):
        items[int(rng.integers(n))] = None
    return colors, items, *command(rng, colors, items, n)


# 만들어 낸 문장이 아니라 사람이 말하듯 쓴 명령들. 패드는 왼쪽부터 blue(빈), pink(상자), yellow(빈)
FREE = [("1호기 노란 데로 가", {1: "yellow", 2: "wait", 3: "wait"}), ("3번아 파란색에 앉아", {1: "wait", 2: "wait", 3: "blue"}),
        ("2번은 맨 왼쪽, 3번은 맨 오른쪽", {1: "wait", 2: "blue", 3: "yellow"}), ("1번이랑 2번 바꿔서 1번이 오른쪽 2번이 왼쪽으로", {1: "yellow", 2: "blue", 3: "wait"}),
        ("아무도 움직이지 마", {1: "wait", 2: "wait", 3: "wait"}), ("2번 상자 있는 데로 가", {1: "wait", 2: "wait", 3: "wait"}),
        ("1번 대기, 2번 파랑, 3번 노랑", {1: "wait", 2: "blue", 3: "yellow"}), ("노란 패드에 3번 보내고 파란 패드에는 1번 보내", {1: "blue", 2: "wait", 3: "yellow"}),
        ("가운데로 1번 보내줘", {1: "wait", 2: "wait", 3: "wait"}), ("3번 말고 1번이 파란 패드로 가", {1: "blue", 2: "wait", 3: "wait"}),
        ("2번만 빼고 다 착륙해", None), ("land drone 2 on the yellow pad", {1: "wait", 2: "yellow", 3: "wait"})]


def free_test(model):
    pads = [dict(color=c, object=o) for c, o in (("blue", "none"), ("pink", "box"), ("yellow", "none"))]
    ok = 0
    for text, want in FREE:
        plan = assign(text, pads, model=model)
        good = plan == want if want else plan[2] == "wait" and {plan[1], plan[3]} == {"blue", "yellow"}
        ok += good
        if not good:
            print("틀림:", text, plan)
    print(f"{model}: 사람이 말하듯 쓴 명령 {ok}/{len(FREE)}")


def main():
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("text", nargs="?")
    a.add_argument("--seed", type=int, default=0)
    a.add_argument("--bench", type=int, default=0)
    a.add_argument("--free", action="store_true", help="사람이 말하듯 쓴 명령 12개로 시험")
    a.add_argument("--model", default=MODEL)
    o = a.parse_args()
    if o.free:
        free_test(o.model); return
    from fleet import Fleet
    fl = Fleet()
    if o.text:
        fl.reset(o.seed)
        pads = read_pads(fl.surveys(), fl.count, o.model, fl.find)
        print("패드:", pads, "\n배정:", assign(o.text, pads, model=o.model)); return
    seen = solved = both = 0; t_see, t_plan = [], []
    for s in range(o.seed, o.seed + o.bench):
        colors, items, text, good = problem(s)
        fl.reset(s, colors=colors, items=items)
        t0 = time.time(); pads = read_pads(fl.surveys(), fl.count, o.model, fl.find); t1 = time.time()
        truth = [dict(color=c, object=i or "none") for c, i in zip(colors, items)]
        plan = assign(text, pads, model=o.model); t2 = time.time()
        known = plan if same(pads, truth) else assign(text, truth, model=o.model)        # 사진을 맞게 읽었다면 명령을 풀 수 있었는지
        solved += known is not None and good(known)
        a_, b_ = same(pads, truth), plan is not None and good(plan)
        seen += a_; both += b_; t_see.append(t1 - t0); t_plan.append(t2 - t1)
        if not (a_ and b_):
            print(s, "사진" if not a_ else "", "배정" if not b_ else "", text, [(c, i) for c, i in zip(colors, items)], [] if a_ else [p and tuple(p.values()) for p in pads], plan, flush=True)
    print(f"{o.model}: 사진 읽기 {seen}/{o.bench}, 명령 풀기 {solved}/{o.bench}, 최종 배정 {both}/{o.bench}, 시간 {np.median(t_see):.1f}초 + {np.median(t_plan):.1f}초")


if __name__ == "__main__":
    main()
