"""착륙 패드의 3D 프린트 파일과 종이에 뽑을 마커를 만든다. 치수는 hardware.py를 따른다.

  pip install trimesh manifold3d shapely
  python pad_parts.py            models/pad/ 에 저장

패드 판은 같은 조각 네 장이고, 받침은 SO-101의 집게 자리(다섯째 모터 혼)에 나사 네 개로 단다.
"""
import os
import cv2
import numpy as np
import trimesh
from shapely import Polygon
from PIL import Image
from trimesh.creation import box, cylinder
from hardware import AIRFRAME, PAD_HALF, PAD_MASS
from scene import DICT, DRONE_TAG, HERE, pad_image

OUT = os.path.join(HERE, "models", "pad")
SIDE = PAD_HALF * 1000                  # 조각 한 변 [mm]
SKIN, TALL = .28, 5.                    # 윗면 두께(0.28mm 한 층), 살을 포함한 높이
RIB, EDGE = .8, .8                      # 안쪽 살, 테두리의 두께
BOSS = 42.                              # 패드 중심에서 나사 자리까지 앞뒤, 좌우 거리
TOP, REACH = 47., 30.                   # 손목 축에서 패드 윗면까지의 높이, 모터 혼에서 패드 중심까지의 거리(scene.py와 같다)
PLA = 1.24e-3                           # [g/mm^3]
union, minus = trimesh.boolean.union, trimesh.boolean.difference


def block(lo, hi):
    lo, hi = np.array(lo, float), np.array(hi, float)
    return box(hi - lo, trimesh.transformations.translation_matrix((lo + hi) / 2))


def rod(r, a, b):
    return cylinder(r, segment=[a, b], sections=48)


def tile():
    """패드 4분의 1. 원점이 패드 중심이고, 윗면을 바닥에 대고 뽑는다."""
    n = SIDE
    parts = [block((0, 0, 0), (n, n, SKIN))]
    for a, b in (((0, 0), (n, EDGE)), ((0, n - EDGE), (n, n)), ((0, 0), (EDGE, n)), ((n - EDGE, 0), (n, n))):
        parts.append(block((*a, 0), (*b, TALL)))
    area = block((.5, .5, 0), (n - .5, n - .5, TALL))
    for s in (-1, 1):                   # 대각선 살
        for c in (-n / 2, 0, n / 2):
            r = box((2.2 * n, RIB, TALL))
            r.apply_transform(trimesh.transformations.rotation_matrix(s * np.pi / 4, [0, 0, 1]))
            r.apply_translation((n / 2, n / 2 + c, TALL / 2))
            parts.append(trimesh.boolean.intersection([r, area]))
    parts.append(rod(4., (BOSS, BOSS, 0), (BOSS, BOSS, TALL)))
    return minus([union(parts), rod(1.3, (BOSS, BOSS, SKIN + .4), (BOSS, BOSS, TALL + 1))])      # M3x6 나사가 살을 파고 들어간다


def bracket():
    """모터 혼과 패드 판을 잇는 받침. 십자 팔을 바닥에 대고 뒤집어 뽑는다. x 앞, y 옆, z 아래(패드에서 멀어지는 쪽)."""
    t = 2.4                             # 십자 팔 두께
    axis = TOP - TALL                   # 십자 윗면에서 손목 축까지
    parts = [rod(5.5, (sx * BOSS, sy * BOSS, 0), (sx * BOSS, sy * BOSS, t)) for sx in (-1, 1) for sy in (-1, 1)]
    for s in (-1, 1):
        arm = box((2 * BOSS * np.sqrt(2), 9, t))
        arm.apply_transform(trimesh.transformations.rotation_matrix(s * np.pi / 4, [0, 0, 1])); arm.apply_translation((0, 0, t / 2))
        parts.append(arm)
    back = -REACH - 1.                  # 혼에 닿는 면. 모델에서 혼의 면은 손목 원점보다 1mm 앞에 있다
    parts += [block((back, -11, 0), (0, 11, t)), block((back, -11, 0), (back + 4.5, 11, axis)),
              rod(12., (back, 0, axis), (back + 4.5, 0, axis))]
    for y in (-11, 8.6):                # 옆 보강판
        w = trimesh.creation.extrude_polygon(Polygon([(back + 4, 0), (back + 24, 0), (back + 4, axis - 14)]), 2.4)
        w.apply_transform(np.array([[1, 0, 0, 0], [0, 0, 1, y], [0, 1, 0, 0], [0, 0, 0, 1.]])); w.fix_normals(); parts.append(w)
    holes = [rod(1.7, (sx * BOSS, sy * BOSS, -1), (sx * BOSS, sy * BOSS, t + 1)) for sx in (-1, 1) for sy in (-1, 1)]
    holes += [rod(1.6, (back - 1, sx * 4.95, axis + sy * 4.95), (back + 9, sx * 4.95, axis + sy * 4.95)) for sx in (-1, 1) for sy in (-1, 1)]
    holes.append(rod(2.7, (back - 1, 0, axis), (back + 9, 0, axis)))
    return minus([union(parts), *holes])


def sheets(dpi=300):
    """실제 크기로 뽑을 마커: A4 네 장에 패드 4분의 1씩, 다섯째 장에 드론 위쪽 마커. 인쇄할 때 '실제 크기(100%)'를 고른다."""
    mm = dpi / 25.4
    n = int(round(2 * SIDE * mm)); n -= n % 2
    full, h, pages = pad_image(n), n // 2, []
    def page(img, text):
        p = np.full((int(297 * mm), int(210 * mm), 3), 255, np.uint8)
        y, x = int(40 * mm), (p.shape[1] - img.shape[1]) // 2
        p[y:y + img.shape[0], x:x + img.shape[1]] = img
        cv2.rectangle(p, (x - 1, y - 1), (x + img.shape[1], y + img.shape[0]), (170, 170, 170), 1)
        cv2.putText(p, text, (x, y - 30), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (90, 90, 90), 2, cv2.LINE_AA)
        pages.append(Image.fromarray(p))
    for i, (r, c) in enumerate(((0, 0), (0, 1), (1, 0), (1, 1))):
        page(full[r * h:(r + 1) * h, c * h:(c + 1) * h], f"pad {i + 1}/4  {SIDE:.0f} mm  print at 100%")
    k = int(round(AIRFRAME.tag * 1000 * mm)); q = k // 6
    tag = np.full((k + 2 * q, k + 2 * q), 255, np.uint8); tag[q:q + k, q:q + k] = cv2.aruco.generateImageMarker(DICT, DRONE_TAG, k)
    page(cv2.cvtColor(tag, cv2.COLOR_GRAY2RGB), f"drone  black {AIRFRAME.tag * 1000:.0f} mm")
    pages[0].save(os.path.join(OUT, "markers_a4.pdf"), save_all=True, append_images=pages[1:], resolution=dpi)


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    total = 0
    for name, m, n in (("pad_tile_x4", tile(), 4), ("pad_bracket_x1", bracket(), 1)):
        assert m.is_watertight and len(m.split()) == 1, name
        g = m.volume * PLA
        m.export(os.path.join(OUT, name + ".stl"))
        print(f"{name}: {np.round(m.extents, 1)} mm, 속을 꽉 채운 PLA로 {g:.1f}g x {n}")
        total += g * n
    paper = (2 * SIDE / 1000)**2 * 80 * 1.2
    print(f"종이와 풀 {paper:.0f}g, 나사 4개 2g을 더한 무게 {total + paper + 2:.0f}g (시뮬레이션에 넣은 값 {PAD_MASS * 1000:.0f}g)")
    sheets()
