"""드론 여러 대 실험에 쓸 인쇄물: 색이 다른 패드 3장(A4 네 장씩)과 바닥 태그 8장(A3). python fleet_print.py"""
import os
import cv2
import numpy as np
from PIL import Image
from fleet import COLORS, FLOOR_TAG, N, PER_PAD, floor_tags
from hardware import PAD_HALF
from scene import DICT, HERE, pad_image

DPI = 200
MM = DPI / 25.4


def page(img, text, size):
    """img를 가운데에 실제 크기로 놓은 종이 한 장."""
    w, h = (int(s * MM) for s in size)
    p = np.full((h, w, 3), 255, np.uint8)
    y, x = (h - img.shape[0]) // 2, (w - img.shape[1]) // 2
    p[y:y + img.shape[0], x:x + img.shape[1]] = img
    cv2.putText(p, text, (x, y - 20), cv2.FONT_HERSHEY_SIMPLEX, .8, (90, 90, 90), 2, cv2.LINE_AA)
    return Image.fromarray(p)


def main():
    out = os.path.join(HERE, "models", "pad")
    n = int(round(2 * PAD_HALF * 1000 * MM)); n -= n % 2
    pads = {"tag": [], "h": []}
    for look, j, (name, tint) in [(k, j, c) for k in pads for j, c in enumerate(list(COLORS.items())[:N])]:
        full, h = pad_image(n, j * PER_PAD, tint, look), n // 2
        pads[look] += [page(full[r * h:(r + 1) * h, c * h:(c + 1) * h], f"pad {j + 1} {name}  {2 * r + c + 1}/4  print at 100%", (210, 297)) for r in (0, 1) for c in (0, 1)]
    k = int(round(FLOOR_TAG * 1000 * MM))
    floor = [page(cv2.cvtColor(cv2.aruco.generateImageMarker(DICT, i, k), cv2.COLOR_GRAY2RGB), f"floor {i}  center x {x * 100:+.1f} cm, y {y * 100:+.1f} cm  print at 100%", (297, 420))
             for i, (x, y) in floor_tags().items()]
    for name, pages in (("fleet_pads_a4.pdf", pads["tag"]), ("fleet_pads_h_a4.pdf", pads["h"]), ("fleet_floor_a3.pdf", floor)):
        pages[0].save(os.path.join(out, name), save_all=True, append_images=pages[1:], resolution=DPI)
        print(name, len(pages), "장")


if __name__ == "__main__":
    main()
