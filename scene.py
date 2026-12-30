"""로봇 팔(UR5e) + 착륙 패드 + 드론(Skydio X2) 장면을 만든다."""
import os
import cv2
import mujoco
import numpy as np
from airframe import AIRFRAME

HERE = os.path.dirname(os.path.abspath(__file__))
PAD_HALF = 0.34            # 패드 한 변의 절반 [m]
RIM = 0.035                # 패드 테두리 띠의 폭 [m]
IMG_W, IMG_H, FOVY = 640, 480, 90.0

# 마커 id -> (중심 x, 중심 y, 한 변). 멀리서는 큰 것 4개, 가까이서는 가운데 작은 것을 본다.
MARKERS = {0: (-.17, .17, .20), 1: (.17, .17, .20),
           2: (.17, -.17, .20), 3: (-.17, -.17, .20), 4: (0., 0., .08)}
DICT = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)


def marker_corners(i):
    """패드 좌표계에서 마커 네 모서리(왼쪽 위부터 시계 방향)."""
    x, y, s = MARKERS[i]
    h = s / 2
    return np.array([[x-h, y+h, 0], [x+h, y+h, 0], [x+h, y-h, 0], [x-h, y-h, 0]])


def pad_image(px=1200):
    img = np.full((px, px), 255, np.uint8)
    k = px / (2 * PAD_HALF)
    for i, (x, y, s) in MARKERS.items():
        n = int(round(s * k))
        u, v = int(round((x + PAD_HALF) * k - n / 2)), int(round((PAD_HALF - y) * k - n / 2))
        img[v:v+n, u:u+n] = cv2.aruco.generateImageMarker(DICT, i, n)
    rgb = cv2.cvtColor(img, cv2.COLOR_GRAY2RGB)
    r = int(RIM * k)
    band = np.ones((px, px), bool); band[r:-r, r:-r] = False
    yy, xx = np.mgrid[:px, :px]
    stripe = ((xx + yy) // (r * 2)) % 2 == 0       # 헬기장처럼 주황·남색 사선 띠
    rgb[band & stripe] = (240, 120, 40)
    rgb[band & ~stripe] = (28, 36, 52)
    return rgb


def fit(drone, f):
    """X2 모델의 치수와 무게를 기체 설정 f에 맞춘다."""
    k, b = f.scale, drone.body("x2")
    for mesh in drone.meshes:
        mesh.scale = np.full(3, .01 * k)
    for g in b.geoms:
        g.pos, g.size = np.array(g.pos) * k, np.array(g.size) * k
    for i, (sx, sy) in enumerate(((-1, -1), (-1, 1), (1, 1), (1, -1))):
        p = [sx * f.motor_x, sy * f.motor_y, f.motor_z[sx > 0]]
        drone.geom(f"rotor{i+1}").pos = drone.site(f"thrust{i+1}").pos = p
        drone.geom(f"rotor{i+1}").size = [f.rotor, f.rotor, .01 * k]
        a = drone.actuator(f"thrust{i+1}")
        a.gear = [0, 0, 1, 0, 0, f.yaw * (-1, 1, -1, 1)[i]]
        a.ctrlrange = [0, 2 * f.thrust]      # 모터 한계는 Flight가 지킨다. 여기서는 지면 효과로 더해지는 힘까지 받는다
    r = .008 * k
    for i, (x, y) in enumerate([(1, 1), (1, -1), (-1, 1), (-1, -1)]):
        x, y = x * f.leg_x, y * f.leg_y
        b.add_geom(name=f"leg{i}", type=mujoco.mjtGeom.mjGEOM_CAPSULE, fromto=[x, y, .05 * k, x, y, r - f.leg],
                   size=[r, 0, 0], mass=.01, rgba=[.1, .1, .1, 1], friction=[1.0, .01, .001])
    total = sum(g.mass for g in b.geoms if g.mass > 0)
    for g in b.geoms:
        if g.mass > 0:
            g.mass *= f.mass / total


def build(f=AIRFRAME):
    G = mujoco.mjtGeom
    s = mujoco.MjSpec.from_file(os.path.join(HERE, "models/universal_robots_ur5e/ur5e.xml"))
    drone = mujoco.MjSpec.from_file(os.path.join(HERE, "models/skydio_x2/x2.xml"))
    for spec in (s, drone):
        for key in list(spec.keys):
            spec.delete(key)
    for spec in (s, drone):
        spec.option.timestep, spec.option.density, spec.option.viscosity = .002, 1.225, 1.8e-5
    s.stat.extent, s.stat.center = 2.0, [0, 0, 0.6]
    s.visual.map.znear = 0.005
    s.visual.global_.offwidth, s.visual.global_.offheight = 1920, 1080
    s.visual.quality.shadowsize = 8192
    s.visual.headlight.ambient = [.38, .38, .40]
    s.visual.headlight.diffuse = [.22, .22, .22]
    s.visual.headlight.specular = [.05, .05, .05]
    s.visual.map.fogstart, s.visual.map.fogend = 2.5, 9.
    s.visual.map.shadowclip = 1.5
    s.visual.rgba.fog = s.visual.rgba.haze = [.84, .88, .92, 1]

    T = mujoco.mjtTexture
    s.add_texture(name="sky", type=T.mjTEXTURE_SKYBOX, builtin=mujoco.mjtBuiltin.mjBUILTIN_GRADIENT,
                  rgb1=[.42, .56, .72], rgb2=[.84, .88, .92], width=256, height=1536)
    s.add_texture(name="floor", type=T.mjTEXTURE_2D, builtin=mujoco.mjtBuiltin.mjBUILTIN_FLAT,
                  mark=mujoco.mjtMark.mjMARK_EDGE, rgb1=[.60, .63, .66], rgb2=[.60, .63, .66],
                  markrgb=[.70, .73, .76], width=512, height=512)
    tex = s.add_texture(name="pad", type=T.mjTEXTURE_2D, width=1200, height=1200, nchannel=3)
    tex.data = pad_image().tobytes()
    R = mujoco.mjtTextureRole.mjTEXROLE_RGB
    m = s.add_material(name="floor", texrepeat=[2, 2], texuniform=True, specular=.1, shininess=.1); m.textures[R] = "floor"
    m = s.add_material(name="pad"); m.textures[R] = "pad"

    w = s.worldbody
    w.add_geom(type=G.mjGEOM_PLANE, size=[0, 0, .05], material="floor")
    w.add_light(pos=[1, -1, 5], dir=[-.3, .25, -1], diffuse=[.62, .60, .56], specular=[.2, .2, .2],
                type=mujoco.mjtLightType.mjLIGHT_DIRECTIONAL)
    # 받침대: 바닥판, 기둥, 윗판
    for h, r, z, c in ((.012, .24, .012, .20), (.125, .095, .149, .32), (.013, .125, .287, .20)):
        w.add_geom(type=G.mjGEOM_CYLINDER, size=[r, h, 0], pos=[0, 0, z], rgba=[c, c*1.04, c*1.1, 1])
    s.body("base").pos = [0, 0, .30]
    for b in s.bodies:
        if b.name != "world":
            b.gravcomp = 1          # 실제 UR 제어기처럼 팔 무게를 스스로 보상

    pad = s.body("wrist_3_link").add_body(name="pad", pos=[0, .1, 0], quat=[-1, 1, 0, 0], gravcomp=1)
    pad.add_geom(type=G.mjGEOM_CYLINDER, size=[.05, .02, 0], pos=[0, 0, .02], mass=.1, rgba=[.3, .3, .3, 1])
    pad.add_geom(name="pad", type=G.mjGEOM_BOX, size=[PAD_HALF, PAD_HALF, .006], pos=[0, 0, .044],
                 mass=.9, material="pad", friction=[1.0, .01, .001])
    pad.add_site(name="pad_top", pos=[0, 0, .05])

    b = drone.body("x2")
    fit(drone, f)
    b.add_camera(name="down", pos=[0, 0, -f.cam], quat=[1, 0, 0, 0], fovy=FOVY)
    s.attach(drone, prefix="uav_", frame=w.add_frame())
    return s.compile()
