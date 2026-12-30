"""로봇 팔(SO-101) + 착륙 패드 + 드론 장면을 만든다. 치수는 hardware.py에 있다."""
import os
import cv2
import mujoco
import numpy as np
from hardware import AIRFRAME, ARM_XML, CAM_FOVY, CAM_POS, JOINTS, L, PAD_HALF, PAD_MASS, SERVO_DAMP, SERVO_KP, SERVO_MAX

HERE = os.path.dirname(os.path.abspath(__file__))
RIM = .1 * PAD_HALF        # 패드 테두리 띠의 폭 [m]

# 마커 id -> (중심 x, 중심 y, 한 변). 멀리서는 큰 것 4개, 가까이서는 가운데 작은 것을 본다.
MARKERS = {i: (x * L, y * L, s * L) for i, (x, y, s) in enumerate(
    ((-.17, .17, .20), (.17, .17, .20), (.17, -.17, .20), (-.17, -.17, .20), (0., 0., .08)))}
DICT = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)


def marker_corners(i):
    """패드 좌표계에서 마커 네 모서리(왼쪽 위부터 시계 방향)."""
    x, y, s = MARKERS[i]
    h = s / 2
    return np.array([[x-h, y+h, 0], [x+h, y+h, 0], [x+h, y-h, 0], [x-h, y-h, 0]])


PAD_QUAT = [0, .70710678, 0, .70710678]     # 패드 좌표축: x는 손목 쪽, z는 위


DRONE_TAG = 5              # 드론 윗면 마커의 id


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


def add_drone(s, f):
    """기체 설정 f의 치수와 무게로 드론을 만든다. 무게의 절반은 가운데 몸체, 나머지는 모터 네 곳에 둔다."""
    G = mujoco.mjtGeom
    b = s.worldbody.add_body(name="uav", pos=[0, 0, 1])
    b.add_freejoint()
    dark, orange = [.13, .14, .17, 1], [.93, .42, .12, 1]
    b.add_geom(name="uav_body", type=G.mjGEOM_BOX, size=[.55 * f.motor_x, .45 * f.motor_y, .25 * f.leg], mass=.5 * f.mass, rgba=dark)
    b.add_geom(type=G.mjGEOM_BOX, size=[.4 * f.motor_x, .3 * f.motor_y, .15 * f.leg], pos=[0, 0, .4 * f.leg], rgba=orange, mass=0, contype=0, conaffinity=0)
    for i, (sx, sy, spin) in enumerate(((-1, -1, -1), (-1, 1, 1), (1, 1, -1), (1, -1, 1))):
        x, y = sx * f.motor_x, sy * f.motor_y
        b.add_geom(type=G.mjGEOM_CAPSULE, fromto=[0, 0, 0, x, y, 0], size=[.07 * f.motor_x, 0, 0], mass=0, contype=0, conaffinity=0, rgba=dark)
        b.add_geom(name=f"uav_rotor{i+1}", type=G.mjGEOM_ELLIPSOID, size=[f.rotor, f.rotor, .05 * f.rotor], pos=[x, y, f.motor_z],
                   mass=.12 * f.mass, rgba=[.35, .40, .48, .45])
        b.add_site(name=f"uav_thrust{i+1}", pos=[x, y, f.motor_z], group=5)
        a = s.add_actuator(name=f"uav_thrust{i+1}", target=f"uav_thrust{i+1}", trntype=mujoco.mjtTrn.mjTRN_SITE)
        a.gear = [0, 0, 1, 0, 0, spin * f.yaw]
        a.ctrllimited, a.ctrlrange = True, [0, 2 * f.thrust]      # 모터 한계는 Flight가 지킨다. 여기서는 지면 효과로 더해지는 힘까지 받는다
        r = .06 * f.leg_xy
        b.add_geom(name=f"uav_leg{i}", type=G.mjGEOM_CAPSULE, fromto=[sx * f.leg_xy, sy * f.leg_xy, 0, sx * f.leg_xy, sy * f.leg_xy, r - f.leg],
                   size=[r, 0, 0], mass=.005 * f.mass, rgba=dark, friction=[1.0, .005, .0001])
    n = 40                      # 마커 한 칸의 픽셀. 바깥 한 칸은 흰 여백이다
    img = np.full((8 * n, 8 * n), 255, np.uint8)
    img[n:-n, n:-n] = cv2.aruco.generateImageMarker(DICT, DRONE_TAG, 6 * n)
    tex = s.add_texture(name="tag", type=mujoco.mjtTexture.mjTEXTURE_2D, width=8 * n, height=8 * n, nchannel=3)
    tex.data = cv2.cvtColor(img, cv2.COLOR_GRAY2RGB).tobytes()
    s.add_material(name="tag").textures[mujoco.mjtTextureRole.mjTEXROLE_RGB] = "tag"
    h = f.tag * 8 / 6 / 2
    b.add_geom(name="uav_tag", type=G.mjGEOM_BOX, size=[h, h, .0005], pos=[0, 0, f.top - .0005], material="tag", mass=0, contype=0, conaffinity=0)


def build(f=AIRFRAME):
    G = mujoco.mjtGeom
    s = mujoco.MjSpec.from_file(os.path.join(HERE, ARM_XML))
    s.option.timestep, s.option.density, s.option.viscosity = .002, 1.225, 1.8e-5
    s.stat.extent, s.stat.center = .7, [.2, 0, 0.2]
    s.visual.map.znear = 0.003
    s.visual.global_.offwidth, s.visual.global_.offheight = 1920, 1080
    s.visual.quality.shadowsize = 8192
    s.visual.headlight.ambient = [.38, .38, .40]
    s.visual.headlight.diffuse = [.22, .22, .22]
    s.visual.headlight.specular = [.05, .05, .05]
    s.visual.map.fogstart, s.visual.map.fogend = 4, 14.
    s.visual.map.shadowclip = 5.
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
    m = s.add_material(name="floor", texrepeat=[8, 8], texuniform=True, specular=.1, shininess=.1); m.textures[R] = "floor"
    m = s.add_material(name="pad"); m.textures[R] = "pad"

    w = s.worldbody
    w.add_camera(name="webcam", pos=CAM_POS, quat=[.70710678, 0, 0, -.70710678], fovy=CAM_FOVY)      # 화면 오른쪽이 -y
    w.add_geom(type=G.mjGEOM_PLANE, size=[0, 0, .05], pos=[0, 0, -.012], material="floor")
    w.add_light(pos=[1, -1, 5], dir=[-.3, .25, -1], diffuse=[.62, .60, .56], specular=[.2, .2, .2],
                type=mujoco.mjtLightType.mjLIGHT_DIRECTIONAL)
    # 집게를 떼고 그 자리에 패드를 단다
    s.delete(s.body("moving_jaw_so101_v1"))
    hand = s.body("gripper")
    for g in list(hand.geoms):
        s.delete(g)
    for g in [g for g in s.geoms if g.classname.name == "collision"]:       # 충돌용 메시는 쓰지 않는다
        s.delete(g)
    hand.mass, hand.explicitinertial = 0, False
    for g in s.geoms:
        g.contype = g.conaffinity = 0 if g.type == G.mjGEOM_MESH else 1
    for j in JOINTS:
        s.joint(j).damping, s.joint(j).armature, s.joint(j).frictionloss = [SERVO_DAMP, 0, 0], .028, .052
        a = s.actuator(j)
        a.gainprm[0], a.biasprm[1], a.biasprm[2], a.forcerange = SERVO_KP, -SERVO_KP, 0, [-SERVO_MAX, SERVO_MAX]
    w.add_geom(type=G.mjGEOM_BOX, size=[.08, .09, .006], pos=[.01, 0, -.006], rgba=[.36, .30, .24, 1], contype=0, conaffinity=0)

    pad = hand.add_body(name="pad", pos=[.045, 0, -.03], quat=PAD_QUAT)      # 손목에서 3cm 앞, 4.5cm 위
    pad.add_geom(type=G.mjGEOM_BOX, size=[.02, .012, .020], pos=[0, 0, -.022], mass=.15 * PAD_MASS, rgba=[.25, .26, .29, 1], contype=0, conaffinity=0)
    pad.add_geom(name="pad", type=G.mjGEOM_BOX, size=[PAD_HALF, PAD_HALF, .002], mass=.85 * PAD_MASS, material="pad", friction=[1.0, .005, .0001])
    pad.add_site(name="pad_top", pos=[0, 0, .002], group=5)      # 화면에는 그리지 않는다
    add_drone(s, f)
    return s.compile()
