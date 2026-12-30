"""착륙 시뮬레이션 수천 개를 GPU에서 동시에 돌린다(학습용).

물리는 MuJoCo Warp가 계산하고, 팔·드론 제어기는 arm.py, drone.py, sim.py(fast=True)를 Warp 커널로 옮긴 것이다.
제어기를 고치면 이쪽도 같이 고치고 `python check_gpu.py`로 두 쪽이 같은지 확인한다.
"""
import mujoco
import numpy as np
import warp as wp
wp.config.log_level = wp.LOG_WARNING               # 커널을 불러올 때마다 나오는 안내를 끈다
import mujoco_warp as mjw
import drone as D
from arm import HOME as HOME_, LAG as ARM_LAG_
from policy import LIMIT as LIMIT_, OBS
from scene import CAM_Z, IMG_H, IMG_W, LEG_Z
from sim import CAM_DELAY, CAM_DT, LINK_DELAY, LINK_DT, MOTOR_LAG, POLICY_EVERY, Sim

wp.set_module_options({"enable_backward": False})      # 미분은 쓰지 않는다. 끄면 컴파일이 훨씬 빠르다
DT = .002
CAM_N, LINK_N = round(CAM_DT / DT), round(LINK_DT / DT)
# 지연이 주기와 같아서, 새 값을 보낼 때 바로 앞의 값이 도착한다. 그래서 대기열 대신 한 칸만 둔다
assert round(CAM_DELAY / DT) == CAM_N and round(LINK_DELAY / DT) == LINK_N
KINDS = ["static", "line", "circle", "random"]
APPROACH, ALIGN, DESCEND, LANDED = 0, 1, 2, 3     # drone.Pilot의 접근, 정렬, 하강, 착지
CRITIC_EXTRA = 9                                  # 학습할 때 가치 함수에만 보여 주는 진짜 상태
GAMMA = .995

vec6 = wp.types.vector(length=6, dtype=float)
vec_obs = wp.types.vector(length=OBS, dtype=float)
mat66 = wp.types.matrix(shape=(6, 6), dtype=float)
mat43 = wp.types.matrix(shape=(4, 3), dtype=float)
HOME, LIMIT = wp.vec3(*HOME_), wp.vec3(*LIMIT_)
P_ = D.Pilot
HOVER, GATE, CALM, WAIT, CALM_MAX = P_.HOVER, P_.GATE, P_.CALM, P_.WAIT, P_.CALM_MAX
G, KR, KW, ATT_LAG, FOCAL, ARM_LAG = D.G, D.KR, D.KW, float(D.ATT_LAG), float(D.F), ARM_LAG_
ACC_LO, ACC_HI, RATE = wp.vec3(*D.ACC_LO), wp.vec3(*D.ACC_HI), wp.vec3(*D.RATE)
EDGE_X, EDGE_Y = IMG_W / 2 - 2., IMG_H / 2 - 2.     # 마커가 화면 가장자리에서 2픽셀은 안쪽에 있어야 보인 것으로 친다
SNAP = 20.                                        # Pilot(link=True)의 PadFilter 값


@wp.struct
class Const:
    """모델에서 한 번만 읽어 오는 값."""
    body_p: wp.array(dtype=wp.vec3)
    body_R: wp.array(dtype=wp.mat33)
    axis: wp.array(dtype=wp.vec3)
    corners: wp.array(dtype=wp.vec3)
    legs: wp.array(dtype=int)
    base_p: wp.vec3
    base_R: wp.mat33
    site_p: wp.vec3
    site_R: wp.mat33
    q_home: vec6
    home_p: wp.vec3
    home_q: wp.quat
    mass: float
    J: wp.mat33
    Ainv: wp.mat44
    bid: int
    site: int
    padg: int
    q0: int
    v0: int
    act0: int
    wind: float
    noise: float
    tmax: float
    hold: float


@wp.struct
class State:
    """시뮬레이션 하나의 상태(물리 상태는 제외)."""
    rng: wp.uint32
    n: int
    # 패드 궤적
    kind: int
    speed: float
    c: wp.vec3
    ph: wp.vec3
    w: wp.vec3
    arm_q: vec6
    # 센서
    bias: wp.vec3
    p: wp.vec3
    v: wp.vec3
    up: wp.vec3
    mail_p: wp.vec3
    mail_v: wp.vec3
    mail_ok: int
    frame: wp.vec3
    frame_dist: float
    frame_ok: int
    # 칼만 필터
    x: mat43
    P: wp.mat44
    # 착륙 판단
    state: int
    t_state: float
    h: float
    last_seen: float
    I: wp.vec3
    aborts: int
    commit: int
    t_gate: float
    calmest: float
    late: int
    gust: wp.vec3
    thrust: wp.vec4
    # 결과
    t_land: float
    land_off: float
    impact: float
    tilt: float
    crashed: int
    done: int
    ok: int
    off: float
    # 보상
    phi: float
    begun: int


def _clampv(x: wp.vec3, lo: wp.vec3, hi: wp.vec3):
    return wp.min(wp.max(x, lo), hi)


clampv = wp.func(_clampv)


@wp.func
def rot(q: wp.quat):
    """MuJoCo 순서(w, x, y, z)로 담긴 쿼터니언 -> 회전 행렬."""
    return wp.quat_to_matrix(wp.quat(q[1], q[2], q[3], q[0]))


@wp.func
def noise3(r: wp.uint32, s: float):
    """정규 잡음 3개와 다음 난수 상태."""
    a = wp.randn(r)
    b = wp.randn(r)
    c = wp.randn(r)
    return wp.vec3(a, b, c) * s, r


@wp.func
def uni3(r: wp.uint32, lo: wp.vec3, hi: wp.vec3):
    a = wp.randf(r, lo[0], hi[0])
    b = wp.randf(r, lo[1], hi[1])
    c = wp.randf(r, lo[2], hi[2])
    return wp.vec3(a, b, c), r


# ---------------------------------------------------------------- 패드 궤적과 팔 (arm.py)
@wp.func
def raw_axis(a: float, w: float, ph: float, t: float):
    w2 = w * 1.7
    p = a * (.6 * wp.sin(w * t + ph) + .4 * wp.sin(w2 * t + 2. * ph))
    v = a * (.6 * w * wp.cos(w * t + ph) + .4 * w2 * wp.cos(w2 * t + 2. * ph))
    return p, v


@wp.func
def raw(w: wp.vec3, ph: wp.vec3, t: float):
    px, vx = raw_axis(.10, w[0], ph[0], t)
    py, vy = raw_axis(.16, w[1], ph[1], t)
    pz, vz = raw_axis(.06, w[2], ph[2], t)
    return wp.vec3(px, py, pz), wp.vec3(vx, vy, vz)


@wp.func
def path(s: State, t: float):
    p = s.c
    v = wp.vec3()
    A = .18
    w = s.speed / A
    if s.kind == 1:
        p = s.c + wp.vec3(0., A * wp.sin(w * t + s.ph[0]), 0.)
        v = wp.vec3(0., s.speed * wp.cos(w * t + s.ph[0]), 0.)
    elif s.kind == 2:
        a = w * t + s.ph[0]
        p = s.c + wp.vec3(A * wp.cos(a) * .6, A * wp.sin(a), 0.)
        v = wp.vec3(-A * w * wp.sin(a) * .6, A * w * wp.cos(a), 0.)
    elif s.kind == 3:
        rp, rv = raw(s.w, s.ph, t)
        p = s.c + rp
        v = rv
    u = wp.min(t / 2., 1.)
    b = u * u * (3. - 2. * u)
    db = 0.
    if u < 1.:
        db = 6. * u * (1. - u) / 2.
    v = b * v + db * (p - HOME)
    p = HOME + b * (p - HOME)
    if s.t_land >= 0. and t >= s.t_land + .8:
        u = wp.min((t - s.t_land - .8) / 2.2, 1.)
        b = u * u * (3. - 2. * u)
        db = 6. * u * (1. - u) / 2.2
        v = (1. - b) * v + db * (HOME - p)
        p = p + b * (HOME - p)
    return p, v


@wp.func
def solve6(A: mat66, b: vec6):
    """대칭 양정부호 6x6 연립방정식(촐레스키)."""
    L = mat66()
    y = vec6()
    x = vec6()
    for i in range(6):
        for j in range(i + 1):
            s = A[i, j]
            for k in range(j):
                s -= L[i, k] * L[j, k]
            if i == j:
                L[i, i] = wp.sqrt(wp.max(s, 1e-12))
            else:
                L[i, j] = s / L[j, j]
    for i in range(6):
        s = b[i]
        for k in range(i):
            s -= L[i, k] * y[k]
        y[i] = s / L[i, i]
    for ii in range(6):
        i = 5 - ii
        s = y[i]
        for k in range(i + 1, 6):
            s -= L[k, i] * x[k]
        x[i] = s / L[i, i]
    return x


@wp.func
def arm_track(c: Const, q: vec6, target: wp.vec3, v: wp.vec3):
    """Arm.track: 목표 위치·속도 -> 관절 속도."""
    p = c.base_p
    R = c.base_R
    ax = mat66()                          # 0~2열 관절 위치, 3~5열 관절 축
    for i in range(6):
        p = p + R @ c.body_p[i]
        R = R @ c.body_R[i]
        a = R @ c.axis[i]
        for k in range(3):
            ax[i, k] = p[k]
            ax[i, 3 + k] = a[k]
        R = R @ wp.quat_to_matrix(wp.quat_from_axis_angle(c.axis[i], q[i]))
    sp = p + R @ c.site_p
    S = R @ c.site_R
    J = mat66()
    for i in range(6):
        a = wp.vec3(ax[i, 3], ax[i, 4], ax[i, 5])
        l = wp.cross(a, sp - wp.vec3(ax[i, 0], ax[i, 1], ax[i, 2]))
        for k in range(3):
            J[k, i] = l[k]
            J[3 + k, i] = a[k]
    ep = target - sp
    er = .5 * wp.vec3(S[1, 2] - S[2, 1], S[2, 0] - S[0, 2], S[0, 1] - S[1, 0])
    b = vec6(v[0] + 5. * ep[0], v[1] + 5. * ep[1], v[2] + 5. * ep[2], 5. * er[0], 5. * er[1], 5. * er[2])
    A = J @ wp.transpose(J)
    for i in range(6):
        A[i, i] = A[i, i] + 1e-3
    dq = wp.transpose(J) @ solve6(A, b)
    for i in range(6):
        dq[i] = wp.clamp(dq[i], -2.5, 2.5)
    return dq


# ---------------------------------------------------------------- 드론 (drone.py)
@wp.func
def kf_update(x: mat43, P: wp.mat44, H: wp.vec4, z: wp.vec3, sigma: float):
    PH = P @ H
    k = PH / (wp.dot(H, PH) + sigma * sigma)
    x = x + wp.outer(k, z - wp.transpose(x) @ H)
    P = P - wp.outer(k, wp.transpose(P) @ H)
    return x, P


@wp.func
def imitate(c: Const, x: wp.vec3, R: wp.mat33, pad: wp.vec3, R_pad: wp.mat33):
    """Vision.imitate에서 잡음을 뺀 부분. (보였나, 몸체 좌표의 패드 위치, 거리)"""
    Rt = wp.transpose(R)
    seen = 0
    for i in range(5):
        good = 1
        for j in range(4):
            q = Rt @ (pad + R_pad @ c.corners[4 * i + j] - x) - wp.vec3(0., 0., CAM_Z)
            z = -q[2]
            if not (z > .005 and FOCAL * wp.abs(q[0]) < EDGE_X * z and FOCAL * wp.abs(q[1]) < EDGE_Y * z):
                good = 0
        if good == 1:
            seen = 1
    rel = Rt @ (pad - x)
    return seen, rel, CAM_Z - rel[2]


@wp.func
def flight(c: Const, acc: wp.vec3, R: wp.mat33, om: wp.vec3):
    """Flight.__call__: 목표 가속도 -> 모터 추력 4개."""
    f = c.mass * (clampv(acc, ACC_LO, ACC_HI) + wp.vec3(0., 0., G))
    k = wp.min(1., .9 * f[2] / wp.max(wp.sqrt(f[0] * f[0] + f[1] * f[1]), 1e-6))
    f = wp.vec3(f[0] * k, f[1] * k, f[2])
    z = f / wp.length(f)
    n = wp.sqrt(z[1] * z[1] + z[2] * z[2])
    y = wp.vec3(0., z[2] / n, -z[1] / n)
    M = wp.matrix_from_rows(wp.cross(y, z), y, z) @ R
    eR = .5 * wp.vec3(M[2, 1] - M[1, 2], M[0, 2] - M[2, 0], M[1, 0] - M[0, 1])
    rate = clampv(-KR / KW * eR, -RATE, RATE)
    tau = c.J @ (KW * (rate - om)) + wp.cross(om, c.J @ om)
    A = c.Ainv
    up = wp.vec3(R[0, 2], R[1, 2], R[2, 2])
    total = wp.min(wp.max(wp.max(wp.dot(f, up), .8 * f[2]), 4.), 44.)
    lift = wp.vec4(A[0, 0], A[1, 0], A[2, 0], A[3, 0]) * total
    for i in range(2):
        part = wp.vec4()
        for j in range(4):
            if i == 0:
                part[j] = A[j, 1] * tau[0] + A[j, 2] * tau[1]
            else:
                part[j] = A[j, 3] * tau[2]
        room = 1.
        for j in range(4):
            r = lift[j]
            if part[j] > 0.:
                r = 13. - lift[j]
            room = wp.min(room, r / wp.max(wp.abs(part[j]), 1e-9))
        lift = lift + part * room
    for j in range(4):
        lift[j] = wp.clamp(lift[j], 0., 13.)
    return lift


@wp.func
def pilot(s: State, t: float, touching: int, act: wp.vec3, use_act: int):
    """Pilot.step. (바뀐 상태, 목표 가속도, 모터를 켤지)"""
    dt = DT
    A = wp.mat44(1., dt, dt * dt / 2., dt * dt * dt / 6., 0., 1., dt, dt * dt / 2., 0., 0., 1., dt, 0., 0., 0., 1. - .5 * dt)
    s.x = A @ s.x
    P = A @ s.P @ wp.transpose(A)
    P[3, 3] = P[3, 3] + SNAP * SNAP * dt
    s.P = P
    x = s.x
    pad = wp.vec3(x[0, 0], x[0, 1], x[0, 2])
    vpad = wp.vec3(x[1, 0], x[1, 1], x[1, 2])
    apad = wp.vec3(x[2, 0], x[2, 1], x[2, 2])
    jpad = wp.vec3(x[3, 0], x[3, 1], x[3, 2])
    p = s.p
    v = s.v
    foot = p[2] + LEG_Z - pad[2]
    off = wp.length(wp.vec2(pad[0] - p[0], pad[1] - p[1]))
    dv = wp.length(wp.vec2(vpad[0] - v[0], vpad[1] - v[1]))
    a_now = wp.length(wp.vec2(apad[0], apad[1]))
    seen = t - s.last_seen < .3
    if s.state == LANDED:
        return s, wp.vec3(), 0
    vz = 0.
    r_off = .08
    r_dv = .15
    r_wait = .5
    r_near = .4
    if use_act == 1:
        r_off = .15
        r_dv = .5
        r_wait = .1
        r_near = .6
    if s.state != DESCEND:
        s.commit = 0
        s.t_gate = -1.
        s.calmest = 9.
    if s.state == APPROACH:
        s.h = HOVER
        if seen and off < r_near:
            s.state = ALIGN
            s.t_state = t
    elif s.state == ALIGN:
        s.h += wp.clamp(HOVER - s.h, -.5 * dt, .5 * dt)
        if (not seen) and t - s.last_seen > 1.5:
            s.state = APPROACH
            s.t_state = t
        elif seen and off < r_off and dv < r_dv and t - s.t_state > r_wait:
            s.state = DESCEND
            s.t_state = t
    elif s.state == DESCEND:
        cone = .07 + .12 * wp.max(foot, 0.)
        lost = (not seen) and foot > .12          # 통신이 있을 때만 다룬다
        if touching == 0 and (lost or off > 2. * cone):
            s.aborts += 1
            s.state = ALIGN
            s.t_state = t
        elif off < cone or foot < .12:
            if s.commit == 0 and s.h <= GATE:
                if s.t_gate < 0.:
                    s.t_gate = t
                soon = wp.max(a_now, wp.length(wp.vec2(apad[0] + .25 * jpad[0], apad[1] + .25 * jpad[1])))
                s.calmest = wp.min(s.calmest, soon)
                limit = CALM
                if t - s.t_gate > WAIT:
                    limit = wp.min(wp.max(CALM, 1.15 * s.calmest), CALM_MAX)
                if off < .06 and soon < limit:
                    s.commit = 1
                    if soon >= CALM:
                        s.late = 1
            if s.commit == 1 or s.h > GATE:
                rate = .25
                if s.h > .5 or (s.commit == 1 and a_now > .8):
                    rate = .45
                s.h = wp.max(s.h - rate * dt, -.15)
                vz = -rate
        if s.state == DESCEND and touching == 1 and foot < .10:
            s.state = LANDED
            s.t_state = t
            return s, wp.vec3(), 0
    if use_act == 1 and s.state != APPROACH:
        flr = wp.min(2.5 * (off - .17), HOVER)
        if s.h < flr:
            s.h = wp.min(s.h + 1.5 * dt, flr)
            vz = 1.
        else:
            low = wp.max(wp.min(-.15, s.h), flr)
            s.h = wp.min(wp.max(s.h - act[2] * dt, low), wp.max(HOVER, s.h))
            vz -= act[2]
    e = pad + wp.vec3(0., 0., s.h - LEG_Z) - p
    ep = clampv(e, wp.vec3(-.8, -.8, -.8), wp.vec3(.8, .8, .8))
    near = 1.
    if s.state == APPROACH:
        near = wp.clamp(1.5 - off / .6, 0., 1.)
    ev = near * vpad + wp.vec3(0., 0., vz) - v
    if s.state != APPROACH and wp.length(ep) < .3:
        s.I = clampv(s.I + ep * dt, wp.vec3(-.4, -.4, -.4), wp.vec3(.4, .4, .4))
    ff = clampv(apad, wp.vec3(-7., -7., -7.), wp.vec3(7., 7., 7.)) + clampv(jpad, wp.vec3(-30., -30., -30.), wp.vec3(30., 30., 30.)) * ATT_LAG
    if s.state == APPROACH:
        ep = ep * wp.min(1., .6 / wp.max(wp.length(ep), 1e-6))
        ev = clampv(ev, wp.vec3(-1.2, -1.2, -1.2), wp.vec3(1.2, 1.2, 1.2))
    acc = 10. * ep + 6. * ev + 3. * s.I + near * ff
    if s.commit == 1 and foot < .09:
        cap = 1.2 + 60. * wp.max(off - .06, 0.)
        k = wp.min(1., cap / wp.max(wp.length(wp.vec2(acc[0], acc[1])), 1e-6))
        acc = wp.vec3(acc[0] * k, acc[1] * k, acc[2])
    if use_act == 1 and s.state != APPROACH:
        acc = acc + wp.vec3(act[0], act[1], 0.)
    return s, acc, 1


# ---------------------------------------------------------------- 커널 (sim.py)
@wp.kernel
def find_legs(c: Const, nacon: wp.array(dtype=int), geom: wp.array(dtype=wp.vec2i), world: wp.array(dtype=int),
              touch: wp.array2d(dtype=int)):
    i = wp.tid()
    if i >= nacon[0]:
        return
    g = geom[i]
    for k in range(4):
        if (g[0] == c.legs[k] and g[1] == c.padg) or (g[1] == c.legs[k] and g[0] == c.padg):
            touch[world[i], k] = 1


@wp.func
def pad_velocity(c: Const, w: int, pad: wp.vec3, xanchor: wp.array2d(dtype=wp.vec3), xaxis: wp.array2d(dtype=wp.vec3),
                 qvel: wp.array2d(dtype=float)):
    """Arm.report의 속도: 실제 관절 속도로 계산한 패드 속도."""
    v = wp.vec3()
    for i in range(6):
        v += wp.cross(xaxis[w, i], pad - xanchor[w, i]) * qvel[w, i]
    return v


@wp.kernel
def before(c: Const, S: wp.array(dtype=State), act: wp.array(dtype=wp.vec3), use_act: int, touch: wp.array2d(dtype=int),
           xpos: wp.array2d(dtype=wp.vec3), xquat: wp.array2d(dtype=wp.quat), qvel: wp.array2d(dtype=float),
           site_xpos: wp.array2d(dtype=wp.vec3), site_xquat: wp.array2d(dtype=wp.quat),
           xanchor: wp.array2d(dtype=wp.vec3), xaxis: wp.array2d(dtype=wp.vec3),
           ctrl: wp.array2d(dtype=float), xfrc: wp.array2d(dtype=wp.spatial_vector)):
    """Sim.tick에서 mj_step 앞부분."""
    w = wp.tid()
    s = S[w]
    legs = touch[w, 0] + touch[w, 1] + touch[w, 2] + touch[w, 3]
    for k in range(4):
        touch[w, k] = 0
    if s.done == 1:
        for i in range(4):
            ctrl[w, c.act0 + i] = 0.
        xfrc[w, c.bid] = wp.spatial_vector()
        return
    n = s.n
    t = float(n) * DT
    r = s.rng
    ns = c.noise
    if n % 5 == 0:
        tp, tv = path(s, t)
        dq = arm_track(c, s.arm_q, tp, tv)
        s.arm_q = s.arm_q + dq * (5. * DT)
        for i in range(6):
            ctrl[w, i] = s.arm_q[i] + ARM_LAG * dq[i]
    xp = xpos[w, c.bid]
    R = rot(xquat[w, c.bid])
    vel = wp.vec3(qvel[w, c.v0], qvel[w, c.v0 + 1], qvel[w, c.v0 + 2])
    e, r = noise3(r, .01 * ns)
    s.p = xp + s.bias + e
    e, r = noise3(r, .03 * ns)
    s.v = vel + e
    e, r = noise3(r, .01 * ns)
    om = wp.vec3(qvel[w, c.v0 + 3], qvel[w, c.v0 + 4], qvel[w, c.v0 + 5]) + e
    s.up = wp.vec3(R[0, 2], R[1, 2], R[2, 2])
    pad = site_xpos[w, c.site]

    if n % LINK_N == 0:
        if s.mail_ok == 1:
            d = LINK_DELAY
            if t - s.last_seen > 1.:
                x1, P1 = kf_update(s.x, s.P, wp.vec4(1., -d, d * d / 2., -d * d * d / 6.), s.mail_p, .4)
                s.x = x1
                s.P = P1
            x2, P2 = kf_update(s.x, s.P, wp.vec4(0., 1., -d, d * d / 2.), s.mail_v, .02)
            s.x = x2
            s.P = P2
        e, r = noise3(r, .005 * ns)
        s.mail_p = pad + e
        e, r = noise3(r, .01 * ns)
        s.mail_v = pad_velocity(c, w, pad, xanchor, xaxis, qvel) + e
        s.mail_ok = 1
    if n % CAM_N == 0:
        if s.frame_ok == 1:
            d = CAM_DELAY
            if t - s.last_seen > 1.:
                P3 = s.P
                P3[0, 0] = P3[0, 0] + .3
                s.P = P3
            x4, P4 = kf_update(s.x, s.P, wp.vec4(1., -d, d * d / 2., -d * d * d / 6.), s.frame, .01 + .02 * s.frame_dist)
            s.x = x4
            s.P = P4
            s.last_seen = t
        s.frame_ok = 0
        if s.state != LANDED:
            seen, rel, h = imitate(c, xp, R, pad, rot(site_xquat[w, c.site]))
            e, r = noise3(r, (.0002 + .0012 * h * h * h) * ns)
            rel = rel + e - wp.vec3(0., 0., .004 * h * h)
            if seen == 1:
                s.frame = s.p + R @ rel
                s.frame_dist = wp.abs(rel[2])
                s.frame_ok = 1

    touching = 0
    if n > 0 and legs >= 2:               # 처음에는 앞 비행의 접촉이 남아 있을 수 있다
        touching = 1
    was = s.state
    s2, acc, on = pilot(s, t, touching, act[w], use_act)
    s = s2
    cmd = wp.vec4()
    if on == 1:
        cmd = flight(c, acc, R, om)
    s.thrust = s.thrust + (cmd - s.thrust) * (DT / MOTOR_LAG)
    for i in range(4):
        ctrl[w, c.act0 + i] = s.thrust[i]
    e, r = noise3(r, c.wind * wp.sqrt(2. * DT) * ns)
    s.gust = s.gust - s.gust * DT + e
    xfrc[w, c.bid] = wp.spatial_vector(s.gust, wp.vec3())
    if s.state == LANDED and was != LANDED:
        s.t_land = t
        s.tilt = wp.degrees(wp.acos(wp.clamp(R[2, 2], -1., 1.)))
        s.impact = wp.length(vel - pad_velocity(c, w, pad, xanchor, xaxis, qvel))
        s.land_off = wp.length(wp.vec2(xp[0] - pad[0], xp[1] - pad[1]))
    s.rng = r
    S[w] = s


@wp.kernel
def after(c: Const, S: wp.array(dtype=State), xpos: wp.array2d(dtype=wp.vec3), xquat: wp.array2d(dtype=wp.quat),
          site_xpos: wp.array2d(dtype=wp.vec3)):
    """Sim.tick에서 mj_step 뒷부분과 Sim.result."""
    w = wp.tid()
    s = S[w]
    if s.done == 1:
        return
    s.n += 1
    t = float(s.n) * DT
    xp = xpos[w, c.bid]
    if not (xp[2] >= .3 and rot(xquat[w, c.bid])[2, 2] >= .3):       # 계산이 터져 NaN이 된 경우도 추락으로 센다
        s.crashed = 1
    over = t >= c.tmax - 1e-4
    if s.t_land >= 0.:
        over = t > s.t_land + c.hold + 1e-4
    if s.crashed == 1 or over:
        s.done = 1
        rel = xp - site_xpos[w, c.site]
        s.off = wp.length(wp.vec2(rel[0], rel[1]))
        s.ok = 0
        if s.t_land >= 0. and s.crashed == 0 and s.off < .15 and wp.abs(rel[2] + LEG_Z) < .03:
            s.ok = 1
    S[w] = s


@wp.kernel
def reset_worlds(c: Const, S: wp.array(dtype=State), every: int, kind_w: wp.array(dtype=int), speed_w: wp.array(dtype=float),
                 vmax_random: float, vmax_circle: float,
                 qpos: wp.array2d(dtype=float), qvel: wp.array2d(dtype=float), warm: wp.array2d(dtype=float),
                 ctrl: wp.array2d(dtype=float), xfrc: wp.array2d(dtype=wp.spatial_vector),
                 xpos: wp.array2d(dtype=wp.vec3), xquat: wp.array2d(dtype=wp.quat),
                 site_xpos: wp.array2d(dtype=wp.vec3), site_xquat: wp.array2d(dtype=wp.quat)):
    """Sim.reset. every=0이면 끝난 것만 새로 시작한다. kind_w가 음수면 train.Env처럼 조건을 무작위로 고른다."""
    w = wp.tid()
    if every == 0 and S[w].done == 0:
        return
    r = S[w].rng
    s = State()
    s.kind = kind_w[w]
    s.speed = speed_w[w]
    if s.kind < 0:
        u = wp.randf(r)
        z = wp.randf(r)
        if u < .75:
            s.kind = 3
            s.speed = .4 + (vmax_random - .4) * z
        elif u < .95:
            s.kind = 2
            s.speed = .3 + (vmax_circle - .3) * z
        else:
            s.kind = 0
            s.speed = 0.
    e, r = uni3(r, wp.vec3(-.08, -.18, -.12), wp.vec3(.08, .18, .08))
    s.c = HOME + e
    e, r = uni3(r, wp.vec3(), wp.vec3(wp.TAU, wp.TAU, wp.TAU))
    s.ph = e
    if s.kind == 3:
        e, r = uni3(r, wp.vec3(.6, .6, .6), wp.vec3(1.4, 1.4, 1.4))
        top = float(0.)
        for i in range(6000):
            _p, vv = raw(e, s.ph, float(i) * (60. / 5999.))
            top = wp.max(top, wp.length(vv))
        s.w = e * (s.speed / top)
    ang = wp.randf(r, -wp.PI, wp.PI)
    rad = wp.randf(r, 1.5, 2.5)
    z0 = wp.randf(r, 1.8, 2.6)
    start = wp.vec3(rad * wp.cos(ang) + .5, rad * wp.sin(ang), z0)
    e, r = uni3(r, wp.vec3(-.3, -.3, -.15), wp.vec3(.3, .3, .15))
    s.bias = e
    s.rng = r
    s.arm_q = c.q_home
    s.p = start + s.bias
    s.up = wp.vec3(0., 0., 1.)
    s.P = wp.diag(wp.vec4(4., 1., 1., 4.))
    s.h = HOVER
    s.last_seen = -9.
    s.t_gate = -1.
    s.calmest = 9.
    s.t_land = -1.
    s.thrust = wp.vec4(1., 1., 1., 1.) * (c.mass * G / 4.)
    S[w] = s
    for i in range(6):
        qpos[w, i] = c.q_home[i]
        ctrl[w, i] = c.q_home[i]
    for i in range(3):
        qpos[w, c.q0 + i] = start[i]
        qpos[w, c.q0 + 4 + i] = 0.
    qpos[w, c.q0 + 3] = 1.
    for i in range(12):
        qvel[w, i] = 0.
        warm[w, i] = 0.
    for i in range(4):
        ctrl[w, c.act0 + i] = 0.
    xfrc[w, c.bid] = wp.spatial_vector()
    xpos[w, c.bid] = start                # 첫 tick은 mj_forward 뒤의 값을 읽으므로 직접 써 둔다
    xquat[w, c.bid] = wp.quat(1., 0., 0., 0.)
    site_xpos[w, c.site] = c.home_p
    site_xquat[w, c.site] = c.home_q


@wp.kernel
def observe(c: Const, S: wp.array(dtype=State), xpos: wp.array2d(dtype=wp.vec3), qvel: wp.array2d(dtype=float),
            site_xpos: wp.array2d(dtype=wp.vec3), obs: wp.array2d(dtype=float), extra: wp.array2d(dtype=float),
            active: wp.array(dtype=int)):
    """policy.observe와 같은 25개. extra는 가치 함수에만 준다."""
    w = wp.tid()
    s = S[w]
    x = s.x
    t = float(s.n) * DT
    o = vec_obs()
    o[0] = (x[0, 0] - s.p[0]) / .15
    o[1] = (x[0, 1] - s.p[1]) / .15
    o[2] = (s.p[2] + LEG_Z - x[0, 2]) / .4
    o[3] = s.h / .4
    for i in range(3):
        o[4 + i] = (x[1, i] - s.v[i]) / .4
        o[7 + i] = x[1, i] / .6
        o[10 + i] = x[2, i] / 3.
    for i in range(2):
        o[13 + i] = x[3, i] / 10.
        o[15 + i] = s.up[i] / .25
        o[17 + i] = s.I[i] / .2
    o[19] = wp.min(t - s.last_seen, 1.)
    o[20] = float(s.state == DESCEND)
    o[21] = float(s.commit)
    o[22] = float(s.t_gate >= 0.)
    o[23] = float(wp.min(s.aborts, 4)) / 4.
    o[24] = t / c.tmax
    for i in range(OBS):
        obs[w, i] = wp.clamp(o[i], -5., 5.)
    rel = xpos[w, c.bid] - site_xpos[w, c.site]
    for i in range(3):
        extra[w, i] = wp.clamp(rel[i] / .3, -5., 5.)
        extra[w, 3 + i] = wp.clamp(qvel[w, c.v0 + i], -5., 5.)
    extra[w, 6] = float(s.state == APPROACH)
    extra[w, 7] = float(s.state == LANDED)
    extra[w, 8] = s.speed
    active[w] = int((s.state == ALIGN or s.state == DESCEND) and s.done == 0)


@wp.kernel
def score(c: Const, S: wp.array(dtype=State), xpos: wp.array2d(dtype=wp.vec3), site_xpos: wp.array2d(dtype=wp.vec3),
          rew: wp.array(dtype=float), done: wp.array(dtype=int), info: wp.array2d(dtype=float)):
    """train.Env.step의 보상(행동 크기 벌점은 학습 코드에서 뺀다)."""
    w = wp.tid()
    s = S[w]
    r = 0.
    if s.done == 1:
        r = -s.phi
        if s.ok == 1:
            r += 2. - 4. * s.off - .5 * s.impact - .01 * s.tilt
        elif s.crashed == 1 or s.t_land >= 0.:
            r -= 1.
        else:
            r -= .5
    elif s.state == ALIGN or s.state == DESCEND:
        e = xpos[w, c.bid] - site_xpos[w, c.site]
        phi = -wp.min(wp.length(wp.vec2(e[0], e[1])), 1.) - .5 * wp.clamp(e[2] + LEG_Z, 0., 1.3)
        if s.begun == 1:
            r = GAMMA * phi - s.phi
        s.phi = phi
        s.begun = 1
        S[w] = s
    rew[w] = r
    done[w] = s.done
    info[w, 0] = float(s.kind)
    info[w, 1] = s.speed
    info[w, 2] = float(s.ok)
    info[w, 3] = float(s.crashed)
    info[w, 4] = float(s.t_land < 0.)


class GpuSim:
    """nworld개를 한꺼번에 돌린다. 값은 torch 텐서(obs, extra, active, rew, done, info, act)로 복사 없이 주고받는다."""
    def __init__(self, nworld, seed=0, tmax=20., hold=4., wind=.3, noise=1., use_act=True, vmax_random=1.1, vmax_circle=.9,
                 device="cuda:0"):
        wp.init()
        cpu = Sim(tmax=tmax, hold=hold, wind=wind, fast=True)
        cpu.reset()
        m, d, fly = cpu.m, cpu.d, cpu.fly
        self.cpu, self.nworld, self.device, self.use_act = cpu, nworld, device, int(use_act)
        self.vmax = float(vmax_random), float(vmax_circle)
        with wp.ScopedDevice(device):
            self.m = mjw.put_model(m)
            self.d = mjw.put_data(m, d, nworld=nworld, nconmax=24, njmax=128)
            self.c = self._const(m, d, fly, cpu, wind, noise, tmax, hold)
            self.S = wp.zeros(nworld, dtype=State)
            z = lambda shape, dtype: wp.zeros(shape, dtype=dtype)
            self.touch = z((nworld, 4), int)
            self.act_, self.kind, self.speed = z(nworld, wp.vec3), wp.full(nworld, -1, dtype=int), z(nworld, float)
            self.obs_, self.extra_ = z((nworld, OBS), float), z((nworld, CRITIC_EXTRA), float)
            self.active_, self.rew_, self.done_, self.info_ = z(nworld, int), z(nworld, float), z(nworld, int), z((nworld, 5), float)
        for k in ("act", "obs", "extra", "active", "rew", "done", "info"):
            setattr(self, k, wp.to_torch(getattr(self, k + "_")))
        s = self.S.numpy()
        s["rng"] = np.random.default_rng(seed).integers(1, 2**32, nworld, dtype=np.uint32)
        self.S.assign(s)
        self.graphs = {}

    def _const(self, m, d, fly, cpu, wind, noise, tmax, hold):
        c = Const()
        arms = [m.jnt_bodyid[i] for i in range(6)]
        assert all(m.jnt_pos[i] @ m.jnt_pos[i] == 0 for i in range(6)) and m.nv == 12
        def mat(q):
            R = np.zeros(9); mujoco.mju_quat2Mat(R, q); return R.reshape(3, 3)
        c.body_p = wp.array(m.body_pos[arms], dtype=wp.vec3)
        c.body_R = wp.array(np.array([mat(m.body_quat[b]) for b in arms]), dtype=wp.mat33)
        c.axis = wp.array(m.jnt_axis[:6], dtype=wp.vec3)
        c.corners = wp.array(D.CORNERS.reshape(-1, 3), dtype=wp.vec3)
        c.legs = wp.array(sorted(cpu.legs), dtype=int)
        base, tip, site = m.body_parentid[arms[0]], arms[-1], cpu.arm.site
        c.base_p, c.base_R = wp.vec3(*d.xpos[base]), wp.mat33(*d.xmat[base])
        Rt = d.xmat[tip].reshape(3, 3)
        c.site_p = wp.vec3(*(Rt.T @ (d.site_xpos[site] - d.xpos[tip])))
        c.site_R = wp.mat33(*(Rt.T @ d.site_xmat[site].reshape(3, 3)).ravel())
        c.q_home, c.home_p = vec6(*cpu.arm.q), wp.vec3(*d.site_xpos[site])
        q = np.zeros(4); mujoco.mju_mat2Quat(q, d.site_xmat[site]); c.home_q = wp.quat(*q)
        c.mass, c.J, c.Ainv = float(fly.mass), wp.mat33(*fly.J.ravel()), wp.mat44(*fly.Ainv.ravel())
        c.bid, c.site, c.padg, c.q0, c.v0 = int(cpu.bid), int(site), int(cpu.padg), int(cpu.q0), int(cpu.v0)
        c.act0 = int(fly.act[0])
        assert fly.act == list(range(c.act0, c.act0 + 4))
        c.wind, c.noise, c.tmax, c.hold = float(wind), float(noise), float(tmax), float(hold)
        return c

    # 커널 호출을 한 번 녹화해 두고 되풀이하면 파이썬이 끼어드는 시간이 사라진다
    def _play(self, name, fn):
        if name not in self.graphs:
            with wp.ScopedCapture(self.device) as cap:
                fn()
            self.graphs[name] = cap.graph
        wp.capture_launch(self.graphs[name])

    def _tick(self):
        d, c, n = self.d, self.c, self.nworld
        wp.launch(find_legs, d.contact.geom.shape[0], [c, d.nacon, d.contact.geom, d.contact.worldid, self.touch], device=self.device)
        wp.launch(before, n, [c, self.S, self.act_, self.use_act, self.touch, d.xpos, d.xquat, d.qvel, d.site_xpos, d.site_xquat,
                              d.xanchor, d.xaxis, d.ctrl, d.xfrc_applied], device=self.device)
        mjw.step(self.m, d)
        wp.launch(after, n, [c, self.S, d.xpos, d.xquat, d.site_xpos], device=self.device)

    def _reset(self, every):
        d = self.d
        wp.launch(reset_worlds, self.nworld, [self.c, self.S, every, self.kind, self.speed, *self.vmax, d.qpos, d.qvel,
                  d.qacc_warmstart, d.ctrl, d.xfrc_applied, d.xpos, d.xquat, d.site_xpos, d.site_xquat], device=self.device)

    def _observe(self):
        d = self.d
        wp.launch(observe, self.nworld, [self.c, self.S, d.xpos, d.qvel, d.site_xpos, self.obs_, self.extra_, self.active_], device=self.device)

    def _score(self):
        d = self.d
        wp.launch(score, self.nworld, [self.c, self.S, d.xpos, d.site_xpos, self.rew_, self.done_, self.info_], device=self.device)

    def tick(self):
        """물리 한 단계(2ms)."""
        self._play("tick", self._tick)

    def reset(self, kind=None, speed=0.):
        """전부 새로 시작한다. kind를 주면 모두 그 움직임으로, 안 주면 학습용으로 섞는다."""
        if kind is not None:
            self.kind.fill_(KINDS.index(kind)); self.speed.fill_(speed)
        self._reset(1); self._observe(); self._score()
        return self.obs

    def step(self):
        """self.act(실제 단위)로 20ms 날고, 보상을 계산하고, 끝난 비행은 새로 시작한다."""
        def go():
            for _ in range(POLICY_EVERY):
                self._tick()
            self._score(); self._reset(0); self._observe()
        self._play("step", go)

    def fly(self):
        """step과 같지만 끝난 비행을 그대로 둔다(성능 시험용)."""
        def go():
            for _ in range(POLICY_EVERY):
                self._tick()
            self._observe()
        self._play("fly", go)

    def states(self):
        return self.S.numpy()
