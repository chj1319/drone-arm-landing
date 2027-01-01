"""착륙 시뮬레이션 수천 개를 GPU에서 동시에 돌린다(학습용).

물리는 MuJoCo Warp가 계산하고, 팔·드론 제어기는 arm.py, drone.py, sim.py(fast=True)를 Warp 커널로 옮긴 것이다.
제어기를 고치면 이쪽도 같이 고치고 `python check_gpu.py`로 두 쪽이 같은지 확인한다.
"""
import mujoco
import numpy as np
import warp as wp
wp.config.log_level = wp.LOG_WARNING               # 커널을 불러올 때마다 나오는 안내를 끈다
import mujoco_warp as mjw
import hardware as H
import drone as D
from arm import HOME as HOME_, LAG as ARM_LAG_, N, Catch
from policy import LIMIT as LIMIT_, OBS, OBS_ARM
from scene import PAD_HALF, build
from hardware import L
from sim import LINK_DELAY, LINK_DT, MAX_OFF, MAX_SIDE, MAX_SINK, MAX_SLIP, MAX_TILT, POLICY_EVERY, Sim

wp.set_module_options({"enable_backward": False})      # 미분은 쓰지 않는다. 끄면 컴파일이 훨씬 빠르다
DT = .002
CAM_N, LINK_N = round(H.CAM_DT / DT), round(LINK_DT / DT)
# 팔의 보고는 보내는 주기와 지연이 같아서 한 칸만 둔다. 웹캠 화면과 명령은 지연이 매번 달라 여러 칸을 돌려 쓴다
assert round(LINK_DELAY / DT) == LINK_N == POLICY_EVERY
SHOTS, ORDERS, PAST, TELE = 14, 4, D.PAST, D.TELE
assert H.CAM_LATE[1] + H.CAM_JIT + D.PC_DT < SHOTS * H.CAM_DT and H.WIFI_LATE[1] + H.WIFI_JIT < (ORDERS - 1) * D.PC_DT
KINDS = ["static", "line", "circle", "random"]
APPROACH, ALIGN, DESCEND, LANDED = 0, 1, 2, 3     # drone.Pilot의 접근, 정렬, 하강, 착지
CRITIC_EXTRA = 26                                 # 학습할 때 가치 함수에만 보여 주는 진짜 상태
GAMMA = .995

vecq = wp.types.vector(length=N, dtype=float)
vec_obs = wp.types.vector(length=OBS + OBS_ARM, dtype=float)
vec_act = wp.types.vector(length=6, dtype=float)
matq = wp.types.matrix(shape=(5, 5), dtype=float)
mat56 = wp.types.matrix(shape=(N, 6), dtype=float)
mat43 = wp.types.matrix(shape=(4, 3), dtype=float)
vec_shot = wp.types.vector(length=SHOTS, dtype=float)
mat_shot = wp.types.matrix(shape=(SHOTS, 3), dtype=float)
mat_us = wp.types.matrix(shape=(TELE + 1, 3), dtype=float)
mat_past = wp.types.matrix(shape=(PAST, 3), dtype=float)
HOME = wp.vec3(*HOME_)
P_ = D.Pilot
BLIND = P_.BLIND
HOVER, GATE, CALM, WAIT, CALM_MAX = P_.HOVER, P_.GATE, P_.CALM, P_.WAIT, P_.CALM_MAX
TRIM, TRIM_MAX = D.TRIM, D.TRIM_MAX
G, FOCAL, ARM_LAG, PC_DT = D.G, float(D.F), ARM_LAG_, D.PC_DT
TOUCH, FADE, EASE, GROW, HIDE, LOST, CUT, FALL = P_.TOUCH, P_.FADE, P_.EASE, P_.GROW, P_.HIDE, P_.LOST, P_.CUT, P_.FALL
UP_G, GAINS = wp.vec3(0., 0., D.G), len(D.SELF_K)
CAM_X, CAM_Y = H.CAM_W / 2., H.CAM_H / 2.
SYNC, ATT_NOISE = H.ATT_SYNC, float(np.radians(H.ATT_NOISE))
CAM_LATE0, CAM_LATE1, CAM_JIT, CAM_MISS, LATE_ERR = *H.CAM_LATE, H.CAM_JIT, H.CAM_MISS, H.LATE_ERR
STAMP = float(H.CAM_STAMP)
WIFI_LATE0, WIFI_LATE1, WIFI_JIT, WIFI_MISS = *H.WIFI_LATE, H.WIFI_JIT, H.WIFI_MISS
START0, START1 = wp.vec3(*H.START[0]), wp.vec3(*H.START[1])
KP, KV = wp.vec3(*D.KP), wp.vec3(*D.KV)
ACC_LO, ACC_HI, RATE = wp.vec3(*D.ACC_LO), wp.vec3(*D.ACC_HI), wp.vec3(*D.RATE)
TILT, TILT_LOW, SAFE, SAFE_V, SAFE_TILT, SAFE_OFF = P_.TILT, P_.TILT_LOW, P_.SAFE, P_.SAFE_V, P_.SAFE_TILT, P_.SAFE_OFF
QUIT_V, QUIT_TILT, SINK, SINK_LOW = P_.QUIT_V, P_.QUIT_TILT, P_.SINK, P_.SINK_LOW
REACH, C_SPEED, C_ACC, C_LOW, C_HIGH, SHRINK, RAMP = wp.vec3(*Catch.RANGE), Catch.SPEED, Catch.ACC, Catch.LOW, Catch.HIGH, Catch.SHRINK, Catch.RAMP
THRUST_ERR, MOTOR_ERR, LAG_LO, LAG_HI, TILT_ERR, YAW_ERR = H.THRUST_ERR, H.MOTOR_ERR, *H.LAG_ERR, H.TILT_ERR, H.YAW_ERR
BREEZE, GROUND, GROUND_ERR, PAD = H.WIND, H.GROUND, H.GROUND_ERR, PAD_HALF
NMARK = len(D.CORNERS)
CORN = wp.types.matrix(shape=(4 * NMARK, 2), dtype=float)(*map(float, D.CORNERS[..., :2].ravel()))
HOLD_H = -.15 * L
LOW, RATE_HI, RATE_LOW, CLIMB = P_.LOW, P_.RATE, P_.RATE_LOW, P_.CLIMB
SWING, SPREAD, Q_MAX, SERVO_KP = wp.vec3(*H.SWING), wp.vec3(*H.SPREAD), H.SERVO_SPEED, H.SERVO_KP
FLOOR_Z = float(HOME_[2]) - .16
SNAP = 8.                                        # Pilot(link=True)의 PadFilter 값


@wp.struct
class Const:
    """모델에서 한 번만 읽어 오는 값."""
    body_p: wp.array(dtype=wp.vec3)
    body_R: wp.array(dtype=wp.mat33)
    axis: wp.array(dtype=wp.vec3)
    link_m: wp.array(dtype=float)
    link_c: wp.array(dtype=wp.vec3)
    legs: wp.array(dtype=int)
    base_p: wp.vec3
    base_R: wp.mat33
    site_p: wp.vec3
    site_R: wp.mat33
    q_home: vecq
    c_home: vecq
    home_p: wp.vec3
    home_q: wp.quat
    rotors: wp.array(dtype=int)
    helping: int
    vary: float
    bid: int
    site: int
    padg: int
    q0: int
    v0: int
    act0: int
    wind: float
    gain: wp.array2d(dtype=wp.vec3)      # drone.SELF_K
    noise: float
    tmax: float
    hold: float


@wp.struct
class Frame:
    """기체 하나의 설정(hardware.Airframe). 시뮬레이션마다 다를 수 있다."""
    mass: float
    J: wp.mat33
    Ainv: wp.mat44
    fmax: float
    motor_lag: float
    kw: float
    ka: float
    lead: float
    leg: float
    motor_z: float
    cam: float
    rotor: float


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
    arm_q: vecq
    # 센서
    sync: float
    cam_late: float
    wifi_late: float
    guess: float
    mail_p: wp.vec3
    mail_v: wp.vec3
    mail_ok: int
    shot_t: vec_shot            # 화면이 도착하는 시각. 음수면 빈 칸
    shot_rel: mat_shot          # 드론에서 본 패드 위치
    shot_ok: vec_shot
    shot_late: vec_shot         # 화면마다 흔들린 지연
    # PC가 추정한 드론(drone.SelfFilter)
    p: wp.vec3
    v: wp.vec3
    b: wp.vec3
    a: wp.vec3
    u: wp.vec3
    back_p: wp.vec3             # TELE 전의 값(SelfFilter.cp, cv, ca)
    back_v: wp.vec3
    back_a: wp.vec3
    us: mat_us
    ups: mat_us
    old: mat_past
    ready: int
    looks: int                  # 위치를 고친 횟수
    up: wp.vec3
    # 명령
    order_t: wp.vec4
    orders: mat43
    order: wp.vec3
    spin: wp.vec3
    # 칼만 필터
    x: mat43
    P: wp.mat44
    pads: mat_past              # 지난 패드 위치(PadFilter.old)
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
    lim: float
    drop: float
    gust: wp.vec3
    # 기체 설정과 실제가 다른 정도
    power: wp.vec4
    lag: float
    ground: float
    rise: float
    tip: wp.mat33
    breeze: wp.vec3
    # 접촉
    on: int
    rel_v: wp.vec3
    hit: wp.vec3
    spot: wp.vec2
    lean: float
    slip: float
    # 팔의 도움
    co: wp.vec3
    cv: wp.vec3
    mid: wp.vec3
    gain: float
    call: wp.vec3
    call_on: int
    next: wp.vec3
    next_on: int
    low: int
    info_o: wp.vec3
    info_v: wp.vec3
    info_p: wp.vec3
    thrust: wp.vec4
    # 결과
    t_land: float
    crashed: int
    done: int
    stay: int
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
    px, vx = raw_axis(SWING[0], w[0], ph[0], t)
    py, vy = raw_axis(SWING[1], w[1], ph[1], t)
    pz, vz = raw_axis(SWING[2], w[2], ph[2], t)
    return wp.vec3(px, py, pz), wp.vec3(vx, vy, vz)


@wp.func
def path(s: State, t: float):
    p = s.c
    v = wp.vec3()
    A = SWING[1]
    w = s.speed / A
    if s.kind == 1:
        p = s.c + wp.vec3(0., A * wp.sin(w * t + s.ph[0]), 0.)
        v = wp.vec3(0., s.speed * wp.cos(w * t + s.ph[0]), 0.)
    elif s.kind == 2:
        a = w * t + s.ph[0]
        p = s.c + wp.vec3(A * wp.cos(a) * .4, A * wp.sin(a), 0.)
        v = wp.vec3(-A * w * wp.sin(a) * .4, A * w * wp.cos(a), 0.)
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
def solve5(A: matq, b: vecq):
    """대칭 양정부호 5x5 연립방정식(촐레스키)."""
    L = matq()
    y = vecq()
    x = vecq()
    for i in range(5):
        for j in range(i + 1):
            s = A[i, j]
            for k in range(j):
                s -= L[i, k] * L[j, k]
            if i == j:
                L[i, i] = wp.sqrt(wp.max(s, 1e-12))
            else:
                L[i, j] = s / L[j, j]
    for i in range(5):
        s = b[i]
        for k in range(i):
            s -= L[i, k] * y[k]
        y[i] = s / L[i, i]
    for ii in range(5):
        i = 4 - ii
        s = y[i]
        for k in range(i + 1, 5):
            s -= L[k, i] * x[k]
        x[i] = s / L[i, i]
    return x


@wp.func
def arm_track(c: Const, q: vecq, target: wp.vec3, v: wp.vec3):
    """Arm.track: 목표 위치·속도 -> 관절 속도, 무게로 처지는 각도."""
    p = c.base_p
    R = c.base_R
    sag = vecq()
    ax = mat56()                          # 0~2열 관절 위치, 3~5열 관절 축
    for i in range(N):
        p = p + R @ c.body_p[i]
        R = R @ c.body_R[i]
        a = R @ c.axis[i]
        for k in range(3):
            ax[i, k] = p[k]
            ax[i, 3 + k] = a[k]
        R = R @ wp.quat_to_matrix(wp.quat_from_axis_angle(c.axis[i], q[i]))
        com = p + R @ c.link_c[i]           # Arm.sag
        for j in range(i + 1):
            sag[j] += c.link_m[i] * 9.81 * (ax[j, 3] * (com[1] - ax[j, 1]) - ax[j, 4] * (com[0] - ax[j, 0])) / SERVO_KP
    sp = p + R @ c.site_p
    com = p + R @ c.link_c[N]
    for j in range(N):
        sag[j] += c.link_m[N] * 9.81 * (ax[j, 3] * (com[1] - ax[j, 1]) - ax[j, 4] * (com[0] - ax[j, 0])) / SERVO_KP
    S = R @ c.site_R
    J = matq()
    for i in range(N):
        a = wp.vec3(ax[i, 3], ax[i, 4], ax[i, 5])
        l = wp.cross(a, sp - wp.vec3(ax[i, 0], ax[i, 1], ax[i, 2]))
        for k in range(3):
            J[k, i] = l[k]
            if k < 2:
                J[3 + k, i] = a[k]
    ep = target - sp
    er = wp.vec2(S[1, 2], -S[0, 2])
    b = vecq(v[0] + 5. * ep[0], v[1] + 5. * ep[1], v[2] + 5. * ep[2], 5. * er[0], 5. * er[1])
    A = J @ wp.transpose(J)
    for i in range(5):
        A[i, i] = A[i, i] + 1e-4
    dq = wp.transpose(J) @ solve5(A, b)
    for i in range(N):
        dq[i] = wp.clamp(dq[i], -Q_MAX, Q_MAX)
    return dq, sag


# ---------------------------------------------------------------- 드론 (drone.py)
@wp.func
def kf_update(x: mat43, P: wp.mat44, H: wp.vec4, z: wp.vec3, sigma: float):
    PH = P @ H
    k = PH / (wp.dot(H, PH) + sigma * sigma)
    x = x + wp.outer(k, z - wp.transpose(x) @ H)
    P = P - wp.outer(k, wp.transpose(P) @ H)
    return x, P


@wp.func
def in_view(x: wp.vec3, R: wp.mat33, pad: wp.vec3, Rp: wp.mat33, cam: float):
    """Vision.imitate: 마커 하나라도 화면에 온전히 들어오는지."""
    for m in range(NMARK):
        ok = 1
        for k in range(4):
            c = wp.transpose(R) @ (pad + Rp @ wp.vec3(CORN[m * 4 + k, 0], CORN[m * 4 + k, 1], 0.) - x)
            z = -c[2] - cam
            if not (z > .003 and FOCAL * wp.abs(c[0]) < (CAM_X - 4.) * z and FOCAL * wp.abs(c[1]) < (CAM_Y - 4.) * z):
                ok = 0
        if ok == 1:
            return 1
    return 0


@wp.func
def self_see(s: State, z: wp.vec3, since: float, gain: wp.array2d(dtype=wp.vec3)):
    """SelfFilter.see"""
    if s.ready == 0:
        s.ready = 1
        s.p = z
        s.back_p = z
        for n in range(PAST):
            for k in range(3):
                s.old[n, k] = z[k]
        return s
    age = wp.max(since - float(TELE) * PC_DT, 0.)
    i = wp.min(age / PC_DT, float(PAST) - 1.001)
    j = int(i)
    w = i - float(j)
    e = wp.vec3()
    for k in range(3):
        e[k] = z[k] - (s.old[j, k] + w * (s.old[j + 1, k] - s.old[j, k]))
    g0 = gain[s.looks, 0]
    g1 = gain[s.looks, 1]
    g2 = gain[s.looks, 2]
    s.looks = wp.min(s.looks + 1, GAINS - 1)
    for n in range(PAST):
        q = age - float(n) * PC_DT
        if q > 0.:
            for k in range(3):
                s.old[n, k] += (g0[k] + g1[k] * q + .5 * g2[k] * q * q) * e[k]
    s.back_p = wp.vec3(s.old[0, 0], s.old[0, 1], s.old[0, 2])
    s.back_v = s.back_v + wp.cw_mul(g1 + g2 * age, e)
    s.b = s.b + wp.cw_mul(g2, e)
    return s


@wp.func
def self_predict(s: State, lead: float, lag: float):
    """SelfFilter.predict"""
    kh = 1. - wp.exp(-PC_DT / lead)
    k3 = wp.vec3(kh, kh, 1. - wp.exp(-PC_DT / lag))
    for m in range(TELE):
        n = TELE - m
        for k in range(3):
            s.us[n, k] = s.us[n - 1, k]
    for k in range(3):
        s.us[0, k] = s.u[k]
    up = wp.max(s.ups[0, 2], .5)
    p = s.back_p
    v = s.back_v
    az = s.back_a[2]
    push = s.b + wp.vec3(0., 0., s.rise)
    a = wp.vec3(s.ups[0, 0] / up * (G + az), s.ups[0, 1] / up * (G + az), az)
    a = a + wp.cw_mul(k3, wp.vec3(s.us[TELE, 0], s.us[TELE, 1], s.us[TELE, 2]) - a)
    p = p + v * PC_DT + .5 * PC_DT * PC_DT * (a + push)
    v = v + (a + push) * PC_DT
    s.back_p = p
    s.back_v = v
    s.back_a = a
    for m in range(TELE):
        n = TELE - 1 - m
        a = a + wp.cw_mul(k3, wp.vec3(s.us[n, 0], s.us[n, 1], s.us[n, 2]) - a)
        p = p + v * PC_DT + .5 * PC_DT * PC_DT * (a + push)
        v = v + (a + push) * PC_DT
    s.p = p
    s.v = v
    s.a = a
    for m in range(PAST - 1):
        n = PAST - 1 - m
        for k in range(3):
            s.old[n, k] = s.old[n - 1, k]
    for k in range(3):
        s.old[0, k] = s.back_p[k]
    return s


@wp.func
def aim(c: Frame, acc: wp.vec3, tilt: float):
    """Flight.aim: 목표 가속도 -> 추력 벡터."""
    f = c.mass * (clampv(acc, ACC_LO, ACC_HI) + wp.vec3(0., 0., G))
    k = wp.min(1., wp.tan(wp.radians(tilt)) * f[2] / wp.max(wp.sqrt(f[0] * f[0] + f[1] * f[1]), 1e-6))
    return wp.vec3(f[0] * k, f[1] * k, f[2])


@wp.func
def flight(c: Frame, f: wp.vec3, R: wp.mat33, om: wp.vec3, spin: wp.vec3):
    """Flight.__call__: 추력 벡터 -> 모터 추력 4개."""
    z = f / wp.length(f)
    n = wp.sqrt(z[1] * z[1] + z[2] * z[2])
    y = wp.vec3(0., z[2] / n, -z[1] / n)
    M = wp.matrix_from_rows(wp.cross(y, z), y, z) @ R
    eR = .5 * wp.vec3(M[2, 1] - M[1, 2], M[0, 2] - M[2, 0], M[1, 0] - M[0, 1])
    rate = clampv(-c.ka * eR, -RATE, RATE)
    top = wp.vec3(TRIM_MAX, TRIM_MAX, TRIM_MAX)
    spin = clampv(spin + TRIM * c.kw * DT * (rate - om), -top, top)
    tau = c.J @ (c.kw * (rate - om) + spin) + wp.cross(om, c.J @ om)
    A = c.Ainv
    total = wp.min(wp.max(wp.length(f), .3 * c.mass * G), 3.4 * c.fmax)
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
                r = c.fmax - lift[j]
            room = wp.min(room, r / wp.max(wp.abs(part[j]), 1e-9))
        lift = lift + part * room
    for j in range(4):
        lift[j] = wp.clamp(lift[j], 0., c.fmax)
    return lift, spin


@wp.func
def pilot(s: State, leg: float, lead: float, t: float, tilt: float, act: vec_act, use_act: int):
    """Pilot.step. (바뀐 상태, 목표 가속도, 모터를 켤지)"""
    dt = PC_DT
    x = s.x
    pad = wp.vec3(x[0, 0], x[0, 1], x[0, 2])
    vpad = wp.vec3(x[1, 0], x[1, 1], x[1, 2])
    apad = wp.vec3(x[2, 0], x[2, 1], x[2, 2])
    jpad = wp.vec3(x[3, 0], x[3, 1], x[3, 2])
    p = s.p
    v = s.v
    foot = p[2] - leg - pad[2]
    off = wp.length(wp.vec2(pad[0] - p[0], pad[1] - p[1]))
    dv = wp.length(wp.vec2(vpad[0] - v[0], vpad[1] - v[1]))
    a_now = wp.length(wp.vec2(apad[0], apad[1]))
    seen = t - s.last_seen < .3
    if s.state == LANDED:
        return s, wp.vec3(), 0
    vz = 0.
    h0 = s.h
    r_off = .08 * L
    r_dv = .12
    r_wait = .5
    r_near = .4 * L
    if use_act == 1:
        r_off = .15 * L
        r_dv = .3
        r_wait = .1
        r_near = .6 * L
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
        s.h += wp.clamp(HOVER - s.h, -RATE_HI * dt, RATE_HI * dt)
        if (not seen) and t - s.last_seen > 1.5:
            s.state = APPROACH
            s.t_state = t
        elif seen and off < r_off and dv < r_dv and t - s.t_state > r_wait:
            s.state = DESCEND
            s.t_state = t
    elif s.state == DESCEND:
        cone = .07 * L + .12 * wp.max(foot, 0.)
        lost = t - s.last_seen > HIDE and foot > .12 * L      # 통신이 있을 때만 다룬다
        rough = foot < .8 * SAFE and (dv > QUIT_V or tilt > QUIT_TILT)
        if s.drop >= 0.:
            if t - s.drop > FADE - 1e-4:
                s.state = LANDED
                s.t_state = t
                return s, wp.vec3(), 0
        elif lost or off > 2. * cone or rough:
            s.aborts += 1
            s.state = ALIGN
            s.t_state = t
        elif off < cone or foot < .12 * L:
            if s.commit == 0 and s.h <= GATE:
                if s.t_gate < 0.:
                    s.t_gate = t
                soon = wp.max(a_now, wp.length(wp.vec2(apad[0] + .25 * jpad[0], apad[1] + .25 * jpad[1])))
                s.calmest = wp.min(s.calmest, soon)
                limit = CALM
                if t - s.t_gate > WAIT:
                    limit = wp.min(wp.max(CALM, 1.15 * s.calmest), CALM_MAX)
                if off < .06 * L and soon < limit:
                    s.commit = 1
                    if soon >= CALM:
                        s.late = 1
            if s.commit == 1 or s.h > GATE:
                rate = RATE_LOW
                if s.h > .5 * L or (s.commit == 1 and a_now > .8):
                    rate = RATE_HI
                s.h = wp.max(s.h - rate * dt, HOLD_H)
                vz = -rate
            if (s.commit == 1 or off < SAFE_OFF) and foot < TOUCH and dv < QUIT_V:
                s.drop = t
    if use_act == 1 and s.state != APPROACH:
        s.h = wp.min(wp.max(s.h - act[2] * dt, wp.min(HOLD_H, s.h)), wp.max(HOVER, s.h))
        vz -= act[2]
    if s.state != APPROACH:
        sink = SINK
        if foot < LOW:
            sink = SINK_LOW
        s.h = wp.max(s.h, h0 - sink * dt)
        vz = wp.max(vz, -sink)
        flr = -1.
        if use_act == 1:
            flr = wp.min(2.5 * (off - .17 * L), HOVER)
        if s.drop < 0. and (dv > SAFE_V or tilt > SAFE_TILT or off > SAFE_OFF):
            flr = wp.max(flr, SAFE)
        if s.h < flr:
            vz = wp.min(.8 * CLIMB, (flr - s.h) / .1)
            s.h = wp.min(h0 + CLIMB * dt, flr)
    if s.state != DESCEND and foot < .5 * HOVER and t - s.last_seen > BLIND:
        s.h = wp.max(s.h, wp.min(h0 + CLIMB * dt, HOVER))
        vz = wp.max(vz, CLIMB)
    s.lim = TILT_LOW + (TILT - TILT_LOW) * wp.clamp((foot / L - .2) / .4, 0., 1.)
    e = pad + wp.vec3(0., 0., s.h + leg) - p
    ep = clampv(e, wp.vec3(-.4, -.4, -.4), wp.vec3(.4, .4, .4))
    near = 1.
    if s.state == APPROACH:
        near = wp.clamp(1.5 - off / (.6 * L), 0., 1.)
    ev = near * vpad + wp.vec3(0., 0., vz) - v
    if s.state != APPROACH and wp.length(ep) < .3:
        s.I = clampv(s.I + ep * dt, wp.vec3(-.4, -.4, -.4), wp.vec3(.4, .4, .4))
    ff = clampv(apad, wp.vec3(-7., -7., -7.), wp.vec3(7., 7., 7.)) + clampv(jpad, wp.vec3(-30., -30., -30.), wp.vec3(30., 30., 30.)) * lead
    if s.state == APPROACH:
        ep = ep * wp.min(1., .35 / wp.max(wp.length(ep), 1e-6))
        ev = clampv(ev, wp.vec3(-.8, -.8, -.8), wp.vec3(.8, .8, .8))
    acc = wp.cw_mul(KP, ep) + wp.cw_mul(KV, ev) + 3. * s.I + near * ff
    if s.commit == 1 and foot < .09 * L:
        cap = 1.2 + 60. * wp.max(off / L - .06, 0.)
        k = wp.min(1., cap / wp.max(wp.length(wp.vec2(acc[0], acc[1])), 1e-6))
        acc = wp.vec3(acc[0] * k, acc[1] * k, acc[2])
    if use_act == 1 and s.state != APPROACH:
        acc = acc + wp.vec3(act[0], act[1], 0.)
    if s.drop >= 0.:
        acc = wp.vec3(acc[0], acc[1], -s.b[2] - EASE - GROW * (t - s.drop))
    return s, acc, 1


@wp.func
def catch_step(s: State, p: wp.vec3, v: wp.vec3, t: float, dt: float):
    """Sim.move_arm에서 팔이 돕는 부분과 Catch. (바뀐 상태)"""
    s.mid = s.mid + (p - s.mid) * dt
    on = s.call_on == 1
    if s.t_land >= 0.:
        on = t < s.t_land + .8
    step = -dt
    if on:
        step = dt
    s.gain = wp.clamp(s.gain + step / RAMP, 0., 1.)
    k = SHRINK * s.gain
    want = -k * v + 5. * (-k * (p - s.mid) - s.co)
    if s.t_land < 0. and on:
        want = want + s.call
    for i in range(3):
        sg = wp.sign(want[i])
        if want[i] == 0.:
            sg = 0.
        room = wp.sqrt(2. * C_ACC * wp.max(REACH[i] - sg * s.co[i], 0.))
        w = sg * wp.min(wp.min(wp.abs(want[i]), C_SPEED), room)
        nv = s.cv[i] + wp.clamp(w - s.cv[i], -C_ACC * dt, C_ACC * dt)
        o = wp.clamp(s.co[i] + nv * dt, -REACH[i], REACH[i])
        s.cv[i] = (o - s.co[i]) / dt
        s.co[i] = o
    return s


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
    for i in range(N):
        v += wp.cross(xaxis[w, i], pad - xanchor[w, i]) * qvel[w, i]
    return v


@wp.kernel
def sense(c: Const, F: wp.array(dtype=Frame), S: wp.array(dtype=State), xquat: wp.array2d(dtype=wp.quat)):
    """Sim.sense"""
    w = wp.tid()
    s = S[w]
    if s.done == 1:
        return
    t = float(s.n) * DT
    if s.mail_ok == 1:
        s.mail_ok = 0
        d = LINK_DELAY
        x1, P1 = kf_update(s.x, s.P, wp.vec4(1., -d, d * d / 2., -d * d * d / 6.), s.mail_p, .005)
        s.x = x1
        s.P = P1
        x2, P2 = kf_update(s.x, s.P, wp.vec4(0., 1., -d, d * d / 2.), s.mail_v, .02)
        s.x = x2
        s.P = P2
    first = s.n / CAM_N + 1
    for m in range(SHOTS):                # 먼저 찍은 화면부터
        i = (first + m) % SHOTS
        if s.shot_t[i] >= 0. and s.shot_t[i] <= t + 1e-5:
            d = t - s.shot_t[i] + s.guess + STAMP * (s.shot_late[i] - .5 * CAM_JIT)
            ok = int(s.shot_ok[i])
            s.shot_t[i] = -1.
            if ok == 1:                   # 그때의 패드 위치에서 거꾸로 센 드론의 위치
                q = wp.clamp(d / PC_DT, 0., float(PAST) - 1.001)
                j = int(q)
                q = q - float(j)
                was = wp.vec3()
                for k in range(3):        # PadFilter.ago
                    was[k] = s.pads[j, k] + q * (s.pads[j + 1, k] - s.pads[j, k])
                s2 = self_see(s, was - wp.vec3(s.shot_rel[i, 0], s.shot_rel[i, 1], s.shot_rel[i, 2]), d, c.gain)
                s = s2
                s.last_seen = t
    dt = PC_DT
    A = wp.mat44(1., dt, dt * dt / 2., dt * dt * dt / 6., 0., 1., dt, dt * dt / 2., 0., 0., 1., dt, 0., 0., 0., 1. - .5 * dt)
    s.x = A @ s.x
    P = A @ s.P @ wp.transpose(A)
    P[3, 3] = P[3, 3] + SNAP * SNAP * dt
    s.P = P
    for m in range(PAST):
        i = PAST - 1 - m
        for k in range(3):
            if i == 0 or s.n < 10 * POLICY_EVERY:
                s.pads[i, k] = s.x[0, k]
            else:
                s.pads[i, k] = s.pads[i - 1, k]
    r = s.rng
    e, r = noise3(r, ATT_NOISE * c.noise)
    s.rng = r
    up = s.tip @ (rot(xquat[w, c.bid]) @ wp.vec3(0., 0., 1.)) + e
    for n in range(TELE):
        for k in range(3):
            s.ups[n, k] = s.ups[n + 1, k]
    for k in range(3):
        s.ups[TELE, k] = up[k]
    if s.state != LANDED:
        s.rise = 0.
        if s.ready == 1 and wp.length(wp.vec2(s.p[0] - s.x[0, 0], s.p[1] - s.x[0, 1])) < PAD:       # drone.ground_rise
            z = wp.max(s.p[2] - s.x[0, 2] + F[w].motor_z, .5 * F[w].rotor)
            s.rise = G * GROUND * (F[w].rotor / (4. * z)) * (F[w].rotor / (4. * z))
        s3 = self_predict(s, F[w].lead, F[w].motor_lag)
        s = s3
    s.up = wp.normalize(s.a + UP_G)
    S[w] = s


@wp.kernel
def think(c: Const, F: wp.array(dtype=Frame), S: wp.array(dtype=State), act: wp.array(dtype=vec_act), use_act: int):
    """Sim.ask_arm과 Sim.think"""
    w = wp.tid()
    s = S[w]
    f = F[w]
    if s.done == 1:
        return
    r = s.rng
    t = float(s.n) * DT
    a = act[w]
    if c.helping == 1:                    # 요청은 20ms(정책 한 번) 뒤에 도착한다
        s.call = s.next
        s.call_on = s.next_on
        top = C_LOW
        if s.low == 1:
            top = C_HIGH
        s.low = int((s.state == ALIGN or s.state == DESCEND) and s.p[2] - s.x[0, 2] - f.leg < top)
        s.next_on = s.low
        s.next = wp.vec3(a[3], a[4], a[5])
    on = 1
    acc = wp.vec3()
    if s.ready == 1 and t - s.last_seen > LOST and s.state != LANDED and s.drop < 0.:
        acc = wp.vec3(0., 0., -FALL)
        on = int(t - s.last_seen < CUT)
    elif s.ready == 1:
        s2, acc2, on2 = pilot(s, f.leg, f.lead, t, wp.degrees(wp.acos(wp.clamp(s.up[2], -1., 1.))), a, use_act)
        s = s2
        acc = acc2 - wp.vec3(0., 0., s.rise)
        on = on2
    go = wp.vec3()
    if on == 1:
        go = aim(f, acc, s.lim)
    s.u = go / f.mass - UP_G
    late = s.wifi_late + c.noise * wp.randf(r) * WIFI_JIT
    if on == 0 or c.noise * wp.randf(r, 0., 1.) >= WIFI_MISS or c.noise == 0.:
        i = (s.n / POLICY_EVERY) % ORDERS
        s.order_t[i] = t + late
        for k in range(3):
            s.orders[i, k] = go[k]
    if s.state == LANDED and s.t_land < 0.:
        s.t_land = t
    s.rng = r
    S[w] = s


@wp.kernel
def before(c: Const, F: wp.array(dtype=Frame), S: wp.array(dtype=State), touch: wp.array2d(dtype=int),
           xpos: wp.array2d(dtype=wp.vec3), xquat: wp.array2d(dtype=wp.quat), qvel: wp.array2d(dtype=float),
           site_xpos: wp.array2d(dtype=wp.vec3), site_xquat: wp.array2d(dtype=wp.quat),
           xanchor: wp.array2d(dtype=wp.vec3), xaxis: wp.array2d(dtype=wp.vec3),
           ctrl: wp.array2d(dtype=float), xfrc: wp.array2d(dtype=wp.spatial_vector)):
    """Sim.tick에서 mj_step 앞부분."""
    w = wp.tid()
    s = S[w]
    f = F[w]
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
        if c.helping == 1:
            s3 = catch_step(s, tp, tv, t, 5. * DT)
            s = s3
            tp = tp + s.co
            tv = tv + s.cv
        dq, sag = arm_track(c, s.arm_q, tp, tv)
        s.arm_q = s.arm_q + dq * (5. * DT)
        for i in range(N):
            ctrl[w, i] = s.arm_q[i] + ARM_LAG * dq[i] + sag[i]
    xp = xpos[w, c.bid]
    T = rot(xquat[w, c.bid])
    vel = wp.vec3(qvel[w, c.v0], qvel[w, c.v0 + 1], qvel[w, c.v0 + 2])
    pad = site_xpos[w, c.site]

    if n % LINK_N == 0:
        e, r = noise3(r, .003 * ns)
        s.mail_p = pad + e
        e, r = noise3(r, .01 * ns)
        s.mail_v = pad_velocity(c, w, pad, xanchor, xaxis, qvel) + e
        s.mail_ok = 1
    if n % CAM_N == 0 and s.state != LANDED:
        i = (n / CAM_N) % SHOTS
        x = wp.transpose(T) @ (pad - xp)
        z = wp.max(-x[2] - f.cam, 0.)
        e, r = noise3(r, ns)              # Vision.sigma
        x = x + wp.cw_mul(e, wp.vec3(.0004 + .0022 * z, .0004 + .0022 * z, .001 + .018 * z * z))
        turn = wp.vec3(qvel[w, c.v0 + 3], qvel[w, c.v0 + 4], qvel[w, c.v0 + 5]) * s.sync
        x = s.tip @ (T @ (wp.quat_to_matrix(wp.quat_from_axis_angle(wp.normalize(turn + wp.vec3(0., 0., 1e-9)), wp.length(turn))) @ x))
        s.shot_late[i] = ns * wp.randf(r) * CAM_JIT
        s.shot_t[i] = t + s.cam_late + s.shot_late[i]
        if ns > 0. and wp.randf(r) < CAM_MISS:
            s.shot_t[i] = -1.
        s.shot_ok[i] = float(in_view(xp, T, pad, rot(site_xquat[w, c.site]), f.cam))
        for k in range(3):
            s.shot_rel[i, k] = x[k]

    # Sim.feel. 처음에는 앞 비행의 접촉이 남아 있을 수 있다
    touching = int(n > 0 and legs >= 1)
    lean = wp.degrees(wp.acos(wp.clamp(T[2, 2], -1., 1.)))
    if touching == 1 and s.on == 0:
        s.hit = wp.max(s.hit, wp.vec3(wp.abs(s.rel_v[2]), wp.length(wp.vec2(s.rel_v[0], s.rel_v[1])), lean))
        if s.t_land < 0.:
            s.spot = wp.vec2(xp[0] - pad[0], xp[1] - pad[1])
    s.on = touching
    s.rel_v = vel - pad_velocity(c, w, pad, xanchor, xaxis, qvel)
    if xp[2] - pad[2] < 1.5 * L:
        s.lean = wp.max(s.lean, lean)
    came = -1.
    for i in range(ORDERS):
        if s.order_t[i] >= 0. and s.order_t[i] <= t + 1e-5:
            if s.order_t[i] > came:
                came = s.order_t[i]
                s.order = wp.vec3(s.orders[i, 0], s.orders[i, 1], s.orders[i, 2])
            s.order_t[i] = -1.
    e, r = noise3(r, .01 * ns)
    cmd = wp.vec4()
    if s.order[2] > 0.:
        cmd2, spin = flight(f, s.order, s.tip @ T, wp.vec3(qvel[w, c.v0 + 3], qvel[w, c.v0 + 4], qvel[w, c.v0 + 5]) + e, s.spin)
        cmd = cmd2
        s.spin = spin
    s.thrust = s.thrust + (cmd - s.thrust) * (DT / s.lag)
    for i in range(4):                    # Sim.lift
        d3 = wp.transpose(rot(site_xquat[w, c.site])) @ (site_xpos[w, c.rotors[i]] - pad)
        over = wp.clamp((PAD + f.rotor - wp.abs(d3[0])) / (2. * f.rotor), 0., 1.) * wp.clamp((PAD + f.rotor - wp.abs(d3[1])) / (2. * f.rotor), 0., 1.)
        if d3[2] <= 0.:
            over = 0.
        near = f.rotor / (4. * wp.max(d3[2], .5 * f.rotor))
        ctrl[w, c.act0 + i] = s.thrust[i] * s.power[i] * (1. + s.ground * over * near * near)
    e, r = noise3(r, c.wind * wp.sqrt(2. * DT) * ns)
    s.gust = s.gust - s.gust * DT + e
    xfrc[w, c.bid] = wp.spatial_vector(s.gust + s.breeze, wp.vec3())
    s.rng = r
    S[w] = s


@wp.kernel
def after(c: Const, F: wp.array(dtype=Frame), S: wp.array(dtype=State), xpos: wp.array2d(dtype=wp.vec3), xquat: wp.array2d(dtype=wp.quat),
          site_xpos: wp.array2d(dtype=wp.vec3)):
    """Sim.tick에서 mj_step 뒷부분과 Sim.result."""
    w = wp.tid()
    s = S[w]
    if s.done == 1:
        return
    s.n += 1
    t = float(s.n) * DT
    xp = xpos[w, c.bid]
    if not (xp[2] >= FLOOR_Z and rot(xquat[w, c.bid])[2, 2] >= .3):       # 계산이 터져 NaN이 된 경우도 추락으로 센다
        s.crashed = 1
    over = t >= c.tmax - 1e-4
    if s.t_land >= 0.:
        over = t > s.t_land + c.hold + 1e-4
    if s.crashed == 1 or over:
        s.done = 1
        rel = xp - site_xpos[w, c.site]
        s.off = wp.length(wp.vec2(rel[0], rel[1]))
        s.slip = wp.length(wp.vec2(rel[0], rel[1]) - s.spot)
        s.stay = int(s.t_land >= 0. and s.crashed == 0 and s.off < MAX_OFF and wp.abs(rel[2] - F[w].leg) < .012)
        s.ok = int(s.stay == 1 and s.hit[0] <= MAX_SINK and s.hit[1] <= MAX_SIDE and s.hit[2] <= MAX_TILT and s.slip <= MAX_SLIP)
    S[w] = s


@wp.kernel
def reset_worlds(c: Const, F: wp.array(dtype=Frame), S: wp.array(dtype=State), every: int, kind_w: wp.array(dtype=int), speed_w: wp.array(dtype=float),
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
            s.speed = .08 + (vmax_random - .08) * z
        elif u < .95:
            s.kind = 2
            s.speed = .08 + (vmax_circle - .08) * z
        else:
            s.kind = 0
            s.speed = 0.
    e, r = uni3(r, -SPREAD, SPREAD)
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
    e, r = uni3(r, START0, START1)
    side = wp.sign(wp.randf(r) - .5)
    start = wp.vec3(HOME[0] + e[0], side * e[1], e[2])
    s.sync = c.vary * wp.randf(r, -SYNC, SYNC)
    s.cam_late = wp.randf(r, CAM_LATE0, CAM_LATE1)
    s.wifi_late = wp.randf(r, WIFI_LATE0, WIFI_LATE1)
    s.guess = s.cam_late + CAM_JIT / 2. + wp.randf(r, -LATE_ERR, LATE_ERR)
    # 기체 설정과 실제가 다른 정도
    k = c.vary
    common = 1. + k * wp.randf(r, -THRUST_ERR, THRUST_ERR)
    for i in range(4):
        s.power[i] = common * (1. + k * wp.randf(r, -MOTOR_ERR, MOTOR_ERR))
    s.ground = GROUND * (1. + k * wp.randf(r, -GROUND_ERR, GROUND_ERR))
    s.lag = F[w].motor_lag * (1. + k * (wp.randf(r, LAG_LO, LAG_HI) - 1.))
    e, r = uni3(r, wp.vec3(-TILT_ERR, -TILT_ERR, -YAW_ERR), wp.vec3(TILT_ERR, TILT_ERR, YAW_ERR))
    e = e * (k * wp.PI / 180.)
    s.tip = wp.quat_to_matrix(wp.quat_from_axis_angle(wp.normalize(e + wp.vec3(0., 0., 1e-9)), wp.length(e)))
    a1 = wp.randf(r, -wp.PI, wp.PI)
    a2 = k * BREEZE * wp.sqrt(wp.randf(r))
    s.breeze = wp.vec3(a2 * wp.cos(a1), a2 * wp.sin(a1), 0.)
    s.drop = -1.
    s.order = wp.vec3(0., 0., F[w].mass * G)
    s.order_t = wp.vec4(-1., -1., -1., -1.)
    for i in range(SHOTS):
        s.shot_t[i] = -1.
    s.mid = HOME
    s.lim = TILT
    s.rng = r
    s.arm_q = c.q_home
    s.up = wp.vec3(0., 0., 1.)
    for i in range(TELE + 1):
        s.ups[i, 2] = 1.
    s.P = wp.diag(wp.vec4(4., 1., 1., 4.))
    s.h = HOVER
    s.last_seen = -9.
    s.t_gate = -1.
    s.calmest = 9.
    s.t_land = -1.
    s.thrust = wp.vec4(1., 1., 1., 1.) * (F[w].mass * G / 4.)
    S[w] = s
    for i in range(N):
        qpos[w, i] = c.q_home[i]
        ctrl[w, i] = c.c_home[i]
    for i in range(3):
        qpos[w, c.q0 + i] = start[i]
        qpos[w, c.q0 + 4 + i] = 0.
    qpos[w, c.q0 + 3] = 1.
    for i in range(N + 6):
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
def observe(c: Const, F: wp.array(dtype=Frame), S: wp.array(dtype=State), xpos: wp.array2d(dtype=wp.vec3), qvel: wp.array2d(dtype=float),
            site_xpos: wp.array2d(dtype=wp.vec3), obs: wp.array2d(dtype=float), extra: wp.array2d(dtype=float),
            active: wp.array(dtype=int)):
    """policy.observe와 같은 값. extra는 가치 함수에만 준다."""
    w = wp.tid()
    s = S[w]
    x = s.x
    t = float(s.n) * DT
    o = vec_obs()
    o[0] = (x[0, 0] - s.p[0]) / (.15 * L)
    o[1] = (x[0, 1] - s.p[1]) / (.15 * L)
    o[2] = (s.p[2] - F[w].leg - x[0, 2]) / (.4 * L)
    o[3] = s.h / (.4 * L)
    for i in range(3):
        o[4 + i] = (x[1, i] - s.v[i]) / .15
        o[7 + i] = x[1, i] / .2
        o[10 + i] = x[2, i] / 2.
    for i in range(2):
        o[13 + i] = x[3, i] / 10.
        o[15 + i] = s.up[i] / .15
        o[17 + i] = s.I[i] / .2
    o[19] = wp.min(t - s.last_seen, 1.)
    o[20] = float(s.state == DESCEND)
    o[21] = float(s.commit)
    o[22] = float(s.t_gate >= 0.)
    o[23] = float(wp.min(s.aborts, 4)) / 4.
    o[24] = t / c.tmax
    for i in range(OBS):
        o[i] = wp.clamp(o[i], -5., 5.)
    _q, pv = path(s, t)
    for i in range(3):                    # Sim.hear_arm: 한 번 전에 보낸 값을 받는다
        o[OBS + i] = s.info_o[i]
        o[OBS + 3 + i] = s.info_v[i]
        o[OBS + 6 + i] = s.info_p[i]
        s.info_o[i] = s.co[i] / REACH[i]
        s.info_v[i] = s.cv[i] / C_SPEED
        s.info_p[i] = pv[i] / .3
    S[w] = s
    for i in range(OBS + OBS_ARM):
        obs[w, i] = o[i]
    rel = xpos[w, c.bid] - site_xpos[w, c.site]
    for i in range(3):
        extra[w, i] = wp.clamp(rel[i] / (.3 * L), -5., 5.)
        extra[w, 3 + i] = wp.clamp(qvel[w, c.v0 + i] / .3, -5., 5.)
    extra[w, 6] = float(s.state == APPROACH)
    extra[w, 7] = float(s.state == LANDED)
    extra[w, 8] = s.speed / .3
    for i in range(3):
        extra[w, 9 + i] = (s.gust[i] + s.breeze[i]) / .01
        extra[w, 12 + i] = s.hit[i] / wp.vec3(MAX_SINK, MAX_SIDE, MAX_TILT)[i]
    extra[w, 24] = (s.guess - s.cam_late - .5 * CAM_JIT) / .015
    extra[w, 25] = s.wifi_late / .035
    for j in range(3):                    # 앞으로의 패드 속도
        _q, pv = path(s, t + .15 + .25 * float(j))
        for i in range(3):
            extra[w, 15 + 3 * j + i] = pv[i] / .3
    active[w] = int((s.state == ALIGN or s.state == DESCEND) and s.done == 0)


@wp.kernel
def score(c: Const, F: wp.array(dtype=Frame), S: wp.array(dtype=State), xpos: wp.array2d(dtype=wp.vec3), site_xpos: wp.array2d(dtype=wp.vec3),
          rew: wp.array(dtype=float), done: wp.array(dtype=int), info: wp.array2d(dtype=float)):
    """train.Env.step의 보상(행동 크기 벌점은 학습 코드에서 뺀다)."""
    w = wp.tid()
    s = S[w]
    r = 0.
    if s.done == 1:
        r = -s.phi
        if s.ok == 1:
            r += 2.5 - 3. * s.off / L - .5 * s.hit[0] / MAX_SINK - .45 * s.hit[1] / MAX_SIDE - .2 * s.hit[2] / MAX_TILT - .2 * s.slip / MAX_SLIP
        elif s.stay == 1:                 # 내려앉았지만 기준을 넘었다. 넘은 만큼 감점
            r -= .7 * (wp.clamp(s.hit[0] / MAX_SINK - 1., 0., 1.) + wp.clamp(s.hit[1] / MAX_SIDE - 1., 0., 1.)
                       + wp.clamp(s.hit[2] / MAX_TILT - 1., 0., 1.) + wp.clamp(s.slip / MAX_SLIP - 1., 0., 1.))
        elif s.crashed == 1 or s.t_land >= 0.:
            r -= 2.
        else:
            r -= .5
    elif s.state == ALIGN or s.state == DESCEND:
        e = xpos[w, c.bid] - site_xpos[w, c.site]
        phi = -wp.min(wp.length(wp.vec2(e[0], e[1])) / L, 1.) - .5 * wp.clamp((e[2] - F[w].leg) / L, 0., 1.3)
        if s.begun == 1:
            r = GAMMA * phi - s.phi
        r -= .003 * (1. - wp.min(s.up[2], 1.)) / .015        # 많이 기울수록 감점(10도에서 .003)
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
    info[w, 5] = float(s.stay)


class GpuSim:
    """nworld개를 한꺼번에 돌린다. 값은 torch 텐서(obs, extra, active, rew, done, info, act)로 복사 없이 주고받는다."""
    def __init__(self, nworld, seed=0, tmax=20., hold=4., wind=H.GUST, noise=1., use_act=True, vmax_random=.3, vmax_circle=.25,
                 catch=False, frames=None, vary=1., device="cuda:0"):
        """frames: 섞어서 날릴 기체들(hardware.Airframe). 안 주면 AIRFRAME 하나만 쓴다."""
        frames = frames or [H.AIRFRAME]
        wp.init()
        cpu = Sim(tmax=tmax, hold=hold, wind=wind, fast=True, catch=catch, frame=frames[0])
        cpu.reset()
        m, d = cpu.m, cpu.d
        self.cpu, self.nworld, self.device, self.use_act = cpu, nworld, device, int(use_act)
        self.vmax = float(vmax_random), float(vmax_circle)
        with wp.ScopedDevice(device):
            self.m = mjw.put_model(m)
            self.d = mjw.put_data(m, d, nworld=nworld, nconmax=24, njmax=128)
            self.c = self._const(m, d, cpu, wind, noise, tmax, hold)
            self.c.helping, self.c.vary = int(catch), float(vary)
            self._frames(frames)
            self.S = wp.zeros(nworld, dtype=State)
            z = lambda shape, dtype: wp.zeros(shape, dtype=dtype)
            self.touch = z((nworld, 4), int)
            self.act_, self.kind, self.speed = z(nworld, vec_act), wp.full(nworld, -1, dtype=int), z(nworld, float)
            self.obs_, self.extra_ = z((nworld, OBS + OBS_ARM), float), z((nworld, CRITIC_EXTRA), float)
            self.active_, self.rew_, self.done_, self.info_ = z(nworld, int), z(nworld, float), z(nworld, int), z((nworld, 6), float)
        for k in ("act", "obs", "extra", "active", "rew", "done", "info"):
            setattr(self, k, wp.to_torch(getattr(self, k + "_")))
        s = self.S.numpy()
        s["rng"] = np.random.default_rng(seed).integers(1, 2**32, nworld, dtype=np.uint32)
        self.S.assign(s)
        self.graphs = {}

    def _const(self, m, d, cpu, wind, noise, tmax, hold):
        c = Const()
        arms = [m.jnt_bodyid[i] for i in range(N)]
        assert all(m.jnt_pos[i] @ m.jnt_pos[i] == 0 for i in range(N)) and m.nv == N + 6
        def mat(q):
            R = np.zeros(9); mujoco.mju_quat2Mat(R, q); return R.reshape(3, 3)
        c.body_p = wp.array(m.body_pos[arms], dtype=wp.vec3)
        c.body_R = wp.array(np.array([mat(m.body_quat[b]) for b in arms]), dtype=wp.mat33)
        c.axis = wp.array(m.jnt_axis[:N], dtype=wp.vec3)
        c.legs = wp.array(sorted(cpu.legs), dtype=int)
        base, tip, site = m.body_parentid[arms[0]], arms[-1], cpu.arm.site
        c.base_p, c.base_R = wp.vec3(*d.xpos[base]), wp.mat33(*d.xmat[base])
        Rt = d.xmat[tip].reshape(3, 3)
        c.site_p = wp.vec3(*(Rt.T @ (d.site_xpos[site] - d.xpos[tip])))
        c.site_R = wp.mat33(*(Rt.T @ d.site_xmat[site].reshape(3, 3)).ravel())
        c.link_m = wp.array(m.body_mass[cpu.arm.links], dtype=float)
        pad = cpu.arm.links[-1]                 # 패드의 무게중심은 마지막 관절에서 본 위치로 둔다
        c.link_c = wp.array(np.vstack([m.body_ipos[arms], Rt.T @ (d.xipos[pad] - d.xpos[tip])]), dtype=wp.vec3)
        c.c_home = vecq(*d.ctrl[:N])
        c.q_home, c.home_p = vecq(*cpu.arm.q), wp.vec3(*d.site_xpos[site])
        q = np.zeros(4); mujoco.mju_mat2Quat(q, d.site_xmat[site]); c.home_q = wp.quat(*q)
        c.bid, c.site, c.padg, c.q0, c.v0 = int(cpu.bid), int(site), int(cpu.padg), int(cpu.q0), int(cpu.v0)
        c.rotors = wp.array(cpu.rotors, dtype=int)
        fly = cpu.fly
        c.act0 = int(fly.act[0])
        assert fly.act == list(range(c.act0, c.act0 + 4))
        c.gain = wp.array(D.SELF_K, dtype=wp.vec3)
        c.wind, c.noise, c.tmax, c.hold = float(wind), float(noise), float(tmax), float(hold)
        return c

    def _frames(self, frames):
        """시뮬레이션마다 기체를 하나씩 배정하고, 기체에 따라 달라지는 모델 값을 채운다."""
        ms = [build(f) for f in frames]
        self.which = np.arange(self.nworld) % len(frames)
        table = np.zeros(len(frames), dtype=Frame.numpy_dtype())
        for i, (f, m) in enumerate(zip(frames, ms)):
            fly, q = D.Flight(m, f), table[i]
            q["mass"], q["J"], q["Ainv"], q["fmax"], q["motor_lag"] = fly.mass, fly.J, fly.Ainv, f.thrust, f.motor_lag
            q["kw"], q["ka"], q["lead"] = fly.kw, fly.ka, 1 / fly.ka + f.motor_lag
            q["motor_z"], q["leg"], q["cam"], q["rotor"] = f.motor_z, f.leg, f.cam, f.rotor
        self.F = wp.array(table[self.which], dtype=Frame)
        for k in [k for k in dir(ms[0]) if k.startswith(("body_", "geom_", "site_", "dof_", "cam_", "actuator_"))]:
            a, now = [np.asarray(getattr(m, k)) for m in ms], getattr(self.m, k, None)
            if all((x == a[0]).all() for x in a):
                continue
            if not isinstance(now, wp.array):            # GPU 쪽이 쓰지 않는 값
                continue
            assert now.shape[0] == 1, k
            x = np.stack(a)[self.which].astype(np.float32)
            setattr(self.m, k, wp.array(x.reshape(self.nworld, *now.numpy().shape[1:]), dtype=now.dtype))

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
        wp.launch(before, n, [c, self.F, self.S, self.touch, d.xpos, d.xquat, d.qvel, d.site_xpos, d.site_xquat,
                              d.xanchor, d.xaxis, d.ctrl, d.xfrc_applied], device=self.device)
        mjw.step(self.m, d)
        wp.launch(after, n, [c, self.F, self.S, d.xpos, d.xquat, d.site_xpos], device=self.device)

    def _reset(self, every):
        d = self.d
        wp.launch(reset_worlds, self.nworld, [self.c, self.F, self.S, every, self.kind, self.speed, *self.vmax, d.qpos, d.qvel,
                  d.qacc_warmstart, d.ctrl, d.xfrc_applied, d.xpos, d.xquat, d.site_xpos, d.site_xquat], device=self.device)

    def _observe(self):
        d = self.d
        wp.launch(observe, self.nworld, [self.c, self.F, self.S, d.xpos, d.qvel, d.site_xpos, self.obs_, self.extra_, self.active_], device=self.device)

    def _score(self):
        d = self.d
        wp.launch(score, self.nworld, [self.c, self.F, self.S, d.xpos, d.site_xpos, self.rew_, self.done_, self.info_], device=self.device)

    def _sense(self):
        wp.launch(sense, self.nworld, [self.c, self.F, self.S, self.d.xquat], device=self.device)

    def _think(self):
        wp.launch(think, self.nworld, [self.c, self.F, self.S, self.act_, self.use_act], device=self.device)

    def tick(self):
        """물리 한 단계(2ms)."""
        self._play("tick", self._tick)

    def reset(self, kind=None, speed=0.):
        """전부 새로 시작한다. kind를 주면 모두 그 움직임으로, 안 주면 학습용으로 섞는다."""
        if kind is not None:
            self.kind.fill_(KINDS.index(kind)); self.speed.fill_(speed)
        self._reset(1); self._sense(); self._observe(); self._score()
        return self.obs

    def step(self):
        """self.act(실제 단위)로 20ms 날고, 보상을 계산하고, 끝난 비행은 새로 시작한다."""
        def go():
            self._think()
            for _ in range(POLICY_EVERY):
                self._tick()
            self._score(); self._reset(0); self._sense(); self._observe()
        self._play("step", go)

    def fly(self):
        """step과 같지만 끝난 비행을 그대로 둔다(성능 시험용)."""
        def go():
            self._think()
            for _ in range(POLICY_EVERY):
                self._tick()
            self._sense(); self._observe()
        self._play("fly", go)

    def states(self):
        return self.S.numpy()
