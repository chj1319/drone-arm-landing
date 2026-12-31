"""하드웨어 설정. 팔, 패드, 드론이 바뀌면 이 파일의 숫자부터 바꾼다.

지금 조합은 3D 프린트로 만드는 SO-101 팔(12V STS3215 모터 5개), 소형 드론 LiteWing(완제품), 위에 고정한 웹캠이다. 드론을 직접 출력하려면 FLIX를 쓴다.
드론에는 카메라가 없다. PC가 웹캠으로 드론과 패드를 함께 보고, 드론에는 Wi-Fi로 자세와 추력을 보낸다.
[제원]은 공개된 값, [모델]은 SO-101 저장소의 시뮬레이션 파일에 있는 값, [가정]은 실물에서 재서 고쳐야 하는 값이다.
"""
from dataclasses import dataclass
import numpy as np

# ---------------------------------------------------------------- 패드
PAD_HALF = .14                          # 한 변의 절반 [m]. 28cm 패드 [가정]
PAD_MASS = .08                          # 받침까지 합친 무게 [kg] [가정]
L = PAD_HALF / .34                      # 제어기의 거리 값들은 68cm 패드에서 맞췄다. 패드 크기에 비례해 줄인다

# ---------------------------------------------------------------- 로봇 팔
ARM_XML = "models/so101/so101.xml"
JOINTS = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll"]
HOME = np.array([.25, 0., .26])         # 패드 윗면 중심의 작업 위치 [m]
START_Q = np.array([0., -.6, .75, -.13, .05])       # 그 위치에서 시작할 관절 각도(대략)
SERVO_KP = 17.8                         # 모터가 버티는 뻣뻣함 [Nm/rad] [모델]
SERVO_DAMP = .60                        # [모델]
SERVO_MAX, SERVO_RATED = 2.94, .98      # 12V 모터의 정지 토크 30kg.cm, 정격 10kg.cm [제원]
SERVO_SPEED = 2.4                       # 관절에 시킬 최고 속도 [rad/s]. 무부하 45rpm(4.7)의 절반 [제원, 가정]
SWING = np.array([.03, .07, .02])       # 패드가 움직이는 폭의 절반 [m]
SPREAD = np.array([.015, .04, .015])    # 움직임의 중심이 비행마다 달라지는 폭
HELP_RANGE = np.array([.03, .05, .015])      # 드론을 받으려고 궤적에서 벗어날 수 있는 거리 [m]
HELP_SPEED, HELP_ACC = .3, 2.           # 그때의 속도 [m/s], 가속도 [m/s^2]


# ---------------------------------------------------------------- 드론
@dataclass(frozen=True)
class Airframe:
    mass: float                         # 이륙 무게 [kg]
    thrust: float                       # 모터 하나의 최대 추력 [N]
    motor_x: float                      # 중심에서 모터까지 앞뒤, 좌우 거리 [m]
    motor_y: float
    rotor: float                        # 프로펠러 반지름 [m]
    # 아래는 전부 [가정]
    motor_lag: float = .05              # 모터 추력이 명령을 따라가는 시간 상수 [s]
    motor_z: float = .012               # 몸체 원점에서 프로펠러까지의 높이 [m]
    yaw: float = .0043                  # 추력 1N당 몸체를 돌리는 힘 [Nm]
    leg: float = .025                   # 몸체 원점에서 착륙 다리 끝까지 내려간 거리 [m]
    leg_xy: float = .032                # 중심에서 다리까지 앞뒤, 좌우 거리 [m]
    top: float = .030                   # 몸체 원점에서 위쪽 마커까지의 높이 [m]
    tag: float = .040                   # 위쪽 마커 한 변 [m]


# LiteWing 45g [제원] + 배터리 약 17g + 마커와 다리 5g [가정]. 프로펠러 55mm [제원], 모터 사이 대각선 10cm, 추력은 무게의 약 1.9배 [가정]
LITEWING = Airframe(mass=.067, thrust=.31, motor_x=.036, motor_y=.036, rotor=.0275)
# Flix 약 65g + 마커와 다리 5g. 모터 위치와 프로펠러 65mm는 공개된 값, 추력은 무게의 약 2배 [가정]
FLIX = Airframe(mass=.070, thrust=.35, motor_x=.0424, motor_y=.0424, rotor=.0325)
AIRFRAME = LITEWING
DRONES = {"litewing": LITEWING, "flix": FLIX}


def random_airframe(rng):
    """크기, 무게, 힘이 다른 기체 하나."""
    a = AIRFRAME
    k = rng.uniform(.85, 1.15)
    mass = a.mass * k**2.5 * rng.uniform(.85, 1.2)
    return Airframe(mass=mass, thrust=rng.uniform(1.6, 2.6) * mass * 9.81 / 4, motor_lag=rng.uniform(.03, .065),
                    **{n: getattr(a, n) * k for n in ("motor_x", "motor_y", "motor_z", "rotor", "yaw", "leg", "leg_xy")})


# 비행마다 달라지고 드론은 모르는 값. 드론은 위에 적힌 값을 그대로 믿고 난다 [전부 가정]
THRUST_ERR = .10                        # 네 모터 공통 추력 오차(배터리 전압, 무게를 잘못 잰 것)
MOTOR_ERR = .03                         # 모터마다 다른 추력 오차
LAG_ERR = (.7, 1.5)                     # 모터 지연의 배율
TILT_ERR, YAW_ERR = 1.5, 5.             # 드론이 아는 자세의 치우침: 앞뒤·좌우 기울기, 방향 [도]
WIND = .010                             # 비행 내내 한쪽으로 부는 바람의 최대 힘 [N]. 이 크기에서 초속 2m쯤(실내)
GUST = .005                             # 무작위로 변하는 바람 힘의 표준편차 [N]
GROUND, GROUND_ERR = 2.5, .4            # 패드 가까이에서 추력이 느는 정도. 1 + GROUND (R/4z)^2. PC는 GROUND로 짐작하고, 실제는 비행마다 이 비율만큼 다르다

# ---------------------------------------------------------------- 웹캠과 Wi-Fi [전부 가정]
CAM_POS = np.array([HOME[0], 0., 1.5])  # 웹캠 위치 [m]. 아래를 똑바로 보고, 화면의 긴 쪽이 좌우(y)를 향한다
CAM_W, CAM_H, CAM_FOVY = 1920, 1080, 43.3       # 흔한 1080p 웹캠의 화각 [도]
CAM_DT = .034                           # 30장/초
CAM_LATE, CAM_JIT = (.05, .12), .02     # 찍은 뒤 위치 계산이 끝나기까지 [s]. 앞은 비행마다, 뒤는 장마다 달라진다
CAM_MISS = .02                          # 흐려지거나 가려서 못 읽는 비율
CAM_BIAS = np.array([.004, .004, .006]) # 마커 크기와 카메라 보정이 조금 틀려서 생기는 드론 위치의 치우침 [m]
WIFI_LATE, WIFI_JIT = (.005, .035), .01 # 명령이 드론에 도착하기까지 [s]
WIFI_MISS = .02                         # 사라지는 명령의 비율
LATE_ERR = .015                         # 웹캠 지연을 미리 재어 PC에 적어 둘 때의 오차 [s]. Wi-Fi 지연은 항상 20ms로 친다
START = np.array([[-.15, .25, .35], [.15, .45, .6]])     # 드론이 나타나는 곳: 팔 앞뒤 x, 옆으로 |y|, 높이 [m]

# ---------------------------------------------------------------- 합격 기준. 전부 만족해야 성공이다
MAX_OFF, MAX_SLIP = .07, .02            # 패드 중심 오차, 닿은 뒤 밀린 거리 [m]
MAX_SINK, MAX_SIDE = .3, .2             # 닿을 때 패드와의 속도 차: 위아래, 옆 [m/s]
MAX_TILT = 10.                          # 닿을 때 기울기 [도]
