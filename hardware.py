"""하드웨어 설정. 팔, 패드, 드론이 바뀌면 이 파일의 숫자부터 바꾼다.

지금 조합은 3D 프린트로 만드는 SO-101 팔(12V STS3215 모터)과 LiteWing 크기의 소형 드론이다.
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
    mass: float = .070                  # 이륙 무게 [kg]. LiteWing 45g + 배터리와 카메라 25g [제원]
    thrust: float = .33                 # 모터 하나의 최대 추력 [N]. 무게의 약 1.9배 [가정]
    motor_lag: float = .05              # 모터 추력이 명령을 따라가는 시간 상수 [s] [가정]
    motor_x: float = .036               # 중심에서 모터까지 앞뒤, 좌우 거리 [m]. 대각선 10cm [가정]
    motor_y: float = .036
    motor_z: float = .012               # 몸체 원점에서 프로펠러까지의 높이 [m] [가정]
    rotor: float = .0275                # 프로펠러 반지름 [m]. 55mm [제원]
    yaw: float = .0043                  # 추력 1N당 몸체를 돌리는 힘 [Nm] [가정]
    leg: float = .025                   # 몸체 원점에서 착륙 다리 끝까지 내려간 거리 [m] [가정]
    leg_xy: float = .030                # 중심에서 다리까지 앞뒤, 좌우 거리 [m] [가정]
    cam: float = .008                   # 몸체 원점에서 카메라까지 내려간 거리 [m] [가정]


AIRFRAME = Airframe()


def random_airframe(rng):
    """크기, 무게, 힘이 다른 기체 하나."""
    a = AIRFRAME
    k = rng.uniform(.85, 1.15)
    mass = a.mass * k**2.5 * rng.uniform(.85, 1.2)
    return Airframe(mass=mass, thrust=rng.uniform(1.6, 2.6) * mass * 9.81 / 4, motor_lag=rng.uniform(.03, .065),
                    **{n: getattr(a, n) * k for n in ("motor_x", "motor_y", "motor_z", "rotor", "yaw", "leg", "leg_xy", "cam")})


# 비행마다 달라지고 드론은 모르는 값. 드론은 위에 적힌 값을 그대로 믿고 난다 [전부 가정]
THRUST_ERR = .10                        # 네 모터 공통 추력 오차(배터리 전압, 무게를 잘못 잰 것)
MOTOR_ERR = .03                         # 모터마다 다른 추력 오차
LAG_ERR = (.7, 1.5)                     # 모터 지연의 배율
TILT_ERR, YAW_ERR = 1.5, 5.             # 드론이 아는 자세의 치우침: 앞뒤·좌우 기울기, 방향 [도]
WIND = .010                             # 비행 내내 한쪽으로 부는 바람의 최대 힘 [N]. 이 크기에서 초속 2m쯤(실내)
GUST = .005                             # 무작위로 변하는 바람 힘의 표준편차 [N]
GROUND = 2.5                            # 패드 가까이에서 추력이 느는 정도. 1 + GROUND (R/4z)^2
POS_BIAS = np.array([.15, .15, .05])    # 드론이 아는 자기 위치의 치우침 [m]
POS_NOISE, VEL_NOISE = .003, .03        # 자기 위치, 속도의 잡음 [m], [m/s]
CAM_DT, CAM_LATE = .05, 2               # 카메라 20Hz, 영상이 도착하기까지 걸리는 장수(2장 = 100ms, 무선 전송 포함)

# ---------------------------------------------------------------- 합격 기준. 전부 만족해야 성공이다
MAX_OFF, MAX_SLIP = .07, .02            # 패드 중심 오차, 닿은 뒤 밀린 거리 [m]
MAX_SINK, MAX_SIDE = .3, .2             # 닿을 때 패드와의 속도 차: 위아래, 옆 [m/s]
MAX_TILT = 10.                          # 닿을 때 기울기 [도]
