"""하드웨어 설정. 팔, 패드, 드론이 바뀌면 이 파일의 숫자부터 바꾼다.

지금 조합은 3D 프린트로 만드는 SO-101 팔(12V STS3215 모터 5개)과, 아래를 보는 카메라를 단 Flix(프레임을 출력하는 소형 드론)다.
드론은 카메라 화면과 자세를 Wi-Fi로 PC에 보낸다. PC가 화면 속 패드로 드론의 위치를 거꾸로 계산하고, 드론에 자세와 추력을 보낸다.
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
    cam: float = .008                   # 몸체 원점에서 카메라 렌즈까지 내려간 거리 [m]


# Flix 약 65g + 카메라 보드 8g + 다리 3g [가정]. 모터 위치와 프로펠러 65mm는 공개된 값, 추력은 카메라 없을 때 무게의 약 2배로 가정했다(카메라를 달면 1.9배)
FLIX = Airframe(mass=.076, thrust=.35, motor_x=.0424, motor_y=.0424, rotor=.0325)
DRONES = {"flix": FLIX}
AIRFRAME = FLIX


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
GROUND, GROUND_ERR = 2.5, .4            # 패드 가까이에서 추력이 느는 정도. 1 + GROUND (R/4z)^2. PC는 GROUND로 짐작하고, 실제는 비행마다 이 비율만큼 다르다

# ---------------------------------------------------------------- 드론 카메라와 Wi-Fi [지연과 노출은 가정]
CAM_W, CAM_H = 320, 240                 # OV2640의 QVGA. Flix에 카메라를 단 사례가 쓴 크기다
CAM_DIAG = 120.                         # 렌즈의 대각선 화각 [도]. OV2640은 66도와 120도 렌즈를 판다. 왜곡은 미리 편 것으로 본다
CAM_FOVY = float(np.degrees(2 * np.arctan(np.tan(np.radians(CAM_DIAG / 2)) * CAM_H / np.hypot(CAM_W, CAM_H))))
CAM_DT = .05                            # 20장/초. QVGA를 Wi-Fi로 보낸 측정 20~25장/초
CAM_LATE, CAM_JIT = (.08, .18), .03     # 찍은 뒤 위치 계산이 끝나기까지 [s]. 앞은 비행마다, 뒤는 장마다 달라진다
CAM_LATE_TRAIN = (.08, .45)             # 학습할 때 섞는 지연. 실제 지연을 아직 모르므로 넓게 잡는다
CAM_STAMP = True                        # 드론이 화면마다 찍은 시각을 함께 보내서, PC가 화면마다 다른 지연을 안다
CAM_MISS = .05                          # Wi-Fi에서 사라지거나 깨지는 화면의 비율
CAM_EXPO, CAM_READ = (.005, .015), .04  # 노출 시간(비행마다 다름)과, 화면 맨 윗줄부터 아랫줄까지 찍는 데 걸리는 시간 [s]
CAM_JPEG = 30                           # JPEG 화질(0~100)
ATT_SYNC = .01                          # 화면과 자세의 시각이 어긋나는 정도 [s]. 카메라와 비행 제어가 같은 칩(ESP32-S3)이라 드론이 함께 적어 보낸다고 본다
ATT_NOISE = .3                          # 드론이 보내는 자세의 흔들림 [도]
WIFI_LATE, WIFI_JIT = (.005, .035), .01 # 명령이 드론에 도착하기까지 [s]
WIFI_MISS = .02                         # 사라지는 명령의 비율
LATE_ERR = .015                         # 카메라 지연을 미리 재어 PC에 적어 둘 때의 오차 [s]. Wi-Fi 지연은 항상 20ms로 친다
START = np.array([[-.15, .10, .50], [.15, .25, .75]])    # 착륙을 시작하는 곳: 팔 앞뒤 x, 옆으로 |y|, 높이 [m]. 태그가 화면에 보이는 범위다

# ---------------------------------------------------------------- 합격 기준. 전부 만족해야 성공이다
MAX_OFF, MAX_SLIP = .07, .02            # 패드 중심 오차, 닿은 뒤 밀린 거리 [m]
MAX_SINK, MAX_SIDE = .3, .2             # 닿을 때 패드와의 속도 차: 위아래, 옆 [m/s]
MAX_TILT = 10.                          # 닿을 때 기울기 [도]
