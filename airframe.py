"""기체 설정. 실제로 쓸 드론이 정해지면 AIRFRAME의 숫자만 바꾼다.

지금은 무게와 크기가 공개된 Skydio X2를 임시 기체로 쓴다. 학습할 때는 여기서 정한 범위 안에서 기체를 바꿔 가며 난다.
"""
from dataclasses import dataclass
import numpy as np


@dataclass(frozen=True)
class Airframe:
    mass: float = 1.325                 # 이륙 무게 [kg]
    thrust: float = 13.                 # 모터 하나의 최대 추력 [N]
    motor_lag: float = .03              # 모터 추력이 명령을 따라가는 시간 상수 [s]
    motor_x: float = .14                # 중심에서 모터까지 앞뒤, 좌우 거리 [m]
    motor_y: float = .18
    motor_z: tuple = (.05, .08)         # 몸체 원점에서 뒤, 앞 프로펠러까지의 높이 [m]
    rotor: float = .13                  # 프로펠러 반지름 [m]
    yaw: float = .0201                  # 추력 1N당 몸체를 돌리는 힘 [Nm]
    leg: float = .10                    # 몸체 원점에서 착륙 다리 끝까지 내려간 거리 [m]
    leg_x: float = .13                  # 중심에서 다리까지 앞뒤, 좌우 거리 [m]
    leg_y: float = .14
    cam: float = .02                    # 몸체 원점에서 카메라까지 내려간 거리 [m]

    @property
    def scale(self):
        """X2와 비교한 크기."""
        return (self.motor_x / .14 + self.motor_y / .18) / 2


AIRFRAME = Airframe()

# 비행마다 달라지고 드론은 모르는 값. 드론은 AIRFRAME에 적힌 값을 그대로 믿고 난다.
THRUST_ERR = .10                        # 네 모터 공통 추력 오차(배터리 전압, 무게를 잘못 잰 것)
MOTOR_ERR = .03                         # 모터마다 다른 추력 오차
LAG_ERR = (.7, 1.5)                     # 모터 지연의 배율
TILT_ERR, YAW_ERR = 1.5, 5.             # 드론이 아는 자세의 치우침: 앞뒤·좌우 기울기, 방향 [도]
WIND = .5                               # 비행 내내 한쪽으로 부는 바람의 최대 힘 [N]. X2 크기에서 초속 5m쯤
GROUND = 2.5                            # 패드 가까이에서 추력이 느는 정도. 1 + GROUND (R/4z)^2


def random_airframe(rng):
    """크기, 무게, 힘이 다른 기체 하나."""
    k = rng.uniform(.8, 1.15)
    mass = 1.325 * k**2.5 * rng.uniform(.85, 1.3)
    return Airframe(mass=mass, thrust=rng.uniform(2.2, 4.) * mass * 9.81 / 4, motor_lag=rng.uniform(.02, .045),
                    motor_x=.14*k, motor_y=.18*k, motor_z=(.05*k, .08*k), rotor=.13*k, yaw=.0201*k,
                    leg=.10*k, leg_x=.13*k, leg_y=.14*k, cam=.02*k)
