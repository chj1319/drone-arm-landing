# 움직이는 로봇 팔 위 드론 착륙: 관련 논문

2026-12-29 정리

논문 전문을 정독한 것이 아니라 핵심 내용 위주로 확인했습니다. 수치를 인용할 때는 원문과 대조하세요.

이번에 찾은 범위에서는 **움직이는 로봇 팔 끝의 패드에 비행 중인 드론이 직접 내려앉는 실험**을 다룬 논문이 없었습니다. 대신 로봇 팔이 드론을 붙잡는 연구와, 움직이는 플랫폼에 드론이 착륙하는 연구가 각각 있습니다. 이 프로젝트는 그 둘을 합치는 주제입니다.

먼저 읽을 세 편은 다음과 같습니다.

1. [Xu 외, 2024](https://arxiv.org/abs/2212.12196): 로봇 팔이 드론 회수를 돕는, 구성이 가장 가까운 연구
2. [Falanga 외, 2017](https://scispace.com/pdf/vision-based-autonomous-quadrotor-landing-on-a-moving-4a6fjpz3v8.pdf): 카메라로 움직이는 패드를 추적해 착륙하는 기본 구조
3. [Zhao 외, 2026](https://arxiv.org/html/2601.03037): 드론과 패드가 서로 자세를 맞추는 협력 착륙

## 로봇 팔로 드론을 받는 연구

로봇 팔을 쓰는 연구는 대부분 드론이 팔 위에 내려앉는 대신, 팔이 드론을 잡거나 붙들어 주는 방식입니다.

| 논문 | 내용 | 검증과 결과 | 이 프로젝트와 다른 점 |
| --- | --- | --- | --- |
| [Maier, Kondak, Landing of VTOL UAVs Using a Stationary Robot Manipulator](https://elib.dlr.de/100639/1/Maier_CDC2015_coordinated_control.pdf) (CDC 2015) | 7축 팔이 힌지로 연결된 드론의 위치와 자세를 함께 제어 | 시뮬레이션과 실물(AR.Drone 2.0). 힘 센서 피드백을 넣자 수직 위치 추종이 개선됨 | 드론이 이미 팔에 연결된 상태로 실험. 자율 접근과 결합은 향후 과제 |
| [Maier 외, Robot-assisted Landing of VTOL UAVs](https://elib.dlr.de/101889/1/LRA2502920%282%29.pdf) (IEEE RA-L, 2015년 채택) | 위 연구의 후속. 연결된 뒤의 제어기 세 가지를 비교 | 실물. 분리(decoupling) 제어기의 자세 오차가 가장 작음 | 팔의 받침대가 고정된 조건만 실험 |
| [Xu 외, A Manipulator-Assisted Multiple UAV Landing System for USV Subject to Disturbance](https://arxiv.org/abs/2212.12196) ([Ocean Engineering 299, 2024](https://cris.maastrichtuniversity.nl/ws/files/194517572/Wang-2024-A-manipulator-assisted-multiple-UAV.pdf)) | 흔들리는 무인선 위의 7축 팔이 드론이 줄로 내린 블록을 자석으로 잡음 | Simscape 시뮬레이션, 실내, 호수. 시뮬레이션 평균 위치 오차 0.024 m(기존 PD 0.092 m) | 드론은 제자리 비행하고 팔이 따라감. 위치는 모션 캡처로 측정 |
| [Konnow 외, Robot Assisted Landing Process of small UAVs using Decentralized Kalman Filter](https://eurognc.ceas.org/archive/EuroGNC2024/pdf/CEAS-GNC-2024-084.pdf) (EuroGNC 2024) | 산업용 6축 팔이 제자리 비행하는 7.5 kg 드론을 받도록 설계 | 실물 팔과 모형 기체. 추종 지연 약 116 ms | 지연 때문에 단순 추종으로는 비행 중 포획이 안 된다고 결론 |
| [Wu 외, 2025, arXiv 2505.09145](https://arxiv.org/abs/2505.09145) | 드론의 0.5초 뒤 위치를 예측해 팔의 포획 동작을 계획 | 시뮬레이션과 실물. 초록에서 성공률 95% 이상 | 팔이 드론을 잡는 방식. 심사를 거친 게재 여부는 확인 못 함 |

Konnow 외의 지연 문제와 Wu 외의 예측 방식은 같은 점을 보여 줍니다. 움직이는 상대를 만나려면 현재 위치가 아니라 **조금 뒤의 위치**를 겨냥해야 합니다.

## 움직이는 플랫폼에 착륙하는 연구

드론 쪽 알고리즘은 이 분야에서 그대로 참고할 수 있습니다.

| 논문 | 방법 | 검증과 결과 |
| --- | --- | --- |
| [Falanga 외, Vision-based Autonomous Quadrotor Landing on a Moving Platform](https://scispace.com/pdf/vision-based-autonomous-quadrotor-landing-on-a-moving-4a6fjpz3v8.pdf) ([SSRR 2017](https://www.zora.uzh.ch/entities/publication/53ab1871-efba-4cda-bb02-f02da2c47793)) | 드론에 실린 카메라와 컴퓨터만 사용. 칼만 필터로 패드 위치를 예측하고 최소 저크 궤적을 계속 다시 계산 | RotorS/Gazebo에서 4.2 m/s, 실물에서 1.2 m/s로 움직이는 패드에 착륙 |
| [Paris 외, Dynamic Landing of an Autonomous Quadrotor on a Moving Platform in Turbulent Wind Conditions](https://arxiv.org/abs/1909.11071) (arXiv 2019) | AprilTag와 모의 GPS로 패드를 추정하고 바람에 강한 제어기를 사용 | 실물. 1 m/s로 움직이며 회전하는 패드에 6.8초 만에 착륙 |
| [Chen 외, An Online Optimization-Based Trajectory Planning Approach for Cooperative Landing Tasks](https://arxiv.org/html/2502.13823v1) (arXiv 2025) | 드론과 지상 로봇의 궤적을 한꺼번에 최적화 | 시뮬레이션과 실물. 실물에서 계획 0.133초, 착륙 2.268초 |

## 기울어지는 패드와 강화학습 연구

로봇 팔 끝은 이동하면서 기울기도 하므로, 패드의 각도까지 다루는 연구가 필요합니다.

| 논문 | 방법 | 검증과 결과 |
| --- | --- | --- |
| [Zhao 외, A Bi-directional Adaptive Framework for Agile UAV Landing](https://arxiv.org/html/2601.03037) (arXiv 2026) | 드론이 원하는 자세를 보내면 이동 로봇 위의 패드가 그 각도로 기울어 맞춰 줌 | ROS Noetic/Gazebo에서 0.8\~2.0 m/s, 실물에서 0.4와 0.7 m/s |
| [Stephenson 외, A Time and Place to Land](https://arxiv.org/html/2410.21674v1) (arXiv 2024) | 분산 MPC로 드론과 배가 협력하고, 배의 기울기를 학습해 덜 기운 때와 장소를 고름 | 소형 드론과 기울어지는 플랫폼 실물. 거친 파도 조건에서 단순 협력보다 착륙 성공률 53% 향상 |
| [Liu 외, Perching on Moving Inclined Surfaces](https://ar5iv.labs.arxiv.org/html/2212.10829) (arXiv 2022) | 불확실성을 고려한 궤적 계획과 추력 제어 | 시뮬레이션과 실물. 최대 70° 기울고 2.15 m/s로 움직이는 면에 부착 |
| [Angelis 외, Vision-Based Agile Landing on Turbulent Waters](https://arxiv.org/html/2605.23717) (arXiv 2026) | 카메라 특징점을 입력으로 쓰는 강화학습 | Gazebo 500회에서 성공률 74.21%. 6축 플랫폼과 수조에서도 실험 |
| [Goldschmid, Ahmad, Reinforcement Learning based Autonomous Multi-Rotor Landing on Moving Platforms](https://arxiv.org/pdf/2302.13192) (Autonomous Robots, 2024) | 좌우와 앞뒤 움직임을 나눠 학습하는 Q-러닝 | Gazebo에서 성공률 99%. [코드 공개](https://github.com/robot-perception-group/rl_multi_rotor_landing)(ROS Noetic, Gazebo 11) |

시뮬레이션으로 재현해 보기에는 코드가 공개된 마지막 논문이 가장 쉽습니다. 다만 ROS Noetic과 Gazebo 11은 이전 세대 환경이라 최신 PX4 환경에 바로 붙지는 않을 수 있습니다.

## 참고

arXiv라고만 적은 논문은 학회나 학술지 게재 여부를 확인하지 못했습니다. Wu 외 2025는 버전에 따라 제목, 저자, 성공률 표기가 다릅니다.

본문을 끝까지 확인하지 못해 표에서 뺀 관련 논문도 두 편 있습니다. [Liu 외, Shipborne Stabilization Grasping Low-Altitude Drones Method](https://www.mdpi.com/2504-446X/10/1/52) (Drones, 2026)는 실험 부분을 읽지 못했습니다. [Fast convex model predictive trajectory planning for robot-assisted landings](https://link.springer.com/article/10.1007/s13272-026-01007-4)는 제목만 확인했습니다.
