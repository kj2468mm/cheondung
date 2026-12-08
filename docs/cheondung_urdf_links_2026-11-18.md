# 천둥 URDF 링크 분리 · 구동계 · 질량 · URDF · 학습 정리 (2026-11-18 ~ 11-19)

기준 CAD: `cheondung_end_f_b.step` (솔리드 523개, 배터리 포함). 좌표 mm, x 앞 / y 왼쪽 / z 위. CAD는 서 있는 자세(발 = hip 아래 244.9 mm, x −27.5).

## 구동계 (STEP 이 수 세어 확인, 코드 감속비와 일치)
- **고관절 pitch (허벅지 q1)**: 6010 (A 뒤 71 mm 위치 K) → 유성 5:1 (sun 10T, planet 15T ×2, ring 40T) → 13T 풀리 → 벨트 → 허벅지 안쪽 판(454)의 52T 링 (4:1) → **20:1** (코드 `/18`).
- **무릎**: 6010_2 (A와 동축) → 2장 디스크 사이클로이드 16:1 (16 lobes / 17 pins) → 출력 핀(512) → 크랭크 A–B. 크랭크 ∥ 정강이 레버 D–E라서 모터각 = 정강이 절대각 (q1+q2). **16:1** (코드 `/22.5`).
- **롤**: 5010 (몸통 안) → 사이클로이드 18:1 (18 lobes / 19 pins) → 16T 풀리 → 벨트 → 32T 풀리(199, 모듈 끝판 328에 볼트) (2:1) → **36:1** (코드 `/10`).
- 벨트 탄성은 hip pitch와 roll에 해당. 무릎은 기어 직결 + 평행링크.
- ※ 11-18 이전 답변·그림의 "허벅지 모터 A 직결 / 무릎 모터 K에서 벨트 구동"은 틀림. 위가 맞음.

## 링크 (다리당 7개 + base = 29개)
- base: 몸통, 5010 ×4, 롤 감속기·16T 풀리, 롤 베어링(외륜이 몸통 격벽), 배터리 522, IMU 144, D415 142, D405 148.
- hip: 6010(hip) + 6010_2(knee), 유성기어, 사이클로이드 링 핀·하우징, 32T 롤 풀리, 모듈 판, 황동 서포트.
- thigh: 안쪽 판 454(52T 링 포함), 바깥 판 455, 브레이스 389/390, 6810 베어링 322, C·D 베어링.
- crank: 크랭크 판 440/370/464, 캡 461, 감속기 출력 512, 사이클로이드 디스크 510/511(출력 속도로 회전).
- rodBE(강철 평행핀 Ø7.3×90.8 ×2), shank(레버 E, G 베어링, D 캡 포함), rodCF(C·F 허브), foot.
- 베어링은 외륜을 잡는 링크에 넣음.

## 질량 모델 (전체 11.1 kg 실측에 맞춤)
- 프린팅: 153번 상판(PLA, 인서트 없음) 111.94 g / 141.8 cm³ → k = 0.637. 다리 프레임·hip 모듈 PAHT-CF 1.06, 몸통 PLA 1.24, 기어·사이클로이드 디스크·풀리 PPA-CF 1.25. 질량 = k·ρ·V.
- 특징 없는 원통 256개: 속 빈 짧은 것 = 베어링 85개(같은 크기 강철 고리의 0.68배; 6810×4, 6809×10, 6807×2, 30×47×4×4, 6806×4, 6803×13, 6801×8, 689×40), 속 찬 것 = 강철 평행핀(Ø4 사이클로이드 링 핀 136, Ø7.3 B–E 핀 8), 6010 주변 6×8 튜브 24 = 황동 서포트(8.5), 몸통 긴 튜브 3 = 카본(1.55).
- 컴포넌트: 6010 230 g ×8, 5010 80 g ×4(실측), 배터리 751 g(실측), D415 64, D405 58(데이터시트), IMU ≈17(추정), Pi 4B 45 + Jetson Nano dev kit 138 → 커버 47에 합산, MKS XDrive Mini ≈30 g ×12(추정, 모터 뒤).
- CAD로 설명 안 되는 2,081 g(나사·배선·보드 등)은 base에 넣음(KJ 결정). base 프린팅·금속 분포와 같은 모양으로 분산. 근거: 다리 질량 오차보다 armature(J·N²)가 관절 관성을 지배.
- 결과: base 5.934 kg, 다리당 1.284 kg (hip 846, thigh 195, crank 70, rodBE 65, shank 63, rodCF 7, foot 38 g). 전체 COM (123.9, −54.6, 334.2) mm = 앞뒤 hip 중간(x 159)보다 35 mm 뒤, hip 축 평면보다 25.5 mm 위.

## 핀 (FR, xz mm; 뒷다리 x −301.5)
A (309.7, 308.7), B (285.2, 300.3), C (330.6, 248.2), D (345.5, 204.7), E (321.0, 196.3), F (240.7, 217.3), G (255.7, 173.8), K (238.7, 308.7), 접지점 (282.2, 63.8).
롤 축 ∥ x, y −104(오른쪽) / −5(왼쪽), z 308.7. 다리 평면 y −188.2 / 79.3 → l4 = 84.2 (코드 83.25).
- 발끝 원호: 반지름 12.7 mm, 중심 = G에서 (26.5, −97.4) mm → G–원호 중심 100.9 mm ≈ 코드 l3 = 100. 즉 코드 l3는 발 원호 중심 기준.

## URDF (cheondung_description.zip)
- 29 links, 12 actuated (`*_roll_joint` x축, `*_hip_joint`, `*_knee_joint` y축), mimic 16개: crank +knee, rodBE −knee, rodCF +knee, foot −knee.
- q = 0 = CAD 서 있는 자세. 프레임 축은 CAD와 같음. base 원점 = 앞뒤 hip 축 중간 (158.95, −54.5, 308.7) mm.
- 충돌: base/hip/thigh/shank 박스, 발끝 구(r 12.7 mm). crank·rod는 충돌 없음.
- 관절 한계 (11-19, Pi 코드 IK 클램프에서 유도): roll ±0.611, hip −2.025 ~ 1.885, knee −0.768 ~ 1.187 rad. effort 임시값(20 A): hip 25.6, knee 20.5, roll 16.6 N·m; 무부하 속도(22.2 V) hip 15.1, knee 18.9, roll 23.2 rad/s.
- 검증: yourdfpy FK = 정확한 평행링크 기구학, q = 0에서 발 구 바닥 = hip 평면 아래 245.0 mm.
- Isaac Sim 6.2 GUI(PhysX)에서 KJ 확인 (11-19): 무릎을 움직이면 크랭크·로드·발이 같이 움직이고 발이 수평 유지됨 → mimic 정상.

## 코드 관절각 ↔ URDF 관절각 (0점) — Pi 코드 `_ik_send` 기준 유도, 실기 확인 필요
- CAD 자세 = wpos0 71.0°, wpos1 90.0°, wpos2 0° (코드 x = 앞 방향 가정).
- q_hip = wpos0 − 71.0°, q_knee = 90.0° − wpos1, q_roll = −wpos2(오른쪽) / +wpos2(왼쪽).
- 모터 turn: hip = home ± (109.0 − q_hip°)/18, knee = home ∓ (178.0 − q_hip° − q_knee°)/22.5, roll = home ± (35 − wpos2)/10 (부호는 ccw_list).
- 코드 클램프: wpos0 −45~179, wpos1 22~134, wpos2 −35~35°.

## 학습 (Isaac Lab 3.0, release/3.0.0, Isaac Sim 6.2, Python 3.12)
- 패키지 `cheondung_lab.zip` → `cheondung` 폴더를 `isaaclab_tasks/core/velocity/config/`에 복사. 태스크 `Isaac-Velocity-Flat-Cheondung`.
- 로봇: UrdfFileCfg로 URDF 직접 변환(fix_base False, mimic 관절 드라이브 없음). 경로는 `CHEONDUNG_URDF` 환경 변수 또는 cfg 기본값.
- 액추에이터: hip/knee = `CoupledKneeDCMotor` (모터 공간 PD + 토크-속도 한계, knee 모터 = hip + knee, 관절 토크 τ_hip = t_h + t_k). roll = DCMotor. armature 대각 근사 hip 0.059, knee 0.023, roll 0.026. Kp 20, Kd 0.6. stall = 3×effort 임시.
- 관측(정책): 각속도, 중력 방향, 명령, 관절 12개 위치·속도, 이전 행동. critic만 몸통 선속도 추가. 50 Hz (dt 5 ms × 4).
- 명령 범위: Go2 기본(±1.0)의 60% → vx, vy, yaw 모두 ±0.6 (KJ 결정, 마지막에 재조정).
- 물리: PhysX (mimic 확인된 엔진). 리셋 시 mimic 관절을 무릎에 맞춰 같이 설정.
- 결정: 엔코더는 RTR 대신 주기 전송으로 바꿀 예정, CAN 비트레이트 상향은 어려움. 배터리 6S, 최대 속도는 실측 예정.

## 출력 파일 (/mnt/user-data/outputs, 세션 컨테이너)
- `cheondung_description.zip`, `cheondung_lab.zip`, `cheondung_mass_properties.csv`, `cheondung_links.zip`
- 이미지: `cheondung_urdf_check.png`, `cheondung_links_overview.png`, `cheondung_links_test_pose.png`, `cheondung_leg_joints_annotated.png`, `cheondung_hip_roll_3d.png`, `cheondung_bearings.png`, `part_153.png`, `outer_plates.zip`

## CAD 메모
- body 126 (0.42 cm³)이 로봇 위 180 mm에 떠 있음 → 링크에서 제외.
- RL 바깥 허벅지 판(269, 55.1 cm³)이 나머지(44.1)와 다른 버전, RL 크랭크 판+캡은 한 덩어리.
- RR에만 고관절 벨트 아이들러(베어링 482 + 허브 483) 있음.
- 무릎 사이클로이드 링 핀이 오른쪽 모듈 13개, 왼쪽 17개로 모델링됨.
- STEP 내보내기 시 몸통 프레임(47)은 뒤집어 써야 정상으로 읽힘.

## 남은 입력 (KJ)
- ODrive current_lim, vel_limit, pos_gain, vel_gain, vel_integrator_gain, torque_constant, phase_resistance
- 6S에서 실측한 최대 관절 속도
- (선택) 6010·XDrive Mini·MW-AHRSv1 실측 무게
