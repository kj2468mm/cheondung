# 로봇 코드

## `pi/` — Raspberry Pi 4B (제어)

| 파일 | 역할 |
|---|---|
| `can_do_rl_f.py` | 시작 파일. 드라이버 점검 → 원점 잡기 → 일어서기 → 정책 실행 모드. `CTRL_VER`로 버전 표시 (현재 RL33) |
| `rl_ctrl.py` | 50 Hz 제어 루프: 관측 구성, 정책 실행, 명령 처리, 안전 정지, 로그 저장, 조종기 텔레메트리 |
| `rl_io.py` | CAN 입출력: 엔코더·IMU 수신, 관절 목표 송신, 관절각 ↔ 모터각 변환 |
| `rl_policy.py` | 내보낸 정책(`policy_*.npz`)을 numpy만으로 실행 |
| `rl_odo.py`, `rl_slip.py` | 다리 오도메트리, 미끄러짐 감지 |
| `leg_body_guard.py` | 다리–몸통 충돌 방지용 관절 한계 |
| `face.py` | 표정 표시 |
| `can_check.py`, `node_wiggle.py` | 버스·노드 점검 도구 |
| `merge_rl_parts.py` | 전원이 끊겨 조각으로 남은 로그 합치기 |
| `policy_s2r9b_29600.npz` | 현재 로봇에 올라가 있는 보행 정책 |
| `policy_emote_*.npz`, `policy_tilt_*.npz` | 동작(인사·앉기·손 흔들기)과 자세 기울이기 정책 |

- 드라이버 노드: hip·knee `0x010`–`0x017` (RL, RR, FL, FR 순으로 hip, knee), roll `0x021` RL, `0x020` RR, `0x019` FL, `0x018` FR. CAN1 250 kbit/s, 엔코더 자동 송신 50 Hz.
- IMU: CAN0 500 kbit/s.
- 조종기 UART: `m,vx,vz,vr,tr,tp,ty,a,h` 프레임 수신, `<T,...>` 상태 / `<E,code,text>` 오류 송신. 자세한 형식은 [`../docs/cheondung_telemetry_protocol_2026-12-01.md`](../docs/cheondung_telemetry_protocol_2026-12-01.md), [`../docs/controller_bridge_link.md`](../docs/controller_bridge_link.md).
- Pi에서는 systemd 서비스(`quad.service`)로 부팅 시 `can_do_rl_f.py`가 실행됩니다.
- **빠진 파일**: `can_do_rl_f.py`가 불러오는 `fuc_io` 모듈(LED 등 보조 입출력)은 이 저장소에 아직 없습니다. Pi에 있는 원본을 추가할 예정입니다.

## `bridge_esp32/` — 블루투스 브리지

XIAO ESP32-C3에 MicroPython으로 올리는 `main.py`. 휴대폰과는 BLE(Nordic UART 서비스, 이름 `QUAD`), Pi와는 UART 115200으로 연결합니다.

## `jetson/` — Jetson Nano (뎁스)

| 파일 | 역할 |
|---|---|
| `depth_pipeline.py` | D415 + D405 뎁스 → 전처리(8배 축소, 80×46, 범위 밖은 최대 거리) → TensorRT 인코더 → 요약값 32개를 UDP로 Pi에 전송 (10 Hz) |
| `depth-pipeline.service` | 위 프로그램의 자동 실행 서비스 |
| `robot_link_addr.sh`, `robot-link-addr.service` | 공유기 없이도 Pi와 통신하도록 고정 주소 유지 |
| `make_test_encoder.py` | 속도 시험용 임시 인코더(ONNX) 생성 |
| `depth_snapshot.py`, `depth_grab_test.py`, `depth_rate_test.py` | 카메라 점검 |
| `rs_build.sh` | JetPack 4.6에서 librealsense 2.54.2 빌드 |

- 환경: L4T R32.7.1, Python 3.6, TensorRT 8.2 (pycuda 없이 ctypes로 CUDA 메모리 사용).
- 로봇 내부 유선 주소: Pi `10.0.0.1`, Jetson `10.0.0.2`. 패킷 형식은 `depth_pipeline.py` 머리말, Pi 쪽 적용 계획은 [`../docs/pi_depth_link_plan.md`](../docs/pi_depth_link_plan.md).
- 현재 인코더는 무작위 가중치의 자리 표시용이며, 정책은 아직 이 값을 쓰지 않습니다.

## `pi_tools/`

`drives_closed_loop.py` (현재 위치를 목표로 넣고 드라이버를 폐루프로 전환), `latent_recv_test.py` · `depth_link_log.py` (Jetson 패킷 수신 시험·기록).
