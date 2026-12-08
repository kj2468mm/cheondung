# 천둥 (Cheondung)

직접 설계·제작한 12자유도 4족 보행 로봇과, 그 로봇을 강화학습으로 걷게 하는 데 쓴 코드 전체입니다.
하드웨어(CAD·URDF), 로봇에서 도는 코드(Raspberry Pi · Jetson Nano · ESP32), 학습 코드(Isaac Lab), 분석 도구, 작업 기록 문서를 한 저장소에 모았습니다.

*Cheondung is a custom-built 12-DOF quadruped robot (11.1 kg) that walks with a reinforcement-learning policy trained in Isaac Lab and executed on a Raspberry Pi 4B at 50 Hz. This repository holds the hardware description (CAD, URDF), the on-robot code, the training configuration, the analysis tools and the engineering notes. Most documents are in Korean; code and comments are in English.*

<p align="center">
  <img src="media/cheondung_front.jpg" width="48%" alt="Cheondung front view">
  <img src="media/cheondung_rear.jpg" width="48%" alt="Cheondung rear view">
</p>

영상: [`media/`](media) 폴더 — [1](media/video_2236.mp4) · [2](media/video_2273.mp4) · [3](media/video_2400.mp4) · [4](media/video_2403.mp4) · [5](media/video_2410.mp4)

## 한눈에 보기

| 항목 | 내용 |
|---|---|
| 자유도 | 12 (다리당 roll · hip · knee) |
| 질량 | 11.1 kg (배터리 포함) |
| 서 있는 높이 | 약 240 mm (hip 축 기준 발끝까지 245 mm) |
| 모터 | hip · knee: DJI 6010 130KV ×8, roll: 5010 360KV ×4 |
| 감속 | hip 20:1 (유성 5:1 + 벨트 4:1), knee 16:1 (사이클로이드), roll 36:1 (사이클로이드 18:1 + 벨트 2:1) |
| 모터 드라이버 | Makerbase (MKS) XDrive Mini ×12 (ODrive 0.5.1 기반 펌웨어), CAN 250 kbit/s |
| IMU | MW-AHRS, CAN 500 kbit/s |
| 제어 컴퓨터 | Raspberry Pi 4B (정책 50 Hz, CAN, IMU) |
| 인지 컴퓨터 | Jetson Nano 4 GB + RealSense D415 · D405 (뎁스, 준비 단계) |
| 조종 | 휴대폰 웹 페이지 (Web Bluetooth) → ESP32-C3 브리지 → UART → Pi |
| 배터리 | 6S (22.2 V) 5200 mAh |
| 재료 | 감속기 부품 PPA-CF, 다리 링크 프레임 PA12-CF, 나머지 PLA, 발 TPU 85A (3D 프린팅) |
| 학습 | Isaac Lab 3.0, rsl_rl PPO, 교사–학생 구조, 실기 처프 시험으로 맞춘 액추에이터 모델 |

## 폴더 구성

| 폴더 | 내용 |
|---|---|
| [`hardware/`](hardware) | 조립 CAD (STEP), 구동계·전장 설명 |
| [`media/`](media) | 사진, 보행 영상 |
| [`description/`](description) | URDF, 메시, 액추에이터 설정 (29 링크, 구동 관절 12, 평행링크 mimic 16) |
| [`robot/pi/`](robot/pi) | Pi에서 도는 제어 코드와 배포된 정책 파일 |
| [`robot/bridge_esp32/`](robot/bridge_esp32) | 블루투스 ↔ UART 브리지 (XIAO ESP32-C3, MicroPython) |
| [`robot/jetson/`](robot/jetson) | 뎁스 카메라 파이프라인 (캡처 → 전처리 → TensorRT → Pi로 전송), 서비스 파일 |
| [`robot/pi_tools/`](robot/pi_tools) | Pi에서 쓰는 점검·시험 스크립트 |
| [`training/isaaclab_cheondung/`](training/isaaclab_cheondung) | Isaac Lab 태스크 설정 (환경, 보상, 액추에이터 모델, 지형, 커리큘럼) |
| [`training/isaaclab_scripts/`](training/isaaclab_scripts) | 평가·내보내기·작업 큐 스크립트 |
| [`training/analysis/`](training/analysis) | 로봇 로그 분석, 시뮬레이션–실기 비교, 결과 표 생성 |
| [`docs/`](docs) | 설계·시험·결과 기록 |

조종기 웹 페이지는 별도 저장소에 있습니다: [kj2468mm/quad-ctrl](https://github.com/kj2468mm/quad-ctrl)

## 전체 구조

```
휴대폰 (웹 조종기, Web Bluetooth)
      │  BLE (Nordic UART)
ESP32-C3 브리지
      │  UART 115200
Raspberry Pi 4B ── CAN1 250k ── 모터 드라이버 ×12
      │           └ CAN0 500k ── IMU
      │  이더넷 (UDP, 10 Hz)
Jetson Nano ── USB3 ── RealSense D415 · D405
```

- Pi는 50 Hz로 관절 엔코더·IMU를 읽고 정책을 계산해 관절 목표 위치를 보냅니다.
- 정책 출력은 발끝 위치 기준의 관절 목표이며, 드라이버가 위치 제어를 합니다.
- Jetson은 뎁스 두 장을 요약값 32개로 줄여 Pi에 보내는 역할입니다. 현재는 통신과 추론 경로까지만 만들어져 있고, 정책에는 아직 연결되지 않았습니다.

## 학습 방법 요약

1. **액추에이터 모델**: 실기에서 처프 신호로 관절을 흔들어 얻은 로그에 시뮬레이션을 맞췄습니다 (마찰, 지연, 백래시, 전기자 관성). 자세한 내용은 [`docs/cheondung_actuator_fit_log.local_copy.md`](docs/cheondung_actuator_fit_log.local_copy.md).
2. **교사–학생**: 지형 정보를 보는 교사를 먼저 학습하고, 고유수용 감각만 쓰는 학생으로 옮깁니다.
3. **실기 로그 비교 반복 (S2R 라운드)**: 로봇 보행 로그와 시뮬레이션 재생을 착지 속도·접근각·스윙 높이·속도 추종으로 비교하고, 차이가 나는 항목을 보상·무작위화에 반영해 다시 학습합니다. 라운드별 변경 내역은 [`docs/version_history.md`](docs/version_history.md).

## 사용 방법

각 폴더의 README에 있습니다.

- 학습 코드를 Isaac Lab에 넣는 방법: [`training/README.md`](training/README.md)
- 로봇 코드 구성과 실행: [`robot/README.md`](robot/README.md)
- 하드웨어: [`hardware/README.md`](hardware/README.md)

## 상태와 주의

- 진행 중인 개인 프로젝트입니다. 코드에 개발 PC 경로는 들어 있지 않습니다. Isaac Lab 위치와 로그 폴더는 환경 변수나 설정 파일로 지정합니다([`training/README.md`](training/README.md)).
- 로봇 코드는 이 로봇의 배선·노드 번호·영점에 맞춰져 있습니다. 다른 기체에 그대로 쓰면 위험합니다.
- 문서 폴더의 글은 작업하면서 쓴 기록이라 이후에 바뀐 내용이 있을 수 있습니다. 최신 내용은 `docs/version_history.md`의 마지막 행들을 기준으로 보세요.

## 라이선스

오픈소스로 공개합니다. 자세한 범위는 [`LICENSES/`](LICENSES/README.md)에 있습니다.

| 대상 | 라이선스 |
|---|---|
| 코드 (`robot/`, `training/`) | BSD-3-Clause |
| 하드웨어 (`hardware/`, `description/`) | CERN-OHL-P-2.0 |
| 문서·사진·영상 (`docs/`, `media/`) | CC BY 4.0 |

조립 STEP에 들어 있는 구매 부품 모델(RealSense, 모터 등)은 각 제조사의 것이며 위 라이선스 대상이 아닙니다.

## 출처

- 학습 코드는 [Isaac Lab](https://github.com/isaac-sim/IsaacLab) (BSD-3-Clause)의 속도 추종 태스크 구조를 바탕으로 작성했고, 해당 파일의 라이선스 표기를 유지합니다.
- 강화학습 구현은 [rsl_rl](https://github.com/leggedrobotics/rsl_rl)을 사용합니다.
