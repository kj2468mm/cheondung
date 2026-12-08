# 하드웨어

## CAD

- `cad/cheondung_end_f.step.zip` — 전체 조립 STEP (압축 해제 약 81 MB). 좌표 mm, x 앞 / y 왼쪽 / z 위, 서 있는 자세.
- URDF와 링크별 메시는 [`../description/`](../description)에 있습니다. 링크 분리와 질량 산정 근거는 [`../docs/cheondung_urdf_links_2026-11-18.md`](../docs/cheondung_urdf_links_2026-11-18.md).

## 구동계

| 관절 | 모터 | 감속 | 구성 |
|---|---|---|---|
| hip (허벅지 pitch) | 6010 | 20:1 | 유성 5:1 (sun 10T, planet 15T, ring 40T) → 13T 풀리 → 벨트 → 52T (4:1) |
| knee | 6010 | 16:1 | 2장 디스크 사이클로이드 (16 lobes / 17 pins) → 크랭크 → 평행링크. 모터각 = hip + knee |
| roll | 5010 | 36:1 | 사이클로이드 18:1 → 16T → 벨트 → 32T (2:1) |

- 다리는 평행링크 구조라 무릎 모터가 hip 모듈 안에 있습니다 (다리 끝 질량 감소).
- 사이클로이드 감속기는 3D 프린팅입니다. 측정한 유격: roll 약 7.7°, knee 약 5°, hip 약 0.7°.

## 질량

전체 11.1 kg (실측). 모델 기준 몸통 5.93 kg, 다리당 1.28 kg (hip 모듈 846 g, 허벅지 195 g, 크랭크 70 g, 정강이 63 g, 발 38 g 등).

## 재료

다리 프레임·hip 모듈 PAHT-CF, 몸통 PLA, 기어·사이클로이드 디스크·풀리 PPA-CF, 발 TPU 85A. 평행핀과 베어링은 강철.

## 전장

| 부품 | 내용 |
|---|---|
| 모터 드라이버 | MKS XDrive Mini ×12 (ODrive 0.5.1 기반 펌웨어, 엔코더 자동 송신 추가), CAN 250 kbit/s |
| 제어 | Raspberry Pi 4B, CAN 2채널 (드라이버 / IMU) |
| IMU | MW-AHRS (CAN 500 kbit/s) |
| 인지 | Jetson Nano 4 GB, RealSense D415 (전방) · D405 (근거리, 광축 기준 90° 회전 장착) |
| 내부 네트워크 | 기가비트 이더넷 분배기 (Pi ↔ Jetson) |
| 조종 링크 | XIAO ESP32-C3 (BLE ↔ UART) |
| 전원 | 6S 22.2 V 5200 mAh, 751 g, 교체식 2팩. Jetson은 5 V 강압 컨버터 |

## 공개 범위

CAD는 위 조립 STEP 하나만 공개합니다. 부품별 파일, 배선도, 부품 목록(BOM)은 포함하지 않습니다.
