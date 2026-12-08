# 모터 드라이버 (Makerbase (MKS) XDrive Mini)

관절 12개 모두 Makerbase (MKS) XDrive Mini 한 장씩을 씁니다. 공식 ODrive가 아니며, ODrive 0.5.1을 바탕으로 한 커스텀 펌웨어가 올라가 있습니다.

> 공식 ODrive 펌웨어를 올리거나 `odrivetool dfu`를 파일 없이 실행하면 안 됩니다. 반드시 이 폴더의 펌웨어 파일을 지정해야 합니다.

## 사양 (이 로봇에서 쓰는 기준)

| 항목 | 값 |
|---|---|
| 축 수 | 1 (보드당 모터 1개) |
| 펌웨어 | ODrive 0.5.1 기반 커스텀 (`firmware/CustomFirmware.*`) |
| 추가 기능 | 엔코더 값 자동 송신 (CAN, 50 Hz) |
| 엔코더 | 보드 내장 AS5047, SPI 절대형, 14 bit (16384 cpr). 부팅 때마다 오프셋 보정 |
| 통신 | CAN 250 kbit/s (ODrive CAN Simple 프로토콜), 설정은 USB |
| 노드 번호 | hip·knee 0x10–0x17, roll 0x18 0x19 0x20 0x21 |
| 입력 전압 설정 | 저전압 차단 18 V, 과전압 차단 56 V (배터리 6S 22.2 V) |
| 전류 한계 | 20 A (`current_lim`), 측정 범위 60 A (`requested_current_range`) |
| 제동 저항 설정 | 2 Ω |
| 설정 도구 | `odrivetool` (파이썬 패키지 `odrive==0.5.1.post0`) |

보드 자체의 정격(최대 전류·전압)은 제조사 자료를 따릅니다. 위 표는 이 로봇의 설정값입니다.

## 파일

| 파일 | 내용 |
|---|---|
| `firmware/CustomFirmware.hex` | 펌웨어. `odrivetool dfu` 용 |
| `firmware/CustomFirmware.bin` | 펌웨어. `dfu-util` 용 (부팅 불가 상태 복구) |
| `firmware/CustomFirmware.elf` | 같은 펌웨어의 ELF |
| `config/roll.txt` | roll 액추에이터 설정 (5010 360KV, 36:1) |
| `config/hip.txt` | hip 액추에이터 설정 (DJI 6010 130KV, 20:1) |
| `config/knee.txt` | knee 액추에이터 설정 (DJI 6010 130KV, 16:1) |
| `config/backups/*.json` | 위 설정의 출처인 `odrivetool backup-config` 원본 |
| `config/odrive_config.txt` | 예전 메모 기준 설정 명령 모음 (참고용, 게인이 현재와 다름) |

설정 파일은 `odrivetool`에서 한 줄씩 넣는 명령 모음입니다. 세 종류가 다른 항목은 파일 위쪽 "DIFF" 블록에 모았고, 나머지는 세 파일이 같습니다.

## 액추에이터별 설정

다른 항목:

| 항목 | roll (5010) | hip (6010) | knee (6010) |
|---|---|---|---|
| 속도 게인 `vel_gain` | 0.00507 | 0.00507 | 0.00593 |
| 속도 한계 `vel_limit` | 200 | 140 | 200 |
| 회생 전류 한계 `dc_max_negative_current` | −8 A | −3 A | −8 A |
| 상 저항 `phase_resistance` | 0.211 Ω | 0.200 Ω | 0.200 Ω |
| 상 인덕턴스 `phase_inductance` | 65 µH | 94 µH | 94 µH |
| 극쌍 수 `pole_pairs` | 7 | 7 | 10 (확인 필요) |
| 노드 번호 | 0x18 0x19 0x20 0x21 | 0x10 0x12 0x14 0x16 | 0x11 0x13 0x15 0x17 |

같은 항목:

| 항목 | 값 |
|---|---|
| 위치 게인 `pos_gain` | 33.3 |
| 속도 적분 게인 | 0 |
| 전류 한계 / 측정 범위 | 20 A / 60 A |
| 토크 상수 설정 | 0.04 |
| 보정 전류 | 5 A |
| 엔코더 | SPI 절대형(AS5047), 16384 cpr, 대역 3000 |
| 원점 복귀용 궤적 한계 | 속도 70, 가속 250, 감속 170 |
| 전압 차단 | 18 V / 56 V |
| 제동 저항 | 2 Ω |
| CAN | 250 kbit/s |
| 부팅 시 | 엔코더 오프셋 보정 후 폐루프 진입 |

주의:

- 상 저항과 인덕턴스는 드라이버가 보정 때 측정한 값입니다. hip과 knee는 같은 모터라 같습니다.
- 값은 백업 파일에서 읽은 것이며, 로봇의 현재 값과 대조하지는 않았습니다.
- knee의 출처 파일은 이름은 FL knee인데 안의 노드 번호가 18(0x12)이고 극쌍 수가 10입니다. knee 드라이버에서 직접 확인이 필요합니다.

## 설정·복구 순서 (요약)

1. 드라이버 하나만 USB로 연결합니다.
2. 현재 설정을 먼저 저장합니다: `odrivetool backup-config xdrive_before.json`
3. 설정 복구: `odrivetool restore-config config/backups/xdrive_node0x12_RRhip.json` 후 노드 번호를 맞추고 `odrv0.save_configuration()`
4. 백업이 없으면 관절 종류에 맞는 `config/roll.txt` · `hip.txt` · `knee.txt`를 한 줄씩 입력합니다.
5. 펌웨어 재설치: `odrivetool dfu firmware/CustomFirmware.hex`
6. 부팅이 안 되는 보드는 DFU 모드로 넣고 `dfu-util -a 0 -s 0x08000000:leave -D firmware/CustomFirmware.bin`

## 라이선스

펌웨어 바이너리는 ODrive 0.5.1(MIT 라이선스, ODrive Robotics)을 바탕으로 한 제3자 결과물이며, 이 저장소의 라이선스 대상이 아닙니다.
