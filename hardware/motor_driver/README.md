# 모터 드라이버 (MKS XDrive Mini)

관절 12개 모두 MKS XDrive Mini 한 장씩을 씁니다. 공식 ODrive가 아니며, ODrive 0.5.1을 바탕으로 한 커스텀 펌웨어가 올라가 있습니다.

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
| `config/odrive_config.txt` | 백업이 없을 때 `odrivetool`에서 한 줄씩 넣는 설정 명령 모음 |
| `config/xdrive_node0x12_RRhip.json` | RR hip (6010) 드라이버 설정 백업 |
| `config/xdrive_node0x18_FRroll.json` | FR roll (5010) 드라이버 설정 백업 |
| `config/xdrive_node0x19_FLroll.json` | FL roll (5010) 드라이버 설정 백업 |

백업 파일은 `odrivetool backup-config`로 드라이버에서 읽은 값 그대로입니다. 12개 중 3개만 있습니다. 다른 노드에 복구할 때는 복구 뒤 노드 번호(`axis0.config.can_node_id`)를 그 관절 번호로 바꿔야 하고, 6010용 백업을 5010 드라이버에(또는 반대로) 쓰면 안 됩니다.

`odrive_config.txt`의 값과 백업 파일의 값이 다른 항목이 있습니다(위치·속도 게인, 회생 전류 등). 실제 로봇 상태에 가까운 것은 백업 파일입니다.

## 주요 설정값 (백업 파일 기준)

| 항목 | 6010 (RR hip) | 5010 (roll) |
|---|---|---|
| 극쌍 수 `pole_pairs` | 7 | 7 |
| 전류 한계 `current_lim` | 20 A | 20 A |
| 전류 측정 범위 | 60 A | 60 A |
| 위치 게인 `pos_gain` | 33.3 | 33.3 |
| 속도 게인 `vel_gain` | 0.00507 | 0.00507 |
| 속도 적분 게인 | 0 | 0 |
| 속도 한계 `vel_limit` | 140 | 200 |
| 회생 전류 한계 `dc_max_negative_current` | −3 A | −8 A |
| 토크 상수 설정 | 0.04 | 0.04 |
| 부팅 시 | 엔코더 오프셋 보정 후 폐루프 진입 | 같음 |

## 설정·복구 순서 (요약)

1. 드라이버 하나만 USB로 연결합니다.
2. 현재 설정을 먼저 저장합니다: `odrivetool backup-config xdrive_before.json`
3. 설정 복구: `odrivetool restore-config config/xdrive_node0x12_RRhip.json` 후 노드 번호를 맞추고 `odrv0.save_configuration()`
4. 백업이 없으면 `config/odrive_config.txt`를 한 줄씩 입력합니다.
5. 펌웨어 재설치: `odrivetool dfu firmware/CustomFirmware.hex`
6. 부팅이 안 되는 보드는 DFU 모드로 넣고 `dfu-util -a 0 -s 0x08000000:leave -D firmware/CustomFirmware.bin`

## 라이선스

펌웨어 바이너리는 ODrive 0.5.1(MIT 라이선스, ODrive Robotics)을 바탕으로 한 제3자 결과물이며, 이 저장소의 라이선스 대상이 아닙니다.
