# 천둥 라즈베리파이 코드 변경 정리 (2026-10-19 ~ 10-25)

기준 파일: `/home/pi/Downloads/can_do_lg_sync.py` (커밋 `308c3a8` → `290379b` → 이후 수동 수정)
조종기: `kj2468mm/quad-ctrl` v29 (VX ±350, BOOST 500, VZ 150, VR 45, TR 20, TP 14, TY 21, TILT_FULL 0.125 s, YAW_FULL 0.3 s, 점프 버튼 a=1)

## A. 적용 확인됨 (10-19 09:04 파이 파일 기준)
- 1083 `axl_x = 301.5/2` — 앞뒤 hip 전체 간격 301.5 mm의 절반 (기존 301.5는 2배 오류)
- 1085 `axl_z = 99/2` — 좌우 hip 전체 간격 99 mm의 절반
- 1259 `warm_cache` `range(1, 251)` — L_MAX 200 + 여유
- 88 `LIM` `tr 20, tp 14, ty 21` (ty 121 오타 수정 확인), `vr 30`
- 1425 `TR_MAX, TP_MAX, TY_MAX = 20, 14, 21`

## B. 3곳 일치 확인 필요
- 조종기 VR_MAX가 45로 올라감 → 파이 `LIM 'vr'`이 45 이상인지 확인 (10-19 기준 30)
- 조종기 VX 350 / BOOST 500, VZ 150 → 파이 `LIM vx 600, vz 300`이면 문제 없음
- ESP32 브리지는 값 제한 없음

## C. 제안했고 적용 여부 미확인
- `POSE_V_MAX` 400 → 약 1100 (TILT_FULL 0.125 s를 살리려면)
- 정리 파일 `can_do_lg_sync_clean.py`: 미사용 함수 10개(do_tilt, gait_c, gait_l, wait_legs, wait_arrive, leg_targets, read_pos, rot_delta, test_seq, cmd_touch)와 변수 삭제. 적용 시 axl_y, addc, `update_cmd`의 `addc = c['a']`가 지워지므로 아래 D·F에서 다시 넣어야 함

## D. 경사 CoM 보정 (`corr_update`, CARA 2.0 방식)
- `axl_y = 60` (hip 평면 위 CoM 높이)
- h = pre_y + ad_y + axl_y, tx = h·tan θ/cos φ, tz = −h·tan φ, add_x = _cx, add_z = _cz·_sg
- IMU_SR = −1, IMU_SP = −1 (IMU: pitch 앞 내려가면 −, roll 오른쪽으로 돌면 −)
- 이동은 네 발 지지일 때만 (`if not any(in_swing)`), 보행 중 COM_RATE_WALK
- 필터: COM_FC / COM_FC_WALK, 시뮬레이션상 각도만 방식은 0.1–0.15 Hz 권장 (0.2 이상은 밀림에 넘어짐, 1 Hz 이상 발산)
- 각속도 항(다리 길이 회전)은 실기에서 난리 → 제거, 부호 확인 후 재도입 검토
- 점프 중 정지: `if not any(in_swing) and st != ST_JUMP:`

## E. CAN 안정화
- 9–14행: subprocess 3 s timeout으로 `ip link set`, `restart-ms 100` 추가 (드라이버 멈춤 시 프로그램이 멈추지 않게)
- `can_sender`: `can1.send(msg, timeout=0.01)` + CanError 예외 처리 (송신 스레드가 죽지 않게)
- 10-22 can1 RX/TX 0 + `ip link` 멈춤 → 재부팅으로 해결, 원인 미확인 (`journalctl -k -b -1`)

## F. 점프 (`ST_JUMP`)
- 상태 `ST_JUMP = 3`, 상수 JUMP_ACT 1, JUMP_DOWN −50, JUMP_UP 50(무릎 한계로 약 +45에서 잘림, 40 권장), JUMP_RES 4, JUMP_HOLD 0.15, JUMP_TOL 0.10 turn, JUMP_T_MAX 0.6
- `pos_msg`에서 `last_tgt[node]` 기록
- 무릎 0x009 전용 소켓 `_knee_bus`, `knee_poll()`, `knees_arrived()`
- `jump_tick`: 높이 n → −50(pose_follow) → 정지 → +50(JUMP_RES) → 무릎 도달/타임아웃 → n(JUMP_RES, 타임아웃이면 0.3 s 권장)
- `timeline_tick`: `a` 상승 에지 + ST_IDLE + mode 0 + 이동 0일 때 시작, ST_JUMP 중 다른 입력 무시
- `update_cmd`에 `addc = c['a']` 필요

## G. 진단·시각화 (선택)
- `plot_send()` UDP + `plot_view.py`(pyqtgraph, 값마다 행 분리)
- `iq_watch(PLOT_LEG)` 무릎 Iq 50 Hz 별도 소켓, lift/iq/swing 동시 출력
- `diag_can.py` 수동 CAN 감시 (heartbeat, 축 에러, 버스 부하)
