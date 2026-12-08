# 천둥 작업 인계 (2026-10-19)

새 작업(세션)에서 이 문서를 먼저 읽고 이어서 진행한다. 이전 클라우드 세션의 대화·작업 흐름 요약이다.

## 작업 규칙 (사용자 요청)
- 답변은 한국어. **코드의 주석·출력 문자열은 영어만** (한글 금지).
- 수식은 일반 표기 + 아래 줄에 한글(HWP) 수식 편집기 문법으로도 쓴다.
- 조종기(index.html)를 바꿀 때마다 UI의 버전 표시를 올린다. **현재 v14**, 다음 변경은 v15.
- 라즈베리파이 코드 수정 전 git 커밋, 실행/서비스 재시작은 사용자에게 물어보고 한다.
- 단위·제한값을 바꿀 때는 **조종기 → ESP32 → 라즈베리파이 세 곳을 같이** 확인한다 (ESP32 제한값 누락으로 오래 헤맨 전례).

## 시스템 구성
- Raspberry Pi 4B, 사용자 `pi`, 메인 코드 `/home/pi/Downloads/can_do_lg_sync.py` (git, 첫 커밋 `308c3a8`, 1658줄). 자동 실행 `quad.service`.
- can1 250k: 모터 12개 (MKS XDrive Mini, ODrive 0.5.x 커스텀 펌웨어). `idl = 0x010~0x017` (hip/knee), `sidl = 0x018, 0x019, 0x020, 0x021` (roll).
- can0 500k: MW-AHRS IMU (현재 **정방향 장착**). sync 0x33 acc/1000 g, 0x34 gyr/10 °/s, 0x35 ang/100 °.
- 조종기: 휴대폰 웹앱 GitHub Pages `https://kj2468mm.github.io/quad-ctrl/` (저장소 `kj2468mm/quad-ctrl`, 직접 push 가능했음). → BLE → ESP32C3(MicroPython `esp32_bridge.py`, 이제 **값 제한 없음**, 링크 타임아웃 600 ms만 유지) → UART `/dev/ttyAMA3` 115200 → 파이 `parse_line` (`LIM vx 600, vz 300, vr 20, tr 15, tp 7, ty 12`).
- 조종기 현재 값: VX ±300, BOOST 500/300, VZ_MAX 250, VR 20, WALK_UP 0.17 s / WALK_DN 0.42 s, TILT_FULL 0.3 s.

## 펌웨어/프로토콜 주의
- CANSimple dispatch 0x002~0x018만. 0x00F는 vel_limit만, 게인 변경 명령 없음.
- **0x00C(Set_Input_Pos)는 DLC 검사 없음 → 항상 8바이트 `<fhh`(pos, vel_ff=0, torque_ff=0)로 보낼 것.** 4바이트면 뒤쪽 쓰레기가 피드포워드로 들어가 떨림 가능 → `pos_msg(node, pos)` 헬퍼 도입함.
- Reboot 0x016, Clear_Errors 0x018 (데이터 없음). 예: `cansend can1 216#`.
- 호밍 후 축은 TRAP_TRAJ(3,5), 기본 자세 뒤 PASSTHROUGH(3,1).

## 메인 코드 구조 (최신 __9_ 기준 + 이후 수정)
- 좌표 2층: 기본 `state_x/y/z[4]` + 보정 `add_x/y/z[4]` (절대 오프셋, 0=없음). `leg_to_3d`는 기본만 기록(`TL_RUN` 전에는 즉시 전송), `out_legs()`가 tick 끝에 base+add → `_ik_send`(IK, 범위 초과 시 clamp + `reach` 출력) → CAN.
- 마스터 타임라인 TICK 0.02 s: `update_cmd()` → `timeline_tick(tl_t)` → `corr_update()`(빈 훅) → `out_legs()`. `gait_tick`의 dt는 TICK 고정.
- 상태: ST_WALK(gait_tick이 settle할 때까지 소유), 걷기 입력 시 중립 자세 복귀(seg_*) 후 보행 시작, ST_TILT/ST_IDLE은 `pose_follow`(1차 추종 τ 0.05 s, 속도 상한 400 mm/s)로 끊김 없이 추종.
- 보행: `GAIT_T 0.7, DUTY 0.65, L_MAX 200, V_SLEW 400, W_SLEW 90, PH_OFF (0,.5,.5,0)`. 속도 상한 = L_MAX/(DUTY·GAIT_T). 35 tick 홀수라 B쌍이 반 tick 어긋남 → 0.72/0.68 권장 또는 착지 스냅.
- `warm_cache()`는 1~160만 → L_MAX 200이면 `range(1,221)` 권장.
- `gait_l`은 try/finally (예외 시에도 leg_state=1).

## 진행 중 / 다음 할 일
1. PC에 Claude 데스크톱 로컬 작업으로 연결 → PC에서 ed25519 키 생성 → 파이에 공개키 등록 (비밀번호 입력 단계는 사용자가 직접).
2. 첫 호밍 전 모터 확인 루프(현재 RTR 0x014 응답 여부)를 **에러 검사**로 교체: heartbeat 0x001(`<IBBBB` axis_err, state, motor/encoder/controller flag) + RTR 0x003(motor err) + RTR 0x004(encoder err). 응답이 있어도 에러면 '응답 없음'과 동일 처리(재시도, 부저 1회). `node_check(node)` 초안 있음.
3. 떨림 원인 확인: 0x00C 8바이트 적용 여부, 필요 시 값이 바뀔 때만 전송.
4. 보류: IMU 기반 CoM 이동(com_x/com_z) 기능은 **사용자 요청으로 전부 제거됨**. 나중에 `corr_update()`의 add_* 층으로 다시 넣을 예정. CoM 높이 추정: 관절 평면 위 ≈ 10 mm(CAD), 시험값 60 mm로 쓰기로 했었음.
5. 확인 필요: CAD상 앞뒤 hip 간격 301.5 mm인데 코드 `leg_mount`는 ±axl_x(=±301.5)라 603 mm로 계산 → 회전·피치 틸트 영향 가능.

## 별도 도구 (outputs)
- `motor_reboot.py`: can1 모터 리부트/에러 클리어/응답 확인 (`--check`, `--clear`, `--legs`, `--wait`).
- 시각화 아티팩트: gait_tick 시뮬레이터, IMU 보정 개념, CoM 이동 보정, Trot Overlap Timeline.
