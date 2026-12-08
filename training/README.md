# 학습 코드

Isaac Lab 3.0 위에 얹어 쓰는 천둥 전용 태스크와 스크립트입니다. Isaac Lab 자체는 포함하지 않습니다.

## 설치

1. [Isaac Lab](https://github.com/isaac-sim/IsaacLab) 3.0을 설치합니다 (이 프로젝트는 `release/3.0.0`, uv 환경을 사용).
2. `isaaclab_cheondung/` 폴더의 내용을 아래 위치에 `cheondung`이라는 이름으로 복사합니다.
   `IsaacLab/source/isaaclab_tasks/isaaclab_tasks/core/velocity/config/cheondung/`
3. `isaaclab_scripts/`의 파일을 `IsaacLab/scripts/`에 복사합니다.
4. URDF 경로를 환경 변수로 지정합니다. `CHEONDUNG_URDF=<이 저장소>/description/urdf/cheondung.urdf`

## 구성

| 파일 (`isaaclab_cheondung/`) | 내용 |
|---|---|
| `cheondung_cfg.py` | 로봇 에셋 설정 (URDF, 초기 자세, 액추에이터) |
| `actuators.py` | 실기 처프 시험에 맞춘 액추에이터 모델 (마찰, 지연, 백래시, 속도에 따른 토크 한계) |
| `rough_env_cfg.py`, `flat_env_cfg.py` | 기본 속도 추종 환경 |
| `teacher_student_env_cfg.py` | 교사–학생 환경과 S2R 라운드별 변형 (이름 끝의 S2R9, S2R11l 등) |
| `rewards.py`, `observations.py`, `commands.py`, `events.py`, `disturbances.py`, `curriculum.py`, `terrains.py` | 보상·관측·명령·무작위화·외란·커리큘럼·지형 |
| `emote_*.py`, `tilt_*.py` | 동작·자세 기울이기 정책용 환경 |
| `agents/rsl_rl_ppo_cfg.py` | PPO 설정 |

등록된 태스크 이름은 `__init__.py`에 있습니다 (예: `Isaac-Velocity-Rough-StudentS2R9-Cheondung`).

## 실행 예

```
uv run --extra isaacsim python scripts/reinforcement_learning/train.py --task Isaac-Velocity-Rough-StudentS2R11l-Cheondung --viz none physics=isaacsim_physx --checkpoint <이전 모델.pt> --max_iterations 1000
uv run python scripts/cheondung_export_policy.py --ckpt logs/rsl_rl/<실험>/<실행>/model_N.pt
```

| 스크립트 (`isaaclab_scripts/`) | 내용 |
|---|---|
| `cheondung_export_policy.py` | 체크포인트를 Pi용 `policy_*.npz`로 내보내기 |
| `cheondung_sim_log.py` | 로봇 로그와 같은 형식의 시뮬레이션 보행 로그 생성 |
| `cheondung_terrain_check.py`, `cheondung_stairs_check.py` | 지형·계단·밀림 평가 |
| `cheondung_chirp_replay.py`, `cheondung_hold_replay.py` | 실기 처프·정지 시험을 시뮬레이션에서 재생 (액추에이터 맞춤) |
| `cheondung_make_*_init.py`, `cheondung_set_std.py` | 교사→학생 등 단계 전환용 초기 가중치 생성 |
| `cheondung_autoq.py` | 작업 큐 실행기 (JSON 작업을 순서대로 실행) |
| `cheondung_keyboard.py` | 키보드로 조종하며 보기 |

## `analysis/`

- `logan/`: 로봇 로그 분석 (순기구학으로 발끝 궤적, 착지, 지연 비교).
- `wrep/`: 로봇 보행 재생과 모델 비교. `round_report.py`가 라운드 결과 표(착지 접근각·넘침·하강속도·스윙 높이·속도 추종·지형)를 만듭니다.
- `autoq_helpers/`: 큐에 작업을 넣고 ETA를 보는 보조 스크립트.

### 경로 설정

분석 스크립트는 경로를 직접 적지 않고 [`analysis/cheondung_paths.py`](analysis/cheondung_paths.py)에서 가져옵니다. 아래 순서로 찾습니다.

1. 환경 변수
2. `analysis/paths_local.json` (git에 올리지 않는 개인 설정. `paths_local.example.json`을 복사해 수정)
3. 기본값

| 항목 | 환경 변수 | `paths_local.json` 키 | 기본값 |
|---|---|---|---|
| Isaac Lab 위치 | `CHEONDUNG_ISAACLAB` | `isaaclab` | `~/IsaacLab` |
| 로봇 로그 폴더 | `CHEONDUNG_ROBOT_LOGS` | `robot_logs` | `training/data/robot_logs` |
| 임시 파일 폴더 | `CHEONDUNG_CACHE` | `cache` | `training/cache` |
| URDF (학습 설정용) | `CHEONDUNG_URDF` | — | `~/cheondung/description/urdf/cheondung.urdf` |
