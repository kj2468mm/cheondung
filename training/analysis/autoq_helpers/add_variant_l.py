"""One-off: add the S2R11l variant (config class, gym registration, runner cfg) next to S2R11k."""
import re

p = 'teacher_student_env_cfg.py'; s = open(p, encoding='utf-8').read()
i = s.index('class CheondungRoughStudentS2R11kEnvCfg')
e = i + re.search(r'\n\n\n# ', s[i:]).start()
add = '''


# ---- S2R11l (2026-12-09 01:40) --------------------------------------------------------------------------------
# S2R11k passes everything except 0.5 m/s tracking (0.94, needs 0.95) and FR touchdown speed (0.39 m/s, 29600 0.32).
# With the higher apex floor of j / k the FR foot comes down faster (h 0.28 -> j 0.41 -> k 0.39) while the touchdown
# cost stayed at the light -0.5 (episode sum -0.08 against -0.37 for the apex floor). S2R11l: S2R11k with the
# touchdown velocity cost doubled (-1.0); the apex floor keeps the swing height.
S2R11L_TOUCHDOWN_WEIGHT = -1.0


@configclass
class CheondungRoughStudentS2R11lEnvCfg(CheondungRoughStudentS2R11kEnvCfg):
    """S2R11l: S2R11k with a stronger touchdown velocity cost."""

    def __post_init__(self):
        super().__post_init__()
        self.rewards.touchdown_velocity.weight = S2R11L_TOUCHDOWN_WEIGHT'''
open(p, 'w', encoding='utf-8', newline='').write(s[:e] + add + s[e:])

p = '__init__.py'; s = open(p, encoding='utf-8').read()
i = s.index('gym.register(\n    id="Isaac-Velocity-Rough-StudentS2R11k-Cheondung"'); e = s.index('\n)\n', i) + 3
open(p, 'w', encoding='utf-8', newline='').write(s[:e] + '\n' + s[i:e].replace('S2R11k', 'S2R11l') + s[e:])

p = 'agents/rsl_rl_ppo_cfg.py'; s = open(p, encoding='utf-8').read()
t = 'experiment_name = "cheondung_student_s2r11k"\n'
i = s.index('@configclass\nclass CheondungStudentS2R11kPPORunnerCfg'); e = s.index(t, i) + len(t)
blk = s[i:e].replace('S2R11kPPO', 'S2R11lPPO').replace('s2r11k', 's2r11l').replace(
    'S2R round 11k (S2R11j + S2R11i roll cost)', 'S2R round 11l (S2R11k + stronger touchdown cost)')
open(p, 'w', encoding='utf-8', newline='').write(s[:e] + '\n\n' + blk + s[e:])
