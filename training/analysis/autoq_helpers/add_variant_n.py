"""One-off: add the S2R11n variant (config class, gym registration, runner cfg) next to S2R11m."""
import re

p = 'teacher_student_env_cfg.py'; s = open(p, encoding='utf-8').read()
i = s.index('class CheondungRoughStudentS2R11mEnvCfg')
m = re.search(r'\n\n\n# ', s[i:])
e = i + m.start() if m else len(s.rstrip('\n'))
add = '''


# ---- S2R11n (2026-12-09 06:05) --------------------------------------------------------------------------------
# S2R11m (weight -2.0, back_weight 0.25) brought the touchdown speed below 29600 on all legs (0.33/0.26/0.38/0.30)
# but the backward drag came back on FL / RR (approach 126 / 131 deg, overshoot 11.9 / 10.1 mm) and FR apex fell
# to 37 mm. Seed repeats of the l and m evals (seeds 1, 2) agree within +-0.02 m/s, +-10 deg, +-1 mm, so these
# differences are real. S2R11n keeps the downward part of m and restores the backward part of l:
# weight -2.0 with back_weight 0.5 (down 2.0 as m, backward 1.0 as l).
S2R11N_TOUCHDOWN = dict(weight=-2.0, back_weight=0.5)


@configclass
class CheondungRoughStudentS2R11nEnvCfg(CheondungRoughStudentS2R11mEnvCfg):
    """S2R11n: downward touchdown cost of S2R11m with the backward touchdown cost of S2R11l."""

    def __post_init__(self):
        super().__post_init__()
        self.rewards.touchdown_velocity.weight = S2R11N_TOUCHDOWN["weight"]
        self.rewards.touchdown_velocity.params["back_weight"] = S2R11N_TOUCHDOWN["back_weight"]'''
open(p, 'w', encoding='utf-8', newline='').write(s[:e] + add + s[e:])

p = '__init__.py'; s = open(p, encoding='utf-8').read()
i = s.index('gym.register(\n    id="Isaac-Velocity-Rough-StudentS2R11m-Cheondung"'); e = s.index('\n)\n', i) + 3
open(p, 'w', encoding='utf-8', newline='').write(s[:e] + '\n' + s[i:e].replace('S2R11m', 'S2R11n') + s[e:])

p = 'agents/rsl_rl_ppo_cfg.py'; s = open(p, encoding='utf-8').read()
t = 'experiment_name = "cheondung_student_s2r11m"\n'
i = s.index('@configclass\nclass CheondungStudentS2R11mPPORunnerCfg'); e = s.index(t, i) + len(t)
blk = s[i:e].replace('S2R11mPPO', 'S2R11nPPO').replace('s2r11m', 's2r11n').replace(
    'S2R round 11m (S2R11l + touchdown cost on the downward speed)',
    'S2R round 11n (S2R11m downward touchdown cost + S2R11l backward touchdown cost)')
open(p, 'w', encoding='utf-8', newline='').write(s[:e] + '\n\n' + blk + s[e:])
