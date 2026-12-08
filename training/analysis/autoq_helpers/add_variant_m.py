"""One-off: add the S2R11m variant (config class, gym registration, runner cfg) next to S2R11l."""
import re

p = 'teacher_student_env_cfg.py'; s = open(p, encoding='utf-8').read()
i = s.index('class CheondungRoughStudentS2R11lEnvCfg')
e = i + re.search(r'\n\n\n# ', s[i:]).start()
add = '''


# ---- S2R11m (2026-12-09 03:45) --------------------------------------------------------------------------------
# S2R11l passes every criterion except FR touchdown speed (0.42 m/s, 29600 0.32): doubling the touchdown cost did
# not lower the downward speed (k 0.35/0.39/0.34/0.28 -> l 0.38/0.42/0.38/0.34). The cost is down^2 + back_weight *
# back^2 and the backward part is already small (approach 71-102 deg), so S2R11m moves the weight to the downward
# part: weight -2.0 with back_weight 0.25 (down x2 against l, x4 against k; backward part x0.5 against l = k).
S2R11M_TOUCHDOWN = dict(weight=-2.0, back_weight=0.25)


@configclass
class CheondungRoughStudentS2R11mEnvCfg(CheondungRoughStudentS2R11lEnvCfg):
    """S2R11m: S2R11l with the touchdown cost shifted to the downward speed."""

    def __post_init__(self):
        super().__post_init__()
        self.rewards.touchdown_velocity.weight = S2R11M_TOUCHDOWN["weight"]
        self.rewards.touchdown_velocity.params["back_weight"] = S2R11M_TOUCHDOWN["back_weight"]'''
open(p, 'w', encoding='utf-8', newline='').write(s[:e] + add + s[e:])

p = '__init__.py'; s = open(p, encoding='utf-8').read()
i = s.index('gym.register(\n    id="Isaac-Velocity-Rough-StudentS2R11l-Cheondung"'); e = s.index('\n)\n', i) + 3
open(p, 'w', encoding='utf-8', newline='').write(s[:e] + '\n' + s[i:e].replace('S2R11l', 'S2R11m') + s[e:])

p = 'agents/rsl_rl_ppo_cfg.py'; s = open(p, encoding='utf-8').read()
t = 'experiment_name = "cheondung_student_s2r11l"\n'
i = s.index('@configclass\nclass CheondungStudentS2R11lPPORunnerCfg'); e = s.index(t, i) + len(t)
blk = s[i:e].replace('S2R11lPPO', 'S2R11mPPO').replace('s2r11l', 's2r11m').replace(
    'S2R round 11l (S2R11k + stronger touchdown cost)', 'S2R round 11m (S2R11l + touchdown cost on the downward speed)')
open(p, 'w', encoding='utf-8', newline='').write(s[:e] + '\n\n' + blk + s[e:])
