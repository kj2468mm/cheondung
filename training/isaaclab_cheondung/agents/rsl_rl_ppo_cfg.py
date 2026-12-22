from isaaclab.utils import configclass

from isaaclab_rl.rsl_rl import (
    RslRlDistillationAlgorithmCfg,
    RslRlDistillationRunnerCfg,
    RslRlMLPModelCfg,
    RslRlOnPolicyRunnerCfg,
    RslRlPpoAlgorithmCfg,
    RslRlSymmetryCfg,
)

from isaaclab_tasks.core.velocity.config.cheondung import symmetry as cheondung_symmetry


@configclass
class CheondungFlatPPORunnerCfg(RslRlOnPolicyRunnerCfg):
    num_steps_per_env = 24
    max_iterations = 1500
    save_interval = 50
    experiment_name = "cheondung_flat"
    # asymmetric actor-critic: the critic also sees base linear velocity
    obs_groups = {"actor": ["policy"], "critic": ["critic"]}
    actor = RslRlMLPModelCfg(
        hidden_dims=[256, 128, 128],
        activation="elu",
        obs_normalization=False,
        distribution_cfg=RslRlMLPModelCfg.GaussianDistributionCfg(init_std=1.0),
    )
    critic = RslRlMLPModelCfg(hidden_dims=[256, 128, 128], activation="elu", obs_normalization=False)
    algorithm = RslRlPpoAlgorithmCfg(
        value_loss_coef=1.0,
        use_clipped_value_loss=True,
        clip_param=0.2,
        entropy_coef=0.01,
        num_learning_epochs=5,
        num_mini_batches=4,
        learning_rate=1.0e-3,
        schedule="adaptive",
        gamma=0.99,
        lam=0.95,
        desired_kl=0.01,
        max_grad_norm=1.0,
    )


@configclass
class CheondungRoughPPORunnerCfg(CheondungFlatPPORunnerCfg):
    """Terrain task: 5-step policy history (225 inputs) and a height-scanning critic -> larger networks."""

    max_iterations = 3000
    experiment_name = "cheondung_rough"
    # bound the raw actions: 5 x action scale 0.25 = 1.25 rad target offset, about full torque at Kp 20.
    # Unbounded actions are fed back through the last-action observation; one runaway env made
    # action_rate_l2 reach -7e9 per episode and the value loss went to NaN (run 2026-11-20_22-40-53, iter 2312).
    # Deployment must clip the policy output to the same range.
    clip_actions = 5.0
    actor = RslRlMLPModelCfg(
        hidden_dims=[512, 256, 128],
        activation="elu",
        obs_normalization=False,
        distribution_cfg=RslRlMLPModelCfg.GaussianDistributionCfg(init_std=1.0),
    )
    critic = RslRlMLPModelCfg(hidden_dims=[512, 256, 128], activation="elu", obs_normalization=False)


@configclass
class CheondungTeacherPPORunnerCfg(CheondungRoughPPORunnerCfg):
    """Teacher: v10 actor + height scan input (225 + 77). Start from scripts/cheondung_make_teacher_init.py."""

    max_iterations = 3000
    experiment_name = "cheondung_teacher"
    obs_groups = {"actor": ["policy", "scan"], "critic": ["critic"]}


@configclass
class CheondungStudentDistillationRunnerCfg(RslRlDistillationRunnerCfg):
    """Student: proprioception with a 1 s history (2250 inputs), trained to copy the teacher's actions.

    Start from scripts/cheondung_make_student_init.py (student = v10 weights, teacher = trained teacher).
    The student acts during the rollouts (DAgger) with a small fixed action noise (std 0.1).
    """

    num_steps_per_env = 24
    max_iterations = 1500
    save_interval = 50
    experiment_name = "cheondung_student"
    obs_groups = {"student": ["student"], "teacher": ["policy", "scan"]}
    clip_actions = 5.0
    student = RslRlMLPModelCfg(
        hidden_dims=[512, 256, 128],
        activation="elu",
        obs_normalization=False,
        distribution_cfg=RslRlMLPModelCfg.GaussianDistributionCfg(init_std=0.1),
    )
    teacher = RslRlMLPModelCfg(
        hidden_dims=[512, 256, 128],
        activation="elu",
        obs_normalization=False,
        distribution_cfg=RslRlMLPModelCfg.GaussianDistributionCfg(init_std=1.0),
    )
    # 2 epochs x 24 steps = 48 = 3 gradient steps of 16 per update
    algorithm = RslRlDistillationAlgorithmCfg(
        num_learning_epochs=2, learning_rate=5.0e-4, gradient_length=16, max_grad_norm=1.0, loss_type="mse"
    )


@configclass
class CheondungStudentRLPPORunnerCfg(CheondungRoughPPORunnerCfg):
    """Long PPO fine-tuning of the deployable student (50-step proprioceptive history, 2250 inputs).

    Start from scripts/cheondung_make_student_rl_init.py: actor = distilled student (same network as the
    distillation student), critic = trained teacher critic (same critic observations), so no critic warm-up is
    needed. Smaller learning rate and entropy than the from-scratch runs because the policy is already good.
    """

    max_iterations = 10000
    save_interval = 100
    experiment_name = "cheondung_student_rl"
    obs_groups = {"actor": ["student"], "critic": ["critic"]}
    algorithm = RslRlPpoAlgorithmCfg(
        value_loss_coef=1.0,
        use_clipped_value_loss=True,
        clip_param=0.2,
        entropy_coef=0.003,
        num_learning_epochs=5,
        num_mini_batches=4,
        learning_rate=3.0e-4,
        schedule="adaptive",
        gamma=0.99,
        lam=0.95,
        desired_kl=0.01,
        max_grad_norm=1.0,
    )


@configclass
class CheondungStudentS2RPPORunnerCfg(CheondungStudentRLPPORunnerCfg):
    """Student RL resumed with the sim-to-real round-1 model (StudentS2R task); start from a student RL checkpoint."""

    max_iterations = 3000
    experiment_name = "cheondung_student_s2r"


@configclass
class CheondungStudentS2R2PPORunnerCfg(CheondungStudentS2RPPORunnerCfg):
    """S2R round 2 (StudentS2R2 task); start from an S2R checkpoint with the std reset (cheondung_set_std.py)."""

    max_iterations = 3000
    experiment_name = "cheondung_student_s2r2"


@configclass
class CheondungStudentS2R3PPORunnerCfg(CheondungStudentS2R2PPORunnerCfg):
    """S2R round 3 (StudentS2R3 task): entropy 0.003 -> 0.008 so the reset std (0.4) decays slower."""

    max_iterations = 3000
    experiment_name = "cheondung_student_s2r3"
    algorithm = RslRlPpoAlgorithmCfg(
        value_loss_coef=1.0,
        use_clipped_value_loss=True,
        clip_param=0.2,
        entropy_coef=0.008,
        num_learning_epochs=5,
        num_mini_batches=4,
        learning_rate=3.0e-4,
        schedule="adaptive",
        gamma=0.99,
        lam=0.95,
        desired_kl=0.01,
        max_grad_norm=1.0,
    )


@configclass
class CheondungStudentS2R4PPORunnerCfg(CheondungStudentS2R3PPORunnerCfg):
    """S2R round 4 (StudentS2R4 task): entropy 0.005 (S2R3 0.008 let the std grow 0.40 -> 0.48)."""

    max_iterations = 3000
    experiment_name = "cheondung_student_s2r4"
    algorithm = RslRlPpoAlgorithmCfg(
        value_loss_coef=1.0,
        use_clipped_value_loss=True,
        clip_param=0.2,
        entropy_coef=0.005,
        num_learning_epochs=5,
        num_mini_batches=4,
        learning_rate=3.0e-4,
        schedule="adaptive",
        gamma=0.99,
        lam=0.95,
        desired_kl=0.01,
        max_grad_norm=1.0,
    )


@configclass
class CheondungStudentS2R5PPORunnerCfg(CheondungStudentS2R4PPORunnerCfg):
    """S2R round 5 (StudentS2R5 task), same algorithm as S2R4."""

    max_iterations = 3000
    experiment_name = "cheondung_student_s2r5"


@configclass
class CheondungStudentS2R6PPORunnerCfg(CheondungStudentS2R5PPORunnerCfg):
    """S2R round 6 (StudentS2R6 task), same algorithm as S2R4 / S2R5, 2000 iterations."""

    max_iterations = 2000
    experiment_name = "cheondung_student_s2r6"


@configclass
class CheondungStudentS2R7PPORunnerCfg(CheondungStudentS2R5PPORunnerCfg):
    """S2R round 7a (StudentS2R7 task), same algorithm as S2R4 / S2R5, 2000 iterations."""

    max_iterations = 2000
    experiment_name = "cheondung_student_s2r7"


@configclass
class CheondungStudentS2R8PPORunnerCfg(CheondungStudentS2R5PPORunnerCfg):
    """S2R round 8 (StudentS2R8 task), same algorithm as S2R4 / S2R5, 2000 iterations."""

    max_iterations = 2000
    experiment_name = "cheondung_student_s2r8"
    save_interval = 25  # a run stopped early loses at most 25 iterations (~2 min)


@configclass
class CheondungStudentS2R9PPORunnerCfg(CheondungStudentS2R8PPORunnerCfg):
    """S2R round 9 (StudentS2R9 task), same algorithm as S2R8."""

    experiment_name = "cheondung_student_s2r9"


@configclass
class CheondungStudentS2R10aPPORunnerCfg(CheondungStudentS2R9PPORunnerCfg):
    """S2R round 10a (swing roll speed cost), same algorithm as S2R9."""

    experiment_name = "cheondung_student_s2r10a"


@configclass
class CheondungStudentS2R10bPPORunnerCfg(CheondungStudentS2R9PPORunnerCfg):
    """S2R round 10b (roll-free foot clearance), same algorithm as S2R9."""

    experiment_name = "cheondung_student_s2r10b"


@configclass
class CheondungStudentS2R11PPORunnerCfg(CheondungStudentS2R9PPORunnerCfg):
    """S2R round 11 (matched actuator ranges, soft touchdown), same algorithm as S2R9."""

    experiment_name = "cheondung_student_s2r11"


# ---- body-pose (tilt) task (tilt_env_cfg.py) -----------------------------------------------------------------
@configclass
class CheondungTiltTeacherPPORunnerCfg(CheondungRoughPPORunnerCfg):
    """Tilt teacher from scratch: actor = policy (5-step history, 230) + privileged state (13), critic privileged."""

    max_iterations = 3000
    save_interval = 50
    experiment_name = "cheondung_tilt_teacher"
    obs_groups = {"actor": ["policy", "priv"], "critic": ["critic"]}
    actor = RslRlMLPModelCfg(
        hidden_dims=[512, 256, 128],
        activation="elu",
        obs_normalization=False,
        distribution_cfg=RslRlMLPModelCfg.GaussianDistributionCfg(init_std=0.5),
    )
    algorithm = RslRlPpoAlgorithmCfg(
        value_loss_coef=1.0,
        use_clipped_value_loss=True,
        clip_param=0.2,
        entropy_coef=0.005,
        num_learning_epochs=5,
        num_mini_batches=4,
        learning_rate=1.0e-3,
        schedule="adaptive",
        gamma=0.99,
        lam=0.95,
        desired_kl=0.01,
        max_grad_norm=1.0,
    )


@configclass
class CheondungTiltStudentDistillationRunnerCfg(CheondungStudentDistillationRunnerCfg):
    """Tilt student (50-step proprioceptive history, 2300 inputs) distilled from the tilt teacher."""

    experiment_name = "cheondung_tilt_student"
    obs_groups = {"student": ["student"], "teacher": ["policy", "priv"]}


@configclass
class CheondungTiltStudentRLPPORunnerCfg(CheondungStudentRLPPORunnerCfg):
    """PPO fine-tuning of the tilt student (deployable)."""

    max_iterations = 3000
    save_interval = 25
    experiment_name = "cheondung_tilt_student_rl"


@configclass
class CheondungTiltTY2StudentRLPPORunnerCfg(CheondungTiltStudentRLPPORunnerCfg):
    """TY2: tilt student following the old IK tilt mode joint angles (warm start from TY1 7300)."""

    experiment_name = "cheondung_tilt_ty2"


@configclass
class CheondungEmoteStudentRLPPORunnerCfg(CheondungStudentRLPPORunnerCfg):
    """Emote policy (wave / bow / sit), PPO on the 50-step student started from the walking policy."""

    max_iterations = 3000
    save_interval = 25
    experiment_name = "cheondung_emote_student_rl"


@configclass
class CheondungEmoteWaveStudentRLPPORunnerCfg(CheondungEmoteStudentRLPPORunnerCfg):
    """Wave-only emote policy."""

    experiment_name = "cheondung_emote_wave"


@configclass
class CheondungEmoteBowStudentRLPPORunnerCfg(CheondungEmoteStudentRLPPORunnerCfg):
    """Play-bow-only emote policy."""

    experiment_name = "cheondung_emote_bow"


@configclass
class CheondungEmoteSitStudentRLPPORunnerCfg(CheondungEmoteStudentRLPPORunnerCfg):
    """Sit-only emote policy."""

    experiment_name = "cheondung_emote_sit"


@configclass
class CheondungEmoteSit2StudentRLPPORunnerCfg(CheondungEmoteStudentRLPPORunnerCfg):
    """Sit-only emote policy, stage 2: gathered dog sit."""

    experiment_name = "cheondung_emote_sit2"


@configclass
class CheondungEmoteWave4StudentRLPPORunnerCfg(CheondungEmoteStudentRLPPORunnerCfg):
    """Wave-only emote policy, E4 (higher paw, real waving)."""

    experiment_name = "cheondung_emote_wave4"


@configclass
class CheondungEmoteSit3StudentRLPPORunnerCfg(CheondungEmoteStudentRLPPORunnerCfg):
    """Sit-only emote policy, stage split part 1: gathering steps only."""

    experiment_name = "cheondung_emote_sit3"


@configclass
class CheondungEmoteWave5StudentRLPPORunnerCfg(CheondungEmoteStudentRLPPORunnerCfg):
    """Wave-only emote policy, E5: wider action clip (9 x 0.25 rad = 2.25 rad = 129 deg target offset) so the raised
    FR hip (-109 deg) is reachable. Deployment of this policy must clip the outputs at 9 as well."""

    experiment_name = "cheondung_emote_wave5"
    clip_actions = 9.0


@configclass
class CheondungEmoteWave6StudentRLPPORunnerCfg(CheondungEmoteStudentRLPPORunnerCfg):
    """Wave-only emote policy, E6: E5 plus settling into the stance after the wave. Clip 9 as E5."""

    experiment_name = "cheondung_emote_wave6"
    clip_actions = 9.0


@configclass
class CheondungEmoteLieStudentRLPPORunnerCfg(CheondungEmoteStudentRLPPORunnerCfg):
    """Lie-down emote policy (sit slot, toggle). Clip 9 (lying hip -74 deg is beyond 5 x 0.25 rad); deploy with
    clip 9 as well."""

    experiment_name = "cheondung_emote_lie"
    clip_actions = 9.0


@configclass
class CheondungEmoteWave7StudentRLPPORunnerCfg(CheondungEmoteStudentRLPPORunnerCfg):
    """Wave-only emote policy, E7: FL steps 7 cm left of the centre line (WAVE7_TL). Clip 9 as E5 / E6."""

    experiment_name = "cheondung_emote_wave7"
    clip_actions = 9.0


@configclass
class CheondungEmoteWave7bStudentRLPPORunnerCfg(CheondungEmoteStudentRLPPORunnerCfg):
    """Wave-only emote policy, E7b: E7 plus a tight FL joint term while FL stands at its wave spot. Clip 9."""

    experiment_name = "cheondung_emote_wave7b"
    clip_actions = 9.0


@configclass
class CheondungEmoteWave7cStudentRLPPORunnerCfg(CheondungEmoteStudentRLPPORunnerCfg):
    """Wave-only emote policy, E7c: E7b plus a support roll torque penalty while the FR paw is up. Clip 9."""

    experiment_name = "cheondung_emote_wave7c"
    clip_actions = 9.0


@configclass
class CheondungEmoteLie2StudentRLPPORunnerCfg(CheondungEmoteStudentRLPPORunnerCfg):
    """Lie-down emote, run 2: very wide joint (0.8 rad) and height (0.10 m) terms. Clip 9 as the lie run 1."""

    experiment_name = "cheondung_emote_lie2"
    clip_actions = 9.0


@configclass
class CheondungEmoteLie3aStudentRLPPORunnerCfg(CheondungEmoteStudentRLPPORunnerCfg):
    """Lie-down emote, run 3 stage a (depth curriculum, raised lying pose, rest contacts allowed). Clip 9."""

    experiment_name = "cheondung_emote_lie3"
    clip_actions = 9.0


@configclass
class CheondungEmoteLie3bStudentRLPPORunnerCfg(CheondungEmoteStudentRLPPORunnerCfg):
    """Lie-down emote, run 3 stage b (depth curriculum, raised lying pose, rest contacts allowed). Clip 9."""

    experiment_name = "cheondung_emote_lie3"
    clip_actions = 9.0


@configclass
class CheondungEmoteLie3cStudentRLPPORunnerCfg(CheondungEmoteStudentRLPPORunnerCfg):
    """Lie-down emote, run 3 stage c (depth curriculum, raised lying pose, rest contacts allowed). Clip 9."""

    experiment_name = "cheondung_emote_lie3"
    clip_actions = 9.0


@configclass
class CheondungEmoteLie4StudentRLPPORunnerCfg(CheondungEmoteStudentRLPPORunnerCfg):
    """Lie-down emote, run 4 (depth curriculum on the IK-solved key path, switched inside the run). Clip 9."""

    experiment_name = "cheondung_emote_lie4"
    clip_actions = 9.0


@configclass
class CheondungStudentPerc1PPORunnerCfg(CheondungStudentS2R9PPORunnerCfg):
    """Perceptive round 1 (StudentPerc1 task): S2R9 algorithm, actor = proprioceptive history + fine height scan."""

    experiment_name = "cheondung_perc1"
    obs_groups = {"actor": ["student", "scan_actor"], "critic": ["critic"]}


@configclass
class CheondungStudentPerc1bPPORunnerCfg(CheondungStudentPerc1PPORunnerCfg):
    """Perceptive round 1b: Perc1 with the pillars / climb_up curriculum rules fixed (resume from Perc1)."""

    experiment_name = "cheondung_perc1"



@configclass
class CheondungStudentPerc1cPPORunnerCfg(CheondungStudentPerc1PPORunnerCfg):
    """Perceptive round 1c: shallow pits at low pillar levels, gap-foot penalty, climb progress reward."""

    experiment_name = "cheondung_perc1"


@configclass
class CheondungStudentS2R11bPPORunnerCfg(CheondungStudentS2R9PPORunnerCfg):
    """S2R round 11b (lighter touchdown cost + swing apex floor), same algorithm as S2R9."""

    experiment_name = "cheondung_student_s2r11b"


@configclass
class CheondungStudentS2R11cPPORunnerCfg(CheondungStudentS2R9PPORunnerCfg):
    """S2R round 11c (control: S2R11 actuator ranges only), same algorithm as S2R9."""

    experiment_name = "cheondung_student_s2r11c"


@configclass
class CheondungStudentS2R11dPPORunnerCfg(CheondungStudentS2R9PPORunnerCfg):
    """S2R round 11d (wide actuator ranges, light landing), same algorithm as S2R9."""

    experiment_name = "cheondung_student_s2r11d"


@configclass
class CheondungStudentS2R11ePPORunnerCfg(CheondungStudentS2R9PPORunnerCfg):
    """S2R round 11e (stronger tracking, light landing), same algorithm as S2R9."""

    experiment_name = "cheondung_student_s2r11e"


@configclass
class CheondungStudentS2R11fPPORunnerCfg(CheondungStudentS2R9PPORunnerCfg):
    """S2R round 11f (ranges near the matched model, stronger tracking), same algorithm as S2R9."""

    experiment_name = "cheondung_student_s2r11f"



@configclass
class CheondungStudentS2R11gPPORunnerCfg(CheondungStudentS2R9PPORunnerCfg):
    """S2R round 11g (old ranges + light landing terms), same algorithm as S2R9."""

    experiment_name = "cheondung_student_s2r11g"


@configclass
class CheondungStudentS2R11hPPORunnerCfg(CheondungStudentS2R9PPORunnerCfg):
    """S2R round 11h (sharp velocity tracking term), same algorithm as S2R9."""

    experiment_name = "cheondung_student_s2r11h"


@configclass
class CheondungStudentS2R11iPPORunnerCfg(CheondungStudentS2R9PPORunnerCfg):
    """S2R round 11i (S2R11h with a lower roll motion cost), same algorithm as S2R9."""

    experiment_name = "cheondung_student_s2r11i"


@configclass
class CheondungStudentS2R11jPPORunnerCfg(CheondungStudentS2R9PPORunnerCfg):
    """S2R round 11j (S2R11h + middle tracking term + higher apex floor), same algorithm as S2R9."""

    experiment_name = "cheondung_student_s2r11j"


@configclass
class CheondungStudentS2R11kPPORunnerCfg(CheondungStudentS2R9PPORunnerCfg):
    """S2R round 11k (S2R11j + S2R11i roll cost), same algorithm as S2R9."""

    experiment_name = "cheondung_student_s2r11k"


@configclass
class CheondungStudentS2R11lPPORunnerCfg(CheondungStudentS2R9PPORunnerCfg):
    """S2R round 11l (S2R11k + stronger touchdown cost), same algorithm as S2R9."""

    experiment_name = "cheondung_student_s2r11l"


@configclass
class CheondungStudentS2R11mPPORunnerCfg(CheondungStudentS2R9PPORunnerCfg):
    """S2R round 11m (S2R11l + touchdown cost on the downward speed), same algorithm as S2R9."""

    experiment_name = "cheondung_student_s2r11m"


@configclass
class CheondungStudentS2R11nPPORunnerCfg(CheondungStudentS2R9PPORunnerCfg):
    """S2R round 11n (S2R11m downward touchdown cost + S2R11l backward touchdown cost), same algorithm as S2R9."""

    experiment_name = "cheondung_student_s2r11n"


@configclass
class CheondungStudentS2R11oPPORunnerCfg(CheondungStudentS2R9PPORunnerCfg):
    """S2R round 11o (S2R11l + downward speed cost over the last 30 mm of the swing), same algorithm as S2R9."""

    experiment_name = "cheondung_student_s2r11o"


@configclass
class CheondungStudentS2R11pPPORunnerCfg(CheondungStudentS2R9PPORunnerCfg):
    """S2R round 11p (S2R11o + backward foot speed in the same near-ground band), same algorithm as S2R9."""

    experiment_name = "cheondung_student_s2r11p"


@configclass
class CheondungStudentS2R11qPPORunnerCfg(CheondungStudentS2R9PPORunnerCfg):
    """S2R round 11q (S2R11p with the near-ground cost weight -2.0), same algorithm as S2R9."""

    experiment_name = "cheondung_student_s2r11q"


@configclass
class CheondungStudentS2R11rPPORunnerCfg(CheondungStudentS2R9PPORunnerCfg):
    """S2R round 11r (S2R11q with back_weight 2.0), same algorithm as S2R9."""

    experiment_name = "cheondung_student_s2r11r"


@configclass
class CheondungStudentS2R11sPPORunnerCfg(CheondungStudentS2R9PPORunnerCfg):
    """S2R round 11r (S2R11r with the near-ground band 0.04 m), same algorithm as S2R9."""

    experiment_name = "cheondung_student_s2r11s"


@configclass
class CheondungStudentS2R11tPPORunnerCfg(CheondungStudentS2R9PPORunnerCfg):
    """S2R round 11t (S2R11r with the swing apex floor 0.040 m), same algorithm as S2R9."""

    experiment_name = "cheondung_student_s2r11t"


S2R11U_MIRROR_LOSS_COEFF = 0.5


@configclass
class CheondungStudentS2R11uPPORunnerCfg(CheondungStudentS2R9PPORunnerCfg):
    """S2R round 11u (S2R11r + left-right mirror loss on the actor), otherwise the S2R9 algorithm.

    Mirror loss, not data augmentation: the run starts from the asymmetric model_29600, and augmentation would
    reuse the old log-probabilities of the original samples for their mirror images.
    """

    experiment_name = "cheondung_student_s2r11u"

    def __post_init__(self):
        self.algorithm.symmetry_cfg = RslRlSymmetryCfg(
            use_data_augmentation=False,
            use_mirror_loss=True,
            mirror_loss_coeff=S2R11U_MIRROR_LOSS_COEFF,
            data_augmentation_func=cheondung_symmetry.compute_symmetric_states,
        )


@configclass
class CheondungStudentS2R11vPPORunnerCfg(CheondungStudentS2R11uPPORunnerCfg):
    """S2R round 11v (S2R11u + tracking-gated landing cost boost), same algorithm as S2R11u."""

    experiment_name = "cheondung_student_s2r11v"


@configclass
class CheondungStudentHoles1PPORunnerCfg(CheondungStudentPerc1PPORunnerCfg):
    """Camera stage teacher, round Holes1 (StudentHoles1 task): Perc1 actor layout on the hole terrain."""

    experiment_name = "cheondung_holes1"


CAM1_DESIRED_KL = 0.005  # S2R9: 0.01; smaller policy steps so that the 31600 walking moves slowly


@configclass
class CheondungStudentCam1PPORunnerCfg(CheondungStudentPerc1PPORunnerCfg):
    """Camera stage teacher, round Cam1 (StudentCam1 task): Perc1 actor layout, S2R11r walking from model 31600."""

    experiment_name = "cheondung_cam1"

    def __post_init__(self):
        self.algorithm.desired_kl = CAM1_DESIRED_KL


@configclass
class CheondungStudentFix1PPORunnerCfg(CheondungStudentS2R9PPORunnerCfg):
    """Fix1 (31600 defect fix: quiet standing, roll splay at speed), same algorithm as S2R9."""

    experiment_name = "cheondung_fix1"


@configclass
class CheondungStudentFix1bPPORunnerCfg(CheondungStudentS2R9PPORunnerCfg):
    """Fix1b (Fix1 with an ungated stand_quiet), same algorithm as S2R9."""

    experiment_name = "cheondung_fix1b"


@configclass
class CheondungStudentFix3PPORunnerCfg(CheondungStudentFix1bPPORunnerCfg):
    """Fix3 (Fix1c rewards on the corrected actuator / encoder model), same algorithm, own experiment folder."""

    experiment_name = "cheondung_fix3"


@configclass
class CheondungStudentFix4PPORunnerCfg(CheondungStudentFix1bPPORunnerCfg):
    """Fix4 (Fix3 + standing roll current cost, wider CoM / delay ranges), same algorithm, own experiment folder."""

    experiment_name = "cheondung_fix4"


@configclass
class CheondungStudentFix4bPPORunnerCfg(CheondungStudentFix1bPPORunnerCfg):
    """Fix4b (Fix4 with the standing roll current cost x5, delay 3-7), same algorithm, own experiment folder."""

    experiment_name = "cheondung_fix4b"


@configclass
class CheondungStudentFix4cPPORunnerCfg(CheondungStudentFix1bPPORunnerCfg):
    """Fix4c (Fix3 + standing roll current cost only), same algorithm, own experiment folder."""

    experiment_name = "cheondung_fix4c"


@configclass
class CheondungStudentFix5PPORunnerCfg(CheondungStudentFix1bPPORunnerCfg):
    """Fix5 (Fix3 + relaxed stairs_down curriculum rule), same algorithm, own experiment folder."""

    experiment_name = "cheondung_fix5"


@configclass
class CheondungStudentFix6PPORunnerCfg(CheondungStudentFix1bPPORunnerCfg):
    """Fix6 (Fix5 + pair_air_gap cost), same algorithm, own experiment folder."""

    experiment_name = "cheondung_fix6"


@configclass
class CheondungStudentFix7PPORunnerCfg(CheondungStudentFix1bPPORunnerCfg):
    """Fix7 (Fix5 + swing descent below_band), same algorithm, own experiment folder."""

    experiment_name = "cheondung_fix7"


@configclass
class CheondungStudentStairs1PPORunnerCfg(CheondungStudentFix1bPPORunnerCfg):
    """Stairs1 (stairs specialist from Fix7 38000), same algorithm, own experiment folder."""

    experiment_name = "cheondung_stairs1"


@configclass
class CheondungStudentStairsT1PPORunnerCfg(CheondungStudentPerc1PPORunnerCfg):
    """StairsT1 (stairs teacher: Stairs1 + fine height scan in the actor), S2R9 algorithm, own experiment folder."""

    experiment_name = "cheondung_stairst1"


@configclass
class CheondungStudentStairsT2PPORunnerCfg(CheondungStudentPerc1PPORunnerCfg):
    """StairsT2 (StairsT1 + foot_climb_gain / lead_raise_gain, ledges up 12-25 cm), same algorithm, own experiment
    folder."""

    experiment_name = "cheondung_stairst2"


@configclass
class CheondungStudentStairsT3PPORunnerCfg(CheondungStudentPerc1PPORunnerCfg):
    """StairsT3 (StairsT2 + body touch allowed on the climbing tiles), same algorithm, own experiment folder."""

    experiment_name = "cheondung_stairst3"


@configclass
class CheondungStudentJump1PPORunnerCfg(CheondungStudentPerc1PPORunnerCfg):
    """Jump1 (jump-up specialist from StairsT3 5997), same algorithm, own experiment folder."""

    experiment_name = "cheondung_jump1"


@configclass
class CheondungStudentJump2PPORunnerCfg(CheondungStudentPerc1PPORunnerCfg):
    """Jump2 (Jump1 + tip-over charge and pitch cost, from Jump1 7996), same algorithm, own experiment folder."""

    experiment_name = "cheondung_jump2"


@configclass
class CheondungStudentJump3PPORunnerCfg(CheondungStudentPerc1PPORunnerCfg):
    """Jump3 (Jump2 + stairs-up zones with deeper treads, from Jump2 9995), same algorithm, own experiment folder."""

    experiment_name = "cheondung_jump3"


@configclass
class CheondungStudentDown1PPORunnerCfg(CheondungStudentPerc1PPORunnerCfg):
    """Down1 (first down teacher, from StairsT3 5997), same algorithm, own experiment folder."""

    experiment_name = "cheondung_down1"


@configclass
class CheondungStudentJump4PPORunnerCfg(CheondungStudentPerc1PPORunnerCfg):
    """Jump4 (Jump2 + longer / cheaper body support on the up tiles, from Jump2 9995), same algorithm, own
    experiment folder."""

    experiment_name = "cheondung_jump4"


@configclass
class CheondungStudentDown2PPORunnerCfg(CheondungStudentPerc1PPORunnerCfg):
    """Down2 (Down1 + nose-dive cost and fall charge on the down tiles, from Down1 7996), same algorithm, own
    experiment folder."""

    experiment_name = "cheondung_down2"


@configclass
class CheondungStudentDown3PPORunnerCfg(CheondungStudentPerc1PPORunnerCfg):
    """Down3 (Down1 + per-foot descent pay, fall charge, nose-down cost from 42 deg; from Down1 7996), same
    algorithm, own experiment folder."""

    experiment_name = "cheondung_down3"


@configclass
class CheondungStudentJump5PPORunnerCfg(CheondungStudentPerc1PPORunnerCfg):
    """Jump5 (Jump4 + tip-over charge -10 + sideways-lean cost, from Jump4 11994), same algorithm, own experiment
    folder."""

    experiment_name = "cheondung_jump5"


@configclass
class CheondungStudentJump6PPORunnerCfg(CheondungStudentPerc1PPORunnerCfg):
    """Jump6 (Jump5 + nose-up pitch cost on the stairs + stairs 16-28 cm, from Jump5 13993), same algorithm, own
    experiment folder."""

    experiment_name = "cheondung_jump6"


@configclass
class CheondungStudentJump7PPORunnerCfg(CheondungStudentPerc1PPORunnerCfg):
    """Jump7 (Jump5 env, from Jump5 13993): action clip 5 -> 9 (9 x 0.25 rad = 129 deg target offset) so the hip
    targets reach the joint target clamps. Deployment of this policy must clip the outputs at 9 as well."""

    experiment_name = "cheondung_jump7"
    clip_actions = 9.0


@configclass
class CheondungStudentJump9PPORunnerCfg(CheondungStudentPerc1PPORunnerCfg):
    """Jump9 (Jump5 + stall_tracking_cut, tip-over -15): look-ahead 2 s -> 5 s (gamma 0.99 -> 0.996 at 50 Hz), own
    experiment folder."""

    experiment_name = "cheondung_jump9"

    def __post_init__(self):
        self.algorithm.gamma = 0.996


@configclass
class CheondungStudentJump10PPORunnerCfg(CheondungStudentPerc1PPORunnerCfg):
    """Jump10 (Jump5 task unchanged, from Jump5 13993 with the action std reset to 0.7 by cheondung_set_std.py):
    entropy 0.005 -> 0.002. Why: the roll and knee std grew 1.3 -> 3.1 over Jump4..Jump9 (their targets sit on the
    action clip or the joint clamps, so the noise costs nothing and the entropy bonus pushes it up); 0.5-0.8 rad of
    random roll / knee target per step hides the fine balance needed at 23-25 cm steps."""

    experiment_name = "cheondung_jump10"

    def __post_init__(self):
        self.algorithm.entropy_coef = 0.002


@configclass
class CheondungStudentJump11PPORunnerCfg(CheondungStudentJump10PPORunnerCfg):
    """Jump11 (Jump5 task unchanged, from Jump10b 17991): Jump10 runner (entropy 0.002) + action clip 5 -> 9, the
    Jump7 change retried with the low action noise. Why: in the Jump10b dumps (0.31 m tread, 20-25 cm steps) the hip
    targets still sit on the clip (+-1.25 rad) for 30-40 % (RL hip) / 13-20 % (RR hip) / 10-20 % (front hips) of the
    upright time; Jump7 tried clip 9 with a std of 2.1-2.9 on roll / knee, which may have hidden the gain.
    Deployment of this policy must clip the outputs at 9 as well (eval task Isaac-Velocity-Rough-S2R8M5JumpC9)."""

    experiment_name = "cheondung_jump11"
    clip_actions = 9.0


@configclass
class CheondungStudentStairsT1C9PPORunnerCfg(CheondungStudentStairsT1PPORunnerCfg):
    """Eval runner for policies trained with clip_actions 9 (Jump7): StairsT1 runner with the same clip."""

    clip_actions = 9.0


@configclass
class CheondungStudentCam2PPORunnerCfg(CheondungStudentCam1PPORunnerCfg):
    """Camera stage teacher, round Cam2 (StudentCam2 task): Cam1 runner, own experiment folder."""

    experiment_name = "cheondung_cam2"


@configclass
class CheondungStudentFlat1PPORunnerCfg(CheondungStudentS2R9PPORunnerCfg):
    """Flat1 (flat-ground specialist from S2R9b 29600), same algorithm as S2R9, own experiment folder."""

    experiment_name = "cheondung_flat1"


@configclass
class CheondungStudentFlat2PPORunnerCfg(CheondungStudentS2R9PPORunnerCfg):
    """Flat2 (Flat1 continued, speed gate on the flat tiles), same algorithm as S2R9, own experiment folder."""

    experiment_name = "cheondung_flat2"


@configclass
class CheondungStudentFlat3PPORunnerCfg(CheondungStudentS2R9PPORunnerCfg):
    """Flat3 (Flat2 continued, slow-command share kept), same algorithm as S2R9, own experiment folder."""

    experiment_name = "cheondung_flat3"
