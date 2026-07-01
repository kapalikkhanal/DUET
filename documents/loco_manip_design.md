# Design: RL Legs + IL Arms Loco-Manipulation (G1-23DOF)

Status: BRAINSTORM (no code yet). Last updated 2026-06-21.

## Goal
Combine two pre-trained policies on the real G1-23DOF:
- **RL lower body** (legs + waist): walk forward/back, rotate, turn — current `velocity` flat-terrain env.
- **IL upper body** (arms/wrists): vision-based (head + wrist cameras) pick-and-place of a cube. Frozen, works.

## Operating mode: SEQUENTIAL (decided)
Walk to target -> stop -> stabilize -> pick (IL) -> walk back.
The robot **stands still during manipulation**. Consequences:
- IL was trained with a stationary base; standing still keeps the cameras in-distribution. **No need to
  retrain IL for base motion.**
- The legs' job during manipulation is **stand rock-steady** (no sway/translation, constant height &
  orientation) while the arms reach/grasp/lift + carry the cube's weight.

## Joint partition (decided)
- **RL owns:** legs + `waist_yaw` (single waist joint; not needed for pick-and-place).
- **IL owns:** shoulders, elbows, wrists.
- RL policy must **observe** arm joint state (it gets this from proprioception) so it can compensate.

## Deployment topology (decided)
IL runs on the **real robot, from the same laptop** as the RL policy. So "combination" is a
**state machine / mode manager on the laptop** that arbitrates joint ownership over time. The two
policies never run on the same joints simultaneously. This is deployment glue, not co-training.

---

## Architecture (proposed)
**One RL locomotion policy** (not a separate stand policy) where the **arm joints are carved out of
the action space and instead provided as an observation + externally actuated**, trained with a
**randomized hand payload**. ExBody-style: legs robust to arbitrary arm motion.

- Walking: velocity command active; arms held in a fixed **carry pose**; small payload possible.
- Manipulation: velocity command = 0 (env already does zero-cmd standing); arms driven by IL;
  reward keeps base steady; payload = cube.

> DECIDED: **fully carve the arms out** of the RL action space (external actuation + still observed).
> Rationale: the leg policy becomes agnostic to where arm targets come from, so it works with ANY
> future IL model — not tied to one regularized carry pose. Confirmed working in HOMIE/OpenHomie
> (open-source, G1): `num_actions = 12` (legs only), upper body position-commanded & concatenated,
> upper-body pose curriculum + hand-payload randomization. See reference_projects.md §1b for the
> exact mechanism we will port into the mjlab env.

### HOMIE design elements to port into our mjlab `velocity` env
- Action space = lower body only (legs [+ optional waist_yaw]); arms removed from actions.
- Arms fed in as: (a) observation (joint pos/vel) and (b) externally-set position targets.
- **Upper-body pose curriculum**: drive arms with randomized poses, magnitude ramped 0->1 over training.
- **Hand-payload randomization** for the carried cube.
- (Optional but useful for pick-and-place) **height/squat command** so the robot can lower itself to
  reach low objects — HOMIE adds this as a 5th command + height-tracking reward.
- (Optional) symmetry / mirror augmentation.

### Port caveats (HOMIE -> our stack)
- HOMIE is Isaac Gym / legged_gym + HIM-PPO; we are on **mjlab (MuJoCo) + rsl_rl PPO**, manager-based.
  We port the ENV DESIGN (carved-out actions, curriculum, payload DR, height cmd), not the code.
- HOMIE puts the **3-DOF waist in the upper-body command**; we decided waist_yaw -> RL. On 23dof that
  is one joint: simplest is to add waist_yaw to the lower-body action set (e.g. num_actions = 13).
- HOMIE's `MujocoDeploy/` + `HomieDeploy/` (unitree_sdk2) are useful references for the real-robot
  mode-manager / handoff, even though our IL stack differs.

## The three pieces of work
1. **Stand steady under arm disturbance + payload** (the critical new RL capability, sim).
   - Drive arms in sim with randomized reach-grasp-lift trajectories spanning the IL workspace.
     (IL is vision-based on the real robot; not run in sim — approximate its motion with randomized/
     replayed arm trajectories so legs are robust to *whatever* IL does at deploy.)
   - Randomize a hand payload mass.
   - Reward: minimal base lin/ang velocity, minimal CoM/base translation, constant pelvis height,
     upright orientation. Penalize foot slip / stance break.
2. **Walk while carrying** (sim).
   - Walk with arms in fixed carry pose + small payload, so the return trip is stable.
3. **Mode manager / handoff** (laptop, deploy).
   - States: WALK -> DECELERATE -> SETTLE(stable stance) -> HANDOFF_TO_IL -> PICK(IL) ->
     RETURN_ARMS(carry pose) -> RESUME_WALK.
   - Smooth blending of arm targets at handoff to avoid jerks.
   - Arbitration: who writes which joint target at which time; common PD interface & control rate.

## 23-DOF joint partition (CONFIRMED from g1_23dof_constants.py)
Total 23 DOF = 12 legs + 1 waist + 10 arms. **29-DOF config does NOT map 1:1** (29dof has 3 waist
joints and 7 arm joints/side incl. wrist pitch+yaw; 23dof has 1 waist and 5 arm joints/side).

- **RL action space (lower body) = 13 joints:**
  - legs (12): `(left|right)_(hip_pitch|hip_roll|hip_yaw|knee|ankle_pitch|ankle_roll)_joint`
  - waist (1): `waist_yaw_joint`   (we put waist in RL, unlike HOMIE which keeps it upper)
- **Upper body (externally commanded by IL) = 10 joints:**
  - `(left|right)_(shoulder_pitch|shoulder_roll|shoulder_yaw|elbow|wrist_roll)_joint`
  - NOTE: NO wrist_pitch / wrist_yaw on 23dof.
- All 23 DOF remain in the OBSERVATION (the leg policy sees arm joint pos/vel).
- So in HOMIE terms: `num_lower_dof = 13`, upper command width = 10, observed dofs = 23.

## Height / squat command (from HOMIE, adopted)
HOMIE adds height as a 5th command + height-tracking reward (`legged_robot.py:530`, `:1101`).
- Command stored as ABSOLUTE target height = `rand(height_range) + base_height_target`
  (HOMIE: base_height_target = 0.74, height_range = [-0.5, 0.0] -> absolute [0.24, 0.74]).
- Height measured as base-above-feet: `base_height = max(root_z - foot_z_L, root_z - foot_z_R)`.
- Reward: `exp(-4 * | base_height - height_cmd + ankle_sole_distance |)`.
- HOMIE gates some regularizers on standing-tall vs squatting, e.g. `deviation_hip_joint` and
  `stand_still` only apply when `height_cmd >= 0.735` (squatting needs free hips).
- **OUR CHOICE (FINAL): squat height range 0.28 -> 0.78 (absolute).** 0.78 = realistic max standing
  pelvis height. Floor set to 0.28 = HOMIE's trainable 0.5 m crouch depth below standing (HOMIE:
  0.74 -> 0.24). Earlier 0.20 was too strict (~2 cm above the ~0.18 m kinematic limit).
- Squat is genuinely useful here: lets the robot lower itself to pick low-placed cubes while the
  legs stay balanced, instead of relying on arm reach alone.

## Upper-body pose curriculum (from HOMIE, adopted)
Mechanism (`legged_robot.py:117-127`): every `upper_interval`, sample a random upper-body target
within joint limits scaled by `action_curriculum_ratio` (ramped 0->1 over training), interpolate
toward it, and concatenate onto the policy's leg actions. Legs first learn with still arms, then
with progressively larger arm motion. At deploy, the random target is replaced by the IL arm targets.

## Coupling problems (and how this design handles them)
- **Arm motion -> balance (problem #1):** SOLVED by training the legs to reject it (ExBody trick) +
  observing arm state + payload DR.
- **Base motion -> vision/manipulation (problem #2):** AVOIDED by standing still during the pick
  (sequential mode).

## Open questions / to verify
- IL control interface: action space (joint position targets?), control rate, and PD gains — must
  match the RL low-level interface on the real robot. (IL = state-based or pure vision? user unsure;
  doesn't change sequential design but affects handoff details.)
- Exact "carry pose" the arms hold during walking and that IL starts/ends from.
- Whether standing balance needs a dedicated reward set distinct from walking, or zero-cmd walking
  policy + the disturbance/payload DR is enough.
- Real-robot safety during handoff (no joint jumps; bounded velocity).

## Roadmap (sequencing, not committed)
A. Baseline: naive concat (frozen RL + frozen IL) to observe the failure mode. (cheap)
B. Retrain RL legs+waist robust to arm disturbance + payload (ExBody trick). (the real work)
C. Mode manager + handoff on the laptop. (deployment glue)
D. (later/optional) Unify into a single masked policy (MHC-style).

## mjlab implementation plan (CONFIRMED — building in a NEW task dir)
Build as `src/tasks/loco_manip` (copied from `velocity`) so the working flat-walk env stays intact.
Insertion points in the manager-based env:

1. **Actions** — restrict the `joint_pos` `JointPositionActionCfg` to the 13 lower-body actuators
   (`(left|right)_(hip_pitch|hip_roll|hip_yaw|knee|ankle_pitch|ankle_roll)_joint` + `waist_yaw_joint`).
   Policy action dim auto-drops 23->13 (ActionManager sums per-term `action_dim`).
   Add a custom **zero-policy-dim** action term `UpperBodyPoseAction` for the 10 arm joints; its
   `apply_actions()` writes targets from an internal buffer (random curriculum pose in training,
   IL targets at deploy). mjlab equiv of HOMIE's `torch.cat((actions, upper_actions))`.
   (JointPositionAction selects via `find_joints_by_actuator_names`; sets `set_joint_position_target`.)
2. **Upper-body pose curriculum** — fill the arm buffer: sample random arm targets within joint
   limits scaled by a ratio ramped 0->1; interpolate each control step. (curriculum + action term.)
3. **Height command** — new `base_height` command term, range [0.20, 0.78]; add to actor & critic obs.
4. **Rewards** — add `track_base_height` = `exp(-4*|base_height - h_cmd + ankle_sole_distance|)`;
   gate `stand_still` / hip-deviation on tall-vs-squat (HOMIE: only when h_cmd >= ~0.735).
5. **Payload DR** — startup/reset event adding randomized mass to the hand bodies.
6. **RL cfg** — new `experiment_name`; action dim flows through automatically.

Arm-injection mechanism chosen: custom zero-dim action term (cleanest, keeps policy unaware of arms).

## IMPLEMENTATION STATUS (built + smoke-tested on CPU)
New task `src/tasks/loco_manip` (clone of `velocity`, trimmed to g1_23dof). Registered task ids:
`Unitree-G1-23Dof-LocoManip-Flat` and `Unitree-G1-23Dof-LocoManip-Rough`.

What was added/changed:
- `mdp/actions.py`: `UpperBodyPoseAction(Cfg)` — zero-policy-dim action term driving the 10 arm
  joints. Training: random pose curriculum (ratio ramps over `ratio_curriculum_steps`, default 100k
  policy steps), resampled every `resample_steps` (default 50 ~= 1s), interpolated. Deploy: call
  `term.set_external_target(arm_targets)` each control step with the IL policy output (pass None to
  resume curriculum).
- `mdp/commands.py`: `BaseHeightCommand(Cfg)` — target pelvis height, range (0.20, 0.78).
- `mdp/rewards.py`: `track_base_height` = `exp(-4*|base_height - h_cmd + ankle_sole_distance|)`,
  base height = root_z - max(foot_z).
- `config/g1_23dof/env_cfgs.py`: restricts `joint_pos` action to the 13 LOWER_BODY_ACTUATORS with a
  filtered scale dict; adds `upper_body_pose` action; adds `base_height` command + obs (actor+critic);
  adds `track_base_height` reward (weight 2.0); restricts `pose` and `stand_still` to the lower body;
  adds `hand_payload` reset event (dr.body_mass add 0.0-0.5 kg on `.*_wrist_roll_rubber_hand`).
- `config/g1_23dof/rl_cfg.py`: `experiment_name="LocoManip_G1_23dof"`. Action dim 23->13 flows through.

Smoke test: env builds, 60 steps run, action dims/joints/obs/reward all verified.

### Deploy hook (sequential state machine, real robot)
At manipulation time: set twist command = 0, set base_height as desired, and each control step call
`action_manager.get_term("upper_body_pose").set_external_target(il_arm_joint_targets)`. While walking:
`set_external_target(None)` (or a fixed carry pose) and command twist/height normally.

### Squat-vs-posture (RESOLVED)
The standing `pose` regularization is loosened on the squat joints (hip_pitch/knee 0.8,
ankle_pitch 0.4) and kept tight on lateral/yaw joints (0.05). The legs are therefore free to bend
when a low base height is commanded, and squat DEPTH is driven by `track_base_height` (weight 2.0)
rather than by pose regularization. Chosen over HOMIE's height-conditional gating because it needs
no fragile conditional logic and achieves the same intent.

### Symmetry augmentation (DECIDED: skip)
HOMIE uses left/right mirror symmetry; our rsl_rl PPO does not. Skipped — it needs a mirror map +
runner support and is non-essential. Revisit only if the trained gait looks visibly asymmetric.

### Interactive height control (squat / stand)
`BaseHeightCommand.create_gui` adds an "Enable" checkbox + a height slider [0.20, 0.78] in the Viser
viewer (the sim analog of a remote control). In `scripts/play.py` you can drag it to squat/stand.

Real-robot remote/gamepad mapping (deploy-side, your stack): the height target is just the
`base_height` command buffer. Map controls to write it each control step, e.g.:
  - one axis -> absolute height in [0.20, 0.78]; OR
  - two buttons (e.g. X / Y) -> step the target down/up by ~0.05 per press, clamped to the range.
Set the twist command the same way you already do for default walking. During manipulation: twist=0,
hold height, and feed arm targets via `upper_body_pose.set_external_target(...)`.

### Run 1 diagnosis + fixes (applied)
First run (10k iters) was stable (eps len ~997, rarely fell) and squatted well
(`track_base_height` 0.86->0.96), BUT as the arm curriculum + deep squat ramped in, locomotion
degraded: `self_collisions` grew -0.53->-0.70, velocity/yaw tracking dropped, mean reward 23->12.
Root causes:
- `self_collisions` (weight -1.0, thresh 10N) FOUGHT the deep squat: folding to 0.20 m inherently
  presses thighs against the torso/each other -> soft self-contacts penalized as if they were faults.
- Arm curriculum sampled each joint independently to FULL soft limits -> arms into torso (more
  self-collision the legs can't fix) + angular momentum injection that hurt turning.
Fixes:
- `self_collisions`: weight -1.0 -> -0.25, force_threshold 10 -> 50 (tolerate squat-fold contacts,
  only flag hard knocks).
- `UpperBodyPoseActionCfg.sample_range_scale` (new, default 0.6): sample arm goals within 60% of each
  joint's range around the default pose, not the full limits -> realistic reach workspace, matches IL
  distribution, less gratuitous self-collision / angular disturbance.

### Open tuning knobs (defaults are first-guess, expect to tune)
- `ratio_curriculum_steps` (100k), `resample_steps` (50), payload range (0-0.5 kg),
  `track_base_height` weight (2.0), squat-joint std (0.8/0.8/0.4), `sample_range_scale` (0.6),
  `self_collisions` weight (-0.25)/threshold (50). If turning stays weak, bump
  `track_angular_velocity` weight (currently 1.0).

## Squat fix — grounded in HOMIE (run 2 deployed weakly, this is the correction)
The 8000-iter policy squatted too weakly at deploy. Root cause found by reading HOMIE's actual
height code (`documents/homie_reference/legged_robot.py:523-533`, `:1108`, `:1234`) instead of guessing:

- HOMIE NEVER squats while walking. `_resample_commands` splits envs: `is_height = set_x < 1/3`
  (squat) vs `is_vel = set_x > 1/2` (walk); velocity is multiplied by `is_vel` so **squat envs have
  zero velocity**, and height by `is_height` so **walk envs stay at standing height**.
  My version sampled squat height AND walking velocity independently -> the robot was constantly asked
  to walk while deep-squatting (near-impossible at 0.20 m) -> it learned not to squat.
- HOMIE gates penalties by height: `_reward_stand_still` and `_reward_deviation_hip_joint` are
  multiplied by `(commands[:,4] >= 0.735)` -> disabled while squatting. My `stand_still` penalized
  bent legs at zero velocity, directly fighting the squat.
- HOMIE uses NO height curriculum and keeps `tracking_base_height` weight at 2.0. (My earlier guessed
  curriculum + weight bump were unnecessary.)

Changes applied (replicating HOMIE):
1. `BaseHeightCommand` velocity/height decoupling: squat target applied only when `|twist| <= 0.1`,
   else standing height. (`velocity_command_name`, `velocity_threshold`.)
2. `twist.rel_standing_envs = 0.3` so ~1/3 of envs stand-and-squat (HOMIE's split). Verified: moving
   envs -> 0.78, standing envs -> squat range.
3. `stand_still` reward gated by base_height (`height_command_name`, `height_standing_threshold=0.75`):
   no penalty while squatting.
4. Deploy (`observations.h base_height_command`): override height -> standing when any locomotion is
   commanded (mirrors HOMIE deploy + the existing keyboard.py squat_height sketch). g1_ctrl rebuilt.

Squat posture freedom still also comes from the loosened standing pose std (hip_pitch/knee 0.8,
ankle_pitch 0.4). Requires a RETRAIN of Unitree-G1-23Dof-LocoManip-Flat; then re-drop the onnx into
deploy v1/exported (no rebuild needed).

## Build note (deploy)
g1_ctrl link failed inside the `unitree_sim_env` conda env (its fmt v12 headers vs system libfmt v9).
Fixed in CMakeLists: `find_package(fmt REQUIRED)` + link `fmt::fmt` (matches headers to lib). Builds
in both `base` and `unitree_sim_env`. Run g1_ctrl from `base` to avoid runtime lib skew.

## Run 4 — gait fix ("baby steps")
Run 3 squatted great (track_base_height ~1.92, ~1.3 cm err) and was stable, but under-tracked
commanded forward velocity once arms hit full motion (track_linear_velocity 0.70->0.49,
error_vel_xy 0.6->1.46) -> short, conservative strides ("baby steps") visible in play.py. Cause:
full arm disturbance makes large strides risky, so the policy steps short and misses commanded speed.

Changes (run-3 config backed up at `documents/config_backup_run3_squat_working/` -- restore by copying
those 5 files back):
- `track_linear_velocity` weight 1.0 -> 1.5 (direct lever: at fixed 0.6 s cadence, hitting commanded
  speed requires longer strides).
- Added `feet_air_time` reward (weight 0.05, threshold 0.4, gated on |cmd|>0.1) -- HOMIE-style,
  discourages shuffling.
- `sample_range_scale` 0.6 -> 0.5 (slightly calmer arms so longer strides are feasible).
Squat command/gating logic untouched, so the squat should be preserved. Verified: env builds, 4 CPU
train iters healthy (no NaN), reward terms wired. Outcome is empirical -- watch in the run:
track_base_height stays ~1.9 (squat kept), track_linear_velocity rises above ~0.5 / error_vel_xy
drops below ~1.4 (bigger steps), fell_over stays ~0. If track_base_height drops or falls rise, revert.

### Walking robustness fix (the big one) -- velocity-gated arm motion
Run-3 sim test: squat perfect, but WALKING fragile/clumsy vs the Flat policy -- falls with a slight
push, can't stop crisply. Root cause: arms are carved out, so (a) the policy can't arm-swing for
balance like Flat does, and (b) the arm-pose curriculum thrashes the arms in EVERY env including
walking ones, so the legs must reject a moving torso while walking -> conservative, fragile gait.
Push DR is identical to Flat, so it is not a push-training gap; the arm load eats the margin.

Fix: `UpperBodyPoseAction.walking_motion_scale` (=0.15). Per-env, the arm-motion *rate* is scaled
down while walking (|twist|>0.1) and full while standing. So walking sees calm arms (no violent
motion -> Flat-like robustness) but the arms still drift across the whole pose workspace, so the
policy stays robust to walking while holding the arm at ANY pose (e.g. carrying an apple); the
hand-payload DR (0-0.5 kg) covers the object's weight. Standing keeps FULL arm motion for IL/squat.
Matches deployment exactly (arms static-ish during transit, IL-driven during the standing pick).
Verified: walking-env arm motion ~6x lower than standing (ratio 0.17), env healthy, no divergence.
Caveat: arms are still carved out (no arm-swing balance), so not 100% identical to Flat, but calm
arms remove the dominant disturbance.

## Run 5 -- marching gait + yaw fix
Goal: keep everything working as in run 4 but (a) walk with a marching/high-clearance gait so the
foot lifts before travelling (no low drag / dust-scooping on loose ground -- tested on plain ground
for now), and (b) sharpen yaw. Run-4 config backed up at `documents/config_backup_run4_gating_working/`.

Research: standard solution is the foot-clearance reward (penalize |foot_z - target| * horizontal
foot speed) -- identical to ours and HOMIE's. HOMIE targets 0.14 m; ours was 0.10 m (too low -> lazy
low arc -> drag). Bezier swing-trajectory tracking is the fancier alternative but higher risk (fights
feet_gait), so not used.

Changes (all verified: env builds, 3 CPU train iters healthy, reward terms wired):
- `foot_clearance` target_height 0.10 -> 0.15 m. The foot must track ~0.15 m whenever moving
  horizontally -> lift before travel, vertical descent at touchdown.
- New `feet_drag` reward (weight -0.5): penalizes horizontal speed of a SWING (non-contact) foot
  while it is below 0.07 m, gated to |cmd|>0.1. Directly forbids the low forward skim (scoop); stance
  sliding stays handled by feet_slip. Implemented in mdp/rewards.py.
- `track_angular_velocity` weight 1.0 -> 1.5 (yaw). Caveat: carved arms cap yaw; heading feedback
  compensates in practice.

Also added to Run 5: stronger push-recovery DR (targets "drifts backward when stopping" / "falls on
a slight push"). push_by_setting_velocity ADDS a velocity kick to the base. Was every 5-6 s, xy +-0.5
(HOMIE: 4 s, +-0.5). Now every 2-4 s with xy +-0.8 (rotational kicks unchanged). Override in
env_cfgs.py. Verified: explicit values (2-4 s, +-0.8), env builds, 3 CPU iters healthy.
Watch: if fell_over stays high or reward won't climb, the pushes are too strong -> ease toward
(3-5 s) / xy +-0.6.

Failure modes to watch in the run (tuning knobs if it misbehaves):
- foot_clearance target too high / weight too high -> hopping/prancing, falls. (0.15 is moderate.)
- feet_drag z_threshold too high (>0.10) or weight too high -> foot afraid to move forward -> tiny
  steps / vertical hopping. (0.07 / -0.5 are gentle.)
- action_rate_l2 / joint_acc_l2 fight high-stepping; if the march won't emerge, ease those next.
- soft_landing rises with higher lift (harder landings); velocity tracking could regress (baby steps)
  -- watch error_vel_xy stays ~0.8 and fell_over ~0; track_base_height must stay ~1.9 (squat kept).

## Run 6 — deep squat (0.18) + stable stance + stronger march + crisp stops
Run-5 config backed up at `documents/config_backup_run5_marching/`. Changes vs Run 5:
- `height_range` (0.28, 0.78) -> **(0.18, 0.76)**. Floor 0.18 = true floor-level picking (verified
  kinematically reachable, ~at the ~0.18 m limit). Top 0.76 = slightly-bent-knee stance; fixes the
  standing/walking instability at near-straight-knee 0.78 (deploy observation: 0.75-ish is stable,
  0.78 is shaky). Walking trains at 0.76 (decoupling sets moving envs to the top).
- **Squat-depth curriculum** (new, in BaseHeightCommand): squat floor ramps from
  `floor_curriculum_start=0.45` down to height_range[0]=0.18 over `floor_curriculum_steps=100k`
  policy steps. Essential for a near-limit floor -- masters shallow squats first, then deepens.
  Verified ramp: 0.45 @0 -> 0.315 @50k -> 0.18 @>=100k.
- **Stronger march**: `foot_clearance` target 0.15 -> 0.18, weight -1.0 -> **-1.5** (Run-5's march was
  partial -- the penalty never fully dropped -- so push the foot to actually reach the apex).
- **Zero-command base-velocity penalty** (new reward `zero_command_base_velocity`, weight -0.5):
  penalize residual base xy/yaw velocity when twist ~0 -> crisper stops (the "drift backward to
  rebalance" fix). Excludes z so it does not fight the squat.
- Everything else from Run 5 kept (decoupling, height-gated stand_still, calm-arms walking gate,
  push DR 2-4s/+-0.8, yaw weight 1.5, payload, feet_drag). Baby-steps left as-is (user confirmed OK
  on the real robot).
Verified: env builds, curriculum ramps, all weights correct, 3 CPU train iters healthy (no NaN).
After training: update deploy v1 deploy.yaml range -> [0.18, 0.76] and keyboard RY_STAND/RY_SQUAT to
match, then drop the new onnx into v1/exported.
Watch: 0.18 is at the kinematic edge -> the deepest squats are the hardest; track_base_height will be
lower than Run-5's 1.89 (harder range). If the deep squat won't stabilize, raise the floor (0.20-0.22)
or lengthen floor_curriculum_steps.

## Primary references
See `reference_projects.md`. Closest analog: **InternHumanoid split mode / Homie**.
Core technique: **ExBody reward decoupling**.
