# Reference Projects — RL Locomotion + Upper-Body Manipulation

Notes compiled 2026-06-21 for the G1-23DOF "RL legs + IL arms" loco-manipulation effort.
Two control paradigms appear in the literature:

- **Decoupled / split control** — separate controllers for lower body (loco/balance) and
  upper body (manipulation). This is *our* paradigm. Key refs: Homie, InternHumanoid (split mode).
- **Unified whole-body RL** — one policy for all joints, with the upper body driven by an
  imitation/tracking *reward* (not a separate controller). Refs: ExBody/ExBody2, H2O/OmniH2O, MHC.
  We borrow techniques from these (esp. ExBody's reward decoupling) but not the single-policy structure.

---

## 1. InternHumanoid (InternRobotics) — MOST RELEVANT
Repo: https://github.com/InternRobotics/InternHumanoid

- Whole-body humanoid control framework. Offers **two modes**:
  1. **Whole-body control** — zero-shot full-body human motion tracking.
  2. **Upper–Lower Body Split Mode** — *inspired by Homie*; separates control into
     "dynamic walking" (lower body) and "powerful manipulation" (upper body), coordinated.
     **This is essentially our target architecture.**
- Method: PPO (RL) + imitation of human demos. Built on `legged_gym` + `rsl_rl`.
- Sim-to-real: friction & mass randomization, noisy observations, Sim2Sim testing.
- ONNX export for deployment. Hydra configs.
- Robots: Unitree G1 (29 DoF), H1, H1-2, Fourier GR-1.
- **Action item:** study the split-mode env/reward/observation design and how it arbitrates
  joint ownership between the two controllers. Closest existing analog to our plan.

## 1b. HOMIE / OpenHomie — THE WORKING FULLY-CARVED-OUT REFERENCE
Repo: https://github.com/OpenRobotLab/OpenHomie  (paper: HOMIE, Humanoid Loco-Manipulation w/ Isomorphic Exoskeleton Cockpit)
Basis for InternHumanoid's split mode. Open-sourced, Unitree G1 (29 DoF), Isaac Gym / legged_gym.
Includes `MujocoDeploy/` (MuJoCo sim2sim) and `HomieDeploy/` (real robot via unitree_sdk2).

**Confirms the fully-carved-out architecture works. This is our template.**

Key config (`HomieRL/legged_gym/legged_gym/envs/g1/g1_29dof_config.py`):
- `num_actions = 12`  -> policy outputs ONLY the 12 leg joints.
- `num_dofs = 27`     -> waist + arms are still OBSERVED (proprioception), just not actioned.
- `commands.num_commands = 5`: lin_vel_x, lin_vel_y, ang_vel_yaw, heading, **height** (squat command).
- `domain_rand`: `hand_payload_mass_range = [-0.1, 0.3]`, `payload_mass_range = [-5, 10]`,
  `init_upper_ratio`, `upper_interval_s = 1`, push robots, kp/kd/friction/mass DR, action delay.
- RL: HIM (Hybrid Internal Model) actor-critic + **symmetry** (`use_flip`, `symmetry_scale`).
- Three named techniques: **upper-body pose curriculum, height-tracking reward, symmetry utilization.**

How the upper body is injected (`HomieRL/legged_gym/legged_gym/envs/base/legged_robot.py:117-146`):
- `self.num_lower_dof = cfg.env.num_actions`  (= 12, the RL-controlled joints).
- Every `upper_interval`: sample a random upper-body target pose, interpolate toward it
  (`delta_upper_actions`), then `actions = torch.cat((policy_actions, current_upper_actions), -1)`.
- Apply: upper body = POSITION control, lower body = force/PD control (line ~144-146).
- `action_curriculum_ratio` grows the upper-body motion magnitude 0 -> 1 across training
  (legs learn with still arms first, then progressively larger arm motions).
- **Deploy swap:** replace `current_upper_actions` (random pose) with the real upper-body command.
  For us that command = our IL policy's arm joint targets. The leg policy is agnostic to the source,
  so it works with ANY upper-body controller / future IL model — no fixed carry pose required.

## 2. ExBody / ExBody2 — KEY TECHNIQUE SOURCE
Paper: https://arxiv.org/abs/2402.16796  (ExBody2: https://arxiv.org/abs/2412.13196)

- Single whole-body RL policy, but **decoupled reward**: upper body *imitates* a reference
  motion precisely; lower body is only required to **follow a velocity command robustly**
  (NOT track exact leg joints). => Legs learn to stay balanced under arbitrary upper-body motion.
- **This is the core trick we reuse:** make the legs robust to whatever the arms do, by driving
  the arms with diverse motions during training and only rewarding the legs for velocity/balance.
- Trained on AMASS mocap, sim-to-real to a human-sized robot (walk, handshake, dance).
- ExBody2: adds teacher policy to filter infeasible motions, decouples velocity tracking of the
  whole body from landmark tracking, teacher-student distillation.

## 3. H2O / OmniH2O (LeCAR Lab, CMU) — INFRA SOURCE
Repo: https://github.com/LeCAR-Lab/human2humanoid

- Real-time whole-body teleoperation. **Single unified policy controlling all joints.**
- Teacher-student: privileged teacher -> deployable student (MLP+history / LSTM / GRU), DAgger.
- Motion retargeting from AMASS: FK for robot -> SMPL shape fit -> keypoint retargeting.
- Inputs: VR (Vision Pro), RGB pose est (HybrIK), language (OmniH2O).
- Sim-to-real: Isaac Gym, sparse deployable obs (IMU + encoders + vision), history buffers, noise.
- Robot: Unitree H1 EDU; Inspire hands, Orin NX, ZED mini.
- **Take from it:** teacher-student distillation recipe and sim-to-real DR. Not the architecture
  (whole-body, not split; we keep IL separate).

## 4. MHC — Masked (Whole-Body) Humanoid Controller — ENDGAME OPTION
Project: https://masked-humanoid.github.io/mhc/   Paper: https://arxiv.org/abs/2408.07295

- One controller tracks targets over **arbitrary subsets** of state, via a binary **mask** marking
  which pose components are active constraints; the policy fills in the rest dynamically-consistently.
- A directive can specify: only root lin/ang velocity (locomotion); + torso pitch/height (stability);
  + upper-body joint targets (manipulation). Exactly mixes upper/lower/both.
- Trained on partially-masked motions from a behavior library (policy rollouts, optimized refs,
  retargeted video, mocap). Sim-to-real on Digit.
- **Relevance:** if we ever want ONE network instead of two (frozen IL + frozen RL), masking is the
  recipe. Not the starting point.

---

## Takeaways for our project
- Our plan == InternHumanoid/Homie **split mode**, with the upper-body controller being our
  pre-trained vision-based IL pick-place policy (frozen) instead of teleop/imitation.
- The one learning problem worth solving well: make the RL lower body **rock-steady while standing**
  under arm-motion + payload disturbance (ExBody reward-decoupling trick, but for standing).
- Sequential operation (walk -> stop -> pick -> walk back) removes the base-motion-corrupts-vision
  problem, so we do NOT need to make IL robust to base motion.
