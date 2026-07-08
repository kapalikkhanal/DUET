"""Unitree G1-23DOF velocity environment configurations."""

from src.assets.robots import (
  G1_23DOF_ACTION_SCALE,
  get_g1_23dof_robot_cfg,
)
from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.envs import mdp as envs_mdp
from mjlab.envs.mdp.actions import JointPositionActionCfg
from mjlab.managers.event_manager import EventTermCfg
from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.sensor import ContactMatch, ContactSensorCfg, RayCastSensorCfg
from mjlab.tasks.velocity import mdp
from mjlab.tasks.velocity.mdp import UniformVelocityCommandCfg
from mjlab.envs.mdp import dr
from mjlab.managers.observation_manager import ObservationTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg
from src.tasks.loco_manip.velocity_env_cfg import make_velocity_env_cfg
import src.tasks.loco_manip.mdp as lm_mdp
from src.tasks.loco_manip.mdp import BaseHeightCommandCfg, UpperBodyPoseActionCfg


# Joint partition for the loco-manipulation carve-out.
# The RL policy controls the lower body (12 legs + waist_yaw = 13 joints); the
# arms (5 joints/side: shoulder p/r/y, elbow, wrist_roll) are driven externally.
LOWER_BODY_ACTUATORS = (
  r".*_hip_pitch_joint",
  r".*_hip_roll_joint",
  r".*_hip_yaw_joint",
  r".*_knee_joint",
  r".*_ankle_pitch_joint",
  r".*_ankle_roll_joint",
  r"waist_yaw_joint",
)
ARM_JOINTS = (
  r".*_shoulder_pitch_joint",
  r".*_shoulder_roll_joint",
  r".*_shoulder_yaw_joint",
  r".*_elbow_joint",
  r".*_wrist_roll_joint",
)
_ARM_TOKENS = ("shoulder", "elbow", "wrist")


def unitree_g1_23dof_rough_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
  """Create Unitree G1-23DOF rough terrain velocity configuration."""
  cfg = make_velocity_env_cfg()

  cfg.sim.mujoco.ccd_iterations = 500
  cfg.sim.contact_sensor_maxmatch = 500
  cfg.sim.nconmax = 48

  cfg.scene.entities = {"robot": get_g1_23dof_robot_cfg()}

  # Set raycast sensor frame to G1-23DOF pelvis.
  for sensor in cfg.scene.sensors or ():
    if sensor.name == "terrain_scan":
      assert isinstance(sensor, RayCastSensorCfg)
      sensor.frame.name = "pelvis"

  site_names = ("left_foot", "right_foot")
  geom_names = tuple(
    f"{side}_foot{i}_collision" for side in ("left", "right") for i in range(1, 8)
  )

  feet_ground_cfg = ContactSensorCfg(
    name="feet_ground_contact",
    primary=ContactMatch(
      mode="subtree",
      pattern=r"^(left_ankle_roll_link|right_ankle_roll_link)$",
      entity="robot",
    ),
    secondary=ContactMatch(mode="body", pattern="terrain"),
    fields=("found", "force"),
    reduce="netforce",
    num_slots=1,
    track_air_time=True,
  )
  self_collision_cfg = ContactSensorCfg(
    name="self_collision",
    primary=ContactMatch(mode="subtree", pattern="pelvis", entity="robot"),
    secondary=ContactMatch(mode="subtree", pattern="pelvis", entity="robot"),
    fields=("found", "force"),
    reduce="none",
    num_slots=1,
    history_length=4,
  )
  cfg.scene.sensors = (cfg.scene.sensors or ()) + (
    feet_ground_cfg,
    self_collision_cfg,
  )

  if cfg.scene.terrain is not None and cfg.scene.terrain.terrain_generator is not None:
    cfg.scene.terrain.terrain_generator.curriculum = True

  # Carve out the upper body: the RL policy controls only the lower body
  # (legs + waist_yaw). The arm joints are driven externally -- by a randomized
  # pose curriculum during training, and by the IL manipulation policy at deploy.
  joint_pos_action = cfg.actions["joint_pos"]
  assert isinstance(joint_pos_action, JointPositionActionCfg)
  joint_pos_action.actuator_names = LOWER_BODY_ACTUATORS
  joint_pos_action.scale = {
    k: v
    for k, v in G1_23DOF_ACTION_SCALE.items()
    if not any(tok in k for tok in _ARM_TOKENS)
  }
  cfg.actions["upper_body_pose"] = UpperBodyPoseActionCfg(
    entity_name="robot",
    joint_names=ARM_JOINTS,
    sample_range_scale=0.5,  # slightly calmer arm motion than 0.6 to ease walking
  )

  cfg.viewer.body_name = "torso_link"

  twist_cmd = cfg.commands["twist"]
  assert isinstance(twist_cmd, UniformVelocityCommandCfg)
  twist_cmd.viz.z_offset = 1.15
  # ~1/3 of envs stand still (matching HOMIE's squat split): these are the envs
  # where BaseHeightCommand actually commands a squat (decoupled from walking).
  twist_cmd.rel_standing_envs = 0.3

  # Target base-height (squat) command + observation, so the robot can lower
  # itself to reach low objects while staying balanced.
  cfg.commands["base_height"] = BaseHeightCommandCfg(
    entity_name="robot",
    resampling_time_range=(3.0, 8.0),
    # floor 0.12 for deep floor-picking (below the previously-verified 0.15 --
    # confirm kinematic reachability); top 0.73 = tallest standing height (a lightly
    # bent knee -> stable, and matches the deployment cap/rest). Reached via the
    # depth curriculum. Walking is allowed in [walk_min_height (0.60), 0.73]; deep
    # squat (<0.60) is standing-only.
    height_range=(0.12, 0.73),
  )
  for _group in ("actor", "critic"):
    cfg.observations[_group].terms["height_command"] = ObservationTermCfg(
      func=lm_mdp.generated_commands,
      params={"command_name": "base_height"},
    )

  cfg.observations["critic"].terms["foot_height"].params[
    "asset_cfg"
  ].site_names = site_names

  cfg.events["foot_friction"].params["asset_cfg"].geom_names = geom_names
  cfg.events["base_com"].params["asset_cfg"].body_names = ("torso_link",)

  # The pose reward only regularizes the RL-controlled lower body. Arm joints are
  # driven externally (curriculum / IL), so they are excluded here.
  # Rationale for std values:
  # - Knees/hip_pitch get the loosest std to allow natural leg bending during stride.
  # - Hip roll/yaw stay tighter to prevent excessive lateral sway and keep gait stable.
  # - Ankle roll is very tight for balance; ankle pitch looser for foot clearance.
  # - Waist yaw stays tight to keep the torso facing forward.
  # Running values are ~1.5-2x walking values to accommodate larger motion range.
  cfg.rewards["pose"].params["asset_cfg"].joint_names = LOWER_BODY_ACTUATORS
  # Standing std: loose on the squat joints (hip_pitch/knee/ankle_pitch) so the
  # legs are free to bend when a low base-height (squat) is commanded; tight on
  # the lateral/yaw joints to preserve balance. Squat depth is driven by the
  # track_base_height reward rather than by pose regularization.
  cfg.rewards["pose"].params["std_standing"] = {
    r".*hip_pitch.*": 0.8,
    r".*knee.*": 0.8,
    r".*ankle_pitch.*": 0.4,
    r".*hip_roll.*": 0.05,
    r".*hip_yaw.*": 0.05,
    r".*ankle_roll.*": 0.05,
    r".*waist_yaw.*": 0.05,
  }
  cfg.rewards["pose"].params["std_walking"] = {
    r".*hip_pitch.*": 0.5,
    r".*hip_roll.*": 0.15,
    r".*hip_yaw.*": 0.15,
    r".*knee.*": 0.5,
    r".*ankle_pitch.*": 0.15,
    r".*ankle_roll.*": 0.1,
    r".*waist_yaw.*": 0.15,
  }
  cfg.rewards["pose"].params["std_running"] = {
    r".*hip_pitch.*": 0.5,
    r".*hip_roll.*": 0.25,
    r".*hip_yaw.*": 0.25,
    r".*knee.*": 0.5,
    r".*ankle_pitch.*": 0.25,
    r".*ankle_roll.*": 0.1,
    r".*waist_yaw.*": 0.25,
  }

  cfg.rewards["body_orientation_l2"].params["asset_cfg"].body_names = ("torso_link",)
  # v5: stronger anti-tilt for a more upright, stable torso.
  cfg.rewards["body_orientation_l2"].weight = -1.5
  cfg.rewards["body_ang_vel"].params["asset_cfg"].body_names = ("torso_link",)
  cfg.rewards["foot_clearance"].params["asset_cfg"].site_names = site_names
  cfg.rewards["foot_slip"].params["asset_cfg"].site_names = site_names

  # Marching gait (avoid foot-drag / dust scooping on loose ground):
  # 1) raise the swing-clearance target so the foot tracks ~0.15 m whenever it
  #    moves horizontally (lift before travel), and
  # 2) a dedicated anti-scoop term that forbids forward motion of a swinging foot
  #    while it is still low (<0.07 m), enforcing a lift-then-place motion.
  cfg.rewards["foot_clearance"].params["target_height"] = 0.15
  cfg.rewards["feet_drag"] = RewardTermCfg(
    func=lm_mdp.feet_drag,
    weight=-0.5,
    params={
      "sensor_name": "feet_ground_contact",
      "z_threshold": 0.07,
      "command_name": "twist",
      "command_threshold": 0.1,
      "asset_cfg": SceneEntityCfg("robot", site_names=site_names),
    },
  )
  # Deep squats (down to 0.20 m) inherently fold the thighs against the torso /
  # each other, producing soft self-contacts. Soften this penalty (lower weight,
  # higher force threshold) so it only flags hard collisions and does not fight
  # the required squat.
  cfg.rewards["self_collisions"] = RewardTermCfg(
    func=mdp.self_collision_cost,
    weight=-0.25,
    params={"sensor_name": self_collision_cfg.name, "force_threshold": 50.0},
  )

  # Track the commanded base height (squat).
  cfg.rewards["track_base_height"] = RewardTermCfg(
    func=lm_mdp.track_base_height,
    weight=2.0,
    params={
      "command_name": "base_height",
      "ankle_sole_distance": 0.02,
      "asset_cfg": SceneEntityCfg("robot", site_names=site_names),
    },
  )

  # Remove the position-based `stand_still`. It penalized deviation from the fixed,
  # near-straight default pose whenever idle at height >= its gate, which (a) fought
  # any commanded squat and (b) created a hard straight-vs-bent CLIFF at the gate
  # (0.73 looked straight, 0.72 folded a lot). Idle stillness is instead handled by
  # the motion-based squat_feet_still below, so the standing posture can be a smooth
  # function of the commanded height -- e.g. a lightly bent knee at the 0.73 top --
  # instead of snapping to the straight default.
  cfg.rewards.pop("stand_still", None)

  # Keep the feet planted and still whenever idle (no locomotion command), at ANY
  # commanded height (height_threshold set above the 0.73 max so it also covers
  # standing). Penalizes foot horizontal speed + leaving the ground, so it holds
  # whatever posture track_base_height dictates -- lightly bent at 0.73, deep-folded
  # at 0.12 -- WITHOUT pulling the legs toward a straight default pose. This both
  # stops idle marching (at every height) and removes the straight-knee lock. Gated
  # to idle only, so walking is unaffected.
  cfg.rewards["squat_feet_still"] = RewardTermCfg(
    func=lm_mdp.squat_feet_still,
    weight=-0.5,
    params={
      "sensor_name": "feet_ground_contact",
      "command_name": "twist",
      "height_command_name": "base_height",
      "height_threshold": 0.80,
      "command_threshold": 0.1,
      "asset_cfg": SceneEntityCfg("robot", site_names=site_names),
    },
  )

  # Counter the "baby steps" gait: full arm motion makes the policy under-track
  # commanded velocity (short, conservative strides). Push it to actually reach
  # the commanded speed (forces longer strides at the fixed gait cadence) and add
  # a HOMIE-style feet_air_time reward that discourages shuffling.
  cfg.rewards["track_linear_velocity"].weight = 1.5
  # Yaw fix: turning is the weakest axis (no arm counter-rotation), so weight it
  # up like we did for linear velocity to push tighter angular-rate tracking.
  # v5: nudged 1.5 -> 1.75 to tighten yaw tracking (the plateau's weak axis).
  cfg.rewards["track_angular_velocity"].weight = 1.75
  # v5: heavier action-rate penalty for smoother, less jittery motion (sim2real
  # + stability); base is -0.05.
  cfg.rewards["action_rate_l2"].weight = -0.1
  cfg.rewards["feet_air_time"] = RewardTermCfg(
    func=lm_mdp.feet_air_time,
    weight=0.05,
    params={
      "sensor_name": "feet_ground_contact",
      "threshold": 0.4,
      "command_name": "twist",
      "command_threshold": 0.1,
    },
  )

  # Randomized hand payload (the carried cube) so the legs stay robust to a load.
  cfg.events["hand_payload"] = EventTermCfg(
    mode="reset",
    func=dr.body_mass,
    params={
      "asset_cfg": SceneEntityCfg("robot", body_names=(r".*_wrist_roll_rubber_hand",)),
      "operation": "add",
      "ranges": (0.0, 0.5),
    },
  )

  # Stronger push-recovery DR than the default (and than HOMIE's 4 s / xy +-0.5):
  # push more often (2-4 s) with larger linear kicks (xy +-0.8) so the legs learn
  # to arrest momentum and recover from shoves. Targets the "drifts backward when
  # stopping" / "falls on a slight push" behavior. push_by_setting_velocity ADDS
  # the kick to the current base velocity. Rotational kicks left as-is.
  cfg.events["push_robot"].interval_range_s = (2.0, 4.0)
  cfg.events["push_robot"].params["velocity_range"]["x"] = (-0.8, 0.8)
  cfg.events["push_robot"].params["velocity_range"]["y"] = (-0.8, 0.8)

  # Apply play mode overrides.
  if play:
    # Effectively infinite episode length.
    cfg.episode_length_s = int(1e9)

    cfg.observations["actor"].enable_corruption = False
    cfg.events.pop("push_robot", None)
    cfg.curriculum = {}
    cfg.events["randomize_terrain"] = EventTermCfg(
      func=envs_mdp.randomize_terrain,
      mode="reset",
      params={},
    )

    if cfg.scene.terrain is not None:
      if cfg.scene.terrain.terrain_generator is not None:
        cfg.scene.terrain.terrain_generator.curriculum = False
        cfg.scene.terrain.terrain_generator.num_cols = 5
        cfg.scene.terrain.terrain_generator.num_rows = 5
        cfg.scene.terrain.terrain_generator.border_width = 10.0

  return cfg


def unitree_g1_23dof_flat_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
  """Create Unitree G1-23DOF flat terrain velocity configuration."""
  cfg = unitree_g1_23dof_rough_env_cfg(play=play)

  cfg.sim.njmax = 300
  cfg.sim.mujoco.ccd_iterations = 50
  cfg.sim.contact_sensor_maxmatch = 64
  cfg.sim.nconmax = None

  # Switch to flat terrain.
  assert cfg.scene.terrain is not None
  cfg.scene.terrain.terrain_type = "plane"
  cfg.scene.terrain.terrain_generator = None

  # Remove raycast sensor and height scan (no terrain to scan).
  cfg.scene.sensors = tuple(
    s for s in (cfg.scene.sensors or ()) if s.name != "terrain_scan"
  )
  del cfg.observations["actor"].terms["height_scan"]
  del cfg.observations["critic"].terms["height_scan"]

  # Disable terrain curriculum (not present in play mode since rough clears all).
  cfg.curriculum.pop("terrain_levels", None)

  if play:
    twist_cmd = cfg.commands["twist"]
    assert isinstance(twist_cmd, UniformVelocityCommandCfg)
    twist_cmd.ranges.lin_vel_x = (-0.5, 1.0)
    twist_cmd.ranges.lin_vel_y = (-0.5, 0.5)
    twist_cmd.ranges.ang_vel_z = (-0.5, 0.5)

  return cfg
