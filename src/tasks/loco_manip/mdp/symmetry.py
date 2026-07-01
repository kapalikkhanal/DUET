"""Left-right mirror symmetry augmentation for the G1-23DOF loco-manip policy.

Used as rsl_rl PPO's ``data_augmentation_func``: every (obs, action) sample is
augmented with its sagittal-plane (left<->right) mirror, so the policy learns a
symmetric, non-limping gait.

The mirror is a per-term index permutation + sign flip, built automatically from
the live observation layout and the robot's joint names, so it stays correct if
the obs order changes. It is self-inverse -- ``check_symmetry`` (and the test in
the repo) verifies ``mirror(mirror(x)) == x``.

Sagittal mirror = reflect y -> -y:
  - polar vector (lin vel, gravity): y flips           -> sign [+, -, +]
  - axial vector (ang vel, pseudovector): x,z flip     -> sign [-, +, -]
  - twist command [vx, vy, yaw_rate]: vy, yaw flip     -> sign [+, -, -]
  - gait phase [sin, cos]: legs swap == phase + pi     -> both negate
  - per-foot scalars: swap left<->right
  - per-foot 3-vectors (contact force): swap feet + flip each y
  - joints: swap left<->right; flip roll/yaw DOFs (lateral), keep pitch/knee/elbow
"""

from __future__ import annotations

import torch
from tensordict import TensorDict

# Per-term mirror rule for the non-joint observation terms: (perm, sign).
_TERM_RULES: dict[str, tuple[list[int], list[float]]] = {
  "base_ang_vel": ([0, 1, 2], [-1.0, 1.0, -1.0]),
  "projected_gravity": ([0, 1, 2], [1.0, -1.0, 1.0]),
  "command": ([0, 1, 2], [1.0, -1.0, -1.0]),
  "phase": ([0, 1], [-1.0, -1.0]),
  "base_lin_vel": ([0, 1, 2], [1.0, -1.0, 1.0]),
  "foot_height": ([1, 0], [1.0, 1.0]),
  "foot_air_time": ([1, 0], [1.0, 1.0]),
  "foot_contact": ([1, 0], [1.0, 1.0]),
  "foot_contact_forces": ([3, 4, 5, 0, 1, 2], [1.0, -1.0, 1.0, 1.0, -1.0, 1.0]),
  "height_command": ([0], [1.0]),
}

# Caches keyed by env id: action perm/sign (no obs needed) and per-group perm/sign.
_act_cache: dict = {}
_grp_cache: dict = {}


def _joint_perm_sign(joint_names: list[str]) -> tuple[list[int], list[float]]:
  """Mirror map over the robot's joints: swap left<->right, flip roll/yaw DOFs."""
  idx = {n: i for i, n in enumerate(joint_names)}
  perm: list[int] = []
  sign: list[float] = []
  for n in joint_names:
    if n.startswith("left_"):
      mate = "right_" + n[len("left_"):]
    elif n.startswith("right_"):
      mate = "left_" + n[len("right_"):]
    else:
      mate = n  # central joint (e.g. waist_yaw)
    perm.append(idx[mate])
    sign.append(-1.0 if ("roll" in n or "yaw" in n) else 1.0)
  return perm, sign


def _group_perm_sign(env, group: str, jp: list[int], js: list[float]):
  om = env.unwrapped.observation_manager
  names = om.active_terms[group]
  dims = [d[0] for d in om.group_obs_term_dim[group]]
  flat_perm: list[int] = []
  flat_sign: list[float] = []
  off = 0
  for name, dim in zip(names, dims):
    if name in ("joint_pos", "joint_vel"):
      p, s = jp, js
    elif name == "actions":
      p, s = jp[:dim], js[:dim]  # the lower-body action joints (first `dim`)
    elif name in _TERM_RULES:
      p, s = _TERM_RULES[name]
    else:
      raise KeyError(f"symmetry: no mirror rule for obs term '{name}'")
    if len(p) != dim:
      raise ValueError(
        f"symmetry: term '{name}' rule len {len(p)} != obs dim {dim}"
      )
    flat_perm += [off + pi for pi in p]
    flat_sign += list(s)
    off += dim
  dev = env.unwrapped.device
  return (
    torch.tensor(flat_perm, dtype=torch.long, device=dev),
    torch.tensor(flat_sign, dtype=torch.float, device=dev),
  )


def _action_ps(env, n_act: int):
  key = id(env)
  if key not in _act_cache:
    jp, js = _joint_perm_sign(env.unwrapped.scene["robot"].joint_names)
    dev = env.unwrapped.device
    _act_cache[key] = (
      torch.tensor(jp[:n_act], dtype=torch.long, device=dev),
      torch.tensor(js[:n_act], dtype=torch.float, device=dev),
    )
  return _act_cache[key]


def _group_ps(env, obs: TensorDict):
  key = id(env)
  if key not in _grp_cache:
    jp, js = _joint_perm_sign(env.unwrapped.scene["robot"].joint_names)
    _grp_cache[key] = {g: _group_perm_sign(env, g, jp, js) for g in obs.keys()}
  return _grp_cache[key]


def mirror_g1_obs_actions(env, obs=None, actions=None):
  """rsl_rl data_augmentation_func: returns ([orig; mirror], [orig; mirror]).

  rsl_rl calls this in three ways: with both obs+actions (data augmentation),
  with ``actions=None`` (augment obs only), and with ``obs=None`` (mirror the
  action mean for the symmetry loss). Handle each.
  """
  aug_act = None
  if actions is not None:
    ap, asg = _action_ps(env, actions.shape[1])
    aug_act = torch.cat([actions, actions[:, ap] * asg], dim=0)

  aug_obs = None
  if obs is not None:
    groups = _group_ps(env, obs)
    n = obs.batch_size[0]
    out = {}
    for g in obs.keys():
      perm, sign = groups[g]
      out[g] = torch.cat([obs[g], obs[g][:, perm] * sign], dim=0)
    aug_obs = TensorDict(out, batch_size=[n * 2])

  return aug_obs, aug_act
